"""Matrix-free Pauli measurements and TensorCircuit COO compatibility."""

from typing import Any, Optional, Sequence, Tuple

import jittor as jt
import numpy as np

from ._acl import (
    WIDE,
    _dense,
    acl_complex_expand,
    acl_sum,
    is_acl_active,
    is_acl_tensors,
    is_actual_cuda,
)
from ._types import JITTOR_TENSOR_TYPES, Tensor

# (-1j) ** k for k = 0..3, the phase a Pauli string picks up from its Y factors.
_Y_PHASES = np.array([1.0, -1.0j, -1.0, 1.0j])


def _check_kernel_bounds(
    batch_size: int, state_len: int, *, grid_blocks: int = 0
) -> None:
    if batch_size * state_len > (1 << 31) - 1:
        raise ValueError("flattened batch state length must fit signed int32")
    if grid_blocks > (1 << 31) - 1:
        raise ValueError("CUDA grid block count must fit signed int32")


# Share the gather order between H|psi> and the fused expectation.
_PAULI_SUM = """
    const auto center = @in0(i);
    int prev_flip = 0;
    auto gathered = center;
    in0_type total(0);
    for (int t = 0; t < in1_shape0; ++t) {
        const int flip = @in1(t, 0);
        if (flip != prev_flip) {
            prev_flip = flip;
            gathered = (flip == 0) ? center : @in0(i ^ flip);
        }
        const unsigned bits = i & @in1(t, 1);
        const auto term = @in2(t) * gathered;
        total = (POPCOUNT(bits) & 1) ? total - term : total + term;
    }
"""
_PAULI_ROW = _PAULI_SUM + "@out(i) = total;"
_PAULI_CPU = (
    "for (int i = 0; i < in0_shape0; ++i) {"
    + _PAULI_ROW.replace("POPCOUNT", "__builtin_popcount")
    + "}"
)
_PAULI_CUDA = """
__global__ static void pauli_mvp(@ARGS_DEF) {
    @PRECALC
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= in0_shape0) return;
    ROW_BODY
}
pauli_mvp<<<(in0_shape0 + 255u) / 256, 256>>>(@ARGS);
""".replace(
    "ROW_BODY", _PAULI_ROW.replace("POPCOUNT", "__popc")
)


def _pauli_code(
    shape: Any, dtype: Any, inputs: Sequence[Tensor], *, cpu_src: str, cuda_src: str
) -> Tensor:
    # ACL executes the host source of a dual-source CodeOp. The surrounding
    # jt.Function supplies its VJP. Preserve the input device for consumers.
    result = jt.code(shape, dtype, inputs, cpu_src=cpu_src, cuda_src=cuda_src)
    if is_acl_tensors(inputs[:1]):
        return result.to_device(int(jt.core.dispatch_context([inputs[0]])[1]))
    return result


def _sum_terms(x: Tensor, dim: int) -> Tensor:
    if str(x.dtype) in WIDE + ("complex64",) and is_acl_tensors((x,)):
        # Native complex reduction broadcasts its adjoint via aclnnExpand.
        physical, axes = _unpack(x)
        axis = len(axes) + dim % len(x.shape)
        return _wrap(acl_sum(physical, (axis,), False), axes)
    return x.sum(dim=dim)


def _product_kernel(state: Tensor, masks: Tensor, coefficients: Tensor) -> Tensor:
    # A flat offset preserves the batch index under XOR because all masks
    # act on the low n bits. Only the coefficients may vary across states.
    size = state.shape[0]
    _check_kernel_bounds(1, size, grid_blocks=(size + 255) // 256)
    cpu, cuda = _PAULI_CPU, _PAULI_CUDA
    if len(coefficients.shape) == 2:
        index = "@in2(i / (in0_shape0 / in2_shape0), t)"
        cpu, cuda = cpu.replace("@in2(t)", index), cuda.replace("@in2(t)", index)
    return _pauli_code(
        state.shape,
        state.dtype,
        [state, masks, coefficients],
        cpu_src=cpu,
        cuda_src=cuda,
    )


class _PauliFunction(jt.Function):  # type: ignore[misc]
    def __call__(self, *args: Tensor) -> Tensor:
        # A broadcast adjoint can have zero strides. Materialize before
        # Jittor tapes it, while the view's layout is still available.
        if is_acl_tensors(args):
            args = tuple(_dense(x) for x in args)
        return super().__call__(*args)


class _PauliProduct(_PauliFunction):
    def __init__(self, masks: Tensor, coefficients: Tensor):
        self.masks = masks
        self.coefficients = coefficients

    def execute(self, state: Tensor) -> Tensor:
        coefficients = self.coefficients
        if str(coefficients.dtype) != str(state.dtype):
            coefficients = coefficients.cast(state.dtype)
        return _product_kernel(state, self.masks, coefficients)

    def grad(self, cotangent: Tensor) -> Tensor:
        # Real Pauli weights imply H† = H. Reapply the differentiable
        # operator so higher derivatives can follow the cotangent.
        return None if cotangent is None else self(cotangent)


_EXPECTATION_LOOP = """
    double acc = 0;
    for (int i = start; i < in0_shape1; i += stride) {
        PAULI_SUM
        acc += (double)center.real * (double)total.real
             + (double)center.imag * (double)total.imag;
    }
""".replace(
    "PAULI_SUM", _PAULI_SUM.replace("@in0(", "@in0(b, ")
)
_EXPECTATION_CPU = """
for (int b = 0; b < in0_shape0; ++b) {
    const int start = 0, stride = 1;
    LOOP
    @out(b, 0) = acc;
}
""".replace(
    "LOOP", _EXPECTATION_LOOP.replace("POPCOUNT", "__builtin_popcount")
)
_EXPECTATION_CUDA = """
__global__ static void pauli_expectation(@ARGS_DEF) {
    @PRECALC
    const int b = blockIdx.x / out_shape1, group = blockIdx.x % out_shape1;
    const int lane = threadIdx.x;
    const int start = group * blockDim.x + lane, stride = out_shape1 * blockDim.x;
    LOOP
    __shared__ double sdata[256];
    sdata[lane] = acc;
    __syncthreads();
    for (int offset = 128; offset; offset >>= 1) {
        if (lane < offset) sdata[lane] += sdata[lane + offset];
        __syncthreads();
    }
    if (lane == 0) @out(b, group) = sdata[0];
}
pauli_expectation<<<out_shape0 * out_shape1, 256>>>(@ARGS);
""".replace(
    "LOOP", _EXPECTATION_LOOP.replace("POPCOUNT", "__popc")
)


def _reduction_groups(rows: int, state_len: int) -> int:
    if not is_actual_cuda():
        return 1
    return min((state_len + 255) // 256, max(1, 4096 // rows))


class _FixedPauliExpectation(_PauliFunction):
    def __init__(self, fixed: _PauliProduct):
        self.fixed = fixed

    def execute(self, state: Tensor) -> Tensor:
        self.state = state
        batch, size = state.shape
        groups = _reduction_groups(batch, size)
        _check_kernel_bounds(batch, size, grid_blocks=batch * groups)
        coefficients = self.fixed.coefficients
        if str(coefficients.dtype) != str(state.dtype):
            coefficients = coefficients.cast(state.dtype)
        partials = _pauli_code(
            (batch, groups),
            "float32" if str(state.dtype) == "complex64" else "float64",
            [state, self.fixed.masks, coefficients],
            cpu_src=_EXPECTATION_CPU,
            cuda_src=_EXPECTATION_CUDA,
        )
        if is_acl_tensors((state,)):
            return partials.reshape((batch,))
        return partials.sum(dim=1)

    def grad(self, g: Tensor) -> Tensor:
        # Keep both the state and the incoming cotangent in the AD graph.
        if g is None and is_acl_active():
            return None
        product = self.fixed(self.state.reshape((-1,))).reshape(self.state.shape)
        scale = (g * 2.0).reshape((-1, 1)).cast(product.dtype)
        if is_acl_tensors((scale, product)):
            scale = acl_complex_expand(scale, tuple(product.shape))
        return scale * product


# Compute all <left|P_t|right> without constructing a terms-by-state array.
# Bound the scratch space by splitting each dot product into a small number
# of partial sums, with at least one block per term.
_OVERLAP_LOOP = """
    ACCUMULATOR re_sum = 0, im_sum = 0;
    const int flip = @in2(t, 0), sign_mask = @in2(t, 1);
    if (SELF_OVERLAP && flip == 0) {
        for (int i = start; i < in0_shape1; i += stride) {
            const auto a = @in0(b, i);
            const auto norm2 = a.real * a.real + a.imag * a.imag;
            re_sum += (POPCOUNT(i & sign_mask) & 1) ? -norm2 : norm2;
        }
    } else {
        for (int i = start; i < in0_shape1; i += stride) {
            const auto a = @in0(b, i);
            const auto z = in0_type(a.real, -a.imag) * @in1(b, i ^ flip);
            const auto signed_z = (POPCOUNT(i & sign_mask) & 1) ? -z : z;
            re_sum += signed_z.real;
            im_sum += signed_z.imag;
        }
    }
"""
_OVERLAP_CPU = """
for (int b = 0; b < in0_shape0; ++b)
for (int t = 0; t < in2_shape0; ++t) {
    const int start = 0, stride = 1;
    LOOP
    @out(b, t, 0) = in0_type(re_sum, im_sum) * @in3(t);
}
""".replace(
    "LOOP",
    _OVERLAP_LOOP.replace("POPCOUNT", "__builtin_popcount").replace(
        "ACCUMULATOR", "double"
    ),
)
_OVERLAP_CUDA = """
__global__ static void pauli_overlap(@ARGS_DEF) {
    @PRECALC
    const int row = blockIdx.x / out_shape2, group = blockIdx.x % out_shape2;
    const int b = row / in2_shape0, t = row % in2_shape0;
    const int lane = threadIdx.x;
    const int start = group * blockDim.x + lane, stride = out_shape2 * blockDim.x;
    LOOP
    __shared__ decltype(re_sum) re[256], im[256];
    re[lane] = re_sum;
    im[lane] = im_sum;
    __syncthreads();
    for (int offset = 128; offset; offset >>= 1) {
        if (lane < offset) {
            re[lane] += re[lane + offset];
            im[lane] += im[lane + offset];
        }
        __syncthreads();
    }
    if (lane == 0) @out(b, t, group) = in0_type(re[0], im[0]) * @in3(t);
}
pauli_overlap<<<out_shape0 * out_shape1 * out_shape2, 256>>>(@ARGS);
""".replace(
    "LOOP",
    _OVERLAP_LOOP.replace("POPCOUNT", "__popc").replace(
        "ACCUMULATOR", "decltype(in0_type().real)"
    ),
)


class _WeightedProduct(_PauliFunction):
    """H(w)x and the two adjoints, expressed in differentiable primitives."""

    def __init__(self, plan: "PauliSum"):
        self.plan = plan

    def execute(self, state: Tensor, weights: Tensor) -> Tensor:
        self.state, self.weights = state, weights
        assert self.plan.phases is not None
        coefficients = weights * self.plan.phases.cast(state.dtype)
        return _product_kernel(
            state.reshape((-1,)), self.plan.masks, coefficients
        ).reshape(state.shape)

    def grad(self, g: Tensor) -> Any:
        # Each P_t is Hermitian, so adjoint(H(w)) = H(conj(w)).
        if g is None and is_acl_active():
            return None, None
        dx = self(g, jt.conj(self.weights))
        dw = _PauliOverlaps(self.plan)(self.state, g)
        return dx, dw


class _PauliOverlaps(_PauliFunction):
    def __init__(self, plan: "PauliSum"):
        self.plan = plan

    def execute(self, left: Tensor, right: Optional[Tensor] = None) -> Tensor:
        self.left, self.right = left, right
        batch, size = left.shape
        rows = batch * self.plan.count
        groups = _reduction_groups(rows, size)
        _check_kernel_bounds(batch, size, grid_blocks=rows * groups)
        assert self.plan.phases is not None
        same = "true" if right is None else "false"
        parts = _pauli_code(
            (left.shape[0], self.plan.count, groups),
            left.dtype,
            [
                left,
                left if right is None else right,
                self.plan.masks,
                self.plan.phases.cast(left.dtype),
            ],
            cpu_src=_OVERLAP_CPU.replace("SELF_OVERLAP", same),
            cuda_src=_OVERLAP_CUDA.replace("SELF_OVERLAP", same),
        )
        values = (
            parts.reshape((batch, self.plan.count))
            if is_acl_tensors((left,))
            else parts.sum(dim=2)
        )
        return values.real if right is None else values

    def grad(self, g: Tensor) -> Any:
        if g is None and is_acl_active():
            return None if self.right is None else (None, None)
        product = _WeightedProduct(self.plan)
        if self.right is None:
            return product(self.left, g.cast(self.left.dtype)) * 2.0
        return product(self.right, jt.conj(g)), product(self.left, g)


# P[i, i ^ flip] = phase * (-1)^popcount(i & sign). The trace uses
# rho[i ^ flip, i], without conjugation even for non-Hermitian inputs.
# One output column means a weighted sum, otherwise each term has its own
# column. This also works for a single moment (one term with unit weight).
_DM_LOOP = """
    double re_sum = 0;
    #if !REAL_ONLY
    double im_sum = 0;
    #endif
    const int end = out_shape1 == 1 ? in1_shape0 : col + 1;
    for (int t = col; t < end; ++t) {
        const int flip = @in1(t, 0), sign_mask = @in1(t, 1);
        const auto c = @in2(t) WEIGHT;
        for (int i = start; i < in0_shape1; i += stride) {
            const auto z = @in0(b, i ^ flip, i);
            const double sign = (POPCOUNT(i & sign_mask) & 1) ? -1.0 : 1.0;
            re_sum += sign * ((double)c.real * z.real - (double)c.imag * z.imag);
            #if !REAL_ONLY
            im_sum += sign * ((double)c.real * z.imag + (double)c.imag * z.real);
            #endif
        }
    }
"""
_DM_EXPECTATION_CPU = """
for (int b = 0; b < out_shape0; ++b)
for (int col = 0; col < out_shape1; ++col) {
    const int start = 0, stride = 1;
    LOOP
    #if REAL_ONLY
    @out(b, col) = out_type(re_sum);
    #else
    @out(b, col) = out_type(re_sum, im_sum);
    #endif
}
""".replace(
    "LOOP", _DM_LOOP.replace("POPCOUNT", "__builtin_popcount")
)
_DM_EXPECTATION_CUDA = """
__global__ static void dm_expectation(@ARGS_DEF) {
    @PRECALC
    const int b = blockIdx.x / out_shape1, col = blockIdx.x % out_shape1;
    const int start = threadIdx.x, stride = blockDim.x;
    LOOP
    __shared__ double re[256];
    re[start] = re_sum;
    #if !REAL_ONLY
    __shared__ double im[256];
    im[start] = im_sum;
    #endif
    __syncthreads();
    for (int offset = 128; offset; offset >>= 1) {
        if (start < offset) {
            re[start] += re[start + offset];
            #if !REAL_ONLY
            im[start] += im[start + offset];
            #endif
        }
        __syncthreads();
    }
    #if REAL_ONLY
    if (start == 0) @out(b, col) = out_type(re[0]);
    #else
    if (start == 0) @out(b, col) = out_type(re[0], im[0]);
    #endif
}
dm_expectation<<<out_shape0 * out_shape1, 256>>>(@ARGS);
""".replace(
    "LOOP", _DM_LOOP.replace("POPCOUNT", "__popc")
)

# Each thread owns a whole column including all repeated flip masks.
_DM_COLUMN = """
    const int b = index / out_shape2, i = index % out_shape2;
    for (int j = 0; j < out_shape1; ++j)
        @out(b, j, i) = out_type(0);
    for (int t = 0; t < in1_shape0; ++t) {
        const int j = i ^ @in1(t, 0);
        const auto c = @in2(t);
        const int col = in0_shape1 == 1 ? 0 : t;
        const auto z = COTANGENT * out_type(c.real, -c.imag);
        const auto prev = @out(b, j, i);
        @out(b, j, i) = (POPCOUNT(i & @in1(t, 1)) & 1) ? prev - z : prev + z;
    }
"""
_DM_SCATTER_CPU = (
    "for (int index = 0; index < out_shape0 * out_shape2; ++index) {"
    + _DM_COLUMN.replace("POPCOUNT", "__builtin_popcount")
    + "}"
)
_DM_SCATTER_CUDA = """
__global__ static void dm_scatter(@ARGS_DEF) {
    @PRECALC
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= out_shape0 * out_shape2) return;
    COLUMN
}
dm_scatter<<<(out_shape0 * out_shape2 + 255u) / 256, 256>>>(@ARGS);
""".replace(
    "COLUMN", _DM_COLUMN.replace("POPCOUNT", "__popc")
)


class _DMPauliExpectation(_PauliFunction):
    def __init__(self, plan: "PauliSum", moments: bool, real_only: bool = False):
        self.plan, self.moments = plan, moments
        self.real_only = real_only

    def execute(self, rho: Tensor, weights: Optional[Tensor] = None) -> Tensor:
        self.rho, self.weights = rho, weights
        batch, size, _ = rho.shape
        cols = self.plan.count if self.moments else 1
        _check_kernel_bounds(batch, size * size, grid_blocks=batch * self.plan.count)
        if self.moments or weights is not None:
            assert self.plan.phases is not None
            coeff = self.plan.phases
        else:
            assert self.plan.fixed is not None
            coeff = self.plan.fixed.coefficients
        self.coeff = coeff if coeff.dtype == rho.dtype else coeff.cast(rho.dtype)
        inputs = [rho, self.plan.masks, self.coeff]
        factor = ""
        if weights is not None:
            inputs.append(weights)
            factor = "* @in3(b % in3_shape0, t)"
        dtype = rho.dtype
        if self.real_only:
            dtype = "float32" if str(rho.dtype) == "complex64" else "float64"
        real_only = "1" if self.real_only else "0"
        return _pauli_code(
            (batch, cols),
            dtype,
            inputs,
            cpu_src=_DM_EXPECTATION_CPU.replace("WEIGHT", factor).replace(
                "REAL_ONLY", real_only
            ),
            cuda_src=_DM_EXPECTATION_CUDA.replace("WEIGHT", factor).replace(
                "REAL_ONLY", real_only
            ),
        )

    def grad(self, g: Tensor) -> Any:
        if g is None and is_acl_active():
            return None if self.weights is None else (None, None)
        if self.weights is None:
            return _DMPauliScatter(
                self.plan, self.moments, self.coeff, real_g=self.real_only
            )(g)
        # For Jittor real losses the cotangent of x*y at x is g*conj(y).
        # Factor the weights out before scattering so mixed derivatives
        # follow ordinary differentiable operations in both directions.
        if self.real_only:
            # measure_dm converts weights to rho.dtype before entering this op.
            g = g.cast(self.rho.dtype)
        drho = _DMPauliScatter(self.plan, True, self.coeff)(g * jt.conj(self.weights))
        dw = g * jt.conj(_DMPauliExpectation(self.plan, True)(self.rho))
        if self.weights.shape[0] == 1 and self.rho.shape[0] != 1:
            dw = _sum_terms(dw, 0).reshape(self.weights.shape)
        return drho, dw


class _DMPauliScatter(_PauliFunction):
    def __init__(
        self, plan: "PauliSum", moments: bool, coeff: Tensor, real_g: bool = False
    ):
        self.plan, self.moments, self.coeff = plan, moments, coeff
        self.real_g = real_g

    def execute(self, g: Tensor) -> Tensor:
        size = 1 << self.plan.n
        cotangent = "out_type(@in0(b, col), 0)" if self.real_g else "@in0(b, col)"
        return _pauli_code(
            (g.shape[0], size, size),
            self.coeff.dtype,
            [g, self.plan.masks, self.coeff],
            cpu_src=_DM_SCATTER_CPU.replace("COTANGENT", cotangent),
            cuda_src=_DM_SCATTER_CUDA.replace("COTANGENT", cotangent),
        )

    def grad(self, g: Tensor) -> Tensor:
        if g is None and is_acl_active():
            return None
        return _DMPauliExpectation(self.plan, self.moments, real_only=self.real_g)(g)


def _unpack(x: Tensor) -> Tuple[Tensor, dict]:
    """Expose native vmap axes to jt.code, which accepts only physical Vars."""
    axes = {}
    while not isinstance(x, jt.Var):
        axes[x.level] = x.value.shape[0]
        x = x.value
    return x, axes


def _wrap(x: Tensor, axes: dict) -> Tensor:
    if axes:
        from jittor.vmap import BatchedVar

        for level in sorted(axes):
            x = BatchedVar(x, level)
    return x


class PauliSum:
    """Precompute masks once. Preserve the single-kernel fixed real path."""

    def __init__(self, codes: np.ndarray, weights: Any):
        self.count, self.n = codes.shape
        if self.n > 30:
            raise ValueError(
                "flat state length must fit signed int32 (at most 30 qubits)"
            )
        bits = 1 << np.arange(self.n - 1, -1, -1, dtype=np.int32)
        flip = ((codes == 1) | (codes == 2)) @ bits
        sign = (codes >= 2) @ bits
        phases = _Y_PHASES[np.count_nonzero(codes == 2, axis=1) % 4]
        if weights is None:
            weights = np.ones(self.count)
        self._initialize(np.stack((flip, sign), axis=1), phases, weights)

    @classmethod
    def _from_packed(
        cls,
        n: int,
        packed: Sequence[Tuple[int, int, int]],
        weights: Any,
        *,
        need_phases: bool = True,
        coeff_dtype: str = "complex128",
    ) -> "PauliSum":
        """Build an internal plan from validated automatic measurement terms."""
        plan = cls.__new__(cls)
        plan.count, plan.n = len(packed), n
        masks = np.array([(f, s) for f, s, _ in packed], dtype=np.int32)
        phases = _Y_PHASES[
            np.fromiter((p for _, _, p in packed), dtype=np.intp, count=plan.count)
        ]
        plan._initialize(
            masks, phases, weights, need_phases=need_phases, coeff_dtype=coeff_dtype
        )
        return plan

    def _initialize(
        self,
        masks: np.ndarray,
        phases: np.ndarray,
        weights: Any,
        *,
        need_phases: bool = True,
        coeff_dtype: str = "complex128",
    ) -> None:
        self.fixed: Optional[_PauliProduct] = None
        self.weights: Optional[Tensor] = None
        self._complex_host_weights = False
        with jt.no_grad():
            self.masks = jt.array(masks, dtype="int32")
            self.phases = jt.array(phases, dtype="complex128") if need_phases else None
        if weights is None:
            return
        if isinstance(weights, JITTOR_TENSOR_TYPES):
            self.weights = self._check_weights(weights)
            return
        w = np.asarray(weights)
        if (
            w.ndim < 1
            or not w.size
            or w.shape[-1] != self.count
            or w.dtype.kind not in "iufc"
            or not np.isfinite(w).all()
        ):
            raise ValueError("expected one finite numeric weight per Pauli string")
        self._complex_host_weights = bool(np.iscomplexobj(w))
        with jt.no_grad():
            if w.ndim == 1 and not np.any(w.imag):
                self.fixed = _PauliProduct(
                    self.masks, jt.array(w.real * phases, dtype=coeff_dtype)
                )
            else:
                self.weights = jt.array(
                    w, dtype="complex128" if np.iscomplexobj(w) else "float64"
                )

    def _check_weights(self, w: Tensor) -> Tensor:
        if not isinstance(w, JITTOR_TENSOR_TYPES) or str(w.dtype) not in (
            "float32",
            "float64",
            "complex64",
            "complex128",
        ):
            raise TypeError("expected floating or complex Jittor weights")
        if not w.shape or w.shape[-1] != self.count or any(d == 0 for d in w.shape):
            raise ValueError("expected weights of shape (..., number of Pauli strings)")
        return w

    def _state(self, psi: Tensor) -> Tensor:
        if not isinstance(psi, JITTOR_TENSOR_TYPES) or str(psi.dtype) not in (
            "complex64",
            "complex128",
        ):
            raise TypeError("expected a complex64 or complex128 Jittor state")
        if tuple(psi.shape) not in ((1 << self.n,), (2,) * self.n):
            raise ValueError(
                f"expected a flat or rank-{self.n} state for {self.n} qubits"
            )
        return psi.reshape((-1,))

    def apply(self, psi: Tensor, weights: Optional[Tensor] = None) -> Tensor:
        state, axes = _unpack(self._state(psi))
        w = self.weights if weights is None else self._check_weights(weights)
        if w is None:
            assert self.fixed is not None
            result = self.fixed(state.reshape((-1,)) if axes else state)
            return _wrap(
                result.reshape(tuple(state.shape[:-1]) + tuple(psi.shape)), axes
            )
        batch = tuple(w.shape[:-1])
        w, w_axes = _unpack(w)
        levels = {**axes, **w_axes}
        order = sorted(levels)
        shape = tuple(levels[i] for i in order) + batch
        xshape = (
            tuple(axes.get(i, 1) for i in order) + (1,) * len(batch) + (1 << self.n,)
        )
        wshape = tuple(w_axes.get(i, 1) for i in order) + batch + (self.count,)
        x = acl_complex_expand(state.reshape(xshape), shape + (1 << self.n,))
        w = acl_complex_expand(
            w.cast(state.dtype).reshape(wshape), shape + (self.count,)
        )
        result = _WeightedProduct(self)(
            x.reshape((-1, 1 << self.n)), w.reshape((-1, self.count))
        )
        return _wrap(result.reshape(shape + tuple(psi.shape)), levels)

    def moments(self, psi: Tensor) -> Tensor:
        """Return one real expectation per string in the original order."""
        state, axes = _unpack(self._state(psi))
        moments = _PauliOverlaps(self)(state.reshape((-1, 1 << self.n)))
        return _wrap(moments.reshape(tuple(state.shape[:-1]) + (self.count,)), axes)

    def measure(self, psi: Tensor, weights: Optional[Tensor] = None) -> Tensor:
        w = self.weights if weights is None else self._check_weights(weights)
        if w is None:
            assert self.fixed is not None
            state, axes = _unpack(self._state(psi))
            energy = _FixedPauliExpectation(self.fixed)(
                state.reshape((-1, 1 << self.n))
            )
            if self._complex_host_weights:
                energy = energy.cast(psi.dtype)
            return _wrap(energy.reshape(tuple(state.shape[:-1])), axes)
        moments = self.moments(psi)
        dtype = psi.dtype if "complex" in str(w.dtype) else moments.dtype
        return _sum_terms(w.cast(dtype) * moments, -1)

    def _density(self, rho: Tensor) -> Tuple[Tensor, dict]:
        if not 0 < self.n <= 15:
            raise ValueError("density measurements require 1 to 15 qubits")
        if not isinstance(rho, JITTOR_TENSOR_TYPES) or str(rho.dtype) not in (
            "complex64",
            "complex128",
        ):
            raise TypeError("expected a complex64 or complex128 density matrix")
        size = 1 << self.n
        if tuple(rho.shape) not in ((size, size), (2,) * (2 * self.n)):
            raise ValueError(f"expected a density matrix for {self.n} qubits")
        state, axes = _unpack(rho)
        return state.reshape((-1, size, size)), axes

    def moments_dm(self, rho: Tensor) -> Tensor:
        """Return complex Tr(P_t rho) in the original string order."""
        state, axes = self._density(rho)
        values = _DMPauliExpectation(self, True)(state)
        batch = tuple(axes[i] for i in sorted(axes))
        return _wrap(values.reshape(batch + (self.count,)), axes)

    def measure_dm(
        self, rho: Tensor, weights: Optional[Tensor] = None, *, real_only: bool = False
    ) -> Tensor:
        """Measure a square or qubit-shaped density matrix without assuming Hermiticity.

        With real_only, project the weighted trace onto its real part.
        """
        state, axes = self._density(rho)
        w = self.weights if weights is None else self._check_weights(weights)
        measure = _DMPauliExpectation(self, False, real_only=real_only)
        if w is None:
            values = measure(state)
        else:
            physical, weight_axes = _unpack(w)
            if len(w.shape) != 1 or (weight_axes and weight_axes != axes):
                # Independent coefficient batches: broadcast the small moments
                # vector, never the quadratic density matrix.
                values = _sum_terms(w.cast(rho.dtype) * self.moments_dm(rho), -1)
                return values.real if real_only else values
            values = measure(
                state, physical.cast(state.dtype).reshape((-1, self.count))
            )
        return _wrap(values.reshape(tuple(axes[i] for i in sorted(axes))), axes)


def pauli_string_to_coo(codes: Any, weight: Optional[Any] = None) -> Any:
    """Build one weighted Pauli string as a COO matrix, like ``PauliString2COO``.

    TensorCircuit's ``ps2coo_core`` computes the Y phase as a complex tensor
    power, which Jittor cannot evaluate. Its only Jittor caller,
    ``PauliStringSum2COO``, reads the result back to NumPy immediately, so the
    indices and exact phases are built on the host.
    """
    from tensorcircuit import backend, cons

    # PauliStringSum2COO passes the codes through num_to_tensor, which uses
    # the complex default dtype.
    codes = np.real(_host(backend, codes)).astype(np.int64).reshape(-1)
    nqubits = codes.size
    bits = np.left_shift(1, np.arange(nqubits - 1, -1, -1, dtype=np.int64))
    flip_x = int(bits[codes == 1].sum())
    flip_y = int(bits[codes == 2].sum())
    flip_z = int(bits[codes == 3].sum())

    size = 1 << nqubits
    rows = np.arange(size, dtype=np.int64)
    cols = rows ^ flip_x ^ flip_y
    masked = rows & (flip_y | flip_z)
    parity = np.zeros(size, dtype=np.int64)
    for shift in range(nqubits):
        parity ^= (masked >> shift) & 1
    phase = _Y_PHASES[bin(flip_y).count("1") % 4]

    scale = 1.0 if weight is None else np.asarray(_host(backend, weight)).item()
    values = ((1 - 2 * parity) * phase * scale).astype(cons.dtypestr)
    return backend.coo_sparse_matrix(
        indices=np.stack([rows, cols], axis=1), values=values, shape=(size, size)
    )


def _host(backend: Any, value: Any) -> Any:
    return backend.numpy(value) if backend.is_tensor(value) else value
