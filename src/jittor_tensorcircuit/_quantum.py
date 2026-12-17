"""Matrix-free Pauli measurements and TensorCircuit COO compatibility."""

from typing import Any, Optional, Sequence, Tuple

import jittor as jt
import numpy as np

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


def _product_kernel(state: Tensor, masks: Tensor, coefficients: Tensor) -> Tensor:
    # A flat offset preserves the batch index under XOR because all masks
    # act on the low n bits. Only the coefficients may vary across states.
    size = state.shape[0]
    _check_kernel_bounds(1, size, grid_blocks=(size + 255) // 256)
    cpu, cuda = _PAULI_CPU, _PAULI_CUDA
    if len(coefficients.shape) == 2:
        index = "@in2(i / (in0_shape0 / in2_shape0), t)"
        cpu, cuda = cpu.replace("@in2(t)", index), cuda.replace("@in2(t)", index)
    return jt.code(
        state.shape,
        state.dtype,
        [state, masks, coefficients],
        cpu_src=cpu,
        cuda_src=cuda,
    )


class _PauliProduct(jt.Function):  # type: ignore[misc]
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
        return self(cotangent)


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
    if not jt.flags.use_cuda:
        return 1
    return min((state_len + 255) // 256, max(1, 4096 // rows))


class _FixedPauliExpectation(jt.Function):  # type: ignore[misc]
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
        partials = jt.code(
            (batch, groups),
            "float32" if str(state.dtype) == "complex64" else "float64",
            [state, self.fixed.masks, coefficients],
            cpu_src=_EXPECTATION_CPU,
            cuda_src=_EXPECTATION_CUDA,
        )
        return partials.sum(dim=1)

    def grad(self, g: Tensor) -> Tensor:
        # Keep both the state and the incoming cotangent in the AD graph.
        product = self.fixed(self.state.reshape((-1,))).reshape(self.state.shape)
        scale = (g * 2).reshape((-1, 1)).cast(product.dtype)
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


class _WeightedProduct(jt.Function):  # type: ignore[misc]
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
        dx = self(g, jt.conj(self.weights))
        dw = _PauliOverlaps(self.plan)(self.state, g)
        return dx, dw


class _PauliOverlaps(jt.Function):  # type: ignore[misc]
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
        parts = jt.code(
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
        values = parts.sum(dim=2)
        return values.real if right is None else values

    def grad(self, g: Tensor) -> Any:
        product = _WeightedProduct(self.plan)
        if self.right is None:
            return product(self.left, g.cast(self.left.dtype)) * 2
        return product(self.right, jt.conj(g)), product(self.left, g)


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
        x = state.reshape(xshape).broadcast(shape + (1 << self.n,))
        w = w.cast(state.dtype).reshape(wshape).broadcast(shape + (self.count,))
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
        return (w.cast(dtype) * moments).sum(dim=-1)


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
