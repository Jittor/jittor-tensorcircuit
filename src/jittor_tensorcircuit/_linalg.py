"""Linear algebra and regularized QR differentiation."""

from contextvars import ContextVar
from functools import reduce, wraps
from operator import index as integer_index, mul
from typing import Any, Callable, List, Optional, Tuple, Type, Union

import jittor as jt
import numpy as np
from tensorcircuit.backends.abstract_backend import ExtendedBackend
from tensornetwork.backends.abstract_backend import AbstractBackend

from ._acl import (
    _dense,
    acl_cpu,
    acl_complex_abs,
    acl_matmul,
    acl_transpose,
    is_acl_tensors,
    is_actual_cuda,
)
from ._native_vmap import align_batched, is_batched_var, unwrap_batched, wrap_batched
from ._types import Tensor

# TensorCircuit's PyTorch backend (pytorch_ops.torchqr_grad) clamps tiny R
# diagonals to this value in the QR backward pass.
_QR_EPSILON = 1e-8
_replay_qr = ContextVar("jittor_regularize_qr", default=False)


def install_acl_linalg() -> None:
    """Keep direct Jittor calls and the backend on the same ACL AD path."""

    def adapt(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def scoped(x: Tensor, *args: Any, **kwargs: Any) -> Any:
            if not is_acl_tensors((x,)):
                return fn(x, *args, **kwargs)

            def run(a: Tensor) -> Any:
                # Real eig otherwise uses the legacy float32 ComplexNumber
                # constructor, silently narrowing float64 before LAPACK.
                if fn.__name__ == "eig" and str(a.dtype) in ("float32", "float64"):
                    a = a.cast(
                        "complex128" if str(a.dtype) == "float64" else "complex64"
                    )
                return fn(a, *args, **kwargs)

            result = acl_cpu(run, x)
            if fn.__name__ == "svd" and isinstance(result, tuple):
                return jt.linalg.SVD(*result)
            return result

        return scoped

    solve = jt.linalg.solve

    @wraps(solve)
    def scoped_solve(a: Tensor, b: Tensor) -> Tensor:
        return acl_cpu(solve, a, b)

    jt.linalg.solve = scoped_solve
    for name in ("qr", "svd", "eigh", "eig", "inv", "cholesky", "matrix_exp", "det"):
        setattr(jt.linalg, name, adapt(getattr(jt.linalg, name)))


def _acl_saved_vjp(fn: Callable[..., Tensor], *args: Optional[Tensor]) -> Tensor:
    """Use the saved factors, never a fresh decomposition, for replay VJPs."""
    tensors = [x for x in args if x is not None]
    device = jt.core.dispatch_context(tensors)[1]
    for x in tensors:
        x.sync()
    with jt.flag_scope(use_acl=0):
        result = fn(*(x.cpu().detach() if x is not None else None for x in args))
        result.sync()
    return result.to_device(device)._set_first_order_only()


def _unit_phase(values: Tensor) -> Tensor:
    """Return z / |z|, using one as the phase of an exact zero."""
    values, levels = unwrap_batched(values)
    if is_acl_tensors([values]):
        return wrap_batched(acl_cpu(_unit_phase, values), levels)
    magnitude = jt.abs(values)
    nonzero = magnitude != 0
    safe_magnitude = jt.where(nonzero, magnitude, jt.ones_like(magnitude))
    phases = values / safe_magnitude
    return wrap_batched(jt.where(nonzero, phases, jt.ones_like(values)), levels)


def _adjoint(matrix: Tensor) -> Tensor:
    return acl_transpose(jt.conj(matrix), (1, 0))


def _right_triangular_solve(x: Tensor, r: Tensor) -> Tensor:
    """Return ``x @ inverse(r).H`` for a nonsingular square ``r``."""
    if _replay_qr.get() and is_actual_cuda() and 0 < r.shape[0] <= 64 and x.shape[0]:
        # Only used in the first-order VJP, after clamping the diagonal.
        # Both native LU and TRSM read a status back during CUDA recording.
        # Each row can instead solve the small triangular system independently.
        return jt.code(
            x.shape,
            x.dtype,
            [x.contiguous(), jt.conj(r).contiguous()],
            cuda_src="""
            __global__ static void backsub(@ARGS_DEF) {
                @PRECALC
                int row = blockIdx.x * blockDim.x + threadIdx.x;
                if (row >= in0_shape0) return;
                for (int j = in0_shape1 - 1; j >= 0; --j) {
                    auto value = @in0(row,j);
                    for (int k = j + 1; k < in0_shape1; ++k)
                        value = value - @in1(j,k) * @out(row,k);
                    @out(row,j) = value / @in1(j,j);
                }
            }
            backsub<<<(in0_shape0+63)/64,64>>>(@ARGS);
            """,
        )
    return _adjoint(jt.linalg.solve(r, _adjoint(x)))


def _matrix_code(inputs: List[Tensor], body: str, *, inverse: bool = False) -> Any:
    """Run one thread per matrix entry, optionally emitting a diagonal vector."""
    matrix = inputs[0]
    cpu = """
    for (int i = 0; i < out0_shape0; ++i)
        for (int j = 0; j < out0_shape1; ++j) {
            BODY
        }
    """
    cuda = """
    __global__ static void project(@ARGS_DEF) {
        @PRECALC
        int t = blockDim.x * blockIdx.x + threadIdx.x;
        int i = t / out0_shape1, j = t % out0_shape1;
        if (i < out0_shape0) {
            BODY
        }
    }
    if (out0_shape0 && out0_shape1)
        project<<<(out0_shape0*out0_shape1+127)/128,128>>>(@ARGS);
    """
    shapes = [matrix.shape]
    dtypes = [matrix.dtype]
    if inverse:
        shapes.append(inputs[1].shape)
        dtypes.append(inputs[1].dtype)
    return jt.code(
        shapes,
        dtypes,
        [x.contiguous() for x in inputs],
        cpu_src=cpu.replace("BODY", body),
        cuda_src=cuda.replace("BODY", body),
    )


def _replay_qr_grad(q: Tensor, r: Tensor, dq: Tensor, dr: Tensor) -> Tensor:
    complex_input = "complex" in str(r.dtype)
    magnitude = "jt_cabs(x)" if complex_input else "::fabs(x)"
    real_type = "float" if str(r.dtype) in ("float32", "complex64") else "double"
    (r,) = _matrix_code(
        [r],
        f"""
        const auto x = @in0(i,j);
        const {real_type} eps = {real_type}({_QR_EPSILON});
        @out0(i,j) = (i == j && {magnitude} < eps) ? in0_type(eps) : x;
    """,
    )
    # Combine projections before solving to avoid cancellation at low rank.
    m = acl_matmul(r, _adjoint(dr)) - acl_matmul(_adjoint(dq), q)
    copy_lower = (
        "i > j ? @in0(i,j) : (i < j ? jt_conj(@in0(j,i)) : in0_type(@in0(i,i).real))"
        if complex_input
        else "i >= j ? @in0(i,j) : @in0(j,i)"
    )
    (symmetric,) = _matrix_code([m], f"@out0(i,j) = {copy_lower};")
    return _right_triangular_solve(dq + acl_matmul(q, symmetric), r)


def _qr_grad_square_and_deep(q: Tensor, r: Tensor, dq: Tensor, dr: Tensor) -> Tensor:
    if _replay_qr.get():
        return _replay_qr_grad(q, r, dq, dr)
    size = r.shape[0]
    eye = jt.init.eye((size, size), str(r.dtype))
    diagonal = jt.diagonal(r)
    clamped = jt.where(
        jt.abs(diagonal) < _QR_EPSILON,
        jt.ones_like(diagonal) * _QR_EPSILON,
        diagonal,
    )
    r = r * (1 - eye) + eye * clamped.reshape((1, size))
    qdq = acl_matmul(_adjoint(q), dq)
    rdr = acl_matmul(r, _adjoint(dr))
    tril = jt.tril(qdq - _adjoint(qdq) + rdr - _adjoint(rdr))
    result = acl_matmul(q, dr + _right_triangular_solve(tril, r))
    result = result + _right_triangular_solve(dq - acl_matmul(q, qdq), r)
    if "complex" in str(q.dtype):
        diagonal_m = eye * (rdr - _adjoint(qdq))
        correction = diagonal_m - diagonal_m.real.cast(str(q.dtype))
        result = result + _right_triangular_solve(
            acl_matmul(q, _adjoint(correction)), r
        )
    return result


def _qr_grad(
    a: Optional[Tensor], q: Tensor, r: Tensor, dq: Tensor, dr: Tensor
) -> Tensor:
    """Port of TensorCircuit's ``torchqr_grad`` for reduced QR."""
    rows, columns = q.shape[0], r.shape[1]
    if rows >= columns:
        return _qr_grad_square_and_deep(q, r, dq, dr)
    u = r[:, :rows]
    dv, du = dr[:, rows:], dr[:, :rows]
    if _replay_qr.get():
        dy = acl_matmul(q, dv)
        dx = _qr_grad_square_and_deep(
            q, u, dq - acl_matmul(dy, _adjoint(r[:, rows:])), du
        )
        return jt.concat([dx, dy], dim=1)
    assert a is not None
    y = a[:, rows:]
    dx = _qr_grad_square_and_deep(q, u, dq + acl_matmul(y, _adjoint(dv)), du)
    return jt.concat([dx, acl_matmul(q, dv)], dim=1)


class _RegularizedQR(jt.Function):  # type: ignore[misc]
    """Reduced QR with TensorCircuit's regularized first-order backward."""

    def execute(self, a: Tensor) -> Tuple[Tensor, Tensor]:
        q, r = jt.linalg.qr(a)
        self.replay = _replay_qr.get()
        save_input = not self.replay and a.shape[0] < a.shape[1]
        self.saved = (a.detach() if save_input else None, q.detach(), r.detach())
        return q, r

    def grad(self, dq: Optional[Tensor], dr: Optional[Tensor]) -> Tensor:
        a, q, r = self.saved
        # Saved factors are detached: this regularized branch is first-order
        # only. Propagate the core's guard instead of silently returning a
        # disconnected zero on a second backward.
        # Backward may run after the forward capture context has exited.
        token = _replay_qr.set(self.replay)
        try:
            if is_acl_tensors((q,)):
                return _acl_saved_vjp(self._vjp, a, q, r, dq, dr)
            return self._vjp(a, q, r, dq, dr)._set_first_order_only()
        finally:
            _replay_qr.reset(token)

    @staticmethod
    def _vjp(a: Tensor, q: Tensor, r: Tensor, dq: Tensor, dr: Tensor) -> Tensor:
        # Construct missing cotangents on the VJP provider. A complex
        # zeros_like on ACL would dispatch an unsupported scalar Expand.
        dq = jt.zeros_like(q) if dq is None else dq
        dr = jt.zeros_like(r) if dr is None else dr
        return _qr_grad(a, q, r, dq, dr)


def _needs_grad(tensor: Tensor) -> bool:
    # Jittor's reshape can lose the input's stop_grad flag.
    return (
        isinstance(tensor, jt.Var)
        and not jt.flags.no_grad
        and not tensor.is_stop_grad()
    )


def _qr_matrix(matrix: Tensor, needs_grad: bool) -> Tuple[Tensor, Tensor]:
    if is_acl_tensors((matrix,)):
        if is_batched_var(matrix):
            return jt.linalg.qr(matrix)
        # RQ supplies an adjoint view. Materialize before the custom
        # Function tapes its input, while the stride metadata is live.
        matrix = _dense(matrix)
    if not needs_grad:
        return jt.linalg.qr(matrix)
    if _replay_qr.get():
        # Recompute the clamp on device on every replay, even if the rank
        # differs from the matrix used to trace the step.
        return _RegularizedQR.apply(matrix)
    q, r = jt.linalg.qr(matrix)

    # The native backward solves with R and fails on rank-deficient input;
    # the PyTorch backend clamps tiny diagonals instead. Both agree otherwise,
    # so only rank-deficient inputs leave the native higher-order path.
    def needs_clamp(t: Tensor) -> Tensor:
        return (jt.abs(jt.diagonal(t)) < _QR_EPSILON).any()

    if not bool(acl_cpu(needs_clamp, r).item()):
        return q, r
    return _RegularizedQR.apply(matrix)


def _svd_core(
    left: Tensor, s: Tensor, right: Tensor, ds: Tensor, tol: Tensor
) -> Tuple[Tensor, Tensor]:
    """Form the reduced VJP core and guarded inverse in one pass."""
    complex_input = "complex" in str(left.dtype)
    diagonal = (
        "in0_type(@in3(i), @in0(i,i).imag * inv / 2 - @in2(i,i).imag * inv / 2)"
        if complex_input
        else "@in3(i)"
    )
    # The gap test is on the singular values themselves. Factoring the
    # difference of squares avoids cancellation at close, large values.
    body = """
        const auto si = @in1(i), sj = @in1(j);
        const auto tol = @in4(0);
        if (i == j) {
            const auto inv = si > tol ? in1_type(1) / si : in1_type(0);
            @out1(i) = inv;
            @out0(i,j) = DIAGONAL;
        } else if (::fabs(sj - si) > tol) {
            const auto f = in0_type(in1_type(1) / ((sj - si) * (sj + si)));
            const auto a = @in0(i,j) - CONJ(@in0(j,i));
            const auto b = @in2(i,j) - CONJ(@in2(j,i));
            @out0(i,j) = (f * a) * in0_type(sj) + in0_type(si) * (f * b);
        } else {
            @out0(i,j) = in0_type(0);
        }
    """.replace(
        "CONJ", "jt_conj" if complex_input else ""
    ).replace(
        "DIAGONAL", diagonal
    )
    core, inverse = _matrix_code([left, s, right, ds, tol], body, inverse=True)
    return core, inverse


class _FirstOrderSVD(jt.Function):  # type: ignore[misc]
    """Capture-only reduced SVD. Truncation happens after this function."""

    def execute(self, a: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        u, s, vh = jt.linalg.svd(a, full_matrices=False)
        # The native degeneracy test needs the original reconstruction residual.
        self.saved = a.detach(), u.detach(), s.detach(), vh.detach()
        return u, s, vh

    def grad(
        self, du: Optional[Tensor], ds: Optional[Tensor], dvh: Optional[Tensor]
    ) -> Tensor:
        if is_acl_tensors((self.saved[0],)):
            return _acl_saved_vjp(self._vjp, *self.saved, du, ds, dvh)
        return self._vjp(*self.saved, du, ds, dvh)

    @staticmethod
    def _vjp(
        a: Tensor,
        u: Tensor,
        s: Tensor,
        vh: Tensor,
        du: Optional[Tensor],
        ds: Optional[Tensor],
        dvh: Optional[Tensor],
    ) -> Tensor:
        from jittor.linalg.decompositions import _resolution

        if "complex" in str(s.dtype):
            s = s.real
        if ds is None:
            ds = jt.zeros_like(s)
        elif "complex" in str(ds.dtype):
            ds = ds.real
        k = s.shape[0]
        # A = U^H dU, B = V^H dV. The two diagonal phases have opposite signs.
        left = (
            acl_matmul(_adjoint(u), du)
            if du is not None
            else jt.zeros((k, k), dtype=u.dtype)
        )
        right = (
            acl_matmul(vh, _adjoint(dvh)) if dvh is not None else jt.zeros_like(left)
        )
        core, inverse = _svd_core(left, s, right, ds, _resolution(a, u, s, vh))
        da = acl_matmul(acl_matmul(u, core), vh)
        if du is not None and u.shape[0] > k:
            projected = du - acl_matmul(u, left)
            da = da + acl_matmul(projected * inverse.reshape((1, k)), vh)
        if dvh is not None and vh.shape[1] > k:
            projected = dvh - acl_matmul(_adjoint(right), vh)
            da = da + acl_matmul(u * inverse.reshape((1, k)), projected)
        return da._set_first_order_only()


class _LinearAlgebra(AbstractBackend, ExtendedBackend):
    def svd(
        self,
        tensor: Tensor,
        pivot_axis: int = -1,
        max_singular_values: Optional[int] = None,
        max_truncation_error: Optional[float] = None,
        relative: Optional[bool] = False,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        if max_truncation_error is not None and is_batched_var(tensor):
            raise NotImplementedError(
                "svd(max_truncation_error=...) has data-dependent output shapes "
                "under native vmap"
            )
        left_dims = tuple(tensor.shape[:pivot_axis])
        right_dims = tuple(tensor.shape[pivot_axis:])
        use_first_order = _replay_qr.get() and _needs_grad(tensor)
        matrix = tensor.reshape((reduce(mul, left_dims), reduce(mul, right_dims)))
        if use_first_order:
            if is_acl_tensors((matrix,)):
                matrix = _dense(matrix)
            u, s, vh = _FirstOrderSVD.apply(matrix)
        else:
            u, s, vh = jt.linalg.svd(matrix, full_matrices=False)
        singular_value_limit = int(s.shape[0])
        if max_singular_values is not None:
            singular_value_limit = min(max_singular_values, singular_value_limit)
        if max_truncation_error is None:
            error_limit = singular_value_limit
        elif is_acl_tensors((s,)):
            # Only the truncation count is data-dependent. Keep every
            # retained and discarded singular value on the original tape.
            values = np.abs(self.numpy(s))
            errors = np.sqrt(np.cumsum(np.square(values[::-1])))
            limit = max_truncation_error * (values[0] if relative else 1)
            error_limit = int(np.count_nonzero(errors > limit))
        else:
            magnitudes = acl_complex_abs(s)
            truncation_errors = jt.sqrt(
                jt.cumsum((magnitudes * magnitudes)[::-1], dim=0)
            )
            threshold: Any = max_truncation_error
            if relative:
                threshold = threshold * magnitudes[0]
            error_limit = int(jt.sum(truncation_errors > threshold).item())
        keep = min(singular_value_limit, error_limit)
        if is_acl_tensors([matrix]):
            # SliceV2 rejects complex factors, and a zero-length discarded
            # spectrum can trigger an asynchronous device error. Slice the
            # physical factors on the host without touching any batch axes.
            s_rest = acl_cpu(lambda t: t[..., keep:], s)
            if keep < int(s.shape[0]):
                u = acl_cpu(lambda t: t[..., :keep], u)
                s = acl_cpu(lambda t: t[..., :keep], s)
                vh = acl_cpu(lambda t: t[..., :keep, :], vh)
            return (
                u.reshape(left_dims + (keep,)),
                s,
                vh.reshape((keep,) + right_dims),
                s_rest,
            )
        s_rest = s[keep:]
        u = u[:, :keep].reshape(left_dims + (keep,))
        s = s[:keep]
        vh = vh[:keep, :].reshape((keep,) + right_dims)
        return u, s, vh, s_rest

    def qr(
        self,
        tensor: Tensor,
        pivot_axis: int = -1,
        non_negative_diagonal: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        left_dims = tuple(tensor.shape[:pivot_axis])
        right_dims = tuple(tensor.shape[pivot_axis:])
        needs_grad = _needs_grad(tensor)
        matrix = tensor.reshape((reduce(mul, left_dims), reduce(mul, right_dims)))
        q, r = _qr_matrix(matrix, needs_grad)
        if non_negative_diagonal:
            phases = _unit_phase(self.diagonal(r))
            q = q * phases
            r = jt.conj(phases).reshape((-1, 1)) * r
        center = q.shape[1]
        return q.reshape(left_dims + (center,)), r.reshape((center,) + right_dims)

    def rq(
        self,
        tensor: Tensor,
        pivot_axis: int = -1,
        non_negative_diagonal: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        left_dims = tuple(tensor.shape[:pivot_axis])
        right_dims = tuple(tensor.shape[pivot_axis:])
        needs_grad = _needs_grad(tensor)
        matrix = tensor.reshape((reduce(mul, left_dims), reduce(mul, right_dims)))
        qh, rh = _qr_matrix(_adjoint(matrix), needs_grad)
        if non_negative_diagonal:
            phases = _unit_phase(self.diagonal(rh))
            qh = qh * phases
            rh = jt.conj(phases).reshape((-1, 1)) * rh
        r = _adjoint(rh)
        q = _adjoint(qh)
        center = r.shape[1]
        return r.reshape(left_dims + (center,)), q.reshape((center,) + right_dims)

    def norm(self, tensor: Tensor) -> Tensor:
        # torch.norm flattens every axis; jt.norm reduces only dim=-1.
        physical, levels = unwrap_batched(tensor)
        batch = tuple(physical.shape[: len(levels)])
        if is_acl_tensors([physical]):
            if str(physical.dtype) == "complex64":
                physical = jt.nn.view_as_real(physical)
            elif str(physical.dtype) in ("float64", "complex128"):
                flat = physical.reshape(batch + (-1,))
                return wrap_batched(acl_cpu(jt.norm, flat), levels)
        return wrap_batched(jt.norm(physical.reshape(batch + (-1,)), dim=-1), levels)

    def eigh(self, matrix: Tensor) -> Tuple[Tensor, Tensor]:
        if is_acl_tensors((matrix,)):
            return acl_cpu(self.eigh, matrix)
        # Jittor folds the backward into the lower triangle. Projecting onto
        # the promised Hermitian input space preserves the forward value and
        # maps that cotangent to PyTorch's full Hermitian gradient convention.
        matrix = (matrix + jt.conj(matrix).transpose(-1, -2)) * 0.5
        eigenvalues, eigenvectors = jt.linalg.eigh(matrix)
        if "complex" in self.dtype(matrix):
            eigenvalues = self.real(eigenvalues)
        return eigenvalues, eigenvectors

    def eigsh_lanczos(
        self,
        A: Callable[..., Tensor],
        args: Optional[List[Tensor]] = None,
        initial_state: Optional[Tensor] = None,
        shape: Optional[Tuple[int, ...]] = None,
        dtype: Optional[Type[np.number]] = None,
        num_krylov_vecs: int = 20,
        numeig: int = 1,
        tol: float = 1e-8,
        delta: float = 1e-8,
        ndiag: int = 20,
        reorthogonalize: bool = False,
    ) -> Tuple[Tensor, List[Tensor]]:
        operator_args = [] if args is None else args
        if num_krylov_vecs < numeig:
            raise ValueError("`num_krylov_vecs` must be at least `numeig`")
        if numeig > 1 and not reorthogonalize:
            raise ValueError(
                "`reorthogonalize=True` is required when `numeig` is greater than 1"
            )
        if initial_state is None:
            if shape is None or dtype is None:
                raise ValueError(
                    "`shape` and `dtype` are required when `initial_state` is absent"
                )
            initial_state = self.randn(shape, dtype)
        if not isinstance(initial_state, jt.Var):
            raise TypeError(
                f"Expected a Jittor Var initial state, got {type(initial_state)!r}"
            )

        vector = self.convert_to_tensor(initial_state)
        initial_norm = self.norm(vector)
        if float(np.asarray(self.numpy(initial_norm)).item()) < delta:
            raise ValueError("`initial_state` must have non-zero norm")
        vector = vector / initial_norm

        krylov_vectors: List[Tensor] = []
        diagonal: List[Tensor] = []
        off_diagonal: List[Tensor] = []
        old_eigenvalues: Optional[Tensor] = None

        def tridiagonal() -> Tensor:
            diagonal_tensor = self.stack(diagonal)
            result = self.diagflat(diagonal_tensor)
            if len(off_diagonal) > 1:
                off_tensor = self.stack(off_diagonal[1:])
                result = result + self.diagflat(off_tensor, 1)
                result = result + self.diagflat(self.conj(off_tensor), -1)
            return result

        for iteration in range(num_krylov_vecs):
            vector_norm = self.norm(vector)
            if float(np.asarray(self.numpy(vector_norm)).item()) < delta:
                break
            vector = vector / vector_norm

            if reorthogonalize:
                for previous in krylov_vectors:
                    overlap = self.sum(
                        self.conj(previous).reshape((-1,)) * vector.reshape((-1,))
                    )
                    vector = vector - overlap * previous
                corrected_norm = self.norm(vector)
                if float(np.asarray(self.numpy(corrected_norm)).item()) < delta:
                    break
                vector = vector / corrected_norm

            off_diagonal.append(vector_norm)
            krylov_vectors.append(vector)
            operated = A(vector, *operator_args)
            if tuple(operated.shape) != tuple(vector.shape):
                raise ValueError("Lanczos operator output shape must match its input")
            diagonal.append(
                self.sum(self.conj(vector).reshape((-1,)) * operated.reshape((-1,)))
            )

            if iteration > 0 and iteration % ndiag == 0 and len(diagonal) >= numeig:
                eigenvalues, _ = self.eigh(tridiagonal())
                if old_eigenvalues is not None:
                    change = self.norm(eigenvalues[:numeig] - old_eigenvalues[:numeig])
                    if float(np.asarray(self.numpy(change)).item()) < tol:
                        break
                old_eigenvalues = eigenvalues[:numeig]

            residual = operated - vector * diagonal[-1]
            if len(krylov_vectors) > 1:
                residual = residual - krylov_vectors[-2] * off_diagonal[-1]
            vector = residual

        if not diagonal:
            raise ValueError("Lanczos iteration did not produce a Krylov basis")
        eigenvalues, coefficients = self.eigh(tridiagonal())
        eigenvectors = []
        for eigenvector_index in range(min(numeig, len(diagonal))):
            state = self.zeros(initial_state.shape, dtype=self.dtype(initial_state))
            for basis_index, basis in enumerate(krylov_vectors):
                state = state + basis * coefficients[basis_index, eigenvector_index]
            eigenvectors.append(state / self.norm(state))
        return eigenvalues[:numeig], eigenvectors

    def inv(self, matrix: Tensor) -> Tensor:
        return jt.linalg.inv(matrix)

    def diagflat(self, tensor: Tensor, k: int = 0) -> Tensor:
        physical, levels = unwrap_batched(tensor)
        if not levels:
            return jt.diag(physical.reshape((-1,)), diagonal=k)
        k = integer_index(k)
        depth = len(levels)
        batch = tuple(physical.shape[:depth])
        flat = physical.reshape(batch + (-1,))
        size = int(flat.shape[-1]) + abs(k)
        row, column = f"i{depth}", f"i{depth + 1}"
        coordinates = [f"i{i}" for i in range(depth)]
        coordinates.append(row if k >= 0 else column)
        result = flat.reindex(
            batch + (size, size),
            coordinates,
            overflow_conditions=[f"{column} - {row} != ({k})"],
        )
        return wrap_batched(result, levels)

    def diagonal(
        self,
        tensor: Tensor,
        offset: int = 0,
        axis1: int = -2,
        axis2: int = -1,
    ) -> Tensor:
        physical, levels = unwrap_batched(tensor)
        if levels:
            ndim = len(tensor.shape)
            if not (-ndim <= axis1 < ndim and -ndim <= axis2 < ndim):
                raise ValueError("diagonal axis is out of range")
            axis1 = len(levels) + axis1 % ndim
            axis2 = len(levels) + axis2 % ndim
        result = jt.diagonal(physical, offset=offset, dim1=axis1, dim2=axis2)
        return wrap_batched(result, levels)

    def trace(
        self,
        tensor: Tensor,
        offset: int = 0,
        axis1: int = -2,
        axis2: int = -1,
    ) -> Tensor:
        return self.diagonal(tensor, offset, axis1, axis2).sum(dim=-1)

    def expm(self, a: Tensor) -> Tensor:
        if len(a.shape) < 2 or a.shape[-1] != a.shape[-2]:
            raise ValueError("`expm` requires square matrices in the last two axes")
        if is_acl_tensors((a,)):
            return acl_cpu(self.expm, a)

        # A single bound on every physical row gives a safe shared scale.
        a, levels = unwrap_batched(a)
        row_norms = self.sum(self.abs(a), axis=(-1,))
        norm_value = float(np.asarray(self.numpy(self.max(row_norms))).item())
        if not np.isfinite(norm_value):
            raise ValueError("`expm` requires finite matrix entries")
        scale = (
            max(0, int(np.ceil(np.log2(norm_value / 0.5)))) if norm_value > 0.5 else 0
        )
        scaled = a / float(2**scale)
        size = int(a.shape[-1])
        identity = self.eye(size, dtype=self.dtype(a))
        if len(a.shape) > 2:
            identity = identity.broadcast(tuple(a.shape))

        result = identity
        term = identity
        for order in range(1, 25):
            term = self.matmul(term, scaled) / float(order)
            result = result + term
        for _ in range(scale):
            result = self.matmul(result, result)
        return wrap_batched(result, levels)

    def lobpcg_standard(
        self,
        a: Union[Tensor, Callable[[Tensor], Tensor]],
        x0: Tensor,
        m: int = 100,
        tol: Optional[Union[Tensor, float]] = None,
    ) -> Tuple[Tensor, Tensor, Union[int, Tensor]]:
        """Solve densely, returning a tensor iteration count for mapped inputs."""
        del m, tol
        if callable(a):
            raise NotImplementedError(
                "JittorBackend dense LOBPCG fallback does not support callable "
                "linear operators."
            )
        matrix = self.to_dense(a) if self.is_sparse(a) else a
        if len(matrix.shape) != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("`lobpcg_standard` requires a square matrix")
        if len(x0.shape) != 2 or x0.shape[0] != matrix.shape[0]:
            raise ValueError("`x0` must have shape (matrix_size, eigenpair_count)")
        count = int(x0.shape[1])
        (matrix, _), levels, batch = align_batched(matrix, x0)
        eigenvalues, eigenvectors = self.eigh(matrix)
        depth = len(levels)
        if is_acl_tensors((eigenvalues, eigenvectors)):
            values = acl_cpu(lambda t: jt.flip(t[..., -count:], dim=depth), eigenvalues)
            vectors = acl_cpu(
                lambda t: jt.flip(t[..., -count:], dim=depth + 1), eigenvectors
            )
        else:
            values = jt.flip(eigenvalues[..., -count:], dim=depth)
            vectors = jt.flip(eigenvectors[..., -count:], dim=depth + 1)
        return (
            wrap_batched(values, levels),
            wrap_batched(vectors, levels),
            wrap_batched(jt.ones(batch, dtype="int32"), levels) if levels else 1,
        )

    def det(self, a: Tensor) -> Tensor:
        physical, levels = unwrap_batched(a)
        return wrap_batched(jt.linalg.det(physical), levels)

    def eigvalsh(self, a: Tensor) -> Tensor:
        eigenvalues, _ = self.eigh(a)
        return eigenvalues

    def solve(self, A: Tensor, b: Tensor, **kws: Any) -> Tensor:
        del kws
        return jt.linalg.solve(A, b)
