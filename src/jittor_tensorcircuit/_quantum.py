"""Matrix-free Pauli measurements and TensorCircuit COO compatibility."""

from typing import Any, Callable, Optional

import jittor as jt
import numpy as np

from ._types import Tensor

# (-1j) ** k for k = 0..3, the phase a Pauli string picks up from its Y factors.
_Y_PHASES = np.array([1.0, -1.0j, -1.0, 1.0j])


# Each output amplitude gathers one input per Pauli string. Only the final
# H|psi> is materialized, regardless of the number of measurement terms.
_PAULI_ROW = """
    in0_type total(0);
    for (int t = 0; t < in1_shape0; ++t) {
        const unsigned bits = i & @in1(t, 1);
        const auto term = @in2(t) * @in0(i ^ @in1(t, 0));
        total = (POPCOUNT(bits) & 1) ? total - term : total + term;
    }
    @out(i) = total;
"""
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
pauli_mvp<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS);
""".replace(
    "ROW_BODY", _PAULI_ROW.replace("POPCOUNT", "__popc")
)


class _PauliProduct(jt.Function):  # type: ignore[misc]
    def __init__(self, masks: Tensor, coefficients: Tensor):
        self.masks = masks
        self.coefficients = coefficients

    def execute(self, state: Tensor) -> Tensor:
        return jt.code(
            state.shape,
            state.dtype,
            [state, self.masks, self.coefficients.cast(state.dtype)],
            cpu_src=_PAULI_CPU,
            cuda_src=_PAULI_CUDA,
        )

    def grad(self, cotangent: Tensor) -> Tensor:
        # Real Pauli weights imply H† = H. Reapply the differentiable
        # operator so higher derivatives can follow the cotangent.
        return self(cotangent)


def build_pauli_expectation(
    codes: np.ndarray, weights: np.ndarray
) -> Callable[[Tensor], Tensor]:
    n = codes.shape[1]
    if n > 30:
        raise ValueError("flat state length must fit signed int32 (at most 30 qubits)")
    if np.any(weights.imag) or not np.isfinite(weights).all():
        raise ValueError("Pauli expectation requires finite real weights")
    bits = 1 << np.arange(n - 1, -1, -1, dtype=np.int32)
    # For row i, X/Y select column i xor flip, Y/Z supply the parity sign.
    flip = ((codes == 1) | (codes == 2)) @ bits
    sign = (codes >= 2) @ bits
    phases = _Y_PHASES[np.count_nonzero(codes == 2, axis=1) % 4]
    with jt.no_grad():
        product = _PauliProduct(
            jt.array(np.stack((flip, sign), axis=1), dtype="int32"),
            jt.array(weights.real * phases, dtype="complex128"),
        )

    def measure(psi: Tensor) -> Tensor:
        if not isinstance(psi, jt.Var) or str(psi.dtype) not in (
            "complex64",
            "complex128",
        ):
            raise TypeError("expected a complex64 or complex128 Jittor state")
        if tuple(psi.shape) not in ((1 << n,), (2,) * n):
            raise ValueError(f"expected a flat or rank-{n} state for {n} qubits")
        state = psi.reshape((-1,))
        return (jt.conj(state) * product(state)).real.sum()

    return measure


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
