"""Jittor replacements for TensorCircuit quantum helpers that need complex pow."""

from typing import Any, Optional

import numpy as np

# (-1j) ** k for k = 0..3, the phase a Pauli string picks up from its Y factors.
_Y_PHASES = np.array([1.0, -1.0j, -1.0, 1.0j])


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
