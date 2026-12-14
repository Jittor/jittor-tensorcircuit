"""Use a TenCirPauli 0.5 PauliOperator with Jittor. Requires optional tencirpauli."""

import jittor as jt
import numpy as np
import tensorcircuit as tc

import jittor_tensorcircuit as jtc


def from_operator(backend, operator):
    """Convert one fixed, nonempty Hermitian sum outside the training loop."""
    terms = operator.terms
    return backend.pauli_mvp(
        [term.word.to_codes() for term in terms], [term.coefficient for term in terms]
    )


if __name__ == "__main__":
    from tencirpauli import PauliOperator

    jtc.enable()
    jt.flags.use_cuda = int(jt.compiler.has_cuda)
    k = tc.set_backend("jittor")
    tc.set_dtype("complex128")
    operator = PauliOperator.from_strings([("XY", 0.25), ("ZI", -0.13), ("II", 0.4)])
    apply = from_operator(k, operator)
    state = np.array([0.5, -0.5j, 0.5j, -0.5], dtype=np.complex128)
    psi = k.convert_to_tensor(state)
    result = apply(psi)
    np.testing.assert_allclose(
        result.numpy(), operator.mvp(state), atol=1e-12, rtol=1e-12
    )
    print("Energy", (jt.conj(psi) * result).real.sum().item())
