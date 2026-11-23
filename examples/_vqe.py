"""Shared two-qubit energy function for the VQE examples."""

import numpy as np
import tensorcircuit as tc

import jittor_tensorcircuit as jtc


INITIAL_ANGLES = np.array([0.4, -0.6], dtype=np.float32)


def make_problem():
    jtc.enable()
    backend = tc.set_backend("jittor")

    def energy(angles):
        circuit = tc.Circuit(2)
        circuit.rx(0, theta=angles[0])
        circuit.ry(1, theta=angles[1])
        circuit.cnot(0, 1)
        return backend.real(
            0.7 * circuit.expectation_ps(z=[1]) - 0.3 * circuit.expectation_ps(x=[1])
        )

    return backend, energy
