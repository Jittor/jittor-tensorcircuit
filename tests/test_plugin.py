import unittest

import numpy as np
import tensorcircuit as tc
from tensorcircuit.backends import backend_factory as tc_backend_factory
from tensornetwork.backends import backend_factory as tn_backend_factory

import jittor_tensorcircuit as jtc


class PluginTest(unittest.TestCase):
    def test_enable_is_idempotent_and_registers_both_factories(self):
        backend_type = jtc.enable()
        self.assertIs(jtc.enable(), backend_type)
        self.assertIs(tc_backend_factory._BACKENDS["jittor"], backend_type)
        self.assertIs(tn_backend_factory._BACKENDS["jittor"], backend_type)

    def test_circuit_value_and_gradient(self):
        jtc.enable()
        backend = tc.set_backend("jittor")
        params = backend.convert_to_tensor(
            np.array([[0.2, -0.4], [0.1, 0.3]], dtype=np.float32)
        )

        def loss(p):
            circuit = tc.Circuit(2)
            circuit.rx(0, theta=p[0, 0])
            circuit.rx(1, theta=p[0, 1])
            circuit.rz(0, theta=p[1, 0])
            circuit.rz(1, theta=p[1, 1])
            return backend.real(
                circuit.expectation((tc.gates.z(), [0]))
                + circuit.expectation((tc.gates.z(), [1]))
            )

        value, gradient = backend.value_and_grad(loss)(params)
        np.testing.assert_allclose(backend.numpy(value), 1.9011276, rtol=1e-5)
        np.testing.assert_allclose(
            backend.numpy(gradient),
            np.array(
                [[-0.19866933, 0.38941833], [0.0, 0.0]], dtype=np.float32
            ),
            atol=1e-5,
        )


if __name__ == "__main__":
    unittest.main()
