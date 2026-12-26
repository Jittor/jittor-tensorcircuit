"""First-order complex SVD reconstruction adjoints with an analytic oracle.

Backend SVD maps its pivot-axis operation through the default native vmap.
The direct Jittor cases exercise matrix-batched ``jt.linalg.svd``.
"""

import jittor as jt
import numpy as np
import pytest
from jittor.vmap import BatchedVar


def _nondegenerate_input(shape, dtype):
    rng = np.random.default_rng(924)
    m, n = shape[-2:]
    k = min(m, n)

    def orthonormal(rows):
        dimensions = shape[:-2] + (rows, k)
        values = rng.normal(size=dimensions) + 1j * rng.normal(size=dimensions)
        return np.linalg.qr(values, mode="reduced")[0]

    left, right = orthonormal(m), orthonormal(n)
    singular_values = np.linspace(2.5, 0.75, k)
    matrix = ((left * singular_values) @ right.conj().swapaxes(-1, -2)).astype(dtype)
    weights = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    actual_singular_values = np.linalg.svd(matrix, compute_uv=False)
    assert np.all(actual_singular_values > 0.5)
    assert np.all(np.abs(np.diff(actual_singular_values, axis=-1)) > 0.5)
    return matrix, weights


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize(
    "shape",
    [(3, 3), (4, 2), (2, 4), (2, 4, 2)],
    ids=["square", "tall", "wide", "batched-tall"],
)
@pytest.mark.parametrize("implementation", ["backend", "native"])
def test_complex_svd_joint_reconstruction_gradient(
    jittorb, jittor_device, dtype, shape, implementation
):
    matrix, weights = _nondegenerate_input(shape, dtype)
    x = jittorb.convert_to_tensor(matrix)
    p = jittorb.convert_to_tensor(weights)
    calls = []
    if implementation == "native":
        factorize = jt.linalg.svd
    else:

        def factorize(argument):
            calls.append(isinstance(argument, BatchedVar))
            u, s, vh, _ = jittorb.svd(argument, pivot_axis=1)
            return u, s, vh

        if len(shape) > 2:
            factorize = jittorb.vmap(factorize)

    def loss(argument):
        u, s, vh = factorize(argument)
        reconstruction = jittorb.matmul(u * s.unsqueeze(-2), vh)
        value = jittorb.sum(jittorb.real(reconstruction * jittorb.conj(p)))
        return value, (reconstruction, u, s, vh)

    (value, auxiliary), gradient = jittorb.value_and_grad(loss, has_aux=True)(x)
    if implementation == "backend":
        assert calls == [len(shape) > 2]
    reconstruction, u, s, vh = auxiliary
    # Materialize and check the actual device before any numpy() host fetch.
    location = "device" if jittor_device in ("cuda", "acl") else "cpu"
    for tensor in (x, p, u, s, vh, reconstruction, value, gradient):
        tensor.sync()
        assert tensor.location() == location
    for tensor in (u, s, vh, reconstruction, gradient):
        assert jittorb.dtype(tensor) == dtype
    real_dtype = "float32" if dtype == "complex64" else "float64"
    assert jittorb.dtype(value) == real_dtype
    assert tuple(value.shape) == ()
    assert tuple(reconstruction.shape) == tuple(gradient.shape) == shape
    k = min(shape[-2:])
    assert tuple(u.shape) == shape[:-2] + (shape[-2], k)
    assert tuple(s.shape) == shape[:-2] + (k,)
    assert tuple(vh.shape) == shape[:-2] + (k, shape[-1])

    tolerance = 2e-5 if dtype == "complex64" else 2e-10
    np.testing.assert_allclose(
        jittorb.numpy(reconstruction), matrix, atol=tolerance, rtol=tolerance
    )
    expected_value = np.sum(np.real(matrix * np.conj(weights)))
    np.testing.assert_allclose(
        jittorb.numpy(value), expected_value, atol=tolerance, rtol=tolerance
    )
    # Re< (U*S)@Vh, P > == Re< A, P >, so the input cotangent is P.
    # U, S and Vh must all stay on the graph to retain the joint phase term.
    np.testing.assert_allclose(
        jittorb.numpy(gradient), weights, atol=tolerance, rtol=tolerance
    )
