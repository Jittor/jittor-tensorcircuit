"""Run deterministic TensorCircuit cases in the isolated PyTorch process."""

import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import subprocess
from typing import Any, Callable, Dict

import numpy as np
import tensorcircuit as tc
import torch
from contraction_reference import contraction_contract, contraction_errors
from cumsum_reference import cumsum_contract
from linalg_ad_reference import (
    entangled_circuit_hessian,
    native_linalg_higher_ad,
    native_solve_higher_ad,
)
from native_batch_reference import native_batch_circuit
from std_reference import sgd_dampening, std_stability
from tensor_reference import tensor_array_contract, tensor_conversion

SCHEMA_VERSION = 1


def _circuit_value_and_grad(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    params = backend.convert_to_tensor(inputs["params"], dtype="float32")

    def loss(values: Any) -> Any:
        circuit = tc.Circuit(2)
        circuit.rx(0, theta=values[0, 0])
        circuit.rx(1, theta=values[0, 1])
        circuit.rz(0, theta=values[1, 0])
        circuit.rz(1, theta=values[1, 1])
        return backend.real(
            circuit.expectation((tc.gates.z(), [0]))
            + circuit.expectation((tc.gates.z(), [1]))
        )

    value, gradient = backend.value_and_grad(loss)(params)
    return {
        "value": value.detach().cpu().numpy(),
        "gradient": gradient.detach().cpu().numpy(),
    }


def _broadcast(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    left = backend.convert_to_tensor(inputs["left"])
    tensor = backend.convert_to_tensor(inputs["tensor"])
    right = backend.convert_to_tensor(inputs["right"])
    return {
        "left": backend.broadcast_left_multiplication(left, tensor)
        .detach()
        .cpu()
        .numpy(),
        "right": backend.broadcast_right_multiplication(tensor, right)
        .detach()
        .cpu()
        .numpy(),
    }


def _complex_solve_gradient(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    matrix = backend.convert_to_tensor(inputs["matrix"], dtype="complex64")
    rhs = backend.convert_to_tensor(inputs["rhs"], dtype="complex64")

    def loss(a: Any, b: Any) -> Any:
        solution = backend.solve(a, b)
        return backend.sum(backend.abs(solution) ** 2)

    value, (gradient_matrix, gradient_rhs) = backend.value_and_grad(
        loss, argnums=(0, 1)
    )(matrix, rhs)
    return {
        "value": value.detach().cpu().numpy(),
        "gradient_matrix": gradient_matrix.detach().cpu().numpy(),
        "gradient_rhs": gradient_rhs.detach().cpu().numpy(),
    }


def _complex_spectral_values(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    matrix = backend.convert_to_tensor(inputs["matrix"], dtype="complex64")
    hermitian = backend.convert_to_tensor(inputs["hermitian"], dtype="complex64")
    _, singular_values, _, discarded = backend.svd(matrix, pivot_axis=1)
    eigenvalues, _ = backend.eigh(hermitian)
    return {
        "singular_values": singular_values.detach().cpu().numpy(),
        "discarded_singular_values": discarded.detach().cpu().numpy(),
        "eigenvalues": eigenvalues.detach().cpu().numpy(),
        "eigenvalues_only": backend.eigvalsh(hermitian).detach().cpu().numpy(),
    }


def _complex_eigh_gradients(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    hermitian = backend.convert_to_tensor(inputs["hermitian"], dtype="complex64")
    eigenvalue_weights = backend.convert_to_tensor(
        inputs["eigenvalue_weights"], dtype="float32"
    )
    eigenvector_weights = backend.convert_to_tensor(
        inputs["eigenvector_weights"], dtype="float32"
    )

    def combined_loss(matrix: Any) -> Any:
        eigenvalues, eigenvectors = backend.eigh(matrix)
        vector_probabilities = backend.real(eigenvectors * backend.conj(eigenvectors))
        return backend.sum(eigenvalues * eigenvalue_weights) + backend.sum(
            vector_probabilities * eigenvector_weights
        )

    def eigenvalue_loss(matrix: Any) -> Any:
        return backend.sum(backend.eigvalsh(matrix) * eigenvalue_weights)

    combined_value, combined_gradient = backend.value_and_grad(combined_loss)(hermitian)
    eigenvalue_value, eigenvalue_gradient = backend.value_and_grad(eigenvalue_loss)(
        hermitian
    )
    return {
        "combined_value": combined_value.detach().cpu().numpy(),
        "combined_gradient": combined_gradient.detach().cpu().numpy(),
        "eigenvalue_value": eigenvalue_value.detach().cpu().numpy(),
        "eigenvalue_gradient": eigenvalue_gradient.detach().cpu().numpy(),
    }


def _tensorcircuit_workflows(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    params = backend.convert_to_tensor(inputs["params"], dtype="float32")

    def dense_loss(values: Any) -> Any:
        circuit = tc.Circuit(3)
        circuit.rx(0, theta=values[0])
        circuit.cnot(0, 1)
        circuit.ry(2, theta=values[1])
        circuit.cnot(1, 2)
        return backend.real(circuit.expectation_ps(z=[0, 2]))

    def mps_loss(values: Any) -> Any:
        circuit = tc.MPSCircuit(3, split={"max_singular_values": 4})
        circuit.rx(0, theta=values[0])
        circuit.cnot(0, 1)
        circuit.ry(2, theta=values[1])
        circuit.cnot(1, 2)
        return backend.real(circuit.expectation_ps(z=[0, 2]))

    dense_value, dense_gradient = backend.value_and_grad(dense_loss)(params)
    mps_value, mps_gradient = backend.value_and_grad(mps_loss)(params)

    dense = tc.Circuit(3)
    mps = tc.MPSCircuit(3, split={"max_singular_values": 4})
    for circuit in (dense, mps):
        circuit.rx(0, theta=params[0])
        circuit.cnot(0, 1)
        circuit.ry(2, theta=params[1])
        circuit.cnot(1, 2)

    density_matrix = tc.DMCircuit(2, dminputs=inputs["density_matrix"])
    density_matrix.H(0)
    density_matrix.general_kraus(
        [
            np.sqrt(0.7) * tc.gates._i_matrix,
            np.sqrt(0.3) * tc.gates._x_matrix,
        ],
        1,
    )

    u1 = tc.U1Circuit(4, k=2, filled=[0, 1])
    u1.swap(1, 2)
    u1.rzz(0, 2, theta=params[0])

    outputs = {
        "dense_state": dense.state(),
        "dense_value": dense_value,
        "dense_gradient": dense_gradient,
        "mps_state": mps.state(),
        "mps_value": mps_value,
        "mps_gradient": mps_gradient,
        "dm_state": density_matrix.densitymatrix(),
        "dm_expectation": density_matrix.expectation_ps(z=[0]),
        "u1_state": u1.to_dense(),
        "u1_expectation": u1.expectation_ps(z=[0, 2]),
    }
    return {name: value.detach().cpu().numpy() for name, value in outputs.items()}


def _common_gate_circuit(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    params = backend.convert_to_tensor(inputs["params"], dtype="float32")

    def build(values: Any) -> Any:
        circuit = tc.Circuit(4)
        circuit.H(0)
        circuit.x(1)
        circuit.rx(2, theta=values[0])
        circuit.ry(3, theta=values[1])
        circuit.rz(0, theta=values[2])
        circuit.cnot(0, 1)
        circuit.cz(1, 2)
        circuit.swap(2, 3)
        circuit.rxx(0, 2, theta=values[3])
        circuit.ryy(1, 3, theta=values[4])
        circuit.rzz(0, 3, theta=values[0] - values[1])
        circuit.iswap(1, 2, theta=values[2])
        return circuit

    def loss(values: Any) -> Any:
        circuit = build(values)
        observable = (
            circuit.expectation_ps(z=[0, 2])
            + 0.3 * circuit.expectation_ps(x=[1])
            - 0.2 * circuit.expectation_ps(y=[3])
        )
        return backend.real(observable)

    value, gradient = backend.value_and_grad(loss)(params)
    outputs = {
        "state": build(params).state(),
        "value": value,
        "gradient": gradient,
    }
    return {name: result.detach().cpu().numpy() for name, result in outputs.items()}


def _dmcircuit_noise_gradient(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    probability = backend.convert_to_tensor(inputs["probability"], dtype="float32")

    def loss(p: Any) -> Any:
        circuit = tc.DMCircuit(2)
        circuit.X(1)
        circuit.ry(0, theta=0.2)
        circuit.depolarizing(1, px=p, py=0.5 * p, pz=0.25 * p)
        return backend.real(circuit.expectation_ps(z=[1]))

    value, gradient = backend.value_and_grad(loss)(probability)
    outputs = {"value": value, "gradient": gradient}
    return {name: result.detach().cpu().numpy() for name, result in outputs.items()}


def _u1_gradient(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    theta = backend.convert_to_tensor(inputs["theta"], dtype="float32")

    def loss(value: Any) -> Any:
        circuit = tc.U1Circuit(2, 1, filled=[0])
        circuit.iswap(0, 1, theta=value)
        return backend.real(circuit.expectation_z(0))

    value, gradient = backend.value_and_grad(loss)(theta)
    circuit = tc.U1Circuit(2, 1, filled=[0])
    circuit.iswap(0, 1, theta=theta)
    outputs = {"state": circuit.to_dense(), "value": value, "gradient": gradient}
    return {name: result.detach().cpu().numpy() for name, result in outputs.items()}


def _native_array_ops(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    values = backend.convert_to_tensor(inputs["values"])
    dividend = backend.convert_to_tensor(inputs["dividend"])
    divisor = backend.convert_to_tensor(inputs["divisor"])
    integer_dividend = backend.convert_to_tensor(inputs["integer_dividend"])
    integer_divisor = backend.convert_to_tensor(inputs["integer_divisor"])
    top_values, top_indices = backend.top_k(values, 2)
    outputs = {
        "min_axis0": backend.min(values, axis=0),
        "argmax_axis0": backend.argmax(values, axis=0),
        "argsort": backend.argsort(values),
        "top_values": top_values,
        "top_indices": top_indices,
        "softmax": backend.softmax(values),
        "mod": backend.mod(dividend, divisor),
        "floor_divide_float": backend.floor_divide(dividend, divisor),
        "floor_divide_int": backend.floor_divide(integer_dividend, integer_divisor),
    }
    return {name: value.detach().cpu().numpy() for name, value in outputs.items()}


def _advanced_backend_ops(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    matrices = backend.convert_to_tensor(inputs["matrices"])
    operand = backend.convert_to_tensor(inputs["operand"])
    indices = backend.convert_to_tensor(inputs["indices"], dtype="int64")
    updates = backend.convert_to_tensor(inputs["updates"])
    sparse_indices = backend.convert_to_tensor(inputs["sparse_indices"], dtype="int64")
    sparse_values = backend.convert_to_tensor(inputs["sparse_values"])
    sparse = backend.coo_sparse_matrix(sparse_indices, sparse_values, (3, 2))
    rhs = backend.convert_to_tensor(inputs["rhs"])
    keys = tuple(backend.convert_to_tensor(inputs[name]) for name in ("key_0", "key_1"))
    integers = backend.convert_to_tensor(inputs["integers"], dtype="int32")

    parameter = backend.convert_to_tensor(inputs["parameter"], dtype="float32")

    def exponential_loss(value: Any) -> Any:
        zero = backend.zeros([], dtype="float32")
        matrix = backend.stack((value, zero, zero, -value)).reshape((2, 2))
        return backend.sum(backend.expm(matrix))

    exponential_value, exponential_gradient = backend.value_and_grad(exponential_loss)(
        parameter
    )

    diagonal = backend.convert_to_tensor(inputs["diagonal"])
    lanczos_initial = backend.convert_to_tensor(inputs["lanczos_initial"])
    lanczos_values, _ = backend.eigsh_lanczos(
        lambda vector: diagonal @ vector,
        initial_state=lanczos_initial,
        num_krylov_vecs=4,
        numeig=2,
        ndiag=2,
        reorthogonalize=True,
    )
    outputs = {
        "expm": backend.expm(matrices),
        "expm_value": exponential_value,
        "expm_gradient": exponential_gradient,
        "scatter_update": backend.scatter(operand, indices, updates),
        "scatter_add": backend.scatter(operand, indices, updates, mode="add"),
        "sparse_dense": backend.to_dense(sparse),
        "sparse_product": backend.sparse_dense_matmul(sparse, rhs),
        "lexsort": backend.lexsort(keys),
        "popc": backend.popc(integers),
        "lanczos_values": lanczos_values,
    }
    return {name: value.detach().cpu().numpy() for name, value in outputs.items()}


def _gradient_aliases(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    x = backend.convert_to_tensor(inputs["x"])

    def norm(a: Any) -> Any:
        return backend.sum(backend.real(a * backend.conj(a)))

    def loss(a: Any, b: Any) -> Any:
        return norm(a) + 3 * norm(b)

    outputs = {}
    outputs["value"], gradients = backend.value_and_grad(loss, (0, 1))(x, x)
    outputs["first"], outputs["second"] = gradients
    outputs["selected"] = backend.grad(loss)(x, x)
    outputs["closure"] = backend.grad(lambda a: loss(a, x))(x)
    outputs["related"] = backend.grad(loss)(x, 2 * x)
    tree_gradient = backend.grad(lambda t: loss(t["a"], t["b"][0]))({"a": x, "b": [x]})
    outputs["tree_first"] = tree_gradient["a"]
    outputs["tree_second"] = tree_gradient["b"][0]
    return {name: value.detach().cpu().numpy() for name, value in outputs.items()}


def _random_contract(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    generator = backend.get_random_state(41)
    outputs = {}
    for dtype in ("float32", "float64"):
        normal = backend.stateful_randn(
            generator, (65536,), mean=1.5, stddev=0.75, dtype=dtype
        ).numpy()
        uniform = backend.stateful_randu(
            generator, (65536,), low=-2, high=4, dtype=dtype
        ).numpy()
        outputs[dtype + "_moments"] = np.array(
            [normal.mean(), normal.var(), uniform.mean(), uniform.var()]
        )
    normal = backend.randn((65536,), dtype=torch.complex64, seed=37).numpy()
    uniform = backend.random_uniform(
        (65536,), (-2, 4), dtype=torch.complex64, seed=37
    ).numpy()
    outputs["complex_moments"] = np.array(
        [
            normal.real.mean(),
            normal.imag.mean(),
            normal.real.var(),
            normal.imag.var(),
            uniform.real.mean(),
            uniform.imag.mean(),
            uniform.real.var(),
            uniform.imag.var(),
        ]
    )
    candidates = backend.convert_to_tensor(inputs["candidates"])
    weights = backend.convert_to_tensor(np.array([0, 4], dtype=np.float32))
    outputs["choices"] = backend.stateful_randc(
        generator, candidates, (2, 3), p=weights
    ).numpy()
    outputs["integers"] = backend.stateful_randc(
        generator, inputs["integers"], (2, 3), p=weights
    ).numpy()
    parameters = backend.convert_to_tensor(np.array([0.25, 0.75], dtype=np.float32))
    outputs["gradient"] = backend.grad(
        lambda values: backend.sum(
            backend.stateful_randc(generator, values, (4,), p=weights)
        )
    )(parameters).numpy()
    return outputs


def _optimizer_steps(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Reference explicit-gradient updates, including stateful momentum/bias terms."""
    from functools import partial

    backend = tc.set_backend("pytorch")
    params = {
        "weights": (
            backend.convert_to_tensor(inputs["left"]),
            backend.convert_to_tensor(inputs["right"]),
        ),
        "bias": [backend.convert_to_tensor(inputs["bias"])],
    }
    kind = str(inputs["optimizer"])
    if kind == "sgd":
        factory = partial(
            torch.optim.SGD, lr=0.06, momentum=0.8, nesterov=True, weight_decay=0.03
        )
    else:
        factory = partial(
            torch.optim.Adam, lr=0.045, betas=(0.7, 0.91), weight_decay=0.03
        )
    optimizer = backend.optimizer(factory)

    def loss(tree: Any) -> Any:
        left, right = tree["weights"]
        bias = tree["bias"][0]
        if str(inputs["objective"]) == "circuit":
            circuit = tc.Circuit(2)
            circuit.rx(0, theta=left[0])
            circuit.ry(1, theta=left[1])
            circuit.cnot(0, 1)
            circuit.rz(1, theta=bias)
            circuit.rx(1, theta=right[0, 0])
            return backend.real(
                0.7 * circuit.expectation_ps(z=[0, 1])
                + 0.2 * circuit.expectation_ps(x=[1])
                + 0.1 * circuit.expectation_ps(y=[0])
            )
        return (
            backend.sum((left - 0.2) ** 2)
            + 0.5 * backend.sum((right + 0.3) ** 2)
            + 0.7 * (bias - 0.1) ** 2
            + 0.1 * backend.sum(left) * backend.sum(right)
        )

    def array(value: Any) -> np.ndarray:
        return value.detach().cpu().numpy().copy()

    outputs: Dict[str, np.ndarray] = {}
    for step in range(6):
        value, grads = backend.value_and_grad(loss)(params)
        outputs[f"{step}_value"] = array(value)
        for name, leaf in zip(
            ("left", "right", "bias"), (*grads["weights"], grads["bias"][0])
        ):
            outputs[f"{step}_gradient_{name}"] = array(leaf)
        params = optimizer.update(grads, params)
        for name, leaf in zip(
            ("left", "right", "bias"), (*params["weights"], params["bias"][0])
        ):
            outputs[f"{step}_parameter_{name}"] = array(leaf)
    return outputs


def _sgd_momentum_lifecycle(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Independent SGD buffer-presence and first-touch reference, not a shim."""
    params = [torch.tensor(row) for row in inputs["initial"]]
    add_group_at = int(inputs["add_group_at"])
    optimizer = torch.optim.SGD(
        params[:1] if add_group_at >= 0 else params,
        lr=0.1,
        momentum=float(inputs["momentum"][0]),
        dampening=float(inputs["dampening"]),
        nesterov=bool(inputs["nesterov"][0]),
    )
    indices = {id(parameter): index for index, parameter in enumerate(params)}
    parameters = []
    buffers = []
    buffer_present = []
    for step in range(len(inputs["momentum"])):
        if step == add_group_at:
            optimizer.add_param_group({"params": params[1:], "lr": 0.07})
        for parameter in params:
            parameter.requires_grad_(
                bool(inputs["active"][step, indices[id(parameter)]])
            )
        for group in optimizer.param_groups:
            group["momentum"] = float(inputs["momentum"][step])
            group["nesterov"] = bool(inputs["nesterov"][step])
            for parameter in group["params"]:
                index = indices[id(parameter)]
                has_gradient = (
                    inputs["active"][step, index]
                    and inputs["has_gradient"][step, index]
                )
                parameter.grad = (
                    torch.tensor(inputs["gradients"][step, index])
                    if has_gradient
                    else None
                )
        optimizer.step()
        parameters.append([parameter.detach().numpy().copy() for parameter in params])
        row = []
        present = []
        for parameter in params:
            buffer = optimizer.state.get(parameter, {}).get("momentum_buffer")
            present.append(buffer is not None)
            row.append(
                np.zeros_like(inputs["initial"][0])
                if buffer is None
                else buffer.detach().numpy().copy()
            )
        buffers.append(row)
        buffer_present.append(present)
    return {
        "parameters": np.asarray(parameters),
        "buffers": np.asarray(buffers),
        "buffer_present": np.asarray(buffer_present),
    }


CASES: Dict[str, Callable[[Dict[str, np.ndarray]], Dict[str, np.ndarray]]] = {
    "native_batch_circuit": native_batch_circuit,
    "entangled_circuit_hessian": entangled_circuit_hessian,
    "native_linalg_higher_ad": native_linalg_higher_ad,
    "native_solve_higher_ad": native_solve_higher_ad,
    "contraction_contract": contraction_contract,
    "contraction_errors": contraction_errors,
    "cumsum_contract": cumsum_contract,
    "std_stability": std_stability,
    "sgd_dampening": sgd_dampening,
    "optimizer_steps": _optimizer_steps,
    "sgd_momentum_lifecycle": _sgd_momentum_lifecycle,
    "tensor_conversion": tensor_conversion,
    "tensor_array_contract": tensor_array_contract,
    "random_contract": _random_contract,
    "gradient_aliases": _gradient_aliases,
    "advanced_backend_ops": _advanced_backend_ops,
    "broadcast": _broadcast,
    "circuit_value_and_grad": _circuit_value_and_grad,
    "common_gate_circuit": _common_gate_circuit,
    "complex_eigh_gradients": _complex_eigh_gradients,
    "complex_solve_gradient": _complex_solve_gradient,
    "complex_spectral_values": _complex_spectral_values,
    "dmcircuit_noise_gradient": _dmcircuit_noise_gradient,
    "native_array_ops": _native_array_ops,
    "tensorcircuit_workflows": _tensorcircuit_workflows,
    "u1_gradient": _u1_gradient,
}


def _tensorcircuit_revision() -> str:
    distribution = importlib.metadata.distribution("tensorcircuit-ng")
    direct_url = distribution.read_text("direct_url.json")
    if direct_url:
        commit = json.loads(direct_url).get("vcs_info", {}).get("commit_id")
        if commit:
            return commit

    path = Path(tc.__file__).resolve().parents[1]
    if not (path / ".git").exists():
        return "unknown"
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    request = json.loads(args.request.read_text(encoding="utf-8"))
    if request.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported request schema")
    case_id = request.get("case_id")
    if case_id not in CASES:
        raise ValueError(f"unknown reference case: {case_id!r}")

    input_path = Path(request["input_file"])
    with np.load(input_path, allow_pickle=False) as archive:
        inputs = {name: archive[name] for name in archive.files}

    torch.set_num_threads(1)
    tc.set_dtype(request.get("dtype", "complex64"))
    outputs = CASES[case_id](inputs)

    args.output.mkdir(parents=True, exist_ok=True)
    result_file = args.output / "result.npz"
    np.savez(result_file, **outputs)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "case_id": case_id,
        "status": "ok",
        "backend": "pytorch",
        "device": "cpu",
        "versions": {
            "numpy": np.__version__,
            "tensorcircuit": tc.__version__,
            "tensornetwork": importlib.metadata.version("tensornetwork-ng"),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
        },
        "tensorcircuit_revision": _tensorcircuit_revision(),
        "jittor_available": importlib.util.find_spec("jittor") is not None,
        "outputs": {
            name: {"dtype": str(value.dtype), "shape": list(value.shape)}
            for name, value in outputs.items()
        },
        "result_file": str(result_file.resolve()),
    }
    metadata_file = args.output / "result.json"
    metadata_file.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"result": str(metadata_file.resolve())}))


if __name__ == "__main__":
    main()
