# jittor-tensorcircuit

[中文](README.md) | English

**jittor-tensorcircuit** is the [Jittor](https://github.com/Jittor/jittor) backend plugin for [TensorCircuit-NG](https://github.com/tensorcircuit/tensorcircuit-ng).

It preserves an eager, write-and-run workflow without modifying your existing quantum circuit code, while running significantly faster than TensorCircuit's PyTorch backend on GPU. When you need higher throughput, wrapping your training step with a single line of `K.capture_step` enables whole-graph replay with CUDA Graphs—reaching the same order of magnitude as JAX `jit` while keeping first-call overhead to just a few seconds.

---

## Key Highlights

- **Drop-in Backend Switch**: Register and switch to Jittor in three lines of code, keeping native TensorCircuit-NG classes (`Circuit`, `DMCircuit`, `MPSCircuit`, `U1Circuit`) unchanged.
- **Faster GPU Eager Execution**: In GPU eager mode, 4–20 qubit TFIM VQE runs **1.6–2.1×** faster than PyTorch, and 24-qubit sparse-Hamiltonian VQE takes **0.136 s** (vs. 0.624 s on PyTorch).
- **One-Line Graph Replay (CUDA Graphs)**: `K.capture_step` eliminates per-step Python graph construction overhead—20-qubit 10-layer VQE runs in **14.3 ms** per step (comparable to JAX `jit` at 11.5 ms), and 24-qubit sparse-Hamiltonian VQE runs in **47.3 ms** (**2.7×** faster than JAX `jit`).
- **Low First-Call Overhead & Fast End-to-End Training**: Capture first-call time stays nearly flat with circuit depth (**2.9 s** at 12 qubits / 32 layers vs. 74 s for JAX `jit` and 226 s for TF XLA). End-to-end 100-step gradient descent at 18 qubits finishes in **4.7 s**, the fastest among all tested backends.
- **High API Coverage & Numerical Parity**: Implements 148 concrete methods plus 30 generic fallbacks out of 186 TensorCircuit / TensorNetwork backend contract methods (within 1 method of PyTorch). Across ~600 GPU benchmark points, energies, gradients, and samples match the reference backend element-wise.

---

## Installation

### Requirements

- Python ≥ 3.9 (Linux with Python 3.11 recommended; Git and a C++ compiler toolchain required)
- `jittor == 2.0.2`
- `tensorcircuit-ng >= 1.10, < 1.11`
- `tensornetwork-ng >= 0.5.4, < 0.6`

> [!NOTE]
> `jittor==2.0.2` is not yet available on PyPI. [`requirements/source.txt`](requirements/source.txt) pins the Jittor and TensorCircuit-NG commits used in CI. A single clone is enough to install the plugin and run the development tests.

### Install from Source

```bash
git clone https://github.com/Jittor/jittor-tensorcircuit.git
cd jittor-tensorcircuit
python -m venv .venv
source .venv/bin/activate

# Base installation
python -m pip install -r requirements/source.txt .

# Optional GPU extra (CuPy)
python -m pip install -r requirements/source.txt ".[gpu]"

# Editable install with development and test tools
python -m pip install -r requirements/source.txt -e ".[dev]"
```

### CPU / CUDA Toolchain Configuration

Jittor 2.0 does not download a CUDA toolkit on import. From the repository root, run `source scripts/activate_cpu.sh` for CPU. For CUDA, set `JTTC_CUDA_ROOT` and run `source scripts/activate_gpu_jtcuda.sh`. The scripts use the active virtual environment or the repository's `.venv`.

You can also configure the environment manually.

- **CPU mode**: Clear `JT_BUILD_NVCC_PATH` and keep `jt.flags.use_cuda = 0`.
  ```bash
  export JT_BUILD_NVCC_PATH=""
  unset nvcc_path
  ```
- **CUDA mode**: Provision a local CUDA 12.x / cuDNN toolkit (benchmarks use CUDA 12.2 + cuDNN 8), point both Jittor and optional CuPy to the same toolkit, and set `jt.flags.use_cuda = 1` in Python (or `use_cuda=1` in the environment):
  ```bash
  export JTTC_CUDA_ROOT=/path/to/cuda12.2_cudnn8_linux
  export JT_BUILD_NVCC_PATH="$JTTC_CUDA_ROOT/bin/nvcc"
  export CUDA_PATH="$JTTC_CUDA_ROOT"
  export LD_LIBRARY_PATH="$JTTC_CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  unset nvcc_path
  ```

---

## Quick Start

### 1. Switch Backend & Differentiate a Circuit

```python
import numpy as np
import jittor as jt
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jt.flags.use_cuda = 0  # Set to 1 after configuring CUDA
jtc.enable()
K = tc.set_backend("jittor")


def energy(params):
    c = tc.Circuit(4)
    for i in range(4):
        c.rx(i, theta=params[0, i])
    for i in range(3):
        c.cnot(i, i + 1)
    for i in range(4):
        c.rz(i, theta=params[1, i])
    return K.real(sum(c.expectation((tc.gates.z(), [i])) for i in range(4)))


vag = K.value_and_grad(energy)
params = K.convert_to_tensor(np.array([[0.2, -0.4, 0.1, 0.3], [0.1, 0.3, -0.2, 0.4]], dtype=np.float32))
value, grad = vag(params)

print("energy:", K.numpy(value))
print("grad:\n", K.numpy(grad))
```

Run the [eager example](examples/vqe_eager.py) to evaluate a two-qubit energy and gradient.

### 2. Whole-Graph Replay with CUDA Graphs

For deterministic training steps that complete autodiff internally, wrap the step with `K.capture_step` (CUDA Graph recording is enabled by default on CUDA):

```python
fast_vag = K.capture_step(vag, record=bool(jt.flags.use_cuda))

for _ in range(100):
    value, grad = fast_vag(params)
    params = params - 0.05 * grad
```

The [replay example](examples/vqe_capture_step.py) shows the energy at each step and the replay count.

### 3. Native Batched Gradients (`vvag`)

When differentiating over batched parameters or data, pass `native=True` to build a single batched graph whose step time stays nearly flat as batch size grows:

```python
batched_vag = K.vvag(energy, native=True)
batch_params = K.convert_to_tensor(np.random.randn(64, 2, 4).astype(np.float32))
values, grads = batched_vag(batch_params)
```

The [native batching example](examples/vqe_vvag_native.py) prints the energies and gradients for a batch.

---

## GPU Performance

Benchmarks were measured on a single **NVIDIA L20Z 80 GB** GPU in `complex64` (TF32 disabled across all backends), running the exact same TensorCircuit-NG 1.10.0 code on Jittor 2.0.2 (CUDA 12.2), PyTorch 2.14.1+cu126, JAX 0.10.2, and TensorFlow 2.21.0. Each measurement point runs in an isolated process with full output synchronization and reports steady-state median (p50) latency, verified against element-wise correctness gates.

### Summary Table

| Workload | Jittor | Baselines | Takeaway |
| --- | --- | --- | --- |
| VQE energy + grad, 20 qubits (eager) | **0.158 s** | PyTorch eager 0.258 s | 1.6× faster; 1.6–2.1× faster across 4–20 qubits |
| Sparse-Hamiltonian VQE, 24 qubits (eager) | **0.136 s** | PyTorch eager 0.624 s | 4.6× faster; 1.9–4.6× faster across 8–24 qubits |
| Sparse-Hamiltonian VQE, 24 qubits (graph) | **0.0473 s** | JAX jit 0.127 s; TF graph 0.0587 s | Fastest tested backend (2.7× JAX jit) |
| Batched grad `vvag`, batch 256 (eager native) | **0.081 s** | PyTorch `torch.vmap` 0.132 s | 1.6× faster; nearly flat across batch sizes |
| Upstream benchmark setup (20 qubits, 10 layers) | **0.168 s / 0.0143 s** (eager / capture+graph) | PyTorch 0.401 s; JAX jit 0.0115 s | 2.4× faster eager; graph replay matches JAX tier |
| 100-step GD end-to-end, 18 qubits (incl. first call) | **4.7 s** (capture+graph) | JAX jit 13.0 s; PyTorch 25.9 s; TF XLA 74.8 s | Fastest end-to-end among all backends |
| First-call latency (graph mode), 12 qubits / 32 layers | **2.9 s** | JAX jit 74 s; TF XLA 226 s | Does not grow with circuit depth |
| Max qubits, forward-only (80 GB GPU) | **28 qubits** | PyTorch / JAX 26 qubits | +2 qubits on a single GPU |

### Performance Curves

![VQE energy and gradient scaling with qubit count](docs/performance/figures/fig1_vqe_vag_scaling.png)
*Figure 1: Median (p50) per-call latency for 4-layer TFIM VQE energy + gradient across qubit counts—default eager mode (left) vs. whole-graph/compiled mode (right; PyTorch is omitted on the right because `torch.compile` falls back to eager here).*

![End-to-end 100-step gradient descent time](docs/performance/figures/fig8_time_to_solution.png)
*Figure 2: End-to-end time for 100 gradient-descent steps on 12- and 18-qubit 4-layer TFIM VQE, split into the first step including trace/compile (gray) and the remaining 99 steps (colored).*

See the [GPU performance report (Chinese)](docs/performance.md) for the methodology and the [Git repository's performance data directory](https://github.com/Jittor/jittor-tensorcircuit/tree/main/docs/performance) for the full charts and CSVs.

---

## Feature Support

| Category | Status |
| --- | --- |
| Circuit classes | `Circuit`, `DMCircuit` (noise/channels), `MPSCircuit` (with SVD truncation), `U1Circuit` using native TC classes |
| Devices | CPU and NVIDIA CUDA with real device residency and transfer checks |
| Precision | `complex64` is the primary validated precision (full CPU/CUDA regression passing); `complex128` is partially supported |
| Autodiff | First-order gradients, multi-arg & pytree support, `value_and_grad`, `vjp`/`jvp`; partial higher-order (HVP) verified |
| Batching | `K.vmap` / `K.vvag`: pytree-complete loop by default; `native=True` for single-graph native batching |
| Whole-graph execution | `K.capture_step` for deterministic step replay with CUDA Graph recording on CUDA |
| Measurement & sampling | Expectation values, Pauli strings, sparse Hamiltonians (COO/CSR), state sampling, MPS measurement & sampling |
| Optimizers & RNG | Compatible with SGD / Adam; reproducible RNG (NumPy generator and optional native device RNG) |
| Backend contract | 186 methods total: 148 concrete Jittor implementations, 30 generic fallbacks, 8 unimplemented (see [capability matrix (Chinese)](docs/backend-capabilities.md)) |

---

## Recommendations & Known Limitations

| Scenario | Guidance |
| --- | --- |
| Everyday VQE / QML research & rapid iteration | Use eager mode directly; wrap training steps with `K.capture_step` when you want higher throughput |
| Batched parameters / data | Use `K.vvag(f, native=True)`; the default loop mode slows down significantly at batch ≥ 64 |
| Large-scale forward-only simulation (26–28 qubits) | Jittor has the lowest forward memory footprint, reaching 28 qubits on an 80 GB GPU |
| Large-scale differentiation (≥ 26 qubits) | Backward peak memory is currently higher (max 24 qubits on 80 GB); use JAX or PyTorch for ≥ 26-qubit gradients |
| `MPSCircuit` | Currently lags compiled backends in speed and tail latency; use JAX or TensorFlow for MPS workloads |
| `DMCircuit` GPU autodiff & graph replay | Requires deterministic tensor-network edge ordering from [`docs/performance/tensornetwork-ng-fixes.patch`](docs/performance/tensornetwork-ng-fixes.patch) (pending upstream merge) |
| Cold-cache first run on a new machine | Compiling new CUDA kernels takes ~1–1.5 min on the very first run and is cached locally; subsequent runs take ~2–3 s |

---

## Documentation & Development

- [Usage guide](docs/usage_en.md)
- [GPU performance report (Chinese)](docs/performance.md)
- [Jittor/PyTorch eager comparison tool](tools/performance/README.md)
- [Backend capability matrix (Chinese)](docs/backend-capabilities.md) and [machine-readable JSON](docs/backend-capabilities.json)
- [Runnable examples](examples/)

After the development install, run the tests and examples on CPU.

```bash
source scripts/activate_cpu.sh
python -m pytest -q --jittor-device=cpu
python examples/vqe_eager.py
python examples/vqe_capture_step.py
python examples/vqe_vvag_native.py
```

The optional PyTorch differential tests use a separate [CPU reference environment](tools/torch-reference/README.md).

## License

Licensed under the [Apache-2.0](LICENSE) License.
