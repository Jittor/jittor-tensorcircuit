# jittor-tensorcircuit

[中文](README.md) | English

**jittor-tensorcircuit** is the [Jittor](https://github.com/Jittor/jittor) backend plugin for [TensorCircuit-NG](https://github.com/tensorcircuit/tensorcircuit-ng).

It preserves an eager, write-and-run workflow without modifying your existing quantum circuit code, while running significantly faster than TensorCircuit's PyTorch backend on GPU. When you need higher throughput, wrapping your training step with a single line of `K.capture_step` enables whole-graph replay with CUDA Graphs—reaching the same order of magnitude as JAX `jit` while keeping warm-cache first-call overhead to just a few seconds.

---

## Key Highlights

- **Zero Circuit-Code Changes**: Register and switch to Jittor in three lines of code, keeping native TensorCircuit-NG classes (`Circuit`, `DMCircuit`, `MPSCircuit`, `U1Circuit`) unchanged.
- **Faster GPU Eager Execution**: In GPU eager mode, 4–26 qubit TFIM VQE runs **2.5–14.3×** faster than PyTorch, and 24-qubit sparse-Hamiltonian VQE takes **121.7 ms** (vs. 962.1 ms on PyTorch, **7.9×** faster).
- **One-Line Graph Replay (CUDA Graphs) & 30-Qubit Scaling**: Combining `K.capture_step` with automatic Pauli fusion, 4-layer TFIM VQE surpasses both JAX `jit` and TF XLA from 16 qubits onward (**5.81 / 10.9 / 20.0 ms** at 20 / 24 / 26 qubits — **54–59×** faster at 26 qubits) and scales up to **30 qubits** on a single GPU (while PyTorch, JAX, and TF all OOM at 28 qubits). 24-qubit sparse-Hamiltonian VQE runs in **41.6 ms** (**2.9×** faster than JAX `jit`).
- **Sub-Second Warm-Cache First Call & Fast End-to-End Training**: With a warm kernel cache, capture first-call time stays nearly flat with circuit depth (**0.67 s** at 12 qubits / 32 layers vs. 65.6 s for JAX `jit` and 242.2 s for TF XLA). End-to-end 100-step gradient descent at 18 qubits finishes in **1.07 s** (**12.4×** faster than JAX `jit` at 13.30 s).
- **Native Batching & Numerical Parity**: `K.vvag(..., native=True)` builds a single batched graph (**1.8×** faster than PyTorch `torch.vmap` at batch 256), and energies, gradients, and samples match the reference backend across GPU benchmarks (max inverse-CDF deviation `3.25e-8` at 24-qubit sampling).

---

## Installation

### Requirements

- Python ≥ 3.9 (Linux with Python 3.11 recommended; Git and a C++ compiler toolchain required)
- [Jittor](https://github.com/Jittor/jittor) `2.0-refactor` branch commit [`cb4804ae17084e3c49189c0235773f64ab6b170f`](https://github.com/Jittor/jittor/commit/cb4804ae17084e3c49189c0235773f64ab6b170f)
- `tensorcircuit-ng >= 1.10, < 1.12`
- `tensornetwork-ng >= 0.5.4, < 0.6`

### Quick Install 

Install the given Jittor 2.0-refactor commit first, then install `jittor-tensorcircuit` (from Git or a downloaded release `.whl` file):

```bash
python -m venv .venv
source .venv/bin/activate

# 1. Install the pinned Jittor 2.0-refactor commit
python -m pip install "jittor @ git+https://github.com/Jittor/jittor.git@cb4804ae17084e3c49189c0235773f64ab6b170f"

# 2. Install jittor-tensorcircuit (from Git, or replace with a release .whl file)
python -m pip install "git+https://github.com/Jittor/jittor-tensorcircuit.git"
# Optional GPU extra (CuPy):
# python -m pip install "jittor-tensorcircuit[gpu] @ git+https://github.com/Jittor/jittor-tensorcircuit.git"
```

### Install from Source

```bash
git clone https://github.com/Jittor/jittor-tensorcircuit.git
cd jittor-tensorcircuit
python -m venv .venv
source .venv/bin/activate

# Base installation (uses the pinned dependencies in requirements/source.txt)
python -m pip install -r requirements/source.txt .

# Optional GPU extra (CuPy)
python -m pip install -r requirements/source.txt ".[gpu]"
```

### CPU / CUDA Toolchain Configuration

Jittor 2.0 does not download a CUDA toolkit on import. From the repository root, run `source scripts/activate_cpu.sh` for CPU. For CUDA, set `JTTC_CUDA_ROOT` and run `source scripts/activate_gpu.sh`. The scripts use the active virtual environment or the repository's `.venv`.

You can also configure the environment manually:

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

### Ascend 910B (ACL)

Use an ACL-enabled Jittor build and CANN (compatible with 8.0.RC3). From the repository root, check `npu-smi info` and set `ASCEND_RT_VISIBLE_DEVICES` to the logical ID of an idle NPU.

```bash
source scripts/activate_ascend.sh
bash scripts/ascend_regression.sh
```

In Python, set `jt.flags.use_acl = 1` before creating tensors. The script runs the smoke checks and `python -m pytest -q --jittor-device=acl tests/`. If CANN lacks `aclmdlRI` graph capture, `capture_step(..., record=True)` falls back to replay.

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

For batched parameters or data, `K.vvag` builds a single native Jittor graph by default (`native=True`):

```python
batched_vag = K.vvag(energy)
batch_params = K.convert_to_tensor(np.random.randn(64, 2, 4).astype(np.float32))
values, grads = batched_vag(batch_params)
```

The [native batching example](examples/vqe_vvag_native.py) prints the energies and gradients for a batch.

---

## GPU Performance

Representative performance comparisons measured on a single **NVIDIA RTX 6000D (85.6 GB)** GPU in `complex64` running the same TensorCircuit-NG 1.10.0 code across backends; see [GPU Benchmark Details](docs/benchmark_en.md) for the test environment, circuit specification, timing protocol, and full tables.

![VQE energy and gradient scaling with qubit count](docs/figures/fig1_vqe_vag_scaling.png)
*Figure 1: Per-call latency for 4-layer TFIM VQE energy + gradient across qubit counts (left: eager mode; right: whole-graph / compiled mode; Jittor scales up to 30 qubits while all other backends OOM at 28 qubits).*

![Sparse-Hamiltonian VQE energy and gradient scaling](docs/figures/fig_sparse_vag.png)
*Figure 2: Per-call latency for 4-layer TFIM sparse-Hamiltonian VQE energy + gradient (41.6 ms at 24 qubits in Jittor capture+graph mode, 2.9× faster than JAX jit).*

![First-call latency vs. circuit depth](docs/figures/fig6_first_call_depth.png)
*Figure 3: First-call latency vs. circuit depth (1–32 layers at 12 qubits, warm cache); Jittor capture stays nearly flat at 0.16–0.67 s.*

![End-to-end 100-step gradient descent time](docs/figures/fig8_time_to_solution.png)
*Figure 4: End-to-end 100-step gradient descent time (including step 1, warm cache) on 12- and 18-qubit 4-layer TFIM VQE; Jittor graph mode finishes in 0.78 s and 1.07 s.*

---

## Feature Support

| Category | Status |
| --- | --- |
| Circuit classes | `Circuit`, `DMCircuit` (noise/channels), `MPSCircuit` (with SVD truncation), `U1Circuit` using native TC classes |
| Devices | CPU and NVIDIA CUDA with real device residency and transfer checks |
| Precision | `complex64` is the primary supported precision; `complex128` is partially supported |
| Autodiff | First-order gradients, multi-arg & pytree support, `value_and_grad`, `vjp`/`jvp`; partial higher-order (HVP) verified |
| Batching | `K.vmap` / `K.vvag` use single-graph native batching by default (`native=True`). Pass `native=False` for the pytree-aware Python loop |
| Whole-graph execution | `K.capture_step` for deterministic step replay with CUDA Graph recording on CUDA |
| Measurement & sampling | Expectation values, Pauli strings, sparse Hamiltonians (COO/CSR), state sampling, MPS measurement & sampling |
| Optimizers & RNG | Compatible with SGD / Adam; reproducible RNG (NumPy generator and optional native device RNG) |

---

## Recommendations & Known Limitations

| Scenario | Guidance |
| --- | --- |
| Everyday VQE / QML research & rapid iteration | Use eager mode directly; wrap training steps with `K.capture_step` when you want higher throughput |
| Batched parameters / data | Use `K.vvag(f)`. Pass `native=False` for data-dependent Python branches, non-tensor auxiliary outputs, per-sample side effects or external callbacks without batching rules |
| Large-scale simulation (26–30 qubits) | Both forward-only and energy+gradient scale up to **30 qubits** on a single 85.6 GB GPU (24.1 GiB allocator peak in `capture+graph`; all other backends OOM at 28 qubits for energy+gradient) |
| Pauli operators | [Automatic fusion](docs/usage_en.md#fused-measurements) combines `expectation_ps` sums and `K.stack` on a shared state, with joint circuit and scalar coefficient gradients. The explicit API also supports batched coefficients. See [24- and 26-qubit results for fixed real weights](docs/benchmark_en.md#54-fused-measurements-with-graph-retention) |
| First-order gradients only | You can also free the graph with `K.value_and_grad(f, memory_efficient=True)`. See [memory results](docs/benchmark_en.md#53-first-order-gradient-memory) |
| Multiple Hessian-vector products at one point | Use `value, grad, hvp = K.linearize_grad(f, params)` and reuse the gradient graph with `hvp(v)` |
| `MPSCircuit` | `K.capture_step` defaults to `regularize_qr=True` for first-order QR/RQ. Pass `regularize_qr=False` for higher-order derivatives through full-rank QR/RQ. Use `record=False` for fixed SVD truncation. Small untruncated circuits can try CUDA Graphs |
| Independent TFIM samples | The [warmup and sharding script](scripts/tfim_sweep.py) supports double precision and per-process replay. Multiple physical GPUs remain unverified |
| Cold-cache first run on a new machine | Compiling new CUDA kernels takes ~27–31 s on typical TFIM/sparse VQE (already faster than JAX `jit` at 20q 10L) and is cached locally; subsequent fresh-process first calls take ~0.2–0.7 s |

---

## Documentation & Examples

- **Usage Guide**: [`docs/usage_en.md`](docs/usage_en.md)
- **GPU Benchmark Details**: [`docs/benchmark_en.md`](docs/benchmark_en.md)
- **Runnable Examples**: [`examples/`](examples/)

After installation, run the examples on CPU:

```bash
source scripts/activate_cpu.sh
python examples/vqe_eager.py
python examples/vqe_capture_step.py
python examples/vqe_vvag_native.py
```

## License

Licensed under the [Apache-2.0](LICENSE) License.
