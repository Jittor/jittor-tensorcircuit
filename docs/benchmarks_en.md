# GPU Benchmark Details

[中文](benchmarks.md) | English

This document summarizes the test environment, circuit setup, measurement protocol, and key numbers behind the performance figures in the [README](../README_en.md#gpu-performance).

## 1. Test Environment

All comparisons run the **exact same TensorCircuit-NG 1.10.0 code** on a single GPU, varying only the backend and execution mode:

| Item | Configuration |
| --- | --- |
| GPU | Single NVIDIA L20Z 80 GB (driver 550.127.08) |
| Precision | `complex64` (`float32` parameters), TF32 disabled across all backends |
| Quantum stack | `tensorcircuit-ng 1.10.0`, `tensornetwork-ng 0.5.4` |
| Backends | `jittor 2.0.2` (CUDA 12.2 + cuDNN 8), `torch 2.14.1+cu126`, `jax 0.10.2`, `tensorflow 2.21.0` |

## 2. Workload and Protocol

- **Workload (TFIM VQE)**: Follows TensorCircuit-NG's upstream 1D transverse-field Ising benchmark $H = -\sum_{i=0}^{n-2} Z_i Z_{i+1} - \sum_{i=0}^{n-1} X_i$, using $H^{\otimes n}$ followed by layered nearest-neighbor `rzz` + single-qubit `rx` gates, random `float32` parameters in `[-0.6, 0.6]`, and the `greedy` contractor unless noted otherwise.
- **Timing & isolation**: Each point runs in a fresh subprocess with inputs pre-staged on GPU. First call is recorded separately; after 3 warmup calls, up to 20–30 steady-state samples are collected with full GPU synchronization inside the timing window, reporting the median (p50).
- **Correctness & repeatability**: Every point passes element-wise numerical checks (`rtol = 2e-4`, `atol = 2e-5`; statevector sampling within `6e-7` of exact `float64` inverse CDF). Re-running 109 points in reversed order yielded a median latency ratio of `1.000` (p10–p90: `0.970–1.042`).
- **Execution modes**:
  - **Eager**: Default eager execution on each backend.
  - **Whole-graph / compiled**: Jittor `K.capture_step(..., record=True)` (CUDA Graph), JAX `jax.jit`, and TensorFlow XLA (falling back to `tf.function` on sparse matmul and `MPSCircuit` where XLA lacks support). PyTorch is omitted from compiled curves because `torch.compile` falls back to eager on TensorCircuit complex circuits.

## 3. Summary Results

| Workload | Jittor | Baselines | Takeaway |
| --- | --- | --- | --- |
| VQE energy + grad, 20q 4L (eager) | **0.158 s** | PyTorch eager 0.258 s | 1.6× faster; 1.6–2.1× faster across 4–20q |
| VQE energy + grad, 20q 4L (graph) | **25.8 ms** | JAX jit 16.2 ms; TF XLA 22.7 ms | Same order of magnitude as compiled backends |
| Sparse-Hamiltonian VQE, 24q 4L (eager) | **0.136 s** | PyTorch eager 0.624 s | 4.6× faster; 1.9–4.6× faster across 8–24q |
| Sparse-Hamiltonian VQE, 24q 4L (graph) | **47.3 ms** | JAX jit 127 ms; TF graph 58.7 ms | Fastest overall (2.7× JAX jit) |
| Upstream benchmark (20q 10L, Sparse+OMECO) | **0.168 s / 14.3 ms** (eager / graph) | PyTorch 0.401 s; JAX jit 11.5 ms | 2.4× faster eager; graph matches JAX tier |
| Batched grad `vvag`, 10q batch 256 (eager native) | **81 ms** (graph **2.9–6.6 ms**) | PyTorch `torch.vmap` 132 ms | 1.6× faster; nearly flat across batch sizes |
| First-call latency (graph), 12q 32L (warm cache) | **2.9 s** | JAX jit 74 s; TF XLA 226 s | Nearly flat with circuit depth |
| 100-step GD end-to-end, 18q 4L (incl. step 1) | **4.7 s** (graph) | JAX jit 13.0 s; PyTorch 25.9 s; TF XLA 74.8 s | Fastest end-to-end among all backends |

## 4. Caching and Known Boundaries

- **Cold-cache first run**: Compiling CUDA kernels for an unseen circuit on a fresh machine or empty `JITTOR_HOME` takes a one-time ~62 s (12q 4L) to ~87 s (20q 10L); artifacts persist locally, keeping subsequent warm-cache first calls at 2–3 s.
- **Max qubits on an 80 GB GPU (4-layer TFIM)**: Forward-only reaches **28 qubits** (PyTorch / JAX 26, TF XLA 28); energy + gradient reaches **24 qubits** (other backends 26).
- **Other circuit types**:
  - Statevector sampling (24q, 8192 shots): Jittor graph 10.3 ms (JAX jit 1.8 ms).
  - `DMCircuit` GPU autodiff & graph replay require [`docs/performance/tensornetwork-ng-fixes.patch`](performance/tensornetwork-ng-fixes.patch) (12q 2L depolarizing: Jittor graph 62 ms vs. JAX jit / TF XLA ~22 ms).
  - `MPSCircuit` (32q, bond dimension χ = 16): Jittor eager currently takes 13.6 s vs. JAX jit (0.146 s) and TF graph (0.385 s).

For execution-mode guidance and troubleshooting, see the [Usage Guide](usage_en.md#11-performance-guidance-and-troubleshooting).
