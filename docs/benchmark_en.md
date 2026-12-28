# GPU Benchmark Details

[中文](benchmark.md) | English

This document details the test environment, circuit setup, measurement protocol, and per-workload benchmark tables behind the performance figures in the [README](../README_en.md#gpu-performance).

## 1. Test Environment

Cross-framework benchmarks in Sections 1 through 5.2 were run on 2026-12-20 on a single GPU executing the **same TensorCircuit-NG 1.10.0 code**, varying only the backend and execution mode (`jittor-tensorcircuit` branch `perf/gpu-regression-chunked-vvag-sparse-reuse`, runtime commit `4699b3e` / HEAD `a8b2cca`):

| Item | Configuration |
| --- | --- |
| GPU | Single NVIDIA RTX 6000D (85,651 MiB VRAM, Blackwell `sm_120`, driver 595.104.02) |
| Precision | `complex64` (`float32` parameters), TF32 disabled across all backends |
| Quantum stack | `tensorcircuit-ng 1.10.0`, `tensornetwork-ng 0.5.4`, `omeco 0.2.6` (Python `3.12.3`) |
| Backends | `jittor 2.0.2` (CUDA 12.8.93), `torch 2.14.1+cu130` (CUDA 13.0 / cuDNN 9.24), `jax 0.10.2` (`jaxlib 0.10.2`), `tensorflow 2.21.0` (CUDA 12.5 / cuDNN 9) |

## 2. Workload and Protocol

- **Workload (TFIM VQE)**: Follows TensorCircuit-NG's upstream 1D transverse-field Ising benchmark $H = -\sum_{i=0}^{n-2} Z_i Z_{i+1} - \sum_{i=0}^{n-1} X_i$, using $H^{\otimes n}$ followed by layered nearest-neighbor `rzz` + single-qubit `rx` gates, random `float32` parameters in `[-0.6, 0.6]`, and the `greedy` contractor unless noted otherwise. Every backend executes the identical upstream circuit and `c.expectation_ps` sum code (Jittor automatically fuses Pauli expectations by default).
- **Timing & isolation**: Each point runs in a fresh subprocess pinned to CPU cores on the GPU's local NUMA node with inputs pre-staged on GPU. First call is recorded separately; after 3 warmup calls, 3–30 steady-state samples are collected within a 30 s per-point budget with full GPU synchronization inside the timing window, reporting the median (p50).
- **Correctness & repeatability**: Across 581 cross-backend output checks, 578 pass the strict element-wise gate (`rtol = 2e-4`, `atol = 2e-5`; 100% pass rate on all `vqe_vag`, `vqe_forward`, `vqe_sparse_vag`, `vvag`, `train_loop`, `dm_vag`, `dm_vag_tnsorted`, `sample`, and 8/16-qubit `mps_vag`). Only at 32-qubit `mps_vag` do `jax eager`, `jittor eager`, and `tensorflow eager` sit right on the `float32` SVD-chain rounding boundary vs. `jax jit` (relative L2 `8.0e-6`, `1.9e-5`, `1.8e-5`; max scaled error `2.01e-4–2.53e-4`). Statevector sampling passes 27/27 against the `< 1e-5` exact `float64` inverse-CDF gate, with Jittor's max deviation at `3.25e-8` (0 mismatches at 12 qubits; 7–42× tighter than the other backends at 20/24 qubits). Re-running 105 headline/upstream points in reversed backend order (Round 2 / Round 1) yielded a median latency ratio of `0.999` (p10–p90: `0.969–1.031`).
- **Execution modes**:
  - **Eager**: Default eager execution on each backend.
  - **Whole-graph / compiled**: Jittor `K.capture_step(..., record=True)` (`capture+graph`, with CUDA Graph enabled; `regularize_qr=True` enabled for `MPSCircuit`), JAX `jax.jit`, and TensorFlow XLA (falling back to `tf.function` on sparse matmul and `MPSCircuit` where XLA lacks support). PyTorch is omitted from compiled curves because `torch.compile` falls back to eager on TensorCircuit complex circuits.

## 3. Summary Results

| Workload | Jittor | Baselines | Takeaway |
| --- | --- | --- | --- |
| VQE energy + grad, 20q 4L (eager) | **85.5 ms** | PyTorch eager 216.5 ms | **2.5×** faster; **2.5–14.3×** faster across 4–26q |
| VQE energy + grad, 20 / 24 / 26q 4L (graph) | **5.81 / 10.9 / 20.0 ms** | JAX jit 18.0 / 280.8 / 1173 ms; TF XLA 25.7 / 280.8 / 1086 ms | Fastest from 16q onward; **25.8×** faster at 24q, **54–59×** faster at 26q, and scales to **30q** (all others OOM at 28q) |
| Sparse-Hamiltonian VQE, 24q 4L (eager) | **121.7 ms** | PyTorch eager 962.1 ms | **7.9×** faster; **2.2–7.9×** faster across 8–24q |
| Sparse-Hamiltonian VQE, 24q 4L (graph) | **41.6 ms** | JAX jit 122.1 ms; TF `tf.function` 74.2 ms | Fastest overall (**2.9×** faster than JAX jit, **1.8×** faster than TF) |
| Upstream benchmark (20q 10L) | Pauli sum graph **23.0 ms**; Sparse+OMECO eager **152.6 ms** / graph **16.4 ms** | Pauli sum: JAX jit 29.2 ms, TF XLA 42.1 ms; Sparse+OMECO: PyTorch 354.0 ms, JAX jit 14.8 ms | Fastest on Pauli sum (**1.27×** faster than JAX); **2.3×** faster eager and matches JAX tier on Sparse+OMECO |
| Batched grad `vvag`, 10q batch 256 | **71.9 ms** (eager `native=True`); **5.95 ms** (graph) | PyTorch `torch.vmap` 131.0 ms; JAX jit 3.46 ms; TF XLA 3.99 ms | **1.8×** faster than PyTorch eager; nearly flat across batch sizes |
| First-call latency (graph), 12q 32L (warm cache) | **0.67 s** | PyTorch eager 2.68 s; JAX jit 65.6 s; TF XLA 242.2 s | **98×** faster than JAX, **363×** faster than TF; nearly flat with depth |
| 100-step GD end-to-end, 18q 4L (warm cache, incl. step 1) | **1.07 s** (graph) / **9.10 s** (eager) | JAX jit 13.30 s; PyTorch eager 22.26 s; TF XLA 65.07 s | Graph is **12.4×** faster than JAX and **20.8×** faster than PyTorch; even eager beats JAX jit |

## 4. Per-Workload Results

### 4.1 4-Layer TFIM VQE Energy + Gradient Scaling (p50 per Call)

Corresponds to [README Figure 1](../README_en.md#gpu-performance):

| Qubits | Jittor eager | PyTorch eager | Jittor capture | Jittor capture+graph | JAX jit | TF XLA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 15.1 ms | 70.7 ms | 4.74 ms | **0.92 ms** | 0.63 ms | 0.84 ms |
| 8 | 32.2 ms | 95.1 ms | 10.4 ms | **2.01 ms** | 1.19 ms | 1.56 ms |
| 12 | 51.1 ms | 137.6 ms | 16.6 ms | **3.30 ms** | 2.45 ms | 2.77 ms |
| 16 | 66.9 ms | 183.2 ms | 22.0 ms | **4.43 ms** | 5.58 ms | 5.48 ms |
| 20 | 85.5 ms | 216.5 ms | 28.8 ms | **5.81 ms** | 18.0 ms | 25.7 ms |
| 22 | 95.8 ms | 261.0 ms | 31.7 ms | **7.19 ms** | 57.9 ms | 72.3 ms |
| 24 | 104.6 ms | 592.7 ms | 34.6 ms | **10.9 ms** | 280.8 ms | 280.8 ms |
| 26 | **120.6 ms** | 1728.2 ms | 45.0 ms | **20.0 ms** | 1173.3 ms | 1085.7 ms |
| 28 | **157.4 ms** | OOM | 83.6 ms | **58.7 ms** | OOM | OOM |
| 30 | **446.4 ms** | — | 273.7 ms | **254.8 ms** | — | — |

> Note: Jittor runs the unmodified upstream `c.expectation_ps` sum with automatic Pauli fusion and single-pass reduction kernels (`4699b3e`). All 30 steady-state samples at 24–30 qubits in `capture+graph` executed via CUDA Graph replay. PyTorch, JAX, and TensorFlow all OOM at 28 qubits (TF eager OOMs at 26 qubits).

### 4.2 Sparse-Hamiltonian VQE Energy + Gradient (4 Layers, p50 per Call)

Corresponds to [README Figure 2](../README_en.md#gpu-performance):

| Qubits | Jittor eager | PyTorch eager | Jittor capture+graph | JAX jit | TF `tf.function` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 29.2 ms | 92.4 ms | **2.01 ms** | 1.13 ms | 9.40 ms |
| 12 | 45.7 ms | 106.4 ms | **3.23 ms** | 1.81 ms | 41.9 ms |
| 16 | 61.7 ms | 136.8 ms | **4.47 ms** | 2.76 ms | 25.4 ms |
| 20 | 77.0 ms | 169.0 ms | **7.41 ms** | 9.22 ms | 24.8 ms |
| 22 | 86.1 ms | 306.5 ms | **13.8 ms** | 30.1 ms | 49.6 ms |
| 24 | **121.7 ms** | 962.1 ms | **41.6 ms** | 122.1 ms | 74.2 ms |

### 4.3 Upstream TensorCircuit Benchmark Setup (20 Qubits, 10 Layers, p50)

| Setup | Jittor eager | PyTorch eager | Jittor capture+graph | JAX jit | TF graph / XLA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse + OMECO | 152.6 ms | 354.0 ms | **16.4 ms** | 14.8 ms | 82.5 ms (`tf.function`) |
| Sparse + greedy | 198.6 ms | 394.8 ms | **24.0 ms** | 20.2 ms | 76.7 ms (`tf.function`) |
| Pauli sum (greedy) | 206.2 ms | 428.9 ms | **23.0 ms** | 29.2 ms | 42.1 ms (XLA) |

### 4.4 Batched Gradients `K.vvag` (10 Qubits, 4 Layers, p50)

| Batch | Jittor default loop | Jittor `native=True` | Jittor `native` + capture+graph | PyTorch `torch.vmap` | JAX jit | TF XLA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 41.9 ms | 70.8 ms | **3.70 ms** | 138.0 ms | 1.76 ms | 0.36 ms |
| 16 | 773.3 ms | 70.5 ms | **3.75 ms** | 139.3 ms | 1.74 ms | 1.65 ms |
| 64 | 3406.8 ms | 70.6 ms | **4.12 ms** | 138.3 ms | 1.94 ms | 2.04 ms |
| 256 | 16465.7 ms | **71.9 ms** | **5.95 ms** | 131.0 ms | 3.46 ms | 3.99 ms |

> Note: Wrapping the unbatched default loop (`native=False`) with `K.capture_step` is not recommended at batch ≥ 64 because the unrolled graph scales linearly with batch size (batch 64 `capture` hit the 1500 s timeout and `capture+graph` was skipped); use `native=True` for batched workloads.

### 4.5 First-Call Latency vs. Circuit Depth (12 Qubits, Warm Cache)

Corresponds to [README Figure 3](../README_en.md#gpu-performance), with steady-state per-step latency (p50) in parentheses:

| Depth | Jittor capture+graph | JAX jit | TF XLA | PyTorch eager |
| ---: | ---: | ---: | ---: | ---: |
| 1 layer | **0.16 s** (0.88 ms) | 3.48 s (1.07 ms) | 21.0 s (1.30 ms) | 1.95 s (81.9 ms) |
| 4 layers | **0.26 s** (3.24 ms) | 7.88 s (2.32 ms) | 40.7 s (2.81 ms) | 2.04 s (142.7 ms) |
| 16 layers | **0.45 s** (14.4 ms) | 29.1 s (9.20 ms) | 125.2 s (9.50 ms) | 2.38 s (372.0 ms) |
| 32 layers | **0.67 s** (30.3 ms) | 65.6 s (16.6 ms) | 242.2 s (18.4 ms) | 2.68 s (722.8 ms) |

### 4.6 End-to-End 100-Step Gradient Descent (4 Layers, Warm Cache, Including Step 1)

Corresponds to [README Figure 4](../README_en.md#gpu-performance), total wall-clock time (step 1 in parentheses):

| Scale | Jittor capture+graph | Jittor eager | JAX jit | PyTorch eager | TF XLA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 qubits | **0.78 s** (0.27 s) | 6.61 s (0.28 s) | 8.26 s (7.90 s) | 16.14 s (2.03 s) | 39.91 s (39.56 s) |
| 18 qubits | **1.07 s** (0.33 s) | 9.10 s (0.34 s) | 13.30 s (11.90 s) | 22.26 s (2.07 s) | 65.07 s (63.97 s) |

## 5. Memory Limits, Cold Start, and Other Circuits

### 5.1 Max Qubits on a Single RTX 6000D 85.6 GB GPU (4-Layer TFIM)

| Backend | Max qubits, forward-only (step time / allocator peak at max) | Max qubits, energy + grad (step time / allocator peak at max) |
| --- | --- | --- |
| **Jittor** | **30 qubits** (`capture+graph` 128.4 ms / 24.0 GiB; eager 210.6 ms / 56.1 GiB; OOM at 31q) | **30 qubits** (`capture+graph` 254.8 ms / 24.1 GiB, 32.6 GiB process GPU; eager 446.4 ms / 72.3 GiB) |
| **PyTorch** | 28 qubits (eager 1.98 s / 76.0 GiB; OOM at 30q) | 26 qubits (eager 1.73 s / 71.1 GiB; OOM at 28q) |
| **JAX** | 26 qubits (jit 0.47 s / 14.0 GiB; OOM at 28q) | 26 qubits (jit 1.17 s / 51.1 GiB; OOM at 28q) |
| **TensorFlow** | 28 qubits (XLA 1.41 s / 60.0 GiB; OOM at 30q) | 26 qubits (XLA 1.09 s / 52.0 GiB; OOM at 28q) |

### 5.2 Hermetic Cold Start & Other Circuit Types

#### Cross-framework cold start (fresh process, 5-layer cache isolation)

To prevent pre-existing disk caches from polluting cold-start measurements, all 35 points ran **strictly serially and exclusively** on an idle RTX 6000D. Each point used fresh temporary directories for `CUDA_CACHE_PATH`, `CUPY_CACHE_DIR`, `XLA_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, and `TRITON_CACHE_DIR`, with `JAX_ENABLE_COMPILATION_CACHE=0`. Before every Jittor point, `jit/`, `obj_files/__opkey*`, and `tmp/` were purged while keeping the core libraries, and an automated pre-check verified `*_op.so == 0`. Table values are first-call wall-clock seconds to device synchronization:

| Workload | Jittor eager | Jittor capture+graph | PyTorch eager | JAX eager | JAX jit | TF eager | TF `tf.function` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TFIM VQE (12q, 4L) | 29.92 s | 29.86 s | 2.03 s | 29.35 s | 7.54 s | 9.30 s | 38.44 s |
| TFIM VQE (20q, 10L) | 30.57 s | **30.54 s** | 2.45 s | 82.17 s | 35.37 s | 10.37 s | 93.61 s |
| Sparse VQE (20q, 10L) | 27.33 s | **27.09 s** | 2.40 s | 64.95 s | 49.59 s | 13.23 s | 71.00 s |
| `MPSCircuit` (16q, 4L, χ=16) | 61.45 s | 61.65 s | error* | 39.97 s | 40.69 s | 35.62 s | 73.38 s |
| `vvag` (10q, 4L, batch 16)† | 36.93 s | 36.49 s | 1.99 s | 27.30 s | 6.79 s | 23.09 s | 37.41 s |

*\*PyTorch raises a complex phase error in `svd_backward` on `MPSCircuit`. †`coldstart.sh` runs Jittor `vvag` with the default loop mode.*

Even from a completely empty operator cache, Jittor's cold start on 20q 10L TFIM and sparse VQE (**27.1–30.5 s**) is already faster than JAX `jit` (35.4–49.6 s) and **2.6–3.1×** faster than TF `tf.function` (71.0–93.6 s). Once cached on disk, fresh-process first calls drop to **0.26–0.59 s** (cutting cold start roughly in half relative to early `main dea7d97`'s 59–61 s on the same GPU).

#### Other circuits (same RTX 6000D, warm cache, p50 per call)

- **Statevector batched sampling (8192 shots)**: At 12 / 20 / 24 qubits, Jittor `capture+graph` takes **1.21 ms / 2.09 ms / 3.97 ms** (Jittor eager 33.9 / 56.3 / 69.3 ms; PyTorch eager 38.5 / 68.1 / 79.7 ms; JAX `jit` 0.62 / 1.14 / 2.14 ms; TF XLA 0.88 / 7.05 / 97.3 ms), with max inverse-CDF deviation `3.25e-8` at 24 qubits.
- **`DMCircuit` (2-layer depolarizing)**: Runs cleanly on **unpatched** TensorNetwork-NG 0.5.4 with Jittor and no steady-state recompilation: at 4 / 6 / 8 / 10 / 12 qubits, Jittor `capture+graph` takes **1.35 / 2.21 / 3.52 / 7.76 / 47.5 ms** and Jittor eager takes **23.4 / 37.9 / 51.8 / 67.3 / 121.2 ms** (JAX `jit` 0.58 / 1.03 / 1.84 / 3.87 / 25.6 ms; TF XLA 0.73 / 1.21 / 1.97 / 4.24 / 27.5 ms). PyTorch errors on unpatched TN-NG 0.5.4 (`cuda` tensor to NumPy); with the edge-order patch (`dm_vag_tnsorted`), PyTorch eager takes **70.6 / 81.4 / 104.6 / 127.3 / 156.1 ms** while Jittor `capture+graph` matches the same **47.5 ms** at 12 qubits.
- **`MPSCircuit` (4 layers, bond dimension χ = 16)**: With `regularize_qr=True`, Jittor `capture` / `capture+graph` replays cleanly at 8 qubits (**171.3 / 165.5 ms** vs. eager 298.2 ms) and 16 qubits (**506.9 / 478.4 ms** vs. eager 786.1 ms; TF `tf.function` 174.9 / 394.1 ms, JAX `jit` 24.7 / 60.4 ms; SVD truncation keeps CUDA Graph off during replay). At 32 qubits, capture exceeds the 1500 s timeout while Jittor eager takes **15.9 s** (TF `tf.function` 787.3 ms, JAX `jit` 134.9 ms; PyTorch errors and TF XLA lacks op support).

### 5.3 First-order gradient memory

This companion experiment also ran on a single **RTX 6000D** (CUDA 12.8, Jittor 2.0.2, TensorCircuit-NG 1.10.0) to isolate the memory savings of `memory_efficient=True` on the unfused per-term baseline. The 4-layer TFIM used a `complex64` state vector and `float32` parameters with seed 1234. Peaks measure device memory tracked by the Jittor allocator across five synchronized runs after the first call.

| Qubits | Gradient mode | First peak | Steady-state peak | Median steady-state step |
| --- | --- | ---: | ---: | ---: |
| 24 | Default (per term) | 47.13 GiB | 48.13 GiB | 441.75 ms |
| 24 | `memory_efficient=True` | 13.00 GiB | 14.00 GiB | 462.00 ms |
| 26 | `memory_efficient=True` | 54.01 GiB | 59.51 GiB | 1424.21 ms |

At 24 qubits, steady-state peak memory fell **70.9%** and median step time rose **4.6%**, matching default-mode energies and gradients exactly. At 26 qubits, the low-memory mode differentiated all 51 Pauli terms in one call; compared against a grouped 6-term reference, absolute energy error was 1.91×10⁻⁶ and max absolute gradient error across 208 entries was 2.15×10⁻⁶.

```bash
python scripts/gpu_benchmark.py memory --qubits 24 --max-peak-gib 20 --repeats 5
python scripts/gpu_benchmark.py memory --qubits 26 --reference-group-size 6 --repeats 5
```

Run `JTTC_LARGE_VQE=1 bash scripts/gpu_regression.sh` to include both checks in the GPU regression suite with three steady-state runs each.

### 5.4 Fused measurements with graph retention

On the same RTX 6000D 4-layer TFIM, both paths use default `K.value_and_grad` and retain the graph. The per-term baseline calls `c.expectation_ps` with automatic fusion disabled, while [`K.pauli_expectation`](usage_en.md#fused-measurements) computes `Hψ` for all terms in one pass. Five synchronized steps follow the first call.

| Qubits | Measurement | First peak | Steady-state peak | Median steady-state step |
| --- | --- | ---: | ---: | ---: |
| 24 | Per term | 47.26 GiB | 48.51 GiB | 442.85 ms |
| 24 | Fused | 0.50 GiB | 1.01 GiB | 85.87 ms |
| 26 | Fused | 2.01 GiB | 3.53 GiB | 103.12 ms |

At 24 qubits, steady-state peak memory fell **97.9%** and steps ran **5.16× faster** (energy abs error 3.81×10⁻⁶, max gradient abs error 1.43×10⁻⁶). At 26 qubits, all 51 terms fused with energy abs error 2.86×10⁻⁵ and max gradient abs error 1.91×10⁻⁶ vs. a grouped reference.

- **Repeated backward passes** on one forward result produced identical gradients at both sizes; `--check-hvp` confirmed relative L2 error below 0.1% against central differences (step 0.005).
- **Whole-step replay with changed parameters** matched eager fused energies and gradients across 7 calls wrapped with `K.capture_step` (1 capture, 5 replays including 3 CUDA Graph replays).

```bash
python scripts/gpu_benchmark.py fusion --qubits 24 --max-peak-gib 20 --repeats 5
python scripts/gpu_benchmark.py fusion --qubits 26 --max-peak-gib 80 --reference-group-size 6 --repeats 5
```

#### Automatic fusion with existing calls

On an 18-qubit, 4-layer, 35-term TFIM on RTX 6000D (same `expectation_ps` expression, baseline using `jtc.disable_pauli_fusion()`):

| Path | First call | Subsequent step | Peak live memory |
| --- | ---: | ---: | ---: |
| Per term | 413.2 ms | 113.0 ms | 598.5 MiB |
| Automatic fusion | 635.8 ms | 84.7 ms | 92.0 MiB |

Energy difference was 0, max absolute gradient difference was `9.54e-7`, and Hessian-vector product relative error vs. central differences was `3.11e-4`.

```bash
python scripts/gpu_benchmark.py fusion --auto-fusion --qubits 18 --repeats 5 --check-hvp
```

### 5.5 MPS replay and higher derivatives

Supplementary 4-layer TFIM measurements on RTX 6000D with Jittor 2.0.2, TensorCircuit 1.10.0, and TensorNetwork-NG 0.5.4 plus local patch `0d8628f` (`perf/release-mps-closures`) to eliminate decomposition closure cycles (replay also works with the released dependency). Medians exclude the first call; MPS baselines use default QR and replay uses `regularize_qr=True`:

| Workload | Samples per mode | Baseline | Optimized |
| --- | ---: | ---: | ---: |
| 16-qubit MPS, bond limit 16 | 24 | Eager 838.10 ms | Jittor step replay 503.39 ms |
| 5-qubit MPS, untruncated | 20 | Eager 100.19 ms | CUDA Graph enabled 9.62 ms |
| 6 qubits, four Hessian-vector products | 10 | Rebuild 140.94 ms | Shared gradient 85.88 ms |

At 16 qubits, 23 replays had a max of 517.72 ms with 51,255 live operators and 0 CUDA Graph launches; at 5 qubits (untruncated), 17 of 19 replays used CUDA Graphs.

```bash
python scripts/gpu_benchmark.py mps --qubits 16 --repeats 24
python scripts/gpu_benchmark.py mps_graph --qubits 5 --repeats 20
python scripts/gpu_benchmark.py hvp --qubits 6 --repeats 10
```

### 5.6 Pauli measurement kernels and fused graph construction (`4699b3e`)

Alternating AB/BA comparison on RTX 6000D between `f66b735` (baseline) and `4699b3e` (the optimized runtime evaluated throughout Sections 1–5.2). Fixed real-weight Pauli sums avoid materializing `Hψ`, traversing amplitudes once with double-precision accumulation and reusing loaded amplitudes across diagonal and adjacent same-flip terms; automatic fusion packs flip masks, signs, and phases in one pass.

#### 24-qubit standalone Pauli kernels (forward, `jt.no_grad`)

| Hamiltonian | Interface | Baseline | This change (`4699b3e`) | Change | Peak memory |
| --- | --- | ---: | ---: | ---: | --- |
| TFIM (47 terms) | `pauli_expectation`, fixed weights | 1.148 ms | 0.872 ms | −24.1% | 320 → 128 MiB |
| TFIM | `pauli_mvp`, fixed weights | 0.928 ms | 0.812 ms | −12.5% | 256 MiB |
| TFIM | Real / complex weight tensor | 1.901 / 1.741 ms | 1.687 / 1.691 ms | −11.2% / −2.9% | 128 MiB |
| Diagonal (47 terms) | `pauli_expectation`, fixed weights | 1.177 ms | 0.680 ms | −42.2% | 320 → 128 MiB |
| Diagonal | `pauli_mvp`, fixed weights | 0.919 ms | 0.647 ms | −29.6% | 256 MiB |
| Diagonal | Real / complex weight tensor | 1.555 / 1.561 ms | 1.183 / 1.185 ms | −24.0% / −24.1% | 128 MiB |
| Heisenberg (69 terms) | `pauli_expectation`, fixed weights | 1.545 ms | 1.154 ms | −25.3% | 320 → 128 MiB |
| Heisenberg | `pauli_mvp`, fixed weights | 1.313 ms | 1.058 ms | −19.5% | 256 MiB |
| Heisenberg | Real / complex weight tensor | 2.494 / 2.496 ms | 2.462 / 2.456 ms | −1.3% / −1.6% | 128 MiB |

#### VQE energy and gradient revision comparison (4 layers unless noted)

"Automatic fusion" uses the existing `c.expectation_ps` sum; "Explicit fusion" uses `K.pauli_expectation`:

| Circuit | Path | Mode | Baseline (`f66b735`) | This change (`4699b3e`) | Change | Peak memory |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 12 qubits | Automatic fusion | Eager | 55.94 ms | 51.41 ms | −8.1% | 6.2 → 5.9 MiB |
| 18 qubits | Automatic fusion | Eager | 90.35 ms | 77.73 ms | −14.0% | 95.2 → 43.9 MiB |
| 20 qubits × 10 layers | Automatic fusion | Eager | 225.76 ms | 212.89 ms | −5.7% | 1402 → 1371 MiB |
| 24 qubits | Automatic fusion | Eager | 143.78 ms | 103.58 ms | −28.0% | 7211 → 1194 MiB |
| 12 qubits | Automatic fusion | Capture Graph | 3.187 ms | 3.194 ms | +0.2% | 0.2 MiB |
| 20 qubits × 10 layers | Automatic fusion | Capture Graph | 22.437 ms | 22.440 ms | +0.0% | 226 MiB |
| 24 qubits | Explicit fusion | Eager | 96.52 ms | 96.36 ms | −0.2% | 1194 MiB |
| 24 qubits | Explicit fusion | Capture Graph | 11.26 ms | 10.51 ms | −6.6% | 134 MiB |
| 24 qubits | Explicit fusion, forward only | Capture Graph | 4.34 ms | 4.06 ms | −6.3% | 128 MiB |
| 26 qubits | Explicit fusion | Eager | 113.52 ms | 109.59 ms | −3.5% | 4706 MiB |
| 26 qubits | Explicit fusion | Capture Graph | 23.51 ms | 20.30 ms | −13.6% | 526 MiB |
| 26 qubits | Explicit fusion, forward only | Capture Graph | 9.97 ms | 8.44 ms | −15.3% | 513 MiB |

#### Cold-start evolution (isolated CUDA operator cache, single first call)

| Circuit | Mode | `main` (`dea7d97`) | Baseline (`f66b735`) | This change (`4699b3e`) | vs. `main` |
| --- | --- | ---: | ---: | ---: | ---: |
| 12 qubits × 4 layers | Eager | 35.02 s | 28.43 s | 29.18 s | −16.7% |
| 12 qubits × 4 layers | Capture Graph | 35.02 s | 29.50 s | 29.23 s | −16.5% |
| 20 qubits × 10 layers | Eager | 59.02 s | 34.09 s | 30.00 s | −49.2% |
| 20 qubits × 10 layers | Capture Graph | 60.54 s | 33.87 s | 29.65 s | −51.0% |

At 20 qubits, compiled `fuse_transpose` variants fell from 11 in `main` down to 3 (4 total transpose kernels including `cutt_transpose`), cutting cold start roughly in half and lowering warm-cache fresh-process first calls to **0.49–0.50 s**.

For execution-mode guidance and troubleshooting, see the [Usage Guide](usage_en.md#11-performance-guidance-and-troubleshooting).
