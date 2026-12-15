# GPU Benchmark Details

[中文](benchmark.md) | English

This document details the test environment, circuit setup, measurement protocol, and per-workload benchmark tables behind the performance figures in the [README](../README_en.md#gpu-performance).

## 1. Test Environment

Comparisons in Sections 1 through 5.2 run the **same TensorCircuit-NG 1.10.0 code** on a single GPU, varying only the backend and execution mode.

| Item | Configuration |
| --- | --- |
| GPU | Single NVIDIA L20Z 80 GB (driver 550.127.08) |
| Precision | `complex64` (`float32` parameters), TF32 disabled across all backends |
| Quantum stack | `tensorcircuit-ng 1.10.0`, `tensornetwork-ng 0.5.4` |
| Backends | `jittor 2.0.2` (CUDA 12.2 + cuDNN 8), `torch 2.14.1+cu126`, `jax 0.10.2`, `tensorflow 2.21.0` |

## 2. Workload and Protocol

- **Workload (TFIM VQE)**: Follows TensorCircuit-NG's upstream 1D transverse-field Ising benchmark $H = -\sum_{i=0}^{n-2} Z_i Z_{i+1} - \sum_{i=0}^{n-1} X_i$, using $H^{\otimes n}$ followed by layered nearest-neighbor `rzz` + single-qubit `rx` gates, random `float32` parameters in `[-0.6, 0.6]`, and the `greedy` contractor unless noted otherwise.
- **Timing & isolation**: Each point runs in a fresh subprocess with inputs pre-staged on GPU. First call is recorded separately; after 3 warmup calls, 3–30 steady-state samples are collected within a 30 s per-point budget (standard cap 20–30) with full GPU synchronization inside the timing window, reporting the median (p50).
- **Correctness & repeatability**: Every point passes element-wise numerical checks (`rtol = 2e-4`, `atol = 2e-5`; statevector sampling passes a `< 1e-5` gate against exact `float64` inverse CDF, with Jittor's max deviation `< 6e-7`). Re-running 109 points in reversed order yielded a median latency ratio of `1.000` (p10–p90: `0.970–1.042`).
- **Execution modes**:
  - **Eager**: Default eager execution on each backend.
  - **Whole-graph / compiled**: Jittor `K.capture_step(..., record=True)` (`capture+graph`, with CUDA Graph enabled), JAX `jax.jit`, and TensorFlow XLA (falling back to `tf.function` on sparse matmul and `MPSCircuit` where XLA lacks support). PyTorch is omitted from compiled curves because `torch.compile` falls back to eager on TensorCircuit complex circuits.

## 3. Summary Results

| Workload | Jittor | Baselines | Takeaway |
| --- | --- | --- | --- |
| VQE energy + grad, 20q 4L (eager) | **0.158 s** | PyTorch eager 0.258 s | 1.6× faster; 1.6–2.1× faster across 4–20q |
| VQE energy + grad, 20q 4L (graph) | **25.8 ms** | JAX jit 16.2 ms; TF XLA 22.7 ms | Same order of magnitude as compiled backends |
| Sparse-Hamiltonian VQE, 24q 4L (eager) | **0.136 s** | PyTorch eager 0.624 s | 4.6× faster; 1.9–4.6× faster across 8–24q |
| Sparse-Hamiltonian VQE, 24q 4L (graph) | **47.3 ms** | JAX jit 127.4 ms; TF graph 58.7 ms | Fastest overall (2.7× faster than JAX jit) |
| Upstream benchmark (20q 10L, Sparse+OMECO) | **0.168 s / 14.3 ms** (eager / graph) | PyTorch 0.401 s; JAX jit 11.5 ms | 2.4× faster eager; graph matches JAX tier |
| Batched grad `vvag`, 10q batch 256 | **81.5 ms** (eager native); **6.64 ms** (graph) | PyTorch `torch.vmap` 132.2 ms; JAX jit 3.20 ms; TF XLA 3.14 ms | 1.6× faster than PyTorch eager; nearly flat across batch sizes |
| First-call latency (graph), 12q 32L (warm cache) | **2.9 s** | JAX jit 74 s; TF XLA 226 s | Nearly flat with circuit depth |
| 100-step GD end-to-end, 18q 4L (warm cache, incl. step 1) | **4.7 s** (graph) | JAX jit 13.0 s; PyTorch 25.9 s; TF XLA 74.8 s | Fastest end-to-end among all backends |

## 4. Per-Workload Results

### 4.1 4-Layer TFIM VQE Energy + Gradient Scaling (p50 per Call)

Corresponds to [README Figure 1](../README_en.md#gpu-performance):

| Qubits | Jittor eager | PyTorch eager | Jittor capture | Jittor capture+graph | JAX jit | TF XLA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 19.0 ms | 39.8 ms | 5.98 ms | **0.95 ms** | 0.52 ms | 0.54 ms |
| 8 | 45.7 ms | 85.6 ms | 13.6 ms | **2.13 ms** | 1.01 ms | 1.03 ms |
| 12 | 75.1 ms | 140.8 ms | 21.2 ms | **3.60 ms** | 1.83 ms | 1.79 ms |
| 16 | 107.1 ms | 188.0 ms | 28.9 ms | **6.88 ms** | 3.73 ms | 4.82 ms |
| 20 | 158.5 ms | 257.5 ms | 43.1 ms | **25.8 ms** | 16.2 ms | 22.7 ms |
| 22 | 234.1 ms | 289.3 ms | 109.1 ms | **85.2 ms** | 65.3 ms | 59.7 ms |
| 24 | 487.1 ms | 453.9 ms | 356.2 ms | **323.7 ms** | 272.2 ms | 228.9 ms |
| 26 | OOM | 1087.5 ms | OOM | OOM | 972.6 ms | 864.7 ms |

### 4.2 Sparse-Hamiltonian VQE Energy + Gradient (4 Layers, p50 per Call)

Corresponds to [README Figure 2](../README_en.md#gpu-performance):

| Qubits | Jittor eager | PyTorch eager | Jittor capture+graph | JAX jit | TF `tf.function` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 33.1 ms | 63.0 ms | **1.63 ms** | 0.86 ms | 10.3 ms |
| 12 | 49.7 ms | 102.0 ms | **2.53 ms** | 1.33 ms | 16.0 ms |
| 16 | 67.0 ms | 129.6 ms | **3.64 ms** | 2.09 ms | 21.6 ms |
| 20 | 85.7 ms | 177.1 ms | **7.18 ms** | 8.14 ms | 28.1 ms |
| 22 | 97.6 ms | 276.7 ms | **15.0 ms** | 29.9 ms | 32.8 ms |
| 24 | **135.7 ms** | 623.8 ms | **47.3 ms** | 127.4 ms | 58.7 ms |

### 4.3 Upstream TensorCircuit Benchmark Setup (20 Qubits, 10 Layers, p50)

| Setup | Jittor eager | PyTorch eager | Jittor capture+graph | JAX jit | TF graph / XLA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse + OMECO | 168.2 ms | 401.1 ms | **14.3 ms** | 11.5 ms | 65.6 ms (`tf.function`) |
| Sparse + greedy | 233.9 ms | 443.4 ms | **20.1 ms** | 15.7 ms | 72.8 ms (`tf.function`) |
| Pauli sum (greedy) | 293.4 ms | 511.1 ms | **38.5 ms** | 24.5 ms | 36.3 ms (XLA) |

### 4.4 Batched Gradients `K.vvag` (10 Qubits, 4 Layers, p50)

| Batch | Jittor default loop | Jittor `native=True` | Jittor `native` + capture+graph | PyTorch `torch.vmap` | JAX jit | TF XLA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 60.5 ms | 78.9 ms | **2.93 ms** | 138.1 ms | 1.30 ms | 0.27 ms |
| 16 | 1164 ms | 79.8 ms | **3.74 ms** | 142.5 ms | 1.72 ms | 1.70 ms |
| 64 | 16533 ms | 81.7 ms | **4.49 ms** | 127.7 ms | 2.15 ms | 2.01 ms |
| 256 | 23191 ms | **81.5 ms** | **6.64 ms** | 132.2 ms | 3.20 ms | 3.14 ms |

### 4.5 First-Call Latency vs. Circuit Depth (12 Qubits, Warm Cache)

Corresponds to [README Figure 3](../README_en.md#gpu-performance), with steady-state per-step latency (p50) in parentheses:

| Depth | Jittor capture+graph | JAX jit | TF XLA | PyTorch eager |
| ---: | ---: | ---: | ---: | ---: |
| 1 layer | **2.44 s** (1.78 ms) | 3.34 s (0.86 ms) | 25.3 s (1.03 ms) | 2.46 s (72.1 ms) |
| 4 layers | **2.42 s** (3.59 ms) | 9.34 s (1.75 ms) | 47.8 s (1.80 ms) | 2.62 s (133.6 ms) |
| 16 layers | **2.74 s** (11.9 ms) | 33.3 s (6.12 ms) | 129.0 s (6.24 ms) | 2.84 s (435.3 ms) |
| 32 layers | **2.93 s** (24.4 ms) | 74.1 s (11.8 ms) | 225.9 s (12.4 ms) | 3.36 s (841.0 ms) |

### 4.6 End-to-End 100-Step Gradient Descent (4 Layers, Warm Cache, Including Step 1)

Corresponds to [README Figure 4](../README_en.md#gpu-performance), total wall-clock time (step 1 in parentheses):

| Scale | Jittor capture+graph | JAX jit | PyTorch eager | Jittor eager | TF XLA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 qubits | **3.66 s** (2.53 s) | 9.83 s (9.61 s) | 16.22 s (2.46 s) | 23.13 s (2.66 s) | 47.63 s (47.38 s) |
| 18 qubits | **4.71 s** (2.85 s) | 13.01 s (12.29 s) | 25.87 s (2.66 s) | 40.50 s (13.53 s) | 74.82 s (73.72 s) |

## 5. Caching, Memory Limits, and Known Boundaries

### 5.1 Max Qubits on a Single 80 GB GPU (4-Layer TFIM)

| Backend | Max qubits, forward-only (step time / peak memory at max) | Max qubits, energy + grad (peak memory at max) |
| --- | --- | --- |
| **Jittor** | **28 qubits** (eager 2.24 s / 52.0 GiB) | 24 qubits (eager 49.0 GiB) |
| **PyTorch** | 26 qubits (eager 0.48 s / 19.5 GiB) | 26 qubits (eager 70.1 GiB) |
| **JAX** | 26 qubits (jit 0.47 s / 14.0 GiB) | 26 qubits (jit 51.5 GiB) |
| **TensorFlow** | **28 qubits** (XLA 1.27 s / 60.0 GiB) | 26 qubits (XLA 52.0 GiB) |

### 5.2 Cold Cache & Other Circuit Types

#### Cold start for TFIM energy and gradients

On 2026-12-15 each configuration ran in a fresh process on the same RTX 6000D. Each run started with an empty CUDA operator cache and retained the Jittor core and external libraries. Timing began with inputs on the GPU and ended at device synchronization. Each cell represents one first call. Reductions use `6ea3c34` as the baseline. The historical 62 s and 87 s measurements came from a separate L20Z environment.

| Circuit | Mode | main (`dea7d97`) | Auto fusion (`6ea3c34`) | Optimized | Reduction |
|---|---|---:|---:|---:|---:|
| 12 qubits × 4 layers | Eager | 35.02 s | 32.49 s | 29.56 s | 9.0% |
| 12 qubits × 4 layers | Capture Graph | 35.02 s | 32.42 s | 28.91 s | 10.8% |
| 20 qubits × 10 layers | Eager | 59.02 s | 63.25 s | 34.72 s | 45.1% |
| 20 qubits × 10 layers | Capture Graph | 60.54 s | 63.82 s | 34.04 s | 46.7% |

Pauli measurements with fixed real weights reduce a flat amplitude vector. CUDA contractions group adjacent axes that move together and add unit axes so several permutations can share a kernel. The 20-qubit workload compiled 4 `fuse_transpose` variants, down from 11. With the disk cache populated, a fresh process took 0.60 s (Eager) or 0.56 s (Capture Graph) for the optimized 20-qubit first call. In a separate test with five warmups after the first call, median latency over ten in-process CUDA Graph replays went from 3.49 to 3.47 ms at 12 qubits and from 26.12 to 25.69 ms at 20 qubits.

#### Other circuits

- **Statevector batched sampling (8192 shots)**: At 12 / 20 / 24 qubits, Jittor capture+graph takes **1.07 ms / 2.53 ms / 10.2 ms** (vs. JAX `jit` 0.62 / 1.03 / 1.77 ms; PyTorch eager 46.3 / 76.7 / 93.3 ms).
- **`DMCircuit` (2-layer depolarizing)**: At 8 / 12 qubits, Jittor capture+graph takes **2.97 ms / 62.0 ms** (vs. JAX `jit` 1.19 / 22.5 ms; TF XLA 1.50 / 22.4 ms; PyTorch eager 101.4 / 147.3 ms).
- **`MPSCircuit` (4 layers, bond dimension χ = 16)**: At 8 / 16 / 32 qubits, Jittor eager takes **354.7 ms / 957.6 ms / 13.6 s**, trailing JAX `jit` (26.9 / 64.6 / 145.8 ms) and TF `tf.function` (83.5 / 184.3 / 384.7 ms).

### 5.3 First-order gradient memory

This separate experiment used a single **RTX 6000D**, CUDA 12.8, Jittor 2.0.2, and TensorCircuit-NG 1.10.0. The 4-layer TFIM used a `complex64` state vector and `float32` parameters with seed 1234. Each step synchronized both energy and gradients. Peaks measure device memory tracked by the Jittor allocator. Total process usage can be higher. Steady-state statistics cover five runs after the first call.

| Qubits | Gradient mode | First peak | Steady-state peak | Median steady-state step |
| --- | --- | ---: | ---: | ---: |
| 24 | Default | 47.13 GiB | 48.13 GiB | 441.75 ms |
| 24 | `memory_efficient=True` | 13.00 GiB | 14.00 GiB | 462.00 ms |
| 26 | `memory_efficient=True` | 54.01 GiB | 59.51 GiB | 1424.21 ms |

At 24 qubits, steady-state peak memory fell **70.9%** and median step time rose **4.6%**. Energy and gradients matched the default mode exactly. At 26 qubits, the low-memory mode differentiated all 51 Pauli terms in one call. To limit reference memory, we summed default-mode results in groups of up to six terms. The absolute energy error was 1.91×10⁻⁶ and the maximum absolute error across 208 gradient entries was 2.15×10⁻⁶.

Run these commands from the repository root with the plugin installed. The 24-qubit limit of 20 GiB applies to both peaks in low-memory mode only. Allow enough GPU memory for the full default-mode comparison.

```bash
python scripts/gpu_benchmark.py memory --qubits 24 --max-peak-gib 20 --repeats 5
python scripts/gpu_benchmark.py memory --qubits 26 --reference-group-size 6 --repeats 5
```

Run `JTTC_LARGE_VQE=1 bash scripts/gpu_regression.sh` to include both checks in the GPU regression suite with three steady-state runs each.

### 5.4 Fused measurements with graph retention

We reran the 4-layer TFIM from Section 5.3 on an RTX 6000D. Both paths use default `K.value_and_grad` and retain the graph. The baseline calls `c.expectation_ps` per term. [`K.pauli_expectation`](usage_en.md#fused-measurements) computes `Hψ` for all terms in one pass. Timings include circuit construction, measurement and backward execution. The fixed operator is prepared outside the loop. Five synchronized steps follow the first call. Peaks cover live tensors tracked by the Jittor allocator. The process also uses memory for caches and the CUDA context.

| Qubits | Measurement | First peak | Steady-state peak | Median steady-state step |
| --- | --- | ---: | ---: | ---: |
| 24 | Per term | 47.26 GiB | 48.51 GiB | 442.85 ms |
| 24 | Fused | 0.50 GiB | 1.01 GiB | 85.87 ms |
| 26 | Fused | 2.01 GiB | 3.53 GiB | 103.12 ms |

At 24 qubits, steady-state peak memory fell **97.9%** and steps ran **5.16× faster**. Absolute energy error was 3.81×10⁻⁶ and maximum absolute gradient error was 1.43×10⁻⁶. At 26 qubits we fused all 51 terms. Only the reference used groups of up to six terms. We did not measure the full per-term baseline at this size. Absolute energy error was 2.86×10⁻⁵ and maximum absolute error across 208 gradient entries was 1.91×10⁻⁶.

The table covers energy and first gradients only. Contraction paths and memory requirements vary by circuit. We also checked two forms of graph reuse separately.

- **Repeated backward passes** on one forward result produced identical gradients at both sizes. Add `--check-hvp` to repeat this check after timing and compare a Hessian-vector product against a central difference along a unit vector with step 0.005. The relative L2 error was below 0.1% at both sizes.
- **Whole-step replay with changed parameters** matched eager fused energies and gradients at every step. Seven calls to a step wrapped with `K.capture_step` at each size yielded one capture and five replays, including three CUDA Graph replays.

```bash
python scripts/gpu_benchmark.py fusion --qubits 24 --max-peak-gib 20 --repeats 5
python scripts/gpu_benchmark.py fusion --qubits 26 --max-peak-gib 80 --reference-group-size 6 --repeats 5
```

The memory limits apply only to the fused path. The 24-qubit comparison still requires room for the per-term baseline. Add `--reference-group-size 6` to run a grouped numerical check on a smaller GPU.

#### Automatic fusion with existing calls

On an RTX 6000D we timed the forward and gradient of an 18-qubit, four-layer TFIM with 35 terms. Both paths retain the graph and use the same `expectation_ps` expression. The baseline uses `jtc.disable_pauli_fusion()`. Automatic fusion ran first, so initialization order affects first-call timings. Subsequent steps report the median of five synchronized calls and the peak live tensor memory tracked by Jittor during those calls.

| Path | First call | Subsequent step | Peak live memory |
| --- | ---: | ---: | ---: |
| Per term | 413.2 ms | 113.0 ms | 598.5 MiB |
| Automatic fusion | 635.8 ms | 84.7 ms | 92.0 MiB |

The energy difference was zero and the maximum absolute gradient difference was `9.54e-7`. Repeating backward on one forward result produced identical gradients. The Hessian-vector product had a relative error of `3.11e-4` against central differences.

```bash
python scripts/gpu_benchmark.py fusion --auto-fusion --qubits 18 --repeats 5 --check-hvp
```

### 5.5 MPS replay and higher derivatives

These four-layer TFIM measurements ran on one RTX 6000D on 2026-12-14 with Jittor 2.0.2, TensorCircuit 1.10.0 and TensorNetwork-NG 0.5.4 plus local patch `0d8628f` on `perf/release-mps-closures`. The patch removes a reference cycle by capturing only the backend in decomposition functions. Replay also works with the released dependency. The improvement to eager MPS object lifetime requires the separate patch.

Medians include device synchronization and any capture work after the excluded first call. Compiled kernels were cached. MPS baselines use default QR and replay uses `regularize_qr=True`.

| Workload | Samples per mode | Baseline | Optimized |
| --- | ---: | ---: | ---: |
| 16-qubit MPS, bond limit 16 | 24 | Eager 838.10 ms | Jittor step replay 503.39 ms |
| 5-qubit MPS, untruncated | 20 | Eager 100.19 ms | CUDA Graph enabled 9.62 ms |
| 6 qubits, four Hessian-vector products | 10 | Rebuild 140.94 ms | Shared gradient 85.88 ms |

The 16-qubit step replayed 23 times with a maximum of 517.72 ms, 51,255 live operators at every replay synchronization and zero CUDA Graph launches. The 5-qubit step used CUDA Graphs for 17 of 19 replays. The two circuits differ in size and truncation. These samples cannot rule out compilation stalls with other circuits or cold caches. The HVP benchmark checks all four directions. Retained graphs still consume device memory.

```bash
python scripts/gpu_benchmark.py mps --qubits 16 --repeats 24
python scripts/gpu_benchmark.py mps_graph --qubits 5 --repeats 20
python scripts/gpu_benchmark.py hvp --qubits 6 --repeats 10
```

For execution-mode guidance and troubleshooting, see the [Usage Guide](usage_en.md#11-performance-guidance-and-troubleshooting).
