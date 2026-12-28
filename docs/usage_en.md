# Usage Guide

[中文](usage.md) | English

This guide covers practical workflows for developing, training, and tuning quantum circuits on CPU and NVIDIA GPU with **jittor-tensorcircuit**, including environment setup, circuit classes, automatic differentiation, native batching, whole-graph replay (CUDA Graphs), optimizers, RNG management, device placement, DLPack interoperability, and troubleshooting.

> For quick installation and representative performance curves, see the [project README](../README_en.md). For the full benchmark environment, methodology, and per-workload tables, see [GPU Benchmark Details](benchmark_en.md).

## Contents

- [1. Environment Setup and Device Initialization](#1-environment-setup-and-device-initialization)
- [2. Backend Registration, Precision, and Contractors](#2-backend-registration-precision-and-contractors)
- [3. Quantum Circuit Workflows](#3-quantum-circuit-workflows)
- [4. Measurement and Sampling](#4-measurement-and-sampling)
- [5. Automatic Differentiation and Higher-Order Derivatives](#5-automatic-differentiation-and-higher-order-derivatives)
- [6. Batching (`vmap` and `vvag`)](#6-batching-vmap-and-vvag)
- [7. Whole-Graph Replay and CUDA Graphs (`capture_step`)](#7-whole-graph-replay-and-cuda-graphs-capture_step)
- [8. Optimizer Adapter (`K.optimizer`)](#8-optimizer-adapter-koptimizer)
- [9. Random Number Generation](#9-random-number-generation)
- [10. Device Management and DLPack Interoperability](#10-device-management-and-dlpack-interoperability)
- [11. Performance Guidance and Troubleshooting](#11-performance-guidance-and-troubleshooting)

---

## 1. Environment Setup and Device Initialization

### 1.1 Installation

Because `jittor==2.0.2` is not yet published on PyPI, this release pins [Jittor](https://github.com/Jittor/jittor) `2.0-refactor` branch commit [`cb4804ae17084e3c49189c0235773f64ab6b170f`](https://github.com/Jittor/jittor/commit/cb4804ae17084e3c49189c0235773f64ab6b170f). You can install directly or from a local clone using [`requirements/source.txt`](../requirements/source.txt):

```bash
# Option 1: Direct install (no clone required; you can also replace step 2 with a release .whl file)
python -m venv .venv
source .venv/bin/activate
python -m pip install "jittor @ git+https://github.com/Jittor/jittor.git@cb4804ae17084e3c49189c0235773f64ab6b170f"
python -m pip install "git+https://github.com/Jittor/jittor-tensorcircuit.git"
```

```bash
# Option 2: Install from a local clone
git clone https://github.com/Jittor/jittor-tensorcircuit.git
cd jittor-tensorcircuit
python -m venv .venv
source .venv/bin/activate

# Base installation
python -m pip install -r requirements/source.txt .

# Optional GPU extra (CuPy, e.g., for CUDA DLPack interoperability)
python -m pip install -r requirements/source.txt ".[gpu]"
```

### 1.2 CPU and CUDA Environment Variables

Jittor 2.0 does not automatically download a CUDA toolkit on import. Configure the target device before running code. The helper scripts reuse an active virtual environment if present, or fall back to `.venv` in the repository root.

- **CPU mode**:
  ```bash
  source scripts/activate_cpu.sh
  ```
  Equivalent manual setup:
  ```bash
  export JT_BUILD_NVCC_PATH=""
  unset nvcc_path
  export JITTOR_HOME="${XDG_CACHE_HOME:-$HOME/.cache}/jittor-tensorcircuit/cpu"
  ```

- **CUDA mode** (benchmarks use CUDA 12.2 + cuDNN 8):
  ```bash
  export JTTC_CUDA_ROOT=/path/to/cuda12.2_cudnn8_linux
  source scripts/activate_gpu.sh
  python scripts/gpu_smoke.py  # Quick check for CUDA allocation and circuit gradients
  bash scripts/gpu_regression.sh  # Dev tests for CUDA Graph, QR, MPS, chunking and sparse matrices
  ```
  `activate_gpu.sh` points `JT_BUILD_NVCC_PATH`, `CUDA_PATH`, and `LD_LIBRARY_PATH` to `$JTTC_CUDA_ROOT` so that Jittor and optional CuPy resolve cuBLAS, cuSOLVER, and cuDNN from the same toolkit.

- **Custom JIT cache directory**: By default, compiled artifacts are separated by device under `${XDG_CACHE_HOME:-$HOME/.cache}/jittor-tensorcircuit/{cpu,cuda}`. Override the parent directory via `JTTC_CACHE_BASE` (or set `JITTOR_HOME` directly).

### 1.3 Enabling CUDA in Python

When running on GPU, set `jt.flags.use_cuda = 1` before creating tensors or building circuits (or launch Python with `use_cuda=1` in the environment):

```python
import jittor as jt

jt.flags.use_cuda = 1  # Set to 0 for CPU
```

> [!TIP]
> On a new machine or after clearing the cache, running a new circuit structure compiles CUDA kernels on demand (~1–1.5 min for typical VQE circuits). Compiled kernels persist in `JITTOR_HOME`, so subsequent runs do not recompile.

### 1.4 Ascend 910B (ACL)

Use an ACL-enabled Jittor build and CANN (compatible with 8.0.RC3). From the repository root, check `npu-smi info` and set `ASCEND_RT_VISIBLE_DEVICES` to the logical ID of an idle NPU. Set `JTTC_CANN_ROOT` if the directory containing `set_env.sh` differs from `/usr/local/Ascend/ascend-toolkit`.

```bash
source scripts/activate_ascend.sh
bash scripts/ascend_regression.sh
```

In Python, set `jt.flags.use_acl = 1` before creating tensors. The script runs the smoke checks and `python -m pytest -q --jittor-device=acl tests/`. If CANN lacks `aclmdlRI` graph capture, `capture_step(..., record=True)` falls back to replay.

---

## 2. Backend Registration, Precision, and Contractors

### 2.1 Registering and Selecting the Backend

`jtc.enable()` registers the `"jittor"` backend with `tensorcircuit`, `tensornetwork`, `tc.interfaces`, and optional `autoray` (used by `cotengra` contractions). Calling `enable()` multiple times is idempotent and safe:

```python
import jittor as jt
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jt.flags.use_cuda = 0  # Set to 1 after configuring CUDA
jtc.enable()
K = tc.set_backend("jittor")
```

All native TensorCircuit classes and APIs will then run on `JittorBackend`.

### 2.2 Precision and Tensor Conversion

- **Recommended precision**: `complex64` (with `float32` parameters) is the primary supported precision on CPU and CUDA:
  ```python
  tc.set_dtype("complex64")
  ```
- **Double precision (`complex128`)**: Scoped operators and higher-order derivatives are verified, but full `complex128` coverage is not yet complete. Prefer `complex64` for standard workloads.
- **Conversion semantics**: `K.convert_to_tensor(x, dtype=None)` preserves NumPy array dtypes and follows PyTorch-like defaults for Python scalars and sequences (`float → float32`, `complex → complex64`, `int → int64`, `bool → bool`). Pass `np.float32` explicitly for circuit parameters under `complex64` to avoid unintended `float64` promotion.

### 2.3 Selecting a Tensor-Network Contractor

Standard TensorCircuit contractors work directly:

```python
tc.set_contractor("greedy")  # Recommended default for most circuits
# tc.set_contractor("plain") # Fixed linear contraction for small circuits or baselines
```

If `cotengra` or `omeco` is installed, you can also attach a custom contractor optimizer:

```python
import cotengra as ctg

opt = ctg.ReusableHyperOptimizer(
    methods=["greedy"],
    reconf_opts={},
    max_repeats=32,
    progbar=False,
)
tc.set_contractor("custom", optimizer=opt, preprocessing=True)
```

---

## 3. Quantum Circuit Workflows

The plugin reuses native TensorCircuit-NG circuit classes directly—no Jittor-specific circuit code is required.

### 3.1 Statevector Circuits (`Circuit`)

```python
import numpy as np
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jtc.enable()
K = tc.set_backend("jittor")
tc.set_dtype("complex64")


def energy(params):
    n = params.shape[1]
    c = tc.Circuit(n)
    for i in range(n):
        c.h(i)
    for layer in range(params.shape[0]):
        for i in range(n - 1):
            c.rzz(i, i + 1, theta=params[layer, i])
        for i in range(n):
            c.rx(i, theta=params[layer, i])
    # Both expectation((gate, [q])) and expectation_ps(...) are supported
    e = sum(c.expectation_ps(z=[i, i + 1]) for i in range(n - 1))
    e = e - sum(c.expectation_ps(x=[i]) for i in range(n))
    return K.real(e)


params = K.convert_to_tensor(np.full((2, 4), 0.2, dtype=np.float32))
val, grad = K.value_and_grad(energy)(params)
print("energy:", K.numpy(val), "grad shape:", grad.shape)
```

See [`examples/vqe_eager.py`](../examples/vqe_eager.py) for a minimal runnable script.

### 3.2 Hamiltonian Expectations

#### Fused measurements

After `jtc.enable()`, the Jittor backend automatically combines Pauli measurements on the same cached `tc.Circuit` state. Existing `x/y/z` and `ps` calls work unchanged.

```python
def energy(theta, weights):
    c = tc.Circuit(2)
    c.ry(0, theta=theta)
    c.cnot(0, 1)
    rows = [[3, 3], [1, 1], [0, 3]]
    return K.real(sum(weights[i] * c.expectation_ps(ps=row)
                      for i, row in enumerate(rows)))
```

Use `+`, `-`, `+=`, `-=`, Python `sum` or scalar multiplication. To keep the moments in order for a custom reduction, use `K.stack([c.expectation_ps(ps=p) for p in rows])`. Fixed real sums directly compute `Hψ`. Trainable scalars and complex weights retain the coefficient operations. Training steps still support `K.capture_step(K.value_and_grad(...))`, and `K.linearize_grad` supports mixed higher derivatives.

Adding a gate starts a new group. Noise, light cones, `reuse=False`, native vmap, MPS and density matrices keep their original paths. Single measurements remain Jittor tensors. A fused sum depends directly on circuit parameters and coefficients. To differentiate with respect to the individual measurement outputs themselves or reproduce the per-term baseline, build the expression inside `with jtc.disable_pauli_fusion():`. Calling `.item()` per term forces early execution. For very long sums or batched weights, the explicit API below avoids repeated Python accumulation.

For a Pauli Hamiltonian with fixed real coefficients, build the measurement once outside the training loop. It computes `Hψ` with bit flips and sign masks, avoiding both a matrix and a separate state vector per term. The default gradient settings retain the graph.

```python
import jittor as jt

# H = -Z₀Z₁ - 0.5 X₀ - 0.5 X₁
measure = K.pauli_expectation([[3, 3], [1, 0], [0, 1]], [-1.0, -0.5, -0.5])


def energy(theta):
    c = tc.Circuit(2)
    c.ry(0, theta=theta)
    c.ry(1, theta=theta)
    return measure(c.state())


theta = K.convert_to_tensor(np.float32(0.3))
value, grad = K.value_and_grad(energy)(theta)
curvature = K.grad(K.grad(energy))(theta)
jt.sync([value, grad, curvature], device_sync=True, weak_sync=False)
```

Codes 0, 1, 2, 3 denote I, X, Y, Z in circuit order. Supply the fixed codes as Python or NumPy data. Weights default to one. The input is one pure state of shape `(2**n,)` or `(2,) * n`, up to 30 qubits. Computation follows the state's `complex64` or `complex128` precision and preserves its norm factor. A one-dimensional host array of real-valued coefficients at construction keeps the original fast path.

**Trainable coefficients** can be passed as a second argument to the measurement. Omitting that argument uses the original defaults. This example differentiates both the circuit and coefficients.

```python
measure = K.pauli_expectation([[3, 3], [1, 0], [0, 1]])

def loss(theta, weights):
    c = tc.Circuit(2)
    c.ry(0, theta=theta)
    c.ry(1, theta=theta)
    return measure(c.state(), weights)

weights = K.convert_to_tensor(np.array([-1, -0.5, -0.5], np.float32))
step = K.capture_step(K.value_and_grad(loss, argnums=(0, 1)))
try:
    for _ in range(7):
        value, (dtheta, dw) = step(theta, weights)
        weights = K.stop_gradient(weights - 0.01 * dw)
finally:
    step.invalidate()
```

- Supply dynamic weights as one Jittor tensor of type `float32`, `float64`, `complex64` or `complex128`. Combine scalar tensors with `K.stack`. A tensor can also be the default at construction. Pass changing weights explicitly to `step` with stable shape and dtype. Rebuild the measurement if the Pauli strings change.
- Coefficients of shape `(..., T)` share the T Pauli expectations on one state and give results of shape `(...,)`. Complex tensor weights retain the complex result. Choose a real objective such as `K.real(y)`, `K.imag(y)` or `(jt.conj(y) * y).real` and reduce batches to a scalar. For the real example above, `K.linearize_grad(lambda p: loss(*p), (theta, weights))` reuses the graph for mixed Hessian-vector products.
- With `apply = K.pauli_mvp(strings)`, `apply(psi, weights)` returns `Hψ` with the weight batch dimensions followed by the state shape. Batched products store one output state per weight vector. Prefer `pauli_expectation` when only energies are needed.

On CUDA, synchronize concurrent derivative graphs together before reading individual results as shown above. See [fused measurement results](benchmark_en.md#54-fused-measurements-with-graph-retention).

**Graph reuse** works with a measurement built before capture. Record the whole training step with `step = K.capture_step(K.value_and_grad(energy))`, then call `step(theta)` with new parameter values of the same shape and dtype. If the fixed Hamiltonian changes, call `step.invalidate()` and record with the new measurement. As usual, complete differentiation inside the replayed step. For repeated backward passes on one forward result, use `loss = energy(theta)` and `jt.grad(loss, theta, retain_graph=True)` directly.

#### Sparse matrix measurements

If you also need the sparse matrix, build it once and use `operator_expectation` for the expectation value.

```python
import numpy as np
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jtc.enable()
K = tc.set_backend("jittor")
tc.set_dtype("complex64")

n = 8
structures, weights = [], []
for i in range(n - 1):
    term = [0] * n
    term[i] = 3      # Z
    term[i + 1] = 3  # Z
    structures.append(term)
    weights.append(1.0)
for i in range(n):
    term = [0] * n
    term[i] = 1      # X
    structures.append(term)
    weights.append(-1.0)

# Build a SciPy COO matrix on the host, then import into Jittor (COO or CSR)
coo_np = tc.quantum.PauliStringSum2COO(structures, weights, numpy=True)
H_coo = K.coo_sparse_matrix_from_numpy(coo_np)
# Optional CSR conversion: H_csr = K.sparse_csr_from_coo(H_coo)


def sparse_energy(params):
    c = tc.Circuit(n)
    for i in range(n):
        c.rx(i, theta=params[0, i])
    for i in range(n - 1):
        c.cnot(i, i + 1)
    for i in range(n):
        c.rz(i, theta=params[1, i])
    return K.real(tc.templates.measurements.operator_expectation(c, H_coo))


params = K.convert_to_tensor(np.random.randn(2, n).astype(np.float32))
val, grad = K.value_and_grad(sparse_energy)(params)
```

Reuse `H_coo` directly within one training run. If several experiments repeatedly construct the same Hamiltonian, they can share a cache.

```python
cache = K.pauli_sum_cache()
H = cache.get(structures, weights, format="csr")  # Default format is coo
assert cache.get(structures, weights, format="csr") is H
cache.clear()  # Existing references to H remain valid
```

Each cache retains the most recent matrix, keyed by Pauli codes, coefficients, format, precision and device. Build it from fixed Python or NumPy inputs outside `capture_step`. Treat the returned matrix as read-only. The first build still pays the full cost. Record a new step if the matrix in its closure changes.

For a fixed sparsity pattern, `H2 = K.sparse_with_values(H, values)` reuses COO or CSR indices and preserves gradients to the new entries. Supply the same shape and storage order as `H.values`. These entries represent matrix elements, distinct from the original Pauli coefficients. Rebuild if a previously cancelled entry becomes nonzero.

### 3.3 Noisy Density-Matrix Circuits (`DMCircuit`)

After `jtc.enable()`, TensorNetwork orders automatic traces on a Jittor node by the lower axis of each pair. Repeated contractions of the same circuit can then share compiled transpose kernels. Explicit calls to `flatten_edges(edges)` keep the supplied order.

Built-in noise channels (such as `depolarizing`) and custom Kraus operators (`general_kraus`) are supported, including differentiation with respect to both gate and noise parameters:

```python
def noisy_loss(p):
    c = tc.DMCircuit(2)
    c.x(1)
    c.ry(0, theta=0.2)
    c.depolarizing(1, px=p, py=0.5 * p, pz=0.25 * p)
    return K.real(c.expectation_ps(z=[1]))


p = K.convert_to_tensor(np.asarray(0.12, dtype=np.float32))
val, grad = K.value_and_grad(noisy_loss)(p)
```

### 3.4 Matrix Product State Circuits (`MPSCircuit`)

Supports SVD truncation by maximum bond dimension, absolute or relative truncation error, or both, with differentiation through truncated states and expectations:

```python
split_cfg = {
    "max_singular_values": 16,
    # Optional error-based truncation:
    # "max_truncation_err": 1e-3,
    # "relative": True,
}


def mps_energy(params):
    c = tc.MPSCircuit(6, split=split_cfg)
    for i in range(6):
        c.ry(i, theta=params[i])
    for i in range(5):
        c.cnot(i, i + 1)
    return K.real(c.expectation_ps(z=[0, 5]))
```

> [!NOTE]
> For a fixed bond limit, use `step = K.capture_step(K.value_and_grad(mps_energy), record=False)` to replay the whole Jittor step. CuPy SVD currently synchronizes with the host. Error-based truncation can also change tensor shapes.

With `split={}`, try `record=True` on CUDA. Check `step.stats["replayed"]` for Jittor replay and `step.stats["graph"]` for CUDA Graph launches. Triangular systems of order up to 64 use device-side back substitution. Larger systems use the native solver and may prevent CUDA recording.

By default, `K.capture_step` uses `regularize_qr=True` to protect small QR/RQ diagonals on device on each replay. This path supports first-order gradients only. For higher derivatives through full-rank QR/RQ inside the step, pass `regularize_qr=False`. Eager QR/RQ outside the step is unchanged.

### 3.5 Particle-Number-Conserving Circuits (`U1Circuit`)

```python
def u1_energy(theta):
    c = tc.U1Circuit(4, k=2, filled=[0, 1])
    c.swap(1, 2)
    c.rzz(0, 2, theta=theta)
    return K.real(c.expectation_ps(z=[0, 2]))


theta = K.convert_to_tensor(np.asarray(0.37, dtype=np.float32))
val, grad = K.value_and_grad(u1_energy)(theta)
```

---

## 4. Measurement and Sampling

### 4.1 Projective Measurement (`measure`)

```python
c = tc.Circuit(2)
c.h(0)
c.cnot(0, 1)

# Pass explicit status values for deterministic measurement
status = K.convert_to_tensor(np.asarray([0.25, 0.25], dtype=np.float32))
outcome, prob = c.measure(0, 1, with_prob=True, status=status)
```

### 4.2 Batched Sampling (`sample`)

TensorCircuit exposes two sampling paths:

- **Statevector inverse-CDF sampling (`allow_state=True`)**: Materializes the full statevector and samples in parallel. Fast on GPU when the state fits in memory (e.g., ≤ 24 qubits), and compatible with `K.capture_step` when external `status` is supplied.
- **Tensor-network sequential sampling (`allow_state=False`)**: Avoids materializing the full $2^n$ statevector.

For `float32` probabilities, `K.probability_sample` uses `float64` for normalization, cumulative masses and search thresholds. This preserves the state precision and random stream while increasing the memory needed for cumulative probabilities. A `status` of shape `(shots,)` selects outcomes from the global CDF. Above 4096 outcomes, the two columns of `(shots, 2)` select a block and then an outcome within it, which is also the default draw shape. For fixed uniforms, samples near a CDF boundary may differ from older versions.

```python
c = tc.Circuit(4)
for i in range(4):
    c.h(i)

# 1. Reproducible sampling with an explicit random generator
g = K.get_random_state(42)
samples_int = c.sample(
    batch=1024,
    allow_state=True,
    format="sample_int",
    random_generator=g,
)

# 2. Sampling with external uniform status tensor (compatible with capture_step)
u = K.convert_to_tensor(np.random.rand(1024).astype(np.float32))
samples_bin = c.sample(
    batch=1024,
    allow_state=True,
    format="sample_bin",
    status=u,
)

# 3. Bitstring count dictionary
counts = c.sample(batch=1024, allow_state=True, format="count_dict_bin")
```

---

## 5. Automatic Differentiation and Higher-Order Derivatives

### 5.1 `K.grad` and `K.value_and_grad`

- **Real scalar output contract**: Differentiated functions must return a **real scalar `jt.Var`** (`shape == ()` and floating-point dtype). Quantum expectations are typically complex—always wrap them with `K.real(...)` before returning, or `TypeError` / `ValueError` will be raised.
- **Supported features**:
  - Single argument, multiple arguments (`argnums=(0, 1)`, including negative indices such as `argnums=-1`)
  - Nested pytree arguments (`dict`, `list`, `tuple`, `namedtuple`, `OrderedDict`, etc.)
  - Auxiliary outputs (`has_aux=True`): `value_and_grad` returns `(result, grads)` where `result = (loss, aux...)`; `grad` returns `(grads, aux_tuple)`
  - Positional alias isolation and zero gradients for unused/stopped leaves (with Jittor's unused-target warnings suppressed)

```python
params = {
    "rx": K.convert_to_tensor(np.array([0.2, -0.4], dtype=np.float32)),
    "rz": [K.convert_to_tensor(np.array([0.1, 0.3], dtype=np.float32))],
}


def objective(tree, weight):
    c = tc.Circuit(2)
    c.rx(0, theta=tree["rx"][0])
    c.rx(1, theta=tree["rx"][1])
    c.cnot(0, 1)
    c.rz(0, theta=tree["rz"][0][0])
    c.rz(1, theta=tree["rz"][0][1])
    energy = K.real(c.expectation_ps(z=[0, 1]))
    return weight * energy, energy  # (loss, aux)


weight = K.convert_to_tensor(np.asarray(2.0, dtype=np.float32))
(loss_val, raw_energy), (tree_grad, weight_grad) = K.value_and_grad(
    objective, argnums=(0, 1), has_aux=True
)(params, weight)
```

#### Reducing memory use for first-order gradients

When GPU memory is limited, set `memory_efficient=True` on `K.grad` or `K.value_and_grad`. This delays forward execution and frees the graph during the backward pass. Using the example above, detach the gradient with `K.stop_gradient` before updating the weight manually.

```python
step = K.value_and_grad(objective, argnums=1, has_aux=True, memory_efficient=True)
(loss_val, raw_energy), dw = step(params, weight)
weight = weight - 0.05 * K.stop_gradient(dw)
```

The returned loss, auxiliary tensors, and gradients cannot be differentiated again. Keep the default `False` for higher derivatives or differentiation inside native `vmap`. Memory savings and runtime depend on the circuit. See the [benchmark results](benchmark_en.md#53-first-order-gradient-memory).

### 5.2 Stopping Gradients (`K.stop_gradient`)

`K.stop_gradient(x)` returns a detached tensor (`x.detach().stop_grad()`) and also clears any internal first-order-only guard (e.g., from rank-deficient QR), allowing safe reuse in subsequent objectives.

### 5.3 `vjp`, `jvp`, Jacobians, and Hessians

- `K.vjp(f, inputs, v)`: Reverse-mode vector-Jacobian product with `create_graph=True` retained for higher-order composition.
- `K.jvp(f, inputs, v)`: Forward-mode Jacobian-vector product supporting real and complex tensors.
- `K.jacfwd` / `K.hessian`: Inherited TensorCircuit implementations verified on real-parameter entangled-circuit Hessians and scoped linear-algebra HVPs (`inv`, `det`, `solve`, full-rank `qr`, non-degenerate `svd`/`eigh`).
- **Known boundaries**: Rank-deficient `qr`/`rq` uses a first-order-only regularized VJP and explicitly raises `RuntimeError` if differentiated a second time rather than returning silent zeros. General complex/pytree Jacobians and degenerate-spectrum higher-order derivatives remain outside verified scope.

#### Reusing the first gradient

```python
value, grad, hvp = K.linearize_grad(energy, theta)
hv1, hv2 = hvp(v1), hvp(v2)
```

`energy` takes a tensor or parameter tree and returns a real scalar. Match each direction to the parameter structure, shapes and dtypes. Directions are constants under the real inner product, including for complex tensors. Each call builds just the backward pass for that direction and preserves derivatives with respect to the original parameters. Linearize again at each new parameter point. Release the closure and related tensors when done to free the graph.

To differentiate within a replayed step, use `K.capture_step(lambda p, v: K.linearize_grad(energy, p)[2](v))`. Enable grad mode and avoid native `vmap` and first-order-only operations.

### 5.4 Note on `K.jit`

`K.jit(f)` is a pass-through in `JittorBackend` that returns `f` unchanged for eager execution; passing `jit_compile=True` raises `NotImplementedError`. Use [`K.capture_step`](#7-whole-graph-replay-and-cuda-graphs-capture_step) for whole-graph execution and CUDA Graphs.

---

## 6. Batching (`vmap` and `vvag`)

`K.vmap` and `K.vvag` (alias for `K.vectorized_value_and_grad`) support two modes:

| Mode | Call | Mechanism | Best For |
| --- | --- | --- | --- |
| Native batching (default, `native=True`) | `K.vmap(f)` / `K.vvag(f)` | Jittor traces `f` once for the whole batch, even for one sample | Fixed-shape tensor computations in a single graph |
| Python loop | `K.vmap(f, native=False)` / `K.vvag(f, native=False)` | Calls `f` per sample and stacks matching pytree leaves | Data-dependent Python branches, per-sample side effects, stackable non-tensor outputs or external callbacks without batching rules |

### 6.1 Mapped vs. Shared Parameter Gradients

In `K.vvag`:
- **Mapped arguments** (listed in `vectorized_argnums`) receive per-sample gradients with the batch axis at dimension 0.
- **Shared arguments** (listed in `argnums` but not `vectorized_argnums`) receive gradients summed across the batch.

```python
import numpy as np
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jtc.enable()
K = tc.set_backend("jittor")


def sample_loss(sample_x, shared_theta):
    c = tc.Circuit(2)
    c.rx(0, theta=sample_x[0])
    c.ry(1, theta=sample_x[1])
    c.cnot(0, 1)
    c.rz(0, theta=shared_theta[0])
    c.rz(1, theta=shared_theta[1])
    return K.real(c.expectation_ps(z=[0, 1]))


batched_vag = K.vvag(
    sample_loss,
    argnums=(0, 1),          # Differentiate with respect to both arguments
    vectorized_argnums=0,    # Batch along axis 0 of sample_x only
)

batch_x = K.convert_to_tensor(np.random.randn(64, 2).astype(np.float32))
theta = K.convert_to_tensor(np.array([0.3, -0.2], dtype=np.float32))

values, (grad_x, grad_theta) = batched_vag(batch_x, theta)
# values.shape == (64,)
# grad_x.shape == (64, 2)
# grad_theta.shape == (2,)  <- sum of gradients across all 64 samples
```

See [`examples/vqe_vvag_native.py`](../examples/vqe_vvag_native.py) for a runnable script.

### 6.2 Caveats for `native=True`

- Native batching requires tensor leaves in the output pytree. It supports stateful random draws, COO/CSR operations with shared indices and shape, complex powers and contiguous DLPack round trips. For complex power gradients at a zero base, use an integer Python exponent.
- Unsupported operations raise without retrying, so side effects do not run twice. For example, `K.unique_with_counts` and one-argument `K.where(condition)` can produce different output lengths per sample. Pad variable-length results before stacking them in loop mode.
- For deterministic steps, use `K.capture_step(K.vvag(f))` to replay the batched training graph.

### 6.3 Limit the number of samples per graph

If the full batch uses too much memory, pass a positive integer `chunk_size` to `K.vvag`. Both batching modes support chunking.

```python
# Reuse the circuit and inputs from 6.1 and differentiate the shared parameter
step = K.vvag(sample_loss, argnums=1, vectorized_argnums=0, chunk_size=8)
values, grad_theta = step(batch_x, theta)
theta = theta - 0.05 * K.stop_gradient(grad_theta)
```

Each chunk runs differentiation and synchronizes before releasing its intermediate graph. The last chunk can be smaller. Outputs preserve sample order and shared gradients sum across chunks. By default, the function runs once per chunk. With `native=False`, it runs once per sample. Chunking supports first-order eager training only. External differentiation of outputs raises and `capture_step` refuses replay. Detach gradients for manual updates as shown above. The optimizer adapter handles this automatically. Omitting `chunk_size` preserves the existing behavior.

Run these benchmarks from the repository root. They synchronize device outputs, check agreement and report first-call time, subsequent samples, median and allocator peak memory. The sparse benchmark measures matrix construction and reuse separately from training.

```bash
python scripts/gpu_benchmark.py batch --batch 64 --chunk-size 8 --qubits 10
python scripts/gpu_benchmark.py sparse --qubits 16 --repeats 5
python scripts/gpu_benchmark.py mps --qubits 8 --repeats 7
python scripts/gpu_benchmark.py mps_graph --qubits 5 --repeats 20
python scripts/gpu_benchmark.py hvp --qubits 6 --repeats 10
```

The MPS benchmarks cover fixed SVD truncation and untruncated circuits. They check energies and gradients against eager execution and report timings, live operator counts and replay statistics. The HVP benchmark compares rebuilding and sharing the gradient graph across four directions.

### 6.4 Cache warmup and independent sample sharding

```bash
python scripts/tfim_sweep.py --qubits 5 --dtype complex128 --warmup-only
python scripts/tfim_sweep.py --qubits 5 --dtype complex128 --samples 8 --devices 0
python scripts/tfim_sweep.py --qubits 5 --dtype complex128 --samples 8 --devices 0,1
```

Warmup runs the first four-layer TFIM step on each selected device. New processes reuse compiled kernels in the same `JITTOR_HOME` and record their own graphs. JSON output separates setup and first-step times. Pass logical indices within the visible GPU set or `cpu`. Each process handles a contiguous sample range. The sample index determines the parameters and output order for energies and gradients. A single state must fit on one GPU. Results have been checked on one GPU and two CPU processes. Multiple physical GPUs remain unverified.

The [TenCirPauli example](../examples/tencirpauli_mvp.py) converts a Pauli sum to `K.pauli_mvp` and checks the result against the optional TenCirPauli 0.5 runtime.

---

## 7. Whole-Graph Replay and CUDA Graphs (`capture_step`)

`K.capture_step(f, *, record=True, regularize_qr=True)` is the primary acceleration tool for the Jittor backend. It traces a deterministic step—including internal forward and backward passes—and replays the captured graph directly on subsequent calls, eliminating per-step Python circuit construction and tensor-network planning overhead. On CUDA, `record=True` additionally attempts CUDA Graph recording.

By default, QR/RQ uses first-order regularization for replay. Pass `regularize_qr=False` for higher derivatives of full-rank QR/RQ inside the captured function.

### 7.1 Standard Training Loop Pattern

```python
import jittor as jt
import numpy as np
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jt.flags.use_cuda = 1  # Set to 0 for CPU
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
    return K.real(sum(c.expectation_ps(z=[i]) for i in range(4)))


params = K.convert_to_tensor(np.full((2, 4), 0.2, dtype=np.float32))
step = K.capture_step(
    K.value_and_grad(energy),
    record=bool(jt.flags.use_cuda),  # Use False on CPU, True on CUDA
)

try:
    for i in range(100):
        value, grad = step(params)
        params = params - 0.05 * grad
    print("stats:", step.stats)
    print("refused:", step.refused)
finally:
    step.invalidate()  # Release retained graph and CUDA Graph resources
```

See [`examples/vqe_capture_step.py`](../examples/vqe_capture_step.py) for a complete runnable script.

### 7.2 Input Rules, Limitations, and Diagnostics

Follow these rules when using `K.capture_step`:

1. **Complete autodiff inside the captured function**
   Wrap `K.value_and_grad(energy)` (or a forward-only function), not `energy` followed by an external `jt.grad`. Differentiating externally through replayed outputs is explicitly rejected with `RuntimeError`.
2. **Plain container inputs only**
   Only inputs composed of `jt.Var`, `None`, immutable Python scalars (`bool`, `int`, `float`, `str`), and **plain `tuple`, `list`, or `dict`** containers can replay. Custom objects, `namedtuple`, `OrderedDict`, `defaultdict`, or NumPy arrays trigger a replay barrier and fall back safely to eager execution so tensor leaves are never silently frozen as constants.
3. **Pass all changing numerical values as `jt.Var` arguments**
   Do not rely on mutable Python closures for changing parameters, learning rates, batch data, or sampling `status` tensors. Changing tensor shapes, dtypes, or scalar arguments automatically triggers a fresh capture for the new signature.
4. **Side effects and RNG**
   - Python side effects (such as `print` or list mutations) execute only during tracing/eager runs, not during replay.
   - Plugin RNG methods (`K.set_random_state`, `K.stateful_*`, `K.randn`, `K.random_uniform`) refuse capture and advance strictly in eager order.
5. **Inspecting capture diagnostics**
   - `step.stats`: Check `step.stats["captured"]`, `step.stats["replayed"]`, and `step.stats["graph"]` (`record=True` only requests CUDA Graph recording; verify `step.stats["graph"]` to confirm).
   - `step.refused`: `True` if the step hit a non-replayable operation and fell back to eager execution.
   - Always call `step.invalidate()` (e.g., in a `finally` block) when done to free retained graph memory.

---

## 8. Optimizer Adapter (`K.optimizer`)

`K.optimizer` accepts a **Jittor optimizer factory** (such as `functools.partial(jt.optim.Adam, lr=...)` or `functools.partial(jt.optim.SGD, lr=..., momentum=...)`) and initializes it lazily on the first `update(grads, params)` call over arbitrary parameter pytrees.

### 8.1 Training with Pytree Parameters

```python
from functools import partial
import jittor as jt
import numpy as np
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jtc.enable()
K = tc.set_backend("jittor")

params = {
    "angles": K.convert_to_tensor(np.array([0.8, -0.6], dtype=np.float32)),
    "bias": K.convert_to_tensor(np.asarray(-0.4, dtype=np.float32)),
}


def loss(tree):
    c = tc.Circuit(2)
    c.rx(0, theta=tree["angles"][0])
    c.ry(1, theta=tree["angles"][1])
    c.cnot(0, 1)
    c.rz(1, theta=tree["bias"])
    return K.real(0.7 * c.expectation_ps(z=[0, 1]) + 0.3 * c.expectation_ps(x=[1]))


opt = K.optimizer(partial(jt.optim.Adam, lr=0.05))
vag = K.value_and_grad(loss)

for step_idx in range(50):
    val, grads = vag(params)
    params = opt.update(grads, params)
    if step_idx % 10 == 0:
        print(f"step {step_idx}: loss = {float(K.numpy(val)):.6f}")
```

### 8.2 Combining `K.optimizer` with `K.capture_step`

Capture **only** the `value_and_grad` call and keep `opt.update(...)` outside the captured function:

```python
opt = K.optimizer(partial(jt.optim.Adam, lr=0.05))
fast_vag = K.capture_step(K.value_and_grad(loss), record=bool(jt.flags.use_cuda))

try:
    for _ in range(100):
        val, grads = fast_vag(params)
        params = opt.update(grads, params)
finally:
    fast_vag.invalidate()
```

### 8.3 Optimizer Contract

- `grads` and `params` must share the exact same pytree structure, leaf shapes, and dtypes. Parameter leaves must have gradients enabled (not `stop_grad`) and must not contain aliased leaves.
- `opt.update` updates the underlying `jt.Var` leaves in place while preserving object identity; subsequent updates must pass the same parameter `Var` objects in the same order.
- To resume from a checkpoint, construct the native optimizer inside your factory function and restore a copied `state_dict` via `load_state_dict(...)` before returning it.

---

## 9. Random Number Generation

The plugin provides both a default NumPy-backed RNG stream and an opt-in device-native Jittor stream, alongside stateless helpers.

### 9.1 Default NumPy Stream (`native=False`)

```python
# Attach default backend RNG K.g (numpy.random.Generator)
g = K.set_random_state(42)
x = K.implicit_randn((4,))          # Uses K.g

# get_only=True creates an isolated generator without overwriting K.g
g_local = K.set_random_state(123, get_only=True)
u = K.stateful_randu(g_local, (4,), low=-1.0, high=1.0, dtype="float32")
c = K.stateful_randc(g_local, a=5, shape=(8,), p=[1.0, 2.0, 0.0, 1.0, 4.0])
```

### 9.2 Native Device Stream (`native=True`)

To sample directly on the current CPU or CUDA device without fetching sample arrays to the host, pass `native=True` to use `jt.core.Generator`:

```python
g = K.set_random_state(17, get_only=True, native=True)

state = g.get_state()  # Same-device string checkpoint
a = K.stateful_randn(g, (1024,), dtype="float32")
b = K.stateful_randu(g, (1024,), dtype="float32")

# Restore on the same device to replay identically
g.set_state(state)
a_replay = K.stateful_randn(g, (1024,), dtype="float32")
```

> [!NOTE]
> - Native generators are bound to the device active at creation (`cpu` or `cuda:N`); states cannot be restored across devices and are not interchangeable with NumPy's `bit_generator.state`.
> - `K.randn(shape, dtype=..., seed=...)` and `K.random_uniform(shape, boundaries=..., dtype=..., seed=...)` provide stateless draws (seeded calls and `float64`/`complex128` draws use NumPy for determinism).
> - Native batching draws independent samples across the batch with either RNG stream. The `native` flag on `K.set_random_state` selects the stream independently of batching. RNG calls prevent `K.capture_step` replay. For replayable sampling, pass fresh random values as tensor inputs.

---

## 10. Device Management and DLPack Interoperability

### 10.1 Checking Residency and Moving Tensors

Because Jittor executes lazily, synchronize a tensor before checking its physical residency with `K.device(x)` or `x.location()`:

```python
x = K.ones((2, 2), dtype="complex64")
x.sync()
print("device:", K.device(x), "location:", x.location())  # e.g., "gpu:0" / "device" or "cpu" / "cpu"

# Explicit differentiable device transfer (does not mutate the source tensor)
x_cpu = K.device_move(x, "cpu")
x_gpu = K.device_move(x_cpu, "gpu:0")  # Also accepts "cuda" or "cuda:0"
```

### 10.2 DLPack Zero-Copy Interoperability

Exchange tensors with NumPy (CPU), CuPy (CUDA), or PyTorch via `K.to_dlpack` and `K.from_dlpack`:

```python
# Export to DLPack (requires contiguous storage; call .contiguous() on views first)
t = K.ones((3, 4), dtype="float32")
capsule = K.to_dlpack(t.contiguous())

# Import from an external DLPack producer or capsule
import numpy as np

arr = np.arange(6, dtype=np.float32).reshape(2, 3)
jt_var = K.from_dlpack(arr)
```

> [!WARNING]
> `K.to_dlpack` requires contiguous storage. Call `.contiguous()` on non-contiguous views before export. Within native `vmap`, `K.from_dlpack(K.to_dlpack(x))` preserves batch metadata. Return the imported tensor from the mapped function. External DLPack consumers see the physical batch axes.

---

## 11. Performance Guidance and Troubleshooting

### 11.1 Choosing an Execution Strategy

| Workload | Recommendation |
| --- | --- |
| Rapid VQE / QML prototyping with frequent circuit changes | Use eager mode directly (1.6–2.1× faster than PyTorch on 4–20 qubit GPU VQE) |
| Fixed-structure training loops (e.g., 50–1000 steps) | Wrap `K.value_and_grad(loss)` with `K.capture_step(..., record=bool(jt.flags.use_cuda))` and update parameters outside |
| Larger-scale Hamiltonians (16–24 qubits) | Pre-build a sparse matrix with `PauliStringSum2COO` + `K.coo_sparse_matrix_from_numpy` and use `operator_expectation` |
| Batched inputs or parameters | `K.vmap(f)` and `K.vvag(f)` default to `native=True`. Wrap deterministic steps in `K.capture_step` |
| Data-dependent Python branches, non-tensor outputs or unsupported callbacks | Pass `native=False` for a Python loop. Ensure output leaves can be stacked |
| Very large forward-only simulation (26–28 qubits on 80 GB GPU) | Forward-only simulation scales up to 28 qubits (tied with TF XLA, vs. 26 qubits for PyTorch / JAX) |
| Large first-order gradients | Try `memory_efficient=True`, tested on a 26-qubit, 4-layer TFIM on a single RTX 6000D |
| Fixed bond limit in `MPSCircuit` | Use `K.capture_step(f, record=False)` with the default `regularize_qr=True` for first-order training. Set `regularize_qr=False` for higher derivatives of full-rank QR/RQ |

### 11.2 Common Issues and Solutions

1. **First run on a new circuit takes ~1–1.5 minutes**
   This is expected cold-cache CUDA kernel compilation. Compiled artifacts persist in `JITTOR_HOME`, bringing subsequent warm-cache first calls down to ~2–3 seconds. In containers or clusters, place `JITTOR_HOME` (or `JTTC_CACHE_BASE`) on persistent local storage rather than slow network filesystems.

2. **`TypeError: grad requires a real scalar Jittor Var output` or `ValueError: grad requires a real scalar output`**
   TensorCircuit expectations return complex tensors; convert them with `K.real(...)` and reduce non-scalar outputs explicitly with `K.sum(...)` or `K.mean(...)`.

3. **`K.capture_step` is not replaying (`step.refused` is `True` or `step.stats["replayed"] == 0`)**
   Check in order:
   - Are any inputs non-plain containers (`namedtuple`, `OrderedDict`, NumPy arrays)? Convert them to plain `tuple`/`list`/`dict` and `jt.Var`.
   - Does the captured function invoke RNG methods (`K.randn`, `K.stateful_*`, `K.set_random_state`)? Generate `status` outside and pass it in as a tensor.
   - Is `optimizer.update(...)` inside `capture_step`? Move optimizer updates to the outer loop.

4. **`NotImplementedError: JittorBackend does not support function-level jit_compile=True`**
   `JittorBackend` does not implement `K.jit(..., jit_compile=True)`; switch to `K.capture_step`.

5. **CUDA `nvcc` not found or CuPy / cuSOLVER library mismatch**
   Ensure `JTTC_CUDA_ROOT`, `JT_BUILD_NVCC_PATH`, `CUDA_PATH`, and `LD_LIBRARY_PATH` all point to the same local CUDA 12.x + cuDNN toolkit, and unset legacy `nvcc_path` (use `source scripts/activate_gpu.sh` and verify with `python scripts/gpu_smoke.py`).
