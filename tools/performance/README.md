# Correctness-gated performance comparisons

Run TensorCircuit's Jittor and PyTorch backends in separate interpreters.
This initial harness measures eager execution, not function-level compilation,
optimizer throughput, peak memory, or a complete performance acceptance suite.
It never installs dependencies or modifies either backend.

The TFIM Hamiltonian and RZZ/RX ansatz follow TensorCircuit-NG's
`examples/benchmark_jax_vs_torch_vqe.py`. Here both backends use the same
`expectation_ps` Pauli-term sum and `plain` fixed reverse-linear contractor.
There is no path search, sparse-Hamiltonian expectation, or outer function JIT.
Consequently these numbers must not be directly compared with the original
example's sparse-operator/OMECO results.

The four default workloads are complex64 matrix multiplication, TFIM VQE forward,
VQE `value_and_grad`, and VQE `vvag`. The last compares the public backend
interfaces: Jittor currently uses its default loop fallback; PyTorch uses
native `vmap`. Both return every per-example loss and parameter gradient.

An additional `--workloads vqe_vvag_native` workload explicitly requests
Jittor's `vvag(..., native=True)` and compares it with PyTorch's native `vvag`.
It is not included in the four default workloads and does not change the
plugin's default loop behavior. Result provenance and the `batching` field
identify this opt-in path. The same full value/gradient checks gate its ratios;
unsupported batching operations fail without retrying through the loop.

## Expanded correctness-gated workloads

Candidate runs can also select the following workloads. They keep the same
process isolation, full output checks, source checks, and synchronization rules.
No additional workload is enabled implicitly in an old invocation.

| Workloads | Timed result and untimed checks |
| --- | --- |
| `matmul`, `matmul_value_and_grad` | Complete product, or sum of squared magnitudes of the product and both input gradients |
| `solve`, `solve_value_and_grad` | Complete matrix-RHS solution, or sum of squared magnitudes and both coefficient/RHS gradients |
| `qr`, `qr_value_and_grad` | Reduced Q/R factors, or weighted squared magnitudes of both factors and the complete input gradient |
| `mps_forward`, `mps_value_and_grad` | The same non-degenerate RZZ/RX TFIM energy as dense VQE, with no MPS truncation; complete state/energy/gradient also checked against dense execution |
| `cumsum`, `cumsum_value_and_grad` | Complete complex scan output, or squared-magnitude sum and complete input gradient; independently checked against NumPy's scan and analytic reverse-scan gradient |
| `svd`, `svd_value_and_grad` | Complete reduced U/S/VH factors, or nonuniform phase-invariant squared-magnitude loss using all three factors and the complete input gradient |
| `eigh`, `eigh_value_and_grad` | Complete eigenvalues/eigenvectors, or nonuniform phase-invariant loss using both and the complete input gradient; supports an explicit matrix batch |
| `mps_truncated_forward`, `mps_truncated_value_and_grad` | TFIM energy with a fixed SVD rank cap; complete truncated states compared across backends, energy checked independently from that state, and complete gradient compared when requested |
| `pauli_expectations` | All `2*nqubits-1` TFIM Pauli expectations, not only their scalar sum; each term checked independently from the complete state |
| `sample_state` | `Circuit.sample(..., allow_state=True, format="sample_int")` with shared external status; exact complete sample comparison and an independent inverse-CDF check; RNG generation is excluded |

`--matrix-shape M K N` selects `(M,K) @ (K,N)`, QR of `(M,K)`, and
solve with coefficients `(K,K)` and RHS `(K,N)`, SVD of `(M,K)`, and eigh
of `(K,K)`. Cumsum uses the `(M,K)` left input and `--scan-axis` (default `-1`).
Without it, `--matrix-size`
sets all three dimensions. `--matrix-batch B` adds a batch axis when B > 1.
`--matrix-layout transpose-left`, `transpose-right`, or `transpose-both`
prepares transpose views of the selected logical inputs outside the timer;
both gradients refer to those logical inputs, not their backing arrays.
These are public backend AD measurements: argument preparation may clone and
materialize a transpose view. Passing them does not prove that native Jittor
autograd can differentiate with respect to an intermediate transpose node.
QR and SVD are currently unbatched and contiguous; eigh is contiguous but
supports `--matrix-batch`. Cumsum supports contiguous or `transpose-left`
inputs and an optional matrix batch. Unsupported combinations fail at
argument parsing instead of silently flattening the batch dimensions.

QR inputs are full rank and well conditioned. Column phases are normalized
**after** timing, and Q/R are checked elementwise after this normalization.
Reconstruction, orthogonality, and triangularity are also checked. Its gradient
loss is phase invariant and uses fixed nonuniform weights, so it exercises
both Q and R derivatives without an arbitrary phase convention. Solve inputs
are positive definite with a diagonal shift, avoiding singular-system timing.
Every gradient workload rejects all-zero gradients as a degenerate benchmark.
The linear-algebra losses use sums, not means: normalizing by a large output
size would shrink gradients below the absolute comparison tolerance.
These controls do not replace the separate rank-deficient/exception tests.

SVD/eigh inputs are constructed with separated positive spectra in `[1, 3]`
and random complex orthonormal bases. They do not benchmark near-degenerate
eigenvector derivatives or rank transitions. Vector column phases are fixed
only after timing; eigenvalues/singular values are not altered, and eigenspaces
are never rotated to force agreement. Complete reconstruction and orthogonality
checks apply to both forward and AD workloads. Forward factors and all AD
gradients remain elementwise compared across backends. Spectral validation
factors are saved separately as `*-spectral-validation.npz`.

In particular, a reference implementation returning `V.T` instead of `V.H`
for complex SVD must fail reconstruction, even if a magnitude-only loss and
gradient happen to match. The harness does not patch the reference backend
or turn its failure into a Jittor speed win. TensorNetwork versions with that
legacy implementation need separate diagnosis before these comparisons can
be accepted. The historical `tensornetwork-ng==0.5.1` reference has this defect;
its failed complex SVD and SVD-truncated MPS comparisons remain excluded from
speed wins. TensorNetwork-NG 0.5.2 and later use the conjugate transpose, and
isolated CPU checks with 0.5.4 and TensorCircuit 1.8 have passed ordinary complex
SVD reconstruction, stable-spectrum gradients, and rank/error truncation.
This does not retroactively validate old results or establish new GPU/MPS
performance: every new comparison must pass the gates with its actual sources.
TensorNetwork's newer QR/RQ fixes are also distinct from TensorCircuit's own
overrides; changing the dependency alone does not prove that a public backend
call uses the corrected implementation.
The singular values use `backend.real(s)` on both sides because
TensorNetwork's historical PyTorch adapter represents them in the input's
complex dtype.

MPS uses `split={}`: it measures QR-based evolution, not SVD truncation or
dynamic-rank selection. Actual bond dimensions are recorded and must exceed 1.
Its dense reference checks happen after timing and are saved as separate NPZ
artifacts. This first MPS matrix is limited to at most 16 qubits to bound dense
reference memory. Passing it does not establish truncated-MPS performance.

The separate `mps_truncated_*` workloads set
`split={"max_singular_values": --mps-max-rank}` (default cap `1`). Their timed
calls include SVD-based evolution but not error-threshold-based dynamic rank
selection. The benchmark rejects a cap that does not actually change the
complete state, or bonds that exceed the cap. The truncated state is not
required to equal the untruncated state or have unit norm. Instead, its complete
amplitudes must agree across backends and its energy must agree with a direct
NumPy Pauli calculation on those amplitudes. Untruncated dense states, actual
bonds, split rules, and discarded-state discrepancy are retained as diagnostics;
the latter is not silently treated as a backend error. This does not establish
accuracy at arbitrary truncation-rank transitions or error-based truncation speed.

`pauli_expectations` batches the observable outputs on one fresh circuit; it
does not claim native batching across independent states. `sample_state` requires
`--forward-mode inference`, uses `--shots` samples (default `256`), and shares
explicit NumPy-generated status tensors from the checksummed input file. Each
fresh timed invocation rebuilds the circuit and samples its complete state.
TensorCircuit's public sampling contract specifies an integer tensor, not a
fixed width: Jittor's native state samples are `int32`, while PyTorch's are
`int64`. Both timed calls explicitly cast the public result to `int64`; this
benchmark therefore includes output-width normalization on both backends.
Native dtypes are checked before the cast and retained in validation metadata.
The saved outputs still require identical `int64` dtype, shape, and exact values;
no conversion is hidden in the post-timing comparator.
The inverse-CDF reference follows TensorCircuit's `1-status` convention. Integer
samples must match exactly: floating relative tolerances never forgive different
sample indices. Both Pauli and sampling workloads also save complete amplitudes
and normalized probabilities in `*-state-validation.npz`; both must agree across
backends before a ratio is accepted. Matching a finite set of samples or Pauli
terms alone is insufficient. This measures the state sampling path, not backend RNG throughput,
tensor-network perfect sampling, or MPS sequential measurement. Different
frameworks need not generate the same sequence for the same seed. Native RNG
state/replay/distribution semantics and MPS measurement lifecycle remain separate
correctness tests (`tests/test_random.py`, `tests/test_native_random.py`, and
`tests/test_measure_sample.py`),
not performance wins inferred from deterministic status replay.

Select `--dtype complex128` for matching float64 parameters and complex128
states/matrices/linear-algebra gradients. The default remains complex64 with
float32 real values. Complex128 uses `rtol=2e-8, atol=2e-9` instead of the
complex64 tolerances. Do not pool the two precisions in one speedup statistic.

For example, after adding the interpreter, source, device, output, and exact
core-tree options described below, use separate output directories for:

```text
--workloads matmul matmul_value_and_grad --matrix-shape 64 64 1024
--workloads matmul matmul_value_and_grad --matrix-size 64 --matrix-batch 8 --matrix-layout transpose-both
--workloads qr qr_value_and_grad --matrix-shape 128 64 32
--workloads solve solve_value_and_grad --matrix-shape 64 64 8 --matrix-batch 4
--workloads mps_forward mps_value_and_grad --nqubits 8 --depth 3
--workloads vqe_forward vqe_value_and_grad --nqubits 12 --depth 4
--workloads cumsum cumsum_value_and_grad --matrix-shape 64 1024 8 --scan-axis -1
--workloads cumsum cumsum_value_and_grad --matrix-size 128 --matrix-layout transpose-left
--workloads svd svd_value_and_grad --matrix-shape 32 16 4
--workloads eigh eigh_value_and_grad --matrix-size 16 --matrix-batch 4
--workloads mps_truncated_forward mps_truncated_value_and_grad --nqubits 4 --depth 2 --mps-max-rank 1
--workloads pauli_expectations sample_state --nqubits 6 --depth 2 --shots 256 --forward-mode inference
```

Start with small smoke cases before increasing sizes. Repeat complete sweeps
with `--backend-order jittor-first` in the second round (default:
`pytorch-first`), and keep each sweep's numerical thread count, affinity, GPU,
and sources fixed. Record every failed point, not only winning cases. Report
CPU and CUDA separately, including both p50 and p90, first-call costs, and
repeat-to-repeat variation. Group results by functional family rather than
counting many matrix sizes as independent evidence of broad backend parity.

The older TensorCircuit `benchmarks/scripts_v2` H/RX/CX circuit is a useful
compatibility and dispatch reference, but its noiseless circuit keeps the
uniform superposition up to a global phase. Its Z expectation and derivatives
are zero, and it does not exercise increasing MPS entanglement. Do not use that
grid alone as evidence that nontrivial quantum optimization is faster. The
RZZ/RX ansatz here has parameter-dependent energy and entangled states.

### Forward trainability

Select the forward execution policy explicitly for new comparisons:

| `--forward-mode` | Forward inputs and invocation |
| --- | --- |
| `inference` | Stop gradients on logical inputs and execute the complete call under each framework's `no_grad` scope, including constants created inside circuits |
| `trainable` | Enable gradients on logical inputs and execute with gradient tracking enabled; this measures a training forward pass, not backward |
| `backend-default` | Preserve each backend's default tensor conversion and grad mode; retained as the CLI default for historical invocations |

Jittor's floating/complex arrays normally require gradients; PyTorch's default
`tensor` conversion does not. Historical default-eager forward timings therefore
include different AD bookkeeping and must not be described as matched inference
or isolated kernel timings. Use `inference` for the main forward comparison,
and `trainable` when comparing QR wrappers used in differentiable execution.
Do not pool these modes into one latency statistic.

`value_and_grad` and both `vvag` workloads always retain their public autodiff
semantics. Their effective mode is `value-and-grad`, regardless of the forward
option; they never enter the inference scope. Results record requested/effective
mode, actual input/output `requires_grad`, and grad mode inside the timed call.
Explicit forward modes require matching trainability in both workers before a
ratio is accepted. Context entry/exit, state inspection and all assertions are
outside timing on both backends; the timed function and output synchronization
execute inside the selected scope. Inputs are materialized again after changing
trainability, since Jittor activation can create a lazy detached Var. Numerical,
dtype, device and source gates remain unchanged.

### PyTorch default-device policy

Fresh CPU workers retain PyTorch's natural CPU default. Calling
`set_default_device("cpu")` would install a `TorchFunctionMode` with per-API-call
dispatch overhead even though no device change is needed. The worker checks the
default device outside timing and rejects an unexpected default instead of
silently changing it. CUDA workers retain the explicit default-device context
because TensorCircuit creates internal tensors without a device argument.
The selected policy and observed default device are recorded under PyTorch's
`provenance.device_policy`; physical input/output device checks are unchanged.

Historical CPU results using an explicit CPU device context must not be pooled
with measurements using the natural CPU default.

## Environment and invocation

Both interpreters must use the same explicitly identified TensorCircuit source
and matching TensorNetwork, NumPy, and SciPy distributions. For historical beta
reproduction, use the installed `v0.1.0b1` plugin wheel. CLI defaults retain the
original release pins: Jittor runtime `2.0.0`, Jittor tree
`e0d9446028b39d63d5028837db4971c89c6686ef`, TensorCircuit commit
`e606e50b3b692315ea67f8c9da0378094570e77c`. Jittor's matching public commit is
`659e6a47f42466ba407f2d453c0d1224ba5ca0c6`. These defaults do not follow the
development branch. Candidate runs must explicitly override all three pins:
`--jittor-version`, `--jittor-tree`, and `--tensorcircuit-revision`, and select
`--plugin-source`. The version check remains exact; a matching version alone
never replaces source-tree or dirty-source checks. Old request JSON without a
Jittor-version field retains the historical `2.0.0` expectation.
Explicit overrides are recorded in the result; they do not imply beta verification.
Uncommitted changes in the imported framework source directories are rejected,
including Jittor's `backends/` kernel and dispatch sources.
This core/TensorCircuit check also applies to candidate plugin measurements.

Activate the appropriate Jittor profile before running the harness. Use a
fresh output directory and explicit interpreter paths. This example reproduces
the historical beta environment, not the current development candidate:

```bash
source scripts/activate_cpu.sh
python tools/performance/run.py \
  --jittor-python /path/to/installed-beta/bin/python \
  --torch-python /path/to/torch-reference/bin/python \
  --tensorcircuit-source /path/to/tensorcircuit-ng \
  --output /path/to/new-cpu-results \
  --device cpu --nqubits 4 --depth 2 --batch 2 \
  --forward-mode inference \
  --matrix-size 64 --threads 1 --warmup 2 --repeat 10
```

For repeatable eager inference comparisons, use `--forward-mode inference
--warmup 3 --repeat 30` and explicitly select the workload families you need.
For example, this includes both default and opt-in batching:

```text
--workloads matmul vqe_forward vqe_value_and_grad vqe_vvag vqe_vvag_native
```

Run the configuration twice with separate new output directories and reverse
the backend order in the second round. Pin the actual candidate core version/tree
and TensorCircuit revision explicitly, and the plugin checkout with
`--plugin-source`; the CLI defaults above
remain release pins, not the current development baseline. Use the exact source,
input and execution settings in [the benchmark protocol and sources](../../docs/performance.md#1-基准口径)
when reproducing published results. Do not mix historical `backend-default`
forward timings with matched inference timings.

The 2026-11-14 upstream-sync candidate selects Jittor `c23193fd` (`2.0.2`),
TensorCircuit `85b41063`, and TensorNetwork-NG `0.5.4`. With both environments
prepared consistently, its explicit source arguments are:

```text
--jittor-version 2.0.2
--jittor-tree 84b6c5807c0089ccc28df3dbfb264b91ec3e2eb5
--tensorcircuit-revision 85b410631164907fa8be88f94720a5a4f677e97f
--plugin-source /absolute/path/to/jittor-tensorcircuit
```

These identify a candidate, not a completed release or full performance
acceptance. A bounded warmup1/repeat5 observation may reuse an already compiled
correctness cache only when that reuse is explicitly recorded. Such a run is
prewarmed smoke: do not compare startup costs or infer a formal performance
ranking from it. Full numerical, spectral, device, and source checks still apply.

The existing CPU-only oracle is suitable for CPU comparisons only. CUDA needs
a real CUDA-enabled PyTorch environment with the same TensorCircuit dependencies,
and the complete Jittor CUDA profile. Select `--device cuda
--cuda-visible-device 0` (a single physical GPU index or UUID). Both processes
then use that same GPU as logical device 0. A CPU-only PyTorch wheel is a failure,
not an alternative CUDA baseline. TF32 is disabled for both processes.

The parent needs NumPy but imports neither framework. Workers run serially, one
fresh process per backend/workload. Thread limits and CPU affinity are recorded;
Jittor's profile/cache settings are inherited, while its compatibility shim and
toolkit environment are excluded from the PyTorch worker. Avoid competing jobs
when collecting results, repeat whole runs, and vary thread counts explicitly.

### Independent CUDA PyTorch oracle

Use an existing separately maintained CUDA oracle when available; do not replace
the CPU oracle or install PyTorch into the Jittor environment. The following is
a historical beta-reproduction recipe for a new Linux/Python 3.11 environment,
using the
[official PyTorch 2.5.1 CUDA 12.1 wheels](https://pytorch.org/get-started/previous-versions/).
Replace both absolute paths before running. Its old TensorCircuit/TensorNetwork
pins are deliberate for reproducing that baseline; a new candidate must instead
use its own explicit source revision and matching distributions on both sides:

```bash
set -euo pipefail
export JTTC_TORCH_CUDA_ENV=/absolute/path/to/new-torch-cu121
export JTTC_TC_SOURCE=/absolute/path/to/tensorcircuit-ng
test ! -e "$JTTC_TORCH_CUDA_ENV"
test "$(git -C "$JTTC_TC_SOURCE" rev-parse HEAD)" = \
  e606e50b3b692315ea67f8c9da0378094570e77c
test -z "$(git -C "$JTTC_TC_SOURCE" status --short --untracked-files=all -- tensorcircuit)"
uv venv --python 3.11.13 "$JTTC_TORCH_CUDA_ENV"
uv pip install --python "$JTTC_TORCH_CUDA_ENV/bin/python" \
  --index-url https://download.pytorch.org/whl/cu121 \
  'torch==2.5.1+cu121' 'nvidia-nvjitlink-cu12==12.1.105'
uv pip install --python "$JTTC_TORCH_CUDA_ENV/bin/python" \
  'numpy==1.26.4' 'scipy==1.17.1' 'tensornetwork-ng==0.5.1' \
  'networkx==3.6.1' 'opt-einsum==3.4.0' 'h5py==3.16.0' \
  'graphviz==0.21' 'cotengra==0.8.2' 'autoray==0.11.0' \
  'filelock==3.32.2' 'fsspec==2026.7.0' 'jinja2==3.1.6' \
  'markupsafe==3.0.3' 'mpmath==1.3.0' 'sympy==1.13.1' \
  'typing-extensions==4.16.0' -e "$JTTC_TC_SOURCE"
uv pip check --python "$JTTC_TORCH_CUDA_ENV/bin/python"
uv pip freeze --python "$JTTC_TORCH_CUDA_ENV/bin/python"
```

Stop if a path, source, install, or dependency check fails. Retain the install
output and final dependency snapshot with the results. The NumPy, SciPy,
TensorCircuit and TensorNetwork versions must match the Jittor environment;
matching the TensorCircuit package version alone does not identify its source.

Choose one idle physical GPU index or UUID with `nvidia-smi`. Before benchmarking,
run this PyTorch-only complex64 forward/gradient smoke in a clean subprocess:

```bash
export JTTC_ORACLE_GPU=0
env -u PYTHONPATH -u LD_LIBRARY_PATH -u CUDA_PATH -u CUDA_HOME \
  -u JT_BUILD_NVCC_PATH -u JITTOR_HOME -u JITTOR_TORCH_SHIM \
  CUDA_VISIBLE_DEVICES="$JTTC_ORACLE_GPU" NVIDIA_TF32_OVERRIDE=0 \
  "$JTTC_TORCH_CUDA_ENV/bin/python" -c '
import torch
assert torch.__version__ == "2.5.1+cu121" and torch.version.cuda == "12.1"
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
x = torch.ones((2, 2), dtype=torch.complex64, device="cuda:0", requires_grad=True)
y = x @ x
g, = torch.autograd.grad((y.conj() * y).real.sum(), (x,))
torch.cuda.synchronize()
assert all(t.device == torch.device("cuda:0") for t in (x, y, g))
torch.testing.assert_close(y, torch.full_like(y, 2))
torch.testing.assert_close(g, torch.full_like(g, 16))
print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version())
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print(torch.__config__.show())
'
```

Then activate the complete Jittor CUDA profile and pass
`--torch-python "$JTTC_TORCH_CUDA_ENV/bin/python" --device cuda
--cuda-visible-device "$JTTC_ORACLE_GPU"` to the harness. Both workers must use
the same physical GPU, with TF32 disabled; smoke success does not replace the
harness's full value/gradient, source and device checks.

This oracle uses its wheel's CUDA 12.1/cuDNN 9.1 libraries, while the pinned
Jittor profile uses CUDA 12.2/cuDNN 8. Do not inject Jittor's toolkit libraries
into the PyTorch process. Record both stacks: the comparison measures backend
stacks, not isolated kernels linked against identical CUDA libraries.

### Candidate plugin source comparisons

For plugin development, add `--plugin-source /path/to/jittor-tensorcircuit`
to the same command and use a new output directory. The path must be the Git
checkout root containing `src/jittor_tensorcircuit`. Only the Jittor worker
receives this source path; the PyTorch interpreter and the pinned Jittor core
checks remain unchanged. The imported plugin and its loaded submodules must
actually reside in the selected package directory. No installation is changed.

Candidate mode allows uncommitted plugin changes and records the repository
path, Git HEAD/tree, dirty status, and SHA256 of each Python source file,
including nested modules. The worker rejects plugin provenance changes during
measurement. Results explicitly identify `plugin_mode: source-candidate`;
they are development comparisons, **not installed-wheel beta acceptance**.
The reported plugin version alone cannot identify a candidate: an unchanged
installed distribution may still supply that version, so use the source hashes
and Git metadata. Without `--plugin-source`, the original noneditable
`0.1.0b1` wheel requirement remains strict; source fallback is never automatic.

For the fixed historical P3 example below, use the matching Jittor source and
dependency environment; these pins do not select the current candidate.
See [the development plan](../../docs/development-plan.md#固定基线) for current
source pins and acceptance scope. Use the historical environment's explicit
`--jittor-python`, set
`JT_BUILD_USE_BLAS=1 JT_BUILD_USE_MKL=0` before its first Jittor import, and add:

```text
--jittor-tree aac8abdcf21fb2ee02d769582a3218d980f7d3f0
--jittor-version 2.0.0
--tensorcircuit-revision e606e50b3b692315ea67f8c9da0378094570e77c
--plugin-source /absolute/path/to/jittor-tensorcircuit
--forward-mode inference --warmup 3 --repeat 30
```

This pins Jittor `8657475f` (including `a4d3d41a`); TensorCircuit remains
`e606e50b`. It does not repin the published beta wheel. Keep the Python paths,
thread count, allowed CPU cores and GPU fixed across backends and rounds;
reverse `--backend-order` for the second round. Historical results and the numerical
limitations of the CPU n20 oracle retain their original sources in
[the performance report](../../docs/performance.md#current-baseline).

Measure baseline and candidate with otherwise identical inputs, interpreters,
profile settings, workload arguments, and repeat counts. Use separate source
checkouts or finish one run before editing the candidate. Retain both result
directories and compare source provenance as well as full correctness checks;
do not overwrite the release baseline with candidate results.

For the historical metadata/equal-batch matmul A/B, keep the same core for the
baseline and candidate plugin. Use `JT_USE_PARALLEL_OP_COMPILER=16`,
`--threads 1 --warmup 3 --repeat 30 --forward-mode inference`, and these four
configurations on each device:

```text
--workloads matmul matmul_value_and_grad --matrix-size 32 --matrix-batch 8
--workloads matmul matmul_value_and_grad --matrix-size 64
--workloads vqe_forward vqe_value_and_grad --nqubits 6 --depth 3
--workloads vqe_forward vqe_value_and_grad --nqubits 12 --depth 4
```

Each round has eight workloads per plugin variant. Two variants, two devices
and two rounds give 64 independent Jittor/PyTorch pairs, plus 32 direct
baseline/candidate comparisons of the complete outputs. Reverse both variant
and backend order in the second round. This isolates the plugin change; it is
not a new core comparison or a replacement for the broader workload matrix.
Keep runtime source hashes fixed throughout. Requested compile parallelism is
distinct from numerical threads and can be capped by actual process affinity;
first-call measurements are still not guaranteed cold-cache times.

## Reading the result

`report.json` contains workload parameters, versions/source provenance,
hardware, first-call time, warmup samples, steady-state samples, p50/p90, and
elementwise value/gradient comparison errors. Inputs and complete outputs are
kept in NPZ files; each worker has its own log and JSON metadata.

First-call time includes graph construction, first-use kernel compilation or
cache loading, execution, and synchronization. It excludes import/setup and
input transfer. It is not a guaranteed cold-cache compile measurement:
the existing Jittor kernel cache is not cleared. Setup time is reported separately.

Every timed call invokes the function again and materializes all outputs with a
device synchronization. Host fetches, input placement, and device assertions
are outside the timer. Inputs are materialized before timing and their residency
is checked before every invocation. The harness releases its previous result
references before the next call; this does not prove that the core releases all
internal holders, Function contexts or graph nodes.
First/final outputs must agree within each worker. Comparisons check every
element of the outputs and gradients, including output shape and dtype, with
`rtol=2e-4, atol=2e-5` for complex64; nonfinite results fail. Complex128 uses
the stricter tolerances described above.

`p50_jittor_over_pytorch > 1` means Jittor is slower. Ratios appear only after
both workers finish and correctness/device/source checks pass. Missing oracles,
timeouts, native crashes, and mismatches produce no ratio and a nonzero exit.
Missing or mismatched NumPy, SciPy, TensorCircuit-NG or TensorNetwork-NG versions
also make the pair incomparable, even when both workers finish successfully.
Raw times from failed comparisons are diagnostic evidence, not performance wins.

Worker logs flush coarse `[performance] stage=... event=begin|end` markers for
setup, first-call, warmup, samples, repeatability, output validation, MPS dense
validation (when applicable), and finalization. Markers stay outside timed
regions and sample loops; no per-sample progress is recorded. The first-call
stage also includes its untimed device checks and initial output capture, so a
stage boundary is not a kernel-level timing boundary.

The last `begin` without a matching `end` identifies only the last unfinished
coarse stage. It does not prove a deadlock, compilation wait, or any other cause;
inspect the retained worker log and process/compiler evidence separately.
`--timeout` limits the whole worker, including import/setup, warmup, samples,
and the final untimed validation. It is not a single-call latency. Historical
timeouts recorded before these markers existed remain unlocalized: do not
invent or backfill a stage from the missing final JSON or from a later rerun.
Stage logging adds small untimed I/O overhead; keep tool versions fixed across
compared workers and do not pool frozen older runs with newly instrumented ones.

These small workloads identify candidates for profiling; they do not establish
general PyTorch parity or distinguish adapter cost from Jittor kernel cost.

Run framework-free harness tests with:

```bash
python -m pytest --noconftest tests/test_performance_harness.py -q
python tools/performance/run.py --help
```

## Profiling an existing Jittor request

Use `profile_workload.py` in a **fresh Jittor-only interpreter**, after activating the same
CPU/CUDA profile and affinity as the original run. It reuses a harness-generated
`request.json` and its exact input NPZ, source gates, execution policy, complete
outputs/gradients and physical-device checks. It never imports PyTorch or changes
the original request. The CLI starts one fresh child using the same Python
executable, with the harness environment applied **before NumPy or Jittor is
imported**; a nonzero child exit remains a nonzero CLI exit. For example:

```bash
/path/to/jittor-env/bin/python tools/performance/profile_workload.py \
  --request /path/to/existing-results/request.json \
  --workload vqe_forward --mode python --steps 10 \
  --plugin-source /path/to/jittor-tensorcircuit \
  --output /path/to/new-profile-cpu-python

/path/to/jittor-env/bin/python tools/performance/profile_workload.py \
  --request /path/to/existing-results/request.json \
  --workload vqe_forward --mode native --steps 10 \
  --plugin-source /path/to/jittor-tensorcircuit \
  --output /path/to/new-profile-cpu-native
```

`--workload` accepts the same workloads as `run.py`; its input arrays must already
exist in the original request. `--plugin-source` is an optional explicit override;
omitting it preserves the original installed-wheel/source policy. All other
workload, dtype, device, core and input settings remain unchanged. The copied
request sets warmup/repeat to at least 3 and marks itself as diagnostic. Threads,
visible GPU and Jittor-only environment use the harness's worker policy; CPU
affinity and compilation-cache/profile settings are inherited, not guessed.

`--output` is a new **suffix-free prefix**, not a file or existing directory.
Existing artifacts in either profiling mode are rejected, including failed-run
metadata and MPS validation files. Choose a new prefix for every attempt. The
tool keeps these artifacts:

- `.request.json`: copied configuration, original request path/SHA256 and mode.
- `.json` / `.npz`, plus MPS `-dense-validation.npz` when applicable: normal
  worker evidence with uninstrumented samples, complete outputs and provenance.
- `.profile.json` / `.profile.txt` / `.profile.npz`: diagnostic summary, structured
  statistics and final profiled outputs. Failure records have `status: failed`.
- Python mode: raw `.prof`, cumulative/self-time tables and structured top rows.
- Native mode: `.trace.json` for Perfetto/Chrome tracing, plus `host`, `device`,
  `bound`, shape-grouped `op_stats` and `kernel_stats` in the profile JSON.

The normal worker runs first. Only then are fresh calls profiled inside the same
execution scope; every call synchronizes all results and checks actual devices
and input policy. The harness drops its previous result references before the
next call; internal core graph lifetime is a separate diagnostic question.
After leaving the profile region, the final complete outputs are captured and
checked against the uninstrumented outputs for keys, shape, dtype, finiteness and
the original numerical tolerances. This is a **final-step** numerical check, not
an elementwise comparison of every profiled step; all steps synchronize and
check devices/input policy. Host fetch and comparison are not profiled.
Profile time is never appended to the worker's normal samples. Plugin provenance
is rechecked by the worker after the profiling calls; core/TensorCircuit source
checks are at worker startup. Freeze those checkouts during a run and audit them
again outside the tool if complete before/after drift checks are required. Diagnostic metadata
also records SHA256 for the original request and profile/worker/runner scripts,
and checks that these files remain unchanged through the run.

Python mode uses `cProfile`: it attributes Python calls, **not GPU kernels**.
Native mode uses `jt.profile(device="auto", memory=False, python=False,
shapes=True, sync=False)`; each fresh call already synchronizes its complete
returned outputs. Disabling the profiler's additional global boundary sync
avoids executing unrelated retained lazy graphs or changing their lifetime.
Profiling adds overhead, and input/device checks and output synchronization are
included. If CUPTI is unavailable (or execution is
on CPU), `device` is `null`; the tool preserves that fact and the reason. A
host-bound/device-bound *estimate* is not device-timing evidence. Do not present
these instrumented results, or the diagnostic baseline alone, as a new formal
PyTorch comparison or an optimization speedup. Use separate uninstrumented A/B
runs for that conclusion. A truncated native report fails the run and is retained
in failure metadata, rather than claiming complete attribution. No profiler
dependency is installed automatically.

Native `operator_launch` includes execution/preparation (and CPU computation),
not just GPU enqueue time. `executor_compile` also includes kernel lookup; it
does not count only new compiler invocations. The `python_and_graph_build`
remainder includes checks and profiler overhead and cannot all be attributed to
the adapter. Read these fields together with Python call sites and the raw trace.

At core `8657475f`, active native step tracing is itself a condition that disables
asynchronous executor handover (`src/core/executor.cc::may_run_async`). Profiling
can therefore change execution policy in configurations that otherwise permit
handover. In the recorded single-thread runs, however, the worker's actual
calling-thread affinity was `[40]`, despite the initial `taskset 40-47` range.
`src/runtime/async_exec.cc::async_exec_placed` requires another allowed CPU in
the same L3 domain; that fixed-affinity configuration cannot hand over even
without tracing. Do not claim that the trace disabled previously active async
execution in these runs. Likewise, native `device busy / wall` describes an
instrumented interval, not ordinary uninstrumented GPU utilization. Any separate
activity-only CUPTI diagnostic must retain its own execution-policy evidence and
be reported separately from native step-trace results.

Run the additional framework-free tests with:

```bash
python -m pytest --noconftest tests/test_performance_profile.py -q
python tools/performance/profile_workload.py --help
```
