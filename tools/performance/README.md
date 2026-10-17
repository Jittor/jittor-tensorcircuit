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

The four workloads are complex64 matrix multiplication, TFIM VQE forward,
VQE `value_and_grad`, and VQE `vvag`. The last compares the public backend
interfaces: Jittor currently uses its default loop fallback; PyTorch uses
native `vmap`. Both return every per-example loss and parameter gradient.

An additional `--workloads vqe_vvag_native` workload explicitly requests
Jittor's `vvag(..., native=True)` and compares it with PyTorch's native `vvag`.
It is not included in the four default workloads and does not change the
plugin's default loop behavior. Result provenance and the `batching` field
identify this opt-in path. The same full value/gradient checks gate its ratios;
unsupported batching operations fail without retrying through the loop.

## Environment and invocation

Use the installed `v0.1.0b1` plugin wheel, the release-pinned Jittor source tree,
and the same TensorCircuit source checkout for both interpreters. The default
source checks match the beta release (Jittor tree
`e0d9446028b39d63d5028837db4971c89c6686ef`, TensorCircuit commit
`e606e50b3b692315ea67f8c9da0378094570e77c`). Jittor's matching public commit is
`659e6a47f42466ba407f2d453c0d1224ba5ca0c6`. Source overrides are explicit CLI
options and are recorded in the result; they do not imply beta verification.
Uncommitted changes in the imported framework source directories are rejected,
including Jittor's `backends/` kernel and dispatch sources.
This core/TensorCircuit check also applies to candidate plugin measurements.

Activate the appropriate Jittor profile before running the harness. Use a
fresh output directory and explicit interpreter paths, for example:

```bash
source scripts/activate_cpu.sh
python tools/performance/run.py \
  --jittor-python /path/to/installed-beta/bin/python \
  --torch-python /path/to/torch-reference/bin/python \
  --tensorcircuit-source /path/to/tensorcircuit-ng \
  --output /path/to/new-cpu-results \
  --device cpu --nqubits 4 --depth 2 --batch 2 \
  --matrix-size 64 --threads 1 --warmup 2 --repeat 10
```

To reproduce the settings in [the CPU baseline](../../docs/performance.md),
use `--warmup 3 --repeat 30` and explicitly select all five workloads:

```text
--workloads matmul vqe_forward vqe_value_and_grad vqe_vvag vqe_vvag_native
```

Run that configuration twice with separate new output directories. For the
additional 256-by-256 measurement, use `--workloads matmul --matrix-size 256
--warmup 3 --repeat 30` in another new output directory; only one such run was
included in the baseline. Keep the pinned sources and matched dependencies,
thread counts, affinity, and profile settings when interpreting differences.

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

Create a new environment; do not replace the CPU oracle or install PyTorch into
the Jittor environment. The following Linux/Python 3.11 configuration uses the
[official PyTorch 2.5.1 CUDA 12.1 wheels](https://pytorch.org/get-started/previous-versions/).
Replace both absolute paths before running, and use the same pinned
TensorCircuit checkout as the Jittor worker:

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

Measure baseline and candidate with otherwise identical inputs, interpreters,
profile settings, workload arguments, and repeat counts. Use separate source
checkouts or finish one run before editing the candidate. Retain both result
directories and compare source provenance as well as full correctness checks;
do not overwrite the release baseline with candidate results.

For the guarded-matmul measurements in performance.md section 6, set
`JT_USE_PARALLEL_OP_COMPILER=0` for both modes and use `--workloads matmul`,
`--matrix-size 2` (then 4 and 16), `--warmup 5 --repeat 100`. Repeat each whole
baseline/candidate pair twice, reversing their order in the second round.
The 64-by-64 and five-workload VQE control pair uses `--warmup 3 --repeat 30`.
Compile parallelism is distinct from the `--threads 1` numerical thread limit;
the recorded first-call numbers are still not guaranteed cold-cache times.

For the P3 expansion in performance.md section 7, use source-candidate mode,
`JT_USE_PARALLEL_OP_COMPILER=16`, and `--threads 1 --warmup 3 --repeat 30`.
On each device, measure `--workloads vqe_vvag vqe_vvag_native` for
`--nqubits 4 --depth 2` with batch 1, 2, 4 and 8, plus
`--nqubits 6 --depth 3 --batch 4`. Repeat batch 2 and 8 in new directories;
include `vqe_forward vqe_value_and_grad` in the second batch-2 run.
For CUDA matrices, use `--workloads matmul` with `--matrix-size` 4, 16, 64
and 256, then repeat 64. This is 16 CPU and 21 CUDA comparisons, not a full
size/stride/backward or large-circuit benchmark. Keep the same runtime source
hashes for the entire sweep, and recheck them when aggregating results.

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
is checked before every invocation. Previous output graphs are not retained.
First/final outputs must agree within each worker. Comparisons check every
element of the losses and gradients, including output shape and dtype, with
`rtol=2e-4, atol=2e-5`; nonfinite results fail.

`p50_jittor_over_pytorch > 1` means Jittor is slower. Ratios appear only after
both workers finish and correctness/device/source checks pass. Missing oracles,
timeouts, native crashes, and mismatches produce no ratio and a nonzero exit.
Missing or mismatched NumPy, SciPy, TensorCircuit-NG or TensorNetwork-NG versions
also make the pair incomparable, even when both workers finish successfully.
Raw times from failed comparisons are diagnostic evidence, not performance wins.
These small workloads identify candidates for profiling; they do not establish
general PyTorch parity or distinguish adapter cost from Jittor kernel cost.

Run framework-free harness tests with:

```bash
python -m pytest --noconftest tests/test_performance_harness.py -q
python tools/performance/run.py --help
```
