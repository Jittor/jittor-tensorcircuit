"""Isolated, source-recorded plugin validation; imports no tensor framework."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

STATE = Path(__file__).resolve().parent
ROOT = STATE.parents[2]
CORE = ROOT / "jittor-lab/worktrees/fix-flaw-20261101"
PLUGIN = ROOT / "jittor-tensorcircuit"
PYTHON = STATE / "venv/bin/python"
SCRATCH = Path("/tmp/jttc-plugin-closeout-20261103.ou7v2B")
TORCH_CPU = Path("/root/.cache/jittor-tensorcircuit/torch-reference/bin/python")
CUDA = Path("/root/.cache/jittor-tensorcircuit/gpu-jtcuda/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux")
CORE_SHA = "d373fc34b4a1ad692d43ef104a4ebd9a501279f7"


def git(repository, *args):
    return subprocess.check_output(["git", "-C", str(repository), *args], text=True).strip()


def snapshot():
    paths = sorted(path for directory in ("src", "tests", "tools")
                   for path in (PLUGIN / directory).rglob("*.py")
                   if "__pycache__" not in path.parts)
    return {"core": git(CORE, "rev-parse", "HEAD"),
            "core_tree": git(CORE, "rev-parse", "HEAD^{tree}"),
            "core_status": git(CORE, "status", "--porcelain"),
            "plugin": git(PLUGIN, "rev-parse", "HEAD"),
            "tensorcircuit": git(ROOT / "tensorcircuit-ng", "rev-parse", "HEAD"),
            "files": {str(path.relative_to(PLUGIN)): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in paths}}


def environment(device, purpose="unit"):
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "nvcc_path", "JTCUDA_VERSION",
                 "conv_opt", "JT_BUILD_CONV_OPT", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_PATH"):
        env.pop(name, None)
    cache_root = STATE if (device, purpose) == ("cpu", "unit") else SCRATCH
    env.update({"JITTOR_HOME": str(cache_root / (purpose + "-" + device)),
                "JT_BUILD_NVCC_PATH": str(CUDA / "bin/nvcc") if device == "cuda" else "",
                "JT_BUILD_USE_MKL": "0", "JT_BUILD_USE_BLAS": "1",
                "CUDA_VISIBLE_DEVICES": "0" if device == "cuda" else "",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "OMP_PROC_BIND": "false", "PYTHONDONTWRITEBYTECODE": "1",
                "JTTC_TORCH_PYTHON": str(TORCH_CPU), "PYTHONUNBUFFERED": "1"})
    if device == "cuda":
        env.update({"CUDA_PATH": str(CUDA), "LD_LIBRARY_PATH": str(CUDA / "lib64")})
    return env


def execute(label, command, *, device="cpu", purpose="unit", timeout=7200, cwd=PLUGIN):
    before = snapshot()
    assert before["core"] == CORE_SHA and not before["core_status"], before
    env = environment(device, purpose)
    receipt = STATE / (label + ".json")
    assert not receipt.exists(), receipt
    start = time.monotonic()
    with (STATE / (label + ".log")).open("x") as log:
        process = subprocess.Popen(["taskset", "-c", "40-47", *command], cwd=cwd,
                                   env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        print(json.dumps({"label": label, "pid": process.pid, "command": command}), flush=True)
        timed_out = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    after = snapshot()
    result = {"label": label, "command": command, "cwd": str(cwd),
              "seconds": time.monotonic() - start, "exit_code": process.returncode,
              "timeout": timed_out, "before": before, "after": after,
              "source_unchanged": before == after,
              "environment": {k: v for k, v in env.items() if k.startswith(
                  ("JT", "OMP_", "MKL_", "OPENBLAS_", "CUDA_"))},
              "affinity": list(range(40, 48))}
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("label", "exit_code", "timeout", "seconds", "source_unchanged")}), flush=True)
    return int(bool(process.returncode or timed_out))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--purpose", default="unit")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--mode", choices=("pytest", "smoke", "command"), default="pytest")
    args, rest = parser.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    if args.mode == "smoke":
        code = ("import json,jittor as jt; from pathlib import Path; "
                f"assert Path(jt.__file__).resolve().is_relative_to({str(CORE)!r}); "
                f"jt.flags.use_cuda={int(args.device == 'cuda')}; "
                "x=jt.ones((2,),dtype='float32')+1; x.sync(); "
                f"assert x.location()=={('device' if args.device == 'cuda' else 'cpu')!r}; "
                "print(json.dumps(dict(file=jt.__file__,version=jt.__version__,cache=jt.compiler.cache_path,location=x.location(),value=x.numpy().tolist())))")
        command = [str(PYTHON), "-c", code]
    elif args.mode == "pytest":
        command = [str(PYTHON), "-m", "pytest", "-v", "-ra", "--jittor-device", args.device,
                   "--junitxml", str(STATE / (args.label + ".xml")), *(rest or ["tests"])]
    else:
        command = rest
    return execute(args.label, command, device=args.device, purpose=args.purpose, timeout=args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
