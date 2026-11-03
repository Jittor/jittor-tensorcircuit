"""Run only the isolated Torch CUDA smoke, without a Jittor profile."""
import importlib.util
import json
from pathlib import Path
import subprocess
import time

state = Path(__file__).resolve().parent
tool = state.parents[2] / "jittor-tensorcircuit/tools/performance/run.py"
spec = importlib.util.spec_from_file_location("oracle_environment", tool)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
env = runner.worker_environment("pytorch", dict(device="cuda", threads=1, cuda_visible_device="0"))
command = ["taskset", "-c", "40-47", str(state / "torch-cuda-venv/bin/python"), str(state / "verify_torch_cuda.py")]
started = time.monotonic()
with (state / "torch-cuda-smoke.log").open("x") as log:
    process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
result = dict(command=command, exit_code=process.returncode, seconds=time.monotonic() - started,
              jittor_profile=False, no_performance_measurement=True,
              environment={key: value for key, value in env.items() if key.startswith(("JT", "OMP_", "CUDA_"))})
(state / "torch-cuda-smoke-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
raise SystemExit(process.returncode)
