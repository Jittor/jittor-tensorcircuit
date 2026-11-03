"""Recheck shipping source without rerunning or relabeling prior full suites."""
import json
from pathlib import Path
import subprocess
import sys
import time

STATE = Path(__file__).resolve().parent
PLUGIN = Path("/mnt/tidalfs-alsg-diandian-for-pai/user/xiazhuo/jittorquantum/jittor-tensorcircuit")
PREVIOUS = Path("/mnt/tidalfs-alsg-diandian-for-pai/user/xiazhuo/jittorquantum/jittor-lab/_state/plugin-closeout-20261103.aon0T8")

def main():
    output = STATE / "review-static-checks.json"
    assert not output.exists(), output
    commands = [
        [sys.executable, "-m", "black", "--check", "src", "tests", "tools/torch-reference/runner.py"],
        [sys.executable, "-m", "mypy", "src"],
        [sys.executable, "tools/backend_capabilities.py", "check"],
        [sys.executable, "-m", "pytest", "--noconftest", "-q", "tests/test_capabilities.py"],
        [sys.executable, "-m", "pytest", "--noconftest", "-q",
         str(PREVIOUS / "test_capture_ab_protocol.py"),
         str(PREVIOUS / "test_summarize_measurements.py"),
         str(PREVIOUS / "test_format_measurements.py")],
        ["git", "diff", "--check"],
    ]
    results = []
    for command in commands:
        started = time.monotonic()
        completed = subprocess.run(command, cwd=PLUGIN, text=True,
                                   capture_output=True, check=False)
        row = {"command": command, "exit_code": completed.returncode,
               "seconds": time.monotonic() - started,
               "stdout": completed.stdout, "stderr": completed.stderr}
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    result = {"accepted": all(row["exit_code"] == 0 for row in results),
              "checks": results,
              "scope": "Static/capability/protocol checks; full CPU/CUDA evidence remains the unchanged prior source snapshot."}
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return int(not result["accepted"])

if __name__ == "__main__":
    raise SystemExit(main())

