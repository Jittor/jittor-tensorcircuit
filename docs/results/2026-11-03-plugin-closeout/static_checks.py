"""Run final non-framework checks after capability/documentation updates."""

import json
from pathlib import Path
import subprocess
import sys
import time

STATE = Path(__file__).resolve().parent
PLUGIN = STATE.parents[2] / "jittor-tensorcircuit"


def main():
    output = STATE / "final-static-checks.json"
    assert not output.exists(), output
    commands = (
        [sys.executable, "-m", "black", "--check", "src", "tests", "tools/torch-reference/runner.py"],
        [sys.executable, "-m", "mypy", "src"],
        [sys.executable, "tools/backend_capabilities.py", "check"],
        [sys.executable, "-m", "pytest", "--noconftest", "-q", "tests/test_capabilities.py"],
        [sys.executable, "-m", "pytest", "--noconftest", "-q",
         str(STATE / "test_capture_ab_protocol.py"),
         str(STATE / "test_summarize_measurements.py"),
         str(STATE / "test_format_measurements.py")],
        ["git", "diff", "--check"],
    )
    results = []
    for command in commands:
        print(json.dumps({"command": command}), flush=True)
        started = time.monotonic()
        completed = subprocess.run(command, cwd=PLUGIN, check=False)
        results.append({"command": command, "exit_code": completed.returncode,
                        "seconds": time.monotonic() - started})
    output.write_text(json.dumps({"checks": results}, indent=2) + "\n")
    return int(any(row["exit_code"] for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
