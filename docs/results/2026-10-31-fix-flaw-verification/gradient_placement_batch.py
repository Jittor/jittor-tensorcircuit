"""Sequential fresh-process controls; stdlib only, one framework per invocation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

CASES = ("scalar-loss", "float-sum", "complex-real-sum", "clone-real-sum", "ones-like")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("jittor", "torch"), required=True)
    parser.add_argument("--source", type=int, choices=(0, 1), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    assert not {"jittor", "torch", "cupy"}.intersection(sys.modules)
    scripts = Path(__file__).resolve().parent
    child_script = scripts / "gradient_placement_controls.py"
    output = args.output.resolve()
    document = {
        "backend": args.backend,
        "python_executable": sys.executable,
        "source_device": args.source,
        "ambient_device": 1 - args.source,
        "execution": "five sequential fresh child processes; coordinator imports no framework",
        "script_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), child_script, scripts / "pow_device_probe.py")
        },
        "cases": [],
        "complete": False,
        "verdict": "completed observations are not a placement-pass claim",
    }
    with output.open("x", encoding="utf8") as stream:
        json.dump(document, stream, indent=2)
    child_directory = Path(
        tempfile.mkdtemp(prefix=output.stem + "-children-", dir=output.parent)
    )
    document["child_directory"] = str(child_directory)
    for case in CASES:
        result_path = child_directory / f"{case}.json"
        stdout_path = child_directory / f"{case}.stdout.log"
        stderr_path = child_directory / f"{case}.stderr.log"
        command = [
            sys.executable,
            "-B",
            str(child_script),
            "--backend",
            args.backend,
            "--case",
            case,
            "--source",
            str(args.source),
            "--output",
            str(result_path),
        ]
        start = time.monotonic()
        entry = {
            "case": case,
            "command": command,
            "result": str(result_path),
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
            "timed_out": False,
        }
        with stdout_path.open("x") as stdout, stderr_path.open("x") as stderr:
            process = subprocess.Popen(
                command, stdout=stdout, stderr=stderr, start_new_session=True
            )
            try:
                process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                entry["timed_out"] = True
                # Do not leave this child's JIT/compiler descendants alive
                # while the next case starts in the serial validation chain.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            entry["returncode"] = process.returncode
        entry["seconds"] = time.monotonic() - start
        if result_path.exists():
            try:
                result = json.loads(result_path.read_text())
                entry.update(
                    {
                        key: result.get(key)
                        for key in (
                            "status",
                            "all_numeric_equal",
                            "all_devices_correct",
                            "error_type",
                            "error",
                        )
                    }
                )
            except (ValueError, OSError) as error:
                entry.update(status="invalid_json", error=str(error))
        else:
            entry["status"] = "no_result"
        document["cases"].append(entry)
        output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    document["complete"] = True
    document["summary"] = {
        "selected": len(CASES),
        "completed": sum(
            entry.get("status") == "completed" for entry in document["cases"]
        ),
        "numeric_equal": sum(
            entry.get("all_numeric_equal") is True for entry in document["cases"]
        ),
        "placement_equal": sum(
            entry.get("all_devices_correct") is True for entry in document["cases"]
        ),
        "placement_mismatches": [
            entry["case"]
            for entry in document["cases"]
            if entry.get("all_devices_correct") is False
        ],
    }
    output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    assert not {"jittor", "torch", "cupy"}.intersection(sys.modules)
    print(json.dumps(document["summary"]))
    return (
        0
        if all(
            entry.get("status") == "completed"
            and entry.get("returncode") == 0
            and not entry["timed_out"]
            for entry in document["cases"]
        )
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
