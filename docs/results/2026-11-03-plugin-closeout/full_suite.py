"""Run every pytest test file once, with changed contracts first (no filtering)."""

import argparse
import importlib.util
from pathlib import Path

STATE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("validation", STATE / "run.py")
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--timeout", type=int, default=10800)
    args = parser.parse_args()
    all_files = sorted(
        str(path.relative_to(validation.PLUGIN))
        for path in (validation.PLUGIN / "tests").rglob("*.py")
        if path.name.startswith("test_") or path.name.endswith("_test.py")
    )
    priority = [
        "tests/test_cumsum.py",
        "tests/test_native_cumsum.py",
        "tests/test_capture_step.py",
        "tests/test_native_random.py",
        "tests/test_native_vmap.py",
        "tests/test_eager_contracts.py",
        "tests/test_extended_contracts.py",
        "tests/test_refactor_device.py",
    ]
    files = priority + [path for path in all_files if path not in priority]
    assert len(files) == len(set(files)) and set(files) == set(all_files)
    command = [
        str(validation.PYTHON), "-m", "pytest", "-v", "-ra", "-x",
        "--jittor-device", args.device,
        "--junitxml", str(STATE / (args.label + ".xml")), *files,
    ]
    return validation.execute(args.label, command, device=args.device, timeout=args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
