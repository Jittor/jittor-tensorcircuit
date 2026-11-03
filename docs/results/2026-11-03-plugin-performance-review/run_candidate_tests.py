"""Run targeted tests against the recorded temporary candidate, not main."""

import argparse
import hashlib
import json
from pathlib import Path

import run as validation

STATE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    saved = json.loads((STATE / "candidate-source.json").read_text())
    candidate = Path(saved["candidate"])

    def snapshot():
        return {
            str(path.relative_to(candidate)): hashlib.sha256(path.read_bytes()).hexdigest()
            for directory in ("src", "tests", "tools")
            for path in (candidate / directory).rglob("*.py")
            if "__pycache__" not in path.parts
        }

    before = snapshot()
    assert before == saved["candidate_files"], "Candidate changed before tests"
    label = "candidate-targeted-" + args.device
    import_check = (
        "import sys; from pathlib import Path; import jittor as jt; "
        "import jittor_tensorcircuit as plugin; "
        f"assert Path(plugin.__file__).resolve().is_relative_to(Path({str(candidate / 'src')!r})); "
        f"assert Path(jt.__file__).resolve().is_relative_to(Path({str(validation.CORE)!r})); "
        "print('candidate import:', plugin.__file__, 'core:', jt.__file__, flush=True); "
        "import pytest; raise SystemExit(pytest.main(sys.argv[1:]))"
    )
    tests = [str(candidate / "tests" / name) for name in (
        "test_autodiff.py", "test_native_vmap.py", "test_native_linalg_ad.py",
        "test_pytorch_differential.py::test_batched_complex_eigh_gradients_match_pytorch",
    )]
    command = ["env", "PYTHONPATH=" + str(candidate / "src"), str(validation.PYTHON),
               "-c", import_check, *tests, "--jittor-device", args.device,
               "--capture=sys", "-q", "--junitxml=" + str(STATE / (label + ".xml"))]
    code = validation.execute(label, command, device=args.device, timeout=7200)
    after = snapshot()
    receipt = {"candidate": str(candidate), "device": args.device, "before": before,
               "after": after, "source_unchanged": before == after, "exit_status": code}
    with (STATE / (label + "-candidate.json")).open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    return int(bool(code or before != after))


if __name__ == "__main__":
    raise SystemExit(main())
