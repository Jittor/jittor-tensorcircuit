"""Archive explicit evidence targets after all measurement workers have exited."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

STATE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("validation", STATE / "run.py")
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)
DESTINATION = validation.PLUGIN / "docs/results/2026-11-03-plugin-closeout"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        assert digest(source) == digest(destination), destination
    else:
        shutil.copy2(source, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*", help="Exact paths relative to STATE")
    parser.add_argument("--source", action="store_true")
    args = parser.parse_args()
    assert DESTINATION.is_dir()
    for name in args.targets:
        relative = Path(name)
        assert not relative.is_absolute() and ".." not in relative.parts
        source = STATE / relative
        assert source.exists(), source
        paths = sorted(source.rglob("*")) if source.is_dir() else [source]
        for path in paths:
            if path.is_file() and "__pycache__" not in path.parts:
                copy_file(path, DESTINATION / path.relative_to(STATE))
    if args.source:
        snapshot = validation.snapshot()
        assert snapshot["core"] == validation.CORE_SHA and not snapshot["core_status"]
        output = DESTINATION / "candidate-source.json"
        assert not output.exists(), output
        output.write_text(json.dumps(snapshot, indent=2) + "\n")
        patch = subprocess.check_output(
            ["git", "diff", "--binary", "HEAD", "--", "src", "tests", "tools"],
            cwd=validation.PLUGIN,
        )
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "--", "src", "tests", "tools"],
            cwd=validation.PLUGIN, text=True,
        ).splitlines()
        for name in untracked:
            result = subprocess.run(
                ["git", "diff", "--no-index", "--binary", "--", "/dev/null", name],
                cwd=validation.PLUGIN, stdout=subprocess.PIPE, check=False,
            )
            assert result.returncode == 1, name
            patch += result.stdout
        output = DESTINATION / "candidate-runtime-tests-tools.patch"
        assert not output.exists(), output
        output.write_bytes(patch)
    manifest = {
        str(path.relative_to(DESTINATION)): {
            "sha256": digest(path), "bytes": path.stat().st_size,
        }
        for path in sorted(DESTINATION.rglob("*"))
        if path.is_file() and path.name != "artifact-manifest.json"
    }
    (DESTINATION / "artifact-manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({"files": len(manifest), "bytes": sum(row["bytes"] for row in manifest.values())}))


if __name__ == "__main__":
    main()
