"""Copy explicit review evidence; preserve complete large traces with gzip."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import run as validation

STATE = Path(__file__).resolve().parent
DESTINATION = validation.PLUGIN / "docs/results/2026-11-03-plugin-performance-review"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*")
    parser.add_argument("--candidate-patch", action="store_true")
    args = parser.parse_args()
    assert DESTINATION.is_dir(), "Create the reviewed README before archiving"
    if args.candidate_patch:
        source = json.loads((STATE / "candidate-source.json").read_text())
        candidate = Path(source["candidate"])
        current = {
            str(path.relative_to(candidate)): digest(path)
            for folder in ("src", "tests", "tools")
            for path in sorted((candidate / folder).rglob("*.py"))
            if "__pycache__" not in path.parts
        }
        assert current == source["candidate_files"]
        assert subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=candidate, text=True,
        ).strip() == "ef66b6cb38bee75a57e4ccd503a5c04b0bcb5a33"
        patch = subprocess.check_output(
            ["git", "diff", "--binary", "HEAD", "--", "src", "tests", "tools"],
            cwd=candidate,
        )
        names = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "--", "src", "tests", "tools"],
            cwd=candidate, text=True,
        ).splitlines()
        for name in names:
            completed = subprocess.run(
                ["git", "diff", "--no-index", "--binary", "--", "/dev/null", name],
                cwd=candidate, stdout=subprocess.PIPE, check=False,
            )
            assert completed.returncode == 1, name
            patch += completed.stdout
        destination = DESTINATION / "candidate-runtime-tests-tools.patch"
        if destination.exists():
            assert destination.read_bytes() == patch
        else:
            destination.write_bytes(patch)
    compressed_path = DESTINATION / "compressed-traces.json"
    compressed = json.loads(compressed_path.read_text()) if compressed_path.exists() else {}
    for name in args.targets:
        relative = Path(name)
        assert not relative.is_absolute() and ".." not in relative.parts
        source = STATE / relative
        assert source.exists(), source
        paths = sorted(source.rglob("*")) if source.is_dir() else [source]
        for path in paths:
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            assert not path.is_symlink(), path
            destination = DESTINATION / path.relative_to(STATE)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if path.name.endswith(".trace.json") and path.stat().st_size > 1_000_000:
                destination = destination.with_suffix(".json.gz")
                original = path.read_bytes()
                if not destination.exists():
                    with destination.open("xb") as output:
                        with gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as stream:
                            stream.write(original)
                with gzip.open(destination, "rb") as stream:
                    assert stream.read() == original, destination
                compressed[str(destination.relative_to(DESTINATION))] = {
                    "original_relative_path": str(path.relative_to(STATE)),
                    "original_bytes": len(original),
                    "original_sha256": hashlib.sha256(original).hexdigest(),
                    "gzip_sha256": digest(destination),
                    "lossless": True,
                }
            elif destination.exists():
                assert digest(destination) == digest(path), destination
            else:
                shutil.copy2(path, destination)
    compressed_path.write_text(json.dumps(compressed, indent=2) + "\n")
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
    print(json.dumps({"files": len(manifest), "bytes": sum(item["bytes"] for item in manifest.values()),
                      "lossless_compressed_traces": len(compressed)}))


if __name__ == "__main__":
    main()
