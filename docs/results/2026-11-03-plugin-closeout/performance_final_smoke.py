"""Final-source precheck of the eight formal workloads; explicit --run only."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re


STATE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validation = load("final_smoke_validation", STATE / "run.py")
runner = load("final_smoke_runner", validation.PLUGIN / "tools/performance/run.py")
GROUPS = (
    ("pauli-batching", ["--matrix-size", "4", "--shots", "256", "--workloads",
                        "pauli_expectations", "sample_state", "vqe_vvag_native", "vqe_vvag"]),
    ("scan", ["--matrix-shape", "32", "4099", "4", "--scan-axis", "-1",
              "--workloads", "cumsum", "cumsum_value_and_grad"]),
    ("eigh", ["--matrix-size", "8", "--matrix-batch", "2",
              "--workloads", "eigh", "eigh_value_and_grad"]),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="expanded-final-source-smoke-r1")
    parser.add_argument("--previous-summary", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", args.label):
        parser.error("Use a simple label")
    core_tree = validation.git(validation.CORE, "rev-parse", "HEAD^{tree}")
    common = ["--jittor-python", str(validation.PYTHON),
              "--torch-python", str(STATE / "torch-cuda-venv/bin/python"),
              "--tensorcircuit-source", str(validation.ROOT / "tensorcircuit-ng"),
              "--plugin-source", str(validation.PLUGIN), "--jittor-tree", core_tree,
              "--device", "cuda", "--cuda-visible-device", "0", "--threads", "1",
              "--nqubits", "6", "--depth", "3", "--batch", "4",
              "--warmup", "1", "--repeat", "2", "--forward-mode", "inference", "--timeout", "1200"]
    jobs = []
    for group, extra in GROUPS:
        label = args.label + "-" + group
        output = STATE / label
        arguments = common + ["--output", str(output)] + extra
        runner.parse_args(arguments)
        jobs.append(dict(label=label, output=str(output), group=group,
                         command=[str(validation.PYTHON), str(validation.PLUGIN / "tools/performance/run.py"), *arguments]))
    if not args.run:
        print(json.dumps(jobs, indent=2))
        return 0
    summary_path = STATE / (args.label + "-summary.json")
    assert not summary_path.exists(), summary_path
    summary = dict(purpose="Final-source numeric/device/provenance smoke only; warmup1 repeat2; not formal performance evidence",
                   protocol="All eight formal workload names and intended shapes rerun after final tool change; serial jobs, shared performance cache; no strict cold-cache claim",
                   reference_limitations="Prior public TN complex SVD failures and source drift are retained separately; no SVD oracle substitution",
                   groups={})
    if args.previous_summary is not None:
        previous = args.previous_summary.read_bytes()
        summary["previous_summary"] = str(args.previous_summary.resolve())
        summary["previous_summary_sha256"] = hashlib.sha256(previous).hexdigest()
    for job in jobs:
        output = Path(job["output"])
        assert not output.exists(), output
        status = validation.execute(job["label"], job["command"], device="cuda", purpose="performance", timeout=14400)
        receipt = json.loads((STATE / (job["label"] + ".json")).read_text())
        row = dict(exit_status=status, source_unchanged=receipt["source_unchanged"], report=str(output / "report.json"))
        if (output / "report.json").is_file():
            report = json.loads((output / "report.json").read_text())
            row["comparisons"] = {name: result["comparison"] for name, result in report["workloads"].items()}
        summary["groups"][job["group"]] = row
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(summary_path, flush=True)
    return int(any(row["exit_status"] or not row["source_unchanged"] for row in summary["groups"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
