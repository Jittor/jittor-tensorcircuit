"""Prepare two reversed, serial expanded CUDA rounds; --run is explicit."""
import argparse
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


validation = load("formal_validation", STATE / "run.py")
runner = load("formal_runner", validation.PLUGIN / "tools/performance/run.py")
GROUPS = {
    "pauli-batching": dict(workloads=["pauli_expectations", "sample_state", "vqe_vvag_native", "vqe_vvag"],
                           extra=["--matrix-size", "4", "--shots", "256"]),
    "scan": dict(workloads=["cumsum", "cumsum_value_and_grad"], extra=["--matrix-shape", "32", "4099", "4", "--scan-axis", "-1"]),
    "eigh": dict(workloads=["eigh", "eigh_value_and_grad"], extra=["--matrix-size", "8", "--matrix-batch", "2"]),
}


def check_smoke(path, groups):
    summary = json.loads(path.read_text())
    current = validation.snapshot()
    passed = set()
    for row in summary["groups"].values():
        if not row["source_unchanged"]:
            continue
        report_path = Path(row["report"])
        label = report_path.parent.name
        receipt = json.loads((STATE / (label + ".json")).read_text())
        if any(receipt["before"][key] != current[key] for key in ("core", "core_tree", "tensorcircuit", "files")):
            continue
        for name, result in row.get("comparisons", {}).items():
            if result["status"] == "passed":
                passed.add(name)
    missing = {name for group in groups for name in GROUPS[group]["workloads"]} - passed
    if missing:
        raise ValueError("Current-source smoke did not pass: " + ", ".join(sorted(missing)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="expanded-formal")
    parser.add_argument("--groups", choices=tuple(GROUPS), nargs="+", default=list(GROUPS))
    parser.add_argument("--smoke-summary", type=Path)
    parser.add_argument("--run", action="store_true", help="Without this flag, print requests only; never starts a worker")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", args.label):
        parser.error("Use a simple label")
    if args.run and args.smoke_summary is None:
        parser.error("--run requires --smoke-summary and passing current-source smoke")
    core_tree = validation.git(validation.CORE, "rev-parse", "HEAD^{tree}")
    common = ["--jittor-python", str(validation.PYTHON),
              "--torch-python", str(STATE / "torch-cuda-venv/bin/python"),
              "--tensorcircuit-source", str(validation.ROOT / "tensorcircuit-ng"),
              "--plugin-source", str(validation.PLUGIN), "--jittor-tree", core_tree,
              "--device", "cuda", "--cuda-visible-device", "0", "--threads", "1",
              "--nqubits", "6", "--depth", "3", "--batch", "4",
              "--warmup", "3", "--repeat", "30", "--forward-mode", "inference", "--timeout", "1200"]
    jobs = []
    for round_number, order in ((1, "pytorch-first"), (2, "jittor-first")):
        groups = args.groups if round_number == 1 else list(reversed(args.groups))
        for group in groups:
            label = f"{args.label}-r{round_number}-{group}"
            output = STATE / label
            workloads = GROUPS[group]["workloads"]
            if round_number == 2:
                workloads = list(reversed(workloads))
            arguments = common + ["--backend-order", order, "--output", str(output)] + GROUPS[group]["extra"] + ["--workloads", *workloads]
            runner.parse_args(arguments)
            jobs.append(dict(label=label, output=str(output), round=round_number, group=group,
                             command=[str(validation.PYTHON), str(validation.PLUGIN / "tools/performance/run.py"), *arguments]))
    if not args.run:
        print(json.dumps(jobs, indent=2))
        return 0
    check_smoke(args.smoke_summary, args.groups)
    summary = dict(protocol="all jobs serial; warmup3 repeat30; reverse backend, group and workload order in round2; shared performance-cuda cache; no strict cold-cache claim",
                   reference_limitations="Public unpatched TN0.5.1 complex SVD control failed; SVD/MPS truncated smoke and diagnostics retained, not silently replaced or included in formal broad-family claims",
                   smoke_summary=str(args.smoke_summary), jobs={})
    summary_path = STATE / (args.label + "-summary.json")
    assert not summary_path.exists(), summary_path
    for job in jobs:
        assert not Path(job["output"]).exists(), job["output"]
        status = validation.execute(job["label"], job["command"], device="cuda", purpose="performance", timeout=14400)
        receipt = json.loads((STATE / (job["label"] + ".json")).read_text())
        row = dict(job, exit_status=status, source_unchanged=receipt["source_unchanged"])
        report_path = Path(job["output"]) / "report.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text())
            row["comparisons"] = {name: result["comparison"] for name, result in report["workloads"].items()}
            row["input_sha256"] = report["config"]["input_sha256"]
        summary["jobs"][job["label"]] = row
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return int(any(row["exit_status"] or not row["source_unchanged"] for row in summary["jobs"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
