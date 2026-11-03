"""Serial formal measurements, gated by completed frozen-source regressions."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

STATE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("closeout_validation", STATE / "run.py")
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-summary", required=True, type=Path)
    parser.add_argument("--label", default="plugin-formal-r1")
    args = parser.parse_args()
    if not args.label.replace("-", "").replace("_", "").isalnum():
        parser.error("Use a simple label")
    current = validation.snapshot()
    for name in ("full-cpu-r6", "full-cuda-r3", "docs-cpu-r2", "docs-cuda-r2"):
        receipt = json.loads((STATE / (name + ".json")).read_text())
        assert receipt["exit_code"] == 0 and not receipt["timeout"], name
        assert receipt["source_unchanged"] and receipt["after"] == current, name
    assert args.smoke_summary.is_file(), args.smoke_summary
    output = STATE / (args.label + "-sequence.json")
    assert not output.exists(), output
    gpu_processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    assert not gpu_processes, "GPU still has compute processes: " + gpu_processes
    gpu_status = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,uuid,utilization.gpu,memory.used", "--format=csv,noheader"],
        text=True,
    ).strip()
    summary = dict(protocol="all jobs serial after completed full CPU/CUDA and documentation regressions; shared performance cache; no strict cold-cache claim",
                   source=current, initial_gpu=gpu_status, initial_compute_processes=gpu_processes, jobs=[])

    def save():
        output.write_text(json.dumps(summary, indent=2) + "\n")

    def launch(name, command):
        print(json.dumps(dict(stage="begin", name=name, command=command)), flush=True)
        result = subprocess.run(command, cwd=validation.PLUGIN, check=False)
        summary["jobs"].append(dict(name=name, command=command, exit_code=result.returncode))
        save()
        print(json.dumps(dict(stage="end", name=name, exit_code=result.returncode)), flush=True)

    save()
    launch("expanded", [sys.executable, str(STATE / "formal_expansion.py"),
                        "--label", args.label + "-expanded", "--smoke-summary", str(args.smoke_summary), "--run"])
    scan_label = args.label + "-scan-ab"
    launch("scan-ab", [sys.executable, str(STATE / "run.py"), scan_label,
                       "--device", "cuda", "--purpose", "performance", "--mode", "command", "--timeout", "14400", "--",
                       str(validation.PYTHON), str(STATE / "scan_ab.py"), "--mode", "suite", "--device", "cuda",
                       "--output", str(STATE / scan_label), "--warmup", "3", "--repeat", "30", "--timeout", "900"])
    for round_number, configurations in ((1, ((4, 2), (6, 3))), (2, ((6, 3), (4, 2)))):
        for nqubits, depth in configurations:
            label = f"{args.label}-capture-r{round_number}-n{nqubits}d{depth}"
            command = [sys.executable, str(STATE / "capture_ab.py"), "--device", "cuda", "--output", str(STATE / label),
                       "--nqubits", str(nqubits), "--depth", str(depth), "--warmup", "5", "--repeat", "30"]
            if round_number == 2:
                command.append("--reverse-order")
            launch(label, command)
    summary["final_source_unchanged"] = validation.snapshot() == current
    save()
    return int(not summary["final_source_unchanged"] or any(row["exit_code"] for row in summary["jobs"]))


if __name__ == "__main__":
    raise SystemExit(main())
