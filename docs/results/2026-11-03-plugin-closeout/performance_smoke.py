"""Serial expanded GPU harness smoke; correctness gates, not formal speed claims."""
import argparse
import importlib.util
import json
from pathlib import Path
import re

STATE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("closeout_validation", STATE / "run.py")
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="expanded-performance-smoke")
    parser.add_argument("--worker-timeout", type=int, default=900)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", args.label) or args.worker_timeout < 1:
        parser.error("Use a simple label and a positive worker timeout")
    torch_python = STATE / "torch-cuda-venv/bin/python"
    assert torch_python.is_file(), torch_python
    core_tree = validation.git(validation.CORE, "rev-parse", "HEAD^{tree}")
    common = [str(validation.PYTHON), str(validation.PLUGIN / "tools/performance/run.py"),
              "--jittor-python", str(validation.PYTHON),
              "--torch-python", str(torch_python),
              "--tensorcircuit-source", str(validation.ROOT / "tensorcircuit-ng"),
              "--plugin-source", str(validation.PLUGIN),
              "--jittor-tree", core_tree,
              "--device", "cuda", "--cuda-visible-device", "0",
              "--nqubits", "4", "--depth", "2", "--batch", "2",
              "--threads", "1", "--warmup", "1", "--repeat", "2",
              "--forward-mode", "inference", "--timeout", str(args.worker_timeout)]
    groups = [
        ("families", ["--matrix-shape", "8", "4", "2", "--shots", "64",
                       "--mps-max-rank", "1", "--workloads", "cumsum",
                       "cumsum_value_and_grad", "svd", "svd_value_and_grad",
                       "eigh", "eigh_value_and_grad", "mps_truncated_forward",
                       "mps_truncated_value_and_grad", "pauli_expectations", "sample_state"]),
        ("scan-view-batch", ["--matrix-shape", "8", "16", "2", "--matrix-batch", "2",
                             "--matrix-layout", "transpose-left", "--scan-axis", "1",
                             "--workloads", "cumsum", "cumsum_value_and_grad"]),
        ("eigh-batch", ["--matrix-size", "4", "--matrix-batch", "2",
                        "--workloads", "eigh", "eigh_value_and_grad"]),
        ("batching", ["--matrix-size", "4", "--workloads", "vqe_vvag", "vqe_vvag_native"]),
    ]
    summary = {"purpose": "small configuration smoke only; warmup=1 repeat=2",
               "known_reference_gap": "unpatched TN0.5.1 public complex SVD returns V.T; preserve failures, no replacement or ratio",
               "groups": {}}
    summary_path = STATE / (args.label + "-summary.json")
    assert not summary_path.exists(), summary_path
    for group, extra in groups:
        label = args.label + "-" + group
        output = STATE / label
        assert not output.exists(), output
        status = validation.execute(label, common + ["--output", str(output)] + extra,
                                    device="cuda", purpose="performance", timeout=21600)
        receipt = json.loads((STATE / (label + ".json")).read_text())
        row = {"exit_status": status, "source_unchanged": receipt["source_unchanged"],
               "report": str(output / "report.json")}
        if (output / "report.json").is_file():
            report = json.loads((output / "report.json").read_text())
            row["comparisons"] = {name: result["comparison"] for name, result in report["workloads"].items()}
        summary["groups"][group] = row
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return int(any(row["exit_status"] or not row["source_unchanged"] for row in summary["groups"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
