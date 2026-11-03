"""Serial before-edit profiles; diagnostic only, not new speed comparisons."""

import json
from pathlib import Path
import subprocess

import run as validation

STATE = Path(__file__).resolve().parent


def main():
    output = STATE / "profile-sequence.json"
    assert not output.exists(), output
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
         "--format=csv,noheader"], text=True,
    ).strip()
    assert not processes, processes
    source = validation.snapshot()
    summary = {"scope": "serial diagnostic profiles, no new cross-framework timings",
               "source": source, "jobs": []}
    jobs = (
        ("scan", "cumsum"), ("scan", "cumsum_value_and_grad"),
        ("eigh", "eigh"), ("eigh", "eigh_value_and_grad"),
        ("pauli-batching", "vqe_vvag"),
        ("pauli-batching", "vqe_vvag_native"),
    )
    for group, workload in jobs:
        for mode in ("python", "native"):
            assert validation.snapshot() == source, "source changed before profile"
            label = "profile-" + workload.replace("_", "-") + "-" + mode
            request = validation.BASE_STATE / ("plugin-formal-r1-expanded-r2-" + group) / "request.json"
            prefix = STATE / "profiles" / (workload + "-" + mode)
            code = validation.execute(
                label,
                [str(validation.PYTHON), "tools/performance/profile_workload.py",
                 "--request", str(request), "--workload", workload,
                 "--mode", mode, "--steps", "10", "--output", str(prefix),
                 "--plugin-source", str(validation.PLUGIN)],
                device="cuda", purpose="performance", timeout=1200,
            )
            receipt = json.loads((STATE / (label + ".json")).read_text())
            summary["jobs"].append({"label": label, "exit_code": code,
                                    "source_unchanged": receipt["source_unchanged"],
                                    "prefix": str(prefix), "request": str(request)})
            summary["final_source_unchanged"] = validation.snapshot() == source
            output.write_text(json.dumps(summary, indent=2) + "\n")
            if code or not summary["final_source_unchanged"]:
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
