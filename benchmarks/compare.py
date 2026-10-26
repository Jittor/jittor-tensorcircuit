"""Summarize a grid run: cross-check backend outputs and tabulate official timings.

Usage::

    python benchmarks/compare.py RUN_DIR > report.md
    python benchmarks/compare.py RUN_DIR --baseline OLD_RUN_DIR > jittor-change.md

With ``--baseline``, the report instead compares the steady state of two Jittor
builds (the baseline run's and this run's) against this run's PyTorch.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

BACKENDS = ("jittor", "pytorch")
DRIFT_LIMIT = 0.10


def _load_entries(run: Path) -> List[Dict[str, Any]]:
    entries = []
    for manifest in sorted(run.glob("*/*/manifest.jsonl")):
        for line in manifest.read_text().splitlines():
            entry = json.loads(line)
            record_path = Path(entry["record"])
            if record_path.exists():
                entry["record_data"] = json.loads(record_path.read_text())
            entries.append(entry)
    return entries


def _key(entry: Dict[str, Any]) -> Tuple[str, str, str, str]:
    combo = json.dumps(entry["combo"], sort_keys=True)
    return entry["device"], entry["dimension"], entry["series"], combo


def _cross_check(jittor: Dict[str, Any], torch: Dict[str, Any]) -> str:
    """Compare the saved outputs of the first successful round of each backend."""
    combo = jittor["combo"]
    try:
        left, right = np.load(jittor["values"]), np.load(torch["values"])
    except OSError as error:
        return f"missing values ({error})"
    if len(left.files) != len(right.files):
        return f"output count {len(left.files)} vs {len(right.files)}"
    shape_only = combo.get("operation") == "sample" or combo.get("noisy")
    wide = combo.get("dtype") == "complex128"
    for name in left.files:
        a, b = left[name], right[name]
        if a.shape != b.shape:
            return f"shape {a.shape} vs {b.shape}"
        if shape_only:
            continue
        tolerance = 1e-8 if wide else 1e-4
        if not np.allclose(a, b, rtol=tolerance, atol=tolerance):
            return f"values differ (max {np.max(np.abs(a - b)):.2e})"
    return "shape ok (random)" if shape_only else "ok"


def _summary(group: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    good = [e for e in group if e.get("status") == "ok"]
    if not good:
        statuses = sorted({str(e.get("status")) for e in group})
        reason = "/".join(statuses)
        errors = [
            e["record_data"].get("error", "") for e in group if "record_data" in e
        ]
        return {"failed": reason, "error": next((x for x in errors if x), "")}
    iterations = [
        e["record_data"]["official"]["Results"]["Iteration time"] for e in good
    ]
    # Steady state: median per-call time after the first (construction) call.
    steadies = [
        statistics.median(e["record_data"]["call_times"][1:])
        for e in good
        if len(e["record_data"].get("call_times", [])) > 1
    ]
    constructions = [
        e["record_data"]["official"]["Results"]["Construction time"] for e in good
    ]
    memory = [e["record_data"].get("peak_gpu_memory_mib") for e in good]
    basis = steadies or iterations
    spread = (max(basis) - min(basis)) / min(basis) if min(basis) else 0.0
    return {
        "iteration": statistics.median(iterations),
        "steady": statistics.median(steadies) if steadies else None,
        "construction": statistics.median(constructions),
        "memory": max((m for m in memory if m), default=None),
        "rounds": len(good),
        "drift": spread > DRIFT_LIMIT,
        "hosts": sorted({e["record_data"]["host"] for e in good}),
        "jobs": sorted({str(e["record_data"].get("slurm_job_id")) for e in good}),
        "first": good[0],
    }


def _seconds(value: float) -> str:
    if value >= 1:
        return f"{value:.2f} s"
    if value >= 1e-3:
        return f"{value * 1e3:.1f} ms"
    return f"{value * 1e6:.0f} µs"


def _cell(summary: Optional[Dict[str, Any]], field: str) -> str:
    if summary is None:
        return "—"
    if "failed" in summary:
        return summary["failed"]
    if summary[field] is None:
        return "—"
    text = _seconds(summary[field])
    return text + (" ⚠" if field == "steady" and summary["drift"] else "")


def _grouped(
    run: Path,
) -> Dict[Tuple[str, str, str, str], Dict[str, List[Dict[str, Any]]]]:
    groups: Dict[Tuple[str, str, str, str], Dict[str, List[Dict[str, Any]]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    for entry in _load_entries(run):
        groups[_key(entry)][entry["backend"]].append(entry)
    return groups


def _steady(summary: Optional[Dict[str, Any]]) -> Optional[float]:
    if summary is None or "failed" in summary:
        return None
    return summary["steady"]


def _baseline_report(groups, base_groups, args) -> int:
    print(f"新运行：`{args.run.name}`；基线运行：`{args.baseline.name}`。")
    print()
    print(
        "各列均为稳态时间（第一次之后各次调用的中位数，两轮取中位数）。"
        "加速 = 基线 Jittor ÷ 新 Jittor；J/P = Jittor ÷ 同一运行的 PyTorch，< 1 表示 Jittor 更快。"
    )
    current = None
    for key in sorted(
        groups, key=lambda k: (k[0], k[1], k[2], json.loads(k[3]).get("n", 0))
    ):
        device, dimension, series, combo_text = key
        new = {
            b: _summary(groups[key][b]) if groups[key][b] else None for b in BACKENDS
        }
        old = {
            b: (
                _summary(base_groups[key][b])
                if base_groups.get(key, {}).get(b)
                else None
            )
            for b in BACKENDS
        }
        if (device, dimension) != current:
            current = (device, dimension)
            print(f"\n### {device.upper()} · {dimension}\n")
            print(
                "| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |"
            )
            print("| --- " * 9 + "|")
        old_j, new_j, new_p, old_p = (
            _steady(old["jittor"]),
            _steady(new["jittor"]),
            _steady(new["pytorch"]),
            _steady(old["pytorch"]),
        )

        def cell(summary, value):
            if summary is not None and "failed" in summary:
                return summary["failed"]
            return _seconds(value) if value else "—"

        speedup = f"{old_j / new_j:.2f}" if old_j and new_j else "—"
        new_ratio = f"{new_j / new_p:.2f}" if new_j and new_p else "—"
        old_ratio = f"{old_j / old_p:.2f}" if old_j and old_p else "—"
        check = "—"
        if new_j and new_p:
            check = _cross_check(new["jittor"]["first"], new["pytorch"]["first"])
        print(
            f"| {series} | {json.loads(combo_text).get('n')} | {cell(old['jittor'], old_j)} | {cell(new['jittor'], new_j)} "
            f"| {speedup} | {cell(new['pytorch'], new_p)} | {new_ratio} | {old_ratio} | {check} |"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--baseline", type=Path, help="earlier run to compare Jittor with"
    )
    args = parser.parse_args()

    groups = _grouped(args.run)
    if args.baseline:
        return _baseline_report(groups, _grouped(args.baseline), args)

    hosts, jobs, failures, mismatches = set(), set(), [], []
    lines: List[str] = []
    current: Optional[Tuple[str, str]] = None
    for key in sorted(
        groups, key=lambda k: (k[0], k[1], k[2], json.loads(k[3]).get("n", 0))
    ):
        device, dimension, series, combo_text = key
        combo = json.loads(combo_text)
        summaries = {
            b: _summary(groups[key][b]) if groups[key][b] else None for b in BACKENDS
        }
        if (device, dimension) != current:
            current = (device, dimension)
            lines += ["", f"### {device.upper()} · {dimension}", ""]
            memory_header = " | GPU 峰值显存 J / P" if device == "cuda" else ""
            lines += [
                "| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 "
                f"| PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P{memory_header} | 结果校验 |",
                "| --- " * (11 + (device == "cuda")) + "|",
            ]
        jittor, torch = summaries["jittor"], summaries["pytorch"]
        ratio, official_ratio, check = "—", "—", "—"
        if jittor and torch and "failed" not in jittor and "failed" not in torch:
            if jittor["steady"] and torch["steady"]:
                ratio = f"{jittor['steady'] / torch['steady']:.2f}"
            official_ratio = f"{jittor['iteration'] / torch['iteration']:.2f}"
            check = _cross_check(jittor["first"], torch["first"])
            if not check.startswith(("ok", "shape ok")):
                mismatches.append((key, check))
                ratio, official_ratio = f"~~{ratio}~~", f"~~{official_ratio}~~"
        for backend, summary in summaries.items():
            if summary and "failed" in summary:
                failures.append((key, backend, summary["failed"], summary["error"]))
            elif summary:
                hosts.update(summary["hosts"])
                jobs.update(summary["jobs"])
        memory = ""
        if device == "cuda":
            values = [
                s.get("memory") if s and "failed" not in s else None
                for s in (jittor, torch)
            ]
            memory = " | " + " / ".join(f"{v} MiB" if v else "—" for v in values)
        lines.append(
            f"| {series} | {combo.get('n')} | {_cell(jittor, 'construction')} | {_cell(jittor, 'iteration')} "
            f"| {_cell(jittor, 'steady')} | {_cell(torch, 'construction')} | {_cell(torch, 'iteration')} "
            f"| {_cell(torch, 'steady')} | {ratio} | {official_ratio}{memory} | {check} |"
        )

    print(
        f"运行目录：`{args.run}`；节点：{', '.join(sorted(hosts)) or '—'}；作业：{', '.join(sorted(jobs)) or '—'}"
    )
    print()
    print(
        "构造 = 官方 Construction time（第一次调用）；官方迭代 = 官方 Iteration time（之后各次的平均）；"
        "稳态 = 第一次之后各次调用耗时的中位数（启动器逐次记录，含设备同步）。两轮取中位数；"
        f"⚠ 表示两轮稳态相差超过 {DRIFT_LIMIT:.0%}；J/P < 1 表示 Jittor 更快。"
    )
    print("\n".join(lines))
    if mismatches:
        print("\n### 结果不一致（不计入比值）\n")
        for (device, dimension, series, combo), reason in mismatches:
            print(f"- {device} {dimension} {series} `{combo}`：{reason}")
    if failures:
        print("\n### 失败、超时或不支持\n")
        for (device, dimension, series, combo), backend, status, error in failures:
            print(
                f"- {device} {dimension} {series} `{combo}` · {backend}：{status}。{error[:200]}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
