"""Render only a complete, accepted formal audit as Markdown (stdlib only)."""

import argparse
import hashlib
import json
import math
from pathlib import Path

WORKLOADS = {
    "pauli_expectations": "pauli-batching",
    "sample_state": "pauli-batching",
    "vqe_vvag": "pauli-batching",
    "vqe_vvag_native": "pauli-batching",
    "cumsum": "scan",
    "cumsum_value_and_grad": "scan",
    "eigh": "eigh",
    "eigh_value_and_grad": "eigh",
}
STAT_KEYS = ("p50_s", "p90_s", "mean_s", "max_s")
CAPTURE_MODES = ("record-false", "record-true")
CONFIGS = ((4, 2), (6, 3))
SCAN_CASES = [
    f"r{r}-{shape}-{dtype}-{mode}"
    for r in (1, 2)
    for shape in ("2x3", "32x4099")
    for dtype in ("float32", "complex64")
    for mode in ("forward", "ad")
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value, label):
    require(
        type(value) in (float, int) and math.isfinite(value) and value > 0,
        label + ": expected a positive finite number",
    )
    return value


def integer(value, label):
    require(
        type(value) is int and value >= 0, label + ": expected a nonnegative integer"
    )
    return value


def close(actual, expected, label):
    positive(actual, label)
    require(
        math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15),
        label + ": ratio disagrees with recomputed statistics",
    )


def statistics(value, label):
    for key in (*STAT_KEYS, "first_call_s"):
        positive(value[key], label + ":" + key)
    require(
        value["p50_s"] <= value["p90_s"] <= value["max_s"],
        label + ": inconsistent percentiles",
    )
    require(value["mean_s"] <= value["max_s"], label + ": inconsistent mean")


def ratios(value, numerator, denominator, label):
    for key in STAT_KEYS:
        close(value[key], numerator[key] / denominator[key], label + ":" + key)


def indexed(rows, key, expected, label):
    require(type(rows) is list, label + ": expected a list")
    result = {}
    for row in rows:
        item = key(row)
        require(item not in result, label + ": duplicate case " + str(item))
        result[item] = row
    require(set(result) == set(expected), label + ": missing or unknown cases")
    return result


def validate(data):
    """Reject the whole document instead of rendering selected passing rows."""
    require(data["accepted"] is True, "Formal audit was not accepted")
    require(data["issues"] == [], "Formal audit has issues")
    expanded = indexed(
        data["expanded"],
        lambda row: (row["workload"], row["round"]),
        ((name, r) for name in WORKLOADS for r in (1, 2)),
        "expanded",
    )
    for (name, r), row in expanded.items():
        require(
            type(r) is int and row["group"] == WORKLOADS[name],
            "expanded: group/round mismatch",
        )
        comparison = row["comparison"]
        require(comparison["status"] == "passed", "expanded: rejected comparison")
        digest = row["input_sha256"]
        require(
            type(digest) is str
            and len(digest) == 64
            and all(char in "0123456789abcdef" for char in digest),
            "expanded: invalid input hash",
        )
        for backend in ("jittor", "pytorch"):
            statistics(row[backend], name + ":" + backend)
        ratios(row["ratios"], row["jittor"], row["pytorch"], name)
        for stat in ("p50", "p90"):
            close(
                comparison[stat + "_jittor_over_pytorch"],
                row["ratios"][stat + "_s"],
                name,
            )
    for name in WORKLOADS:
        require(
            expanded[name, 1]["input_sha256"] == expanded[name, 2]["input_sha256"],
            name + ": different inputs across rounds",
        )

    scan = indexed(data["scan_ab"], lambda row: row["case"], SCAN_CASES, "scan")
    for case, row in scan.items():
        require(
            row["accepted"] is True
            and row["failures"] == []
            and row["invariant_mismatches"] == []
            and row["array_comparison"]["passed"] is True,
            "scan: rejected comparison",
        )
        require(
            type(row["round"]) is int and case.startswith(f"r{row['round']}-"),
            "scan: round mismatch",
        )
        expected_order = (
            ["doubling", "native"] if row["round"] == 1 else ["native", "doubling"]
        )
        require(row["order"] == expected_order, "scan: algorithm order mismatch")
        timing = row["recomputed_statistics"]
        require(set(timing) == {"native", "doubling"}, "scan: missing statistics")
        for mode in timing:
            statistics(timing[mode], case + ":" + mode)
            close(
                row["first_call_s"][mode],
                timing[mode]["first_call_s"],
                case + ":first_call_s",
            )
        ratios(row["native_over_doubling"], timing["native"], timing["doubling"], case)

    capture = indexed(
        data["capture_ab"],
        lambda row: (row["round"], row["nqubits"], row["depth"]),
        ((r, n, d) for r in (1, 2) for n, d in CONFIGS),
        "capture",
    )
    for key, row in capture.items():
        require(
            all(type(part) is int for part in key), "capture: invalid configuration"
        )
        require(set(row["comparisons"]) == set(CAPTURE_MODES), "capture: missing modes")
        timing = row["recomputed_statistics"]
        require(set(timing) == {"eager", *CAPTURE_MODES}, "capture: missing statistics")
        for mode in timing:
            statistics(timing[mode], str(key) + ":" + mode)
        for mode, comparison in row["comparisons"].items():
            require(comparison["status"] == "passed", "capture: rejected comparison")
            require(
                integer(comparison["captured"], "captured") >= 1,
                "capture: no captured step",
            )
            timed = integer(comparison["timed_samples"], "timed_samples")
            replayed = integer(comparison["replayed_samples"], "replayed_samples")
            require(timed == replayed == 30, "capture: incomplete timed replay")
            require(
                integer(comparison["replayed"], "replayed") >= replayed,
                "capture: cumulative replay count below timed replay count",
            )
            graph = integer(comparison["graph_samples"], "graph_samples")
            require(graph <= timed, "capture: graph samples exceed timed samples")
            execution = (
                "CUDA graph for every timed sample"
                if graph == timed
                else "executor replay (not an all-CUDA-graph timing)"
            )
            require(
                comparison["execution"] == execution,
                "capture: incorrect execution label",
            )
            ratios(
                comparison["recomputed_ratios"],
                timing[mode],
                timing["eager"],
                str(key) + ":" + mode,
            )
            for stat in ("p50", "p90"):
                close(
                    comparison[stat + "_capture_over_eager"],
                    comparison["recomputed_ratios"][stat + "_s"],
                    mode,
                )
    return expanded, scan, capture


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        ]
    )


def ms(seconds):
    return f"{seconds * 1000:.6f}"


def ratio(value):
    return f"{value:.6f}"


def timing_cells(numerator, denominator, values):
    return [
        ms(numerator["p50_s"]),
        ms(denominator["p50_s"]),
        ratio(values["p50_s"]),
        ms(numerator["p90_s"]),
        ms(denominator["p90_s"]),
        ratio(values["p90_s"]),
    ]


def render(data, source_name, source_sha256):
    expanded, scan, capture = validate(data)
    sections = [
        "## GPU 插件收尾性能验收",
        f"数据：`{Path(source_name).name}`；SHA-256：`{source_sha256}`。仅呈现完整审计通过的结果。",
        "所有工作串行执行；两轮反转后端或算法/模式顺序，使用共享 performance-cuda 编译缓存。"
        "这不是严格冷启动（strict-cold）测量，first-call 不用于冷启动比较。"
        "以下 p50/p90 均来自每点 30 个同步计时样本；三组比较目标不同，不能合并统计胜点。",
        "### Jittor / PyTorch：8 项摘要",
        "扩围比较每点预热 3 次。比值为 Jittor / PyTorch，低于 1 表示 Jittor 更快。"
        "`vqe_vvag` 是默认 loop 路径，`vqe_vvag_native` 是显式 native 路径，分开报告。"
        "线路均为 n=6、depth=3；批量梯度 batch=4，Pauli 与采样为单线路（采样 256 shots）；"
        "扫描使用 32×4099 complex64；eigh 使用 8×8、batch=2 complex64。"
        "`sample_state` 使用共享显式 status，计时包含两端 int64 输出规范化；不是不同框架同 seed 随机数比较。",
    ]
    rows = []
    for name in WORKLOADS:
        rows.append(
            [
                name,
                *[
                    ratio(expanded[name, r]["ratios"][stat])
                    for stat in ("p50_s", "p90_s")
                    for r in (1, 2)
                ],
            ]
        )
    sections.append(
        table(
            ["工作负载", "R1 p50 J/T", "R2 p50 J/T", "R1 p90 J/T", "R2 p90 J/T"], rows
        )
    )
    sections.append("### Jittor / PyTorch：逐轮完整时间")
    rows = []
    for name in WORKLOADS:
        for r in (1, 2):
            row = expanded[name, r]
            rows.append(
                [name, r, *timing_cells(row["jittor"], row["pytorch"], row["ratios"])]
            )
    sections.append(
        table(
            [
                "工作负载",
                "轮次",
                "J p50 ms",
                "T p50 ms",
                "p50 J/T",
                "J p90 ms",
                "T p90 ms",
                "p90 J/T",
            ],
            rows,
        )
    )
    sections += [
        "### Cumsum 算法 A/B（不是 PyTorch 比较）",
        "同一 Jittor 核心上的 native scan / doubling 算法 A/B，每点预热 3 次。"
        "低于 1 表示 native 更快；不是整个插件版本的前后收益，也不能算作对 PyTorch 的胜点。"
        "本组输入启用梯度，forward 保留可微构图而不调用反向；AD 使用公共 value_and_grad。"
        "两臂均省略 K.cumsum 的公共包装，不能与上表 inference 前向的绝对时间混算。",
    ]
    rows = []
    for case in SCAN_CASES:
        row = scan[case]
        timing = row["recomputed_statistics"]
        rows.append(
            [
                case,
                *timing_cells(
                    timing["native"], timing["doubling"], row["native_over_doubling"]
                ),
            ]
        )
    sections.append(
        table(
            [
                "用例（含轮次）",
                "native p50 ms",
                "doubling p50 ms",
                "p50 N/D",
                "native p90 ms",
                "doubling p90 ms",
                "p90 N/D",
            ],
            rows,
        )
    )
    sections += [
        "### Capture / eager A/B（不是 PyTorch 比较）",
        "同一 Jittor 核心内部自动微分整步比较，不含优化器；每点预热 5 次。"
        "所有计时样本必须成功 replay，输入变化时检查完整 value/gradient。"
        "比值为 capture / eager，低于 1 表示 capture 更快；record=False 与 True 分开。"
        "graph_samples=0 仅表示 executor replay，不能称作 CUDA graph 收益；"
        "只有 graph_samples=30/30 才称全部计时样本使用 CUDA graph。",
    ]
    rows = []
    for n, d in CONFIGS:
        for mode in CAPTURE_MODES:
            for r in (1, 2):
                row = capture[r, n, d]
                comparison = row["comparisons"][mode]
                timing = row["recomputed_statistics"]
                graph = comparison["graph_samples"]
                execution = (
                    "CUDA graph（全部）"
                    if graph == 30
                    else (
                        "executor replay（非 graph）"
                        if graph == 0
                        else "混合（非全样本 graph）"
                    )
                )
                rows.append(
                    [
                        f"n{n}/d{d}",
                        mode.removeprefix("record-"),
                        r,
                        *timing_cells(
                            timing[mode],
                            timing["eager"],
                            comparison["recomputed_ratios"],
                        ),
                        f"{comparison['replayed_samples']}/{comparison['timed_samples']}",
                        f"{graph}/30",
                        execution,
                    ]
                )
    sections.append(
        table(
            [
                "配置",
                "record",
                "轮次",
                "capture p50 ms",
                "eager p50 ms",
                "p50 C/E",
                "capture p90 ms",
                "eager p90 ms",
                "p90 C/E",
                "replay 样本",
                "graph_samples",
                "执行类型",
            ],
            rows,
        )
    )
    sections.append(
        "范围说明：本轮冻结的 TensorNetwork-NG 0.5.1 公共 PyTorch complex SVD 参考路径未通过重建校验，"
        "未纳入这 8 项有效性能比较；不能将该参考缺陷计为 Jittor 的成功或失败。"
        "本格式化步骤仅复核已审计 JSON 的完整性、统计量和比值，不重新运行框架；"
        "完整数组、真实设备、源码与同步门禁的证据来自原测量及独立审计记录。"
    )
    return "\n\n".join(sections) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("plugin-formal-r1-measurements.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="New Markdown file; existing files are never overwritten",
    )
    args = parser.parse_args(argv)
    try:
        payload = args.input.read_bytes()
        result = render(
            json.loads(payload), args.input.name, hashlib.sha256(payload).hexdigest()
        )
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(result)
        else:
            print(result, end="")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Refusing to render: {type(error).__name__}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
