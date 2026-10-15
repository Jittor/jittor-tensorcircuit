"""Generate a source-derived TensorCircuit backend capability matrix."""

from __future__ import annotations

import argparse
import ast
import importlib.metadata
import json
from pathlib import Path
import sys
import tomllib
from typing import Any, Dict, Iterable, List, Mapping, Tuple

ROOT = Path(__file__).resolve().parents[1]
TC_ROOT = ROOT.parent / "tensorcircuit-ng"
TN_ROOT = Path(importlib.metadata.distribution("tensornetwork-ng").locate_file(""))
SOURCES = {
    "tensornetwork_abstract": TN_ROOT / "tensornetwork/backends/abstract_backend.py",
    "tensornetwork_pytorch": TN_ROOT
    / "tensornetwork/backends/pytorch/pytorch_backend.py",
    "tensorcircuit_extended": TC_ROOT / "tensorcircuit/backends/abstract_backend.py",
    "tensorcircuit_pytorch": TC_ROOT / "tensorcircuit/backends/pytorch_backend.py",
    "jittor_backend": ROOT / "src/jittor_tensorcircuit/backend.py",
}
PROFILES = (
    "cpu-complex64-eager",
    "cuda-complex64-eager",
    "cpu-complex128-eager",
    "cuda-complex128-eager",
)
STATUS_DEFINITIONS = {
    "verified-pass": "Targeted tests pass for this profile.",
    "functional-fallback": "Produces eager results but lacks the native transform or performance contract.",
    "partial": "Only a documented subset of the contract is implemented.",
    "missing": "Resolution ends at an abstract NotImplementedError stub.",
    "blocked-upstream": "Completion currently requires a Jittor core capability.",
    "unverified": "A concrete path exists but has no targeted parity evidence yet.",
}
AD_METHODS = {
    "grad",
    "hessian",
    "jacbwd",
    "jacfwd",
    "jacrev",
    "jvp",
    "optimizer",
    "value_and_grad",
    "vectorized_value_and_grad",
    "vjp",
    "vmap",
    "vvag",
}


def _class_node(path: Path, class_name: str) -> ast.ClassDef:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return node
    raise ValueError(f"{class_name} is absent from {path}")


def _methods(node: ast.ClassDef) -> Dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {
        item.name: item
        for item in node.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _aliases(node: ast.ClassDef) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for item in node.body:
        if not isinstance(item, ast.Assign) or not isinstance(item.value, ast.Name):
            continue
        for target in item.targets:
            if isinstance(target, ast.Name) and not target.id.startswith("__"):
                result[target.id] = item.value.id
    return result


def _patched_methods(path: Path, target_class: str) -> Dict[str, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    result: Dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Name):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Attribute):
                continue
            owner = ast.unparse(target.value)
            if owner.endswith(target_class):
                result[target.attr] = node.value.id
    return result


def _stub(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    body = list(node.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, (ast.Constant, ast.Str))
    ):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Raise):
        return False
    exception = body[0].exc
    if isinstance(exception, ast.Call):
        exception = exception.func
    return isinstance(exception, ast.Name) and exception.id == "NotImplementedError"


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    return f"({ast.unparse(node.args)})"


def _resolution(
    name: str,
    direct: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef],
    aliases: Mapping[str, str],
    tn_concrete: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef],
    patches: Mapping[str, str],
    tn_abstract: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef],
    extended: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef],
    extended_aliases: Mapping[str, str],
    owner: str,
) -> Dict[str, str]:
    if name in direct:
        return {
            "kind": "direct",
            "owner": owner,
            "implementation": "abstract_stub" if _stub(direct[name]) else "concrete",
        }
    if name in aliases:
        return {
            "kind": "alias",
            "owner": owner,
            "implementation": "concrete",
            "target": aliases[name],
        }
    if name in patches:
        return {
            "kind": "monkey_patch",
            "owner": owner,
            "implementation": "concrete",
            "target": patches[name],
        }
    if name in tn_concrete:
        return {
            "kind": "inherited",
            "owner": "TensorNetworkPyTorchBackend",
            "implementation": "concrete",
        }
    if name in tn_abstract:
        return {
            "kind": "inherited",
            "owner": "AbstractBackend",
            "implementation": (
                "abstract_stub" if _stub(tn_abstract[name]) else "generic_fallback"
            ),
        }
    if name in extended:
        return {
            "kind": "inherited",
            "owner": "ExtendedBackend",
            "implementation": (
                "abstract_stub" if _stub(extended[name]) else "generic_fallback"
            ),
        }
    if name in extended_aliases:
        return {
            "kind": "inherited_alias",
            "owner": "ExtendedBackend",
            "implementation": "concrete",
            "target": extended_aliases[name],
        }
    return {"kind": "missing", "owner": owner, "implementation": "abstract_stub"}


def _overrides() -> Dict[str, Dict[str, Any]]:
    data = tomllib.loads(
        (ROOT / "backend-capabilities.overrides.toml").read_text(encoding="utf-8")
    )
    if data.get("schema_version") != 1:
        raise ValueError("unsupported override schema")
    overrides = {entry["id"]: entry for entry in data.get("capability", [])}
    for group in data.get("capability_group", []):
        common = {key: value for key, value in group.items() if key != "ids"}
        for capability_id in group["ids"]:
            if capability_id in overrides:
                raise ValueError(f"duplicate capability override: {capability_id}")
            overrides[capability_id] = {"id": capability_id, **common}
    return overrides


def _relative(path: Path) -> str:
    # Artifact identity must not depend on the checkout name, symlinks or venv.
    for name, root in (
        ("tensornetwork-ng", TN_ROOT),
        ("tensorcircuit-ng", TC_ROOT),
        ("jittor-tensorcircuit", ROOT),
    ):
        try:
            relative = path.resolve().relative_to(root.resolve())
        except ValueError:
            continue
        return f"{name}/{relative.as_posix()}"
    raise ValueError(f"source is outside the known project roots: {path}")


def build_matrix() -> Dict[str, Any]:
    tn_base = _methods(
        _class_node(SOURCES["tensornetwork_abstract"], "AbstractBackend")
    )
    tn_torch = _methods(_class_node(SOURCES["tensornetwork_pytorch"], "PyTorchBackend"))
    extended_node = _class_node(SOURCES["tensorcircuit_extended"], "ExtendedBackend")
    extended = _methods(extended_node)
    extended_aliases = _aliases(extended_node)
    torch_node = _class_node(SOURCES["tensorcircuit_pytorch"], "PyTorchBackend")
    torch_direct = _methods(torch_node)
    torch_aliases = _aliases(torch_node)
    torch_patches = _patched_methods(SOURCES["tensorcircuit_pytorch"], "PyTorchBackend")
    jittor_node = _class_node(SOURCES["jittor_backend"], "JittorBackend")
    jittor_direct = _methods(jittor_node)
    jittor_aliases = _aliases(jittor_node)
    overrides = _overrides()

    # PyTorchBackend also exposes backend-specific public API (currently the
    # optimizer adapter) outside the two abstract contracts. Include those
    # names so ``pytorch_parity_gaps`` describes the reference class rather
    # than only the AbstractBackend/ExtendedBackend intersection.
    names = sorted(
        set(tn_base)
        | set(extended)
        | {name for name in extended_aliases if not name.startswith("_")}
        | {name for name in torch_direct if not name.startswith("_")}
        | {name for name in torch_aliases if not name.startswith("_")}
    )
    capabilities: List[Dict[str, Any]] = []
    for name in names:
        contracts = []
        if name in tn_base:
            contracts.append(
                {
                    "layer": "tensornetwork",
                    "owner": "AbstractBackend",
                    "signature": _signature(tn_base[name]),
                }
            )
        if name in extended:
            contracts.append(
                {
                    "layer": "tensorcircuit",
                    "owner": "ExtendedBackend",
                    "signature": _signature(extended[name]),
                }
            )
        elif name in extended_aliases:
            contracts.append(
                {
                    "layer": "tensorcircuit",
                    "owner": "ExtendedBackend",
                    "alias_target": extended_aliases[name],
                }
            )
        if not contracts and name in torch_direct:
            contracts.append(
                {
                    "layer": "pytorch-reference",
                    "owner": "PyTorchBackend",
                    "signature": _signature(torch_direct[name]),
                }
            )
        elif not contracts and name in torch_aliases:
            contracts.append(
                {
                    "layer": "pytorch-reference",
                    "owner": "PyTorchBackend",
                    "alias_target": torch_aliases[name],
                }
            )

        jittor = _resolution(
            name,
            jittor_direct,
            jittor_aliases,
            {},
            {},
            tn_base,
            extended,
            extended_aliases,
            "JittorBackend",
        )
        pytorch = _resolution(
            name,
            torch_direct,
            torch_aliases,
            tn_torch,
            torch_patches,
            tn_base,
            extended,
            extended_aliases,
            "PyTorchBackend",
        )
        default_status = (
            "missing" if jittor["implementation"] == "abstract_stub" else "unverified"
        )
        assessment = {profile: {"status": default_status} for profile in PROFILES}

        capability_id = f"backend.{name}"
        override = overrides.get(capability_id)
        capability: Dict[str, Any] = {
            "id": capability_id,
            "contracts": contracts,
            "resolution": {"jittor": jittor, "pytorch": pytorch},
            "pytorch_gap": (
                pytorch["implementation"] != "abstract_stub"
                and jittor["implementation"] == "abstract_stub"
            ),
            "assessment": assessment,
        }
        if capability["pytorch_gap"]:
            if name in AD_METHODS:
                capability["priority"] = "P3"
            elif name in tn_base:
                capability["priority"] = "P1"
            else:
                capability["priority"] = "P2"
        if override:
            for profile in override.get("profiles", []):
                entry = {"status": override["status"]}
                if "blocker" in override:
                    entry["blocker"] = override["blocker"]
                assessment[profile] = entry
            for key in ("priority", "note", "tests"):
                if key in override:
                    capability[key] = override[key]
        capabilities.append(capability)

    unknown_overrides = sorted(set(overrides) - {item["id"] for item in capabilities})
    if unknown_overrides:
        raise ValueError(f"unknown capability overrides: {unknown_overrides}")

    summary: Dict[str, Any] = {"contract_methods": len(capabilities)}
    for backend in ("jittor", "pytorch"):
        counts: Dict[str, int] = {}
        for item in capabilities:
            implementation = item["resolution"][backend]["implementation"]
            counts[implementation] = counts.get(implementation, 0) + 1
        summary[f"{backend}_resolution"] = counts
    summary["pytorch_parity_gaps"] = sum(
        bool(item["pytorch_gap"]) for item in capabilities
    )
    summary["pytorch_gap_priorities"] = {
        priority: sum(
            bool(item["pytorch_gap"] and item.get("priority") == priority)
            for item in capabilities
        )
        for priority in ("P0", "P1", "P2", "P3")
    }
    summary["profile_status"] = {
        profile: {
            status: sum(
                item["assessment"][profile]["status"] == status for item in capabilities
            )
            for status in STATUS_DEFINITIONS
        }
        for profile in PROFILES
    }

    return {
        "schema_version": 1,
        "backend": "jittor",
        "assessment_baseline": (
            "063531e5 historical assessments and scoped 316e1fe79 revisions; "
            "2026-10-15 acceptance uses plugin source 67c98560 and Jittor "
            "2.0.0@73bffaed, tree e0d9446 identical to upstream 659e6a47, "
            "with TensorCircuit-NG e606e50b; complete 786-case CPU/CUDA "
            "suite runs and the official core double-session gate pass "
            "within the documented basic eager complex64 beta scope"
        ),
        "verification_notes": (
            "The historical 703-case evidence and scoped revisions used "
            "316e1fe79. The final current "
            "CPU/CUDA XMLs each contain 786 cases: all 703 original cases "
            "retained and 83 added, with no failures or errors and both runs "
            "exiting 0. CPU reports 777 passed and 9 skipped in 1789.66s; "
            "CUDA reports 784 passed, 1 skipped and 1 strict xfailed in "
            "10230.99s. All eight CUDA-only CPU skips pass on CUDA. Optional "
            "cotengra is absent in both source profiles; its installed-wheel "
            "CPU test passes (1 passed, 41.54s). The independent 0.1.0b1 wheel "
            "CUDA full suite reports 785 passed, 1 strict xfailed and no skips "
            "in 11350.82s, retaining the same 786 cases and passing cotengra. "
            "Its exit code, installed module provenance and completeness checks "
            "pass; Jittor and TensorCircuit still use pinned editable sources. "
            "The sole CUDA xfail is CuPy 13.6.0 negative-stride production. "
            "Official core reports 322 passed, 42 skipped and 1 xfailed under "
            "upstream's current assertions, with two completion markers and "
            "both sessions exiting 0. The completeness audit passes. Basic "
            "eager complex64 CPU/CUDA beta acceptance is complete within "
            "these test and exclusion boundaries, not all-API or full-complex128 "
            "certification; per-method status grades remain conservative. "
            "SGD copy snapshots correct a test assumption, not a core fix: "
            "native clone remains a shared view. General zero-base complex "
            "power backward and rank-deficient QR higher derivatives are "
            "explicitly rejected, not implemented. See development-plan.md "
            "sections 3.16-3.17 and jittor-core-gaps.md for evidence and open boundaries."
        ),
        "profiles": list(PROFILES),
        "profile_constraints": {
            "cpu-complex128-eager": (
                "Native complex128 is registered upstream; full profile acceptance "
                "remains pending. The merged operand-cast fix is part of the baseline; "
                "see development-plan.md for scoped CPU/CUDA evidence. New complex64 "
                "linalg higher-order AD regressions do not certify complex128, "
                "degenerate spectra or arbitrary callback differentiation. "
                "Historical assessments do not establish full profile support."
            ),
            "cuda-complex128-eager": (
                "Native complex128 is registered upstream; full profile acceptance "
                "remains pending. The merged operand-cast fix is part of the baseline; "
                "see development-plan.md for scoped CPU/CUDA evidence. New complex64 "
                "linalg higher-order AD regressions do not certify complex128, "
                "degenerate spectra or arbitrary callback differentiation. "
                "Historical assessments do not establish full profile support."
            ),
        },
        "status_definitions": STATUS_DEFINITIONS,
        "sources": {name: _relative(path) for name, path in SOURCES.items()},
        "summary": summary,
        "capabilities": capabilities,
    }


def _json(matrix: Mapping[str, Any]) -> str:
    return json.dumps(matrix, indent=2, sort_keys=True) + "\n"


def _markdown(matrix: Mapping[str, Any]) -> str:
    summary = matrix["summary"]
    lines = [
        "# 后端能力矩阵",
        "",
        "本文件由 `python tools/backend_capabilities.py generate` 自动生成。",
        "`resolution` 是源码事实；各 profile 的状态才是测试或人工审查结论。",
        "",
        "评估基线保留 `063531e5` 与 `316e1fe79` 的历史证据；本轮冻结插件源码 `67c98560`，使用 Jittor 2.0.0@`73bffaed`。",
        "核心源码 tree `e0d9446` 与上游 `659e6a47` 相同，TC 固定 `e606e50b`；最终 CPU/CUDA XML 均为 786 项，保留原 703 项并新增 83 项。",
        "CPU：777 passed、9 skipped（1789.66 秒）；CUDA：784 passed、1 skipped、1 strict xfailed（10230.99 秒）；两次完整会话均退出 0。",
        "CPU 跳过的 8 项 CUDA 专用测试均在 CUDA 通过；源码环境缺少的 cotengra 已在独立 wheel CPU 和 CUDA 补验。",
        "独立安装 0.1.0b1 wheel CUDA 全量：785 passed、1 strict xfailed、0 skipped（11350.82 秒）；保留同一 786 节点、退出 0，安装来源与完整性核对通过。核心和 TC 仍为固定源码 editable，不外推三项目 PyPI/wheel 全链路验收。",
        "CUDA 唯一 strict xfail 是 CuPy 13.6.0 负 stride producer，不豁免 Jittor consumer；官方 core 按当前断言为 322 passed、42 skipped、1 xfailed，两会话退出 0 且完整性标记齐全。",
        "当前套件及上述排除范围内，基础 eager complex64 CPU/CUDA beta 验收通过；不据此升级全部 API、任意变换或完整 complex128 的能力声明。",
        "SGD 独立 copy 快照修正的是测试假设而非核心；一般复数零底反向和秩亏 QR 高阶为明确拒绝边界，不是已实现相应导数。",
        "历史记录、本轮完整性核对及范围说明见 [开发记录](development-plan.md) §3.15–§3.17。",
        "原生 complex128 已注册且 operand-cast 修复已合入，但完整 CPU/CUDA complex128 profile 仍待验收。",
        "新增 complex64 linalg 高阶 AD 回归不代表退化谱、任意 callback 或 complex128 高阶已全面通过。",
        "",
        f"- 合同方法数：{summary['contract_methods']}",
        f"- PyTorch 有具体路径、Jittor 仍为 stub 的差距：{summary['pytorch_parity_gaps']}",
        "",
        "| 能力 | Jittor resolution | PyTorch resolution | CPU complex64 | 优先级 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in matrix["capabilities"]:
        lines.append(
            "| {id} | {jr} | {pr} | {status} | {priority} |".format(
                id=item["id"],
                jr=item["resolution"]["jittor"]["implementation"],
                pr=item["resolution"]["pytorch"]["implementation"],
                status=item["assessment"]["cpu-complex64-eager"]["status"],
                priority=item.get("priority", ""),
            )
        )
    return "\n".join(lines) + "\n"


def _artifacts(matrix: Mapping[str, Any]) -> Iterable[Tuple[Path, str]]:
    yield ROOT / "docs/backend-capabilities.json", _json(matrix)
    yield ROOT / "docs/backend-capabilities.md", _markdown(matrix)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("generate", "check"))
    args = parser.parse_args()
    matrix = build_matrix()
    if args.command == "generate":
        for path, content in _artifacts(matrix):
            path.write_text(content, encoding="utf-8")
        return 0

    stale = []
    for path, content in _artifacts(matrix):
        if not path.is_file() or path.read_text(encoding="utf-8") != content:
            stale.append(str(path.relative_to(ROOT)))
    if stale:
        print("stale capability artifacts: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
