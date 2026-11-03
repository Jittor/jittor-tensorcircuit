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
            "2026-11-03 adds scoped cumsum/item/cast/control-flow/tree/Jacobian "
            "assessments on plugin ef66b6cb plus the recorded closeout patch, "
            "backend.py SHA256 "
            "6d27bd994da7fec121683087d793184385e0dbe8150a09cfecf88dd99f2f8a2a, "
            "with clean Jittor fix-flaw@d373fc34b4a1ad692d43ef104a4ebd9a501279f7. "
            "See results/2026-11-03-plugin-closeout/README.md and candidate-source.json "
            "for the exact measured runtime/test/tool snapshot; historical grades "
            "are not automatically promoted. "
            "063531e5 historical assessments and scoped 316e1fe79 revisions; "
            "accepted fixed historical P3 combination is based on 6c0b4c26 "
            "(backend.py SHA256 "
            "86cef49700c6ec88e8ae0bb62c5261a2894e656f70390ebcc1bd5d1736a2b64d); "
            "guarded equal-batch matmul and Jittor shape metadata fast paths; "
            "CUDA-only bounded tensordot metadata planning; Jittor "
            "2.0.0@8657475f510f28a3157d1316b8132b905a081037, "
            "tree aac8abdcf21fb2ee02d769582a3218d980f7d3f0, "
            "including a4d3d41a and f33ef6b83, with TensorCircuit-NG e606e50b; "
            "current candidate scoped results and exact sources are recorded "
            "separately in development-plan.md#当前验收; this historical hash "
            "does not identify the current working tree"
        ),
        "verification_notes": (
            "The 2026-11-03 frozen-source CPU/CUDA suites and plugin guide examples "
            "have separate receipts in results/2026-11-03-plugin-closeout/README.md. "
            "Only newly tested bounded contracts receive revised grades; native "
            "batching remains opt-in, capture is deterministic internal-AD only, "
            "and CPU scan widening is an adapter protection, not a core fix. "
            "Capability prose/generated artifacts were updated after measurements "
            "without changing runtime, numerical tests or benchmark code. "
            "Per-method grades preserve historical evidence and scoped revisions "
            "from 316e1fe79 rather than automatically promoting whole profiles. "
            "Current candidate scoped results are recorded separately in "
            "development-plan.md#当前验收, not inferred from historical candidates "
            "or framework-free checks. They do not automatically replace the "
            "accepted fixed historical assessment with a new full baseline. "
            "Historical acceptance and performance "
            "reports retain their original source identities. In the accepted "
            "historical combination, the sole allowed "
            "CUDA xfail is CuPy 13.6.0 negative-stride production, not the Jittor "
            "consumer; CUDA-only CPU skips require separate real-device coverage. "
            "QR factor reuse was withdrawn after inconclusive A/B results; "
            "rank synchronization, native full-rank QR, the previous regularized "
            "backward and its first-order-only guard remain. "
            "These are historical source regressions, not revalidation of a newly built "
            "wheel. The published 0.1.0b1 wheel has separate 786-case acceptance "
            "evidence and does not include the later matmul or AD-wrapper optimizations. "
            "Jittor and TensorCircuit use pinned editable sources; neither "
            "all-API support nor full complex128 acceptance nor PyPI-only "
            "installation is certified. See development-plan.md#当前验收, "
            "releases/0.1.0b1.md and jittor-core-gaps.md for scope and open gaps."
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
        "接口分级沿用 `063531e5`、`316e1fe79` 的历史证据及后续专项验证，不因整套回归通过而自动升级。",
        "2026-11-03 仅按新合同测试更新 cumsum/item、cast、eager 控制流、tree 和有界 Jacobian 的逐项评估，其他条目保留各自证据。固定核心为 clean `fix-flaw@d373fc34b`；插件基于 `ef66b6cb` 加本轮补丁，`backend.py` SHA256 为 `6d27bd994da7fec121683087d793184385e0dbe8150a09cfecf88dd99f2f8a2a`。完整 CPU/CUDA、文档示例及精确来源见 [11-03 报告](results/2026-11-03-plugin-closeout/README.md)。测量后仅更新能力元信息和文档，不改运行时、数值测试或基准代码；这不是新的 wheel/完整 complex128 验收。",
        "已验收的固定历史 P3 组合基于 `6c0b4c26`，包含等 batch matmul、Jittor shape metadata 与 CUDA 限定的有界 tensordot 规划缓存；历史 `backend.py` SHA256 为 `86cef49700c6ec88e8ae0bb62c5261a2894e656f70390ebcc1bd5d1736a2b64d`，不代表当前工作树哈希。该组合的 Jittor 固定 `8657475f510f28a3157d1316b8132b905a081037`，tree `aac8abdcf21fb2ee02d769582a3218d980f7d3f0`，包含 `a4d3d41a` 和 `f33ef6b83`；TensorCircuit-NG 固定 `e606e50b`。",
        "当前候选的精确源码、定向结果、唯一节点集合及是否完成全量验收以 [开发计划](development-plan.md#当前验收) 为准；定向结果不自动替换上述历史 assessment，也不从历史候选或纯工具检查推断新全量基线。历史报告保留原身份，不重新标记为当前源码。上述已验收历史组合唯一允许的 CUDA strict xfail 是 CuPy 13.6.0 负 stride producer，不豁免 Jittor consumer；CPU 的 CUDA 专用 skip 需另有真实设备验证。",
        "QR 因子复用候选未取得稳定 A/B 收益，已撤回。保留秩检测同步、满秩 native QR、原有正则化反向及仅一阶保护；性能边界见 [性能计划](performance.md)。",
        "",
        "上述历史组合的结果属于源码回归，不是新候选或新 wheel 的安装验收。已发布的 [0.1.0b1](releases/0.1.0b1.md) 有独立的 786 项验收证据，且不含后续 matmul 与 AD 包装优化；Jittor 和 TensorCircuit 均使用固定源码 editable 安装。",
        "基础 eager complex64 CPU/CUDA 验收不等于全部 API、任意变换或完整 complex128 支持。complex128 全 profile、退化谱及任意 callback 的高阶 AD 不在已验收范围；待完善能力见 [核心缺口](jittor-core-gaps.md)。",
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
