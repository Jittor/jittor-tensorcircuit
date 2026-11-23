"""Generate a source-derived TensorCircuit backend capability matrix."""

from __future__ import annotations

import argparse
import ast
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Mapping, Tuple

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "src/jittor_tensorcircuit/backend.py"
UPSTREAM_SOURCES = {
    "tensornetwork_abstract": (
        "tensornetwork-ng",
        "tensornetwork/backends/abstract_backend.py",
    ),
    "tensornetwork_pytorch": (
        "tensornetwork-ng",
        "tensornetwork/backends/pytorch/pytorch_backend.py",
    ),
    "tensorcircuit_extended": (
        "tensorcircuit-ng",
        "tensorcircuit/backends/abstract_backend.py",
    ),
    "tensorcircuit_pytorch": (
        "tensorcircuit-ng",
        "tensorcircuit/backends/pytorch_backend.py",
    ),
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


def _package_source(distribution_name: str, relative: str) -> Path:
    dist = importlib.metadata.distribution(distribution_name)
    path = Path(dist.locate_file(relative))
    if path.is_file():
        return path

    # Editable installs may only expose dist-info in site-packages. Look up the
    # package through Python's import machinery without importing the backend.
    package, rest = relative.split("/", 1)
    spec = importlib.util.find_spec(package)
    if spec is not None and spec.origin is not None:
        path = Path(spec.origin).parent / rest
        if path.is_file():
            return path
    raise FileNotFoundError(f"{distribution_name} does not provide {relative}")


def _source_tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _find_class(tree: ast.Module, class_name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return node
    raise ValueError(f"Missing class {class_name}")


def _class_node(path: Path, class_name: str) -> ast.ClassDef:
    return _find_class(_source_tree(path), class_name)


def _jittor_classes() -> Dict[Path, ast.ClassDef]:
    tree = _source_tree(BACKEND)
    backend = _find_class(tree, "JittorBackend")
    local_imports = {
        alias.asname or alias.name: (node.module, alias.name)
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module
        for alias in node.names
    }
    classes = {BACKEND: backend}
    for base in backend.bases:
        if isinstance(base, ast.Name) and base.id in local_imports:
            module, name = local_imports[base.id]
            path = BACKEND.parent.joinpath(*module.split(".")).with_suffix(".py")
            classes[path] = _class_node(path, name)
    return classes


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
        (ROOT / "tools/capabilities/overrides.toml").read_text(encoding="utf-8")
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


def build_matrix() -> Dict[str, Any]:
    sources = {
        name: _package_source(distribution_name, relative)
        for name, (distribution_name, relative) in UPSTREAM_SOURCES.items()
    }
    tn_base = _methods(
        _class_node(sources["tensornetwork_abstract"], "AbstractBackend")
    )
    tn_torch = _methods(_class_node(sources["tensornetwork_pytorch"], "PyTorchBackend"))
    extended_node = _class_node(sources["tensorcircuit_extended"], "ExtendedBackend")
    extended = _methods(extended_node)
    extended_aliases = _aliases(extended_node)
    torch_node = _class_node(sources["tensorcircuit_pytorch"], "PyTorchBackend")
    torch_direct = _methods(torch_node)
    torch_aliases = _aliases(torch_node)
    torch_patches = _patched_methods(sources["tensorcircuit_pytorch"], "PyTorchBackend")
    jittor_classes = _jittor_classes()
    jittor_direct: Dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    jittor_aliases: Dict[str, str] = {}
    for node in jittor_classes.values():
        for name, method in _methods(node).items():
            if name not in jittor_aliases:
                jittor_direct.setdefault(name, method)
        for alias, target in _aliases(node).items():
            if alias not in jittor_direct:
                jittor_aliases.setdefault(alias, target)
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
            "Historical P3 assessments and scoped updates through the November "
            "2026 plugin closeout. Exact measured revisions and validation scope "
            "are recorded in the P3 archive."
        ),
        "verification_notes": (
            "Implementation and signatures are derived from the current sources. "
            "Per-method assessments retain the scope of their original tests. "
            "Historical acceptance and GPU measurements are documented in the "
            "P3 archive and the performance report."
        ),
        "profiles": list(PROFILES),
        "profile_constraints": {
            profile: (
                "Scoped historical evidence only. Full complex128 acceptance, "
                "degenerate spectra and arbitrary callback differentiation "
                "remain outside the verified profile."
            )
            for profile in PROFILES
            if "complex128" in profile
        },
        "status_definitions": STATUS_DEFINITIONS,
        "sources": {
            **{
                name: f"{distribution_name}/{relative}"
                for name, (distribution_name, relative) in UPSTREAM_SOURCES.items()
            },
            **{
                f"jittor_{path.stem.lstrip('_')}": (
                    f"jittor-tensorcircuit/{path.relative_to(ROOT).as_posix()}"
                )
                for path in jittor_classes
            },
        },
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
        "`python tools/backend_capabilities.py generate` 根据后端源码和逐项测试记录生成此表。",
        "表中的实现方式来自源码，CPU complex64 列记录已有测试或审查的结果。",
        "",
        "[机器可读矩阵](backend-capabilities.json)包含 CUDA、complex128、逐项测试和历史基线。"
        "历史记录中的报告路径相对于 [P3 文档归档]"
        "(https://github.com/Jittor/jittor-tensorcircuit/tree/54ad153deed19491e25cf19d444191d289974b6c/docs)。",
        "",
        f"- 后端接口共 {summary['contract_methods']} 个方法。",
        f"- 其中 {summary['pytorch_parity_gaps']} 个方法由 PyTorch 实现，Jittor 仍使用抽象接口。",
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
    try:
        matrix = build_matrix()
    except (
        importlib.metadata.PackageNotFoundError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        parser.exit(1, f"{exc}\nSee the README for the pinned development install.\n")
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
