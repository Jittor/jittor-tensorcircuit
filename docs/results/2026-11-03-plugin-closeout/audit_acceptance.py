"""Read full-suite receipts/JUnit and audit source, node identity, and old tests."""

import ast
from collections import Counter
import importlib.util
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

STATE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("validation", STATE / "run.py")
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


def functions(source):
    return {node.name for node in ast.walk(ast.parse(source))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")}


def main():
    output = STATE / "acceptance-audit.json"
    assert not output.exists(), output
    current = validation.snapshot()
    result = dict(source=current, suites={}, issues=[])
    node_lists = []
    for label in ("full-cpu-r6", "full-cuda-r3"):
        receipt = json.loads((STATE / (label + ".json")).read_text())
        root = ET.parse(STATE / (label + ".xml")).getroot()
        nodes, exceptional, counts = [], [], Counter()
        for node in root.iter("testcase"):
            name = node.attrib["classname"] + "::" + node.attrib["name"]
            nodes.append(name)
            status = "passed"
            detail = ""
            for tag in ("error", "failure", "skipped"):
                child = node.find(tag)
                if child is not None:
                    status, detail = tag, child.attrib.get("message", "")
                    if tag == "skipped" and child.attrib.get("type") == "pytest.xfail":
                        status = "xfail"
                    break
            counts[status] += 1
            if status != "passed":
                exceptional.append(dict(node=name, status=status, reason=detail))
        node_lists.append(nodes)
        stable = receipt["source_unchanged"] and receipt["after"] == current
        result["suites"][label] = dict(counts=dict(counts), total=len(nodes),
                                      unique=len(set(nodes)), exceptions=exceptional,
                                      receipt_seconds=receipt["seconds"], source_matches_current=stable)
        if receipt["exit_code"] or receipt["timeout"] or not stable or counts["error"] or counts["failure"]:
            result["issues"].append(label + " did not complete with stable source and no failures")
        if len(nodes) != len(set(nodes)):
            result["issues"].append(label + " contains duplicate test nodes")
    result["identical_node_order"] = node_lists[0] == node_lists[1]
    if not result["identical_node_order"]:
        result["issues"].append("CPU/CUDA collected node order differs")
    names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", "HEAD", "tests"],
                                    cwd=validation.PLUGIN, text=True).splitlines()
    deleted = []
    added = []
    for name in names:
        if not name.endswith(".py"):
            continue
        old = subprocess.check_output(["git", "show", "HEAD:" + name], cwd=validation.PLUGIN, text=True)
        path = validation.PLUGIN / name
        before, after = functions(old), functions(path.read_text()) if path.exists() else set()
        deleted.extend(name + "::" + function for function in sorted(before - after))
        added.extend(name + "::" + function for function in sorted(after - before))
    result["baseline_test_function_names_removed_or_renamed"] = deleted
    result["test_functions_added_to_tracked_files"] = added
    result["baseline_test_identity_scope"] = "AST function-name audit; parameter values, assertions and tolerances require diff review; not a substitute for full node results"
    for label in ("docs-cpu-r2", "docs-cuda-r2"):
        receipt = json.loads((STATE / (label + ".json")).read_text())
        stable = receipt["source_unchanged"] and receipt["after"] == current
        result[label] = dict(exit_code=receipt["exit_code"], source_matches_current=stable)
        if receipt["exit_code"] or receipt["timeout"] or not stable:
            result["issues"].append(label + " failed or source drifted")
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return int(bool(result["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
