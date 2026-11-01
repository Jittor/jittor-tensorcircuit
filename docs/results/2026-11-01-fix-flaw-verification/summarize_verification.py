"""Audit nine archived pytest jobs using only the Python standard library.

This does not run pytest or import a framework. Per-job results are retained;
their counts are deliberately not added into a full-profile/beta pass count.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET


CORE = "d373fc34b4a1ad692d43ef104a4ebd9a501279f7"
TREE = "c2cc198c6518a5f8eff451b7b96bca3d009f6010"
BACKEND = "09cf208cd37782364104283c4537dd288c1011e3a4a0deb6345e845ddcea8571"
BACKEND_PATH = "src/jittor_tensorcircuit/backend.py"
SCOPES = {
    "upstream-boundaries-cuda": "Six capture boundary nodes plus one two-GPU gradient-placement node; pytest nodes are not the number of internal subcontrols. Not generic externally differentiable capture or arbitrary multi-GPU interoperability.",
    "plugin-linalg-cuda": "Selected native-linalg AD, complex-SVD joint AD and eight-qubit MPS/QR plugin regressions on CUDA; not the complete plugin suite or arbitrary near-degenerate accuracy.",
    "upstream-spectral-cuda": "CUDA-parameter nodes of upstream repeated/zero-spectrum tests; not every near-gap input or a replacement for the independent spectral analytic audit.",
    "upstream-solve-cuda": "Four selected upstream native CUDA solve/batch/error nodes, including their internal cases; no performance or complete linalg claim.",
    "upstream-hvp-cuda": "Selected CUDA solve/eigh/SVD first/second-order nodes; 38 deselected nodes are not tested by this job.",
    "upstream-sgd-cuda": "Two independent-oracle first-touch/momentum-pause checkpoint nodes under the CUDA profile; not all optimizer, fused-dispatch or checkpoint combinations.",
    "plugin-device-sampling-cuda": "Plugin DLPack-layout/ownership plus n=2/3/5 Bell MPS repeated measure/sample targets; combined count is not a DLPack-only count. The known CuPy negative-stride producer strict xfail remains a non-pass.",
    "plugin-linalg-cpu": "The selected plugin native-linalg AD, complex-SVD joint AD and MPS/QR regressions under a separate CPU profile; not a complete CPU suite.",
    "upstream-spectral-cpu": "CPU spectral nodes pass; CUDA-parameter nodes selected by the directory CPU marker skip in the CPU build. These skips are not CUDA passes; matching CUDA nodes are separately audited.",
}
OUTCOMES = ("passed", "skipped", "xfailed", "xpassed", "failed", "error")
LOG_OUTCOME = {
    "PASSED": "passed",
    "SKIPPED": "skipped",
    "XFAIL": "xfailed",
    "XPASS": "xpassed",
    "FAILED": "failed",
    "ERROR": "error",
}
NODE_LINE = re.compile(
    r"^(?P<node>\S+\.py::.*?)\s+(?P<status>PASSED|SKIPPED|XFAIL|XPASS|FAILED|ERROR)\b"
)
FOOTER = re.compile(r"^=+\s*(?P<body>.*?)\s+in\s+(?P<seconds>[0-9.]+)s.*=+$")
ERROR_OUTPUT = re.compile(
    r"Traceback|Fatal Python error|Segmentation fault|INTERNALERROR|"
    r"(?:^|\s)(?:FAILED|ERROR|XPASS)(?:\s|$)|CUDA error|device-side assert|"
    r"terminate called|Compilation failed|error:|Check failed|timed out",
    re.IGNORECASE,
)
XFAIL_NODE = "tests/test_dlpack_layouts.py::test_producer_dlpack_exports_signed_negative_strides"
XFAIL_REASON = "CuPy 13.6.0 exports negative strides using unsigned division"
SKIP_REASON = "CUDA is unavailable in this build"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def check(issues, condition, message):
    if not condition:
        issues.append(message)


def counts(values):
    counter = Counter(values)
    return {key: counter[key] for key in OUTCOMES}


def xml_key(nodeid):
    parts = nodeid.split("::")
    module = parts[0][:-3].replace("/", ".")
    return (".".join([module] + parts[1:-1]), parts[-1])


def xml_outcome(testcase):
    if testcase.find("error") is not None:
        return "error"
    if testcase.find("failure") is not None:
        return "failed"
    skipped = testcase.find("skipped")
    if skipped is not None:
        # JUnit counts pytest xfail as skipped; retain the actual contract.
        return "xfailed" if skipped.get("type") == "pytest.xfail" else "skipped"
    return "passed"


def parse_log(text):
    lines = text.splitlines()
    nodes = []
    for number, line in enumerate(lines, 1):
        match = NODE_LINE.match(line)
        if match:
            nodes.append(
                {
                    "nodeid": match["node"],
                    "outcome": LOG_OUTCOME[match["status"]],
                    "log_line": number,
                }
            )
    footers = [match for line in lines if (match := FOOTER.match(line))]
    if not footers:
        raise ValueError("missing pytest final summary")
    footer = footers[-1]
    summary = counts(())
    summary.update(deselected=0, warnings=0)
    for amount, status in re.findall(
        r"(\d+)\s+(passed|skipped|xfailed|xpassed|failed|errors?|deselected|warnings?)\b",
        footer["body"],
    ):
        key = {"errors": "error", "warning": "warnings"}.get(status, status)
        summary[key] = int(amount)
    selected = []
    for line in lines:
        match = re.search(
            r"collected (\d+) items?(?: / (\d+) deselected / (\d+) selected)?", line
        )
        if match:
            selected.append(
                {
                    "collected": int(match[1]),
                    "deselected": int(match[2] or 0),
                    "selected": int(match[3] or match[1]),
                }
            )
    session = re.findall(r"JITTOR-SESSION-COMPLETE collected=(\d+) executed=(\d+)", text)
    return {
        "nodes": nodes,
        "summary": summary,
        "summary_text": footer[0],
        "seconds": float(footer["seconds"]),
        "collection": selected,
        "session_complete": [
            {"collected": int(a), "executed": int(b)} for a, b in session
        ],
        "rootdirs": [line[len("rootdir: ") :] for line in lines if line.startswith("rootdir: ")],
        "error_output_matches": [
            {"line": number, "text": line}
            for number, line in enumerate(lines, 1)
            if ERROR_OUTPUT.search(line)
        ],
    }


def audit_job(directory, label):
    paths = {suffix: directory / f"{label}.{suffix}" for suffix in ("log", "xml", "done.json")}
    receipt = read_json(paths["done.json"])
    issues = []
    device = label.rsplit("-", 1)[1]
    before, after = receipt.get("before", {}), receipt.get("after", {})
    check(issues, receipt.get("label") == label, "receipt label mismatch")
    check(issues, receipt.get("exit_code") == 0, "nonzero launcher exit")
    check(issues, receipt.get("timeout") is False, "launcher timeout or missing flag")
    check(issues, receipt.get("source_unchanged") is True, "source_unchanged not true")
    check(issues, before == after, "source snapshots changed")
    for phase, snapshot in (("before", before), ("after", after)):
        check(issues, snapshot.get("core_head") == CORE, f"{phase}: wrong core SHA")
        check(issues, snapshot.get("core_tree") == TREE, f"{phase}: wrong core tree")
        check(issues, snapshot.get("core_status") == "", f"{phase}: dirty core")
        check(issues, snapshot.get("runtime_hashes", {}).get(BACKEND_PATH) == BACKEND, f"{phase}: wrong backend SHA")
        if device == "cuda":
            check(issues, receipt.get(f"hardware_{phase}", {}).get("boundary_valid") is True, f"{phase}: hardware boundary invalid")
        else:
            # run.py:55,75 deliberately does not sample GPU hardware for CPU jobs.
            check(issues, receipt.get(f"hardware_{phase}") == {}, f"{phase}: unexpected CPU hardware receipt")
    command = receipt.get("command", [])
    check(issues, "pytest" in command and "--junitxml" in command, "not recorded pytest/JUnit command")
    if "--junitxml" in command:
        check(issues, Path(command[command.index("--junitxml") + 1]).name == paths["xml"].name, "receipt XML target mismatch")
    environment = receipt.get("environment", {})
    check(issues, environment.get("JT_BACKEND") == device, "profile backend mismatch")
    check(issues, environment.get("JT_USE_CUDA") == str(int(device == "cuda")), "profile CUDA flag mismatch")
    if device == "cpu":
        check(issues, environment.get("CUDA_VISIBLE_DEVICES") == "", "CPU job exposes CUDA devices")
    pythonpath = environment.get("PYTHONPATH", "")
    check(issues, pythonpath.endswith("/worktrees/fix-flaw-20261101/python"), "unexpected recorded core PYTHONPATH")

    log = parse_log(paths["log"].read_text(errors="strict"))
    root = ET.parse(paths["xml"]).getroot()
    suites = list(root.iter("testsuite"))
    testcases = list(root.iter("testcase"))
    check(issues, len(suites) == 1, "expected one pytest XML suite")
    key_to_logs = {}
    for node in log["nodes"]:
        key_to_logs.setdefault(xml_key(node["nodeid"]), []).append(node)
    check(issues, all(len(rows) == 1 for rows in key_to_logs.values()), "duplicate log node")
    check(issues, len(log["nodes"]) == len(testcases), "log/XML node count differs")
    nodes = []
    keys = []
    for case in testcases:
        key = (case.get("classname"), case.get("name"))
        keys.append(key)
        matches = key_to_logs.get(key, [])
        outcome = xml_outcome(case)
        details = [
            {"tag": child.tag, "attributes": child.attrib, "text": child.text}
            for child in case
            if child.tag in ("error", "failure", "skipped")
        ]
        check(issues, len(matches) == 1, f"missing/duplicate verbose log node: {key}")
        nodeid = matches[0]["nodeid"] if matches else None
        check(issues, bool(matches) and matches[0]["outcome"] == outcome, f"log/XML outcome mismatch: {key}")
        if outcome == "xfailed":
            check(issues, label == "plugin-device-sampling-cuda" and nodeid == XFAIL_NODE and details[0]["attributes"].get("message") == XFAIL_REASON, f"unapproved xfail: {nodeid}")
        elif outcome == "skipped":
            check(issues, label == "upstream-spectral-cpu" and re.search(r"\[cuda(?:-|\])", nodeid or "") is not None and details[0]["attributes"].get("type") == "pytest.skip" and details[0]["attributes"].get("message") == SKIP_REASON, f"unapproved skip: {nodeid}")
        else:
            check(issues, outcome == "passed", f"failed/error test: {nodeid}")
        nodes.append(
            {
                "nodeid": nodeid,
                "xml_classname": key[0],
                "xml_name": key[1],
                "outcome": outcome,
                "seconds_xml": float(case.get("time", "0")),
                "log_line": matches[0]["log_line"] if matches else None,
                "details": details,
            }
        )
    check(issues, len(set(keys)) == len(keys), "duplicate XML test identity")
    check(issues, set(keys) == set(key_to_logs), "log/XML node sets differ")
    observed = counts(node["outcome"] for node in nodes)
    check(issues, observed == {key: log["summary"][key] for key in OUTCOMES}, "footer counts disagree with nodes")
    if len(suites) == 1:
        suite = suites[0]
        expected = {"tests": len(nodes), "failures": observed["failed"], "errors": observed["error"], "skipped": observed["skipped"] + observed["xfailed"]}
        for key, value in expected.items():
            check(issues, int(suite.get(key, "-1")) == value, f"XML suite {key} inconsistent")
    check(issues, len(log["collection"]) == 1, "missing/duplicate collection summary")
    if len(log["collection"]) == 1:
        collection = log["collection"][0]
        check(issues, collection["selected"] == len(nodes), "selected/node count differs")
        check(issues, collection["collected"] == len(nodes) + collection["deselected"], "collection accounting mismatch")
        check(issues, collection["deselected"] == log["summary"]["deselected"], "deselected/footer mismatch")
    if label.startswith("upstream-"):
        check(issues, log["session_complete"] == [{"collected": len(nodes), "executed": len(nodes)}], "upstream session-complete ledger missing/inconsistent")
    check(issues, log["rootdirs"] == [receipt.get("cwd")], "pytest rootdir/receipt cwd mismatch")
    check(issues, not log["error_output_matches"], "unexpected error output signatures")
    return {
        "label": label,
        "scope": SCOPES[label],
        "audit_pass": not issues,
        "issues": issues,
        "artifacts": {key: {"file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size} for key, path in paths.items()},
        "counts": observed,
        "deselected": log["summary"]["deselected"],
        "warnings": log["summary"]["warnings"],
        "seconds_pytest": log["seconds"],
        "seconds_launcher": receipt.get("seconds"),
        "exit_code": receipt.get("exit_code"),
        "timeout": receipt.get("timeout"),
        "source_unchanged": receipt.get("source_unchanged"),
        "source_before": before,
        "source_after": after,
        "hardware_before": receipt.get("hardware_before"),
        "hardware_after": receipt.get("hardware_after"),
        "hardware_boundary_scope": "CUDA boundaries checked" if device == "cuda" else "GPU sampling not applicable: CPU profile, hidden CUDA devices and empty hardware receipts by launcher policy; not a GPU-boundary pass",
        "command": command,
        "cwd": receipt.get("cwd"),
        "environment": environment,
        "collection": log["collection"],
        "session_complete": log["session_complete"],
        "summary_text": log["summary_text"],
        "xml_suites": [suite.attrib for suite in suites],
        "error_output_matches": log["error_output_matches"],
        "nodes": nodes,
    }


def summarize(directory):
    jobs = {label: audit_job(directory, label) for label in SCOPES}
    issues = []
    check(issues, all(job["audit_pass"] for job in jobs.values()), "one or more job audits failed")
    first_source = next(iter(jobs.values()))["source_before"]
    check(issues, all(job["source_before"] == first_source for job in jobs.values()), "source snapshots differ between jobs")
    cpu = jobs["upstream-spectral-cpu"]["nodes"]
    gpu = jobs["upstream-spectral-cuda"]["nodes"]
    skipped = {node["nodeid"] for node in cpu if node["outcome"] == "skipped"}
    gpu_pass = {node["nodeid"] for node in gpu if node["outcome"] == "passed"}
    check(issues, len(skipped) == 55 and skipped == gpu_pass, "CPU-skipped CUDA nodes lack exact separate CUDA coverage")
    check(issues, all(re.search(r"\[cpu(?:-|\])", node["nodeid"] or "") is not None for node in cpu if node["outcome"] == "passed"), "CPU spectral pass has a non-CPU parameter")
    sequences = {}
    for filename in ("critical-sequence.json", "validation-sequence.json"):
        path = directory / filename
        data = read_json(path)
        sequences[filename] = {"file": filename, "sha256": sha256(path), "complete": data.get("complete")}
        check(issues, data.get("complete") is True, f"{filename}: incomplete")
        if filename.startswith("validation"):
            steps = data.get("steps", [])
            check(issues, {row["label"] for row in steps} == set(SCOPES) - {"upstream-boundaries-cuda"}, "validation sequence labels differ")
            check(issues, all(row.get("exit_code") == 0 for row in steps), "validation sequence failed launcher")
        else:
            steps = [row for row in data.get("jobs", []) if row.get("label") == "upstream-boundaries-cuda"]
            check(issues, len(steps) == 1 and steps[0].get("launcher_status") == 0, "critical boundary job missing/failed")
    return {
        "schema_version": 1,
        "generator": {"file": Path(__file__).name, "sha256": sha256(Path(__file__)), "python": sys.version},
        "expected_sources": {"core_head": CORE, "core_tree": TREE, "backend_sha256": BACKEND},
        "audit_pass": not issues,
        "issues": issues,
        "groups_expected": len(SCOPES),
        "groups_audited": len(jobs),
        "sequences": sequences,
        "jobs": jobs,
        "cpu_spectral_skip_audit": {
            "cpu_skipped_count": len(skipped),
            "separate_cuda_pass_count": len(gpu_pass),
            "exact_node_sets_equal": skipped == gpu_pass,
            "explanation": "tests/_helpers/pytest_policy.py:170-195 defaults this directory to the cpu marker and :467-468 attaches it to every item before selection. Thus -k cpu selects both device parameters; tests/linalg/test_spectral_degenerate_gradients.py:30-39 skips CUDA parameters in the CPU build. The 55 skipped node IDs exactly match the separately passed CUDA node IDs; skips are not relabeled as passes.",
        },
        "log_error_scan": {"pattern": ERROR_OUTPUT.pattern, "flags": "IGNORECASE", "policy": "Every matching line is retained and fails this audit; none are suppressed as expected output. XML, verbose nodes, terminal footer, session ledger and exit/source receipts are checked independently."},
        "scope": "Nine targeted pytest jobs only. There is intentionally no summed test pass total and no full beta, complete CPU/CUDA suite, performance or wheel acceptance claim. Independent interop/spectral probes and performance jobs are outside this pytest summary.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = summarize(args.state.resolve())
    except (OSError, ValueError, KeyError, TypeError, ET.ParseError) as error:
        print(f"Not summarized: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"audit_pass": result["audit_pass"], "issues": result["issues"], "jobs": {name: {"audit_pass": row["audit_pass"], "counts": row["counts"], "issues": row["issues"]} for name, row in result["jobs"].items()}}, indent=2))
    return 0 if result["audit_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
