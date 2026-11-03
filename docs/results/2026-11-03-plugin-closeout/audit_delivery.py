"""Audit final documentation links and the metadata-only post-measurement delta."""

import importlib.util
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

STATE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("validation", STATE / "run.py")
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)
REPORT = validation.PLUGIN / "docs/results/2026-11-03-plugin-closeout"


def main():
    measured = json.loads((REPORT / "candidate-source.json").read_text())
    delivered = validation.snapshot()
    changed_sources = {
        name: {"measured": measured["files"].get(name), "delivered": delivered["files"].get(name)}
        for name in sorted(measured["files"].keys() | delivered["files"].keys())
        if measured["files"].get(name) != delivered["files"].get(name)
    }
    issues = []
    if set(changed_sources) - {"tools/backend_capabilities.py"}:
        issues.append("Runtime/test/benchmark source changed after formal acceptance")
    for key in measured.keys() - {"files"}:
        if measured[key] != delivered.get(key):
            issues.append("Source identity changed: " + key)
    tracked = subprocess.check_output(
        ["git", "diff", "--name-only", "HEAD"], cwd=validation.PLUGIN, text=True
    ).splitlines()
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=validation.PLUGIN, text=True
    ).splitlines()
    pages = sorted({name for name in tracked + untracked if name.endswith(".md")})
    checked = 0
    for name in pages:
        page = validation.PLUGIN / name
        if not page.is_file():
            continue
        prose = re.sub(r"(?ms)^```[^\n]*\n.*?^```[ \t]*$", "", page.read_text())
        for match in re.finditer(r"\[[^\]\n]*\]\(([^)\n]+)\)", prose):
            target = match.group(1).strip().strip("<>")
            if " \"" in target:
                target = target.split(" \"", 1)[0]
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            local = page.parent / unquote(parsed.path)
            checked += 1
            if not local.exists():
                issues.append(name + ": missing relative link " + target)
    diff_check = subprocess.run(
        ["git", "diff", "--check"], cwd=validation.PLUGIN,
        capture_output=True, text=True, check=False,
    )
    if diff_check.returncode:
        issues.append("Final documentation/source diff check failed")
    result = {
        "measured_source": measured,
        "delivered_source": delivered,
        "post_measurement_source_delta": changed_sources,
        "allowed_delta": "Capability assessment prose only; inspect its diff and rerun capability-specific tests. Runtime, numerical tests and benchmark code must remain identical.",
        "documentation_pages": pages,
        "relative_file_links_checked": checked,
        "diff_check": {"exit_code": diff_check.returncode,
                       "stdout": diff_check.stdout, "stderr": diff_check.stderr},
        "link_scope": "Relative file existence in changed Markdown pages; external URLs and section-anchor resolution are not checked.",
        "issues": issues,
    }
    (STATE / "delivery-audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: result[key] for key in ("post_measurement_source_delta", "relative_file_links_checked", "issues")}, indent=2))
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
