"""Verify the shipping runtime and documentation; do not relabel candidate tests."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

import run as validation

STATE = Path(__file__).resolve().parent
PLUGIN = validation.PLUGIN
REPORT = PLUGIN / "docs/results/2026-11-03-plugin-performance-review"
PREVIOUS_REPORT = PLUGIN / "docs/results/2026-11-03-plugin-closeout"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    result_path = STATE / "delivery-audit.json"
    expected = json.loads((STATE / "candidate-source.json").read_text())
    profile = json.loads((STATE / "candidate-eigh-profiles-r1/audit.json").read_text())
    current = validation.snapshot()
    issues = []
    if current != profile["source_lock"]["main"] or current["files"] != expected["baseline_files"]:
        issues.append("Shipping runtime/test/tool/core identity differs from accepted main baseline")
    previous = json.loads((PREVIOUS_REPORT / "candidate-source.json").read_text())
    delta = {key: {"measured": previous["files"].get(key), "delivered": current["files"].get(key)}
             for key in sorted(previous["files"].keys() | current["files"].keys())
             if previous["files"].get(key) != current["files"].get(key)}
    if set(delta) - {"tools/backend_capabilities.py"}:
        issues.append("Runtime/test/benchmark changed since full acceptance")
    old_manifest = json.loads((PREVIOUS_REPORT / "artifact-manifest.json").read_text())
    for name, record in old_manifest.items():
        path = PREVIOUS_REPORT / name
        if not path.is_file() or path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            issues.append("Historical archive changed: " + name)
    tracked = subprocess.check_output(["git", "diff", "--name-only", "HEAD"], cwd=PLUGIN, text=True).splitlines()
    untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard"], cwd=PLUGIN, text=True).splitlines()
    pages = sorted({name for name in tracked + untracked if name.endswith(".md")})
    checked = 0
    for name in pages:
        page = PLUGIN / name
        prose = re.sub(r"(?ms)^```[^\n]*\n.*?^```[ \t]*$", "", page.read_text())
        for match in re.finditer(r"\[[^\]\n]*\]\(([^)\n]+)\)", prose):
            target = match.group(1).strip().strip("<>").split(' "')[0]
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            local = (page.parent / unquote(parsed.path)).resolve()
            checked += 1
            # This very receipt is generated after the audit, then archived.
            if local == (REPORT / "delivery-audit.json").resolve():
                continue
            if not local.exists():
                issues.append(name + ": missing relative file " + target)
    check = subprocess.run(["git", "diff", "--check"], cwd=PLUGIN, capture_output=True, text=True)
    if check.returncode:
        issues.append("git diff --check failed: " + check.stdout + check.stderr)
    result = {"accepted": not issues, "issues": issues, "delivered_source": current,
              "previous_full_source_delta": delta,
              "allowed_delta": "Previously reviewed capability assessment prose only; runtime/numerical tests/benchmark unchanged.",
              "historical_manifest_files_verified": len(old_manifest),
              "documentation_pages": pages, "relative_file_links_checked": checked,
              "link_scope": "Relative file existence; this generated receipt is checked after archival. External URLs and section anchors are not checked.",
              "diff_check_exit_code": check.returncode}
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: result[key] for key in ("accepted", "issues", "previous_full_source_delta", "historical_manifest_files_verified", "relative_file_links_checked")}, ensure_ascii=False))
    return int(bool(issues))

if __name__ == "__main__":
    raise SystemExit(main())
