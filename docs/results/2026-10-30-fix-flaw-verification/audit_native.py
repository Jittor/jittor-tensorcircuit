"""Read every per-case completion and numerical flag, not only exit codes."""
import argparse
import collections
import json
from pathlib import Path


def failures(value, path=''):
    found = []
    if isinstance(value, dict):
        for key, child in value.items():
            subpath = path + '.' + key
            if (key == 'passed' or key.endswith('_passed')) and child is False:
                found.append(subpath)
            found += failures(child, subpath)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found += failures(child, path + '[' + str(index) + ']')
    return found


def audit(path):
    results, completion = [], None
    for line in path.read_text().splitlines():
        item = json.loads(line)
        if 'audit_completed' in item:
            completion = item
            continue
        result = item.get('result') or {}
        issues = failures(result.get('data', {}))
        if item['returncode'] or not item['completion_marker'] or result.get('status') != 'completed':
            issues.append('process_or_operation_failure')
        results.append({'case': item['case'], 'passed': not issues, 'issues': issues,
                        'seconds': item['seconds'], 'result': result})
    groups = collections.defaultdict(lambda: {'passed': 0, 'failed': 0})
    for row in results:
        groups[row['case'].split(':')[0]]['passed' if row['passed'] else 'failed'] += 1
    return {'file': str(path), 'completed': bool(completion and completion['audit_completed']),
            'completion': completion, 'case_count': len(results), 'groups': dict(groups),
            'failed_cases': [{'case': row['case'], 'issues': row['issues']} for row in results if not row['passed']],
            'cases': results}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit(args.input)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}, indent=2))
