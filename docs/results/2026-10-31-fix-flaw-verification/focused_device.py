"""Five targeted cases from the isolated GPU observation matrix."""
import argparse
from pathlib import Path
import pow_device_probe as probe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['jittor', 'torch'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=600)
    args = parser.parse_args()
    names = {
        'pow/cuda1-to-current0/complex64/int0',
        'pow/cuda0-to-current1/complex128/complex1',
        *('zero/cuda0/int64/' + op + '/tensor' for op in ['floor_divide', 'mod', 'fmod']),
    }
    selected = [case for case in probe.cases() if case['name'] in names]
    assert {case['name'] for case in selected} == names
    return probe.coordinate(args, selected)


if __name__ == '__main__':
    raise SystemExit(main())
