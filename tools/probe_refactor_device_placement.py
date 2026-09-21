"""Compare explicit native/backend placement before lazy CUDA evaluation."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", choices=("native", "backend"), required=True)
    args = parser.parse_args()

    import jittor as jt
    from jittor_tensorcircuit.backend import JittorBackend

    report = {"path": args.path, "pass": False}
    count = int(jt.get_device_count())
    report["visible_devices"] = count
    if not jt.compiler.has_cuda or count < 2:
        report["skip"] = "Requires a CUDA build with at least two visible GPUs"
        print(json.dumps(report))
        return 77

    backend = JittorBackend()
    with jt.flag_scope(use_cuda=1, device_id=0):
        source = jt.ones((3,), dtype="float32")
        fixed = (
            source.to_device(0)
            if args.path == "native"
            else backend.device_move(source, "gpu:0")
        )
        other = jt.ones((3,), dtype="float32").to_device(1)
        report["returned_source"] = fixed is source
        report["before"] = {
            "fixed_location": fixed.location(),
            "fixed_device": backend.device(fixed),
            "other_device": backend.device(other),
        }
        try:
            result = fixed + other
            result.sync()
        except Exception as error:
            report["error_type"] = type(error).__name__
            report["error"] = str(error)
            report["pass"] = any(
                text in str(error)
                for text in ("same CUDA device", "same backend and device")
            )
        else:
            # Read physical placement before numpy() can fetch the result.
            report["after"] = {
                "fixed_device": backend.device(fixed),
                "other_device": backend.device(other),
                "result_device": backend.device(result),
                "result_location": result.location(),
            }
            report["result"] = result.numpy().tolist()

    print(json.dumps(report))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
