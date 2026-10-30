"""Diagnostic wrapper: preserve worker math, stream lifecycle/phase evidence.

Not a formal latency comparison. Run in the same isolated GPU environment as
tools/performance/worker.py. Optional collection is timed, not hidden warmup.
"""
import argparse
import cProfile
import gc
import importlib.util
import json
from pathlib import Path
import pstats
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=Path, required=True)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--collect', action='store_true')
    parser.add_argument('--no-auto-flush', action='store_true')
    parser.add_argument('--profile-call', type=int, default=34)
    args = parser.parse_args()
    events = args.output.with_suffix('.events.jsonl').open('x')
    started = time.monotonic()

    def emit(kind, **fields):
        row = dict(event=kind, elapsed_s=time.monotonic()-started,
                   wall_time_ns=time.time_ns(), **fields)
        events.write(json.dumps(row, allow_nan=False)+'\n')
        events.flush()

    spec = importlib.util.spec_from_file_location('diagnostic_worker', args.worker)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    original_measure = worker.measure

    def measure(call, synchronize, *positional, **keywords):
        import jittor as jt
        if args.no_auto_flush:
            jt.flags.auto_flush_ops = 0
        def counts():
            return dict(live_ops=jt.number_of_lived_ops(),
                        live_vars=jt.number_of_lived_vars(),
                        hold_vars=jt.number_of_hold_vars(),
                        exec_called=jt.flags.exec_called,
                        gc_count=gc.get_count(), gc_stats=gc.get_stats())
        emit('measure_start', counts=counts(), flags={k: getattr(jt.flags,k) for k in
             ['auto_flush_ops','auto_flush_bytes','async_execution','lazy_execution',
              'use_parallel_op_compiler']}, cache=jt.compiler.cache_path,
             collect=args.collect, no_auto_flush=args.no_auto_flush)
        index = 0
        def traced_call():
            nonlocal index
            index += 1
            emit('before_call', call=index, counts=counts())
            if args.collect:
                t0 = time.perf_counter()
                collected = gc.collect()
                emit('collected', call=index, seconds=time.perf_counter()-t0,
                     objects=collected, counts=counts())
            prof = cProfile.Profile() if index == args.profile_call else None
            t0 = time.perf_counter()
            if prof:
                prof.enable()
            result = call()
            if prof:
                prof.disable()
            elapsed = time.perf_counter()-t0
            emit('after_call', call=index, seconds=elapsed, counts=counts())
            if prof:
                prof.dump_stats(str(args.output)+'.prof')
                with Path(str(args.output)+'.profile.txt').open('x') as stream:
                    pstats.Stats(prof, stream=stream).sort_stats('cumulative').print_stats(60)
            return result
        def traced_sync(result):
            t0 = time.perf_counter()
            synchronize(result)
            emit('after_sync', call=index, seconds=time.perf_counter()-t0, counts=counts())
        result = original_measure(traced_call, traced_sync, *positional, **keywords)
        emit('measure_end', counts=counts())
        t0 = time.perf_counter()
        collected = gc.collect()
        emit('final_collect', seconds=time.perf_counter()-t0, objects=collected, counts=counts())
        for sweep in range(64):
            t0 = time.perf_counter()
            collected = gc.collect()
            emit('extra_collect', sweep=sweep+1, seconds=time.perf_counter()-t0,
                 objects=collected, counts=counts())
            if collected == 0:
                break
        return result

    worker.measure = measure
    sys.argv = [str(args.worker), str(args.request), 'jittor',
                'mps_value_and_grad', str(args.output)]
    emit('worker_start')
    worker.main()
    emit('worker_complete')
    events.close()


if __name__ == '__main__':
    main()
