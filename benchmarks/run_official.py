"""Run TensorCircuit-NG's official ``benchmarks/scripts_v2`` CLI for one backend.

The official CLI is imported and called unchanged. This launcher only fixes
what it cannot do on its own for a Jittor/PyTorch comparison:

1. select Jittor, which needs ``jittor_tensorcircuit.enable()`` first;
2. synchronize the device after every timed call, because the CLI only calls
   JAX's ``block_until_ready`` (Jittor is lazy, CUDA PyTorch is asynchronous);
3. place PyTorch tensors on the GPU for ``-gpu 1``, and check both backends
   really computed there;
4. refuse ``jit_compile``, so PyTorch is measured eagerly like Jittor.

It adds host/GPU/load metadata, peak GPU memory and the duration of every call
to the official record, and saves the last timed output so ``compare.py`` can
cross-check the backends. Per-call durations matter for Jittor, whose warm-up
can last more than the single call the official timing treats as construction.

Usage::

    python benchmarks/run_official.py --record out.json --values out.npz \\
        -- -backend jittor -gpu 1 -n 16 -nlayer 3 -operation exps -jit_compile 0
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional

import numpy as np

DEFAULT_SCRIPTS = "/home/flowey/Code/tensorcircuit-ng/benchmarks/scripts_v2"


def _official_option(argv: List[str], name: str, default: str) -> str:
    return argv[argv.index(name) + 1] if name in argv else default


class GpuMemorySampler:
    """Peak device memory of this process, sampled the same way for both backends."""

    def __init__(self, interval: float = 0.2) -> None:
        self.interval = interval
        self.peak_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        pid = str(os.getpid())
        while not self._stop.is_set():
            try:
                rows = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid,used_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                ).stdout.splitlines()
            except (OSError, subprocess.SubprocessError):
                rows = []
            for row in rows:
                fields = [field.strip() for field in row.split(",")]
                if len(fields) == 2 and fields[0] == pid and fields[1].isdigit():
                    self.peak_mib = max(self.peak_mib, int(fields[1]))
            self._stop.wait(self.interval)

    def __enter__(self) -> "GpuMemorySampler":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join()


class Backend:
    """Backend-specific setup, synchronization, placement checks and host copies."""

    def __init__(self, name: str, gpu: bool) -> None:
        self.name = name
        self.gpu = gpu
        self.checked = False
        if name == "jittor":
            import jittor as jt
            import jittor_tensorcircuit

            jt.flags.use_cuda = int(gpu)
            jittor_tensorcircuit.enable()
            self.module = jt
            self.tensor_type = jt.Var
        elif name == "pytorch":
            import torch

            threads = os.environ.get("SLURM_CPUS_PER_TASK")
            if threads:
                torch.set_num_threads(int(threads))
            if gpu:
                torch.set_default_device("cuda")
            self.module = torch
            self.tensor_type = torch.Tensor
        else:
            raise ValueError("this launcher compares the jittor and pytorch backends")

    def leaves(self, output: Any) -> List[Any]:
        if isinstance(output, (list, tuple)):
            return [leaf for item in output for leaf in self.leaves(item)]
        if isinstance(output, dict):
            return [leaf for item in output.values() for leaf in self.leaves(item)]
        return [output] if isinstance(output, self.tensor_type) else []

    def synchronize(self, output: Any) -> None:
        leaves = self.leaves(output)
        if self.name == "jittor":
            for leaf in leaves:
                leaf.sync()
            self.module.sync_all(True)
        elif self.gpu:
            self.module.cuda.synchronize()
        if not self.checked:
            self.check_placement(leaves)
            self.checked = True

    def check_placement(self, leaves: List[Any]) -> None:
        if not leaves:
            raise RuntimeError("benchmark function returned no tensors")
        if self.name == "jittor":
            locations = {leaf.location() for leaf in leaves}
            expected = "device" if self.gpu else "cpu"
            if locations != {expected}:
                raise RuntimeError(
                    f"Jittor outputs are on {locations}, expected {expected}"
                )
        else:
            devices = {leaf.device.type for leaf in leaves}
            expected = "cuda" if self.gpu else "cpu"
            if devices != {expected}:
                raise RuntimeError(
                    f"PyTorch outputs are on {devices}, expected {expected}"
                )

    def host(self, output: Any) -> List[np.ndarray]:
        if self.name == "jittor":
            return [leaf.numpy() for leaf in self.leaves(output)]
        return [leaf.detach().cpu().numpy() for leaf in self.leaves(output)]

    def extra_meta(self) -> Dict[str, Any]:
        if self.name == "jittor":
            import jittor_tensorcircuit

            return {
                "jittor": self.module.__version__,
                "jittor_file": self.module.__file__,
                "plugin_file": jittor_tensorcircuit.__file__,
            }
        meta: Dict[str, Any] = {"torch": self.module.__version__}
        if self.gpu:
            meta["torch_max_memory_allocated_mib"] = (
                self.module.cuda.max_memory_allocated() / 2**20
            )
        return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--record", required=True, help="output JSON record")
    parser.add_argument(
        "--values", required=True, help="output .npz of the last result"
    )
    parser.add_argument(
        "--scripts", default=DEFAULT_SCRIPTS, help="official scripts_v2 dir"
    )
    parser.add_argument("--seed", type=int, default=0, help="NumPy seed for parameters")
    parser.add_argument(
        "official", nargs=argparse.REMAINDER, help="-- official CLI args"
    )
    args = parser.parse_args()
    official = args.official[1:] if args.official[:1] == ["--"] else args.official

    backend_name = _official_option(official, "-backend", "tensorflow")
    gpu = _official_option(official, "-gpu", "0") == "1"
    if _official_option(official, "-jit_compile", "1") != "0":
        parser.error("pass -jit_compile 0: this comparison measures eager execution")

    record: Dict[str, Any] = {
        "official_args": official,
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "loadavg_start": open("/proc/loadavg").read().split()[:3],
        "seed": args.seed,
    }
    status, values = "ok", []
    try:
        backend = Backend(backend_name, gpu)
        sys.path.insert(0, args.scripts)
        import benchmark_cli

        official_factory = benchmark_cli.benchmark_mega_function
        last: Dict[str, Any] = {}
        call_times: List[float] = []

        def synchronized_factory(**kwargs: Any) -> Callable[..., Any]:
            function = official_factory(**kwargs)

            def timed(params: Any) -> Any:
                started = time.perf_counter()
                output = function(params)
                backend.synchronize(output)
                call_times.append(time.perf_counter() - started)
                last["output"] = output
                return output

            return timed

        benchmark_cli.benchmark_mega_function = synchronized_factory
        sys.argv = [benchmark_cli.__file__, *official]
        (
            n,
            nlayer,
            nitrs,
            time_limit,
            isgpu,
            lx,
            ly,
            path,
            circuit_type,
            layout_type,
            operation,
            noisy,
            noisy_type,
            use_grad,
            use_vmap,
            batch_size,
            _,
            dtype,
            contractor,
            bond_dim,
            jit_compile,
        ) = benchmark_cli.arg()
        np.random.seed(args.seed)
        with GpuMemorySampler() as sampler:
            meta = benchmark_cli.benchmark_cli(
                "jttc",
                n,
                nlayer,
                nitrs,
                time_limit,
                isgpu,
                lx,
                ly,
                circuit_type,
                layout_type,
                operation,
                noisy,
                noisy_type,
                use_grad,
                use_vmap,
                batch_size,
                backend_name,
                dtype,
                contractor,
                bond_dim,
                jit_compile,
                path,
            )
        record["official"] = meta
        record["call_times"] = call_times
        record["peak_gpu_memory_mib"] = sampler.peak_mib if gpu else None
        record.update(backend.extra_meta())
        values = backend.host(last["output"])
    except Exception as error:  # noqa: BLE001 - recorded as an unsupported case
        status = "oom" if "out of memory" in str(error).lower() else "error"
        record["error"] = f"{type(error).__name__}: {error}"[:2000]
        record["traceback"] = traceback.format_exc()[-4000:]
    record["status"] = status
    record["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(args.record, "w") as handle:
        json.dump(record, handle, indent=2, default=str)
    np.savez(args.values, *values)
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
