"""Run the official-benchmark parameter grid for both backends, one process per run.

Each combination is a set of official ``benchmark_cli`` arguments. For every
round the Jittor and PyTorch runs of a combination execute back to back
(J, P, J, P across rounds), each in its own conda environment and process, via
``run_official.py``. When a backend times out or runs out of memory, larger
sizes of the same series are skipped for that backend.

Usage::

    python benchmarks/grid.py --device cpu --dimension circuit1d --out DIR
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

HERE = Path(__file__).resolve().parent
LAUNCHER = HERE / "run_official.py"
CONDA = Path("/home/flowey/miniconda3/envs")
# JTTC_JITTOR_PYTHON / JTTC_TORCH_PERF_PYTHON select other builds, e.g. a newer
# Jittor; JTTC_JITTOR_HOME_ROOT then keeps that build's JIT caches separate.
PYTHON = {
    "jittor": Path(
        os.environ.get("JTTC_JITTOR_PYTHON", CONDA / "jittor_tensorcircuit/bin/python")
    ),
    "pytorch": Path(
        os.environ.get(
            "JTTC_TORCH_PERF_PYTHON", CONDA / "torch_tensorcircuit_perf/bin/python"
        )
    ),
}
LAB = Path("/home/flowey/Code/jittor-lab")
CUDA_ROOT = Path.home() / ".cache/jittor/jtcuda/cuda12.2_cudnn8_linux"
# Variables that configure only one framework; never leak them to the other.
JITTOR_ONLY = ("JITTOR_HOME", "JT_BUILD_NVCC_PATH", "JT_LOG_SILENT", "CUDA_PATH")
LEGACY = ("nvcc_path", "log_silent", "conv_opt", "JTCUDA_VERSION")
REBUILT = "rerun the same command"

Combo = Dict[str, object]

SIZES = {
    "cpu": {"dense": [10, 14, 18, 22], "noisy": [10, 14], "dm": [6, 8, 10]},
    "cuda": {"dense": [16, 20, 24, 26], "noisy": [14, 18], "dm": [8, 10, 12]},
}


def _combos(dimension: str, device: str) -> Iterator[Tuple[str, Combo]]:
    """Yield (series, official args) in increasing size within each series."""
    sizes = SIZES[device]
    base: Combo = {"nlayer": 3}
    if dimension == "circuit1d":
        for operation, grad in (("state", 0), ("exps", 0), ("exps", 1), ("sample", 0)):
            for n in sizes["dense"]:
                yield f"1d-{operation}-g{grad}", {
                    **base,
                    "n": n,
                    "operation": operation,
                    "use_grad": grad,
                }
    elif dimension == "circuit2d":
        for grad in (0, 1):
            for lx, ly in ((3, 4), (4, 5)):
                yield f"2d-exps-g{grad}", {
                    **base,
                    "n": lx * ly,
                    "lx": lx,
                    "ly": ly,
                    "layout_type": "2d",
                    "operation": "exps",
                    "use_grad": grad,
                }
    elif dimension == "noisy":
        for noise in ("depolarizing", "amplitudedamping"):
            for grad in (0, 1):
                for n in sizes["noisy"]:
                    yield f"circuit-{noise}-g{grad}", {
                        **base,
                        "n": n,
                        "noisy": 1,
                        "noisy_type": noise,
                        "operation": "exps",
                        "use_grad": grad,
                    }
                for n in sizes["dm"]:
                    yield f"dm-{noise}-g{grad}", {
                        **base,
                        "n": n,
                        "circuit_type": "dmcircuit",
                        "noisy": 1,
                        "noisy_type": noise,
                        "operation": "exps",
                        "use_grad": grad,
                    }
    elif dimension == "mps":
        for grad in (0, 1):
            for bond in (16, 64):
                for n in (20, 40):
                    yield f"mps-chi{bond}-g{grad}", {
                        **base,
                        "n": n,
                        "circuit_type": "mpscircuit",
                        "bond_dim": bond,
                        "operation": "exps",
                        "use_grad": grad,
                    }
    elif dimension == "vmap":
        for grad in (0, 1):
            for batch in (16, 256):
                for n in (10, 14):
                    yield f"vmap-b{batch}-g{grad}", {
                        **base,
                        "n": n,
                        "use_vmap": 1,
                        "batch_size": batch,
                        "operation": "exps",
                        "use_grad": grad,
                    }
    elif dimension == "smoke":
        # Smallest point of every dimension: warms the Jittor cache, checks placement.
        for series, combo in _smoke(device):
            yield series, combo
    else:
        raise ValueError(f"unknown dimension {dimension!r}")


def _smoke(device: str) -> Iterator[Tuple[str, Combo]]:
    # No complex128: the official CLI derives the parameter dtype with
    # dtype.replace("complex", "float"), i.e. NumPy longdouble ("float128"),
    # which neither Jittor nor PyTorch converts.
    for dimension in ("circuit1d", "circuit2d", "noisy", "mps", "vmap"):
        seen = set()
        for series, combo in _combos(dimension, device):
            if series not in seen:
                seen.add(series)
                yield series, {**combo, "nitrs": 2}


def _official_args(combo: Combo, backend: str, device: str) -> List[str]:
    options = {"nitrs": 10, "t": 120, **combo}
    args = [
        "-backend",
        backend,
        "-gpu",
        "1" if device == "cuda" else "0",
        "-jit_compile",
        "0",
    ]
    for key, value in options.items():
        args += [f"-{key}", str(value)]
    return args


def _jittor_home(device: str, dimension: str) -> Path:
    """A per-dimension JIT cache, seeded from the smoke run's warm cache.

    Concurrent jobs then never compile into the same cache directory.
    """
    homes = Path(
        os.environ.get("JTTC_JITTOR_HOME_ROOT", LAB / "_state/perf/jittor-home")
    )
    if dimension == "smoke":
        return homes / device
    home = homes / f"{device}-{dimension}"
    if not home.exists() and (homes / device).exists():
        shutil.copytree(homes / device, home, symlinks=True)
    return home


def _environment(backend: str, device: str, cpus: str, home: Path) -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in JITTOR_ONLY + LEGACY}
    env.update(OMP_NUM_THREADS=cpus, MKL_NUM_THREADS=cpus, PYTHONDONTWRITEBYTECODE="1")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if backend == "jittor":
        env["JITTOR_HOME"] = str(home)
        env["JT_LOG_SILENT"] = "1"
        if device == "cuda":
            env["JT_BUILD_NVCC_PATH"] = str(CUDA_ROOT / "bin/nvcc")
            env["CUDA_PATH"] = str(CUDA_ROOT)
            env["LD_LIBRARY_PATH"] = ":".join(
                filter(
                    None, [str(CUDA_ROOT / "lib64"), os.environ.get("LD_LIBRARY_PATH")]
                )
            )
        else:
            env["JT_BUILD_NVCC_PATH"] = ""
    return env


def _key(combo: Combo) -> str:
    return "_".join(f"{k}{v}" for k, v in sorted(combo.items()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--dimension", required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=900, help="seconds per run")
    args = parser.parse_args()

    cpus = os.environ.get("SLURM_CPUS_PER_TASK", "8")
    out = args.out / args.device / args.dimension
    out.mkdir(parents=True, exist_ok=True)
    combos = list(_combos(args.dimension, args.device))
    home = _jittor_home(args.device, args.dimension)
    manifest = (out / "manifest.jsonl").open("a")
    for round_index in range(1, args.rounds + 1):
        failed_series = set()
        for series, combo in combos:
            for backend in ("jittor", "pytorch"):
                stem = out / f"r{round_index}_{backend}_{_key(combo)}"
                entry = {
                    "round": round_index,
                    "backend": backend,
                    "device": args.device,
                    "dimension": args.dimension,
                    "series": series,
                    "combo": combo,
                    "record": f"{stem}.json",
                    "values": f"{stem}.npz",
                }
                if (backend, series) in failed_series:
                    entry["status"] = "skipped"
                else:
                    command = [
                        str(PYTHON[backend]),
                        str(LAUNCHER),
                        "--record",
                        f"{stem}.json",
                        "--values",
                        f"{stem}.npz",
                        "--",
                        *_official_args(combo, backend, args.device),
                    ]
                    started = time.time()
                    try:
                        # Jittor exits once after rebuilding jit_utils for a new
                        # cache directory and asks for the same command again.
                        for _ in range(2):
                            with open(f"{stem}.log", "w") as log:
                                subprocess.run(
                                    command,
                                    env=_environment(backend, args.device, cpus, home),
                                    stdout=log,
                                    stderr=subprocess.STDOUT,
                                    timeout=args.timeout,
                                    cwd=out,
                                )
                            if Path(f"{stem}.json").exists() or REBUILT not in Path(
                                f"{stem}.log"
                            ).read_text(errors="replace"):
                                break
                        entry["status"] = json.load(open(f"{stem}.json"))["status"]
                    except subprocess.TimeoutExpired:
                        entry["status"] = "timeout"
                    except (OSError, ValueError) as error:
                        entry["status"] = f"launcher-error: {error}"
                    entry["wall"] = round(time.time() - started, 2)
                    if entry["status"] in ("timeout", "oom"):
                        failed_series.add((backend, series))
                manifest.write(json.dumps(entry) + "\n")
                manifest.flush()
                print(
                    f"[r{round_index}] {backend:7s} {series:28s} n={combo['n']:<3} {entry['status']} {entry.get('wall', '')}",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
