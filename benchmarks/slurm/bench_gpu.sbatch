#!/bin/bash
#SBATCH -J jttc-bench-gpu
#SBATCH -p s1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH -o /home/flowey/Code/jittor-lab/_state/slurm/logs/perf-%j.out
# Official TensorCircuit benchmark grid, Jittor vs PyTorch, on cuda.
# Usage: sbatch benchmarks/slurm/bench_gpu.sbatch <dimension> [rounds]
# Dimensions: smoke circuit1d circuit2d noisy mps vmap.
# RUN_ID (default: today) groups the results of one comparison.
set -uo pipefail
DIMENSION=${1:?dimension}
ROUNDS=${2:-2}
REPO=/home/flowey/Code/jittor-tensorcircuit
OUT=/home/flowey/Code/jittor-lab/_state/perf/${RUN_ID:-$(date +%Y%m%d)}
mkdir -p "$OUT/tmp"
export TMPDIR=$OUT/tmp
echo "host=$(hostname) job=$SLURM_JOB_ID gpus=${CUDA_VISIBLE_DEVICES:-none} cpus=$SLURM_CPUS_PER_TASK dimension=$DIMENSION start=$(date -Is)"
echo "loadavg=$(cat /proc/loadavg)"
nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader
/home/flowey/miniconda3/envs/jittor_tensorcircuit/bin/python "$REPO/benchmarks/grid.py" \
    --device cuda --dimension "$DIMENSION" --rounds "$ROUNDS" --out "$OUT"
code=$?
echo "exit=$code end=$(date -Is) loadavg=$(cat /proc/loadavg)"
exit $code
