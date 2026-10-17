# Jittor 与 PyTorch 后端性能对比

日期：2026-10-15。测试内容来自 TensorCircuit-NG 官方的 `benchmarks/scripts_v2`；在 Slurm 计算节点上，对 TensorCircuit 的 Jittor 后端（本插件）和 PyTorch 后端分别测量 CPU 与单卡 GPU 上的 eager 执行性能。

## 环境

| 项目 | Jittor 侧 | PyTorch 侧 |
| --- | --- | --- |
| conda 环境 | `jittor_tensorcircuit` | `torch_tensorcircuit_perf` |
| 框架 | Jittor 2.0.0（`Jittor/jittor` 的 `2.0-refactor@659e6a47`），CUDA 12.2 toolkit | PyTorch 2.5.1+cu121 |
| TensorCircuit-NG | 本地源码 1.10.0（`bc71d663`），两边相同 | 同左 |
| 其他 | NumPy 1.26.4、SciPy 1.17.1、TensorNetwork-NG 0.5.1，两边相同 | 同左 |

- **硬件**：节点 cscg-qh04/06/08/10/11（CPU）与 cscg-qh17（GPU）；GPU 为 RTX 4090，驱动 580.178.04。
- **CPU 作业**：16 核；GPU 作业：8 核 + 1 块 GPU；两者都申请 120 GiB 内存（集群限制每块 GPU 最多配 120 GiB）。
- **CPU 节点独占**：每个 CPU 维度单独占用一个空闲节点，作业开始时 load average 低于 2.3。
- **GPU 节点共享**：5 个 GPU 作业同在 qh17 上运行，各占一块卡，但共享节点的 CPU。因此 GPU 一侧的构造时间（含 Jittor 的 CUDA 编译）偏保守，迭代时间受的影响很小。
- **线程数**：两个后端的 `OMP_NUM_THREADS`、`MKL_NUM_THREADS` 都等于分配到的核数，PyTorch 另外调用 `torch.set_num_threads`。

## 方法

**测试内容**：完全沿用官方 `benchmark_core.benchmark_mega_function` 和 `benchmark_cli`，不修改 TensorCircuit 仓库。参数网格见 `benchmarks/grid.py`：
- 线路类型 circuit / dmcircuit / mpscircuit，拓扑 1d / 2d；
- 操作 state / exps / sample，是否带噪声，`use_grad`、`use_vmap`；
- nlayer = 3，`-nitrs 10 -t 120`，complex64。

**启动器**：`benchmarks/run_official.py` 只处理官方 CLI 不能直接用于这次对比的 4 处：
1. 调用 `jittor_tensorcircuit.enable()`，否则选不到 Jittor；
2. 每次调用后做设备同步。官方计时只对 JAX 调用 `block_until_ready`，否则 Jittor 只测到建图，PyTorch CUDA 只测到异步提交；
3. GPU 时，PyTorch 用 `torch.set_default_device("cuda")`，Jittor 用 `use_cuda=1`，并在第一次调用时断言输出确实在 GPU 上；
4. 固定 `-jit_compile 0`，只比较 eager。

另外：
- 在 n = 12 上核对过：启动器的输出与直接调用官方函数逐位相同。
- 参数用 NumPy 种子 0 生成，两边相同。

**进程与轮次**：每个组合的每个后端都是独立进程。按 Jittor、PyTorch、Jittor、PyTorch 跑两轮，取两轮的中位数；Jittor 使用持久的编译缓存（预热作业已编译过最小规模）。

**三个时间指标**：
- **构造**：官方 Construction time，即进程内第一次调用（Jittor 还包括 kernel 编译或从缓存加载）。
- **官方迭代**：官方 Iteration time，即之后各次调用的平均。
- **稳态**：启动器记录的、第一次之后各次调用耗时的中位数。

之所以增加稳态指标，是因为 Jittor 的预热不止一次调用：
- 在空闲节点、热缓存下，第二次调用仍比稳态慢约 2.5 倍。期间没有产生新的 JIT 文件，原因尚未确认；
- 带噪声的线路按随机轨迹选择不同的 Kraus 分支，每次调用的耗时波动约 2 倍；
- 在共享节点上，个别调用的尖峰更大。

这些开销会被摊进官方的平均值。例如 GPU 上 `mps-chi16` 不算梯度、n = 40：官方迭代比值是 13.9，稳态比值只有 2.1。所以两个指标都列出，下文的结论以稳态为主。

**正确性**：
- 每个组合把最后一次的输出保存下来，比较两个后端（complex64 允许误差 1e-4）。所有能够比较数值的组合都一致。
- `sample` 和带噪声的组合含随机性，只比较形状。带噪声的组合之所以不比数值，是因为官方每次调用都会重新抽取噪声状态，两个后端的调用次数可能不同。

**未覆盖**：
- **complex128**：官方 CLI 用 `dtype.replace("complex", "float")` 推导参数 dtype，complex128 会得到 NumPy 的 longdouble（`float128`），两个后端都无法转换，所以官方脚本跑不了 complex128。
- **多卡、`torch.compile`**：按约定不测。
- **Jittor `native=True` vmap**：不属于官方接口，未测。

## 主要结论

比值均为 Jittor ÷ PyTorch 的稳态时间，< 1 表示 Jittor 更快。

### GPU（RTX 4090）

| 场景 | 稳态比值 | 说明 |
| --- | --- | --- |
| 1D 线路 `state`，n = 16–26 | 0.80–1.01 | 基本持平，或 Jittor 略快 |
| 1D 线路期望值 | 0.79–0.81 | Jittor 快约 20% |
| 1D 线路期望值 + 梯度 | 0.49–0.51 | Jittor 快约 2 倍 |
| 2D 格点 n = 12（期望值 / + 梯度） | 0.81 / 0.53 | Jittor 更快 |
| 2D 格点 n = 20（期望值 / + 梯度） | **15.2 / 30.5** | Jittor 慢一个数量级以上，见根因 1 |
| DMCircuit 带噪声（期望值 / + 梯度） | 0.73–0.77 / 0.52–0.54 | Jittor 更快 |
| Circuit 去极化噪声（期望值 / + 梯度） | 0.91 / 0.63 | Jittor 更快 |
| Circuit 振幅阻尼噪声（期望值 / + 梯度） | 1.14–1.35 / 0.85 | 稳态接近；Jittor 有明显的重复编译开销（官方迭代比值最高 2.9） |
| MPSCircuit 期望值 | 1.68–2.14 | Jittor 慢约 2 倍，见根因 1 |
| MPSCircuit + 梯度 | 只有 Jittor 能跑 | PyTorch 的复数 SVD 反向报错（`svd_backward: ... ill-defined`） |
| `sample` | 只有 Jittor 能跑 | PyTorch 后端在 GPU 上报错（随机数生成器在 CPU 上） |
| vmap，batch 16 / 256 | 8–12 / 180–280 | Jittor 默认的 vmap 是 Python 循环 |
| 首次调用（构造） | Jittor 0.3–32 s，PyTorch 0.1–0.9 s | Jittor 的 JIT 编译开销 |

**显存**：中小规模时两边都在 0.4–0.5 GiB（主要是 CUDA 上下文）。大规模时 Jittor 更高：1D `state` n = 26 为 8.7 GiB 对 4.6 GiB；2D n = 20 带梯度为 12.7 GiB 对 8.7 GiB。

### CPU（16 核）

| 场景 | 稳态比值 | 说明 |
| --- | --- | --- |
| 1D 线路期望值 | 1.37–1.39 | Jittor 慢约 40% |
| 1D 线路期望值 + 梯度 | 0.75–0.79 | Jittor 快约 25% |
| 1D 线路 `state` | 1.5 → 9.5（n = 10 → 22） | 随规模变差，见根因 2 |
| 1D 线路 `sample` | 1.3–1.5 | |
| 2D 格点 n = 12（期望值 / + 梯度） | 2.66 / 2.19 | |
| 2D 格点 n = 20 | **期望值 80（每次 167 s 对 2.1 s）**；带梯度时 Jittor 整次运行超过 900 s 被终止，PyTorch 每次 5.9 s | 见根因 2 |
| 带噪声（Circuit / DM，期望值） | 1.4–1.8 | |
| 带噪声（+ 梯度） | 0.91–1.14 | 基本持平 |
| MPSCircuit 期望值 | 1.75–2.3 | PyTorch 带梯度同样报错 |
| vmap，batch 16 / 256 | 13–20 / 170–280 | Python 循环 |

### 根因（纯 Jittor 与 PyTorch 的矩阵乘法微基准，qh04，16 核 + RTX 4090；脚本与完整数据见 [`jittor-performance-report.md`](jittor-performance-report.md)）

| 矩阵乘法 | Jittor | PyTorch | 比值 |
| --- | --- | --- | --- |
| GPU float32，2048³ | 0.363 ms | 0.333 ms | 1.1 |
| GPU complex64，1024³ | 3.68 ms | 0.191 ms | 19 |
| GPU complex64，2048³ | 60.4 ms | 1.39 ms | 43 |
| CPU float32，1024³ | 655 ms | 2.30 ms | 285 |
| CPU float32，2048³ | 6.28 s | 14.9 ms | 421 |
| CPU complex64，2048³ | 6.12 s | 55.7 ms | 110 |

1. **GPU 上的复数矩阵乘法没有走 cuBLAS。** 实数矩阵乘法与 PyTorch 持平，complex64 则慢 19–43 倍。1D 线路的张量收缩维度只有 2 或 4，影响很小；2D 格点和 MPS 的收缩维度大，差距就被放大。
2. **CPU 上的矩阵乘法没有用到 BLAS。** 这个构建在 CPU 上没有 oneDNN/MKL，float32 也走通用的“广播乘法 + 归约” kernel，2048³ 慢 421 倍。在 1D 线路 n = 22 的 `state()` 中，这个 kernel 占了 97% 的时间（415 ms，106 次调用）。
3. **vmap**：插件默认的 vmap 是逐样本的 Python 循环，耗时随批大小线性增长。`native=True` 在支持的算子上与 PyTorch 持平，但不在官方测试范围内。
4. **预热**：Jittor 首次调用要编译（冷缓存时 GPU 可达十几秒；热缓存时为 0.1–0.2 s）；第二次调用仍比稳态慢约 2.5 倍；带噪声的线路每次调用波动约 2 倍。官方的平均值会包含这些开销。在空闲节点上，这部分影响较小，详见 [`jittor-performance-report.md`](jittor-performance-report.md) 的附录。

第 1、2 两项属于 Jittor 核心问题，已记入 [`jittor-core-gaps.md`](jittor-core-gaps.md)。

## 复现

```bash
# 环境（见 README）：conda 环境 jittor_tensorcircuit 与 torch_tensorcircuit_perf
export RUN_ID=official-YYYYMMDD
sbatch -p s1 --export=ALL,RUN_ID benchmarks/slurm/bench_cpu.sbatch smoke 1   # 预热 Jittor 缓存
sbatch -p s1 --export=ALL,RUN_ID benchmarks/slurm/bench_gpu.sbatch smoke 1
for d in circuit1d circuit2d noisy mps vmap; do
    sbatch -p s2 --time=04:00:00 --export=ALL,RUN_ID benchmarks/slurm/bench_cpu.sbatch $d 2
    sbatch -p s2 --time=04:00:00 --export=ALL,RUN_ID benchmarks/slurm/bench_gpu.sbatch $d 2
done
python benchmarks/compare.py /home/flowey/Code/jittor-lab/_state/perf/$RUN_ID
```

原始记录（每次运行一个 JSON 和一个 NPZ，以及 manifest）位于 `jittor-lab/_state/perf/official-20261015b/`，不纳入版本控制。

## 完整数据

以下由 `benchmarks/compare.py` 生成。

运行目录：`jittor-lab/_state/perf/official-20261015b`；节点：cscg-qh04, cscg-qh06, cscg-qh08, cscg-qh10, cscg-qh11, cscg-qh17；作业：26931, 26932, 26933, 26934, 26935, 26936, 26937, 26938, 26939, 26940

构造 = 官方 Construction time（第一次调用）；官方迭代 = 官方 Iteration time（之后各次的平均）；稳态 = 第一次之后各次调用耗时的中位数（启动器逐次记录，含设备同步）。两轮取中位数；⚠ 表示两轮稳态相差超过 10%；J/P < 1 表示 Jittor 更快。

### CPU · circuit1d

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1d-exps-g0 | 10 | 706.4 ms | 89.5 ms | 30.0 ms | 22.7 ms | 22.4 ms | 21.6 ms | 1.39 | 3.99 | ok |
| 1d-exps-g0 | 14 | 135.7 ms | 52.6 ms | 41.9 ms | 31.3 ms | 37.5 ms | 30.7 ms | 1.37 | 1.40 | ok |
| 1d-exps-g0 | 18 | 147.7 ms | 66.2 ms | 55.6 ms | 40.0 ms | 47.5 ms | 39.9 ms | 1.39 | 1.39 | ok |
| 1d-exps-g0 | 22 | 161.6 ms | 78.9 ms | 68.7 ms | 61.5 ms | 62.9 ms | 49.4 ms | 1.39 | 1.25 | ok |
| 1d-exps-g1 | 10 | 1.15 s | 38.0 ms | 36.1 ms | 771.3 ms | 47.5 ms | 47.0 ms | 0.77 | 0.80 | ok |
| 1d-exps-g1 | 14 | 199.5 ms | 58.1 ms | 50.6 ms | 632.0 ms | 76.2 ms | 67.1 ms | 0.75 | 0.76 | ok |
| 1d-exps-g1 | 18 | 217.0 ms | 74.9 ms | 66.4 ms | 650.9 ms | 94.3 ms | 86.1 ms | 0.77 | 0.79 | ok |
| 1d-exps-g1 | 22 | 653.9 ms | 89.6 ms | 82.4 ms | 657.1 ms | 112.1 ms | 104.6 ms | 0.79 | 0.80 | ok |
| 1d-sample-g0 | 10 | 1.40 s | 269.5 ms | 263.8 ms | 193.8 ms | 191.0 ms | 172.2 ms | 1.53 | 1.41 | shape ok (random) |
| 1d-sample-g0 | 14 | 707.4 ms | 549.6 ms | 530.6 ms | 432.7 ms | 386.1 ms | 401.3 ms | 1.32 | 1.42 | shape ok (random) |
| 1d-sample-g0 | 18 | 1.10 s | 942.9 ms | 921.2 ms | 712.3 ms | 651.9 ms | 629.9 ms | 1.46 | 1.45 | shape ok (random) |
| 1d-sample-g0 | 22 | 1.61 s | 1.86 s | 1.46 s | 1.06 s | 989.3 ms | 972.2 ms | 1.51 | 1.88 | shape ok (random) |
| 1d-state-g0 | 10 | 589.5 ms | 19.3 ms | 19.1 ms | 14.2 ms | 13.7 ms | 12.7 ms | 1.51 | 1.40 | ok |
| 1d-state-g0 | 14 | 116.3 ms | 32.7 ms | 32.4 ms | 22.8 ms | 18.8 ms | 18.5 ms | 1.75 | 1.74 | ok |
| 1d-state-g0 | 18 | 158.4 ms | 67.3 ms | 67.5 ms | 29.9 ms | 26.3 ms | 24.9 ms | 2.71 | 2.56 | ok |
| 1d-state-g0 | 22 | 1.19 s | 489.6 ms | 488.5 ms | 88.7 ms | 59.3 ms | 51.6 ms | 9.47 | 8.26 | ok |

### CPU · circuit2d

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2d-exps-g0 | 12 | 750.0 ms | 115.5 ms | 104.4 ms | 63.2 ms | 46.6 ms | 39.3 ms | 2.66 | 2.48 | ok |
| 2d-exps-g0 | 20 | 167.51 s | 167.17 s | 167.17 s | 2.10 s | 2.09 s | 2.08 s | 80.33 | 79.92 | ok |
| 2d-exps-g1 | 12 | 1.35 s | 182.9 ms | 176.3 ms | 848.8 ms | 91.8 ms | 80.5 ms | 2.19 | 1.99 | ok |
| 2d-exps-g1 | 20 | timeout | timeout | timeout | 6.61 s | 5.87 s | 5.86 s | — | — | — |

### CPU · mps

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mps-chi16-g0 | 20 | 629.3 ms | 211.2 ms | 203.9 ms | 128.8 ms | 117.0 ms | 116.6 ms | 1.75 | 1.81 | ok |
| mps-chi16-g0 | 40 | 847.4 ms | 945.9 ms | 520.2 ms | 226.4 ms | 227.3 ms | 226.1 ms | 2.30 | 4.16 | ok |
| mps-chi16-g1 | 20 | 4.08 s | 2.30 s | 742.8 ms | error | error | error | — | — | — |
| mps-chi16-g1 | 40 | 2.35 s | 1.62 s | 1.50 s | error | error | error | — | — | — |
| mps-chi64-g0 | 20 | 625.6 ms | 211.1 ms | 203.4 ms | 130.0 ms | 115.7 ms | 114.8 ms | 1.77 | 1.82 | ok |
| mps-chi64-g0 | 40 | 833.1 ms | 627.8 ms | 515.1 ms | 261.5 ms | 236.0 ms | 236.1 ms | 2.18 | 2.66 | ok |
| mps-chi64-g1 | 20 | 1.20 s | 918.6 ms | 744.1 ms | error | error | error | — | — | — |
| mps-chi64-g1 | 40 | 1.82 s | 1.63 s | 1.51 s | error | error | error | — | — | — |

### CPU · noisy

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| circuit-amplitudedamping-g0 | 10 | 3.36 s | 738.0 ms | 726.0 ms | 493.3 ms | 452.7 ms | 436.6 ms | 1.66 | 1.63 | shape ok (random) |
| circuit-amplitudedamping-g0 | 14 | 1.80 s | 2.31 s | 1.53 s | 833.3 ms | 833.2 ms | 832.0 ms | 1.84 | 2.77 | shape ok (random) |
| circuit-amplitudedamping-g1 | 10 | 5.69 s | 2.14 s | 893.3 ms | 1.58 s | 908.5 ms | 878.4 ms | 1.02 | 2.36 | shape ok (random) |
| circuit-amplitudedamping-g1 | 14 | 3.15 s | 2.18 s | 1.96 s | 2.43 s | 1.72 s | 1.73 s | 1.14 | 1.27 | shape ok (random) |
| circuit-depolarizing-g0 | 10 | 335.2 ms | 104.8 ms | 99.1 ms | 74.6 ms | 64.8 ms | 59.1 ms | 1.68 | 1.62 | shape ok (random) |
| circuit-depolarizing-g0 | 14 | 379.7 ms | 145.1 ms | 138.2 ms | 79.3 ms | 86.0 ms | 79.8 ms | 1.73 | 1.69 | shape ok (random) |
| circuit-depolarizing-g1 | 10 | 1.38 s | 113.3 ms | 106.6 ms | 863.4 ms | 110.7 ms | 102.2 ms | 1.04 | 1.02 | shape ok (random) |
| circuit-depolarizing-g1 | 14 | 457.3 ms | 155.2 ms | 147.2 ms | 790.1 ms | 149.5 ms | 141.0 ms | 1.04 | 1.04 | shape ok (random) |
| dm-amplitudedamping-g0 | 6 | 613.0 ms | 50.7 ms | 41.9 ms | 30.0 ms | 29.7 ms | 29.1 ms | 1.44 | 1.71 | shape ok (random) |
| dm-amplitudedamping-g0 | 8 | 154.4 ms | 65.0 ms | 57.0 ms | 48.8 ms | 46.2 ms | 39.0 ms | 1.46 | 1.41 | shape ok (random) |
| dm-amplitudedamping-g0 | 10 | 178.5 ms | 77.6 ms | 68.7 ms | 60.1 ms | 55.3 ms | 49.0 ms | 1.40 | 1.40 | shape ok (random) |
| dm-amplitudedamping-g1 | 6 | 203.9 ms | 58.7 ms | 47.2 ms | 705.7 ms | 49.6 ms | 49.2 ms | 0.96 | 1.19 | shape ok (random) |
| dm-amplitudedamping-g1 | 8 | 223.5 ms | 67.6 ms | 62.7 ms | 676.9 ms | 68.4 ms | 67.2 ms | 0.93 | 0.99 | shape ok (random) |
| dm-amplitudedamping-g1 | 10 | 239.8 ms | 85.6 ms | 78.4 ms | 689.3 ms | 94.8 ms | 84.3 ms | 0.93 | 0.90 | shape ok (random) |
| dm-depolarizing-g0 | 6 | 129.8 ms | 50.7 ms | 41.2 ms | 29.3 ms | 30.1 ms | 28.9 ms | 1.43 | 1.68 | shape ok (random) |
| dm-depolarizing-g0 | 8 | 142.1 ms | 64.1 ms | 56.2 ms | 53.4 ms | 46.6 ms | 39.1 ms | 1.44 | 1.38 | shape ok (random) |
| dm-depolarizing-g0 | 10 | 594.9 ms | 76.6 ms | 67.3 ms | 58.7 ms | 55.6 ms | 49.2 ms | 1.37 | 1.38 | shape ok (random) |
| dm-depolarizing-g1 | 6 | 639.6 ms | 56.1 ms | 46.3 ms | 675.1 ms | 50.7 ms | 49.3 ms | 0.94 | 1.11 | shape ok (random) |
| dm-depolarizing-g1 | 8 | 676.7 ms | 67.5 ms | 62.8 ms | 699.4 ms | 66.5 ms | 66.5 ms | 0.94 | 1.01 | shape ok (random) |
| dm-depolarizing-g1 | 10 | 231.5 ms | 82.8 ms | 77.3 ms | 712.7 ms | 94.1 ms | 84.7 ms | 0.91 | 0.88 | shape ok (random) |

### CPU · vmap

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vmap-b16-g0 | 10 | 636.2 ms | 520.9 ms | 511.1 ms | 616.3 ms | 24.9 ms | 24.9 ms | 20.50 | 20.96 | ok |
| vmap-b16-g0 | 14 | 837.2 ms | 767.9 ms | 728.9 ms | 656.4 ms | 35.9 ms | 35.7 ms | 20.39 | 21.41 | ok |
| vmap-b16-g1 | 10 | 1.75 s | 776.1 ms | 686.3 ms | 618.3 ms | 53.8 ms | 53.0 ms | 12.95 | 14.43 | ok |
| vmap-b16-g1 | 14 | 1.16 s | 1.41 s | 972.6 ms | 646.0 ms | 85.3 ms | 76.2 ms | 12.76 | 16.49 | ok |
| vmap-b256-g0 | 10 | 11.19 s | 10.34 s | 9.88 s | 681.4 ms | 35.2 ms | 35.0 ms | 281.91 | 294.23 | ok |
| vmap-b256-g0 | 14 | 16.04 s | 14.85 s | 14.15 s | 700.5 ms | 52.6 ms | 51.8 ms | 273.18 | 282.13 | ok |
| vmap-b256-g1 | 10 | 15.91 s | 14.34 s | 13.44 s | 759.4 ms | 76.7 ms | 74.4 ms | 180.80 | 186.89 | ok |
| vmap-b256-g1 | 14 | 20.33 s | 20.12 s | 18.81 s | 787.9 ms | 119.5 ms | 108.8 ms | 172.89 | 168.45 | ok |

### CUDA · circuit1d

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1d-exps-g0 | 16 | 2.28 s | 249.2 ms | 51.4 ms | 135.6 ms | 71.2 ms | 64.9 ms | 0.79 | 3.50 | 410 MiB / 480 MiB | ok |
| 1d-exps-g0 | 20 | 316.0 ms | 76.0 ms | 65.8 ms | 153.0 ms | 88.4 ms | 82.4 ms | 0.80 | 0.86 | 410 MiB / 480 MiB | ok |
| 1d-exps-g0 | 24 | 2.93 s | 94.6 ms | 80.1 ms | 170.4 ms | 111.7 ms | 98.7 ms | 0.81 | 0.85 | 412 MiB / 480 MiB | ok |
| 1d-exps-g0 | 26 | 338.6 ms | 101.4 ms | 87.0 ms | 179.7 ms | 121.3 ms | 109.2 ms | 0.80 | 0.84 | 412 MiB / 480 MiB | ok |
| 1d-exps-g1 | 16 | 6.20 s | 70.5 ms | 64.8 ms | 792.3 ms | 139.4 ms | 131.2 ms | 0.49 | 0.51 | 412 MiB / 488 MiB | ok |
| 1d-exps-g1 | 20 | 478.3 ms | 87.6 ms | 82.0 ms | 800.2 ms | 171.7 ms | 163.4 ms | 0.50 | 0.51 | 414 MiB / 488 MiB | ok |
| 1d-exps-g1 | 24 | 488.5 ms | 110.6 ms | 99.5 ms | 848.6 ms | 206.1 ms | 198.2 ms | 0.50 | 0.54 | 414 MiB / 490 MiB | ok |
| 1d-exps-g1 | 26 | 515.4 ms | 119.8 ms | 108.8 ms | 843.4 ms | 233.3 ms | 214.6 ms | 0.51 | 0.51 | 414 MiB / 490 MiB | ok |
| 1d-sample-g0 | 16 | 6.50 s | 759.0 ms | 757.3 ms | error | error | error | — | — | 416 MiB / — | — |
| 1d-sample-g0 | 20 | 1.60 s | 1.22 s | 1.18 s | error | error | error | — | — | 420 MiB / — | — |
| 1d-sample-g0 | 24 | 2.14 s | 3.57 s | 2.06 s | error | error | error | — | — | 426 MiB / — | — |
| 1d-sample-g0 | 26 | 2.46 s | 3.24 s | 2.59 s | error | error | error | — | — | 430 MiB / — | — |
| 1d-state-g0 | 16 | 7.17 s | 36.4 ms | 32.1 ms | 114.1 ms | 40.1 ms | 40.2 ms | 0.80 | 0.91 | 420 MiB / 484 MiB | ok |
| 1d-state-g0 | 20 | 2.24 s | 44.8 ms | 40.2 ms | 122.0 ms | 56.6 ms | 50.5 ms | 0.80 | 0.79 | 494 MiB / 540 MiB | ok |
| 1d-state-g0 | 24 | 2.39 s | 57.5 ms | 53.9 ms | 133.5 ms | 67.5 ms | 61.5 ms | 0.88 | 0.85 | 2698 MiB / 2038 MiB | ok |
| 1d-state-g0 | 26 | 2.48 s | 75.1 ms | 70.6 ms | 141.2 ms | 77.2 ms | 70.1 ms | 1.01 | 0.97 | 8686 MiB / 4644 MiB | ok |

### CUDA · circuit2d

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2d-exps-g0 | 12 | 12.94 s | 248.2 ms | 49.9 ms | 133.2 ms | 67.5 ms | 61.4 ms | 0.81 | 3.68 | 430 MiB / 484 MiB | ok |
| 2d-exps-g0 | 20 | 10.86 s | 2.25 s | 2.24 s | 222.6 ms | 160.2 ms | 147.8 ms | 15.16 | 14.07 | 7408 MiB / 5980 MiB | ok |
| 2d-exps-g1 | 12 | 6.23 s | 65.7 ms | 60.5 ms | 780.1 ms | 123.0 ms | 114.1 ms | 0.53 | 0.53 | 438 MiB / 502 MiB | ok |
| 2d-exps-g1 | 20 | 11.05 s | 8.66 s | 8.66 s | 934.2 ms | 303.4 ms | 284.3 ms | 30.47 | 28.55 | 12730 MiB / 8656 MiB | ok |

### CUDA · mps

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mps-chi16-g0 | 20 | 20.84 s | 319.1 ms | 310.8 ms | 299.3 ms | 183.4 ms | 183.7 ms | 1.69 | 1.74 | 462 MiB / 512 MiB | ok |
| mps-chi16-g0 | 40 | 1.60 s | 5.25 s | 810.2 ms | 490.4 ms | 378.0 ms | 378.3 ms | 2.14 | 13.89 | 478 MiB / 512 MiB | ok |
| mps-chi16-g1 | 20 | 22.37 s | 20.99 s | 6.99 s ⚠ | error | error | error | — | — | 520 MiB / — | — |
| mps-chi16-g1 | 40 | 3.45 s | 3.71 s | 2.60 s | error | error | error | — | — | 604 MiB / — | — |
| mps-chi64-g0 | 20 | 1.23 s | 317.3 ms | 308.9 ms | 302.2 ms | 184.1 ms | 184.1 ms | 1.68 | 1.72 | 462 MiB / 512 MiB | ok |
| mps-chi64-g0 | 40 | 1.55 s | 933.3 ms | 815.5 ms | 494.3 ms | 380.1 ms | 380.5 ms | 2.14 | 2.46 | 478 MiB / 512 MiB | ok |
| mps-chi64-g1 | 20 | 2.56 s | 2.28 s | 1.21 s | error | error | error | — | — | 520 MiB / — | — |
| mps-chi64-g1 | 40 | 3.35 s | 2.77 s | 2.53 s | error | error | error | — | — | 604 MiB / — | — |

### CUDA · noisy

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| circuit-amplitudedamping-g0 | 14 | 9.49 s | 4.79 s | 1.89 s | 1.84 s | 1.67 s | 1.67 s | 1.14 | 2.87 | 422 MiB / 480 MiB | shape ok (random) |
| circuit-amplitudedamping-g0 | 18 | 7.21 s | 4.16 s | 3.57 s | 2.75 s | 2.65 s | 2.64 s | 1.35 | 1.57 | 430 MiB / 480 MiB | shape ok (random) |
| circuit-amplitudedamping-g1 | 14 | 24.58 s | 4.30 s | 2.53 s | 3.97 s | 2.95 s | 2.96 s | 0.86 | 1.46 | 434 MiB / 494 MiB | shape ok (random) |
| circuit-amplitudedamping-g1 | 18 | 8.40 s | 4.22 s | 4.03 s | 5.88 s | 4.74 s | 4.73 s | 0.85 | 0.89 | 450 MiB / 498 MiB | shape ok (random) |
| circuit-depolarizing-g0 | 14 | 16.45 s | 176.4 ms | 167.9 ms | 382.3 ms | 191.1 ms | 185.1 ms | 0.91 | 0.92 | 418 MiB / 480 MiB | shape ok (random) |
| circuit-depolarizing-g0 | 18 | 2.66 s | 224.8 ms | 217.8 ms | 393.7 ms | 249.9 ms | 237.6 ms | 0.92 | 0.90 | 418 MiB / 482 MiB | shape ok (random) |
| circuit-depolarizing-g1 | 14 | 6.23 s | 190.5 ms | 178.8 ms | 1.03 s | 292.2 ms | 283.9 ms | 0.63 | 0.65 | 418 MiB / 488 MiB | shape ok (random) |
| circuit-depolarizing-g1 | 18 | 852.4 ms | 242.1 ms | 230.9 ms | 1.23 s | 371.3 ms | 363.3 ms | 0.64 | 0.65 | 418 MiB / 490 MiB | shape ok (random) |
| dm-amplitudedamping-g0 | 8 | 2.15 s | 62.2 ms | 50.7 ms | 150.9 ms | 76.3 ms | 69.8 ms | 0.73 | 0.82 | 410 MiB / 480 MiB | shape ok (random) |
| dm-amplitudedamping-g0 | 10 | 386.7 ms | 76.2 ms | 66.4 ms | 168.0 ms | 93.6 ms | 87.3 ms | 0.76 | 0.81 | 412 MiB / 480 MiB | shape ok (random) |
| dm-amplitudedamping-g0 | 12 | 386.6 ms | 94.9 ms | 80.5 ms | 188.3 ms | 111.1 ms | 105.1 ms | 0.77 | 0.85 | 412 MiB / 480 MiB | shape ok (random) |
| dm-amplitudedamping-g1 | 8 | 562.0 ms | 62.2 ms | 58.1 ms | 818.5 ms | 111.4 ms | 111.4 ms | 0.52 | 0.56 | 412 MiB / 490 MiB | shape ok (random) |
| dm-amplitudedamping-g1 | 10 | 3.21 s | 79.5 ms | 75.0 ms | 820.9 ms | 146.5 ms | 138.2 ms | 0.54 | 0.54 | 414 MiB / 488 MiB | shape ok (random) |
| dm-amplitudedamping-g1 | 12 | 500.5 ms | 99.5 ms | 89.6 ms | 802.4 ms | 174.1 ms | 165.4 ms | 0.54 | 0.57 | 414 MiB / 490 MiB | shape ok (random) |
| dm-depolarizing-g0 | 8 | 2.36 s | 62.6 ms | 51.8 ms | 152.7 ms | 75.7 ms | 69.4 ms | 0.75 | 0.83 | 410 MiB / 480 MiB | shape ok (random) |
| dm-depolarizing-g0 | 10 | 334.3 ms | 75.6 ms | 66.4 ms | 167.7 ms | 92.3 ms | 86.2 ms | 0.77 | 0.82 | 412 MiB / 480 MiB | shape ok (random) |
| dm-depolarizing-g0 | 12 | 343.7 ms | 94.1 ms | 79.7 ms | 186.1 ms | 111.1 ms | 105.2 ms | 0.76 | 0.85 | 412 MiB / 480 MiB | shape ok (random) |
| dm-depolarizing-g1 | 8 | 2.26 s | 62.6 ms | 57.9 ms | 750.1 ms | 109.8 ms | 109.9 ms | 0.53 | 0.57 | 412 MiB / 488 MiB | shape ok (random) |
| dm-depolarizing-g1 | 10 | 474.2 ms | 78.8 ms | 74.1 ms | 783.1 ms | 146.3 ms | 138.1 ms | 0.54 | 0.54 | 412 MiB / 488 MiB | shape ok (random) |
| dm-depolarizing-g1 | 12 | 474.9 ms | 99.4 ms | 89.7 ms | 792.3 ms | 173.9 ms | 165.4 ms | 0.54 | 0.57 | 414 MiB / 490 MiB | shape ok (random) |

### CUDA · vmap

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vmap-b16-g0 | 10 | 7.82 s | 570.4 ms | 561.7 ms | 698.4 ms | 48.3 ms | 48.3 ms | 11.63 | 11.82 | 418 MiB / 480 MiB | ok |
| vmap-b16-g0 | 14 | 1.09 s | 822.3 ms | 789.3 ms | 701.8 ms | 76.7 ms | 68.5 ms | 11.52 | 10.71 | 422 MiB / 482 MiB | ok |
| vmap-b16-g1 | 10 | 7.34 s | 984.2 ms | 748.7 ms | 769.8 ms | 95.6 ms | 95.6 ms | 7.83 | 10.30 | 428 MiB / 490 MiB | ok |
| vmap-b16-g1 | 14 | 1.63 s | 2.68 s | 1.13 s | 775.1 ms | 142.3 ms | 133.3 ms | 8.47 | 18.85 | 436 MiB / 492 MiB | ok |
| vmap-b256-g0 | 10 | 31.63 s | 13.94 s | 13.51 s | 687.0 ms | 48.5 ms | 48.5 ms | 278.72 | 287.48 | 566 MiB / 502 MiB | ok |
| vmap-b256-g0 | 14 | 19.64 s | 19.80 s | 19.14 s | 675.7 ms | 78.0 ms | 69.7 ms | 274.79 | 253.83 | 634 MiB / 516 MiB | ok |
| vmap-b256-g1 | 10 | 22.46 s | 17.85 s | 17.08 s | 798.4 ms | 93.0 ms | 92.9 ms | 183.79 | 192.00 | 716 MiB / 528 MiB | ok |
| vmap-b256-g1 | 14 | 25.78 s | 25.28 s | 24.06 s | 826.5 ms | 142.7 ms | 133.7 ms | 180.04 | 177.21 | 844 MiB / 552 MiB | ok |

### 失败、超时或不支持

- cpu circuit2d 2d-exps-g1 `{"layout_type": "2d", "lx": 4, "ly": 5, "n": 20, "nlayer": 3, "operation": "exps", "use_grad": 1}` · jittor：timeout。
- cpu mps mps-chi16-g1 `{"bond_dim": 16, "circuit_type": "mpscircuit", "n": 20, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cpu mps mps-chi16-g1 `{"bond_dim": 16, "circuit_type": "mpscircuit", "n": 40, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cpu mps mps-chi64-g1 `{"bond_dim": 64, "circuit_type": "mpscircuit", "n": 20, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cpu mps mps-chi64-g1 `{"bond_dim": 64, "circuit_type": "mpscircuit", "n": 40, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cuda circuit1d 1d-sample-g0 `{"n": 16, "nlayer": 3, "operation": "sample", "use_grad": 0}` · pytorch：error。RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'
- cuda circuit1d 1d-sample-g0 `{"n": 20, "nlayer": 3, "operation": "sample", "use_grad": 0}` · pytorch：error。RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'
- cuda circuit1d 1d-sample-g0 `{"n": 24, "nlayer": 3, "operation": "sample", "use_grad": 0}` · pytorch：error。RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'
- cuda circuit1d 1d-sample-g0 `{"n": 26, "nlayer": 3, "operation": "sample", "use_grad": 0}` · pytorch：error。RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'
- cuda mps mps-chi16-g1 `{"bond_dim": 16, "circuit_type": "mpscircuit", "n": 20, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cuda mps mps-chi16-g1 `{"bond_dim": 16, "circuit_type": "mpscircuit", "n": 40, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cuda mps mps-chi64-g1 `{"bond_dim": 64, "circuit_type": "mpscircuit", "n": 20, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cuda mps mps-chi64-g1 `{"bond_dim": 64, "circuit_type": "mpscircuit", "n": 40, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
