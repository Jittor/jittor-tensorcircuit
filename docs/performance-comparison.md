# Jittor 与 PyTorch 后端性能对比

本文有三次运行：
- **2026-10-25 复测**：Jittor 为本地 `refactor-2.0@1a2366b4a`，插件去掉了 QR 的主机同步，vmap 默认走原生 batching，见下一节；
- **2026-10-16 复测**：Jittor 为本地 `514flowey/jittor` 的 `refactor-2.0@7512faf8b`，包含复数矩阵乘法修复；
- **2026-10-15 基线**：Jittor 为上游 `659e6a47`，即“环境”一节之后的全部内容。

## 2026-10-25 复测：插件去掉 QR 同步、默认原生 vmap

**改动**（插件，两项）：
- **QR 不再同步**：`enable()` 时探测一次 `jt.Function` 的反向能否再求导。可以时，带梯度的 QR 一律走正则化一阶反向（与 PyTorch 的 `torchqr` 一致）；`q, r` 仍来自原生 QR，二阶导沿原生图走。不再在每次 QR 后用 `.item()` 检查 R 的对角线。上游 `659e6a47` 探测为否，保留原行为。
- **vmap 默认走原生 batching**：`vmap`/`vvag` 的 `native` 默认值改为 `None`，即先尝试核心 batching；函数用到无 batching rule 的算子（`.item()`、主机拷贝、依赖数据的控制流、stateful random、sparse 等）时回退为原来的 Python 循环，并在之后一直用循环。`native=True` 仍是严格模式（不回退），`native=False` 强制循环。

**Jittor 版本**：本地 `refactor-2.0@1a2366b4a`（工作区干净），即 `7512faf8b` 加上 `Var.clone()` 改为真拷贝的提交，CPU/GPU 矩阵乘法代码与 `7512faf8b` 相同。conda 环境 `jittor_tensorcircuit_1a23`，由该提交的 wheel 安装。PyTorch 环境、TC 1.10 源码、参数网格和方法都与之前相同，PyTorch 也一起重跑。

**节点**：
- CPU：独占节点（`--exclusive`），circuit1d/circuit2d/mps 在 qh04，noisy/vmap 在 qh06，均为 AMD EPYC 7763；
- GPU：qh17、qh13、qh09、qh10，与其他作业共享节点。

**测试**（改动后的插件）：
- `1a2366b4a`：CPU 707 passed、6 skipped；CUDA 709 passed、3 skipped、1 xfailed（CuPy 负 stride 的 strict xfail）；
- 上游 `659e6a47`（`jittor_tensorcircuit` 环境，验证旧核心的回退路径）：CPU 706 passed、7 skipped；
- 包括 PyTorch 差分（QR/RQ 的 Hessian-vector product、秩亏 QR 梯度与 PyTorch 一致），以及新增的默认 vmap 回退、stateful random 回退和 QR 无同步回归。

### 结论（稳态 J/P，同一运行内比较）

| 场景 | 10-16 J/P | 10-25 J/P | 说明 |
| --- | --- | --- | --- |
| vmap，CPU，batch 16 / 256，期望值 | 17 / 240 | **1.5 / 1.1–1.2** | b256 n = 14：14.0 s → 77 ms（PyTorch 70 ms） |
| vmap，CPU，batch 16 / 256，+ 梯度 | 10 / 140 | **0.86 / 0.77–0.83** | Jittor 更快 |
| vmap，GPU，batch 16 / 256，期望值 | 11 / 255–260 | **0.81–0.82** | b256 n = 14：19.7 s → 56 ms（PyTorch 70 ms） |
| vmap，GPU，batch 16 / 256，+ 梯度 | 7.7–7.9 / 175–180 | **0.48–0.49** | Jittor 快约 2 倍 |
| MPSCircuit 期望值，CPU | 1.75–2.02 | 1.50–2.08 | Jittor 自身快 5%–31%，仍慢约 1.5–2 倍 |
| MPSCircuit 期望值，GPU | 1.63–1.86 | 1.50–1.87 | Jittor 自身快 5%–21% |
| MPSCircuit + 梯度 | 只有 Jittor 能跑 | 只有 Jittor 能跑 | GPU χ = 16、n = 20：3.34 s → 1.32 s |
| GPU 1D、2D、带噪声线路 | — | 与 10-16 相同 | 1D 期望值 + 梯度约 0.49，DM 带噪声 + 梯度约 0.55 |
| CPU 1D、带噪声线路 | — | 与 10-16 基本相同 | 1D `state` n = 22 为 1.81（10-16 为 1.50），见下 |
| CPU 2D 格点 n = 20（期望值 / + 梯度） | 1.11 / 1.00 | 1.43 / 1.25 | 节点差异，不是回退，见下 |

**结论**：
- **vmap**：官方 vmap 基准从慢 8–260 倍变为与 PyTorch 持平（CPU 期望值 1.1–1.5）或更快（求梯度、GPU）。两个后端的输出在 complex64 容差内一致。
- **MPS**：同步全部去掉（n = 40、χ = 64 每次调用 534 次 `.item()` → 0），Jittor 自身快 5%–30%，但仍比 PyTorch 慢约 1.5–2 倍。剩余开销不在同步，而在 QR/SVD 本身（GPU 上经 CuPy 往返）以及 TensorNetwork/TC 的 Python 开销。
- **其余场景**：Jittor 自身时间与 10-16 一致（同节点 A/B 见下），J/P 的小幅变化来自 PyTorch 在不同节点上的速度差异。

**CPU 2D 与 CPU 1D 比值的变化**：本次 CPU 2D 在 qh04，10-16 在 qh11。为排除核心版本的影响，在 qh04 上独占、依次运行 `7512faf8b` 与 `1a2366b4a` 两个核心（运行 `c2d-ab-20261025`）：

| 序列 | n | `7512faf8b` | `1a2366b4a` | PyTorch | J/P（7512 / 1a23） |
| --- | --- | --- | --- | --- | --- |
| 2d-exps-g0 | 12 | 67.6 ms | 67.6 ms | 47.1 ms | 1.46 / 1.44 |
| 2d-exps-g0 | 20 | 2.43 s | 2.45 s | 1.73 s | 1.40 / 1.43 |
| 2d-exps-g1 | 12 | 80.2 ms | 79.8 ms | 93.5 ms | 0.91 / 0.91 |
| 2d-exps-g1 | 20 | 6.02 s | 6.02 s | 4.87 s | 1.23 / 1.23 |

两个核心在同一节点上没有差别。PyTorch 在 qh04 上比在 qh11 上快约 17%（n = 20 期望值 2.08 s → 1.73 s），Jittor 只慢约 5%，因此比值变大。CPU 1D `state` 的变化同理：Jittor 78.0 ms 不变，PyTorch 从 52.1 ms 降到 44.9 ms。CPU 上大规模 2D 格点因此应视为 Jittor 慢约 1.1–1.4 倍，取决于节点。

### 仍然存在的差距

1. **MPSCircuit 慢约 1.5–2 倍**：瓶颈是 QR/SVD 与 Python 开销（见上），属于核心与上层库，不再是插件同步。
2. **CPU 上只求前向**：1D 期望值、`state`、`sample` 及带噪声线路慢 1.3–1.8 倍；求梯度时持平或更快。
3. **CPU float32 矩阵乘法**：仍走通用 kernel（没有 cmake 的节点构建不了 oneDNN），2048³ 为 5.54 s，PyTorch 13.2 ms。TC 的计算基本都是复数，官方基准不受影响。
4. **GPU 峰值显存**：1D `state` n = 26 为 7.5 GiB 对 4.5 GiB；2D n = 20 + 梯度为 16.2 GiB 对 7.5 GiB。Jittor 一侧与 10-16 相同（7.5 / 16.1 GiB）；vmap 的显存两边相当（b256 约 0.5 GiB）。
5. **首次调用**：Jittor 仍需 JIT 编译，首次调用 0.26–38 s（中位数 1.4 s；最慢的是 GPU 带噪声线路和 MPS 求梯度的最小规模，即每个序列第一次编译新 kernel 的组合），PyTorch 为 0.02–6.1 s。vmap 首次调用反而比 PyTorch 快（GPU b256：0.26–0.46 s 对 0.65–0.77 s）。
6. **默认 vmap 回退时**：函数含 `.item()` 等不可批处理的操作时，仍是逐样本循环，耗时随批量线性增长；回退前的那次尝试会多执行一次函数，函数外的副作用会多发生一次。

### 矩阵乘法微基准（qh04，独占，16 核 + RTX 4090；`bench_matmul.py`）

| 形状与类型 | Jittor `7512faf8b`（10-16，qh11） | Jittor `1a2366b4a` | PyTorch（同作业） |
| --- | --- | --- | --- |
| CPU complex64 2048³ | 53.5 ms | 55.6 ms | 46.7 ms |
| CPU complex64 1024³ | 7.62 ms | 8.05 ms | 5.96 ms |
| CPU complex64 64×64 @ 64×16384 | 15.6 ms | **1.06 ms** | 3.04 ms |
| CPU complex64 4×4 @ 4×1048576 | — | 0.78 ms | 1.60 ms |
| CPU complex128 2048³ | 107.7 ms | 101.0 ms | 99.4 ms |
| CPU float32 2048³ | 6.29 s | 5.54 s | 13.2 ms |
| GPU complex64 2048³ | 1.48 ms | 1.49 ms | 1.46 ms |
| GPU complex128 2048³ | 56.1 ms | 56.3 ms | 55.7 ms |

CPU 复数矩阵乘法在各形状上都与 PyTorch 持平：10-16 在 qh11 上较慢的 64×64 @ 64×16384，这次在独占的 qh04 上为 1.06 ms，比 PyTorch 快。两次的 CPU 矩阵乘法代码相同，10-16 的 qh11 当时也是空闲的，这一形状的差异原因尚未查明。

## 2026-10-16 复测：复数矩阵乘法修复之后

**Jittor 版本**：本地 `/home/flowey/Code/jittor` 的 `refactor-2.0@7512faf8b`（工作区干净），即 `659e6a47` 加上 3 个提交。与 `659e6a47` 的源码差异只有这 3 个提交：
- `2bf7002e0`：SGD、`jt.Function`、`fmod` 的正确性修复；
- `d0c7ed163`：CUDA 复数矩阵乘法改走 cuBLAS（`cublasGemmEx`/`cublasGemmStridedBatchedEx`）；
- `7512faf8b`：CPU 复数矩阵乘法改走 CBLAS（numpy wheel 自带的 OpenBLAS）。

**环境**：用 `git archive` 导出快照，构建 wheel，装入新的 conda 环境 `jittor_tensorcircuit_7512`。其他依赖、PyTorch 环境、TC 1.10 源码、参数网格和方法都与基线相同，PyTorch 也一起重跑。

**节点**：
- CPU 维度分别在 qh09、qh11、qh10、qh04 上运行，每个维度独占一个空闲节点；
- GPU 维度在 qh15、qh07 上运行，与其他用户的作业共享节点。

由于 GPU 节点与基线不同，两次运行的绝对时间不能直接比较。例如 1D 线路上，PyTorch 自身也慢了约 19%（n = 16 期望值从 64.9 ms 变为 77.4 ms）。因此判断改进时，以同一次运行中的 J/P 比值为准。另外，qh07 上 GPU 噪声维度的两轮漂移较大（两个后端都有），这部分数据只作参考。

**插件测试**（新核心，TC 1.10）：
- CPU 534 passed；CUDA 535 passed、2 xfailed；PyTorch 差分 169 passed；
- 唯一的失败是能力矩阵 `check`：矩阵中写死了 tensornetwork 的绝对路径，现已改为与环境无关的相对路径，两个环境都能通过检查。

### 结论（稳态 J/P，同一运行内比较）

| 场景 | 基线 J/P | 复测 J/P | 说明 |
| --- | --- | --- | --- |
| CPU 2D 格点 n = 20 期望值 | 80.3 | **1.11** | Jittor 从每次 167 s 降到 2.32 s（加速 72 倍） |
| CPU 2D 格点 n = 20 + 梯度 | 超时（> 900 s） | **1.00** | 每次 5.83 s，PyTorch 5.84 s |
| CPU 2D 格点 n = 12（期望值 / + 梯度） | 2.66 / 2.19 | 1.49 / 0.86 | |
| CPU 1D `state()` n = 18 / 22 | 2.71 / 9.47 | 1.61 / 1.50 | n = 22 加速 6.3 倍 |
| GPU 2D 格点 n = 20 期望值 | 15.2 | **0.87** | Jittor 从 2.24 s 降到 146 ms |
| GPU 2D 格点 n = 20 + 梯度 | 30.5 | **1.03** | 从 8.66 s 降到 325 ms |
| GPU 1D 线路（state / 期望值 / + 梯度） | 0.8 / 0.8 / 0.5 | 0.8 / 0.77 / 0.52 | 不变，Jittor 仍更快 |
| CPU 1D 线路（期望值 / + 梯度 / sample） | 1.39 / 0.77 / 1.3–1.5 | 1.35 / 0.78 / 1.3–1.5 | 不变 |
| 带噪声（DM / Circuit），CPU 与 GPU | — | 与基线相当 | 收缩规模小，不受矩阵乘法影响 |
| MPSCircuit 期望值（CPU / GPU） | 1.75–2.3 / 1.7–2.1 | 1.76–2.0 / 1.6–1.9 | 基本不变，原因见下 |
| vmap | 8–280 | 8–260 | 插件的 Python 循环，不变 |

**结论**：
- **2D 格点**：复数矩阵乘法修复后，CPU 和 GPU 上都从落后一到两个数量级变为与 PyTorch 持平；
- **其余场景**：J/P 与基线一致，没有观察到性能回退；
- **只有 Jittor 能完成的场景**：MPS 求梯度、GPU `sample` 仍然只有 Jittor 能跑。

### 修复后仍然存在的差距

1. **MPSCircuit 慢约 2 倍，主要不是计算本身的开销**。在 n = 40、χ = 64、只求期望值的条件下做了分析：
   - GPU：墙钟 729 ms，其中 Jittor 算子时间只有 56 ms（6361 次 kernel 启动）。其余开销包括：
     - 534 次 `.item()` 主机同步，合计 126 ms；
     - QR/SVD 经 CuPy 的 cusolver 往返实现，按 tottime 合计约 160 ms：`cungqr` 36、`cgesvd` 33、`copyto` 34、`astype` 26、`qr` 封装 36 ms；
     - TensorNetwork 和 TensorCircuit 的 Python 开销。
   - CPU：墙钟 423 ms，Jittor 算子只占 4 ms。
   - 534 次 `.item()` **全部来自插件**：`_qr_matrix` 在输入不是 stop-grad 时会检查 R 的对角线是否秩亏（`backend.py:210`）。Jittor 的 Var 默认会跟踪梯度，所以只做前向计算时也会触发这次同步。
   - 新核心已经修好了 `jt.Function` 的二阶导，因此可以考虑让秩亏 QR 一律走正则化反向，去掉这次同步。但新旧核心的包版本都是 `2.0.0`，插件无法区分，需要等核心版本确定后再改，已记入 core-gaps §5。
2. **CPU 上 float32 矩阵乘法没有变化**：这次修复只覆盖复数。在没有 cmake 的节点上，float32 2048³ 仍需 6.29 s，PyTorch 只要 14.7 ms。TensorCircuit 的计算基本都是复数，所以官方基准不受影响。
3. **一个 CPU 复数矩阵乘法的形状仍然较慢**：complex64 64×64 @ 64×16384 需要 15.6 ms，PyTorch 只要 2.5 ms；其他形状都已与 PyTorch 持平（2048³ 为 53.5 ms 对 55.4 ms）。
4. **GPU 峰值显存**：
   - 1D `state()` n = 26：7.7 GiB，PyTorch 4.6 GiB（基线为 8.7 GiB）；
   - 2D n = 20 + 梯度：16.5 GiB，PyTorch 8.7 GiB（基线为 12.7 GiB）。

   修复后，2D 求梯度的显存反而更高，原因尚未分析。
5. **这次运行的缺陷**：每个维度第一轮的第一次 Jittor 运行都因 Jittor 重建 `jit_utils` 后主动退出而丢失（共 9 次）。这些组合只有第二轮的数据，无法检查漂移。`grid.py` 已改为遇到这种情况时自动重试一次（CPU vmap 作业已经用上）。

### 矩阵乘法微基准（qh11，空闲，16 核 + RTX 4090；`jittor-performance-report.md` 中的 `bench_matmul.py`）

| 形状与类型 | 基线 Jittor | 新 Jittor | PyTorch |
| --- | --- | --- | --- |
| GPU complex64 2048³ | 60.4 ms | **1.48 ms** | 1.45 ms |
| GPU complex64 1024³ | 3.68 ms | **0.219 ms** | 0.197 ms |
| GPU complex128 2048³ | 117.7 ms | **56.1 ms** | 59.0 ms |
| CPU complex64 2048³ | 6.12 s | **53.5 ms** | 55.4 ms |
| CPU complex128 2048³ | 6.13 s | **107.7 ms** | 115.7 ms |
| CPU complex64 64×64 @ 64×16384 | 41.1 ms | 15.6 ms | 2.49 ms |
| CPU float32 2048³ | 6.28 s | 6.29 s | 14.7 ms |

## 2026-10-15 基线（`659e6a47`）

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

## 完整数据（2026-10-15 基线）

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

## 完整数据（2026-10-16 复测，`7512faf8b`）

### 与基线的对比（稳态）

新运行：`official-7512-20261016`；基线运行：`official-20261015b`。

各列均为稳态时间（第一次之后各次调用的中位数，两轮取中位数）。加速 = 基线 Jittor ÷ 新 Jittor；J/P = Jittor ÷ 同一运行的 PyTorch，< 1 表示 Jittor 更快。

### CPU · circuit1d

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1d-exps-g0 | 10 | 30.0 ms | 29.4 ms | 1.02 | 21.7 ms | 1.36 | 1.39 | ok |
| 1d-exps-g0 | 14 | 41.9 ms | 41.3 ms | 1.02 | 30.6 ms | 1.35 | 1.37 | ok |
| 1d-exps-g0 | 18 | 55.6 ms | 53.8 ms | 1.03 | 40.4 ms | 1.33 | 1.39 | ok |
| 1d-exps-g0 | 22 | 68.7 ms | 67.6 ms | 1.02 | 49.8 ms | 1.36 | 1.39 | ok |
| 1d-exps-g1 | 10 | 36.1 ms | 38.4 ms | 0.94 | 46.7 ms | 0.82 | 0.77 | ok |
| 1d-exps-g1 | 14 | 50.6 ms | 52.5 ms | 0.96 | 67.7 ms | 0.78 | 0.75 | ok |
| 1d-exps-g1 | 18 | 66.4 ms | 66.5 ms | 1.00 | 87.0 ms | 0.76 | 0.77 | ok |
| 1d-exps-g1 | 22 | 82.4 ms | 82.2 ms | 1.00 | 105.7 ms | 0.78 | 0.79 | ok |
| 1d-sample-g0 | 10 | 263.8 ms | 255.2 ms | 1.03 | 172.7 ms | 1.48 | 1.53 | shape ok (random) |
| 1d-sample-g0 | 14 | 530.6 ms | 515.4 ms | 1.03 | 400.7 ms | 1.29 | 1.32 | shape ok (random) |
| 1d-sample-g0 | 18 | 921.2 ms | 880.9 ms | 1.05 | 639.0 ms | 1.38 | 1.46 | shape ok (random) |
| 1d-sample-g0 | 22 | 1.46 s | 1.33 s | 1.10 | 988.3 ms | 1.35 | 1.51 | shape ok (random) |
| 1d-state-g0 | 10 | 19.1 ms | 18.0 ms | 1.06 | 12.5 ms | 1.44 | 1.51 | ok |
| 1d-state-g0 | 14 | 32.4 ms | 29.1 ms | 1.11 | 18.7 ms | 1.55 | 1.75 | ok |
| 1d-state-g0 | 18 | 67.5 ms | 40.1 ms | 1.68 | 24.9 ms | 1.61 | 2.71 | ok |
| 1d-state-g0 | 22 | 488.5 ms | 78.0 ms | 6.26 | 52.1 ms | 1.50 | 9.47 | ok |

### CPU · circuit2d

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2d-exps-g0 | 12 | 104.4 ms | 58.2 ms | 1.80 | 38.9 ms | 1.49 | 2.66 | ok |
| 2d-exps-g0 | 20 | 167.17 s | 2.32 s | 72.17 | 2.08 s | 1.11 | 80.33 | ok |
| 2d-exps-g1 | 12 | 176.3 ms | 69.1 ms | 2.55 | 80.5 ms | 0.86 | 2.19 | ok |
| 2d-exps-g1 | 20 | timeout | 5.83 s | — | 5.84 s | 1.00 | — | ok |

### CPU · mps

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mps-chi16-g0 | 20 | 203.9 ms | 204.1 ms | 1.00 | 116.6 ms | 1.75 | 1.75 | ok |
| mps-chi16-g0 | 40 | 520.2 ms | 465.8 ms | 1.12 | 230.9 ms | 2.02 | 2.30 | ok |
| mps-chi16-g1 | 20 | 742.8 ms | 717.2 ms | 1.04 | error | — | — | — |
| mps-chi16-g1 | 40 | 1.50 s | 1.43 s | 1.04 | error | — | — | — |
| mps-chi64-g0 | 20 | 203.4 ms | 202.8 ms | 1.00 | 115.4 ms | 1.76 | 1.77 | ok |
| mps-chi64-g0 | 40 | 515.1 ms | 460.8 ms | 1.12 | 230.7 ms | 2.00 | 2.18 | ok |
| mps-chi64-g1 | 20 | 744.1 ms | 708.0 ms | 1.05 | error | — | — | — |
| mps-chi64-g1 | 40 | 1.51 s | 1.45 s | 1.04 | error | — | — | — |

### CPU · noisy

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| circuit-amplitudedamping-g0 | 10 | 726.0 ms | 689.2 ms | 1.05 | 401.5 ms | 1.72 | 1.66 | shape ok (random) |
| circuit-amplitudedamping-g0 | 14 | 1.53 s | 1.29 s | 1.19 | 797.8 ms | 1.62 | 1.84 | shape ok (random) |
| circuit-amplitudedamping-g1 | 10 | 893.3 ms | 792.8 ms | 1.13 | 831.8 ms | 0.95 | 1.02 | shape ok (random) |
| circuit-amplitudedamping-g1 | 14 | 1.96 s | 1.74 s | 1.13 | 1.65 s | 1.05 | 1.14 | shape ok (random) |
| circuit-depolarizing-g0 | 10 | 99.1 ms | 94.4 ms | 1.05 | 50.5 ms | 1.87 | 1.68 | shape ok (random) |
| circuit-depolarizing-g0 | 14 | 138.2 ms | 130.3 ms | 1.06 | 70.4 ms | 1.85 | 1.73 | shape ok (random) |
| circuit-depolarizing-g1 | 10 | 106.6 ms | 100.3 ms | 1.06 | 90.6 ms | 1.11 | 1.04 | shape ok (random) |
| circuit-depolarizing-g1 | 14 | 147.2 ms | 134.0 ms | 1.10 | 129.0 ms | 1.04 | 1.04 | shape ok (random) |
| dm-amplitudedamping-g0 | 6 | 41.9 ms | 33.9 ms | 1.24 | 24.6 ms | 1.38 | 1.44 | shape ok (random) |
| dm-amplitudedamping-g0 | 8 | 57.0 ms | 47.5 ms | 1.20 | 33.3 ms | 1.43 | 1.46 | shape ok (random) |
| dm-amplitudedamping-g0 | 10 | 68.7 ms | 57.7 ms | 1.19 | 41.9 ms | 1.38 | 1.40 | shape ok (random) |
| dm-amplitudedamping-g1 | 6 | 47.2 ms | 36.6 ms | 1.29 | 41.6 ms | 0.88 | 0.96 | shape ok (random) |
| dm-amplitudedamping-g1 | 8 | 62.7 ms | 49.6 ms | 1.26 | 56.4 ms | 0.88 | 0.93 | shape ok (random) |
| dm-amplitudedamping-g1 | 10 | 78.4 ms | 62.4 ms | 1.26 | 72.3 ms | 0.86 | 0.93 | shape ok (random) |
| dm-depolarizing-g0 | 6 | 41.2 ms | 34.0 ms | 1.21 | 24.3 ms | 1.40 | 1.43 | shape ok (random) |
| dm-depolarizing-g0 | 8 | 56.2 ms | 46.3 ms | 1.21 | 32.7 ms | 1.42 | 1.44 | shape ok (random) |
| dm-depolarizing-g0 | 10 | 67.3 ms | 57.5 ms | 1.17 | 41.3 ms | 1.39 | 1.37 | shape ok (random) |
| dm-depolarizing-g1 | 6 | 46.3 ms | 37.5 ms | 1.23 | 42.0 ms | 0.89 | 0.94 | shape ok (random) |
| dm-depolarizing-g1 | 8 | 62.8 ms | 50.1 ms | 1.25 | 56.7 ms | 0.88 | 0.94 | shape ok (random) |
| dm-depolarizing-g1 | 10 | 77.3 ms | 62.3 ms | 1.24 | 71.2 ms | 0.88 | 0.91 | shape ok (random) |

### CPU · vmap

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vmap-b16-g0 | 10 | 511.1 ms | 509.9 ms | 1.00 | 29.8 ms | 17.14 | 20.50 | ok |
| vmap-b16-g0 | 14 | 728.9 ms | 712.2 ms | 1.02 | 42.3 ms | 16.86 | 20.39 | ok |
| vmap-b16-g1 | 10 | 686.3 ms | 610.8 ms | 1.12 | 63.0 ms | 9.70 | 12.95 | ok |
| vmap-b16-g1 | 14 | 972.6 ms | 903.7 ms | 1.08 | 89.5 ms | 10.09 | 12.76 | ok |
| vmap-b256-g0 | 10 | 9.88 s | 9.54 s | 1.04 | 39.7 ms | 240.59 | 281.91 | ok |
| vmap-b256-g0 | 14 | 14.15 s | 14.00 s | 1.01 | 57.6 ms | 243.05 | 273.18 | ok |
| vmap-b256-g1 | 10 | 13.44 s | 12.22 s | 1.10 | 84.7 ms | 144.21 | 180.80 | ok |
| vmap-b256-g1 | 14 | 18.81 s | 17.25 s | 1.09 | 123.3 ms | 139.97 | 172.89 | ok |

### CUDA · circuit1d

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1d-exps-g0 | 16 | 51.4 ms | 58.8 ms | 0.87 | 77.4 ms | 0.76 | 0.79 | ok |
| 1d-exps-g0 | 20 | 65.8 ms | 75.5 ms | 0.87 | 97.6 ms | 0.77 | 0.80 | ok |
| 1d-exps-g0 | 24 | 80.1 ms | 92.0 ms | 0.87 | 118.6 ms | 0.78 | 0.81 | ok |
| 1d-exps-g0 | 26 | 87.0 ms | 99.9 ms | 0.87 | 129.0 ms | 0.77 | 0.80 | ok |
| 1d-exps-g1 | 16 | 64.8 ms | 76.4 ms | 0.85 | 149.6 ms | 0.51 | 0.49 | ok |
| 1d-exps-g1 | 20 | 82.0 ms | 98.1 ms | 0.84 | 187.4 ms | 0.52 | 0.50 | ok |
| 1d-exps-g1 | 24 | 99.5 ms | 119.1 ms | 0.84 | 226.7 ms | 0.53 | 0.50 | ok |
| 1d-exps-g1 | 26 | 108.8 ms | 128.0 ms | 0.85 | 244.8 ms | 0.52 | 0.51 | ok |
| 1d-sample-g0 | 16 | 757.3 ms | 800.5 ms | 0.95 | error | — | — | — |
| 1d-sample-g0 | 20 | 1.18 s | 1.28 s | 0.93 | error | — | — | — |
| 1d-sample-g0 | 24 | 2.06 s | 1.80 s | 1.15 | error | — | — | — |
| 1d-sample-g0 | 26 | 2.59 s | 2.25 s | 1.15 | error | — | — | — |
| 1d-state-g0 | 16 | 32.1 ms | 37.5 ms | 0.86 | 46.9 ms | 0.80 | 0.80 | ok |
| 1d-state-g0 | 20 | 40.2 ms | 47.2 ms | 0.85 | 60.3 ms | 0.78 | 0.80 | ok |
| 1d-state-g0 | 24 | 53.9 ms | 58.3 ms | 0.92 | 73.0 ms | 0.80 | 0.88 | ok |
| 1d-state-g0 | 26 | 70.6 ms | 66.8 ms | 1.06 | 82.9 ms | 0.81 | 1.01 | ok |

### CUDA · circuit2d

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2d-exps-g0 | 12 | 49.9 ms | 57.0 ms | 0.87 | 70.5 ms | 0.81 | 0.81 | ok |
| 2d-exps-g0 | 20 | 2.24 s | 145.9 ms | 15.36 | 168.6 ms | 0.87 | 15.16 | ok |
| 2d-exps-g1 | 12 | 60.5 ms | 67.6 ms | 0.90 | 128.9 ms | 0.52 | 0.53 | ok |
| 2d-exps-g1 | 20 | 8.66 s | 325.4 ms | 26.62 | 314.7 ms | 1.03 | 30.47 | ok |

### CUDA · mps

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mps-chi16-g0 | 20 | 310.8 ms | 338.1 ms | 0.92 | 207.3 ms | 1.63 | 1.69 | ok |
| mps-chi16-g0 | 40 | 810.2 ms | 804.5 ms | 1.01 | 432.9 ms | 1.86 | 2.14 | ok |
| mps-chi16-g1 | 20 | 6.99 s | 3.34 s | 2.09 | error | — | — | — |
| mps-chi16-g1 | 40 | 2.60 s | 2.90 s | 0.90 | error | — | — | — |
| mps-chi64-g0 | 20 | 308.9 ms | 354.0 ms | 0.87 | 207.6 ms | 1.70 | 1.68 | ok |
| mps-chi64-g0 | 40 | 815.5 ms | 795.5 ms | 1.03 | 442.6 ms | 1.80 | 2.14 | ok |
| mps-chi64-g1 | 20 | 1.21 s | 1.34 s | 0.90 | error | — | — | — |
| mps-chi64-g1 | 40 | 2.53 s | 2.80 s | 0.90 | error | — | — | — |

### CUDA · noisy

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| circuit-amplitudedamping-g0 | 14 | 1.89 s | 1.51 s | 1.25 | 1.84 s | 0.82 | 1.14 | shape ok (random) |
| circuit-amplitudedamping-g0 | 18 | 3.57 s | 2.83 s | 1.26 | 2.99 s | 0.95 | 1.35 | shape ok (random) |
| circuit-amplitudedamping-g1 | 14 | 2.53 s | 4.28 s | 0.59 | 3.20 s | 1.34 | 0.86 | shape ok (random) |
| circuit-amplitudedamping-g1 | 18 | 4.03 s | 4.09 s | 0.99 | 5.33 s | 0.77 | 0.85 | shape ok (random) |
| circuit-depolarizing-g0 | 14 | 167.9 ms | 179.3 ms | 0.94 | 206.2 ms | 0.87 | 0.91 | shape ok (random) |
| circuit-depolarizing-g0 | 18 | 217.8 ms | 240.3 ms | 0.91 | 267.1 ms | 0.90 | 0.92 | shape ok (random) |
| circuit-depolarizing-g1 | 14 | 178.8 ms | 201.5 ms | 0.89 | 314.2 ms | 0.64 | 0.63 | shape ok (random) |
| circuit-depolarizing-g1 | 18 | 230.9 ms | 261.4 ms | 0.88 | 410.4 ms | 0.64 | 0.64 | shape ok (random) |
| dm-amplitudedamping-g0 | 8 | 50.7 ms | 56.2 ms | 0.90 | 79.0 ms | 0.71 | 0.73 | shape ok (random) |
| dm-amplitudedamping-g0 | 10 | 66.4 ms | 74.1 ms | 0.90 | 98.2 ms | 0.75 | 0.76 | shape ok (random) |
| dm-amplitudedamping-g0 | 12 | 80.5 ms | 88.8 ms | 0.91 | 119.0 ms | 0.75 | 0.77 | shape ok (random) |
| dm-amplitudedamping-g1 | 8 | 58.1 ms | 65.7 ms | 0.88 | 120.4 ms | 0.55 | 0.52 | shape ok (random) |
| dm-amplitudedamping-g1 | 10 | 75.0 ms | 78.7 ms | 0.95 | 145.9 ms | 0.54 | 0.54 | shape ok (random) |
| dm-amplitudedamping-g1 | 12 | 89.6 ms | 100.8 ms | 0.89 | 173.7 ms | 0.58 | 0.54 | shape ok (random) |
| dm-depolarizing-g0 | 8 | 51.8 ms | 57.7 ms | 0.90 | 76.9 ms | 0.75 | 0.75 | shape ok (random) |
| dm-depolarizing-g0 | 10 | 66.4 ms | 71.8 ms | 0.93 | 102.2 ms | 0.70 | 0.77 | shape ok (random) |
| dm-depolarizing-g0 | 12 | 79.7 ms | 88.4 ms | 0.90 | 123.6 ms | 0.71 | 0.76 | shape ok (random) |
| dm-depolarizing-g1 | 8 | 57.9 ms | 65.1 ms | 0.89 | 121.5 ms | 0.54 | 0.53 | shape ok (random) |
| dm-depolarizing-g1 | 10 | 74.1 ms | 83.7 ms | 0.89 | 149.1 ms | 0.56 | 0.54 | shape ok (random) |
| dm-depolarizing-g1 | 12 | 89.7 ms | 102.3 ms | 0.88 | 183.3 ms | 0.56 | 0.54 | shape ok (random) |

### CUDA · vmap

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vmap-b16-g0 | 10 | 561.7 ms | 573.0 ms | 0.98 | 53.8 ms | 10.64 | 11.63 | ok |
| vmap-b16-g0 | 14 | 789.3 ms | 850.0 ms | 0.93 | 79.0 ms | 10.76 | 11.52 | ok |
| vmap-b16-g1 | 10 | 748.7 ms | 781.7 ms | 0.96 | 102.2 ms | 7.65 | 7.83 | ok |
| vmap-b16-g1 | 14 | 1.13 s | 1.15 s | 0.98 | 145.6 ms | 7.89 | 8.47 | ok |
| vmap-b256-g0 | 10 | 13.51 s | 14.17 s | 0.95 | 54.4 ms | 260.33 | 278.72 | ok |
| vmap-b256-g0 | 14 | 19.14 s | 19.65 s | 0.97 | 77.5 ms | 253.72 | 274.79 | ok |
| vmap-b256-g1 | 10 | 17.08 s | 17.50 s | 0.98 | 99.7 ms | 175.49 | 183.79 | ok |
| vmap-b256-g1 | 14 | 24.06 s | 24.84 s | 0.97 | 138.0 ms | 180.01 | 180.04 | ok |

### 本次运行的完整记录

运行目录：`jittor-lab/_state/perf/official-7512-20261016`；节点：cscg-qh04, cscg-qh07, cscg-qh09, cscg-qh10, cscg-qh11, cscg-qh15；作业：28479, 28480, 28481, 28482, 28483, 28484, 28485, 28486, 28487, 28488

构造 = 官方 Construction time（第一次调用）；官方迭代 = 官方 Iteration time（之后各次的平均）；稳态 = 第一次之后各次调用耗时的中位数（启动器逐次记录，含设备同步）。两轮取中位数；⚠ 表示两轮稳态相差超过 10%；J/P < 1 表示 Jittor 更快。

### CPU · circuit1d

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1d-exps-g0 | 10 | 839.3 ms | 88.9 ms | 29.4 ms | 40.5 ms | 21.7 ms | 21.7 ms | 1.36 | 4.10 | ok |
| 1d-exps-g0 | 14 | 356.8 ms | 46.6 ms | 41.3 ms | 37.2 ms | 38.1 ms | 30.6 ms | 1.35 | 1.22 | ok |
| 1d-exps-g0 | 18 | 372.9 ms | 62.7 ms | 53.8 ms | 65.3 ms | 47.2 ms | 40.4 ms | 1.33 | 1.33 | ok |
| 1d-exps-g0 | 22 | 386.5 ms | 81.1 ms | 67.6 ms | 54.2 ms | 63.5 ms | 49.8 ms | 1.36 | 1.28 | ok |
| 1d-exps-g1 | 10 | 1.11 s | 39.2 ms | 38.4 ms | 741.8 ms | 46.8 ms | 46.7 ms | 0.82 | 0.84 | ok |
| 1d-exps-g1 | 14 | 433.1 ms | 54.1 ms | 52.5 ms | 656.2 ms | 77.4 ms | 67.7 ms | 0.78 | 0.70 | ok |
| 1d-exps-g1 | 18 | 457.6 ms | 71.5 ms | 66.5 ms | 676.1 ms | 95.7 ms | 87.0 ms | 0.76 | 0.75 | ok |
| 1d-exps-g1 | 22 | 473.7 ms | 93.1 ms | 82.2 ms | 688.8 ms | 113.4 ms | 105.7 ms | 0.78 | 0.82 | ok |
| 1d-sample-g0 | 10 | 3.46 s | 258.3 ms | 255.2 ms | 198.3 ms | 191.5 ms | 172.7 ms | 1.48 | 1.35 | shape ok (random) |
| 1d-sample-g0 | 14 | 902.6 ms | 528.2 ms | 515.4 ms | 418.0 ms | 387.7 ms | 400.7 ms | 1.29 | 1.36 | shape ok (random) |
| 1d-sample-g0 | 18 | 1.26 s | 895.6 ms | 880.9 ms | 718.1 ms | 650.2 ms | 639.0 ms | 1.38 | 1.38 | shape ok (random) |
| 1d-sample-g0 | 22 | 1.72 s | 1.36 s | 1.33 s | 1.05 s | 999.8 ms | 988.3 ms | 1.35 | 1.36 | shape ok (random) |
| 1d-state-g0 | 10 | 1.13 s | 17.9 ms | 18.0 ms | 26.8 ms | 13.0 ms | 12.5 ms | 1.44 | 1.38 | ok |
| 1d-state-g0 | 14 | 4.71 s | 29.9 ms | 29.1 ms | 38.9 ms | 18.7 ms | 18.7 ms | 1.55 | 1.60 | ok |
| 1d-state-g0 | 18 | 838.1 ms | 44.4 ms | 40.1 ms | 29.5 ms | 25.7 ms | 24.9 ms | 1.61 | 1.73 | ok |
| 1d-state-g0 | 22 | 895.9 ms | 79.3 ms | 78.0 ms | 73.6 ms | 60.2 ms | 52.1 ms | 1.50 | 1.32 | ok |

### CPU · circuit2d

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2d-exps-g0 | 12 | 489.0 ms | 74.1 ms | 58.2 ms | 61.3 ms | 46.4 ms | 38.9 ms | 1.49 | 1.60 | ok |
| 2d-exps-g0 | 20 | 6.83 s | 2.38 s | 2.32 s | 2.11 s | 2.09 s | 2.08 s | 1.11 | 1.14 | ok |
| 2d-exps-g1 | 12 | 1.55 s | 76.4 ms | 69.1 ms | 809.0 ms | 91.2 ms | 80.5 ms | 0.86 | 0.84 | ok |
| 2d-exps-g1 | 20 | 6.85 s | 5.93 s | 5.83 s | 6.56 s | 5.84 s | 5.84 s | 1.00 | 1.01 | ok |

### CPU · mps

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mps-chi16-g0 | 20 | 815.6 ms | 212.6 ms | 204.1 ms | 130.0 ms | 116.9 ms | 116.6 ms | 1.75 | 1.82 | ok |
| mps-chi16-g0 | 40 | 7.07 s | 1.26 s | 465.8 ms | 231.5 ms | 232.4 ms | 230.9 ms | 2.02 | 5.44 | ok |
| mps-chi16-g1 | 20 | 3.95 s | 2.00 s | 717.2 ms | error | error | error | — | — | — |
| mps-chi16-g1 | 40 | 2.45 s | 1.81 s | 1.43 s | error | error | error | — | — | — |
| mps-chi64-g0 | 20 | 813.5 ms | 211.4 ms | 202.8 ms | 124.8 ms | 115.5 ms | 115.4 ms | 1.76 | 1.83 | ok |
| mps-chi64-g0 | 40 | 1.02 s | 523.6 ms | 460.8 ms | 246.1 ms | 233.1 ms | 230.7 ms | 2.00 | 2.25 | ok |
| mps-chi64-g1 | 20 | 1.33 s | 820.8 ms | 708.0 ms | error | error | error | — | — | — |
| mps-chi64-g1 | 40 | 1.92 s | 1.60 s | 1.45 s | error | error | error | — | — | — |

### CPU · noisy

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| circuit-amplitudedamping-g0 | 10 | 3.34 s | 695.8 ms | 689.2 ms | 500.5 ms | 429.4 ms | 401.5 ms | 1.72 | 1.62 | shape ok (random) |
| circuit-amplitudedamping-g0 | 14 | 1.93 s | 1.32 s | 1.29 s | 797.0 ms | 798.9 ms | 797.8 ms | 1.62 | 1.65 | shape ok (random) |
| circuit-amplitudedamping-g1 | 10 | 3.09 s | 1.78 s | 792.8 ms | 1.50 s | 869.9 ms | 831.8 ms | 0.95 | 2.05 | shape ok (random) |
| circuit-amplitudedamping-g1 | 14 | 2.89 s | 2.81 s | 1.74 s | 2.29 s | 1.63 s | 1.65 s | 1.05 | 1.72 | shape ok (random) |
| circuit-depolarizing-g0 | 10 | 523.6 ms | 99.2 ms | 94.4 ms | 100.8 ms | 57.9 ms | 50.5 ms | 1.87 | 1.71 | shape ok (random) |
| circuit-depolarizing-g0 | 14 | 6.47 s | 136.1 ms | 130.3 ms | 93.3 ms | 77.6 ms | 70.4 ms | 1.85 | 1.75 | shape ok (random) |
| circuit-depolarizing-g1 | 10 | 1.39 s | 106.6 ms | 100.3 ms | 799.5 ms | 99.6 ms | 90.6 ms | 1.11 | 1.07 | shape ok (random) |
| circuit-depolarizing-g1 | 14 | 839.8 ms | 141.9 ms | 134.0 ms | 750.6 ms | 137.8 ms | 129.0 ms | 1.04 | 1.03 | shape ok (random) |
| dm-amplitudedamping-g0 | 6 | 710.1 ms | 45.0 ms | 33.9 ms | 28.5 ms | 25.1 ms | 24.6 ms | 1.38 | 1.80 | shape ok (random) |
| dm-amplitudedamping-g0 | 8 | 369.7 ms | 59.4 ms | 47.5 ms | 37.2 ms | 40.4 ms | 33.3 ms | 1.43 | 1.47 | shape ok (random) |
| dm-amplitudedamping-g0 | 10 | 381.9 ms | 67.0 ms | 57.7 ms | 46.1 ms | 49.3 ms | 41.9 ms | 1.38 | 1.36 | shape ok (random) |
| dm-amplitudedamping-g1 | 6 | 394.0 ms | 51.2 ms | 36.6 ms | 624.9 ms | 41.5 ms | 41.6 ms | 0.88 | 1.23 | shape ok (random) |
| dm-amplitudedamping-g1 | 8 | 419.0 ms | 65.9 ms | 49.6 ms | 619.4 ms | 56.4 ms | 56.4 ms | 0.88 | 1.17 | shape ok (random) |
| dm-amplitudedamping-g1 | 10 | 435.5 ms | 76.9 ms | 62.4 ms | 644.0 ms | 81.7 ms | 72.3 ms | 0.86 | 0.94 | shape ok (random) |
| dm-depolarizing-g0 | 6 | 768.3 ms | 95.3 ms | 34.0 ms | 28.0 ms | 24.3 ms | 24.3 ms | 1.40 | 3.91 | shape ok (random) |
| dm-depolarizing-g0 | 8 | 2.80 s | 55.6 ms | 46.3 ms | 37.0 ms | 39.6 ms | 32.7 ms | 1.42 | 1.40 | shape ok (random) |
| dm-depolarizing-g0 | 10 | 695.2 ms | 69.5 ms | 57.5 ms | 45.5 ms | 48.4 ms | 41.3 ms | 1.39 | 1.44 | shape ok (random) |
| dm-depolarizing-g1 | 6 | 727.6 ms | 54.2 ms | 37.5 ms | 689.8 ms | 42.0 ms | 42.0 ms | 0.89 | 1.29 | shape ok (random) |
| dm-depolarizing-g1 | 8 | 409.0 ms | 64.7 ms | 50.1 ms | 621.0 ms | 56.7 ms | 56.7 ms | 0.88 | 1.14 | shape ok (random) |
| dm-depolarizing-g1 | 10 | 439.1 ms | 78.2 ms | 62.3 ms | 662.3 ms | 80.5 ms | 71.2 ms | 0.88 | 0.97 | shape ok (random) |

### CPU · vmap

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vmap-b16-g0 | 10 | 3.16 s | 512.8 ms | 509.9 ms | 567.1 ms | 30.8 ms | 29.8 ms | 17.14 | 16.64 | ok |
| vmap-b16-g0 | 14 | 1.06 s | 740.3 ms | 712.2 ms | 592.2 ms | 42.9 ms | 42.3 ms | 16.86 | 17.27 | ok |
| vmap-b16-g1 | 10 | 2.08 s | 643.5 ms | 610.8 ms | 619.1 ms | 63.0 ms | 63.0 ms | 9.70 | 10.22 | ok |
| vmap-b16-g1 | 14 | 1.79 s | 1.01 s | 903.7 ms | 654.7 ms | 98.7 ms | 89.5 ms | 10.09 | 10.28 | ok |
| vmap-b256-g0 | 10 | 12.84 s | 9.93 s | 9.54 s | 666.3 ms | 40.3 ms | 39.7 ms | 240.59 | 246.33 | ok |
| vmap-b256-g0 | 14 | 15.84 s | 14.49 s | 14.00 s | 682.5 ms | 57.4 ms | 57.6 ms | 243.05 | 252.44 | ok |
| vmap-b256-g1 | 10 | 16.52 s | 12.93 s | 12.22 s | 745.4 ms | 86.5 ms | 84.7 ms | 144.21 | 149.56 | ok |
| vmap-b256-g1 | 14 | 19.90 s | 18.37 s | 17.25 s | 786.8 ms | 133.4 ms | 123.3 ms | 139.97 | 137.69 | ok |

### CUDA · circuit1d

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1d-exps-g0 | 16 | 2.85 s | 295.1 ms | 58.8 ms | 163.7 ms | 84.0 ms | 77.4 ms | 0.76 | 3.51 | 412 MiB / 480 MiB | ok |
| 1d-exps-g0 | 20 | 370.6 ms | 88.9 ms | 75.5 ms | 183.0 ms | 104.1 ms | 97.6 ms | 0.77 | 0.85 | 412 MiB / 480 MiB | ok |
| 1d-exps-g0 | 24 | 369.0 ms | 111.0 ms | 92.0 ms | 203.8 ms | 132.8 ms | 118.6 ms | 0.78 | 0.84 | 412 MiB / 480 MiB | ok |
| 1d-exps-g0 | 26 | 381.8 ms | 117.8 ms | 99.9 ms | 212.6 ms | 143.9 ms | 129.0 ms | 0.77 | 0.82 | 412 MiB / 480 MiB | ok |
| 1d-exps-g1 | 16 | 5.19 s | 82.7 ms | 76.4 ms | 1.05 s | 158.9 ms | 149.6 ms | 0.51 | 0.52 | 412 MiB / 488 MiB | ok |
| 1d-exps-g1 | 20 | 553.3 ms | 104.3 ms | 98.1 ms | 995.7 ms | 196.3 ms | 187.4 ms | 0.52 | 0.53 | 414 MiB / 488 MiB | ok |
| 1d-exps-g1 | 24 | 573.6 ms | 131.8 ms | 119.1 ms | 1.03 s | 235.3 ms | 226.7 ms | 0.53 | 0.56 | 414 MiB / 490 MiB | ok |
| 1d-exps-g1 | 26 | 590.7 ms | 140.1 ms | 128.0 ms | 1.08 s | 263.3 ms | 244.8 ms | 0.52 | 0.53 | 414 MiB / 490 MiB | ok |
| 1d-sample-g0 | 16 | 7.65 s | 807.2 ms | 800.5 ms | error | error | error | — | — | 416 MiB / — | — |
| 1d-sample-g0 | 20 | 1.79 s | 1.31 s | 1.28 s | error | error | error | — | — | 420 MiB / — | — |
| 1d-sample-g0 | 24 | 2.34 s | 1.82 s | 1.80 s | error | error | error | — | — | 426 MiB / — | — |
| 1d-sample-g0 | 26 | 2.79 s | 3.19 s | 2.25 s | error | error | error | — | — | 430 MiB / — | — |
| 1d-state-g0 | 16 | 298.1 ms | 41.8 ms | 37.5 ms | 163.3 ms | 46.7 ms | 46.9 ms | 0.80 | 0.90 | 416 MiB / 484 MiB | ok |
| 1d-state-g0 | 20 | 8.47 s | 51.4 ms | 47.2 ms | 149.4 ms | 67.1 ms | 60.3 ms | 0.78 | 0.77 | 598 MiB / 540 MiB | ok |
| 1d-state-g0 | 24 | 2.75 s | 62.6 ms | 58.3 ms | 156.6 ms | 79.7 ms | 73.0 ms | 0.80 | 0.79 | 2698 MiB / 1782 MiB | ok |
| 1d-state-g0 | 26 | 2.93 s | 71.2 ms | 66.8 ms | 168.4 ms | 89.4 ms | 82.9 ms | 0.81 | 0.80 | 7660 MiB / 4644 MiB | ok |

### CUDA · circuit2d

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2d-exps-g0 | 12 | 416.3 ms | 69.3 ms | 57.0 ms | 184.6 ms | 75.8 ms | 70.5 ms | 0.81 | 0.91 | 426 MiB / 484 MiB | ok |
| 2d-exps-g0 | 20 | 17.94 s | 159.3 ms | 145.9 ms | 247.7 ms | 181.4 ms | 168.6 ms | 0.87 | 0.88 | 7446 MiB / 5980 MiB | ok |
| 2d-exps-g1 | 12 | 6.74 s | 73.5 ms | 67.6 ms | 925.4 ms | 136.9 ms | 128.9 ms | 0.52 | 0.54 | 450 MiB / 502 MiB | ok |
| 2d-exps-g1 | 20 | 3.18 s | 338.8 ms | 325.4 ms | 1.08 s | 333.0 ms | 314.7 ms | 1.03 | 1.02 | 16522 MiB / 8656 MiB | ok |

### CUDA · mps

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mps-chi16-g0 | 20 | 1.54 s | 351.0 ms | 338.1 ms | 391.9 ms | 206.4 ms | 207.3 ms | 1.63 | 1.70 | 460 MiB / 512 MiB | ok |
| mps-chi16-g0 | 40 | 25.32 s | 5.11 s | 804.5 ms | 530.7 ms | 429.2 ms | 432.9 ms | 1.86 | 11.91 | 478 MiB / 512 MiB | ok |
| mps-chi16-g1 | 20 | 26.57 s | 21.21 s | 3.34 s ⚠ | error | error | error | — | — | 524 MiB / — | — |
| mps-chi16-g1 | 40 | 6.33 s | 3.99 s | 2.90 s | error | error | error | — | — | 610 MiB / — | — |
| mps-chi64-g0 | 20 | 1.54 s | 358.9 ms | 354.0 ms | 328.4 ms | 206.9 ms | 207.6 ms | 1.70 | 1.73 | 462 MiB / 512 MiB | ok |
| mps-chi64-g0 | 40 | 1.98 s | 995.7 ms | 795.5 ms ⚠ | 540.3 ms | 441.6 ms | 442.6 ms | 1.80 | 2.25 | 478 MiB / 512 MiB | ok |
| mps-chi64-g1 | 20 | 3.20 s | 1.63 s | 1.34 s | error | error | error | — | — | 524 MiB / — | — |
| mps-chi64-g1 | 40 | 4.08 s | 3.11 s | 2.80 s | error | error | error | — | — | 610 MiB / — | — |

### CUDA · noisy

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| circuit-amplitudedamping-g0 | 14 | 11.27 s | 1.55 s | 1.51 s ⚠ | 2.02 s | 1.85 s | 1.84 s ⚠ | 0.82 | 0.84 | 422 MiB / 480 MiB | shape ok (random) |
| circuit-amplitudedamping-g0 | 18 | 3.40 s | 5.37 s | 2.83 s | 3.09 s | 2.98 s | 2.99 s | 0.95 | 1.80 | 430 MiB / 480 MiB | shape ok (random) |
| circuit-amplitudedamping-g1 | 14 | 21.81 s | 6.62 s | 4.28 s ⚠ | 4.16 s | 3.19 s | 3.20 s | 1.34 | 2.07 | 446 MiB / 494 MiB | shape ok (random) |
| circuit-amplitudedamping-g1 | 18 | 6.94 s | 4.78 s | 4.09 s | 6.38 s | 5.32 s | 5.33 s | 0.77 | 0.90 | 466 MiB / 498 MiB | shape ok (random) |
| circuit-depolarizing-g0 | 14 | 845.0 ms | 190.6 ms | 179.3 ms | 444.4 ms | 211.3 ms | 206.2 ms ⚠ | 0.87 | 0.90 | 416 MiB / 480 MiB | shape ok (random) |
| circuit-depolarizing-g0 | 18 | 19.80 s | 253.7 ms | 240.3 ms ⚠ | 415.8 ms | 280.9 ms | 267.1 ms ⚠ | 0.90 | 0.90 | 418 MiB / 482 MiB | shape ok (random) |
| circuit-depolarizing-g1 | 14 | 5.54 s | 210.3 ms | 201.5 ms | 1.11 s | 323.0 ms | 314.2 ms | 0.64 | 0.65 | 418 MiB / 488 MiB | shape ok (random) |
| circuit-depolarizing-g1 | 18 | 3.05 s | 270.9 ms | 261.4 ms | 1.34 s | 419.7 ms | 410.4 ms | 0.64 | 0.65 | 420 MiB / 490 MiB | shape ok (random) |
| dm-amplitudedamping-g0 | 8 | 2.53 s | 68.1 ms | 56.2 ms ⚠ | 169.2 ms | 85.5 ms | 79.0 ms ⚠ | 0.71 | 0.80 | 410 MiB / 480 MiB | shape ok (random) |
| dm-amplitudedamping-g0 | 10 | 476.1 ms | 88.0 ms | 74.1 ms ⚠ | 187.8 ms | 105.1 ms | 98.2 ms ⚠ | 0.75 | 0.84 | 412 MiB / 480 MiB | shape ok (random) |
| dm-amplitudedamping-g0 | 12 | 481.3 ms | 105.6 ms | 88.8 ms | 202.6 ms | 124.7 ms | 119.0 ms ⚠ | 0.75 | 0.85 | 412 MiB / 480 MiB | shape ok (random) |
| dm-amplitudedamping-g1 | 8 | 581.0 ms | 68.9 ms | 65.7 ms | 848.8 ms | 119.9 ms | 120.4 ms | 0.55 | 0.58 | 412 MiB / 490 MiB | shape ok (random) |
| dm-amplitudedamping-g1 | 10 | 628.3 ms | 84.5 ms | 78.7 ms | 875.5 ms | 154.4 ms | 145.9 ms | 0.54 | 0.55 | 412 MiB / 488 MiB | shape ok (random) |
| dm-amplitudedamping-g1 | 12 | 640.8 ms | 119.3 ms | 100.8 ms | 929.2 ms | 183.5 ms | 173.7 ms | 0.58 | 0.65 | 414 MiB / 490 MiB | shape ok (random) |
| dm-depolarizing-g0 | 8 | 2.74 s | 69.5 ms | 57.7 ms ⚠ | 161.6 ms | 83.5 ms | 76.9 ms ⚠ | 0.75 | 0.83 | 410 MiB / 480 MiB | shape ok (random) |
| dm-depolarizing-g0 | 10 | 447.0 ms | 84.8 ms | 71.8 ms ⚠ | 187.8 ms | 108.5 ms | 102.2 ms | 0.70 | 0.78 | 412 MiB / 480 MiB | shape ok (random) |
| dm-depolarizing-g0 | 12 | 450.4 ms | 105.8 ms | 88.4 ms | 239.6 ms | 127.9 ms | 123.6 ms | 0.71 | 0.83 | 412 MiB / 480 MiB | shape ok (random) |
| dm-depolarizing-g1 | 8 | 2.70 s | 70.1 ms | 65.1 ms ⚠ | 861.6 ms | 121.3 ms | 121.5 ms | 0.54 | 0.58 | 412 MiB / 490 MiB | shape ok (random) |
| dm-depolarizing-g1 | 10 | 642.0 ms | 87.8 ms | 83.7 ms | 855.6 ms | 156.5 ms | 149.1 ms ⚠ | 0.56 | 0.56 | 412 MiB / 490 MiB | shape ok (random) |
| dm-depolarizing-g1 | 12 | 618.7 ms | 316.2 ms | 102.3 ms | 933.6 ms | 191.9 ms | 183.3 ms ⚠ | 0.56 | 1.65 | 414 MiB / 490 MiB | shape ok (random) |

### CUDA · vmap

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vmap-b16-g0 | 10 | 845.4 ms | 587.6 ms | 573.0 ms | 1.01 s | 53.9 ms | 53.8 ms ⚠ | 10.64 | 10.90 | 418 MiB / 480 MiB | ok |
| vmap-b16-g0 | 14 | 9.15 s | 879.7 ms | 850.0 ms | 837.7 ms | 87.6 ms | 79.0 ms | 10.76 | 10.04 | 422 MiB / 482 MiB | ok |
| vmap-b16-g1 | 10 | 7.84 s | 806.9 ms | 781.7 ms ⚠ | 851.3 ms | 102.4 ms | 102.2 ms | 7.65 | 7.88 | 432 MiB / 490 MiB | ok |
| vmap-b16-g1 | 14 | 3.73 s | 1.44 s | 1.15 s | 947.2 ms | 154.8 ms | 145.6 ms | 7.89 | 9.28 | 442 MiB / 492 MiB | ok |
| vmap-b256-g0 | 10 | 32.65 s | 14.58 s | 14.17 s | 824.8 ms | 54.8 ms | 54.4 ms ⚠ | 260.33 | 266.05 | 566 MiB / 502 MiB | ok |
| vmap-b256-g0 | 14 | 20.09 s | 20.08 s | 19.65 s | 820.2 ms | 86.2 ms | 77.5 ms | 253.72 | 233.00 | 634 MiB / 518 MiB | ok |
| vmap-b256-g1 | 10 | 31.18 s | 18.24 s | 17.50 s | 856.4 ms | 99.2 ms | 99.7 ms | 175.49 | 183.74 | 772 MiB / 528 MiB | ok |
| vmap-b256-g1 | 14 | 32.22 s | 25.86 s | 24.84 s | 926.0 ms | 148.3 ms | 138.0 ms | 180.01 | 174.36 | 926 MiB / 552 MiB | ok |

### 失败、超时或不支持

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

## 完整数据（2026-10-25 复测，`1a2366b4a` + 插件改动）

### 与 10-16 复测的对比（稳态）

新运行：`official-1a23-plugin-20261025`；基线运行：`official-7512-20261016`。

各列均为稳态时间（第一次之后各次调用的中位数，两轮取中位数）。加速 = 基线 Jittor ÷ 新 Jittor；J/P = Jittor ÷ 同一运行的 PyTorch，< 1 表示 Jittor 更快。

#### CPU · circuit1d

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1d-exps-g0 | 10 | 29.4 ms | 29.5 ms | 1.00 | 21.1 ms | 1.40 | 1.36 | ok |
| 1d-exps-g0 | 14 | 41.3 ms | 41.2 ms | 1.00 | 29.9 ms | 1.38 | 1.35 | ok |
| 1d-exps-g0 | 18 | 53.8 ms | 54.3 ms | 0.99 | 38.3 ms | 1.42 | 1.33 | ok |
| 1d-exps-g0 | 22 | 67.6 ms | 67.4 ms | 1.00 | 47.0 ms | 1.43 | 1.36 | ok |
| 1d-exps-g1 | 10 | 38.4 ms | 36.9 ms | 1.04 | 44.1 ms | 0.84 | 0.82 | ok |
| 1d-exps-g1 | 14 | 52.5 ms | 49.5 ms | 1.06 | 64.1 ms | 0.77 | 0.78 | ok |
| 1d-exps-g1 | 18 | 66.5 ms | 66.2 ms | 1.00 | 80.6 ms | 0.82 | 0.76 | ok |
| 1d-exps-g1 | 22 | 82.2 ms | 80.5 ms | 1.02 | 99.0 ms | 0.81 | 0.78 | ok |
| 1d-sample-g0 | 10 | 255.2 ms | 263.5 ms | 0.97 | 164.9 ms | 1.60 | 1.48 | shape ok (random) |
| 1d-sample-g0 | 14 | 515.4 ms | 514.5 ms | 1.00 | 392.7 ms | 1.31 | 1.29 | shape ok (random) |
| 1d-sample-g0 | 18 | 880.9 ms | 884.4 ms | 1.00 | 607.5 ms | 1.46 | 1.38 | shape ok (random) |
| 1d-sample-g0 | 22 | 1.33 s | 1.37 s | 0.97 | 953.0 ms | 1.44 | 1.35 | shape ok (random) |
| 1d-state-g0 | 10 | 18.0 ms | 17.6 ms | 1.02 | 12.9 ms | 1.37 | 1.44 | ok |
| 1d-state-g0 | 14 | 29.1 ms | 29.0 ms | 1.00 | 18.1 ms | 1.60 | 1.55 | ok |
| 1d-state-g0 | 18 | 40.1 ms | 39.9 ms | 1.01 | 25.3 ms | 1.57 | 1.61 | ok |
| 1d-state-g0 | 22 | 78.0 ms | 81.2 ms | 0.96 | 44.9 ms | 1.81 | 1.50 | ok |

#### CPU · circuit2d

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2d-exps-g0 | 12 | 58.2 ms | 57.3 ms | 1.01 | 40.6 ms | 1.41 | 1.49 | ok |
| 2d-exps-g0 | 20 | 2.32 s | 2.46 s | 0.94 | 1.72 s | 1.43 | 1.11 | ok |
| 2d-exps-g1 | 12 | 69.1 ms | 74.2 ms | 0.93 | 80.9 ms | 0.92 | 0.86 | ok |
| 2d-exps-g1 | 20 | 5.83 s | 6.10 s | 0.96 | 4.88 s | 1.25 | 1.00 | ok |

#### CPU · mps

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mps-chi16-g0 | 20 | 204.1 ms | 155.7 ms | 1.31 | 103.9 ms | 1.50 | 1.75 | ok |
| mps-chi16-g0 | 40 | 465.8 ms | 442.2 ms | 1.05 | 212.1 ms | 2.08 | 2.02 | ok |
| mps-chi16-g1 | 20 | 717.2 ms | 656.5 ms | 1.09 | error | — | — | — |
| mps-chi16-g1 | 40 | 1.43 s | 1.36 s | 1.05 | error | — | — | — |
| mps-chi64-g0 | 20 | 202.8 ms | 157.7 ms | 1.29 | 103.6 ms | 1.52 | 1.76 | ok |
| mps-chi64-g0 | 40 | 460.8 ms | 386.5 ms | 1.19 | 206.3 ms | 1.87 | 2.00 | ok |
| mps-chi64-g1 | 20 | 708.0 ms | 651.2 ms | 1.09 | error | — | — | — |
| mps-chi64-g1 | 40 | 1.45 s | 1.36 s | 1.07 | error | — | — | — |

#### CPU · noisy

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| circuit-amplitudedamping-g0 | 10 | 689.2 ms | 722.1 ms | 0.95 | 426.5 ms | 1.69 | 1.72 | shape ok (random) |
| circuit-amplitudedamping-g0 | 14 | 1.29 s | 1.37 s | 0.94 | 890.6 ms | 1.54 | 1.62 | shape ok (random) |
| circuit-amplitudedamping-g1 | 10 | 792.8 ms | 845.9 ms | 0.94 | 857.1 ms | 0.99 | 0.95 | shape ok (random) |
| circuit-amplitudedamping-g1 | 14 | 1.74 s | 1.78 s | 0.97 | 1.74 s | 1.02 | 1.05 | shape ok (random) |
| circuit-depolarizing-g0 | 10 | 94.4 ms | 97.7 ms | 0.97 | 53.8 ms | 1.81 | 1.87 | shape ok (random) |
| circuit-depolarizing-g0 | 14 | 130.3 ms | 137.4 ms | 0.95 | 78.2 ms | 1.76 | 1.85 | shape ok (random) |
| circuit-depolarizing-g1 | 10 | 100.3 ms | 106.8 ms | 0.94 | 99.3 ms | 1.07 | 1.11 | shape ok (random) |
| circuit-depolarizing-g1 | 14 | 134.0 ms | 143.6 ms | 0.93 | 135.2 ms | 1.06 | 1.04 | shape ok (random) |
| dm-amplitudedamping-g0 | 6 | 33.9 ms | 40.9 ms | 0.83 | 28.7 ms | 1.43 | 1.38 | shape ok (random) |
| dm-amplitudedamping-g0 | 8 | 47.5 ms | 54.2 ms | 0.88 | 38.5 ms | 1.41 | 1.43 | shape ok (random) |
| dm-amplitudedamping-g0 | 10 | 57.7 ms | 65.7 ms | 0.88 | 47.6 ms | 1.38 | 1.38 | shape ok (random) |
| dm-amplitudedamping-g1 | 6 | 36.6 ms | 44.0 ms | 0.83 | 47.5 ms | 0.93 | 0.88 | shape ok (random) |
| dm-amplitudedamping-g1 | 8 | 49.6 ms | 58.3 ms | 0.85 | 65.1 ms | 0.90 | 0.88 | shape ok (random) |
| dm-amplitudedamping-g1 | 10 | 62.4 ms | 71.8 ms | 0.87 | 82.1 ms | 0.87 | 0.86 | shape ok (random) |
| dm-depolarizing-g0 | 6 | 34.0 ms | 39.3 ms | 0.87 | 28.5 ms | 1.38 | 1.40 | shape ok (random) |
| dm-depolarizing-g0 | 8 | 46.3 ms | 55.2 ms | 0.84 | 37.5 ms | 1.47 | 1.42 | shape ok (random) |
| dm-depolarizing-g0 | 10 | 57.5 ms | 65.1 ms | 0.88 | 47.9 ms | 1.36 | 1.39 | shape ok (random) |
| dm-depolarizing-g1 | 6 | 37.5 ms | 43.4 ms | 0.86 | 46.4 ms | 0.94 | 0.89 | shape ok (random) |
| dm-depolarizing-g1 | 8 | 50.1 ms | 59.6 ms | 0.84 | 65.1 ms | 0.92 | 0.88 | shape ok (random) |
| dm-depolarizing-g1 | 10 | 62.3 ms | 71.6 ms | 0.87 | 81.8 ms | 0.88 | 0.88 | shape ok (random) |

#### CPU · vmap

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vmap-b16-g0 | 10 | 509.9 ms | 42.7 ms | 11.95 | 28.2 ms | 1.51 | 17.14 | ok |
| vmap-b16-g0 | 14 | 712.2 ms | 61.1 ms | 11.66 | 40.2 ms | 1.52 | 16.86 | ok |
| vmap-b16-g1 | 10 | 610.8 ms | 52.7 ms | 11.60 | 60.3 ms | 0.87 | 9.70 | ok |
| vmap-b16-g1 | 14 | 903.7 ms | 75.3 ms | 11.99 | 87.3 ms | 0.86 | 10.09 | ok |
| vmap-b256-g0 | 10 | 9.54 s | 54.9 ms | 173.74 | 46.2 ms | 1.19 | 240.59 | ok |
| vmap-b256-g0 | 14 | 14.00 s | 77.1 ms | 181.59 | 69.7 ms | 1.11 | 243.05 | ok |
| vmap-b256-g1 | 10 | 12.22 s | 83.5 ms | 146.37 | 100.4 ms | 0.83 | 144.21 | ok |
| vmap-b256-g1 | 14 | 17.25 s | 119.4 ms | 144.51 | 155.4 ms | 0.77 | 139.97 | ok |

#### CUDA · circuit1d

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1d-exps-g0 | 16 | 58.8 ms | 49.3 ms | 1.19 | 64.6 ms | 0.76 | 0.76 | ok |
| 1d-exps-g0 | 20 | 75.5 ms | 62.5 ms | 1.21 | 80.8 ms | 0.77 | 0.77 | ok |
| 1d-exps-g0 | 24 | 92.0 ms | 76.8 ms | 1.20 | 98.9 ms | 0.78 | 0.78 | ok |
| 1d-exps-g0 | 26 | 99.9 ms | 82.8 ms | 1.21 | 107.0 ms | 0.77 | 0.77 | ok |
| 1d-exps-g1 | 16 | 76.4 ms | 63.6 ms | 1.20 | 132.5 ms | 0.48 | 0.51 | ok |
| 1d-exps-g1 | 20 | 98.1 ms | 81.1 ms | 1.21 | 163.8 ms | 0.49 | 0.52 | ok |
| 1d-exps-g1 | 24 | 119.1 ms | 98.3 ms | 1.21 | 196.6 ms | 0.50 | 0.53 | ok |
| 1d-exps-g1 | 26 | 128.0 ms | 105.2 ms | 1.22 | 214.7 ms | 0.49 | 0.52 | ok |
| 1d-sample-g0 | 16 | 800.5 ms | 707.3 ms | 1.13 | error | — | — | — |
| 1d-sample-g0 | 20 | 1.28 s | 1.08 s | 1.18 | error | — | — | — |
| 1d-sample-g0 | 24 | 1.80 s | 1.62 s | 1.11 | error | — | — | — |
| 1d-sample-g0 | 26 | 2.25 s | 1.96 s | 1.15 | error | — | — | — |
| 1d-state-g0 | 16 | 37.5 ms | 31.1 ms | 1.20 | 39.8 ms | 0.78 | 0.80 | ok |
| 1d-state-g0 | 20 | 47.2 ms | 38.9 ms | 1.22 | 50.8 ms | 0.77 | 0.78 | ok |
| 1d-state-g0 | 24 | 58.3 ms | 49.3 ms | 1.18 | 60.8 ms | 0.81 | 0.80 | ok |
| 1d-state-g0 | 26 | 66.8 ms | 58.1 ms | 1.15 | 69.5 ms | 0.84 | 0.81 | ok |

#### CUDA · circuit2d

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2d-exps-g0 | 12 | 57.0 ms | 48.1 ms | 1.18 | 61.4 ms | 0.78 | 0.81 | ok |
| 2d-exps-g0 | 20 | 145.9 ms | 129.5 ms | 1.13 | 148.5 ms | 0.87 | 0.87 | ok |
| 2d-exps-g1 | 12 | 67.6 ms | 59.1 ms | 1.14 | 113.1 ms | 0.52 | 0.52 | ok |
| 2d-exps-g1 | 20 | 325.4 ms | 293.4 ms | 1.11 | 282.4 ms | 1.04 | 1.03 | ok |

#### CUDA · mps

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mps-chi16-g0 | 20 | 338.1 ms | 293.6 ms | 1.15 | 193.3 ms | 1.52 | 1.63 | ok |
| mps-chi16-g0 | 40 | 804.5 ms | 761.1 ms | 1.06 | 406.3 ms | 1.87 | 1.86 | ok |
| mps-chi16-g1 | 20 | 3.34 s | 1.32 s | 2.54 | error | — | — | — |
| mps-chi16-g1 | 40 | 2.90 s | 2.86 s | 1.01 | error | — | — | — |
| mps-chi64-g0 | 20 | 354.0 ms | 292.0 ms | 1.21 | 194.4 ms | 1.50 | 1.70 | ok |
| mps-chi64-g0 | 40 | 795.5 ms | 755.4 ms | 1.05 | 407.1 ms | 1.86 | 1.80 | ok |
| mps-chi64-g1 | 20 | 1.34 s | 1.27 s | 1.06 | error | — | — | — |
| mps-chi64-g1 | 40 | 2.80 s | 2.83 s | 0.99 | error | — | — | — |

#### CUDA · noisy

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| circuit-amplitudedamping-g0 | 14 | 1.51 s | 1.44 s | 1.05 | 1.76 s | 0.82 | 0.82 | shape ok (random) |
| circuit-amplitudedamping-g0 | 18 | 2.83 s | 2.75 s | 1.03 | 2.86 s | 0.96 | 0.95 | shape ok (random) |
| circuit-amplitudedamping-g1 | 14 | 4.28 s | 2.45 s | 1.75 | 3.16 s | 0.77 | 1.34 | shape ok (random) |
| circuit-amplitudedamping-g1 | 18 | 4.09 s | 4.03 s | 1.01 | 4.99 s | 0.81 | 0.77 | shape ok (random) |
| circuit-depolarizing-g0 | 14 | 179.3 ms | 176.9 ms | 1.01 | 195.0 ms | 0.91 | 0.87 | shape ok (random) |
| circuit-depolarizing-g0 | 18 | 240.3 ms | 234.2 ms | 1.03 | 253.3 ms | 0.92 | 0.90 | shape ok (random) |
| circuit-depolarizing-g1 | 14 | 201.5 ms | 191.7 ms | 1.05 | 294.0 ms | 0.65 | 0.64 | shape ok (random) |
| circuit-depolarizing-g1 | 18 | 261.4 ms | 249.2 ms | 1.05 | 378.7 ms | 0.66 | 0.64 | shape ok (random) |
| dm-amplitudedamping-g0 | 8 | 56.2 ms | 53.5 ms | 1.05 | 74.1 ms | 0.72 | 0.71 | shape ok (random) |
| dm-amplitudedamping-g0 | 10 | 74.1 ms | 70.6 ms | 1.05 | 92.5 ms | 0.76 | 0.75 | shape ok (random) |
| dm-amplitudedamping-g0 | 12 | 88.8 ms | 89.7 ms | 0.99 | 113.3 ms | 0.79 | 0.75 | shape ok (random) |
| dm-amplitudedamping-g1 | 8 | 65.7 ms | 61.8 ms | 1.06 | 114.1 ms | 0.54 | 0.55 | shape ok (random) |
| dm-amplitudedamping-g1 | 10 | 78.7 ms | 78.0 ms | 1.01 | 142.3 ms | 0.55 | 0.54 | shape ok (random) |
| dm-amplitudedamping-g1 | 12 | 100.8 ms | 96.1 ms | 1.05 | 171.2 ms | 0.56 | 0.58 | shape ok (random) |
| dm-depolarizing-g0 | 8 | 57.7 ms | 55.0 ms | 1.05 | 73.1 ms | 0.75 | 0.75 | shape ok (random) |
| dm-depolarizing-g0 | 10 | 71.8 ms | 70.2 ms | 1.02 | 92.6 ms | 0.76 | 0.70 | shape ok (random) |
| dm-depolarizing-g0 | 12 | 88.4 ms | 84.7 ms | 1.04 | 112.5 ms | 0.75 | 0.71 | shape ok (random) |
| dm-depolarizing-g1 | 8 | 65.1 ms | 62.8 ms | 1.04 | 114.6 ms | 0.55 | 0.54 | shape ok (random) |
| dm-depolarizing-g1 | 10 | 83.7 ms | 77.7 ms | 1.08 | 145.3 ms | 0.53 | 0.56 | shape ok (random) |
| dm-depolarizing-g1 | 12 | 102.3 ms | 96.7 ms | 1.06 | 172.1 ms | 0.56 | 0.56 | shape ok (random) |

#### CUDA · vmap

| 序列 | n | 基线 Jittor | 新 Jittor | 加速 | PyTorch（新运行） | 新 J/P | 基线 J/P | 新运行结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vmap-b16-g0 | 10 | 573.0 ms | 39.9 ms | 14.36 | 48.7 ms | 0.82 | 10.64 | ok |
| vmap-b16-g0 | 14 | 850.0 ms | 56.3 ms | 15.09 | 69.0 ms | 0.82 | 10.76 | ok |
| vmap-b16-g1 | 10 | 781.7 ms | 46.5 ms | 16.79 | 96.5 ms | 0.48 | 7.65 | ok |
| vmap-b16-g1 | 14 | 1.15 s | 65.9 ms | 17.43 | 135.2 ms | 0.49 | 7.89 | ok |
| vmap-b256-g0 | 10 | 14.17 s | 39.8 ms | 356.08 | 48.6 ms | 0.82 | 260.33 | ok |
| vmap-b256-g0 | 14 | 19.65 s | 56.2 ms | 349.66 | 69.7 ms | 0.81 | 253.72 | ok |
| vmap-b256-g1 | 10 | 17.50 s | 46.7 ms | 374.66 | 96.9 ms | 0.48 | 175.49 | ok |
| vmap-b256-g1 | 14 | 24.84 s | 65.5 ms | 379.17 | 136.6 ms | 0.48 | 180.01 | ok |

### 本次运行的完整记录

运行目录：`/home/flowey/Code/jittor-lab/_state/perf/official-1a23-plugin-20261025`；节点：cscg-qh04, cscg-qh06, cscg-qh09, cscg-qh10, cscg-qh13, cscg-qh17；作业：120743, 120765, 120766, 120767, 120768, 120769, 120770, 120771, 120772, 120773, 120774, 120775

构造 = 官方 Construction time（第一次调用）；官方迭代 = 官方 Iteration time（之后各次的平均）；稳态 = 第一次之后各次调用耗时的中位数（启动器逐次记录，含设备同步）。两轮取中位数；⚠ 表示两轮稳态相差超过 10%；J/P < 1 表示 Jittor 更快。

#### CPU · circuit1d

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1d-exps-g0 | 10 | 800.7 ms | 90.0 ms | 29.5 ms | 24.0 ms | 20.9 ms | 21.1 ms | 1.40 | 4.31 | ok |
| 1d-exps-g0 | 14 | 352.8 ms | 46.5 ms | 41.2 ms | 32.3 ms | 36.7 ms | 29.9 ms | 1.38 | 1.27 | ok |
| 1d-exps-g0 | 18 | 361.9 ms | 63.5 ms | 54.3 ms | 41.4 ms | 46.3 ms | 38.3 ms | 1.42 | 1.37 | ok |
| 1d-exps-g0 | 22 | 372.7 ms | 84.0 ms | 67.4 ms | 49.3 ms | 66.0 ms | 47.0 ms | 1.43 | 1.27 | ok |
| 1d-exps-g1 | 10 | 1.09 s | 37.6 ms | 36.9 ms | 742.8 ms | 44.3 ms | 44.1 ms | 0.84 | 0.85 | ok |
| 1d-exps-g1 | 14 | 428.7 ms | 51.2 ms | 49.5 ms | 721.1 ms | 73.9 ms | 64.1 ms | 0.77 | 0.69 | ok |
| 1d-exps-g1 | 18 | 453.4 ms | 71.6 ms | 66.2 ms | 734.3 ms | 89.6 ms | 80.6 ms | 0.82 | 0.80 | ok |
| 1d-exps-g1 | 22 | 461.5 ms | 94.5 ms | 80.5 ms | 758.1 ms | 108.8 ms | 99.0 ms | 0.81 | 0.87 | ok |
| 1d-sample-g0 | 10 | 1.40 s | 266.1 ms | 263.5 ms | 176.6 ms | 184.2 ms | 164.9 ms | 1.60 | 1.44 | shape ok (random) |
| 1d-sample-g0 | 14 | 877.0 ms | 527.8 ms | 514.5 ms | 411.6 ms | 368.9 ms | 392.7 ms | 1.31 | 1.43 | shape ok (random) |
| 1d-sample-g0 | 18 | 1.26 s | 898.3 ms | 884.4 ms | 695.0 ms | 625.6 ms | 607.5 ms | 1.46 | 1.44 | shape ok (random) |
| 1d-sample-g0 | 22 | 1.74 s | 1.40 s | 1.37 s | 1.03 s | 972.4 ms | 953.0 ms | 1.44 | 1.44 | shape ok (random) |
| 1d-state-g0 | 10 | 2.50 s | 17.9 ms | 17.6 ms | 15.1 ms | 13.1 ms | 12.9 ms | 1.37 | 1.37 | ok |
| 1d-state-g0 | 14 | 808.9 ms | 28.7 ms | 29.0 ms | 21.7 ms | 18.3 ms | 18.1 ms | 1.60 | 1.57 | ok |
| 1d-state-g0 | 18 | 814.6 ms | 45.2 ms | 39.9 ms | 32.3 ms | 25.1 ms | 25.3 ms | 1.57 | 1.80 | ok |
| 1d-state-g0 | 22 | 878.8 ms | 84.1 ms | 81.2 ms | 52.9 ms | 52.3 ms | 44.9 ms | 1.81 | 1.61 | ok |

#### CPU · circuit2d

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2d-exps-g0 | 12 | 3.07 s | 119.9 ms | 57.3 ms | 47.9 ms | 47.5 ms | 40.6 ms | 1.41 | 2.53 | ok |
| 2d-exps-g0 | 20 | 4.05 s | 2.47 s | 2.46 s | 1.74 s | 1.74 s | 1.72 s | 1.43 | 1.42 | ok |
| 2d-exps-g1 | 12 | 1.13 s | 79.9 ms | 74.2 ms | 853.7 ms | 92.7 ms | 80.9 ms | 0.92 | 0.86 | ok |
| 2d-exps-g1 | 20 | 6.75 s | 6.10 s | 6.10 s | 5.56 s | 4.90 s | 4.88 s | 1.25 | 1.24 | ok |

#### CPU · mps

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mps-chi16-g0 | 20 | 2.64 s | 166.1 ms | 155.7 ms | 114.4 ms | 104.2 ms | 103.9 ms | 1.50 | 1.59 | ok |
| mps-chi16-g0 | 40 | 640.9 ms | 869.9 ms | 442.2 ms | 227.3 ms | 212.4 ms | 212.1 ms | 2.08 | 4.10 | ok |
| mps-chi16-g1 | 20 | 3.65 s | 1.95 s | 656.5 ms | error | error | error | — | — | — |
| mps-chi16-g1 | 40 | 1.93 s | 1.70 s | 1.36 s | error | error | error | — | — | — |
| mps-chi64-g0 | 20 | 469.9 ms | 167.7 ms | 157.7 ms | 114.5 ms | 103.3 ms | 103.6 ms | 1.52 | 1.62 | ok |
| mps-chi64-g0 | 40 | 639.6 ms | 449.2 ms | 386.5 ms | 222.5 ms | 206.6 ms | 206.3 ms | 1.87 | 2.17 | ok |
| mps-chi64-g1 | 20 | 840.7 ms | 754.0 ms | 651.2 ms | error | error | error | — | — | — |
| mps-chi64-g1 | 40 | 1.45 s | 1.47 s | 1.36 s | error | error | error | — | — | — |

#### CPU · noisy

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| circuit-amplitudedamping-g0 | 10 | 3.54 s | 727.2 ms | 722.1 ms | 542.2 ms | 464.8 ms | 426.5 ms | 1.69 | 1.56 | shape ok (random) |
| circuit-amplitudedamping-g0 | 14 | 2.10 s | 1.39 s | 1.37 s | 903.4 ms | 897.6 ms | 890.6 ms | 1.54 | 1.55 | shape ok (random) |
| circuit-amplitudedamping-g1 | 10 | 3.33 s | 1.86 s | 845.9 ms | 1.64 s | 887.9 ms | 857.1 ms | 0.99 | 2.10 | shape ok (random) |
| circuit-amplitudedamping-g1 | 14 | 3.06 s | 2.91 s | 1.78 s | 2.64 s | 1.72 s | 1.74 s | 1.02 | 1.69 | shape ok (random) |
| circuit-depolarizing-g0 | 10 | 4.10 s | 103.2 ms | 97.7 ms | 78.2 ms | 63.6 ms | 53.8 ms | 1.81 | 1.62 | shape ok (random) |
| circuit-depolarizing-g0 | 14 | 656.6 ms | 147.6 ms | 137.4 ms | 83.7 ms | 85.3 ms | 78.2 ms | 1.76 | 1.73 | shape ok (random) |
| circuit-depolarizing-g1 | 10 | 1.57 s | 115.4 ms | 106.8 ms | 921.6 ms | 108.4 ms | 99.3 ms | 1.07 | 1.06 | shape ok (random) |
| circuit-depolarizing-g1 | 14 | 943.1 ms | 152.5 ms | 143.6 ms | 910.4 ms | 147.7 ms | 135.2 ms | 1.06 | 1.03 | shape ok (random) |
| dm-amplitudedamping-g0 | 6 | 770.7 ms | 52.1 ms | 40.9 ms | 32.2 ms | 28.9 ms | 28.7 ms | 1.43 | 1.80 | shape ok (random) |
| dm-amplitudedamping-g0 | 8 | 419.9 ms | 62.3 ms | 54.2 ms | 42.3 ms | 45.1 ms | 38.5 ms | 1.41 | 1.38 | shape ok (random) |
| dm-amplitudedamping-g0 | 10 | 437.6 ms | 76.9 ms | 65.7 ms | 50.5 ms | 56.2 ms | 47.6 ms | 1.38 | 1.37 | shape ok (random) |
| dm-amplitudedamping-g1 | 6 | 472.4 ms | 55.6 ms | 44.0 ms | 750.9 ms | 47.7 ms | 47.5 ms | 0.93 | 1.17 | shape ok (random) |
| dm-amplitudedamping-g1 | 8 | 494.1 ms | 63.2 ms | 58.3 ms | 762.4 ms | 65.1 ms | 65.1 ms | 0.90 | 0.97 | shape ok (random) |
| dm-amplitudedamping-g1 | 10 | 501.8 ms | 75.7 ms | 71.8 ms | 776.0 ms | 92.4 ms | 82.1 ms | 0.87 | 0.82 | shape ok (random) |
| dm-depolarizing-g0 | 6 | 828.4 ms | 103.4 ms | 39.3 ms | 31.5 ms | 28.3 ms | 28.5 ms | 1.38 | 3.65 | shape ok (random) |
| dm-depolarizing-g0 | 8 | 825.0 ms | 62.6 ms | 55.2 ms | 41.3 ms | 44.4 ms | 37.5 ms | 1.47 | 1.41 | shape ok (random) |
| dm-depolarizing-g0 | 10 | 745.1 ms | 74.2 ms | 65.1 ms | 50.2 ms | 54.6 ms | 47.9 ms | 1.36 | 1.36 | shape ok (random) |
| dm-depolarizing-g1 | 6 | 785.4 ms | 52.5 ms | 43.4 ms | 759.9 ms | 46.6 ms | 46.4 ms | 0.94 | 1.13 | shape ok (random) |
| dm-depolarizing-g1 | 8 | 489.0 ms | 65.2 ms | 59.6 ms | 762.1 ms | 65.0 ms | 65.1 ms | 0.92 | 1.00 | shape ok (random) |
| dm-depolarizing-g1 | 10 | 496.4 ms | 75.5 ms | 71.6 ms | 767.4 ms | 91.7 ms | 81.8 ms | 0.88 | 0.82 | shape ok (random) |

#### CPU · vmap

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vmap-b16-g0 | 10 | 2.58 s | 46.8 ms | 42.7 ms | 718.3 ms | 28.1 ms | 28.2 ms | 1.51 | 1.67 | ok |
| vmap-b16-g0 | 14 | 384.3 ms | 65.8 ms | 61.1 ms | 677.8 ms | 40.4 ms | 40.2 ms | 1.52 | 1.63 | ok |
| vmap-b16-g1 | 10 | 1.40 s | 57.9 ms | 52.7 ms | 765.0 ms | 60.2 ms | 60.3 ms | 0.87 | 0.96 | ok |
| vmap-b16-g1 | 14 | 709.7 ms | 79.4 ms | 75.3 ms | 811.3 ms | 100.4 ms | 87.3 ms | 0.86 | 0.79 | ok |
| vmap-b256-g0 | 10 | 2.77 s | 59.2 ms | 54.9 ms | 645.0 ms | 46.1 ms | 46.2 ms | 1.19 | 1.28 | ok |
| vmap-b256-g0 | 14 | 417.8 ms | 83.3 ms | 77.1 ms | 679.4 ms | 69.5 ms | 69.7 ms | 1.11 | 1.20 | ok |
| vmap-b256-g1 | 10 | 721.0 ms | 88.6 ms | 83.5 ms | 793.3 ms | 101.1 ms | 100.4 ms | 0.83 | 0.88 | ok |
| vmap-b256-g1 | 14 | 764.2 ms | 126.0 ms | 119.4 ms | 922.5 ms | 165.4 ms | 155.4 ms | 0.77 | 0.76 | ok |

#### CUDA · circuit1d

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1d-exps-g0 | 16 | 2.36 s | 255.7 ms | 49.3 ms | 142.6 ms | 71.1 ms | 64.6 ms | 0.76 | 3.60 | 410 MiB / 480 MiB | ok |
| 1d-exps-g0 | 20 | 336.5 ms | 74.5 ms | 62.5 ms | 156.5 ms | 87.0 ms | 80.8 ms | 0.77 | 0.86 | 410 MiB / 480 MiB | ok |
| 1d-exps-g0 | 24 | 3.00 s | 92.4 ms | 76.8 ms | 177.7 ms | 112.5 ms | 98.9 ms | 0.78 | 0.82 | 412 MiB / 482 MiB | ok |
| 1d-exps-g0 | 26 | 328.5 ms | 98.7 ms | 82.8 ms | 183.9 ms | 119.2 ms | 107.0 ms | 0.77 | 0.83 | 412 MiB / 480 MiB | ok |
| 1d-exps-g1 | 16 | 4.53 s | 69.4 ms | 63.6 ms | 802.5 ms | 141.3 ms | 132.5 ms | 0.48 | 0.49 | 412 MiB / 488 MiB | ok |
| 1d-exps-g1 | 20 | 453.7 ms | 86.9 ms | 81.1 ms | 804.2 ms | 172.9 ms | 163.8 ms | 0.49 | 0.50 | 412 MiB / 488 MiB | ok |
| 1d-exps-g1 | 24 | 479.7 ms | 109.7 ms | 98.3 ms | 833.1 ms | 205.7 ms | 196.6 ms | 0.50 | 0.53 | 414 MiB / 490 MiB | ok |
| 1d-exps-g1 | 26 | 2.96 s | 116.6 ms | 105.2 ms | 851.2 ms | 235.4 ms | 214.7 ms | 0.49 | 0.50 | 416 MiB / 490 MiB | ok |
| 1d-sample-g0 | 16 | 6.85 s | 704.0 ms | 707.3 ms | error | error | error | — | — | 416 MiB / — | — |
| 1d-sample-g0 | 20 | 1.55 s | 1.12 s | 1.08 s | error | error | error | — | — | 420 MiB / — | — |
| 1d-sample-g0 | 24 | 4.42 s | 1.64 s | 1.62 s | error | error | error | — | — | 426 MiB / — | — |
| 1d-sample-g0 | 26 | 2.32 s | 2.80 s | 1.96 s | error | error | error | — | — | 430 MiB / — | — |
| 1d-state-g0 | 16 | 7.10 s | 35.5 ms | 31.1 ms | 117.2 ms | 39.8 ms | 39.8 ms | 0.78 | 0.89 | 420 MiB / 484 MiB | ok |
| 1d-state-g0 | 20 | 2.31 s | 43.0 ms | 38.9 ms | 126.6 ms | 57.0 ms | 50.8 ms | 0.77 | 0.75 | 494 MiB / 540 MiB | ok |
| 1d-state-g0 | 24 | 2.43 s | 53.0 ms | 49.3 ms | 138.7 ms | 68.1 ms | 60.8 ms | 0.81 | 0.78 | 2698 MiB / 2166 MiB | ok |
| 1d-state-g0 | 26 | 2.56 s | 62.9 ms | 58.1 ms | 147.1 ms | 76.2 ms | 69.5 ms | 0.84 | 0.83 | 7658 MiB / 4644 MiB | ok |

#### CUDA · circuit2d

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2d-exps-g0 | 12 | 9.16 s | 243.8 ms | 48.1 ms | 139.5 ms | 68.0 ms | 61.4 ms | 0.78 | 3.59 | 432 MiB / 484 MiB | ok |
| 2d-exps-g0 | 20 | 6.87 s | 142.5 ms | 129.5 ms | 229.0 ms | 161.1 ms | 148.5 ms | 0.87 | 0.88 | 7468 MiB / 5980 MiB | ok |
| 2d-exps-g1 | 12 | 4.46 s | 65.7 ms | 59.1 ms | 804.7 ms | 121.3 ms | 113.1 ms | 0.52 | 0.54 | 450 MiB / 502 MiB | ok |
| 2d-exps-g1 | 20 | 2.83 s | 307.1 ms | 293.4 ms | 945.8 ms | 302.1 ms | 282.4 ms | 1.04 | 1.02 | 16554 MiB / 7632 MiB | ok |

#### CUDA · mps

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mps-chi16-g0 | 20 | 8.82 s | 294.6 ms | 293.6 ms | 370.8 ms | 193.5 ms | 193.3 ms | 1.52 | 1.52 | 460 MiB / 512 MiB | ok |
| mps-chi16-g0 | 40 | 1.10 s | 2.85 s | 761.1 ms | 521.7 ms | 406.2 ms | 406.3 ms | 1.87 | 7.02 | 478 MiB / 512 MiB | ok |
| mps-chi16-g1 | 20 | 26.75 s | 6.52 s | 1.32 s | error | error | error | — | — | 532 MiB / — | — |
| mps-chi16-g1 | 40 | 5.35 s | 3.89 s | 2.86 s | error | error | error | — | — | 626 MiB / — | — |
| mps-chi64-g0 | 20 | 772.3 ms | 297.0 ms | 292.0 ms | 310.4 ms | 194.3 ms | 194.4 ms | 1.50 | 1.53 | 460 MiB / 512 MiB | ok |
| mps-chi64-g0 | 40 | 1.07 s | 800.3 ms | 755.4 ms | 518.6 ms | 407.9 ms | 407.1 ms | 1.86 | 1.96 | 478 MiB / 512 MiB | ok |
| mps-chi64-g1 | 20 | 2.42 s | 1.95 s | 1.27 s | error | error | error | — | — | 532 MiB / — | — |
| mps-chi64-g1 | 40 | 3.38 s | 3.05 s | 2.83 s | error | error | error | — | — | 626 MiB / — | — |

#### CUDA · noisy

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| circuit-amplitudedamping-g0 | 14 | 10.45 s | 1.46 s | 1.44 s | 1.90 s | 1.77 s | 1.76 s | 0.82 | 0.82 | 422 MiB / 480 MiB | shape ok (random) |
| circuit-amplitudedamping-g0 | 18 | 3.14 s | 5.23 s | 2.75 s | 3.08 s | 2.87 s | 2.86 s | 0.96 | 1.82 | 430 MiB / 480 MiB | shape ok (random) |
| circuit-amplitudedamping-g1 | 14 | 19.79 s | 5.93 s | 2.45 s | 4.16 s | 3.16 s | 3.16 s | 0.77 | 1.87 | 446 MiB / 494 MiB | shape ok (random) |
| circuit-amplitudedamping-g1 | 18 | 6.62 s | 4.71 s | 4.03 s | 6.14 s | 5.00 s | 4.99 s | 0.81 | 0.94 | 466 MiB / 498 MiB | shape ok (random) |
| circuit-depolarizing-g0 | 14 | 16.60 s | 189.1 ms | 176.9 ms | 481.8 ms | 201.7 ms | 195.0 ms | 0.91 | 0.94 | 416 MiB / 480 MiB | shape ok (random) |
| circuit-depolarizing-g0 | 18 | 2.84 s | 242.1 ms | 234.2 ms | 396.0 ms | 266.1 ms | 253.3 ms | 0.92 | 0.91 | 418 MiB / 482 MiB | shape ok (random) |
| circuit-depolarizing-g1 | 14 | 5.41 s | 202.5 ms | 191.7 ms | 1.19 s | 303.2 ms | 294.0 ms | 0.65 | 0.67 | 418 MiB / 488 MiB | shape ok (random) |
| circuit-depolarizing-g1 | 18 | 2.84 s | 260.5 ms | 249.2 ms | 1.17 s | 387.6 ms | 378.7 ms | 0.66 | 0.67 | 420 MiB / 490 MiB | shape ok (random) |
| dm-amplitudedamping-g0 | 8 | 2.34 s | 65.6 ms | 53.5 ms | 169.5 ms | 80.6 ms | 74.1 ms | 0.72 | 0.81 | 410 MiB / 480 MiB | shape ok (random) |
| dm-amplitudedamping-g0 | 10 | 378.0 ms | 82.0 ms | 70.6 ms | 187.7 ms | 99.3 ms | 92.5 ms | 0.76 | 0.83 | 412 MiB / 480 MiB | shape ok (random) |
| dm-amplitudedamping-g0 | 12 | 392.2 ms | 104.2 ms | 89.7 ms | 216.8 ms | 120.0 ms | 113.3 ms | 0.79 | 0.87 | 412 MiB / 480 MiB | shape ok (random) |
| dm-amplitudedamping-g1 | 8 | 483.0 ms | 66.7 ms | 61.8 ms | 809.0 ms | 114.6 ms | 114.1 ms | 0.54 | 0.58 | 412 MiB / 490 MiB | shape ok (random) |
| dm-amplitudedamping-g1 | 10 | 505.1 ms | 84.5 ms | 78.0 ms | 792.7 ms | 151.4 ms | 142.3 ms | 0.55 | 0.56 | 412 MiB / 488 MiB | shape ok (random) |
| dm-amplitudedamping-g1 | 12 | 515.2 ms | 115.2 ms | 96.1 ms | 829.9 ms | 180.5 ms | 171.2 ms | 0.56 | 0.64 | 414 MiB / 490 MiB | shape ok (random) |
| dm-depolarizing-g0 | 8 | 2.67 s | 65.9 ms | 55.0 ms | 170.7 ms | 79.8 ms | 73.1 ms | 0.75 | 0.83 | 410 MiB / 480 MiB | shape ok (random) |
| dm-depolarizing-g0 | 10 | 371.8 ms | 80.7 ms | 70.2 ms | 180.9 ms | 99.3 ms | 92.6 ms | 0.76 | 0.81 | 412 MiB / 480 MiB | shape ok (random) |
| dm-depolarizing-g0 | 12 | 388.4 ms | 100.0 ms | 84.7 ms | 198.5 ms | 119.0 ms | 112.5 ms | 0.75 | 0.84 | 412 MiB / 480 MiB | shape ok (random) |
| dm-depolarizing-g1 | 8 | 2.41 s | 67.0 ms | 62.8 ms | 803.5 ms | 114.9 ms | 114.6 ms | 0.55 | 0.58 | 412 MiB / 490 MiB | shape ok (random) |
| dm-depolarizing-g1 | 10 | 482.7 ms | 84.3 ms | 77.7 ms | 806.2 ms | 153.8 ms | 145.3 ms | 0.53 | 0.55 | 412 MiB / 490 MiB | shape ok (random) |
| dm-depolarizing-g1 | 12 | 505.5 ms | 305.0 ms | 96.7 ms | 843.3 ms | 181.1 ms | 172.1 ms | 0.56 | 1.68 | 414 MiB / 490 MiB | shape ok (random) |

#### CUDA · vmap

| 序列 | n | Jittor 构造 | Jittor 官方迭代 | Jittor 稳态 | PyTorch 构造 | PyTorch 官方迭代 | PyTorch 稳态 | 稳态 J/P | 官方迭代 J/P | GPU 峰值显存 J / P | 结果校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vmap-b16-g0 | 10 | 6.93 s | 44.3 ms | 39.9 ms | 780.6 ms | 48.6 ms | 48.7 ms | 0.82 | 0.91 | 412 MiB / 480 MiB | ok |
| vmap-b16-g0 | 14 | 289.9 ms | 60.4 ms | 56.3 ms | 688.1 ms | 77.7 ms | 69.0 ms | 0.82 | 0.78 | 412 MiB / 482 MiB | ok |
| vmap-b16-g1 | 10 | 4.26 s | 52.1 ms | 46.5 ms | 728.6 ms | 96.5 ms | 96.5 ms | 0.48 | 0.54 | 414 MiB / 490 MiB | ok |
| vmap-b16-g1 | 14 | 2.26 s | 71.3 ms | 65.9 ms | 762.5 ms | 144.7 ms | 135.2 ms | 0.49 | 0.49 | 418 MiB / 492 MiB | ok |
| vmap-b256-g0 | 10 | 273.5 ms | 44.1 ms | 39.8 ms | 649.8 ms | 48.5 ms | 48.6 ms | 0.82 | 0.91 | 460 MiB / 502 MiB | ok |
| vmap-b256-g0 | 14 | 293.1 ms | 60.3 ms | 56.2 ms | 668.3 ms | 78.5 ms | 69.7 ms | 0.81 | 0.77 | 470 MiB / 516 MiB | ok |
| vmap-b256-g1 | 10 | 433.3 ms | 52.2 ms | 46.7 ms | 728.7 ms | 97.1 ms | 96.9 ms | 0.48 | 0.54 | 504 MiB / 530 MiB | ok |
| vmap-b256-g1 | 14 | 412.3 ms | 72.0 ms | 65.5 ms | 765.5 ms | 145.6 ms | 136.6 ms | 0.48 | 0.49 | 538 MiB / 552 MiB | ok |

#### 失败、超时或不支持

- cpu mps mps-chi16-g1 `{"bond_dim": 16, "circuit_type": "mpscircuit", "n": 20, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cpu mps mps-chi16-g1 `{"bond_dim": 16, "circuit_type": "mpscircuit", "n": 40, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cpu mps mps-chi64-g1 `{"bond_dim": 64, "circuit_type": "mpscircuit", "n": 20, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cpu mps mps-chi64-g1 `{"bond_dim": 64, "circuit_type": "mpscircuit", "n": 40, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cpu smoke mps-chi16-g1 `{"bond_dim": 16, "circuit_type": "mpscircuit", "n": 20, "nitrs": 2, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cpu smoke mps-chi64-g1 `{"bond_dim": 64, "circuit_type": "mpscircuit", "n": 20, "nitrs": 2, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cuda circuit1d 1d-sample-g0 `{"n": 16, "nlayer": 3, "operation": "sample", "use_grad": 0}` · pytorch：error。RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'
- cuda circuit1d 1d-sample-g0 `{"n": 20, "nlayer": 3, "operation": "sample", "use_grad": 0}` · pytorch：error。RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'
- cuda circuit1d 1d-sample-g0 `{"n": 24, "nlayer": 3, "operation": "sample", "use_grad": 0}` · pytorch：error。RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'
- cuda circuit1d 1d-sample-g0 `{"n": 26, "nlayer": 3, "operation": "sample", "use_grad": 0}` · pytorch：error。RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'
- cuda mps mps-chi16-g1 `{"bond_dim": 16, "circuit_type": "mpscircuit", "n": 20, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cuda mps mps-chi16-g1 `{"bond_dim": 16, "circuit_type": "mpscircuit", "n": 40, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cuda mps mps-chi64-g1 `{"bond_dim": 64, "circuit_type": "mpscircuit", "n": 20, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cuda mps mps-chi64-g1 `{"bond_dim": 64, "circuit_type": "mpscircuit", "n": 40, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cuda smoke 1d-sample-g0 `{"n": 16, "nitrs": 2, "nlayer": 3, "operation": "sample", "use_grad": 0}` · pytorch：error。RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'
- cuda smoke mps-chi16-g1 `{"bond_dim": 16, "circuit_type": "mpscircuit", "n": 20, "nitrs": 2, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
- cuda smoke mps-chi64-g1 `{"bond_dim": 64, "circuit_type": "mpscircuit", "n": 20, "nitrs": 2, "nlayer": 3, "operation": "exps", "use_grad": 1}` · pytorch：error。RuntimeError: svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. The specified loss function depends on this phase term, making it ill-defined.
