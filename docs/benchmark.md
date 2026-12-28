# GPU 性能测试详情

中文 | [English](benchmark_en.md)

本文档说明 [README](../README.md#gpu-性能) 中性能曲线的测试环境、线路设置、评测口径及分场景实测数据表。

## 1. 测试环境

第 1 至 5.2 节的跨框架全套评测于 2026-12-20 在单张 GPU 上运行**同一份 TensorCircuit-NG 1.10.0 代码**测得，仅切换后端与执行模式（`jittor-tensorcircuit` 使用分支 `perf/gpu-regression-chunked-vvag-sparse-reuse`，运行时代码提交 `4699b3e` / HEAD `a8b2cca`）：

| 项目 | 配置 |
| --- | --- |
| GPU | 单张 NVIDIA RTX 6000D（85,651 MiB 显存，Blackwell `sm_120`，驱动 595.104.02） |
| 数值精度 | `complex64`（参数 `float32`），所有后端均关闭 TF32 |
| 量子框架 | `tensorcircuit-ng 1.10.0`、`tensornetwork-ng 0.5.4`、`omeco 0.2.6`（Python `3.12.3`） |
| 后端版本 | `jittor 2.0.2`（CUDA 12.8.93）、`torch 2.14.1+cu130`（CUDA 13.0 / cuDNN 9.24）、`jax 0.10.2`（`jaxlib 0.10.2`）、`tensorflow 2.21.0`（CUDA 12.5 / cuDNN 9） |

## 2. 评测线路与口径

- **评测负载（TFIM VQE）**：沿用 TensorCircuit-NG 上游基准的一维横场伊辛模型 $H = -\sum_{i=0}^{n-2} Z_i Z_{i+1} - \sum_{i=0}^{n-1} X_i$；线路为 $H^{\otimes n}$ 叠加多层最近邻 `rzz` + 单比特 `rx` 门，随机 `float32` 参数取自 `[-0.6, 0.6]`，除非注明均使用 `greedy` 缩并器。各后端运行完全相同的上游线路与 `c.expectation_ps` 求和代码（Jittor 端默认自动启用 Pauli 期望融合）。
- **计时与隔离**：每个测量点在独立子进程中执行并绑定至 GPU 同 NUMA 节点 CPU 核，输入提前驻留 GPU；首调单独记录，丢弃 3 次预热后在单点 30 s 预算内采集 3–30 次稳态样本，计时窗口内显式同步全部 GPU 输出并报告中位数（p50）。
- **正确性与可重复性**：全部跨框架测点的能量与梯度共 581 组输出通过交叉校验，其中 578 组严格满足逐元素门禁（`rtol = 2e-4`、`atol = 2e-5`；全部 `vqe_vag`、`vqe_forward`、`vqe_sparse_vag`、`vvag`、`train_loop`、`dm_vag`、`dm_vag_tnsorted`、`sample` 及 8/16 比特 `mps_vag` 通过率 100%）。仅 32 比特 `mps_vag` 上 `jax eager`、`jittor eager` 与 `tensorflow eager` 相对 `jax jit` 在 `float32` 长链 SVD 截断下有轻微舍入边界漂移（相对 L2 误差 `8.0e-6`、`1.9e-5`、`1.8e-5`，最大归一化误差 `2.01e-4–2.53e-4`）。态矢量采样对照 `float64` 精确逆 CDF 门禁阈值 `< 1e-5` 全部 27/27 通过，Jittor 实测最大偏差仅 `3.25e-8`（12 比特 0 错配，20/24 比特精度较其他框架高 7–42×）。105 个代表测点反转后端顺序复测（Round 2 / Round 1）的中位比值为 `0.999`（p10–p90：`0.969–1.031`）。
- **执行模式**：
  - **eager**：各后端默认动态图模式。
  - **整图 / 编译模式**：Jittor 为 `K.capture_step(..., record=True)`（下称 `capture+graph`，开启 CUDA Graph；`MPSCircuit` 路径开启 `regularize_qr=True`），JAX 为 `jax.jit`，TensorFlow 为 XLA（稀疏矩阵乘与 `MPSCircuit` 等 XLA 不支持的场景回退为 `tf.function`）。PyTorch 因 `torch.compile` 在 TensorCircuit 复数线路上会回退到 eager，未列入整图对照曲线。

## 3. 核心结果汇总

| 场景 | Jittor | 对照后端 | 结论 |
| --- | --- | --- | --- |
| VQE 能量+梯度，20 比特 4 层（eager） | **85.5 ms** | PyTorch eager 216.5 ms | 快 **2.5×**；4–26 比特快 **2.5–14.3×** |
| VQE 能量+梯度，20 / 24 / 26 比特 4 层（整图） | **5.81 / 10.9 / 20.0 ms** | JAX jit 18.0 / 280.8 / 1173 ms；TF XLA 25.7 / 280.8 / 1086 ms | 16 比特起反超全部编译后端；24 比特快 **25.8×**，26 比特快 **54–59×**，且单卡可扩展至 **30 比特**（其余后端 28 比特 OOM） |
| 稀疏哈密顿量 VQE，24 比特 4 层（eager） | **121.7 ms** | PyTorch eager 962.1 ms | 快 **7.9×**；8–24 比特快 **2.2–7.9×** |
| 稀疏哈密顿量 VQE，24 比特 4 层（整图） | **41.6 ms** | JAX jit 122.1 ms；TF `tf.function` 74.2 ms | 所测后端最快，比 JAX jit 快 **2.9×**，比 TF 快 **1.8×** |
| 上游 benchmark 同设置（20 比特 10 层） | Pauli sum 整图 **23.0 ms**；Sparse+OMECO eager **152.6 ms** / 整图 **16.4 ms** | Pauli sum：JAX jit 29.2 ms、TF XLA 42.1 ms；Sparse+OMECO：PyTorch 354.0 ms、JAX jit 14.8 ms | Pauli sum 整图最快（比 JAX 快 **1.27×**）；Sparse+OMECO eager 快 **2.3×**、整图与 JAX 同量级 |
| 批量梯度 `vvag`，10 比特 batch 256 | **71.9 ms**（eager `native=True`）；**5.95 ms**（整图） | PyTorch `torch.vmap` 131.0 ms；JAX jit 3.46 ms；TF XLA 3.99 ms | eager 比 PyTorch 快 **1.8×**，耗时几乎不随 batch 增长 |
| 首次调用（整图模式），12 比特 32 层（温缓存） | **0.67 s** | PyTorch eager 2.68 s；JAX jit 65.6 s；TF XLA 242.2 s | 比 JAX 快 **98×**、比 TF 快 **363×**，首调几乎不随深度增长 |
| 100 步梯度下降端到端，18 比特 4 层（温缓存，含首步） | **1.07 s**（整图）/ **9.10 s**（eager） | JAX jit 13.30 s；PyTorch eager 22.26 s；TF XLA 65.07 s | 整图比 JAX 快 **12.4×**、比 PyTorch 快 **20.8×**；eager 亦快于 JAX jit |

## 4. 分场景实测数据

### 4.1 4 层 TFIM VQE 能量与梯度（随比特数变化，单次 p50）

对应 [README 图 1](../README.md#gpu-性能)：

| 比特数 | Jittor eager | PyTorch eager | Jittor capture | Jittor capture+graph | JAX jit | TF XLA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 15.1 ms | 70.7 ms | 4.74 ms | **0.92 ms** | 0.63 ms | 0.84 ms |
| 8 | 32.2 ms | 95.1 ms | 10.4 ms | **2.01 ms** | 1.19 ms | 1.56 ms |
| 12 | 51.1 ms | 137.6 ms | 16.6 ms | **3.30 ms** | 2.45 ms | 2.77 ms |
| 16 | 66.9 ms | 183.2 ms | 22.0 ms | **4.43 ms** | 5.58 ms | 5.48 ms |
| 20 | 85.5 ms | 216.5 ms | 28.8 ms | **5.81 ms** | 18.0 ms | 25.7 ms |
| 22 | 95.8 ms | 261.0 ms | 31.7 ms | **7.19 ms** | 57.9 ms | 72.3 ms |
| 24 | 104.6 ms | 592.7 ms | 34.6 ms | **10.9 ms** | 280.8 ms | 280.8 ms |
| 26 | **120.6 ms** | 1728.2 ms | 45.0 ms | **20.0 ms** | 1173.3 ms | 1085.7 ms |
| 28 | **157.4 ms** | OOM | 83.6 ms | **58.7 ms** | OOM | OOM |
| 30 | **446.4 ms** | — | 273.7 ms | **254.8 ms** | — | — |

> 注：Jittor 在未改动上游 `c.expectation_ps` 求和代码的前提下自动启用 Pauli 融合与单遍归约内核（`4699b3e`）；24–30 比特 `capture+graph` 的 30 次稳态采样均 100% 触发 CUDA Graph 回放。PyTorch、JAX 与 TensorFlow 在 28 比特全部 OOM（TF eager 在 26 比特即 OOM）。

### 4.2 稀疏哈密顿量 VQE 能量与梯度（4 层，单次 p50）

对应 [README 图 2](../README.md#gpu-性能)：

| 比特数 | Jittor eager | PyTorch eager | Jittor capture+graph | JAX jit | TF `tf.function` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 29.2 ms | 92.4 ms | **2.01 ms** | 1.13 ms | 9.40 ms |
| 12 | 45.7 ms | 106.4 ms | **3.23 ms** | 1.81 ms | 41.9 ms |
| 16 | 61.7 ms | 136.8 ms | **4.47 ms** | 2.76 ms | 25.4 ms |
| 20 | 77.0 ms | 169.0 ms | **7.41 ms** | 9.22 ms | 24.8 ms |
| 22 | 86.1 ms | 306.5 ms | **13.8 ms** | 30.1 ms | 49.6 ms |
| 24 | **121.7 ms** | 962.1 ms | **41.6 ms** | 122.1 ms | 74.2 ms |

### 4.3 上游 TensorCircuit 基准同设置（20 比特 10 层，单次 p50）

| 配置 | Jittor eager | PyTorch eager | Jittor capture+graph | JAX jit | TF 图模式 / XLA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse + OMECO | 152.6 ms | 354.0 ms | **16.4 ms** | 14.8 ms | 82.5 ms（`tf.function`） |
| Sparse + greedy | 198.6 ms | 394.8 ms | **24.0 ms** | 20.2 ms | 76.7 ms（`tf.function`） |
| Pauli sum（greedy） | 206.2 ms | 428.9 ms | **23.0 ms** | 29.2 ms | 42.1 ms（XLA） |

### 4.4 批量梯度 `K.vvag`（10 比特 4 层，单次 p50）

| Batch | Jittor 默认循环 | Jittor `native=True` | Jittor `native` + capture+graph | PyTorch `torch.vmap` | JAX jit | TF XLA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 41.9 ms | 70.8 ms | **3.70 ms** | 138.0 ms | 1.76 ms | 0.36 ms |
| 16 | 773.3 ms | 70.5 ms | **3.75 ms** | 139.3 ms | 1.74 ms | 1.65 ms |
| 64 | 3406.8 ms | 70.6 ms | **4.12 ms** | 138.3 ms | 1.94 ms | 2.04 ms |
| 256 | 16465.7 ms | **71.9 ms** | **5.95 ms** | 131.0 ms | 3.46 ms | 3.99 ms |

> 注：未开启 `native=True` 的默认循环路径在 batch ≥ 64 时不建议套 `K.capture_step`（展开后的整图节点数随 batch 线性膨胀，batch 64 `capture` 超出 1500 s 超时，同规模 `capture+graph` 跳过）；批处理场景应使用 `native=True`。

### 4.5 首次调用耗时随深度变化（12 比特，温缓存）

对应 [README 图 3](../README.md#gpu-性能)，括号内为对应稳态单步耗时（p50）：

| 深度 | Jittor capture+graph | JAX jit | TF XLA | PyTorch eager |
| ---: | ---: | ---: | ---: | ---: |
| 1 层 | **0.16 s**（0.88 ms） | 3.48 s（1.07 ms） | 21.0 s（1.30 ms） | 1.95 s（81.9 ms） |
| 4 层 | **0.26 s**（3.24 ms） | 7.88 s（2.32 ms） | 40.7 s（2.81 ms） | 2.04 s（142.7 ms） |
| 16 层 | **0.45 s**（14.4 ms） | 29.1 s（9.20 ms） | 125.2 s（9.50 ms） | 2.38 s（372.0 ms） |
| 32 层 | **0.67 s**（30.3 ms） | 65.6 s（16.6 ms） | 242.2 s（18.4 ms） | 2.68 s（722.8 ms） |

### 4.6 100 步梯度下降端到端耗时（4 层，温缓存，含首步）

对应 [README 图 4](../README.md#gpu-性能)，总壁钟时间（括号内为第 1 步耗时）：

| 规模 | Jittor capture+graph | Jittor eager | JAX jit | PyTorch eager | TF XLA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 比特 | **0.78 s**（0.27 s） | 6.61 s（0.28 s） | 8.26 s（7.90 s） | 16.14 s（2.03 s） | 39.91 s（39.56 s） |
| 18 比特 | **1.07 s**（0.33 s） | 9.10 s（0.34 s） | 13.30 s（11.90 s） | 22.26 s（2.07 s） | 65.07 s（63.97 s） |

## 5. 显存上限、冷启动与其他线路

### 5.1 单卡 RTX 6000D（85.6 GB）最大可运行规模（4 层 TFIM）

| 后端 | 仅前向最大比特数（最大规模单步 / 分配器峰值显存） | 能量+梯度最大比特数（最大规模单步 / 分配器峰值显存） |
| --- | --- | --- |
| **Jittor** | **30 比特**（`capture+graph` 128.4 ms / 24.0 GiB；eager 210.6 ms / 56.1 GiB；31 比特 OOM） | **30 比特**（`capture+graph` 254.8 ms / 24.1 GiB，进程总显存 32.6 GiB；eager 446.4 ms / 72.3 GiB） |
| **PyTorch** | 28 比特（eager 1.98 s / 76.0 GiB，30 比特 OOM） | 26 比特（eager 1.73 s / 71.1 GiB，28 比特 OOM） |
| **JAX** | 26 比特（jit 0.47 s / 14.0 GiB，28 比特 OOM） | 26 比特（jit 1.17 s / 51.1 GiB，28 比特 OOM） |
| **TensorFlow** | 28 比特（XLA 1.41 s / 60.0 GiB，30 比特 OOM） | 26 比特（XLA 1.09 s / 52.0 GiB，28 比特 OOM） |

### 5.2 严格缓存隔离下的冷启动与其他线路

#### 跨框架冷启动首调对比（单点独立进程、严格 5 层缓存隔离）

为防止已有磁盘缓存污染冷启动耗时，35 个测点均在完全空闲的 RTX 6000D 上**严格串行独占执行**，每个测点使用独立临时目录隔离 `CUDA_CACHE_PATH`、`CUPY_CACHE_DIR`、`XLA_CACHE_DIR`、`TORCHINDUCTOR_CACHE_DIR` 与 `TRITON_CACHE_DIR`，关闭 JAX 持久化编译缓存（`JAX_ENABLE_COMPILATION_CACHE=0`）；每个 Jittor 测点启动前保留核心库并彻底清空 `jit/`、`obj_files/__opkey*` 与 `tmp/`，并在测量前强断言已编译算子数 `*_op.so == 0`。下表报告从首次调用至设备同步完成的首调壁钟时间（秒）：

| 负载 | Jittor eager | Jittor capture+graph | PyTorch eager | JAX eager | JAX jit | TF eager | TF `tf.function` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TFIM VQE（12 比特 4 层） | 29.92 s | 29.86 s | 2.03 s | 29.35 s | 7.54 s | 9.30 s | 38.44 s |
| TFIM VQE（20 比特 10 层） | 30.57 s | **30.54 s** | 2.45 s | 82.17 s | 35.37 s | 10.37 s | 93.61 s |
| 稀疏 VQE（20 比特 10 层） | 27.33 s | **27.09 s** | 2.40 s | 64.95 s | 49.59 s | 13.23 s | 71.00 s |
| `MPSCircuit`（16 比特 4 层，χ=16） | 61.45 s | 61.65 s | error* | 39.97 s | 40.69 s | 35.62 s | 73.38 s |
| `vvag`（10 比特 4 层，batch 16）† | 36.93 s | 36.49 s | 1.99 s | 27.30 s | 6.79 s | 23.09 s | 37.41 s |

*\*PyTorch 在复数 `MPSCircuit` 反向 `svd_backward` 上因相位规范未定义报错。†`coldstart.sh` 中 Jittor `vvag` 使用默认循环模式。*

可以看到：在大规模线路（20 比特 10 层 Pauli 融合与稀疏 VQE）上，即便是**零算子缓存冷启动**，Jittor（**27.1–30.5 s**）也已快于 JAX `jit`（35.4–49.6 s）并比 TF `tf.function`（71.0–93.6 s）快 **2.6–3.1×**；且一旦算子编译产物落盘，新进程复用温缓存后首调即降至 **0.26–0.59 s**（相比早期 `main dea7d97` 在同卡上的 59–61 s 冷启动降幅近半）。

#### 其他线路（同张 RTX 6000D，温缓存单次 p50）

- **态矢量批量采样（8192 shots）**：12 / 20 / 24 比特下，Jittor `capture+graph` 分别为 **1.21 ms / 2.09 ms / 3.97 ms**（Jittor eager 33.9 / 56.3 / 69.3 ms；PyTorch eager 38.5 / 68.1 / 79.7 ms；JAX `jit` 0.62 / 1.14 / 2.14 ms；TF XLA 0.88 / 7.05 / 97.3 ms），24 比特最大逆 CDF 偏差仅 `3.25e-8`。
- **`DMCircuit`（2 层退极化噪声）**：Jittor 在**未打补丁**的 TensorNetwork-NG 0.5.4 上即可稳定运行且无稳态重编译：4 / 6 / 8 / 10 / 12 比特下，Jittor `capture+graph` 分别为 **1.35 / 2.21 / 3.52 / 7.76 / 47.5 ms**，Jittor eager 为 **23.4 / 37.9 / 51.8 / 67.3 / 121.2 ms**（JAX `jit` 0.58 / 1.03 / 1.84 / 3.87 / 25.6 ms；TF XLA 0.73 / 1.21 / 1.97 / 4.24 / 27.5 ms）。PyTorch 在未打补丁的 TN-NG 0.5.4 上触发 CUDA 张量转 NumPy 报错；应用边序补丁（`dm_vag_tnsorted`）后，PyTorch eager 为 **70.6 / 81.4 / 104.6 / 127.3 / 156.1 ms**，Jittor `capture+graph` 保持一致的 **47.5 ms**（12 比特）。
- **`MPSCircuit`（4 层，键维 χ = 16）**：开启 `regularize_qr=True` 后，Jittor `capture` / `capture+graph` 在 8 比特与 16 比特下均可稳定整步回放（因 SVD 截断算子，回放时不触发 CUDA Graph），8 比特为 **171.3 / 165.5 ms**（eager 298.2 ms），16 比特为 **506.9 / 478.4 ms**（eager 786.1 ms；对比 TF `tf.function` 174.9 / 394.1 ms、JAX `jit` 24.7 / 60.4 ms）。32 比特下整步录图超过 1500 s 超时，Jittor eager 为 **15.9 s**（TF `tf.function` 787.3 ms，JAX `jit` 134.9 ms；PyTorch 报错，TF XLA 不支持）。

### 5.3 一阶求导显存实测

这组补充实验同样在单张 **RTX 6000D**、CUDA 12.8、Jittor 2.0.2 和 TensorCircuit-NG 1.10.0 上进行，用于在关闭自动融合（逐项求导基线）时检验 `memory_efficient=True` 的显存收益。4 层 TFIM 采用 `complex64` 态矢量和 `float32` 参数，随机种子为 1234。每步同步能量和梯度，峰值为 Jittor 分配器记录的设备显存，稳态统计取首调后的 5 次运行。

| 比特数 | 求导模式 | 首调峰值 | 稳态峰值 | 稳态单步中位数 |
| --- | --- | ---: | ---: | ---: |
| 24 | 默认（逐项） | 47.13 GiB | 48.13 GiB | 441.75 ms |
| 24 | `memory_efficient=True` | 13.00 GiB | 14.00 GiB | 462.00 ms |
| 26 | `memory_efficient=True` | 54.01 GiB | 59.51 GiB | 1424.21 ms |

24 比特的稳态峰值降低 **70.9%**，单步中位数增加 **4.6%**，能量和梯度与默认模式完全一致。26 比特时，低显存模式一次求导覆盖全部 51 个泡利项。为控制参考计算的显存，用默认模式每组最多计算 6 项再求和。能量绝对误差为 1.91×10⁻⁶，208 个梯度分量的最大绝对误差为 2.15×10⁻⁶。

```bash
python scripts/gpu_benchmark.py memory --qubits 24 --max-peak-gib 20 --repeats 5
python scripts/gpu_benchmark.py memory --qubits 26 --reference-group-size 6 --repeats 5
```

执行 `JTTC_LARGE_VQE=1 bash scripts/gpu_regression.sh` 可将这两项检查加入 GPU 回归，每项默认测 3 次稳态运行。

### 5.4 保留计算图的融合测量

在 RTX 6000D 上对照第 5.3 节的 4 层 TFIM。两种路径都使用默认的 `K.value_and_grad`，保留计算图。逐项路径调用 `c.expectation_ps`（关闭自动融合），融合路径用 [`K.pauli_expectation`](usage.md#融合测量) 一次计算全部项的 `Hψ`。计时包括构建线路、计算期望和反向求导，固定算符在循环外构建。首调后同步运行 5 次，显存按 Jittor 分配器记录的活跃张量统计。

| 比特数 | 测量方式 | 首调峰值 | 稳态峰值 | 稳态单步中位数 |
| --- | --- | ---: | ---: | ---: |
| 24 | 逐项 | 47.26 GiB | 48.51 GiB | 442.85 ms |
| 24 | 融合 | 0.50 GiB | 1.01 GiB | 85.87 ms |
| 26 | 融合 | 2.01 GiB | 3.53 GiB | 103.12 ms |

24 比特稳态峰值降低 **97.9%**，单步加速 **5.16 倍**。能量绝对误差为 3.81×10⁻⁶，梯度最大绝对误差为 1.43×10⁻⁶。26 比特融合全部 51 项，仅参考值按每组最多 6 项计算，能量绝对误差为 2.86×10⁻⁵，208 个梯度分量最大绝对误差为 1.91×10⁻⁶。

- **同一前向结果重复反传**：两种规模的两次梯度完全一致。加上 `--check-hvp` 可用步长 0.005 的中心差分校验 Hessian 向量积，两种规模的相对二范数误差均小于 0.1%。
- **更换参数后整步回放**：两种规模各调用 `K.capture_step` 包装的训练步 7 次，各录制 1 次、回放 5 次，其中 3 次使用 CUDA Graph，每步能量和梯度均与直接执行一致。

```bash
python scripts/gpu_benchmark.py fusion --qubits 24 --max-peak-gib 20 --repeats 5
python scripts/gpu_benchmark.py fusion --qubits 26 --max-peak-gib 80 --reference-group-size 6 --repeats 5
```

#### 原有调用方式下的自动融合

在 RTX 6000D 上测量 18 比特、4 层、35 项 TFIM 的前向与梯度，两组都使用相同的 `expectation_ps` 表达式并保留计算图，逐项组用 `jtc.disable_pauli_fusion()` 关闭融合：

| 路径 | 首调 | 后续单步 | 峰值显存 |
| --- | ---: | ---: | ---: |
| 逐项 | 413.2 ms | 113.0 ms | 598.5 MiB |
| 自动融合 | 635.8 ms | 84.7 ms | 92.0 MiB |

能量差为 0，最大梯度绝对差为 `9.54e-7`，Hessian 向量积与中心差分的相对误差为 `3.11e-4`。

```bash
python scripts/gpu_benchmark.py fusion --auto-fusion --qubits 18 --repeats 5 --check-hvp
```

### 5.5 MPS 回放与高阶求导

在 RTX 6000D 上对四层 TFIM 补充测试 `MPSCircuit` 整步回放与高阶导数（使用 Jittor 2.0.2、TensorCircuit 1.10.0 和 TensorNetwork-NG 0.5.4 加本地分支 `perf/release-mps-closures` 的补丁 `0d8628f` 以消除分解闭包循环引用；仅安装插件时也可直接使用回放）。下表为排除首调后的同步中位耗时，MPS 对照组采用默认 QR，回放组使用 `regularize_qr=True`：

| 任务 | 每组样本数 | 对照 | 优化后 |
| --- | ---: | ---: | ---: |
| 16 比特 MPS，最大键维 16 | 24 | eager 838.10 ms | Jittor 整步回放 503.39 ms |
| 5 比特 MPS，无截断 | 20 | eager 100.19 ms | 开启 CUDA Graph 9.62 ms |
| 6 比特，4 个 Hessian 向量积 | 10 | 分别构图 140.94 ms | 复用一阶梯度 85.88 ms |

16 比特下 23 次实际回放最慢 517.72 ms，每步同步后均有 51,255 个存活算子，无 CUDA Graph 启动；5 比特无截断线路 19 次回放中有 17 次触发 CUDA Graph。

```bash
python scripts/gpu_benchmark.py mps --qubits 16 --repeats 24
python scripts/gpu_benchmark.py mps_graph --qubits 5 --repeats 20
python scripts/gpu_benchmark.py hvp --qubits 6 --repeats 10
```

### 5.6 Pauli 测量内核与融合构图优化（`4699b3e`）

在 RTX 6000D 上以 AB/BA 交替顺序对比 `f66b735`（基线）与 `4699b3e`（本次全套评测所用的优化版本）。本次改动对固定实系数的 Pauli 和不再显式生成 `Hψ`，改为单次遍历振幅并用双精度累加，对角项和相邻同翻转项复用已读取的振幅；自动融合改为一次打包每项的翻转位、符号和相位，减少逐项构图和冗余拷贝。

#### 24 比特独立 Pauli 内核（前向，`jt.no_grad`）

| 哈密顿量 | 接口 | 基线 | 本次 (`4699b3e`) | 变化 | 峰值显存 |
| --- | --- | ---: | ---: | ---: | --- |
| TFIM（47 项） | `pauli_expectation` 固定系数 | 1.148 ms | 0.872 ms | −24.1% | 320 → 128 MiB |
| TFIM | `pauli_mvp` 固定系数 | 0.928 ms | 0.812 ms | −12.5% | 256 MiB |
| TFIM | 实数 / 复数权重张量 | 1.901 / 1.741 ms | 1.687 / 1.691 ms | −11.2% / −2.9% | 128 MiB |
| 纯对角（47 项） | `pauli_expectation` 固定系数 | 1.177 ms | 0.680 ms | −42.2% | 320 → 128 MiB |
| 纯对角 | `pauli_mvp` 固定系数 | 0.919 ms | 0.647 ms | −29.6% | 256 MiB |
| 纯对角 | 实数 / 复数权重张量 | 1.555 / 1.561 ms | 1.183 / 1.185 ms | −24.0% / −24.1% | 128 MiB |
| Heisenberg（69 项） | `pauli_expectation` 固定系数 | 1.545 ms | 1.154 ms | −25.3% | 320 → 128 MiB |
| Heisenberg | `pauli_mvp` 固定系数 | 1.313 ms | 1.058 ms | −19.5% | 256 MiB |
| Heisenberg | 实数 / 复数权重张量 | 2.494 / 2.496 ms | 2.462 / 2.456 ms | −1.3% / −1.6% | 128 MiB |

#### VQE 能量与梯度版本对照（4 层，标注除外）

“自动融合”使用原有的 `c.expectation_ps` 求和写法，“显式融合”使用 `K.pauli_expectation`：

| 线路 | 路径 | 模式 | 基线 (`f66b735`) | 本次 (`4699b3e`) | 变化 | 峰值显存 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 12 比特 | 自动融合 | Eager | 55.94 ms | 51.41 ms | −8.1% | 6.2 → 5.9 MiB |
| 18 比特 | 自动融合 | Eager | 90.35 ms | 77.73 ms | −14.0% | 95.2 → 43.9 MiB |
| 20 比特 × 10 层 | 自动融合 | Eager | 225.76 ms | 212.89 ms | −5.7% | 1402 → 1371 MiB |
| 24 比特 | 自动融合 | Eager | 143.78 ms | 103.58 ms | −28.0% | 7211 → 1194 MiB |
| 12 比特 | 自动融合 | Capture Graph | 3.187 ms | 3.194 ms | +0.2% | 0.2 MiB |
| 20 比特 × 10 层 | 自动融合 | Capture Graph | 22.437 ms | 22.440 ms | +0.0% | 226 MiB |
| 24 比特 | 显式融合 | Eager | 96.52 ms | 96.36 ms | −0.2% | 1194 MiB |
| 24 比特 | 显式融合 | Capture Graph | 11.26 ms | 10.51 ms | −6.6% | 134 MiB |
| 24 比特 | 显式融合，仅前向 | Capture Graph | 4.34 ms | 4.06 ms | −6.3% | 128 MiB |
| 26 比特 | 显式融合 | Eager | 113.52 ms | 109.59 ms | −3.5% | 4706 MiB |
| 26 比特 | 显式融合 | Capture Graph | 23.51 ms | 20.30 ms | −13.6% | 526 MiB |
| 26 比特 | 显式融合，仅前向 | Capture Graph | 9.97 ms | 8.44 ms | −15.3% | 513 MiB |

#### 冷启动版本演进（隔离 CUDA 算子缓存，单次首调）

| 线路 | 模式 | `main` (`dea7d97`) | 基线 (`f66b735`) | 本次 (`4699b3e`) | 相对 `main` 降幅 |
| --- | --- | ---: | ---: | ---: | ---: |
| 12 比特 × 4 层 | Eager | 35.02 s | 28.43 s | 29.18 s | −16.7% |
| 12 比特 × 4 层 | Capture Graph | 35.02 s | 29.50 s | 29.23 s | −16.5% |
| 20 比特 × 10 层 | Eager | 59.02 s | 34.09 s | 30.00 s | −49.2% |
| 20 比特 × 10 层 | Capture Graph | 60.54 s | 33.87 s | 29.65 s | −51.0% |

20 比特的 `fuse_transpose` 编译变体从早期的 11 种逐步降至 3 种（含 `cutt_transpose` 共 4 种），使冷启动时间直接腰斩，且温缓存新进程首调降至 **0.49–0.50 s**。

更多执行模式选型与使用建议见 [使用指南](usage.md#11-性能选型与常见问题排查)。
