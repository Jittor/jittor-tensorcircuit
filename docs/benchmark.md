# GPU 性能测试详情

中文 | [English](benchmark_en.md)

本文档说明 [README](../README.md#gpu-性能) 中性能曲线的测试环境、线路设置、评测口径及分场景实测数据表。

## 1. 测试环境

第 1 至 5.2 节的对比均在单张 GPU 上运行**同一份 TensorCircuit-NG 1.10.0 代码**测得，仅切换后端与执行模式：

| 项目 | 配置 |
| --- | --- |
| GPU | 单张 NVIDIA L20Z 80 GB（驱动 550.127.08） |
| 数值精度 | `complex64`（参数 `float32`），所有后端均关闭 TF32 |
| 量子框架 | `tensorcircuit-ng 1.10.0`、`tensornetwork-ng 0.5.4` |
| 后端版本 | `jittor 2.0.2`（CUDA 12.2 + cuDNN 8）、`torch 2.14.1+cu126`、`jax 0.10.2`、`tensorflow 2.21.0` |

## 2. 评测线路与口径

- **评测负载（TFIM VQE）**：沿用 TensorCircuit-NG 上游基准的一维横场伊辛模型 $H = -\sum_{i=0}^{n-2} Z_i Z_{i+1} - \sum_{i=0}^{n-1} X_i$；线路为 $H^{\otimes n}$ 叠加多层最近邻 `rzz` + 单比特 `rx` 门，随机 `float32` 参数取自 `[-0.6, 0.6]`，除非注明均使用 `greedy` 缩并器。
- **计时与隔离**：每个测量点在独立子进程中执行，输入提前驻留 GPU；首调单独记录，丢弃 3 次预热后在单点 30 s 预算内采集 3–30 次稳态样本（常规上限 20–30 次），计时窗口内显式同步全部 GPU 输出并报告中位数（p50）。
- **正确性与可重复性**：全部测点的能量与梯度均通过逐元素数值门禁（`rtol = 2e-4`、`atol = 2e-5`；态矢量采样对照 `float64` 精确逆 CDF 门禁阈值 `< 1e-5`，Jittor 实测最大偏差 `< 6e-7`）；109 个测点反转顺序复测的中位比值为 `1.000`（p10–p90：`0.970–1.042`）。
- **执行模式**：
  - **eager**：各后端默认动态图模式。
  - **整图 / 编译模式**：Jittor 为 `K.capture_step(..., record=True)`（下称 `capture+graph`，开启 CUDA Graph），JAX 为 `jax.jit`，TensorFlow 为 XLA（稀疏矩阵乘与 `MPSCircuit` 等 XLA 不支持的场景回退为 `tf.function`）。PyTorch 因 `torch.compile` 在 TensorCircuit 复数线路上会回退到 eager，未列入整图对照曲线。

## 3. 核心结果汇总

| 场景 | Jittor | 对照后端 | 结论 |
| --- | --- | --- | --- |
| VQE 能量+梯度，20 比特 4 层（eager） | **0.158 s** | PyTorch eager 0.258 s | 快 1.6×；4–20 比特快 1.6–2.1× |
| VQE 能量+梯度，20 比特 4 层（整图） | **25.8 ms** | JAX jit 16.2 ms；TF XLA 22.7 ms | 与编译后端同量级 |
| 稀疏哈密顿量 VQE，24 比特 4 层（eager） | **0.136 s** | PyTorch eager 0.624 s | 快 4.6×；8–24 比特快 1.9–4.6× |
| 稀疏哈密顿量 VQE，24 比特 4 层（整图） | **47.3 ms** | JAX jit 127.4 ms；TF 图模式 58.7 ms | 所测后端最快，比 JAX jit 快 2.7× |
| 上游 benchmark 同设置（20 比特 10 层，Sparse+OMECO） | **0.168 s / 14.3 ms**（eager / 整图） | PyTorch 0.401 s；JAX jit 11.5 ms | eager 快 2.4×；整图与 JAX 同量级 |
| 批量梯度 `vvag`，10 比特 batch 256 | **81.5 ms**（eager native）；**6.64 ms**（整图） | PyTorch `torch.vmap` 132.2 ms；JAX jit 3.20 ms；TF XLA 3.14 ms | eager 比 PyTorch 快 1.6×，耗时几乎不随 batch 增长 |
| 首次调用（整图模式），12 比特 32 层（温缓存） | **2.9 s** | JAX jit 74 s；TF XLA 226 s | 首调几乎不随线路深度增长 |
| 100 步梯度下降端到端，18 比特 4 层（温缓存，含首步） | **4.7 s**（整图） | JAX jit 13.0 s；PyTorch 25.9 s；TF XLA 74.8 s | 所测后端端到端最快 |

## 4. 分场景实测数据

### 4.1 4 层 TFIM VQE 能量与梯度（随比特数变化，单次 p50）

对应 [README 图 1](../README.md#gpu-性能)：

| 比特数 | Jittor eager | PyTorch eager | Jittor capture | Jittor capture+graph | JAX jit | TF XLA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 19.0 ms | 39.8 ms | 5.98 ms | **0.95 ms** | 0.52 ms | 0.54 ms |
| 8 | 45.7 ms | 85.6 ms | 13.6 ms | **2.13 ms** | 1.01 ms | 1.03 ms |
| 12 | 75.1 ms | 140.8 ms | 21.2 ms | **3.60 ms** | 1.83 ms | 1.79 ms |
| 16 | 107.1 ms | 188.0 ms | 28.9 ms | **6.88 ms** | 3.73 ms | 4.82 ms |
| 20 | 158.5 ms | 257.5 ms | 43.1 ms | **25.8 ms** | 16.2 ms | 22.7 ms |
| 22 | 234.1 ms | 289.3 ms | 109.1 ms | **85.2 ms** | 65.3 ms | 59.7 ms |
| 24 | 487.1 ms | 453.9 ms | 356.2 ms | **323.7 ms** | 272.2 ms | 228.9 ms |
| 26 | OOM | 1087.5 ms | OOM | OOM | 972.6 ms | 864.7 ms |

### 4.2 稀疏哈密顿量 VQE 能量与梯度（4 层，单次 p50）

对应 [README 图 2](../README.md#gpu-性能)：

| 比特数 | Jittor eager | PyTorch eager | Jittor capture+graph | JAX jit | TF `tf.function` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 33.1 ms | 63.0 ms | **1.63 ms** | 0.86 ms | 10.3 ms |
| 12 | 49.7 ms | 102.0 ms | **2.53 ms** | 1.33 ms | 16.0 ms |
| 16 | 67.0 ms | 129.6 ms | **3.64 ms** | 2.09 ms | 21.6 ms |
| 20 | 85.7 ms | 177.1 ms | **7.18 ms** | 8.14 ms | 28.1 ms |
| 22 | 97.6 ms | 276.7 ms | **15.0 ms** | 29.9 ms | 32.8 ms |
| 24 | **135.7 ms** | 623.8 ms | **47.3 ms** | 127.4 ms | 58.7 ms |

### 4.3 上游 TensorCircuit 基准同设置（20 比特 10 层，单次 p50）

| 配置 | Jittor eager | PyTorch eager | Jittor capture+graph | JAX jit | TF 图模式 / XLA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse + OMECO | 168.2 ms | 401.1 ms | **14.3 ms** | 11.5 ms | 65.6 ms（`tf.function`） |
| Sparse + greedy | 233.9 ms | 443.4 ms | **20.1 ms** | 15.7 ms | 72.8 ms（`tf.function`） |
| Pauli sum（greedy） | 293.4 ms | 511.1 ms | **38.5 ms** | 24.5 ms | 36.3 ms（XLA） |

### 4.4 批量梯度 `K.vvag`（10 比特 4 层，单次 p50）

| Batch | Jittor 默认循环 | Jittor `native=True` | Jittor `native` + capture+graph | PyTorch `torch.vmap` | JAX jit | TF XLA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 60.5 ms | 78.9 ms | **2.93 ms** | 138.1 ms | 1.30 ms | 0.27 ms |
| 16 | 1164 ms | 79.8 ms | **3.74 ms** | 142.5 ms | 1.72 ms | 1.70 ms |
| 64 | 16533 ms | 81.7 ms | **4.49 ms** | 127.7 ms | 2.15 ms | 2.01 ms |
| 256 | 23191 ms | **81.5 ms** | **6.64 ms** | 132.2 ms | 3.20 ms | 3.14 ms |

### 4.5 首次调用耗时随深度变化（12 比特，温缓存）

对应 [README 图 3](../README.md#gpu-性能)，括号内为对应稳态单步耗时（p50）：

| 深度 | Jittor capture+graph | JAX jit | TF XLA | PyTorch eager |
| ---: | ---: | ---: | ---: | ---: |
| 1 层 | **2.44 s**（1.78 ms） | 3.34 s（0.86 ms） | 25.3 s（1.03 ms） | 2.46 s（72.1 ms） |
| 4 层 | **2.42 s**（3.59 ms） | 9.34 s（1.75 ms） | 47.8 s（1.80 ms） | 2.62 s（133.6 ms） |
| 16 层 | **2.74 s**（11.9 ms） | 33.3 s（6.12 ms） | 129.0 s（6.24 ms） | 2.84 s（435.3 ms） |
| 32 层 | **2.93 s**（24.4 ms） | 74.1 s（11.8 ms） | 225.9 s（12.4 ms） | 3.36 s（841.0 ms） |

### 4.6 100 步梯度下降端到端耗时（4 层，温缓存，含首步）

对应 [README 图 4](../README.md#gpu-性能)，总壁钟时间（括号内为第 1 步耗时）：

| 规模 | Jittor capture+graph | JAX jit | PyTorch eager | Jittor eager | TF XLA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 比特 | **3.66 s**（2.53 s） | 9.83 s（9.61 s） | 16.22 s（2.46 s） | 23.13 s（2.66 s） | 47.63 s（47.38 s） |
| 18 比特 | **4.71 s**（2.85 s） | 13.01 s（12.29 s） | 25.87 s（2.66 s） | 40.50 s（13.53 s） | 74.82 s（73.72 s） |

## 5. 缓存、显存上限与适用边界

### 5.1 80 GB 单卡最大可运行规模（4 层 TFIM）

| 后端 | 仅前向最大比特数（最大规模单步 / 峰值显存） | 能量+梯度最大比特数（最大规模峰值显存） |
| --- | --- | --- |
| **Jittor** | **28 比特**（eager 2.24 s / 52.0 GiB） | 24 比特（eager 49.0 GiB） |
| **PyTorch** | 26 比特（eager 0.48 s / 19.5 GiB） | 26 比特（eager 70.1 GiB） |
| **JAX** | 26 比特（jit 0.47 s / 14.0 GiB） | 26 比特（jit 51.5 GiB） |
| **TensorFlow** | **28 比特**（XLA 1.27 s / 60.0 GiB） | 26 比特（XLA 52.0 GiB） |

### 5.2 冷缓存与其他线路说明

#### TFIM 能量与梯度的冷启动

2026-12-15 在同一张 RTX 6000D 上复测。每个配置单独启动进程，保留 Jittor 核心与外部库，清空专用目录中的 CUDA 算子缓存。输入已在 GPU 上，从首次调用计时至同步结束。每格为一次独立首调，降幅相对 `6ea3c34`。早期 L20Z 上的 62 s 和 87 s 来自另一套环境，未用于计算降幅。

| 线路 | 模式 | main (`dea7d97`) | 自动融合 (`6ea3c34`) | 本次优化 | 降幅 |
|---|---|---:|---:|---:|---:|
| 12 比特 × 4 层 | Eager | 35.02 s | 32.49 s | 29.56 s | 9.0% |
| 12 比特 × 4 层 | Capture Graph | 35.02 s | 32.42 s | 28.91 s | 10.8% |
| 20 比特 × 10 层 | Eager | 59.02 s | 63.25 s | 34.72 s | 45.1% |
| 20 比特 × 10 层 | Capture Graph | 60.54 s | 63.82 s | 34.04 s | 46.7% |

固定实系数 Pauli 测量在一维振幅上归约。CUDA 收缩将连续移动的轴合并，再用长度为 1 的轴统一部分转置的维数。20 比特的 `fuse_transpose` 编译变体从 11 种降至 4 种。新进程复用磁盘缓存时，优化版 20 比特首调为 0.60 s（Eager）和 0.56 s（Capture Graph）。另测进程内整图回放，首调后预热 5 步，再取 10 次 CUDA Graph 回放的中位数，12 比特为 3.49 → 3.47 ms，20 比特为 26.12 → 25.69 ms。

#### 其他线路

- **态矢量批量采样（8192 shots）**：12 / 20 / 24 比特下，Jittor capture+graph 分别为 **1.07 ms / 2.53 ms / 10.2 ms**（JAX `jit` 0.62 / 1.03 / 1.77 ms；PyTorch eager 46.3 / 76.7 / 93.3 ms）。
- **`DMCircuit`（2 层退极化噪声）**：8 / 12 比特下，Jittor capture+graph 为 **2.97 ms / 62.0 ms**（JAX `jit` 1.19 / 22.5 ms；TF XLA 1.50 / 22.4 ms；PyTorch eager 101.4 / 147.3 ms）。
- **`MPSCircuit`（4 层，键维 χ = 16）**：8 / 16 / 32 比特下，Jittor eager 为 **354.7 ms / 957.6 ms / 13.6 s**，慢于 JAX `jit`（26.9 / 64.6 / 145.8 ms）与 TF `tf.function`（83.5 / 184.3 / 384.7 ms）。

### 5.3 一阶求导显存实测

这组补充实验使用单张 **RTX 6000D**、CUDA 12.8、Jittor 2.0.2 和 TensorCircuit-NG 1.10.0。4 层 TFIM 采用 `complex64` 态矢量和 `float32` 参数，随机种子为 1234。每步同步能量和梯度。峰值为 Jittor 分配器记录的设备显存，进程的实际总占用可能更高。稳态统计取首调后的 5 次运行。

| 比特数 | 求导模式 | 首调峰值 | 稳态峰值 | 稳态单步中位数 |
| --- | --- | ---: | ---: | ---: |
| 24 | 默认 | 47.13 GiB | 48.13 GiB | 441.75 ms |
| 24 | `memory_efficient=True` | 13.00 GiB | 14.00 GiB | 462.00 ms |
| 26 | `memory_efficient=True` | 54.01 GiB | 59.51 GiB | 1424.21 ms |

24 比特的稳态峰值降低 **70.9%**，单步中位数增加 **4.6%**，能量和梯度与默认模式完全一致。26 比特时，低显存模式一次求导覆盖全部 51 个泡利项。为控制参考计算的显存，用默认模式每组最多计算 6 项再求和。能量绝对误差为 1.91×10⁻⁶，208 个梯度分量的最大绝对误差为 2.15×10⁻⁶。

在已安装插件的环境中，从仓库根目录运行以下命令。24 比特的 20 GiB 限制仅检查低显存模式的首调和稳态峰值，完整对照仍需要为默认模式预留显存。

```bash
python scripts/gpu_benchmark.py memory --qubits 24 --max-peak-gib 20 --repeats 5
python scripts/gpu_benchmark.py memory --qubits 26 --reference-group-size 6 --repeats 5
```

执行 `JTTC_LARGE_VQE=1 bash scripts/gpu_regression.sh` 可将这两项检查加入 GPU 回归，每项默认测 3 次稳态运行。

### 5.4 保留计算图的融合测量

在 RTX 6000D 上重新测量第 5.3 节的 4 层 TFIM。两种路径都使用默认的 `K.value_and_grad`，保留计算图。逐项路径调用 `c.expectation_ps`，融合路径用 [`K.pauli_expectation`](usage.md#融合测量) 一次计算全部项的 `Hψ`。计时包括构建线路、计算期望和反向求导，固定算符在循环外构建。首调后同步运行 5 次，显存按 Jittor 分配器记录的活跃张量统计，实际进程占用还包括缓存和 CUDA 上下文等。

| 比特数 | 测量方式 | 首调峰值 | 稳态峰值 | 稳态单步中位数 |
| --- | --- | ---: | ---: | ---: |
| 24 | 逐项 | 47.26 GiB | 48.51 GiB | 442.85 ms |
| 24 | 融合 | 0.50 GiB | 1.01 GiB | 85.87 ms |
| 26 | 融合 | 2.01 GiB | 3.53 GiB | 103.12 ms |

24 比特稳态峰值降低 **97.9%**，单步加速 **5.16 倍**。能量绝对误差为 3.81×10⁻⁶，梯度最大绝对误差为 1.43×10⁻⁶。26 比特融合全部 51 项，仅参考值按每组最多 6 项计算，未测完整逐项基线。能量绝对误差为 2.86×10⁻⁵，208 个梯度分量最大绝对误差为 1.91×10⁻⁶。

表中只统计能量和一阶梯度。另做了两项复用验证，其他线路的收缩路径和显存需求会有所不同。

- **同一前向结果重复反传**。两种规模的两次梯度完全一致。加上 `--check-hvp` 可在计时结束后复测，并用步长 0.005 的中心差分校验 Hessian 与单位方向向量的乘积。两种规模的相对二范数误差均小于 0.1%。
- **更换参数后整步回放**。两种规模各调用 `K.capture_step` 包装的训练步 7 次，各录制 1 次、回放 5 次，其中 3 次使用 CUDA Graph。每步能量和梯度均与同参数下直接执行融合测量的结果一致。

```bash
python scripts/gpu_benchmark.py fusion --qubits 24 --max-peak-gib 20 --repeats 5
python scripts/gpu_benchmark.py fusion --qubits 26 --max-peak-gib 80 --reference-group-size 6 --repeats 5
```

显存限制仅作用于融合路径。24 比特的完整对照仍需容纳逐项路径，显存有限时可加 `--reference-group-size 6` 仅做分组数值校验。

#### 原有调用方式下的自动融合

在 RTX 6000D 上测量 18 比特、4 层、35 项 TFIM 的前向与梯度，两组都使用相同的 `expectation_ps` 表达式并保留计算图。逐项组用 `jtc.disable_pauli_fusion()` 关闭融合。先运行自动融合，再运行逐项组。首调包含初始化成本，顺序会影响首调时间。后续时间取 5 次同步调用的中位数，峰值仅统计后续调用中 Jittor 分配器记录的活跃张量。

| 路径 | 首调 | 后续单步 | 峰值显存 |
| --- | ---: | ---: | ---: |
| 逐项 | 413.2 ms | 113.0 ms | 598.5 MiB |
| 自动融合 | 635.8 ms | 84.7 ms | 92.0 MiB |

能量差为 0，最大梯度绝对差为 `9.54e-7`。同一前向重复反传的梯度差为 0，Hessian 向量积与中心差分的相对误差为 `3.11e-4`。

```bash
python scripts/gpu_benchmark.py fusion --auto-fusion --qubits 18 --repeats 5 --check-hvp
```

### 5.5 MPS 回放与高阶求导

2026-12-14 在一张 RTX 6000D 上测试四层 TFIM，使用 Jittor 2.0.2、TensorCircuit 1.10.0 和 TensorNetwork-NG 0.5.4 加本地分支 `perf/release-mps-closures` 的补丁 `0d8628f`。补丁让分解函数只引用后端，消除与 MPS 实例的循环引用。仅安装插件时也能使用回放，默认 eager 路径的对象释放改进需要另装该补丁。

下表为同步到设备完成的中位耗时，每组排除第一次调用，保留后续录图耗时。使用已有编译缓存。MPS 对照组采用默认 QR，回放组使用 `regularize_qr=True`。

| 任务 | 每组样本数 | 对照 | 优化后 |
| --- | ---: | ---: | ---: |
| 16 比特 MPS，最大键维 16 | 24 | eager 838.10 ms | Jittor 整步回放 503.39 ms |
| 5 比特 MPS，无截断 | 20 | eager 100.19 ms | 开启 CUDA Graph 9.62 ms |
| 6 比特，4 个 Hessian 向量积 | 10 | 分别构图 140.94 ms | 复用一阶梯度 85.88 ms |

16 比特下，23 次实际回放最慢 517.72 ms，每步同步后均有 51,255 个存活算子，没有 CUDA Graph 启动。5 比特下，19 次回放中有 17 次使用 CUDA Graph。两组线路的截断方式和规模不同。长尾结果仅覆盖本次样本，无法排除其他线路或冷缓存下的编译停顿。高阶测试比较四个方向的结果，保留图仍会占用显存。

```bash
python scripts/gpu_benchmark.py mps --qubits 16 --repeats 24
python scripts/gpu_benchmark.py mps_graph --qubits 5 --repeats 20
python scripts/gpu_benchmark.py hvp --qubits 6 --repeats 10
```

### 5.6 Pauli 测量内核与融合构图优化（`4699b3e`）

2026-12-17 在一张 RTX 6000D 上对比 `f66b735`（基线）与 `4699b3e`（本次），环境为 CUDA 12.8、Jittor 2.0.2、TensorCircuit-NG 1.10.0、TensorNetwork-NG 0.5.4。两个版本使用同一 Python 环境和各自独立的 Jittor 缓存，每个测点单独启动进程，按 AB/BA 交替运行，进程绑定同一 CPU 核，关闭 TF32。线路为 `complex64`、`greedy` 缩并器的 TFIM，参数为 `float32`，随机种子 1234。稳态取首调后的同步中位数，显存为 Jittor 分配器记录的活跃张量峰值。第 1–4 节的跨框架数据来自 L20Z，本节未重测其他框架。

本次改动对固定实系数的 Pauli 和不再显式生成 `Hψ`，单次遍历振幅并用双精度累加。对角项和相邻的同翻转项复用已读取的振幅。自动融合改为一次打包每项的翻转位、符号和相位，减少逐项构图和冗余拷贝。

#### 24 比特独立 Pauli 内核（前向，`jt.no_grad`）

| 哈密顿量 | 接口 | 基线 | 本次 | 变化 | 峰值显存 |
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

全部 12 组内核配置均提速，数值与基线一致。

#### VQE 能量与梯度（4 层，标注除外）

“自动融合”使用原有的 `c.expectation_ps` 求和写法，“显式融合”使用 `K.pauli_expectation`。每个测点两次独立进程取平均。

| 线路 | 路径 | 模式 | 基线 | 本次 | 变化 | 峰值显存 |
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

所有 Capture Graph 测点在计时窗口内均实际启动 CUDA Graph，两版能量和梯度范数一致。自动融合 Eager 的提速来自测量构图：24 比特下逐项期望与求和两段从 48.3 ms 降至 10.7 ms，线路演化与反向耗时不变。整图回放时 Python 构图已被消除，12/20 比特耗时以线路缩并为主，因此自动融合的 CUDA Graph 回放与基线持平。

#### 冷启动（隔离 CUDA 算子缓存，单次首调）

| 线路 | 模式 | main (`dea7d97`) | 基线 (`f66b735`) | 本次 (`4699b3e`) | 相对基线 |
| --- | --- | ---: | ---: | ---: | ---: |
| 12 比特 × 4 层 | Eager | 35.02 s | 28.43 s | 29.18 s | +2.6% |
| 12 比特 × 4 层 | Capture Graph | 35.02 s | 29.50 s | 29.23 s | −0.9% |
| 20 比特 × 10 层 | Eager | 59.02 s | 34.09 s | 30.00 s | −12.0% |
| 20 比特 × 10 层 | Capture Graph | 60.54 s | 33.87 s | 29.65 s | −12.5% |

`main` 列沿用第 5.2 节同卡数据。12 比特的差异在单次冷启动波动范围内。20 比特的 `fuse_transpose` 编译变体从 4 种降至 3 种（含 `cutt_transpose` 共 5 → 4 种），复用磁盘缓存的新进程首调从 0.62–0.65 s 降至 0.50–0.51 s。

#### 其他路径

- **`DMCircuit` 8 比特 × 2 层**：Eager 52.56 → 52.67 ms，Capture Graph 3.48 → 3.48 ms，稳态均无新增 JIT 内核。
- **`K.vvag` 10 比特 batch 64**：`native=True` 67.3 → 68.3 ms，`native=True, chunk_size=8` 554.8 → 555.1 ms，峰值显存与数值均不变。默认循环模式加 `chunk_size=8` 为 3.62 → 3.82 s（单进程样本，+5.6%），该路径代码仅改为对单个张量直接切片。
- **稀疏哈密顿量**：`spmm` 与 COO/CSR 计算路径未改动，第 4.2、4.3 节的稀疏测点不受本次改动影响，本节未重测。

功能回归：CPU 全量 1,135 项通过（62 项跳过），CUDA 回归加 `JTTC_LARGE_VQE=1` 共 247 项通过，24/26 比特 `memory` 与 `fusion --check-hvp` 检查全部通过。

更多执行模式选型与使用建议见 [使用指南](usage.md#11-性能选型与常见问题排查)。
