# GPU 性能测试详情

中文 | [English](benchmarks_en.md)

本文档说明 [README](../README.md#gpu-性能) 中性能曲线的测试环境、线路设置、评测口径与核心结果汇总。

## 1. 测试环境

所有对比均在单张 GPU 上运行**同一份 TensorCircuit-NG 1.10.0 代码**测得，仅切换后端与执行模式：

| 项目 | 配置 |
| --- | --- |
| GPU | 单张 NVIDIA L20Z 80 GB（驱动 550.127.08） |
| 数值精度 | `complex64`（参数 `float32`），所有后端均关闭 TF32 |
| 量子框架 | `tensorcircuit-ng 1.10.0`、`tensornetwork-ng 0.5.4` |
| 后端版本 | `jittor 2.0.2`（CUDA 12.2 + cuDNN 8）、`torch 2.14.1+cu126`、`jax 0.10.2`、`tensorflow 2.21.0` |

## 2. 评测线路与口径

- **评测负载（TFIM VQE）**：沿用 TensorCircuit-NG 上游基准的一维横场伊辛模型 $H = -\sum_{i=0}^{n-2} Z_i Z_{i+1} - \sum_{i=0}^{n-1} X_i$；线路为 $H^{\otimes n}$ 叠加多层最近邻 `rzz` + 单比特 `rx` 门，随机 `float32` 参数取自 `[-0.6, 0.6]`，除非注明均使用 `greedy` 缩并器。
- **计时与隔离**：每个测量点在独立子进程中执行，输入提前驻留 GPU；首调单独记录，丢弃 3 次预热后采集最多 20–30 次稳态样本，计时窗口内显式同步全部 GPU 输出并报告中位数（p50）。
- **正确性与可重复性**：全部测点的能量与梯度均通过逐元素数值门禁（`rtol = 2e-4`、`atol = 2e-5`；态矢量采样对照 `float64` 精确逆 CDF 误差 ≤ `6e-7`）；109 个测点反转顺序复测的中位比值为 `1.000`（p10–p90：`0.970–1.042`）。
- **执行模式**：
  - **eager**：各后端默认动态图模式。
  - **整图 / 编译模式**：Jittor 为 `K.capture_step(..., record=True)`（CUDA Graph），JAX 为 `jax.jit`，TensorFlow 为 XLA（稀疏矩阵乘与 `MPSCircuit` 等 XLA 不支持的场景回退为 `tf.function`）。PyTorch 因 `torch.compile` 在 TensorCircuit 复数线路上会回退到 eager，未列入整图对照曲线。

## 3. 核心结果汇总

| 场景 | Jittor | 对照后端 | 结论 |
| --- | --- | --- | --- |
| VQE 能量+梯度，20 比特 4 层（eager） | **0.158 s** | PyTorch eager 0.258 s | 快 1.6×；4–20 比特快 1.6–2.1× |
| VQE 能量+梯度，20 比特 4 层（整图） | **25.8 ms** | JAX jit 16.2 ms；TF XLA 22.7 ms | 与编译后端同量级 |
| 稀疏哈密顿量 VQE，24 比特 4 层（eager） | **0.136 s** | PyTorch eager 0.624 s | 快 4.6×；8–24 比特快 1.9–4.6× |
| 稀疏哈密顿量 VQE，24 比特 4 层（整图） | **47.3 ms** | JAX jit 127 ms；TF 图模式 58.7 ms | 所测后端最快，为 JAX jit 的 2.7× |
| 上游 benchmark 同设置（20 比特 10 层，Sparse+OMECO） | **0.168 s / 14.3 ms**（eager / 整图） | PyTorch 0.401 s；JAX jit 11.5 ms | eager 快 2.4×；整图与 JAX 同量级 |
| 批量梯度 `vvag`，10 比特 batch 256（eager native） | **81 ms**（整图 **2.9–6.6 ms**） | PyTorch `torch.vmap` 132 ms | 快 1.6×，耗时几乎不随 batch 增长 |
| 首次调用（整图模式），12 比特 32 层（温缓存） | **2.9 s** | JAX jit 74 s；TF XLA 226 s | 首调几乎不随线路深度增长 |
| 100 步梯度下降端到端，18 比特 4 层（含首步） | **4.7 s**（整图） | JAX jit 13.0 s；PyTorch 25.9 s；TF XLA 74.8 s | 所测后端端到端最快 |

## 4. 缓存与适用边界

- **冷缓存首调**：新机器或清空 `JITTOR_HOME` 后首次运行新线路结构需编译 CUDA kernel（12 比特 4 层约 62 s，20 比特 10 层约 87 s），编译产物持久缓存在本地，后续首调为 2–3 s。
- **80 GB 单卡最大规模（4 层 TFIM）**：仅前向推理可达 **28 比特**（PyTorch / JAX 为 26 比特，TF XLA 为 28 比特）；能量+梯度为 **24 比特**（其余后端为 26 比特）。
- **其他线路说明**：
  - 态矢量采样（24 比特 8192 shots）：Jittor 整图耗时 10.3 ms（JAX jit 1.8 ms）。
  - `DMCircuit` GPU 求导与整图回放需应用 [`docs/performance/tensornetwork-ng-fixes.patch`](performance/tensornetwork-ng-fixes.patch)（12 比特 2 层退极化噪声：Jittor 整图 62 ms，JAX jit / TF XLA 约 22 ms）。
  - `MPSCircuit`（32 比特，键维 χ = 16）：当前 Jittor eager 耗时 13.6 s，慢于 JAX jit（0.146 s）与 TF 图模式（0.385 s）。

更多执行模式选型与使用建议见 [使用指南](usage.md#11-性能选型与常见问题排查)。
