# GPU 性能评测

本报告记录 Jittor、PyTorch、JAX 和 TensorFlow 的 GPU 评测。仓库内的 [性能对照工具](../tools/performance/README.md) 用于复现独立的 Jittor/PyTorch eager 对照流程。完整图表和 CSV 一并发布在 [Git 仓库的性能数据目录](https://github.com/Jittor/jittor-tensorcircuit/tree/main/docs/performance)。

## 评测方法

| 项目 | 设置 |
| --- | --- |
| 日期与设备 | 2026 年 11 月，单张 NVIDIA L20Z 80 GB |
| 精度 | `complex64`，各后端关闭 TF32 |
| TensorCircuit-NG | 1.10.0（`85b41063`），各后端使用同一套线路和输入 |
| Jittor | 2.0.2，CUDA 12.2。主扫描使用核心 `52571d644`，采样精度复测使用 `4f48361fb` |
| 插件 | 主扫描使用 `32e420f`，部分补测使用 `54ad153`，两者的插件运行时代码相同 |
| 其他后端 | PyTorch 2.14.1+cu126、JAX 0.10.2、TensorFlow 2.21.0 |
| 执行模式 | 默认 eager。整图模式包括 Jittor `capture_step` 加 CUDA Graph、JAX `jit`、TensorFlow `tf.function` 和 XLA |
| 计时 | 每个测量点使用独立进程，单独记录首调。预热 3 次后最多采样 30 次，每次同步全部输出，以中位数报告稳态耗时 |
| 数值检查 | 逐元素比较能量和梯度，采样对照 float64 逆累积分布函数（CDF） |

反转后端顺序复测了 109 个测量点。两轮耗时之比的中位数为 1.000，10%–90% 分位范围为 0.970–1.042。[两轮复测数据](performance/data/round_stability.csv)

## VQE 能量与梯度

[项目 README](../README.md#gpu-性能)中的曲线展示了 4 层横场伊辛模型（TFIM）VQE 随比特数变化的单次调用耗时。eager 模式下，4–20 比特的 PyTorch 耗时为 Jittor 的 1.6–2.1 倍。24 比特时，Jittor 和 PyTorch 分别耗时 0.487 秒和 0.454 秒。

![各后端相对 Jittor 的单次耗时比](performance/figures/fig3_speedup_vag.png)

图回放缩短了 Jittor 单步耗时。20 比特时，Jittor CUDA Graph、JAX jit 和 TensorFlow XLA 分别耗时 25.8、16.2 和 22.7 毫秒。

![Jittor eager、capture 和 CUDA Graph 耗时](performance/figures/fig5_jittor_modes.png)

### 稀疏哈密顿量

24 比特、4 层时，Jittor CUDA Graph 的单次耗时为 47.3 毫秒，JAX jit 为 127 毫秒，TensorFlow 图模式为 58.7 毫秒。

![稀疏哈密顿量 VQE 能量和梯度耗时](performance/figures/fig_sparse_vag.png)

### 上游基准复测

复测沿用 TensorCircuit-NG 的 20 比特、10 层基准。下表列出首轮单次调用耗时的中位数，单位为秒。

| 后端与模式 | 稀疏哈密顿量 + OMECO | 稀疏哈密顿量 + greedy | Pauli 和 |
| --- | ---: | ---: | ---: |
| Jittor eager | 0.168 | 0.234 | 0.293 |
| PyTorch eager | 0.401 | 0.443 | 0.511 |
| Jittor CUDA Graph | 0.0143 | 0.0201 | 0.0385 |
| JAX jit | 0.0115 | 0.0157 | 0.0245 |
| TensorFlow 图模式 | 0.0656 | 0.0728 | 0.0953 |

## 批量梯度与训练

10 比特、4 层时，`K.vvag(f, native=True)` 对批量大小 1–256 的单次调用耗时为 79–82 毫秒。批量大小为 256 时，PyTorch `torch.vmap` 耗时约 132 毫秒。

![批量梯度耗时随批量大小变化](performance/figures/fig7_batch_vvag.png)

100 步梯度下降的总耗时包含首步。图中分别给出 12 和 18 比特、4 层 TFIM VQE 的结果。

![100 步梯度下降的端到端耗时](performance/figures/fig8_time_to_solution.png)

已有 Jittor 算子缓存时，12 比特线路从 1 层增至 32 层，Jittor CUDA Graph 首调从 2.4 秒增至 2.9 秒。32 层时，JAX jit 和 TensorFlow XLA 的首调分别为 74 秒和 226 秒。

![首次调用耗时随线路深度变化](performance/figures/fig6_first_call_depth.png)

清空算子缓存后，Jittor eager 对 12 比特、4 层线路的首调为 62 秒，对 20 比特、10 层线路的首调为 87 秒。首调计时包含对应算子的编译。

## 前向运行与显存

下表列出 4 层 TFIM VQE 在本次扫描中完成的最大比特数。

| 后端 | 能量与梯度 | 仅前向 |
| --- | ---: | ---: |
| Jittor | 24 | 28 |
| PyTorch eager | 26 | 26 |
| JAX jit | 26 | 26 |
| TensorFlow XLA | 26 | 28 |

![仅前向计算的耗时](performance/figures/fig2_vqe_forward_scaling.png)

![能量和梯度计算的峰值显存](performance/figures/fig4_memory_vag.png)

## 采样、噪声线路与 MPS

采样组每次抽取 8192 个样本。24 比特时，Jittor CUDA Graph 耗时约 10.3 毫秒，JAX jit 耗时约 1.8 毫秒。Jittor 采样结果通过 float64 逆 CDF 核对。[采样图](performance/figures/fig_sample.png)

`DMCircuit` 测试使用 2 层带退极化噪声的线路和应用了[张量网络补丁](performance/tensornetwork-ng-fixes.patch)的 TensorNetwork-NG 0.5.4。12 比特时，Jittor CUDA Graph 耗时约 62 毫秒，JAX jit 和 TensorFlow XLA 各约 22 毫秒。[噪声线路图](performance/figures/fig_dm_vag_tnsorted.png)

`MPSCircuit` 测试的最大键维数为 16。32 比特时，Jittor eager、JAX jit 和 TensorFlow 图模式分别耗时 13.6、0.146 和 0.385 秒。[MPS 图](performance/figures/fig_mps_vag.png)

## 评测文件

- [全部测量点](performance/data/all_results.csv)记录首调、延迟分位数、显存和运行状态。
- [最大比特数](performance/data/max_qubits.csv)记录各执行模式的最大通过规模及后续失败状态。
- [正确性检查](performance/data/crosscheck.csv)保留各测量点的结果，包括修复前的采样记录及复测。
