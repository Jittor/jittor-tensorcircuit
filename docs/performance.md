# 正确性约束下的性能开发

更新日期：2026-10-17；最近性能测量日期：2026-10-17。

目标是在保持回归正确性的前提下，让常见 TensorCircuit Jittor 工作流接近或超过 PyTorch。当前为第三阶段（性能优化）；`v0.1.0b1` 的功能验收不是性能对等声明，不以跳过测试或缩小支持合同换取速度。

## 当前结论：哪些等待上游，哪些可以继续

插件已减少小矩阵的包装开销，并完成 CPU/CUDA 的 native VVAG 扩围与真实 PyTorch 对照。原生复数 GEMM 仍需上游优化，但当前没有完整的端到端耗时分解，不能断言所有工作流主要受限于它。

- **优先反馈上游：complex64 GEMM/batched GEMM。** 固定 Jittor 2.0.0 基线的 CPU MKL/CUDA cuBLAS dispatch 未接入复数。优化后源码的 64×64 CPU matmul 单轮仍比 PyTorch 慢约 54.88 倍（§6）；本轮 CUDA 4–64 阶接近 PyTorch，256 阶单轮慢约 2.24 倍（§7）。这些是包含 adapter、构图和同步的接口时间，不是纯 kernel 倍数。原因、owner 和关闭条件见 [core-gaps §3.11](jittor-core-gaps.md#311-原生-complex-gemmbatched-gemm-加速)。
- **插件可以继续：native `vmap/vvag` 扩围与集成。** §7 的 CPU/CUDA 4 比特 TFIM 覆盖 batch 1/2/4/8，另测 6 比特、3 层、batch 4。batch 8 时 native 相对默认 loop 的 p50 快约 6.10–6.60 倍，完整值/梯度对齐；batch 1 反而较慢。保留显式 opt-in，继续扩大实际线路规模与变换组合，不能直接改默认路径。
- **已完成的插件优化：guarded 二维 `matmul`。** 源码 `02c68b1` 对满足条件的普通稠密矩阵省去 einsum 解析和 reshape 规划；转置 view 等边界保留原路径。验证口径见 §6，不将该改动归为上游 complex GEMM 修复。
- **插件局部优化：AD 包装复用。** `grad` 预构造 value-and-grad 包装，`vvag` 首次合法调用后复用 map 包装；不缓存目标、pytree 或调用结果，保留 positional alias、闭包与重复叶子的合同。这不是 native 批处理收益的来源，不提前宣称 VQE 加速。已有 `capture_step` 的内部 AD 小探针正确，完整确定性 VQE step 仍待试验。
- **另行反馈上游：图重放输出的外部求导合同。** CPU capture/replay 后外部求导错误为零，因此不能直接接成通用 `K.jit`，见 [core-gaps §3.9](jittor-core-gaps.md#39-图重放输出的外部-ad-合同)。这不阻止插件试验内部已完成 AD 的确定性整步；首次调用的开销也仍需分层 profile，不能全部归因于核心编译。

§2 是已发布 wheel 的基线，§6 是源码 `02c68b1` 的独立对照，§7 是当前 P3 源码候选的扩围，不混用结果或改写发布附件。文档交付和后续任务见[开发计划](development-plan.md)。

## 1. 基准口径

实现位于 `tools/performance/`，使用 TensorCircuit-NG `examples/benchmark_jax_vs_torch_vqe.py` 的 TFIM Hamiltonian 与 RZZ/RX ansatz 作为参考。没有修改上游已弃用的 `benchmarks/`。

双方采用相同的 `expectation_ps` Pauli 项求和、`plain` 固定收缩顺序、complex64 状态/矩阵与 float32 参数/损失/梯度。这不复现原参考脚本的 sparse Hamiltonian、OMECO 路径搜索或函数编译时间，不能直接和其历史数字比较。初始 workload 为：

- complex64 `matmul`；
- 稠密 TFIM VQE 前向；
- 同一 VQE `value_and_grad`；
- 默认 `vvag`：Jittor loop 对 PyTorch native vmap；
- 显式选用的 `vqe_vvag_native`：Jittor `native=True` 对 PyTorch native vmap，不改变插件默认路径。

每个 backend/workload 在独立解释器执行，Jittor 和真实 PyTorch 不进入同一进程。记录固定输入、源码 commit/tree、安装 wheel 来源、框架/依赖版本、硬件、线程与 CPU affinity；先确认真实设备。NumPy/SciPy/TC/TN 版本不一致或缺失时不给性能比；核心源码检查包括 `backends/`。每次计时重新调用函数并同步全部结果，包括完整梯度，不对同一个已物化 lazy Var 重复同步冒充计算。host fetch、导入、设置和输入迁移不计入稳态时间。

记录 first-call、warmup、逐次样本、p50/p90。现有 JIT 缓存不清空，因此 first-call 不是保证冷缓存的编译时间。首末完整输出先做进程内重现检查，再跨框架逐元素比较值和梯度的 shape/dtype/有限性，容差 `rtol=2e-4, atol=2e-5`；全部通过才输出 Jittor/PyTorch 耗时比。比值大于 1 表示 Jittor 慢。失败、超时或缺少 oracle 时没有性能比。

运行方法和独立 CUDA oracle 安装见 [工具说明](../tools/performance/README.md)。默认 CPU-only oracle 只能用于 CPU 对标；§7 使用另建的真实 CUDA PyTorch 环境。独立安装 CUDA 正确性验收与 CUDA 性能对标仍是两类证据。

## 2. 发布 wheel 的 CPU 基线

固定已发布的 `0.1.0b1` wheel、Jittor 2.0.0 tree `e0d9446`、TC-NG `e606e50b` 和真实 PyTorch `2.5.1+cpu`。CPU 报告为 Intel Xeon，双方线程数 1、相同 affinity；Jittor 使用正式 CPU profile 的 `JT_BUILD_USE_MKL=0`。两套解释器均为 Python 3.11.13、NumPy 1.26.4、SciPy 1.17.1、TensorNetwork-NG 0.5.1。两轮完整独立运行均通过所有五项对比，每项预热 3 次、正式计时 30 次。

VQE 为 **4 qubit、2 layer、batch 2**，矩阵为 **64×64**。以下为两轮各自 p50 的范围，不是置信区间；时间单位 ms，比值是同轮 Jittor/PyTorch：

| workload | Jittor p50 | PyTorch p50 | Jittor/PyTorch |
| --- | ---: | ---: | ---: |
| complex64 matmul | 2.874–2.878 | 0.0466–0.0474 | 60.66–61.78 |
| VQE forward | 8.626–8.992 | 8.185–8.199 | 1.05–1.10 |
| VQE value-and-grad | 10.982–11.189 | 14.877–16.477 | 0.68–0.74 |
| VQE 默认 VVAG | 21.326–21.897 | 17.798–18.361 | 1.16–1.23 |
| VQE native VVAG（显式 opt-in） | 14.412–14.711 | 17.582–18.178 | 0.81–0.82 |

两轮完整比较的最大绝对误差：matmul `2.41e-7` 以下；VQE 单样本 loss 为 0、gradient `2.39e-7` 以下；两条 VVAG 路径 loss `4.77e-7` 以下、gradient `3.58e-7` 以下。结果不是只比较损失或梯度范数。

另以相同协议单独补测 **256×256** complex64 matmul：Jittor p50 **176.632 ms**，PyTorch **1.182 ms**，比值 **149.48**；p90 分别 **177.611/1.330 ms**，最大绝对误差 `3.06e-7` 以下，退出 0。该尺寸只运行一轮，原始数据在 `cpu-matmul-256`；它说明差距不只出现在最小矩阵，但仍不是完整尺寸扫描或纯 kernel profile。

稳态收益不代表首次调用也更快：在已有 JIT 缓存的新进程内，Jittor 的 VQE forward first-call 约 5.4 秒，value-and-grad 约 10.8 秒，native VVAG 约 11.0–11.4 秒；对应 PyTorch 约 0.012–0.013、1.76–1.86、1.65–1.81 秒。这里仍排除导入/设置，包含首次构图、kernel 编译或缓存加载及同步，不能据此直接归因为“冷编译耗时”。短任务与长期迭代必须分别评估，下一批需要分离首次开销来源。

结论限于这些小型 CPU 场景：稳态单样本梯度和显式 native 批处理已有优势；默认 loop 稍慢；独立复数矩阵收缩存在明显差距。native 相对本轮 Jittor loop 的 p50 约快 1.45–1.52 倍，但这不授权改变默认路径，也不外推大 batch、大 qubit、CUDA 或 sparse 工作流。

原始证据归档在 `jittor-lab/_state/tensorcircuit-docs-perf-20261016/`：`cpu-run-2`、`cpu-run-3` 的 log/JSON/NPZ/`.done=0`，以及 `performance-summary.json`。诊断轮不纳入表格，没有改后端实现或放宽数值容差来获得以上结果。

## 3. 优化顺序与责任划分

| 优先顺序 | 接口/机制 | 当前可以推进的工作 | 是否需要上游 |
| --- | --- | --- | --- |
| 1 | `matmul/einsum/tensordot` 的复数收缩 | guarded 二维 matmul 已完成；继续扩展矩阵/门收缩形状及 profile，不扩张到未经验证的布局和广播路径 | 原生 complex GEMM/batched GEMM 加速仍需核心支持（core-gaps §3.11）；CUDA transpose 中间节点 AD 另见 core-gaps §3.12 |
| 2 | `vmap/vvag` 批量电路 | CPU/CUDA batch 1/2/4/8 与 6 比特控制组已通过；继续扩大 qubit/depth、实际线路和变换组合，保留 loop/PyTorch 双重参考 | 稠密基础算子已有规则，不必等待 sparse；SparseVar/custom callback 等缺规则的路径另记 core-gaps §3.8 |
| 3 | 重复 `value_and_grad` 的 Python 构图 | 试验已有 `capture_step` 捕获内部已完成 AD 的确定性整步，检查新输入、重捕获和 stats/refused | 外部 AD 链尚不保留，不能直接替换 `K.jit`；精确边界见 core-gaps §3.9 |
| 4 | AD 包装与 pytree 处理 | grad/vvag 包装已复用；继续按 profile 评估树处理，不缓存跨调用的目标/结构或忽略函数修改容器的情况 | 这些局部整理可由插件完成；准备梯度目标的 clone 是共享 storage 的独立图节点，不能当作大块复制删除 |
| 5 | RNG、scan、SVD/MPS、sparse、interop | 补场景级吞吐、同步次数、峰值内存与不同 shape，再决定 fallback 替换 | 只将精确复现且涉及核心能力的需求加入 core-gaps，不把未测项目都称为上游阻塞 |

## 4. 图重放的已验证边界

固定核心已有 `jt.capture_step`。2026-10-16 的 CPU 小探针以 `sum(x*x)`、新输入 `[2]/[3]/[4]` 验证：内部完成 value-and-grad 时结果正确，计数包含真实 capture/replay；但在返回值外部再调用 `jt.grad`，后两次梯度为 0 而非 6/8。返回 buffer copy 没有外部 AD 边，属于核心 step replay 与可组合函数的合同差异。

这不是 TensorCircuit VQE capture 已通过，也不是 CUDA graph 性能结论。下一批可以测试完整确定性 VQE step；必须检查输入值变化、shape/dtype 变化、重复调用、输出副本/别名、真实设备，以及外部 AD 被明确拒绝。随机流、Python 副作用和优化器状态需单列合同，不能只凭一次 forward 数值正确就启用。

## 5. 后续验收门槛

任何运行时优化先跑受影响接口的差分和负向测试，再执行 CPU 全量及 CUDA 定向；影响线路构图、AD、device、batching 或生命周期时，重新执行完整 CUDA profile。保留全部既有节点（当前 927 项，包含上一轮 878 项及 beta 的 786 项）及严格 xfail 边界，不删除失败或降低容差换取速度。

独立 CUDA oracle 已建立；继续扩围矩阵尺寸与非连续布局、qubit/depth/batch、不同线程、first-call 与稳定重复运行、峰值内存、kernel launch/同步次数。先按 workload 给出结论，再讨论总体对标；不设置未经测量的“所有接口都必须更快”保证。较大的核心修改继续只提交精确需求与验收标准，等待上游。

## 6. 插件二维 matmul 快速路径

2026-10-16，源码 `02c68b1` 在 `JittorBackend.matmul` 增加小范围分流：两输入均为普通二维 Var、相同 float32/float64/complex64/complex128、收缩维相等、各轴非空、storage 连续且无 live last-two-axis transpose view 时，直接调用 `jt.matmul`。其余情况仍使用原有 einsum。检查只读取 metadata，不增加同步、host fetch 或逐样本循环；没有删去 AD 的目标 clone，也没有改默认 native vmap/jit 策略。

初步 cProfile 定位到小矩阵调用中的表达式解析、标签规划和 reshape 开销，因此优化目标是接口包装成本，而非替换核心 kernel。新增转置保护来自独立 CUDA 复现：原生 GEMM 的 transpose-base 替换会丢失对中间节点的梯度，见 [core-gaps §3.12](jittor-core-gaps.md#312-cuda-gemm-对-transpose-中间节点的求导)。保留原有路径后该梯度正确，不能仅检查最终数值或 base 梯度。

基准新增显式 `--plugin-source`，只把候选代码注入 Jittor 子进程，记录实际加载路径、Git HEAD/tree/dirty 状态和各 Python 文件 SHA256，并核对计时前后源码未变。默认模式仍严格要求已安装的 beta wheel，真实 PyTorch、固定核心/TC 和设备检查不放宽。下述源码对比不是新的 wheel 安装验收，也不更新既有 release。

仍使用 §2 的固定核心/TC、独立 beta wheel 环境和真实 PyTorch CPU oracle，数值计算单线程、相同 affinity、相同输入及同步口径。本组性能和定向测试显式设置 `JT_USE_PARALLEL_OP_COMPILER=0`（记录在脚本与 Jittor worker 日志）；它控制编译并行度，不是数值计算线程数。基线为已发布 wheel，候选仅 `backend.py` 的运行时内容改变（SHA256 `8228bdba780a3e8c5cbe4f3865b25cac04eec3549807240cc59b548c0db506f3`）；其余四个模块哈希相同。小矩阵每项 warmup 5/repeat 100，完整执行两轮，第二轮交换基线/候选顺序。下表为两轮 p50 范围，单位 ms；加速比为同轮基线/候选，不是置信区间：

| complex64 matmul | 基线 p50 | 候选 p50 | 加速比 | 候选/PyTorch |
| --- | ---: | ---: | ---: | ---: |
| 2×2 | 0.07727–0.07804 | 0.02016–0.02032 | 3.80–3.87 | 0.91–0.92 |
| 4×4 | 0.07517–0.07527 | 0.02050–0.02082 | 3.61–3.67 | 0.94–0.95 |
| 16×16 | 0.10164–0.10293 | 0.04692–0.04701 | 2.17–2.19 | 1.99–2.04 |

完整输出最大绝对误差分别小于 `6.0e-8`、`2.4e-7`、`1.8e-7`。以上只计前向 matmul；梯度正确性由差分回归覆盖，不代表矩阵 backward 吞吐已测。2×2/4×4 在这两轮与 PyTorch 接近并略快，但不推广为更大矩阵或总体后端性能对等。

另做一轮 §2 同配置的 64×64 与 4 qubit/2 layer/batch 2 控制组（warmup 3/repeat 30），全部值、shape、dtype、完整梯度和设备检查通过：

| workload | 基线 p50 ms | 候选 p50 ms | 基线/候选 |
| --- | ---: | ---: | ---: |
| complex64 64×64 matmul | 2.840 | 2.789 | 1.018 |
| VQE forward | 8.599 | 8.760 | 0.982 |
| VQE value-and-grad | 10.783 | 10.985 | 0.982 |
| VQE 默认 VVAG | 21.918 | 22.159 | 0.989 |
| VQE native VVAG | 14.566 | 14.382 | 1.013 |

VQE 的四项前后差异约 1–2%，其中前三项候选略慢；只有一轮控制，不据此认定端到端收益或对变化作因果归因，本批不宣称 VQE 加速。最大绝对误差仍为单样本梯度 `2.39e-7`、批量损失 `4.77e-7`、批量梯度 `3.58e-7` 以下。64×64 候选仍比同轮 PyTorch 慢约 **54.88 倍**，说明减少包装开销没有解决 §3.11 的复数 GEMM 加速缺口。256×256 未在本批重测，§2 的数字仍是发布 wheel 的历史基线。该批未配置 CUDA 性能 oracle，CUDA 正确性回归不作为加速证据；后续真实 CUDA 对照见 §7。

本轮原始证据目录为 `jittor-lab/_state/tensorcircuit-plugin-perf-20261016/`，最终对比采用 `final-matrix-*`、`final-workflow-*` 及 `results-summary.json`，保留逐次计时、log/JSON/NPZ、完成标记和源码哈希。未带 `final-` 的早期性能试验没有最终 transpose 保护，只作为诊断记录，不混入上述表格。

完整 CPU 回归为 **870 passed、8 skipped**（4301.48 秒），8 项为物理 CUDA 设备测试，正常退出且运行时源码哈希一致。完整回归采用默认 16 路 op 编译，数值线程仍为 1；测试总耗时含编译与独立参考进程启动，不作为上表的性能计时。

完整 CUDA 回归为 **877 passed、1 strict xfailed、0 skipped**（2038.10 秒），唯一 xfail 是既有 CuPy 13.6.0 负步长 DLPack 导出。两端各 878 个节点，原 beta 的 786 项全部保留；skip/xfail 集合未放宽。数值回归与最终 14 组性能记录的运行时源码哈希一致，退出码、完成标记和 XML 核验均通过。CPU/CUDA 定向回归各 74 passed，独立纯工具回归 56 passed；Black、mypy、capability check 和 diff check 通过。

## 7. 当前 P3 候选：批量线路与 CUDA 扩围

2026-10-17，基于 `b6e54ee` 的源码候选加入 AD 包装复用；运行时仅 `backend.py` 相对该基线改变，SHA256 为 `0a7bb9e3cc1966d3194d1ac9ca2da6c5c4e11ccef511c694ada2e674cd37872a`。其余四个模块不变，Jittor/TC 仍用 §2 的固定源码。这是源码验证，不是新 wheel 的安装验收；以下 native/loop 对比也不是本次包装复用的前后加速比。

每项 warmup 3/repeat 30，数值线程 1、相同 affinity，`JT_USE_PARALLEL_OP_COMPILER=16`。CPU 使用原独立 PyTorch `2.5.1+cpu`；CUDA 使用新建的 `2.5.1+cu121` oracle，同为 Python 3.11.13，四项共同依赖版本完全匹配。双方使用同一物理 NVIDIA L20Z、逻辑 GPU 0，关闭 TF32。Jittor 使用 CUDA 12.2/cuDNN 8，PyTorch 使用其 wheel 的 CUDA 12.1/cuDNN 9.1；没有向 PyTorch 注入 Jittor toolkit，所得结果是框架栈对比。

CPU 7 组配置/16 项比较、CUDA 12 组配置/21 项比较全部通过。归档审计重新检查了 74 份 worker 记录、输入、全部输出/梯度、统计、模块哈希和核心/TC 来源，并复核同配置 native 与 loop 的完整输出一致。矩阵与线路的结果分开解释。

### 7.1 稠密 TFIM 批量梯度

时间为 p50、单位 ms；区间表示两轮各自 p50 的范围，不是置信区间。4 比特/2 层的 batch 2、8 各两轮，其余各一轮。PyTorch 列取 native VVAG 的对应独立参考进程。

| 设备 | 比特/层/batch | Jittor loop | Jittor native | PyTorch native | native/PyTorch |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU | 4/2/1 | 11.566 | 15.364 | 19.275 | 0.797 |
| CPU | 4/2/2 | 22.804–23.457 | 16.330–16.637 | 17.995–17.998 | 0.907–0.925 |
| CPU | 4/2/4 | 49.025 | 15.150 | 17.616 | 0.860 |
| CPU | 4/2/8 | 96.711–97.933 | 15.865–15.980 | 18.147–18.188 | 0.874–0.879 |
| CPU | 6/3/4 | 99.463 | 34.111 | 38.596 | 0.884 |
| CUDA | 4/2/1 | 14.704 | 18.717 | 24.703 | 0.758 |
| CUDA | 4/2/2 | 29.729–31.111 | 17.645–18.317 | 23.695–24.432 | 0.722–0.773 |
| CUDA | 4/2/4 | 60.020 | 17.923 | 23.111 | 0.776 |
| CUDA | 4/2/8 | 113.050–118.060 | 17.663–17.889 | 23.759–24.742 | 0.714–0.753 |
| CUDA | 6/3/4 | 128.441 | 37.417 | 50.184 | 0.746 |

native 相对默认 loop 的同轮 p50：batch 8 在 CPU 快 **6.10–6.13 倍**、CUDA 快 **6.40–6.60 倍**；但 batch 1 分别慢约 33%/27%。因此保留 `native=True` 显式选择，不改变默认行为。CPU batch 2 第二轮的 native/PyTorch p90 为 1.169，其他已测 native VVAG 的 p90 比均小于 1；中位数优势不等于所有尾部延迟都更优。

4 比特/2 层的单样本控制组各一轮：CPU forward/value-and-grad 的 Jittor/PyTorch p50 为 1.046/0.788，CUDA 为 1.088/0.689。CPU 全部线路最大损失/梯度绝对误差分别为 `9.54e-7`/`5.07e-7` 以下；CUDA 分别为 `1.29e-5`/`3.28e-6` 以下，未放宽 §1 的容差。

first-call 仍需单独考虑：本轮 VVAG 的 Jittor CPU 为 0.79–10.48 秒、CUDA 为 2.81–37.35 秒；对应 PyTorch 为 0.87–1.55 秒、1.68–2.13 秒。缓存未清空且各配置顺序运行，这些不是冷编译或纯 kernel 数据，不以单个较快 first-call 推断重放/compile 已具备。

### 7.2 CUDA complex64 matmul

以下只计连续二维矩阵前向；64 阶两轮，其余一轮。单位 ms。

| 矩阵尺寸 | Jittor p50 | PyTorch p50 | Jittor/PyTorch |
| --- | ---: | ---: | ---: |
| 4×4 | 0.03870 | 0.04542 | 0.852 |
| 16×16 | 0.03902 | 0.04658 | 0.838 |
| 64×64 | 0.04226–0.04489 | 0.04761–0.05091 | 0.830–0.943 |
| 256×256 | 0.11974 | 0.05342 | 2.241 |

256 阶的 p90 为 0.13716/0.07262 ms（比值 1.889）；所有矩阵的最大绝对误差小于 `2.41e-7`。4–64 阶在当前同步接口口径下接近 PyTorch，256 阶出现差距，但不能套用 CPU 的数十倍慢速结论。原生复数库加速需求仍见 [core-gaps §3.11](jittor-core-gaps.md#311-原生-complex-gemmbatched-gemm-加速)。

独立 batched GEMM、矩阵 backward、非连续布局、空维、complex128、更大线路、峰值内存和 kernel/同步次数仍未在这组性能扫描中覆盖。VVAG 通过不等于独立 batched GEMM 已完成性能验收。

### 7.3 AD 包装复用与回归

`grad` 创建时复用 value-and-grad callable，`vvag` 在梯度目标检查通过后首次构建 map callable，保持原异常顺序。每次调用仍重新准备目标和 pytree，异常后重试也不复用旧状态；没有删除 clone、增加 host fetch 或修改默认 jit/vmap/RNG。新增 11 项检查覆盖跨调用 shape/容器/kwargs、重复叶子、positional alias、闭包、辅助输出、异常恢复与二阶组合，CPU/CUDA 定向各 74 项通过。

完整 CPU 为 **919 passed、8 skipped**（1845.00 秒）；完整 CUDA 为 **926 passed、1 strict xfailed、0 skipped**（1986.97 秒）。两端各 927 节点，保留上一轮全部 878 项及 beta 的 786 项；新增 49 项全部通过。退出码、完成标记、运行时哈希和 XML 审计通过，skip/xfail 节点及原因未变，CPU 跳过的八项在 CUDA 全部通过。会话结束后仅更新能力评估元信息及其固定基线断言，单独复验纯工具回归 95 passed；运行时和数值测试未变。Black、mypy、capability check、diff check 通过。

在上述回归与扫描结束后，单独完成两轮 CPU 包装层对照，第二轮交换基线/候选顺序。基线为 `b6e54ee`（已含 guarded matmul），不是发布 wheel；目标为 float32 `sum(x*x)`，单样本 16 元素、批量 8×16，每项 warmup 10/repeat 300，fresh 调用并同步全部返回值，首末输出检查解析值/梯度、shape/dtype 和 CPU 驻留。以下是两轮 p50 范围，单位 ms；没有置信区间：

| 接口 | 基线 p50 | 候选 p50 | 同轮基线/候选 |
| --- | ---: | ---: | ---: |
| grad | 0.03705–0.03722 | 0.03535–0.03642 | 1.022–1.048 |
| value_and_grad（未改动控制组） | 0.03806–0.03828 | 0.03748–0.03838 | 0.997–1.016 |
| vvag loop | 0.63499–0.63580 | 0.61107–0.63334 | 1.003–1.040 |
| vvag native | 0.09963–0.09978 | 0.09324–0.09506 | 1.050–1.068 |

这里观察到的是小规模包装开销下降，loop 收益较小且两轮有波动；不据此宣称 VQE 端到端提速或 CUDA 包装层收益。未改动控制组的 p90 在第二轮也出现回退，尾部波动仍需更长重复实验。早期与环境安装重叠的微基准仅保留作诊断，不纳入上表；最终证据使用 `micro-final-*`，解析检查在运行时执行，没有单独保存微基准 NPZ。

原始数据与审计脚本归档于共同父目录的 `jittor-lab/_state/tensorcircuit-p3-perf-20261017/`。最终 37 项扫描使用 `cpu-*`/`cuda-*` 结果，`audit-summary.json`/`.md` 保留逐项 p50/p90、first-call、完整误差与来源。包装层微基准独立于上述 VQE 比较，不将 native/loop 的数倍差异归因于包装函数复用。
