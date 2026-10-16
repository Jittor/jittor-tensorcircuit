# 正确性约束下的性能开发

更新日期：2026-10-16

目标是在保持回归正确性的前提下，让常见 TensorCircuit Jittor 工作流接近或超过 PyTorch。`v0.1.0b1` 的功能验收不是性能对等声明。本阶段先补齐用户文档，再建立可复现基线、按实测瓶颈优化，不以跳过测试或缩小支持合同换取速度。

## 当前结论：哪些等待上游，哪些可以继续

**最明显的已确认上游性能缺口是复数 GEMM，但不能据此得出“插件层暂无可优化项”。** 当前还没有端到端耗时分解，不能断言所有工作流主要受限于 Jittor；CUDA 性能也尚未与真实 CUDA PyTorch 对标。

- **优先反馈上游：complex64 GEMM/batched GEMM。** 固定 Jittor 2.0.0 基线的 CPU MKL/CUDA cuBLAS dispatch 未接入复数。CPU 64×64、256×256 矩阵测试的 Jittor/PyTorch p50 耗时比分别约 61–62、149；这些是包含 adapter、构图和同步的接口时间，不是纯 kernel 或 CUDA 倍数。原因、owner 和关闭条件见 [core-gaps §3.11](jittor-core-gaps.md#311-原生-complex-gemmbatched-gemm-加速)。
- **插件现在就能推进：native `vmap/vvag` 扩围与集成。** 现有显式 `native=True` 在本轮小型 CPU TFIM 中比 Jittor 默认 loop 快 1.45–1.52 倍，完整值/梯度对齐；还需扩大 batch、线路和 CUDA 覆盖，不能直接改默认路径。这是已有入口的实测收益，不是本批新增运行时优化。
- **插件可以试验、收益尚未验证：确定性整步重放与包装层优化。** 已有 `capture_step` 的内部 value-and-grad 小探针正确，可继续测试完整 VQE step；另外可 profile 后评估矩阵调用快速路径、AD wrapper 预构造和 pytree 处理，保留广播、空维、alias 与梯度合同，不提前宣称收益。
- **另行反馈上游：图重放输出的外部求导合同。** CPU capture/replay 后外部求导错误为零，因此不能直接接成通用 `K.jit`，见 [core-gaps §3.9](jittor-core-gaps.md#39-图重放输出的外部-ad-合同)。这不阻止插件试验内部已完成 AD 的确定性整步；首次调用的开销也仍需分层 profile，不能全部归因于核心编译。

本批提交基准工具、工具测试、文档验收记录与性能需求，不改插件/Jittor 运行时、不切换默认实现、不扩大 beta 支持声明。TensorCircuit-NG 的上手文档源码仍单独留在本地，未随插件分支推送或上线。

## 1. 基准口径

实现位于 `tools/performance/`，使用 TensorCircuit-NG `examples/benchmark_jax_vs_torch_vqe.py` 的 TFIM Hamiltonian 与 RZZ/RX ansatz 作为参考。没有修改上游已弃用的 `benchmarks/`。

双方采用相同的 `expectation_ps` Pauli 项求和、`plain` 固定收缩顺序、complex64 状态/矩阵与 float32 参数/损失/梯度。这不复现原参考脚本的 sparse Hamiltonian、OMECO 路径搜索或函数编译时间，不能直接和其历史数字比较。初始 workload 为：

- complex64 `matmul`；
- 稠密 TFIM VQE 前向；
- 同一 VQE `value_and_grad`；
- 默认 `vvag`：Jittor loop 对 PyTorch native vmap；
- 显式选用的 `vqe_vvag_native`：Jittor `native=True` 对 PyTorch native vmap，不改变插件默认路径。

每个 backend/workload 在独立解释器执行，Jittor 和真实 PyTorch 不进入同一进程。记录固定输入、源码 commit/tree、安装 wheel 来源、框架/依赖版本、硬件、线程与 CPU affinity；先确认真实设备。每次计时重新调用函数并同步全部结果，包括完整梯度，不对同一个已物化 lazy Var 重复同步冒充计算。host fetch、导入、设置和输入迁移不计入稳态时间。

记录 first-call、warmup、逐次样本、p50/p90。现有 JIT 缓存不清空，因此 first-call 不是保证冷缓存的编译时间。首末完整输出先做进程内重现检查，再跨框架逐元素比较值和梯度的 shape/dtype/有限性，容差 `rtol=2e-4, atol=2e-5`；全部通过才输出 Jittor/PyTorch 耗时比。比值大于 1 表示 Jittor 慢。失败、超时或缺少 oracle 时没有性能比。

运行方法见 [工具说明](../tools/performance/README.md)。默认 CPU-only oracle 只能用于 CPU 对标；CUDA 对标必须另建真实 CUDA PyTorch 环境。当前独立安装 CUDA 正确性验收不能替代 CUDA 性能对标。

## 2. 首批 CPU 结果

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

原始证据归档在 `jittor-lab/_state/tensorcircuit-docs-perf-20261016/`：`cpu-run-2`、`cpu-run-3` 的 log/JSON/NPZ/`.done=0`，以及 `performance-summary.json`。首轮 `cpu-run-1` 的前三项因工具按父目录名字误判真实 PyTorch，未形成可比结果；已修工具并增加回归测试，诊断轮保留但不纳入表格。没有改后端实现或放宽数值容差来获得以上结果。

## 3. 优化顺序与责任划分

| 优先顺序 | 接口/机制 | 当前可以推进的工作 | 是否需要上游 |
| --- | --- | --- | --- |
| 1 | `matmul/einsum/tensordot` 的复数收缩 | 测量不同矩阵与门收缩形状；profile 解析、构图、执行成本；评估保留广播/空维合同的 guarded fast path | 原生 complex GEMM/batched GEMM 加速需要核心 dispatch、kernel 和复数 backward，见 core-gaps §3.11 |
| 2 | `vmap/vvag` 批量电路 | 本轮小型 CPU TFIM 的 `native=True` 已通过；扩到 batch 1/2/4/8 和 CUDA，保留 loop/PyTorch 双重参考 | 稠密基础算子已有规则，不必等待 sparse；SparseVar/custom callback 等缺规则的路径另记 core-gaps §3.8 |
| 3 | 重复 `value_and_grad` 的 Python 构图 | 试验已有 `capture_step` 捕获内部已完成 AD 的确定性整步，检查新输入、重捕获和 stats/refused | 外部 AD 链尚不保留，不能直接替换 `K.jit`；精确边界见 core-gaps §3.9 |
| 4 | AD 包装与 pytree 处理 | profile 后再考虑预构造 wrapper、同调用内复用结构；保留 positional alias/closure/重复叶子合同 | 这些局部整理可由插件完成；准备梯度目标的 clone 是共享 storage 的独立图节点，不能当作大块复制删除 |
| 5 | RNG、scan、SVD/MPS、sparse、interop | 补场景级吞吐、同步次数、峰值内存与不同 shape，再决定 fallback 替换 | 只将精确复现且涉及核心能力的需求加入 core-gaps，不把未测项目都称为上游阻塞 |

## 4. 图重放的已验证边界

当前核心已有 `jt.capture_step`，不能继续描述为“没有任何图缓存能力”。本轮 CPU 小探针以 `sum(x*x)`、新输入 `[2]/[3]/[4]` 验证：内部完成 value-and-grad 时结果正确，计数包含真实 capture/replay；但在返回值外部再调用 `jt.grad`，后两次梯度为 0 而非 6/8。返回 buffer copy 没有外部 AD 边，属于核心 step replay 与可组合函数的合同差异。

这不是 TensorCircuit VQE capture 已通过，也不是 CUDA graph 性能结论。下一批可以测试完整确定性 VQE step；必须检查输入值变化、shape/dtype 变化、重复调用、输出副本/别名、真实设备，以及外部 AD 被明确拒绝。随机流、Python 副作用和优化器状态需单列合同，不能只凭一次 forward 数值正确就启用。

## 5. 后续验收门槛

任何运行时优化先跑受影响接口的差分和负向测试，再执行 CPU 全量及 CUDA 定向；影响线路构图、AD、device、batching 或生命周期时，重新执行完整 CUDA profile。保留 beta 的 786 个既有节点及其严格 xfail 边界，不删除失败或降低容差换取速度。

性能扩围包括矩阵尺寸与非连续布局、qubit/depth/batch 扫描、不同线程、独立 CUDA oracle、first-call 与稳定重复运行、峰值内存、kernel launch/同步次数。先按 workload 给出结论，再讨论总体对标；不设置未经测量的“所有接口都必须更快”保证。较大的核心修改继续只提交精确需求与验收标准，等待上游。
