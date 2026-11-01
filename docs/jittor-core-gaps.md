# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

> 未证实存在缺陷的扩围测试属于 development-plan，而不是 core-gap。已闭合项的证据归报告，不保留为当前问题。

状态：本文限定 CPU 与 NVIDIA CUDA，只保留该范围内未闭合的核心能力、已测精度与性能边界；不将其他加速后端的真机验证作为前置。局部验证不等于完整 beta、wheel、全 API 或所有变换组合验收。

更新日期：2026-11-01。

源码核对基线：`514flowey/jittor:fix-flaw`，Jittor `d373fc34b4a1ad692d43ef104a4ebd9a501279f7`，tree `c2cc198c6518a5f8eff451b7b96bca3d009f6010`。本轮原生探针的插件工作树基于 `70fe430da24530f0b204c32137460a4f3573a1b3`，backend.py SHA256 `09cf208cd37782364104283c4537dd288c1011e3a4a0deb6345e845ddcea8571`；保留已有文档/能力说明变更。TensorCircuit-NG 为 `e606e50b3b692315ea67f8c9da0378094570e77c`，保留其已有文档改动。源码路径相对 Jittor 仓库；每项结果须以自身来源记录为准。CUDA 探针使用 NVIDIA L20Z，同设备数值复验为逻辑 CUDA 0；多 GPU 复验范围、独立参考框架、来源前后核验、正式性能/profile 及已关闭项证据见[本轮报告](results/2026-11-01-fix-flaw-verification/README.md)。本轮定向正确性与正式性能不替代尚未完成的完整 beta、全量 CUDA/core tier 或独立 wheel 验收。

<!-- Compatibility anchors for historical reports; not current gap entries. -->
<a id="319-小但非零谱间隙被阈值截断的梯度边界"></a>
<a id="39-图重放输出的外部-ad-合同"></a>
<a id="39-capture_step-混合路径静默丢失捕获分支梯度"></a>
<a id="320-多-gpu-常量导数的-placement-丢失"></a>
<a id="315-cuda-batched-solve-的原生支持与性能"></a>
<a id="315-cuda-batched-solve-的原生路径扩围"></a>

已关闭项的修复历史、复验和设备合同核对只保留在[本轮报告及原始附件](results/2026-11-01-fix-flaw-verification/README.md)，不列入本文。

`b930ee102` 的正式性能/profile、完整 CPU 和定向 CUDA 证据见[2026-10-31 报告](results/2026-10-31-fix-flaw-verification/README.md)，保留其各自插件运行时 hash；`81d0bdf2` 结果见[2026-10-30 报告](results/2026-10-30-fix-flaw-verification/README.md)及[CUDA MPS 定位附件](results/2026-10-30-cuda-mps-timeout/README.md)；`8657475f` 和插件 `558b52a3` 等更早来源的 profile 见[旧分层报告](results/2026-10-28-plugin-optimization/README.md)。这些结果不能改标为本轮来源。

## 1. 边界与优先级

本文只记录涉及 dtype、计算图、batching rule、kernel、device、allocator 或生命周期的核心边界。插件薄包装、差分测试和可用现有可微原语正确实现的组合不列作核心缺口。插件默认 loop vmap、保守 DLPack 导出策略及 capture_step 集成分别属于插件适配，不能据此声称核心没有相应实现。

仅本地处理范围小、可独立验证的修补。存储体系、跨优化器/兼容层/FSDP 状态合同等大改保留证据与验收条件，等待上游；不得通过 silent CPU fallback、降精度、densify、逐样本循环或丢失梯度掩盖问题。

P0 为当前 complex64 beta 正确性阻塞或未闭合验收前置；P1 为其他数值错误及必要能力缺口；P2 为原生扩展、已测精度范围与性能。源码事实、历史实测、本轮实测分开记录。本轮定向结果尚未替换完整验收基线；尚未完成且没有确认新缺陷的扩围列入[开发计划](development-plan.md)。P2 先跟进 §3.21 已测数值精度边界，再推进 §3.14 MPS 启动/验证与规模边界、§3.8 native vmap 扩展及 §3.16 小常量上传，其后为 scalar 融合、shape 元数据与其他扩展。§3.14 不重新解释为旧生命周期泄漏。CPU 性能扫描暂缓，但正确性门禁不豁免。

## 2. 当前未闭合清单

本节是同一批未闭合问题的优先级索引，第 3 节给出对应证据与验收条件，不是两份清单；条目编号不表示优先级。

| 优先级 | 问题 | 当前证据 |
| --- | --- | --- |
| P2，精度范围 | CUDA 近重谱 SVD 的前向与求导精度 | 已测旋转输入的 projector/G/HVP 明显偏离解析参考；不是旧固定阈值清零复发，见 §3.21 |
| P2，规模/启动边界 | MPS 启动、末尾验证与全局 live_ops 阈值 | R1 worker 超时最后位于 dense 验证；R2 完整通过，但总耗时原因与更大规模策略未定，不复活旧生命周期问题，见 §3.14 |
| P2 | native vmap 的 sparse/custom batching | 相应通用 batching rule 未实现，见 §3.8 |
| P2，性能 | CUDA ArrayOp 多元素小常量上传 | 旧 profile 只作定位依据，当前收益未验证，见 §3.16 |
| P2，性能 | 有界 scalar gate/AD 链融合 | 保留防止按链长编译膨胀的守护；需有界策略，见 §3.18 |
| P2，性能候选 | 高频 shape 元数据的批量导出 | NanoVector 的逐项 Python 访问仍存在，收益待量化，见 §3.17 |
| P2 | 通用 callback 高阶规则与 legacy eig/pinv 求导 | 明确拒绝不等于已支持；不泛化到其他 linalg，见 §3.1 |
| P2 | sparse 矩阵批处理范围 | CSR、coalesce/to_csr 与 spmm 的二维限制，见 §3.10 |

## 3. 需要继续处理的问题

<a id="spectral-near-degenerate-precision"></a>

### 3.21 CUDA 近重谱 SVD 的精度范围

优先级：P2，精度范围，不列作新的 beta P1 阻塞。Owner：`python/jittor/linalg/{decompositions,_helpers}.py` 的 CUDA SVD 前向及求导；solver 收敛原因尚未诊断。

`d373fc34b` 的 CUDA complex64 旋转 SPD 2×2 输入（实际 gap `1.8792282222665304e-6`），最大左奇异向量投影、G、HVP 相对独立解析参考的 L2 误差为 `0.3345/0.4612/1.5216`，同输入独立 Torch 为 `0.01447/0.1517/0.2787`。输入 hash、dtype、host fetch 前同步后的实际设备和来源已核对。G/HVP 有限且非全零；前向投影已偏离，不能归为旧 inverse-gap cutoff 缺陷继续存在。float32、complex128 与 batch 的完整结果见[复验报告](results/2026-11-01-fix-flaw-verification/README.md)。

源码中二维输入优先 `gesvdj`，异常时回退；正常分支重读奇异值，但不精化奇异向量（`_helpers.py:260–269`）。batch 走 CuPy `linalg.svd`（`decompositions.py:105–108`）。这仅界定可调查路径，未插桩实际 driver/收敛过程，不证明具体 solver 未收敛或确定的 AD 公式错误；近重谱本身也会放大舍入，Torch 不是精确 oracle。

上游需明确该范围的精度合同，并评估更可靠的 driver/精化或可选精度策略；复用保存的 dtype-rounded 输入及独立解析参考，分别回归 projector/G/HVP 和 batch 成员，报告误差及策略成本。验收不能只检查 finite、非零或框架互相一致，也不要求任意接近重根都满足固定 allclose。保留已通过的非零对角控制与精确重谱约定控制，勿用静默 CPU fallback 或丢失梯度换取表面通过。

<a id="314-重复-mps-value-and-grad-的长尾与存活图定位"></a>

### 3.14 全局 live_ops 阈值的规模与启动边界

优先级：P2，规模与启动扩围，不是当前已验 MPS 的生命周期阻塞。Owner：`src/core/executor.cc` 的调度阈值、`python/jittor/_core/var.py` 的首次 transpose 扩展加载及 `python/jittor/build/{compile_extern.py,utils/__init__.py}`；调用方循环引用、启动编译与末尾验证需分别定位。

`executor.cc:195` 仍用全局 `Op::number_of_lived_ops < 100000` 决定是否保持 lazy，达到阈值后可逐次 `run_sync`。上游 `agent/manuals/known-issues.md` 的 `KI-EXEC-018` 明确：已经执行、但仍被 Python 循环垃圾保留的图也参与该计数。TensorNetwork BaseMPS 的闭包可保留 self，需要将调用方的循环引用与核心计数/调度策略分别定位；不能仅因 live_ops 增长就宣称永久泄漏。

旧 `b930ee102` 的生命周期闭环、历史超时与已验规模仅保留在[2026-10-31 报告](results/2026-10-31-fix-flaw-verification/README.md)，不外推为本轮基线、更大规模或隔离冷缓存已通过。

本轮 `d373fc34b` 正式 R1 n4/d2 同样触及未改动的 900 s worker 限时，但有更精确的阶段证据：`first-call`、`warmup`、`samples`、`repeatability`、`output-validation` 均已结束，最后为 `mps-dense-validation begin`，未见其结束。最终 report 为 `timeout` / `not_compared`，没有 Jittor 完整 JSON/NPZ，不能计算速度比或宣布完整正确性通过；包装 receipt 的 `timeout=false` 仅指外层命令正常收尾，来源前后稳定。900 s 是整个 worker 上限，不是首次调用、单次 AD 或 dense 验证的耗时，也不能据此断言死锁或与旧 `b930ee102` 超时同因。

随后同输入 R2 n4/d2 完成 warmup 3/repeat 35，完整 value/gradient、首尾重复性、dense state/gradient 与设备门禁通过，来源前后稳定；AD p50 Jittor/PyTorch 比值为 `0.513742`。这不抹掉 R1 超时，不证明隔离冷缓存的启动成本已闭合，也不外推到未测规模。

该轮首次调用中的两次只读采样确见 reduce/add 与 array/cast JIT 编译，第二次采样时 CUTT 库及包装器已加载；所采编译器、worker 和 16 个编译池进程 affinity 为 CPU 40，另一个 helper 为 CPU 40–47。源码按总内存而非 affinity 决定非 MPI 编译池大小（`build/utils/__init__.py:537–548`），且 CUTT 在首次 transpose 请求才加载（`_core/var.py:792–843`）。这说明普通 import 不能覆盖全部启动编译，但未捕获 CUTT 自身编译的 affinity，未量化各阶段成本或定位末尾验证未完成的原因；细节见[本轮报告](results/2026-11-01-fix-flaw-verification/README.md)。后续应在保持正式计时/正确性门禁的前提下分别诊断启动与 dense 验证，不把采样中的编译活动当作全部超时原因。

关闭需明确所验规模下的启动与完整验证成本、保留完整 value/gradient/设备证据，并对触及全局阈值的规模给出独立定位；未确认缺陷的更大规模扩围归 development-plan。不能仅延长超时、用插桩计时替代正式性能，或通过提高阈值、周期性强制 GC、禁用 AD 掩盖边界。

### 3.8 native vmap 的 sparse/custom batching

优先级：P2。Owner：`python/jittor/vmap.py` 和相应 sparse/custom op。

`vmap.py:1373–1386` 对 custom `numpy_code` 中的 BatchedVar 明确抛 `NotImplementedError`，SparseVar 也没有通用 batching rule。这里不包括已经有专门 batching 入口的 linalg 或普通实/复数原语，不沿用旧的 cumsum/solve 无 rule 描述。

扩展需说明哪些 callback 可表达为 batched 算子，覆盖负轴、nested vmap、pytree、shared/alias 与梯度。默认 loop fallback 和显式 native 模式保持分离；不能在 native 失败后自动重跑带副作用的函数，也不把逐样本循环称为原生 batching。

### 3.16 CUDA ArrayOp 多元素小常量上传

优先级：P2，性能需求。Owner：`src/ops/composite/array_op.*`、`src/core/exec_runner.cc`、`src/mem/allocator.cc` 和 CUDA runtime。

核心已有 scalar 内联与常量化，本节仅指多元素小数组。旧 `8657475f`/插件 `558b52a3` 的 n12/d4 profile 显示重复细碎 HtoD；详细计数与 async 控制组留在旧报告，不改标为新基线结果。

默认 pinned-host 配置下（`allocator.cc:73,89–95`），ArrayOp 的 host allocation 经 `exec_runner.cc:1103`、`allocator.cc:552–553` 调用默认非 ordered 的 `backend_copy`。核心并非没有异步上传：非默认 dual-allocator 分支已使用 copy stream（`array_op.cc:38–55,126–137`），runtime 也有 ordered 分支（`backends/cuda/runtime/driver.cc:547–606`）。这里保留的是默认小常量路径的性能需求；本轮未独立重做上传 profile 或补丁 A/B，不能直接断言切换后有收益。

候选是安全的 stream-ordered 上传或显式常量复用，必须保留 host buffer 生命周期、mutation 快照、alias、多设备、capture/replay 和错误传播；不能只改异步复制后立即释放输入，也不能按 NumPy 对象 identity 缓存转换结果。TensorCircuit 已知常量的显式复用属于独立调用方优化。

### 3.18 有界 scalar gate 与 AD 链融合

优先级：P2，性能策略需求，不是缺少复数算子或未使用 fusion。Owner：`src/core/fuser.cc` 的 `edge_fusable` lambda。

`fuser.cc:147–157` 对 `num<=1` 的 producer→非 broadcast consumer 设置守护，Python number 常量进入 scalar consumer 是例外，`_force_fuse` 在守护之后。目的明确：避免 `x += a[i]` 等累加链随链长生成不同 kernel。因此需要有长度/形状边界的短 scalar 链融合，而非删除全局保护。

旧 `8657475f`/插件 `558b52a3` 的 gate/AD kernel 计数和 native batching 融合证据留在旧报告；native batching 还改变 Python 调用数与 BLAS 形状，不能把所有收益归于 scalar 守护。本轮未独立重做此项 profile，保留为有源码依据的策略需求而非已验证收益。

验收同时覆盖 CPU/CUDA、complex64/128、参数变化、qubit/depth、alias、一阶/二阶、native batching，记录完整数值、kernel/JIT key/编译数量、缓存增长和 first-call/稳态/长尾。不能全局强制融合或在插件硬编码特定线路 kernel。

### 3.17 高频 shape 元数据的批量导出

优先级：P2，性能接口候选，尚无核心补丁收益。Owner：`src/core/var_holder.h`、`src/bindings/pyjt/py_converter.h`、`src/type/nano_vector.h` 和 `python/jittor/build/pyjt_compiler.py`。

`var_holder.h:468` 返回 NanoVector；Python tuple 构造仍通过序列逐项访问，而没有公开的一次性不可变 shape 快照入口。旧 profile 中的高频 shape_tuple 与生成绑定检查只是定位依据，不证明 mutex 是瓶颈，也不能把插桩 self 时间当作可直接消除的端到端成本。插件已经使用 `tuple(tensor.shape)`。

建议先量化批量 metadata 导出的独立绑定收益，再做同输入未插桩 A/B；当前 CPU 性能扫描暂缓。接口必须无数据 fetch/设备同步，覆盖 scalar、零维度、高 rank/spilled shape、assign 后快照及 native vmap 的逻辑 shape。不能按 Var identity 缓存形状，调用方减少重复查询也不属于核心缺少算子。

### 3.1 通用 callback 高阶规则与 legacy 求导

优先级：P2。Owner：`src/ops/composite/{numpy_code_op,code_op}.cc`、`python/jittor/linalg/complex.py`。

`numpy_code_op.cc:98` 与 `code_op.cc:117–165` 对没有下一阶规则的 callback backward 明确拒绝，避免静默误算，但不提供通用高阶 AD。该条依据当前源码；旧基线前向/一阶及二阶拒绝结果归历史报告，不冒充本轮扩围结果。

legacy `complex_eig`、`complex_pinv` 的 backward 仍直接抛 `NotImplementedError`（`complex.py:67,183`）。这里只是这两个入口的源码确认边界，不代表所有 legacy 或复数 linalg 均不支持求导。

验收需给出明确的 callback 高阶合同，覆盖重复请求、dtype、batch、真实设备与 HVP/JVP/VJP/vmap 组合；数学不可微输入与实现缺失分开。

### 3.10 sparse 矩阵批处理范围

优先级：P2。Owner：`python/jittor/sparse/{coo,csr}.py` 及 sparse matmul kernels。

`csr.py:92` 与 `coo.py:137,148,176` 的 CSR、spmm、coalesce/to_csr 路径仍限定二维矩阵。不能扩大为“COO 不能表达高维”或“高维 to_dense 全部不支持”。

需要的是明确的批矩阵布局及 kernel 合同，包括每批不同 nnz/结构、重复索引、zero-nnz、空行、非方阵，以及 values/RHS 梯度和 dtype/device。大稀疏形状不得隐式 densify；逐 batch Python 循环不算原生批处理支持。

## 4. 回填与关闭规则

每个关闭结论记录精确 commit/dirty patch、真实 profile/硬件、独立复现、实际输出/traceback、参考值/容差、owner 和未覆盖项。skip、xfail、本地实现或上游自报不等于通过。

通过项从本文删除，证据留在报告/测试；未运行且没有确认缺陷的范围归 development-plan；只保留有明确机制或复现的未闭合项。不通过降低正确性、设备、梯度、alias 或异常合同关闭性能需求。
