# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

> 未证实存在缺陷的扩围测试属于 development-plan，而不是 core-gap。已闭合项的证据归报告，不保留为当前问题。

状态：本文限定 CPU 与 NVIDIA CUDA，只保留该范围内未闭合的核心能力、已测精度与性能边界；不将其他加速后端的真机验证作为前置。局部验证不等于完整 beta、wheel、全 API 或所有变换组合验收。

更新日期：2026-11-15。开发核心已切换至 `quantum-core-compat@c23193fd7`；已完成重点兼容复验及 scan/eigh 四项 GPU 有界复测，不跑完整回归或性能扫描。11-01 的谱/性能证据保持原来源，
新增 capture 拒绝收尾、CPU scan 累加精度及未物化设备标签问题见 §3.22–§3.24。插件收尾验收单列于
[11-03 报告](results/2026-11-03-plugin-closeout/README.md)。
11-03 旧 `d373` 冻结核心的追加 GPU 分层诊断已通过 12 份 profile 的完整数值/来源审计；
新确认的 CUDA scan 与小矩阵 eigh 性能需求见 §3.25–§3.26，小常量上传和
shape 元数据的补证见 §3.16–§3.17。新诊断不改写 11-03 原正式跨框架样本，
也不证明所有插件优化已用尽，证据见[性能复审](results/2026-11-03-plugin-performance-review/README.md)。

源码核对基线：`514flowey/jittor:quantum-core-compat`，Jittor `c23193fd7e287706012b82e90ef56e68280805d1`（2.0.2），tree `84b6c5807c0089ccc28df3dbfb264b91ec3e2eb5`。TensorCircuit-NG 为 `85b410631164907fa8be88f94720a5a4f677e97f`，TensorNetwork-NG 为 0.5.4；原本地文档已备份，不混入上游源码。源码路径相对 Jittor 仓库；每项结果以自身来源记录为准。11-01/11-03 的核心实测仍为 `fix-flaw@d373fc34b`，不能改标为新分支结果。CUDA 探针使用 NVIDIA L20Z；历史多 GPU、正式性能/profile 和已关闭项见[原报告](results/2026-11-01-fix-flaw-verification/README.md)。新 wheel 和发布验收另行进行。

新分支已经实现更精细的 CUDA Jacobi SVD/eigh 和有界 scalar/tiny fusion。
11-14 的 CPU 49 项插件 / 9 项核心及 CUDA 42 项重点回归通过，单例近重谱 SVD
误差显著降低但仍保留精度边界。有界融合已有实现且 CPU 关键控制通过，原 §3.18
实现缺口从清单移除；未测的 CUDA 编译规模、缓存和收益归开发计划，不宣称性能验收完成。
完整范围与未完成项见[本轮报告](results/2026-11-14-upstream-sync/README.md)。§3.26 的 callback 与
反向 live solver 连接仍在；scan、sparse batching、shape 导出等未见对应实现变化。
没有新运行证据的条目保留旧来源，不因合入提交就宣称闭合。

随后进行的[GPU 小范围复测](results/2026-11-14-gpu-gap-retest/README.md)有 8/8 配对通过
原数值门槛；c231 下 scan 前向及小矩阵 eigh 前向/AD 仍慢于 PyTorch，scan AD
两轮均更快。§3.25–§3.26 保留并补入当前计时，不把旧 profiler 次数改标为新版本实测。

<!-- Compatibility anchors for historical reports; not current gap entries. -->
<a id="319-小但非零谱间隙被阈值截断的梯度边界"></a>
<a id="39-图重放输出的外部-ad-合同"></a>
<a id="39-capture_step-混合路径静默丢失捕获分支梯度"></a>
<a id="320-多-gpu-常量导数的-placement-丢失"></a>
<a id="315-cuda-batched-solve-的原生支持与性能"></a>
<a id="315-cuda-batched-solve-的原生路径扩围"></a>
<a id="318-有界-scalar-gate-与-ad-链融合"></a>

已关闭项的修复历史、复验和设备合同核对保留在[11-01 历史报告及原始附件](results/2026-11-01-fix-flaw-verification/README.md)，不列入本文；11-03 的插件局部保护不等于对应核心一般合同已经修复。

`b930ee102` 的正式性能/profile、完整 CPU 和定向 CUDA 证据见[2026-10-31 报告](results/2026-10-31-fix-flaw-verification/README.md)，保留其各自插件运行时 hash；`81d0bdf2` 结果见[2026-10-30 报告](results/2026-10-30-fix-flaw-verification/README.md)及[CUDA MPS 定位附件](results/2026-10-30-cuda-mps-timeout/README.md)；`8657475f` 和插件 `558b52a3` 等更早来源的 profile 见[旧分层报告](results/2026-10-28-plugin-optimization/README.md)。这些结果不能改标为本轮来源。

## 1. 边界与优先级

本文只记录涉及 dtype、计算图、batching rule、kernel、device、allocator 或生命周期的核心边界。插件薄包装、差分测试和可用现有可微原语正确实现的组合不列作核心缺口。插件默认 loop vmap、保守 DLPack 导出策略及 capture_step 集成分别属于插件适配，不能据此声称核心没有相应实现。

仅本地处理范围小、可独立验证的修补。存储体系、跨优化器/兼容层/FSDP 状态合同等大改保留证据与验收条件，等待上游；不得通过 silent CPU fallback、降精度、densify、逐样本循环或丢失梯度掩盖问题。

P0 为当前 complex64 beta 正确性阻塞或未闭合验收前置；P1 为其他数值错误及必要能力缺口；P2 为原生扩展、已测精度范围与性能。源码事实、历史实测、本轮实测分开记录。11-03 固定插件源码的完整回归为 CPU r6 1484 passed、57 skipped；完整 1541 节点，exit 0、source_unchanged=true、CUDA r3 1538 passed、2 skipped、1 xfailed；完整 1541 节点，exit 0、source_unchanged=true；CUDA r2 整轮超时另保留，不能计为完整通过。精确来源、skip 与最终结果见[11-03 报告](results/2026-11-03-plugin-closeout/README.md)。这不代替完整 core tier、新 wheel 独立安装或发布验收；尚未完成且没有确认新缺陷的扩围列入[开发计划](development-plan.md)。

数值范围与一般合同继续按 §3.21–§3.24 跟进；插件局部保护不关闭核心条目，
也不把它们升级为基础 eager beta 阻塞。GPU 性能侧优先推进当前复测仍落后的
§3.26 小矩阵 eigh、§3.25 CUDA scan 前向；机制线索来自 11-03 历史 profile，
新核心尚未重新分层计数。结合 §3.16 小常量上传、
§3.17 shape 元数据和插件小范围候选做匹配 A/B。§3.14 MPS 启动/验证及
规模边界继续保留，不解释为旧生命周期泄漏。§3.8 sparse/custom 规则与
已实现的有界融合分别按实际应用扩展；CPU 性能扫描暂缓，正确性不豁免。

## 2. 当前未闭合清单

本节是同一批未闭合问题的优先级索引，第 3 节给出对应证据与验收条件，不是两份清单；条目编号不表示优先级。
当前共 13 项，均为 P2；包含精度、一般合同、扩展和性能，不表示 13 个基础 beta 正确性阻塞。

| 优先级 | 问题 | 当前证据 |
| --- | --- | --- |
| P2，精度范围 | CUDA 近重谱 SVD 的前向与求导精度 | c231 同一 complex64 旋转输入的 projector/G/HVP 相对误差降至约 0.90%/2.19%/5.02%；仍需界定精度合同，见 §3.21 |
| P2，原生 capture 边界 | 拒绝 capture 后重复执行已同步的随机算子 | 纯核心 CPU 复现中第 2 次调用额外推进 Generator；插件随机接口已有局部保护，不构成插件 beta 阻塞，见 §3.22 |
| P2，CPU 精度范围 | float32/complex64 长序列 scan 的累加精度 | 原生值/G/HVP 超出既定容差；插件提升中间精度后通过有界对照，CUDA 不受该保护影响，见 §3.23 |
| P2，设备元数据 | 未物化显式 placement 的 Var.device 标签错误 | CPU↔CUDA 双方向标签随 ambient 而非显式归属，实际执行正确；插件已适配，见 §3.24 |
| P2，GPU 性能 | 小矩阵 eigh 回调与高阶连接下的一阶重算成本 | c231 前向 p50 J/T 9.551/9.244，AD 2.864/3.040；两次 solver 是 d373 历史 profile 证据，见 §3.26 |
| P2，GPU 性能 | CUDA scan 调度与复数拆分/重组 | c231 前向 p50 J/T 4.252/5.628，AD 0.844/0.844；拆组与短行交叉点仍为历史证据，见 §3.25 |
| P2，GPU 启动性能 | 每种新形状/置换的融合 kernel 需单独 nvcc 编译 | 11-15 实测单个融合 kernel 编译约 5–12 s；首调远高于其他框架，形状多变的线路会在稳态反复编译，见 §3.27 |
| P2，规模/启动边界 | MPS 启动、末尾验证与全局 live_ops 阈值 | 11-01 旧插件 R1 worker 超时最后位于 dense 验证；该批 R2 完整通过，但总耗时原因与更大规模策略未定，不复活旧生命周期问题，见 §3.14 |
| P2 | native vmap 的 sparse/custom batching | 相应通用 batching rule 未实现，见 §3.8 |
| P2，性能 | CUDA ArrayOp 多元素小常量上传 | d373 vvag/eigh AD 新 profile 确认上传与 wait；尚无上传策略 A/B 收益，见 §3.16 |
| P2，性能候选 | 高频 shape 元数据的批量导出 | d373 默认/native vvag 有调用及 self 时间补证，尚无核心导出接口 A/B，见 §3.17 |
| P2 | 通用 callback 高阶规则与 legacy eig/pinv 求导 | 明确拒绝不等于已支持；不泛化到其他 linalg，见 §3.1 |
| P2 | sparse 矩阵批处理范围 | CSR、coalesce/to_csr 与 spmm 的二维限制，见 §3.10 |

## 3. 需要继续处理的问题

<a id="spectral-near-degenerate-precision"></a>

### 3.21 CUDA 近重谱 SVD 的精度范围

优先级：P2，精度范围，不列作新的 beta P1 阻塞。Owner：`python/jittor/linalg/{decompositions,_helpers}.py` 的 CUDA SVD 前向及求导；剩余近谱误差来源尚未分离。

`d373fc34b` 的 CUDA complex64 旋转 SPD 2×2 输入（实际 gap `1.8792282222665304e-6`），最大左奇异向量投影、G、HVP 相对独立解析参考的 L2 误差为 `0.3345/0.4612/1.5216`，同输入独立 Torch 为 `0.01447/0.1517/0.2787`。输入 hash、dtype、host fetch 前同步后的实际设备和来源已核对。G/HVP 有限且非全零；前向投影已偏离，不能归为旧 inverse-gap cutoff 缺陷继续存在。float32、complex128 与 batch 的完整结果见[复验报告](results/2026-11-01-fix-flaw-verification/README.md)。

新基线 `_helpers.py` 已增加 eps² Jacobi 收敛设置、小矩阵 batch 路径、U/V 归一化、奇异值重读/重排与状态回退。旧版本“未精化奇异向量、batch 只走通用 CuPy”的实现描述不再适用。

11-14 复用 `svd/complex64/below` 的完全相同输入与解析参考，c231 的
projector/G/HVP 相对 L2 误差为 `0.00896985/0.02192943/0.05021982`，
比旧结果明显降低，但不能以有限值或诊断 exit 0 判为精度合同通过。
输入 hash、完整数组、同步后 CUDA 设备与源码前后稳定性均核对，见
[单例结果](results/2026-11-14-upstream-sync/svd-near-below.json)。本轮未重测其余
gap、batch、complex128 或 Torch；旧结果保持历史来源。近重谱仍会放大舍入，
剩余误差来源与可承诺精度范围尚未分离，不将其泛化为普通良态 SVD 的数值失败。

上游需明确该范围的精度合同，并评估更可靠的 driver/精化或可选精度策略；复用保存的 dtype-rounded 输入及独立解析参考，分别回归 projector/G/HVP 和 batch 成员，报告误差及策略成本。验收不能只检查 finite、非零或框架互相一致，也不要求任意接近重根都满足固定 allclose。保留已通过的非零对角控制与精确重谱约定控制，勿用静默 CPU fallback 或丢失梯度换取表面通过。

### 3.22 capture 拒绝收尾的 exactly-once 合同

优先级：P2，原生扩展边界；插件已有保护，不列为基础 eager beta 的 P0/P1 阻塞。
Owner：`python/jittor/_runtime/step_capture.py` 的 `_capture_now` 拒绝分支及
`_finish_normally`。

`d373fc34b` 的纯 Jittor CPU 复现不导入插件或 TensorCircuit：函数先调用
`jt.graph_replay_barrier(...)`，使用显式 Generator 构造 `jt.random` 并 `sync()`，
再返回输入与样本之和。第 2 次调用进入 capture 尝试，函数内同步后的 Generator
state 对应第 2 次 eager draw，拒绝收尾后却对应第 3 次，返回样本也是第 3 份。
连续 5 次调用的样本/state 匹配 eager `[1,3,4,5,6]`；函数恰好调用 5 次，
`replayed=0`，故不是 Python 重试或成功重放造成。

源码 `_capture_now` 的拒绝分支调用 `_finish_normally`，后者释放保留标记后再次
同步未 finished 的 roots。先前在 `keep_graph=2` 下同步的 RandomOp 因而重执行，
与模块说明的拒绝分支 exactly-once 承诺不一致。把独立随机叶子的构造/强同步限定
在 `keep_graph=0` 后，控制臂的 5 次样本/state 都与 eager `[1,2,3,4,5]` 精确一致。
脚本、状态哈希和冻结来源见[11-03 复现](results/2026-11-03-plugin-closeout/README.md)。

11-14 在 `c23193fd7` 复用同一纯核心反例，额外消费仍可复现：
`core_reexecutes_synced_random=true`，局部 `keep_graph=0` 控制仍保持 eager 序列。
因此本项不能随新分支切换删除；诊断脚本的 exit 0 表示复现执行完成，不表示该合同通过。
新回执与完整状态记录见[11-14 报告](results/2026-11-14-upstream-sync/README.md#4-capture-rng核心问题仍可复现)。

插件只在自己的同步 eager RNG 原语中采用上述保护；不能由此宣称任意用户 callback、
optimizer 或其他有副作用算子在拒绝 capture 后均恰好执行一次。本条实测范围为 CPU
显式 Generator，不外推 GPU 也存在相同状态消费错误。上游需区分已执行和未执行的
有状态节点，验收应比较函数调用次数、逐次完整输出及副作用状态，并覆盖拒绝前已同步
和未同步两类控制；不能只检查 `refused` 或 `replayed=0`。

### 3.23 CPU 长序列 scan 的累加精度

优先级：P2，插件已提供精度保护，不是 GPU 性能或基础 eager beta 阻塞。
Owner：`python/jittor/ops/scan.py::_scan_2d_cpu`。

当前 CPU 核心只为 float16/bfloat16 使用 float32 累加器；float32 则逐项以输出
精度累加，complex64 的实/虚分量分别走该路径。长度 4099 的已保存输入上，
原生 float32/complex64 的值、一阶梯度和 HVP 均未满足原定 `rtol=2e-5, atol=2e-6`；
complex64 的最大绝对误差分别约为 `0.0033722 / 9.31381 / 0.0232544`。
这是所测长行的累加舍入边界，不是 CPU 性能慢项，也不表示所有 scan 输入错误。

插件仅对核心解析为 CPU 执行的 float32/complex64 输入，采用 float64/complex128
原生 scan 后转回原 dtype；在该对照中值/G/HVP 与独立 PyTorch 逐元素一致。
half 原生累加已经与高精度参考一致，不额外提升；CUDA 算法保持原样。
脚本、完整数组、三臂对照和来源见
[精度结果](results/2026-11-03-plugin-closeout/scan-precision-cpu-arrays/summary.json)。
上游可评估累加器的精度合同或可选精度策略；验收需分别覆盖正向/反向扫描、
long row、complex 分量、half 控制及多阶导数，不能仅放宽插件容差。

### 3.24 未物化显式 placement 的设备标签

优先级：P2，元数据边界；插件已有适配，不是新的基础 eager beta 阻塞。
Owner：`python/jittor/_core/var.py::_device`。

纯核心四组对照中，显式 CPU tensor 在 ambient CUDA 下未物化时报告
`device="cuda:0"`；反方向的显式 CUDA tensor 报告 `device="cpu"`。
此时 `location="none"`，但 `placement_backend`、`core.dispatch_context`、
同步后的实际驻留和算术结果均正确，ambient 保持不变。这是标签错误，不是执行
placement 丢失或旧 AD placement 反例复发。来源、完整值和逐阶段元数据见
[纯核心 probe](results/2026-11-03-plugin-closeout/core_pending_device_probe.py) 与
[日志](results/2026-11-03-plugin-closeout/core-pending-device-cuda-probe.log)。

当前 getter 的未物化分支识别 pending host copy 后直接按 ambient flag/device_id
回退，没有读取显式 placement。插件 `device()` 在该分支先保留 host-copy 目的地，
再通过核心 resolver 读取显式归属，最后才保留 legacy fallback；不触发同步或搬运。

上游需统一未物化标签与明确分配目的地。验收应区分 legacy CUDA `.cpu()`
的主机暂存（数据在 CPU，后续可按 CUDA 执行）与显式 CUDA `.cpu()` 的显式 CPU
copy；四组对照分别检查 pending、同步后、算术结果和 host fetch 后元数据。
不能简单把所有 host copy 的标签改成它的执行 backend，也不能为读标签强制同步。

<a id="cuda-scan-performance"></a>

### 3.25 CUDA scan 调度与复数拆分/重组性能

优先级：P2，GPU 性能，不是数值错误。Owner：`python/jittor/ops/scan.py`
及其 CUDA scan dispatch、构图和执行链。完整证据见
[性能复审](results/2026-11-03-plugin-performance-review/README.md)。

11-14 当前组合（插件 `7973d10a` / 核心 c231 / TC 1.10.0 / TN 0.5.4）
重测同一 32×4099 complex64 输入：两轮 inference 前向 p50 J/T 为
4.251715/5.627866，p90 为 4.115685/6.296599；AD p50 为
0.843980/0.844382、p90 为 0.872142/0.812423。每点预热 3 / 采样 30，
反转框架顺序，4/4 配对通过数值与设备门禁。因此保留前向性能项，不泛化为
scan 全部慢。复用既有编译缓存，不是冷启动；本轮未重新 profile，也未重测短行
分流。绝对时间与完整原始证据见[复测报告](results/2026-11-14-gpu-gap-retest/README.md)。

冻结插件 `6d27bd99` 与 d373 的正式 32×4099 complex64 `K.cumsum`
inference 前向，两轮 p50 为 PyTorch 的 4.156/4.018 倍；AD 则为
0.709/0.836 倍。不能把前向慢项泛化为 scan 全部慢，也不能把跨框架差距
全归因设备计算。匹配输入的 native profile 每 10 步实际执行 20 个 float32
BlockScan、20 个 setitem 重组、各 10 个 real-cast/imag kernel；合计
120 算子、60 kernel，device busy 0.162816 ms、插桩 wall 3.052610 ms。
AD 为 40 个 BlockScan，总计 390 算子、150 kernel 和 10 个目标 clone DtoD。
设备活动全部归属且未截断。这确认复数输入的两个实数扫描及拆组开销，
不把 `.contiguous()` 请求数当复制数，详见[诊断](results/2026-11-03-plugin-performance-review/diagnosis.md)。

独立[短行诊断](results/2026-11-03-plugin-performance-review/scan-crossover-analysis.md)
覆盖 rows=2/32、length=3/8/16/32/64/128、float32/complex64，
每 case 对公共包装、raw native、doubling 三臂各 warmup 3/repeat 30，
两轮反转顺序。48 个 case 的完整值/梯度、实际 CUDA、dtype、重复性及来源
门禁通过。complex64 已测长度 3/8/16/32 的 16 个 case，两轮 p50/p90 的
doubling/native 均小于 1，证明短复数原生扫描有实测优化空间。
float32 长度至少 16 的 p50 则全部更慢；2×64 complex64 AD 的第二轮
doubling p90 也更慢，不能压成跨模式、单调且已验收的固定阈值。

该诊断前向为 stop-grad inference，不与先前 trainable-forward 的 scan
算法 A/B 混算。公共包装与 raw native 的独立计时差不是隔离出的纯 Python
成本；它不足以解释短复数 raw native 与 doubling 的全部差距，但插件包装
仍可做同合同优化。短行诊断不包含 HVP、非连续、非有限值、整数、BatchedVar
或其他硬件；没有把 doubling 纳入插件默认路径。

上游优先评估短/长行调度、复数拆组以及 reverse-scan AD 的统一策略；
新算法选择或复数融合的具体收益尚未验证。验收保留正反扫描、长度边界、
dtype、layout、nonfinite、整数/half、嵌套 batching、完整值/G/HVP 与真实
placement。先报告同核心完整公共调用的未插桩 A/B，再报告跨框架性能；
不能删除 CPU 精度保护、alias clone、stop_fuse 或运行时试跑用户函数。

<a id="cuda-eigh-performance"></a>

### 3.26 CUDA 小矩阵 eigh 的回调与 AD 重算性能

优先级：P2，GPU 性能，不是已测输入的正确性阻塞。Owner：
`python/jittor/linalg/decompositions.py::_Eigh`、`_helpers.py` 的 callback /
CuPy bridge 与高阶连接。此项与 §3.21 近重谱 SVD 精度问题分开。

11-14 当前组合以同一 batch2×8×8 complex64 输入重测：两轮前向 p50 J/T
为 9.550594/9.244477，AD 为 2.864086/3.039544；p90 分别为
8.725354/8.822461 和 2.760330/2.932209。4/4 配对通过原数值门槛，
完整谱重构/正交性、相位规范化因子和一阶梯度均通过；未补 HVP 或近重谱。
这确认当前小矩阵前向/AD 仍有性能缺口，不证明以下旧 profile 的耗时分配与
两次 solver 数量在新实现中完全相同。新旧数学策略及依赖同时变化，不能由
跨批差异给某个核心补丁作因果归因，详见[复测报告](results/2026-11-14-gpu-gap-retest/README.md)。

冻结插件 `6d27bd99` 的正式 batch2×8×8 complex64 eigh 前向，两轮
p50 为 PyTorch 的 11.897/2.643 倍，AD 为 1.881/1.668 倍；轮间波动
保留，不择优报告。匹配输入的 Python/native profile 及完整谱因子、
value/gradient 已通过[离线审计](results/2026-11-03-plugin-performance-review/profile-audit.json)
中的对应 4 份；对照是保存的同输入独立 Torch 数组，不是新增 Torch 计时。
前向、AD 各 10 步的实际 `_eigh_forward` / CuPy `eigh` / `syevj`
callback 分别为 10/20 次，native `numpy_code` 为 10/20，CUPTI
Jacobi 与 `syevj_music` kernel 也分别为各 10/20 次。因此 AD 第二次
solver 是实际执行，不只是 lazy 构图请求。

源码 `_Eigh.grad` 以 live `eigh(x)` 和 `_reconnect(cached, live)` 保持
高阶连接，11-03 实测一阶 AD 也执行该 live solver；c231 的这条连接与 `numpy_code` 回调仍保留，小矩阵 batch solver 数值改进不等于消除了重算。优化需求是在保留高阶数学
合同的前提下减少重算或 callback/桥接成本；不能由插件删除 live/reconnect、
Hermitian 投影、real eigenvalue dtype 或近谱保护。

前向 native 10 步 wall/device busy 为 5.355945/0.694908 ms，50 算子、
90 kernel；AD 为 27.434763/2.365013 ms，990 算子、690 kernel、60 copy。
CuPy copy kernel 有 30/60 个未归属到 op，设备归属率为 93.14%/95.95%，
不能称全部归属。`numpy_code` op-host 包含回调、solver 提交与包装，
不是纯 solver 时间；插桩比例不能直接套到正式无插桩 wall。

AD 每步 5 次 `_eye_like` 还有 Python `np.eye/jt.array`、native array 和
CUPTI HtoD 各 50 次的对应证据，其构造成本补入 §3.16。候选包括保留
高阶连接的前向因子复用、减少 CuPy 复制/回调以及设备侧对角构造；均无
独立补丁 A/B 收益。插件投影次序与窄 Tensor 包装的组合候选已通过
CPU/CUDA 各 164 项定向及 10 个 A/B 配对的正确性门禁；eigh AD 两轮
p50/p90 较低，但前向不稳且未分离 AD 的两项修改归因，本轮不接受该
组合 runtime 改动。局部观测与未采用证据见[复审报告](results/2026-11-03-plugin-performance-review/README.md)，
不能据此宣称此路径所有插件优化已用尽。

关闭需在固定 dtype、shape、布局及 batch 下检查完整 eigenvalues、
相位不变向量/重构/正交性、梯度与 HVP，保留近重谱控制和真实设备，
同时报告前向/AD 的回调/solver 次数及未插桩 p50/p90/first-call。
不能要求任意近重根满足固定 allclose，也不能用有界一阶提速替代高阶验收。
详见[分层诊断](results/2026-11-03-plugin-performance-review/diagnosis.md)。

<a id="cuda-kernel-compile-latency"></a>

### 3.27 新形状融合 kernel 的编译延迟

优先级：P2，GPU 启动性能。Owner：`src/core/parallel_compiler.cc`、
`src/codegen/jit_compiler.cc`、fused/transpose 的 jit key 生成。

11-15 四后端基准中，DMCircuit TFIM（6 比特、2 层）`value_and_grad` 的慢调用约
11.8 s，`jt.profile` 记为 99.6% “JIT compile / kernel lookup”、设备空闲；栈与
子进程确认主线程在 `parallel_compile_all_ops` 等待 nvcc 编译 `fuse_transpose`
与复数 `binary add` 的融合 kernel，每次新增约一个 `.so`。触发原因是
TensorNetwork 平行边无序导致置换每次不同（上游修复见
[11-15 报告](results/2026-11-15-benchmark-fixes/README.md)），但它暴露的核心特性是：
同一算子仅置换/步长不同即需要新的完整编译，单个约 5–12 s。共享缓存下的
首调也因此偏高（MPS 6 比特 eager 首调 167 s，同点 PyTorch 约 25 s，主要为库初始化）。

可评估：将置换/步长作为运行时参数而非编译期常量以减少变体；NVRTC 或预编译
通用 kernel 缩短单次编译；提供预热/编译进度接口。验收需报告新形状首调、
kernel 变体数和稳态无回退，不能以关闭融合或延长缓存掩盖。

<a id="314-重复-mps-value-and-grad-的长尾与存活图定位"></a>

### 3.14 全局 live_ops 阈值的规模与启动边界

优先级：P2，规模与启动扩围，不是当前已验 MPS 的生命周期阻塞。Owner：`src/core/executor.cc` 的调度阈值、`python/jittor/_core/var.py` 的首次 transpose 扩展加载及 `python/jittor/build/{compile_extern.py,utils/__init__.py}`；调用方循环引用、启动编译与末尾验证需分别定位。

`executor.cc:195` 仍用全局 `Op::number_of_lived_ops < 100000` 决定是否保持 lazy，达到阈值后可逐次 `run_sync`。上游 `agent/manuals/known-issues.md` 的 `KI-EXEC-018` 明确：已经执行、但仍被 Python 循环垃圾保留的图也参与该计数。TensorNetwork BaseMPS 的闭包可保留 self，需要将调用方的循环引用与核心计数/调度策略分别定位；不能仅因 live_ops 增长就宣称永久泄漏。

旧 `b930ee102` 的生命周期闭环、历史超时与已验规模仅保留在[2026-10-31 报告](results/2026-10-31-fix-flaw-verification/README.md)，不外推为本轮基线、更大规模或隔离冷缓存已通过。

11-01 固定 `d373fc34b`、旧插件 `70fe430d` / `09cf208c` 的正式 R1 n4/d2 同样触及未改动的 900 s worker 限时，但有更精确的阶段证据：`first-call`、`warmup`、`samples`、`repeatability`、`output-validation` 均已结束，最后为 `mps-dense-validation begin`，未见其结束。最终 report 为 `timeout` / `not_compared`，没有 Jittor 完整 JSON/NPZ，不能计算速度比或宣布完整正确性通过；包装 receipt 的 `timeout=false` 仅指外层命令正常收尾，来源前后稳定。900 s 是整个 worker 上限，不是首次调用、单次 AD 或 dense 验证的耗时，也不能据此断言死锁或与旧 `b930ee102` 超时同因；该记录不转记为 11-03 插件收尾结果。

该批随后同输入 R2 n4/d2 完成 warmup 3/repeat 35，完整 value/gradient、首尾重复性、dense state/gradient 与设备门禁通过，来源前后稳定；AD p50 Jittor/PyTorch 比值为 `0.513742`。这不抹掉 R1 超时，不证明隔离冷缓存的启动成本已闭合，也不外推到未测规模。

该轮首次调用中的两次只读采样确见 reduce/add 与 array/cast JIT 编译，第二次采样时 CUTT 库及包装器已加载；所采编译器、worker 和 16 个编译池进程 affinity 为 CPU 40，另一个 helper 为 CPU 40–47。源码按总内存而非 affinity 决定非 MPI 编译池大小（`build/utils/__init__.py:537–548`），且 CUTT 在首次 transpose 请求才加载（`_core/var.py:792–843`）。这说明普通 import 不能覆盖全部启动编译，但未捕获 CUTT 自身编译的 affinity，未量化各阶段成本或定位末尾验证未完成的原因；细节见[11-01 历史报告](results/2026-11-01-fix-flaw-verification/README.md)。后续应在保持正式计时/正确性门禁的前提下分别诊断启动与 dense 验证，不把采样中的编译活动当作全部超时原因。

关闭需明确所验规模下的启动与完整验证成本、保留完整 value/gradient/设备证据，并对触及全局阈值的规模给出独立定位；未确认缺陷的更大规模扩围归 development-plan。不能仅延长超时、用插桩计时替代正式性能，或通过提高阈值、周期性强制 GC、禁用 AD 掩盖边界。

### 3.8 native vmap 的 sparse/custom batching

优先级：P2。Owner：`python/jittor/vmap.py` 和相应 sparse/custom op。

`vmap.py:1373–1386` 对 custom `numpy_code` 中的 BatchedVar 明确抛 `NotImplementedError`，SparseVar 也没有通用 batching rule。这里不包括已经有专门 batching 入口的 linalg 或普通实/复数原语，不沿用旧的 cumsum/solve 无 rule 描述。

扩展需说明哪些 callback 可表达为 batched 算子，覆盖负轴、nested vmap、pytree、shared/alias 与梯度。默认 loop fallback 和显式 native 模式保持分离；不能在 native 失败后自动重跑带副作用的函数，也不把逐样本循环称为原生 batching。

默认 loop 是插件为完整 eager/pytree/副作用合同保留的策略，不是核心没有
native vmap。d373 下已测 dense TFIM 的显式 native 路径能减少重复构图；
loop 每步映射 4 个样本后只作一次联合求导，不能描述为每样本各一次独立
反向。`K.copy`、`expm` 和一般 complex power 的当前 native 限制需先审查
插件适配，不计作本条新增核心缺失，职责见[性能报告](performance.md#native-batching-responsibilities)。
即使 batching rule 补齐，一次 trace 与逐样本 Python 执行的副作用次数、
数据依赖控制流也不自动等价；默认策略不是仅待核心补规则后即可无条件切换。

### 3.16 CUDA ArrayOp 多元素小常量上传

优先级：P2，性能需求。Owner：`src/ops/composite/array_op.*`、`src/core/exec_runner.cc`、`src/mem/allocator.cc` 和 CUDA runtime。

核心已有 scalar 内联与常量化，本节仅指多元素小数组。旧 `8657475f`/插件 `558b52a3` 的 n12/d4 profile 显示重复细碎 HtoD；详细计数与 async 控制组留在旧报告，不改标为新基线结果。

默认 pinned-host 配置下（`allocator.cc:73,89–95`），ArrayOp 的 host allocation 经 `exec_runner.cc:1103`、`allocator.cc:552–553` 调用默认非 ordered 的 `backend_copy`。核心并非没有异步上传：非默认 dual-allocator 分支已使用 copy stream（`array_op.cc:38–55,126–137`），runtime 也有 ordered 分支（`backends/cuda/runtime/driver.cc:547–606`）。本轮已补同一 d373 的执行证据，但没有改变上传策略的独立补丁 A/B，不能直接断言切换异步分支或复用常量后能获得指定收益。

本轮 n6/d3、batch4 的 vvag native profiler 各 10 步：默认 loop 有
3,760 次 ArrayOp/HtoD，显式 native batching 为 940 次；array wait
合计分别为 80.4795/11.392580 ms。两者另有各 10 次目标 clone DtoD，
不混入上传数。这是 ArrayOp 总计，尚未逐项证明全是可复用的多元素常量，
不按总数推算本条可消除成本。减少四倍请求同时改变线路图和算子批量，
不能把整个 vvag 延迟差归因 HtoD。小矩阵 eigh AD 每 10 步还有 50 次
`_eye_like` 的 `np.eye→jt.array` 上传，设备复制 0.036063 ms、array wait
0.700523 ms；它们由每步两次 `_diag_of`、两次 `_diag_embed` 和一次
`_resolution` 的 helper 调用产生，详见[诊断](results/2026-11-03-plugin-performance-review/diagnosis.md)。
设备侧对角构造或有正确生命周期的复用可以评估，但不能直接移除 clone，
也不能将 wait 全解释为纯传输带宽成本。

候选是安全的 stream-ordered 上传或显式常量复用，必须保留 host buffer 生命周期、mutation 快照、alias、多设备、capture/replay 和错误传播；不能只改异步复制后立即释放输入，也不能按 NumPy 对象 identity 缓存转换结果。TensorCircuit 已知常量的显式复用属于独立调用方优化。

### 3.17 高频 shape 元数据的批量导出

优先级：P2，性能接口候选，尚无核心补丁收益。Owner：`src/core/var_holder.h`、`src/bindings/pyjt/py_converter.h`、`src/type/nano_vector.h` 和 `python/jittor/build/pyjt_compiler.py`。

`var_holder.h:468` 返回 NanoVector；Python tuple 构造仍通过序列逐项访问，而没有公开的一次性不可变 shape 快照入口。旧 profile 中的高频 shape_tuple 与生成绑定检查只是定位依据，不证明 mutex 是瓶颈，也不能把插桩 self 时间当作可直接消除的端到端成本。插件已经使用 `tuple(tensor.shape)`。

本轮 d373 的 vvag Python profile 各 10 步，默认 loop 的 `shape_tuple`
为 89,760 次、self 102.043026 ms；显式 native 为 22,440 次、self
27.902912 ms / cumulative 70.660119 ms。核心 `BatchedVar.shape` 共
23,460 次、cumulative 50.653291 ms，有不经插件 `shape_tuple` 的其他
调用者，不能将累计项相加。这证明当前仍有高频 metadata 工作，不证明
mutex 是瓶颈或全部时间可消除。native batching 同时改变整个线路图，
不能据此推算独立 shape 导出接口收益；插件/调用方减少重复查询仍可并行
评估，完整计数见[诊断](results/2026-11-03-plugin-performance-review/diagnosis.md)。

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
