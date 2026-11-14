# 正确性约束下的性能开发

更新日期：2026-11-15。本文是性能报告的主要入口，区分固定源码的性能证据与候选验证。
当前开发组合为 `quantum-core-compat@c23193fd7` / TensorCircuit-NG `85b41063`
（1.10.0）/ TensorNetwork-NG 0.5.4，已完成有限重点复验。11-03 插件收尾固定于
`fix-flaw@d373fc34b`，范围见[11-03 报告](results/2026-11-03-plugin-closeout/README.md)。
旧插件和旧核心的样本/profile 均保留原来源，不改标为新组合结果。

目标是在保持回归正确性的前提下，让常见 TensorCircuit Jittor 工作流接近或超过 PyTorch。当前为第三阶段（性能优化）；`v0.1.0b1` 的功能验收不是性能对等声明，不以跳过测试或缩小支持合同换取速度。

## 当前 GPU 判定

性能研究仍只聚焦 GPU；新组合已完成有限重点正确性复验，以及下列四项有界性能复测。
CPU 既有计时保留为历史证据，暂不继续性能扫描，CPU 正确性回归要求不变。

### 11-15 基准中发现问题的修复

四后端（Jittor / PyTorch / JAX / TensorFlow）GPU 基准暴露两类执行路径问题，已修复，
详见[11-15 报告](results/2026-11-15-benchmark-fixes/README.md)：插件 shape 元数据
改为 host 返回，DMCircuit 每次梯度的 76 次 host 读回降为 0，capture 由拒绝变为可回放
（6 比特 DM 加 CUDA graph 约 1.8 ms）；核心 `52571d644` 修复 capture 回放读取上一次
回放派生输入时的静默错误，训练循环可安全使用 capture。TensorNetwork 平行边无序
导致的反复编译另有上游补丁，新增 core-gaps [§3.27](jittor-core-gaps.md#cuda-kernel-compile-latency)。
这些是修复与诊断数据，不是新的正式跨框架比值。

### 11-14 scan / 小矩阵 eigh 小范围复测

固定插件 `7973d10a`、核心 `c23193fd7`、TC `85b41063` / TN 0.5.4，在 NVIDIA
L20Z 上重测 complex64 `cumsum`（32×4099）及 `eigh`（batch2×8×8）的前向与
`value_and_grad`。每点 warmup 3 / repeat 30，两轮反转框架顺序；真实 PyTorch
与 Jittor 分进程串行运行。8/8 配对的数值、设备、重复性和来源门禁通过，另以
保存数组离线复核 NumPy 扫描/解析梯度、完整谱重构和正交性。容差未放宽。

比值为 Jittor / PyTorch，低于 1 表示 Jittor 更快；这是当前组合的有限测量，
不是全量回归、冷启动或发布性能验收。

| 工作负载 | R1 p50 J/T | R2 p50 J/T | R1 p90 J/T | R2 p90 J/T |
| --- | --- | --- | --- | --- |
| cumsum | 4.251715 | 5.627866 | 4.115685 | 6.296599 |
| cumsum_value_and_grad | 0.843980 | 0.844382 | 0.872142 | 0.812423 |
| eigh | 9.550594 | 9.244477 | 8.725354 | 8.822461 |
| eigh_value_and_grad | 2.864086 | 3.039544 | 2.760330 | 2.932209 |

当前仍需推进小矩阵 eigh 前向/AD 和 scan 前向；scan AD 在两轮都有优势，不能
泛称 scan 全部慢。保留 core-gaps [§3.25](jittor-core-gaps.md#cuda-scan-performance)
和 [§3.26](jittor-core-gaps.md#cuda-eigh-performance)。本轮没有重新 profile，
下文 11-03 的 kernel、callback 和 solver 次数不能改标为 c231 实测。

新核心使用未改写的默认 strict math，复用已有正确性编译缓存；first-call 不是
严格冷启动。输入文件与 11-03 对应测量逐字节相同，但核心、插件、TC/TN、数学
策略及缓存不同，不是隔离核心改动的 A/B。尤其旧 eigh 前向轮间波动大，不能择取
旧高耗时单点宣称显著提速或把当前差距直接归因于某个补丁。
绝对时间、原始样本、命令、数值复核及缓存边界见
[小范围复测报告](results/2026-11-14-gpu-gap-retest/README.md)。

此前上游同步阶段因编译预算取消的三项短采样仍记为未执行；这次是随后单列的
四项复测，不补写原运行结果。重点回归与 SVD 单例精度改善仍见
[上游同步报告](results/2026-11-14-upstream-sync/README.md)。

### 11-03 历史验收范围

该批插件实际源码为 `ef66b6cb38bee75a57e4ccd503a5c04b0bcb5a33` 加归档源码补丁（逐文件哈希与可重建补丁见 11-03 报告），`backend.py` SHA256 为
`6d27bd994da7fec121683087d793184385e0dbe8150a09cfecf88dd99f2f8a2a`。正式 GPU 结果：跨框架 16/16 配对、scan 算法 16/16 配对、capture 8/8 模式配对通过，来源稳定；三类分母不同，不合并为 PyTorch 胜点。
完整源码回归见[开发计划](development-plan.md#当前验收)，数值 smoke 和并发诊断
不作为性能样本。新 scan、native 内部 AD 和 capture 的集成不自动证明主要功能
全部快于 PyTorch；该批没有构建或验收新的发行 wheel。

### 11-03 冻结源码 GPU 摘要

扩围比较每点预热 3 次。比值为 Jittor / PyTorch，低于 1 表示 Jittor 更快。`vqe_vvag` 是默认 loop 路径，`vqe_vvag_native` 是显式 native 路径，分开报告。线路均为 n=6、depth=3；批量梯度 batch=4，Pauli 与采样为单线路（采样 256 shots）；扫描使用 32×4099 complex64；eigh 使用 8×8、batch=2 complex64。`sample_state` 使用共享显式 status，计时包含两端 int64 输出规范化；不是不同框架同 seed 随机数比较。

| 工作负载 | R1 p50 J/T | R2 p50 J/T | R1 p90 J/T | R2 p90 J/T |
| --- | --- | --- | --- | --- |
| pauli_expectations | 0.899917 | 0.887172 | 0.871377 | 0.792693 |
| sample_state | 0.990333 | 0.987689 | 0.983839 | 0.937573 |
| vqe_vvag | 2.181923 | 2.090194 | 2.104266 | 1.947162 |
| vqe_vvag_native | 0.635382 | 0.614319 | 0.579176 | 0.620552 |
| cumsum | 4.155796 | 4.017912 | 4.549768 | 4.388288 |
| cumsum_value_and_grad | 0.709402 | 0.836094 | 0.638595 | 0.759255 |
| eigh | 11.896638 | 2.643469 | 24.328803 | 3.059335 |
| eigh_value_and_grad | 1.881090 | 1.667947 | 1.876079 | 1.468244 |

- scan 算法 A/B：2×3 的 float32/complex64 前向及 AD 两轮全部退步，native/doubling p50 为 1.20–4.52；32×4099 float32 的 p50/p90 明显改善，但前向 max 比值仍为 1.26/1.87，长尾未全面改善（AD 的 max 则两轮改善）。长 complex64 前向 p50 为 1.182/0.941、p90 为 1.360/1.073，未见稳定优势；其 AD p50 约为 0.782。此组前向启用梯度、保留可微构图且两臂省略公共 cumsum 包装，不与上表 inference 绝对时间混算。短 scan 的后续 profile 和交叉点见下节；尚未形成可安全启用的通用分流阈值，不能写成插件已无优化空间。
- capture/eager：n4/d2 与 n6/d3 两轮中，executor replay p50 为 eager 的 0.384–0.410；`record=True` 为 0.074–0.085，且全部计时样本实际为 CUDA graph（每点 30/30）。这是同核心确定性内部 AD 相对 eager 的收益，不是 PyTorch 对比，也不包含优化器、随机或外部 AD。

完整逐轮时间、算法 scan A/B、capture/eager A/B、输出校验和来源见
[11-03 报告](results/2026-11-03-plugin-closeout/README.md)。三类比较的分母不同，
不能合并胜点。表中速度比使用共享缓存下的稳态样本；另保留 first-call、预热
及全部原始样本，不作严格冷启动声明。

本轮扩围暴露了 GPU `cumsum` 前向、小矩阵 `eigh` 前向/AD 和默认 loop
`vvag` 的落后点；采样接近持平，不宣传为显著加速。现已补匹配输入的
12 份 Python/native profile 及短 scan 交叉点，数值、设备、来源与完整
数组审计通过，具体归因见下节。已确认的核心性能需求登记为
[§3.25 scan](jittor-core-gaps.md#cuda-scan-performance) 与
[§3.26 eigh](jittor-core-gaps.md#cuda-eigh-performance)，并为常量/shape
条目补证；这不等于插件所有优化已用尽。默认/native batching 分开选用，
不删除 loop 的通用合同。上表仍属于 `6d27bd99` 基线；诊断不产生新的
Jittor/PyTorch 比值，候选改动也不沿用其性能或完整回归结论。

<a id="gpu-slow-path-review"></a>

### 11-03 GPU 慢项分层诊断

同一冻结插件 `6d27bd99` 与 d373 的 6 workload×Python/native 共 12 份
profile 均 exit 0、来源不变；[离线审计](results/2026-11-03-plugin-performance-review/profile-audit.json)
为 `accepted=true`、`issues=[]`。完整 baseline 和 profile 末步
value/gradient 对照保存的同输入 Torch 数组，eigh 另查完整谱因子、重构
和正交性，scan 另查 NumPy 值/解析梯度。中间步骤保留原 worker 的设备
检查，但没有保存每一步完整数值快照。eigh AD 的谱因子是另一次不计时
验证，不冒充 AD profile 内的输出。完整记录见[性能复审报告](results/2026-11-03-plugin-performance-review/README.md)
和[分层诊断](results/2026-11-03-plugin-performance-review/diagnosis.md)。

| 工作负载 | 10 步中确认的执行机制 | 优化方向与边界 |
| --- | --- | --- |
| complex64 cumsum 前向 / AD | 20/40 个实数 BlockScan；前向合计 60 kernel，包含实/虚拆分和重组；AD 合计 150 kernel | 核心短/长行调度与复数拆组；公共包装仍可优化，不按请求数推算执行复制 |
| batch2×8×8 eigh 前向 / AD | CuPy solver callback 与 numpy_code 均为 10/20；Jacobi/music kernel 各 10/20 | 保持高阶连接的 solver 复用、减少 callback/复制；不删 Hermitian 投影或谱保护 |
| 默认 / 显式 native vvag | 用户线路调用 40/10，但核心 grad 均 10；实际算子 76,680/18,150，kernel 60,700/8,180 | native 避免重复线路构图；不是少做四次独立反向，也不是默认 loop 可无条件替换 |
| vvag 上传与 metadata | HtoD 3,760/940；shape_tuple 89,760/22,440 次 | 调用方常量复用、插件查询精简、核心上传/shape 接口分别验证，不把全部累计时间转交核心 |

native profiler 的 Python/graph-build 是 wall 剩余项，不是纯 Python
采样；profile 还包含无插桩 baseline 计时窗之外的元数据检查。Python
cumulative 有嵌套关系，`sync` 包含 lazy 执行，op-host 也不是纯设备算术，
均不能直接叠加。eigh 前向/AD 的设备归属率为 93.14%/95.95%，未归属
CuPy copy kernel 保留；其余这批 native profile 的设备活动全部归属。
原始 trace 未截断；大 trace 完整压缩归档并保留原始哈希，不只保存摘要。

[短 scan 追加诊断](results/2026-11-03-plugin-performance-review/scan-crossover-analysis.md)
为 48 case、两轮顺序反转、每 case 三臂 warmup3/repeat30，覆盖 rows2/32、
length3/8/16/32/64/128、float32/complex64 的 inference 前向和 AD。
完整值/梯度、设备、dtype、重复性及来源门禁均通过，见[机器可读汇总](results/2026-11-03-plugin-performance-review/scan-crossover-r1/summary.json)。
complex64 已测长度 3/8/16/32 的 16 case 两轮 doubling/native p50/p90
都较低；float32 长度至少 16 的 p50 则全部较慢，complex64 2×64 AD
第二轮 doubling p90 也更慢。它确认算法空间，但尚未形成可安全纳入插件
的通用阈值；未覆盖 HVP、非连续、非有限值、BatchedVar 或其他硬件。

此次 raw native/doubling 是同核心算法诊断，其前向 stop-grad；此前正式
scan A/B 前向启用梯度，上表跨框架 `cumsum` 是公共接口 inference，
三种分母/模式不能混算。public/native 差值来自分别计时，不是纯包装
开销；共享缓存，first-call 不声明严格冷启动。暂不默认加入短 scan
硬阈值，也不把算法差距换算成新插件/PyTorch 收益。

<a id="native-batching-responsibilities"></a>

### native batching 的核心与插件职责

| 边界 | 当前机制 | 后续归属 |
| --- | --- | --- |
| 默认 loop 与显式 native vmap/vvag | 默认保留完整 eager/pytree/副作用合同；native 在支持算子上减少重复构图 | 插件保持显式选择，不在失败后重跑用户函数；不是“Jittor 没有 vmap” |
| SparseVar / opaque custom numpy_code | 缺少相应通用 native batching rule | 核心扩展，见 core-gaps §3.8；不泛化到已有专门 batching 的 linalg |
| `K.copy` 的 native 路径 | 当前调用 `.clone()`；BatchedVar 没有通用 clone rule，AD target 已有物理 clone + 重建 batch level 的局部适配 | 插件可继续评估 copy 合同适配，不据此新增核心 gap；不能直接复用会启动梯度的 AD helper 而改变普通 copy 语义 |
| `K.expm` 的 native 路径 | 当前 eager scaling-and-squaring 将最大行范数读回 host 后选 scale | 插件数据依赖策略/批量适配候选，不直接列作核心缺算子；先定义逐样本/批共享 scale、异常与梯度合同 |
| 一般 complex power 的 native 路径 | 核心 pow 已列 batching binary；插件为 principal branch、零基底和高阶保护主动限制一般 BatchedVar 输入；整数值实 Python scalar 指数另有乘法快路 | 插件先核对分支、zero/NaN/Inf、dtype/广播及高阶合同，不写成核心没有复数 pow |

一次 native trace 与逐样本 Python 执行对副作用次数、数据依赖控制流并非
自动等价；即使核心规则更全，也不能无条件改变默认 loop 或在失败后重跑
用户函数。当前默认慢项包含调用方重复构图、插件策略和核心执行工作，
不是单一的“Jittor 缺 batching rule”。

窄 Tensor 包装与投影次序组合候选的 CPU/CUDA 定向各 164 passed；
同核心两轮 A/B 的 20 个 worker / 10 个配对通过完整数值、设备和来源门禁，
但这些通过不等于性能改动被接受。scan AD、默认/native vvag 没有一致
收益；eigh AD 两轮 p50/p90 较低（候选/基线 p50 为 0.933069/0.974331、
p90 为 0.895102/0.947192），前向却一轮较慢、一轮较快，且 AD 未分离
两项修改归因。11-03 复审未合入该组合 runtime 改动，当时保留 `6d27bd99` 主仓基线。
完整负结果见[复审报告](results/2026-11-03-plugin-performance-review/README.md)
及[A/B 审计](results/2026-11-03-plugin-performance-review/tensor-fastpath-ab-r1/summary.json)，
不新增 Jittor/PyTorch 比值。投影分离 A/B、copy/expm/power 适配仍可继续，
不声称插件优化全部结束。已有完整 CPU/CUDA 回归仍属原基线，不冒认候选
全量，更不代替新 wheel 安装验收。两份候选投影 profile 已通过完整审计：
每 10 步前向的投影 kernel 从 30 降到 20，AD 中关联该行的 kernel 从 50
降到 40（含导数/重复执行），证实共轭可与后续 add/scale 融合；少一个
kernel/步并不保证公共接口端到端稳定提速，详见复审报告。

### 11-01 历史 GPU 测量

以下固定于同一 `d373fc34b` 核心、旧插件 `70fe430d` / `09cf208c`，不转记为本轮修改后的性能。
该批正式 GPU 两轮共 10 个配对，
独立 NumPy 审计为 **9 个通过、1 个 worker 超时**；完整输出数组、请求、设备、
源码及样本统计的门禁通过后才保留下表比值。n4 MPS 的 R1 仍未比较，
严格汇总命令因此返回 exit 1，不以 R2 成功覆盖，也不把这 10 个点当作接口覆盖率。
比值为 p50 耗时 Jittor/PyTorch，小于 1 表示该测量点较快；完整审计见
[performance-summary.json](results/2026-11-01-fix-flaw-verification/performance-summary.json)。

| CUDA 工作负载 | d373 R1 p50 J/T | d373 R2 p50 J/T | 当前状态 |
| --- | --- | --- | --- |
| n12/d4 TFIM 前向 | 0.900746 | 0.955531 | 两轮稳态较快 |
| 同线路 value-and-grad | 0.604526 | 0.626201 | 两轮稳态较快 |
| batch4×32×32 solve value-and-grad | 0.551874 | 0.467071 | 两轮稳态较快；同请求 profile 确认原生路径 |
| n4/d2 MPS value-and-grad | worker 超时，未比较 | 0.513742 | 仅 R2 有有效配对；不覆盖 R1 |
| n12/d4 MPS value-and-grad | 0.569380 | 0.541307 | 两轮稳态较快 |

这 9 个有效配对的 p90、均值和最大值也均较快，全部样本和长尾保留，不保证更长运行仍然如此。
稳态优势不含启动成本：n12 MPS 的 first-call，R1 为 Jittor `149.631 s` / PyTorch `1.404 s`，
R2 仍为 `9.391 / 1.452 s`；solve 相应为 `67.334 / 0.630 s` 和 `4.796 / 0.666 s`。
因此不能用稳态比值宣称短任务全流程同样领先。固定 `complex64`、单线程、同一 L20Z，
预热 3 次；n4 MPS 请求 35 个样本，其他点 30 个样本。R1 为 PyTorch-first，
R2 反转后端顺序，不混合样本。该范围支持所测 dense、solve、MPS 的稳态优势，
不代表所有主要 GPU 功能或规模都已快于 PyTorch，也不是新旧核心直接 A/B。

11-01 n4 MPS 的阶段日志已记录 first-call、warmup、samples、repeatability、
output-validation 全部结束，最后为 `mps-dense-validation begin`。
900 秒约束的是整个 worker，不是该校验自身耗时；外层 receipt 为 exit 1、timeout false，
与 worker timeout 不矛盾。Jittor 最终 JSON/NPZ 未写出，不能恢复其样本比值或认定完整差分通过。
启动快照只证明采样时 CUTT 已加载、后续 JIT 编译仍进行，不能分解全部耗时，
也不能据本轮新阶段日志推断 10-31 的旧超时原因，详见[启动观察](results/2026-11-01-fix-flaw-verification/mps-startup-observations.md)。

本轮同请求 solve 的 Python/native 两个 10-step profile 均通过设备、来源及最终完整值/两路梯度门禁。
native 记录 **20 次 `cublas_solve_batched`、0 次 `numpy_code`**，确认每个一阶 AD step
实际为两次原生 solve；旧 CuPy 回调慢项在此范围闭合。插桩 wall 为 8.707 ms，
其中 Python/构图 3.970 ms、operator launch 4.237 ms；device busy 1.556 ms（wall 的 17.9%），
记录到 230 个 kernel、60 次 copy，报告未截断，记录的设备活动均可归属算子。
这提示后续可继续评估 host 构图/提交开销，但不构成删除别名隔离、错误状态检查或高阶连接的理由。
详见[11-01 报告](results/2026-11-01-fix-flaw-verification/README.md)；插桩计时不产生新的正式速度比。

汇总记录 first-call、p90、均值、最大值，逐次样本保留在各 worker JSON。
first-call 不等于逐项统一清空缓存后的冷编译，CPU 性能不在本轮范围。

### b930 历史 GPU 测量（2026-10-31）

以下表格及本小节诊断均固定于 `b930ee102`，不代表 d373 或新开发组合的性能。
原计划 10 个配对中 9 个通过，R1 n4 MPS 的 Jittor worker 900 秒超时，保留未比较；
该时限不是单次调用耗时。下表是两轮 p50 耗时比 Jittor/PyTorch（越小越快）：

| CUDA 工作负载 | 耗时比 | 所测范围内的判定 |
| --- | --- | --- |
| n12/d4 TFIM 前向 | 0.880 / 0.907 | 两轮较快 |
| 同线路 value-and-grad | 0.603 / 0.622 | 两轮较快 |
| batch4×32×32 solve value-and-grad | 1.887 / 1.959 | 该核心两轮较慢，推动后续原生 batch 优化 |
| n4/d2 MPS value-and-grad | 首轮超时 / 次轮 0.495 | 仅一次有效配对，首轮问题仍待定位 |
| n12/d4 MPS value-and-grad | 0.550 / 0.551 | 两轮较快，长期稳定性另验 |

这些有效 dense/MPS 配对的稳态 p90、均值和最大值也较快；solve 的相应统计量均较慢。
稳态优势不包含启动成本：n12 MPS 的 first-call 在 R1 为 Jittor 151.6 秒 / PyTorch 1.739 秒，
R2 仍为 9.273 / 1.448 秒。该批未统一清空缓存，不是严格的 cold-cache 实验，
也不能由此推导新旧核心的上游加速比；n4 R1 的 900 秒是整个 worker 时限，不是单 call 耗时。
原生 QR 的旧残留图复现已闭合；n4/n12 MPS 各 204 次插桩调用通过完整门禁，
每次 executor 增量恒为 39/269，结束后首次完整 GC 均归零，未重现旧阈值切图。
但插桩可能改变 GC 节奏，不能替代未插桩长跑，也不能解释或覆盖首轮超时。
随后 n4/n12 各 200 个未插桩样本通过完整数值、来源与设备门禁，p50 耗时比为 0.522/0.601。
这是该核心上的独立温态补测，不覆盖原两轮表或解释首轮超时，也不能证明当前 GPU 主要功能整体领先。
同请求 solve 的两个 10-step profile 也通过最终完整值/两路梯度门禁：native 中
30 次 CuPy CUDA 回调占 operator-host 时间 83.8%，device busy 仅占插桩 wall 的 11.0%。
这指向当时的主机回调/提交瓶颈，不是 CPU solve 回退；诊断不生成新的速度比，也不代表 d373 的执行路径，详见[10-31 历史报告](results/2026-10-31-fix-flaw-verification/README.md)。

## 当前结论：哪些等待上游，哪些可以继续

下文 2026-10-28 主表、全量回归及 profile 固定于 Jittor `2.0-refactor@8657475f`，不能重标为新核心的结果。metadata/matmul 已验收插件基线简称 `558b52a3`，指 `backend.py` 的 SHA256 前缀，不是 Git commit；其后的 `86cef497` 保留 CUDA-only 收缩规划缓存，在该旧核心上独立完成双端全量回归与两轮 CUDA A/B，见 [§6.3](#63-cuda-only-规划缓存候选)。两批性能比仍各属自己的源码。CPU BLAS/CUDA cuBLAS 的复数单矩阵和 batched dispatch 已实际验证，不再列作缺失实现。

当前开发核心固定为 `514flowey/jittor:quantum-core-compat@c23193fd7e287706012b82e90ef56e68280805d1`，
TC 为 `85b410631164907fa8be88f94720a5a4f677e97f`，TN 为 0.5.4；重点复验尚未完成。
下列已测机制与性能结论仍属于各自旧组合。11-03 的插件来源、完整回归及未完成范围见
[11-03 报告](results/2026-11-03-plugin-closeout/README.md)，当时核心为 d373、TC 为 e606、TN 为 0.5.1；
11-01 的 `70fe430d` / `09cf208c` 定向与正式性能继续作为历史证据保留，不重标来源。
源码验收与新 wheel 独立安装/发布是不同阶段。

`b930ee102` 的性能（插件 `0feb7324` / 运行时 `86cef497`）、收尾回归及完整源码身份见
[10-31 历史报告](results/2026-10-31-fix-flaw-verification/README.md)，不转记为 d373 结果。
更早 `81d0bdf2` 的证据见[10-30 报告](results/2026-10-30-fix-flaw-verification/README.md)及 §8.4–§8.5；这些批次不是新旧核心的直接 A/B。

- 插件不是没有优化空间：metadata/matmul 快照 `558b52a3` 的等 batch matmul 前向 p50 较原始旧插件在 CPU 降低约 55%、CUDA 降低约 58%–61%；该批所测 CPU n6/n12 线路前向降低约 8%–12%。这是固定核心下的插件收益，不是上游提交的加速比，也不是后续缓存的收益。
- `558b52a3` 批次所测 CUDA n6/n12 前向 p50 为 PyTorch 的 0.91–0.98 倍，求导为 0.54–0.62 倍；CPU 相应前向为 1.38–1.57 倍，求导为 0.76–0.91 倍。该批 CPU batch matmul 前向仍落后，CUDA 同项为 0.78–0.91 倍。这些数值保持该快照身份，尾延迟并非一致改善，不能宣称主要功能全面超过 PyTorch，也不按小矩阵测试点数计算总体胜率。
- 先前的 `tensordot` 全局规划缓存 `9e53d77f` 已撤回，但 GPU 收益值得单独推进，CPU 不稳定不构成否定 GPU 优化的理由。新 CUDA-only 实现的两轮 24 组 oracle/12 组直接 A/B 已通过：n6 求导 p50 下降约 5.7%–6.5%，前向只下降 0.9%–1.5%，未复现旧候选 6%–11% 的前向幅度；n12 求导第二轮及部分 p90 有回退。双端全量回归完成后按此有限范围保留，不宣称普遍加速，见 [§6.3](#63-cuda-only-规划缓存候选)。旧候选计时不重标为新实现，仍见 [§6.2](#62-未保留的-tensordot-规划缓存试验)。
- 显式 native `vmap/vvag` 的内部 AD、复杂 pytree/alias/shared/kwargs、嵌套 level 和真实线路差分已接入回归，默认仍是 loop。上一轮 n6/b16 的 loop 两轮 p50 约为 PyTorch 的 9–12 倍，native 约为 CPU 0.89 倍、CUDA 0.60–0.64 倍；这些仍只属于旧候选，不能当作本轮或默认性能。11-03 `6d27bd99` 的 n6/d3/batch4 正式表和后续同源码 profile 见页首，已分别确认默认/native 的性能与执行工作量；不以新输入覆盖旧数据。
- CUDA batched solve 的旧慢项已在所测范围闭合：插件仍委托 `jt.linalg.solve`，d373 对匹配条件的 batch 输入走原生 cuBLAS，`known` 解复用避免一阶 AD 重算前向解。上游四项 CUDA 定向、正式 batch4×32×32 complex64 的两轮完整门禁和同请求 profile 均通过；每步两次原生 solve、无 `numpy_code`。后续 shape/layout/dtype 扩围属于新增覆盖，不继续把已解决的 CuPy 回调慢项列为核心缺口。布局复制、整批错误状态同步和高阶连接仍需保留；大矩阵等未测性能范围不外推，也不从历史跨框架比值反推纯上游加速倍数，证据见 [11-01 报告](results/2026-11-01-fix-flaw-verification/README.md)。
- MPS 的旧 QR 持有链复现已在 b930 有界闭合，插桩及温态未插桩长跑各自通过；全局 live_ops 阈值、规模/启动边界仍需跟踪。d373 的 n4 R1 在正式样本结束后的 MPS/dense 校验阶段达到整个 worker 的 900 秒时限，保留未比较；尚不能量化各阶段耗时或归因为旧 QR 链。新阶段日志不能补造旧超时的数据，也不是逐样本机制 trace。

正确性仍是性能结论的前提。d373 已在有界复验中关闭旧三项 P1 反例：
四个 complex64 对角非零谱隙 eigh/SVD 梯度/HVP 解析控制不再被固定阈值清零；
capture 的 direct/mixed 两类在实际捕获/重放后四次明确拒绝外部 AD；
两种 source/ambient 方向的五类原生 AD placement 控制，10 对 Jittor/Torch 的
完整值、shape/dtype、真实分配设备和 ambient 保持检查通过。
这些不代表任意近重谱、通用 capture 外部 AD 或全部多 GPU 组合已支持。
旋转/批量及 complex128 近重谱仍有精度边界，按
[P2 §3.21](jittor-core-gaps.md#spectral-near-degenerate-precision)单独界定；
精确重谱的非唯一导数不当作同一缺陷，也不将 20 个谱探针 completed 写成 20 项数值通过。
上述核心定向范围见[11-01 报告](results/2026-11-01-fix-flaw-verification/README.md)，本轮插件范围见[11-03 报告](results/2026-11-03-plugin-closeout/README.md)；
历史反例只保留在原报告，不继续列作当前 P1。插件 transpose 守护、AD 包装复用与默认数学路径不变，
解除守护仍需独立集成回归和固定核心 A/B。

核心问题是：在保持完整数值与 AD 合同的前提下，减少的是插件通用规划、调用方构图，还是核心提交与设备执行？下文分别给出性能与定位证据，不把所有慢项都转交上游。基线来源与未采用候选见 [§8](#current-baseline)，源码验收见[开发计划](development-plan.md#当前验收)。

## 已验收基线的性能结果

本节所有表值均为 2026-10-28、旧核心 `8657475f` 上的封存结果，不表示后续 `fix-flaw` 候选的性能。以下为该批全部八个测试点的 p50 耗时比，单元格依次为第 1 / 第 2 轮，小于 1 表示分子更快。每项首次调用后预热 3 次、采样 30 次；两轮反转配置、插件和框架执行顺序。数值线程为 1，真实主线程 affinity 为 `[40]`，CUDA 使用同一 L20Z；这不是多核吞吐上限。

“新”是 `558b52a3`，“旧”是精确插件 checkout `6c0b4c26`，两者使用相同 Jittor 核心。“新/旧”衡量 shape metadata 与等 batch matmul 两项插件改动的合计收益；“新/PyTorch”使用各自同组的独立真实 oracle 计时，不能用两个跨框架比值反推插件收益。

| 工作流 | CPU 新/旧 | CUDA 新/旧 | CPU 新/PyTorch | CUDA 新/PyTorch |
| --- | ---: | ---: | ---: | ---: |
| batch8，32×32 matmul 前向 | 0.453 / 0.451 | 0.394 / 0.416 | 1.481 / 1.457 | 0.785 / 0.914 |
| 同项 value-and-grad | 0.527 / 0.722 | 0.617 / 0.757 | 0.331 / 0.364 | 0.212 / 0.244 |
| 64×64 matmul 前向控制组 | 0.899 / 1.022 | 1.006 / 0.997 | 1.305 / 0.899 | 0.565 / 0.712 |
| 同项 value-and-grad 控制组 | 0.998 / 0.964 | 0.924 / 0.844 | 0.312 / 0.310 | 0.211 / 0.191 |
| n6/d3 线路前向 | 0.901 / 0.921 | 0.980 / 0.965 | 1.377 / 1.540 | 0.953 / 0.912 |
| n6/d3 value-and-grad | 0.888 / 0.965 | 0.909 / 0.930 | 0.757 / 0.786 | 0.616 / 0.538 |
| n12/d4 线路前向 | 0.875 / 0.891 | 0.949 / 0.966 | 1.451 / 1.567 | 0.945 / 0.978 |
| n12/d4 value-and-grad | 0.958 / 0.922 | 0.865 / 1.002 | 0.913 / 0.854 | 0.613 / 0.596 |

64 组真实 PyTorch 差分与 32 组新旧插件直接对照全部通过：完整值/梯度、shape/dtype、有限性、真实设备、固定输入与源码稳定性均检查，未放宽容差。它们不是全部 bitwise identical，例如 CUDA batch matmul AD 的标量 loss 新旧差约 `1.22e-4`，仍通过原相对/绝对容差。二维控制组不是新分流的目标，其运行波动及 PyTorch 计时变化不能算作插件收益。

中位数领先不代表尾延迟达标。CPU n12 前向第 2 轮、求导第 1 轮的新/旧 p90 都为 `1.352`；CUDA n12 求导第 2 轮为 `1.364`。CPU n12 求导第 1 轮的 p50 虽快于 PyTorch，p90 却为其 `1.303` 倍；CUDA batch matmul AD 第 2 轮的新/旧 p90 为 `1.010`，也未随 p50 改善。保留所有样本，不删除长尾，不把 30 次采样外推为长期稳定性保证。

完整 p50/p90、first-call、最大值、逐次样本与误差见 [ab.csv](results/2026-10-28-plugin-optimization/ab.csv) 和 [ab.json](results/2026-10-28-plugin-optimization/ab.json)。这些结果不与带已撤回 QR 候选的[上一轮广覆盖扫描](results/2026-10-28-p3-performance/README.md)混合计分，也不能推出所有主要功能已经快于 PyTorch。

## 1. 基准口径

| 项目 | 2026-10-28 已验收测量来源（旧核心） |
| --- | --- |
| 新/旧插件 | 新：`6c0b4c26` 加已验收补丁，`backend.py` SHA256 `558b52a3d78647ae8798ffe043df438000a903423cc44dc8686690c4b38cb78f`；旧：精确 checkout `6c0b4c26aee5bbc36d322240f6dfed8d2978ca14` |
| 固定运行时 | Jittor `8657475f510f28a3157d1316b8132b905a081037`；TensorCircuit-NG `e606e50b3b692315ea67f8c9da0378094570e77c`（1.8.0）；TensorNetwork-NG 0.5.1 |
| 独立参考和依赖 | PyTorch 2.5.1+cpu / 2.5.1+cu121；Python 3.11.13、NumPy 1.26.4、SciPy 1.17.1 |
| CUDA | NVIDIA L20Z，同一 GPU UUID；Jittor CUDA 12.2/cuDNN 8/CuPy 13.6.0，PyTorch 使用其 wheel 栈，关闭 TF32 |

包版本号 `0.1.0b1` 本身不足以区分发行 wheel、测量候选和开发源码；完整核心 tree、各运行时文件 SHA、环境与原始证据索引见[来源说明](results/2026-10-28-plugin-optimization/README.md#2-来源与复现口径)。后续候选须建立新的源码身份和验收记录，不改写这些封存附件。

实现位于 `tools/performance/`，使用 TensorCircuit-NG `examples/benchmark_jax_vs_torch_vqe.py` 的 TFIM Hamiltonian 与 RZZ/RX ansatz 作为参考。没有修改上游已弃用的 `benchmarks/`。

双方采用相同的 `expectation_ps` Pauli 项求和和 `plain` 固定收缩顺序。主矩阵为 complex64 状态/矩阵与 float32 参数/损失/梯度，另设少量 complex128 控制组。这不复现原参考脚本的 sparse Hamiltonian、OMECO 路径搜索或函数编译时间，不能直接和其历史数字比较。广覆盖扫描包含以下 12 种 workload；上述 10-28 历史主表是已验收 metadata/matmul 优化的八个测试点，后续规划缓存试验独立列在 §6.2–§6.3，不替代或混入广覆盖扫描：

- `matmul`、QR、solve 各自的前向和 `value_and_grad`，覆盖适用的矩形、batch 与 transpose 输入；
- 稠密 TFIM VQE 前向和 `value_and_grad`，包括 n16/n20 较大线路；
- 默认 `vvag`：Jittor loop 对 PyTorch native vmap；
- 显式 `vqe_vvag_native`：Jittor `native=True` 对 PyTorch native vmap，不改变插件默认路径；
- 非退化 MPS TFIM 前向和 `value_and_grad`，`split={}` 无截断，另查完整 state、能量和梯度与 dense 线路一致。

每个 backend/workload 在独立解释器执行，Jittor 和真实 PyTorch 不进入同一进程。记录固定输入、源码 commit/tree、安装 wheel 来源、框架/依赖版本、硬件、线程与 CPU affinity；先确认真实设备。NumPy/SciPy/TC/TN 版本不一致或缺失时不给性能比；核心源码检查包括 `backends/`。每次计时重新调用函数并同步全部结果，包括完整梯度，不对同一个已物化 lazy Var 重复同步冒充计算。host fetch、导入、设置和输入迁移不计入稳态时间。

10-28 metadata/matmul 批次每项首次调用后 warmup 3 次、采样 30 次，两轮反转配置及后端执行顺序，保持相同输入。记录 first-call、逐次样本、p50/p90、最大值和超过 10 倍中位数的样本。现有 JIT 缓存不清空，因此 first-call 不是清空缓存后的冷编译时间。首末完整输出先做进程内重现检查，再跨框架逐元素比较值和梯度的 shape/dtype/有限性；complex64 容差为 `rtol=2e-4, atol=2e-5`，complex128 为 `2e-8/2e-9`。全部通过才输出 Jittor/PyTorch 耗时比，比值大于 1 表示 Jittor 慢。失败、超时或缺少 oracle 时没有认可的性能比，原始样本仍保留。

前向显式 `inference`，AD 保持可求导；上下文切换和断言在计时窗外。CPU PyTorch 保持自然默认设备，不安装冗余 default-device context；CUDA 保留 TensorCircuit 张量工厂所需的 context。这里比较公开 eager 接口，不是裸 BLAS kernel，历史默认设备/前向协议的数据不可混用。

运行方法和独立 CUDA oracle 安装见 [工具说明](../tools/performance/README.md)。默认 CPU-only oracle 只能用于 CPU 对标；本轮另使用独立的真实 CUDA PyTorch 环境。独立安装 CUDA 正确性验收与 CUDA 性能对标仍是两类证据。完整配置及逐点 CSV/JSON 分别见[上一轮广覆盖扫描](results/2026-10-28-p3-performance/README.md)和[本轮插件 A/B 与 profile](results/2026-10-28-plugin-optimization/README.md)。

## 2. CPU 与 GPU 应分别衡量什么

CPU 后端不只是测试工具：没有 GPU 的环境、小规模线路、交互调试及短任务都需要它。是否值得使用 GPU 要由线路规模、批量大小和调用次数决定，不能假设量子模拟始终受大矩阵计算限制。GPU 工作流也在 CPU 上执行 Python 调用、TensorCircuit 收缩规划、插件包装和 Jittor lazy 构图；小算子的 host 调度与同步成本可能影响端到端速度。

旧核心上的 f5 广覆盖扫描中，CPU n4–n16 密集线路前向落后于 PyTorch，n4–n12 求导有不同程度优势；10-28 metadata/matmul 批次只重测 n6/n12，前向改善后仍有差距。不能概括为“CPU 全部慢”或“全部被 Jittor 核心拖慢”。复数 BLAS 已经可用。Python profile 已找到插件 shape 元数据重复转换以及 TensorNetwork 图复制/边操作热点；原生 trace 则能区分规划、编译查找、算子执行和等待，但这些层的计时不可简单相加，也不能把全部 Python 时间归为插件。

插件优化先选择能保持语义、范围小且可以直接 A/B 的工作，例如减少符合条件的 matmul 表达式规划、复用不含每次调用状态的 AD 包装、明确可用的 native batching。是否继续修改核心，应在这些检查之后由分层 profile 决定；CPU 上提升的难度不能仅由现有慢速倍数判断。

`cProfile` 可用于发现 Python 调用和包装开销，不是 CUDA kernel profiler，也不能把异步计算最终等待的时间直接归因给某个 Python 函数。需要结合未插桩的完整同步计时、实际算子 dispatch、核心执行事件和设备 trace。

10-28 历史正式单线程协议的父进程虽然使用 `taskset 40-47`，但 `OMP_PROC_BIND=close`、`OMP_PLACES=cores` 与线程数 1 使加载 OpenMP 后的主线程实际 affinity 为 `[40]`；Jittor/PyTorch 双方相同。这是当时的受控单线程比较，不是八核吞吐。11-03 使用独立协议，设置 `OMP_PROC_BIND=false`，实际 affinity 以每个 worker 回执为准，不能沿用历史 `[40]` 标签。Jittor 异步执行和编译并行度可能受 allowed CPU 范围影响；CPU 线程扩展与 CUDA host binding 应另做匹配对照，不能从这两个批次直接推导绑核策略的收益。

插件已删掉 shape 的重复 Python 转换，但 `tuple(tensor.shape)` 仍需遍历核心 NanoVector。可评估一次性不可变 shape 元数据导出，见 [core-gaps §3.17](jittor-core-gaps.md#317-高频-shape-元数据的批量导出)；该接口尚未实现或量化收益，不在插件按 Var identity 缓存可变 shape。TensorNetwork 减少重复查询与图复制则是调用方优化，不能全部转交给 Jittor kernel。

## 3. 优化顺序与责任划分

正确性合同不因性能目标改变；下表是当前 GPU 性能侧的推进顺序。
11-03 插件源码的正式结果见本文开头；11-01 同核心 `d373fc34b`、旧插件的正式计时/profile 及更早批次均保留各自来源。

| 优先顺序 | 接口/机制 | 当前可以推进的工作 | 是否需要上游 |
| --- | --- | --- | --- |
| 1 | CUDA scan 与小矩阵 eigh | 同输入 profile、短 scan 交叉点及组合候选 A/B 已完成；组合 runtime 因收益不足不合入，投影可另作分离验证，暂不加 scan 硬阈值 | 核心 scan 拆组/调度、eigh callback/重算有实测依据，见 §3.25–§3.26；未独立验证的策略不报收益 |
| 2 | CUDA MPS 规模与启动边界 | b930 有界长跑与 11-01 旧插件/d373 的结果保留历史来源；后者 n12 两轮通过，n4 仅 R2 通过，R1 在末尾 dense 校验达时限 | 首轮启动与校验预算仍需区分；不将终止阶段当成全部耗时原因，也不改标为 11-03 新插件结果，见 [§3.14](jittor-core-gaps.md#314-全局-live_ops-阈值的规模与启动边界) |
| 3 | 显式 native `vmap/vvag` | 已接入真实线路、内部 AD/alias 和嵌套回归，保留 opt-in；copy/expm/complex power 继续审查插件适配 | 已测稠密集成无需等待 sparse；SparseVar/custom callback 通用规则缺口另见 core-gaps §3.8 |
| 4 | 密集线路前向及较大 state 求导 | CUDA-only contraction 缓存已保留、CPU 保持原路径；继续跟踪尾延迟并测试批量 Pauli 测量与已知常量复用 | 小常量上传和 shape 已补 d373 profile，尚非上传/导出策略收益，见 §3.16–§3.17；有界 scalar 融合已有实现，其 CUDA 扩围及收益见开发计划；现有 state 已复用 |
| 5 | GPU 家族与规模扩围 | 11-03 新增有界 scan/eigh、sample_state 与逐项 Pauli 门禁，结果保留原来源；继续补其他测量/采样、RNG、DMCircuit/U1Circuit、稀疏吞吐和规模 | 冻结 TN 0.5.1 的公共 complex SVD 参考失败保留；0.5.2 的修正曾经只读核对，本轮开发组合使用 0.5.4 并待重点复验，不据安装或源码修正生成 SVD/动态截断 MPS 优势比；固定线程和设备，只有已复现的核心需求才进入 core-gaps |
| 6 | CUDA solve 的额外规模/布局覆盖 | 旧慢项已有两轮正式优势与原生 profile 证据，按实际需求补其他 shape/layout/dtype | 尚无本轮新增必须上游修复项，不将未测范围写成已知缺陷；已闭合证据见 [11-01 报告](results/2026-11-01-fix-flaw-verification/README.md) |

既有 AD 包装复用仍保留；目标 clone 承担别名隔离，不能因复制成本而直接删除。
本轮已提供显式 `K.capture_step` 的确定性内部 AD 集成；捕获/重放输出不支持
外部 AD，direct/mixed 路径均明确拒绝，不能替换 `K.jit`，见[下节](#4-图重放的已验证边界)。

公共 `K.cumsum` 已切换为原生 scan，覆盖普通 Var 与显式 native batching；轴校验、
整数提升、标量/空输入和输出 dtype 仍由插件维护。CPU float32/complex64 的
长序列累加以 FP64/complex128 中间量保护精度，按与核心选核同源的 placement
resolver 分流，CUDA 不因 `.cpu()` 主机暂存而误走 CPU widening。
布局/strided cotangent、非有限值和有界高阶均已有回归；未扩大任意变换合同。
它不在 TFIM 热路径中，scan/RNG 的性能单独报告，不能推算成 VQE 加速。
`backend.svd` 误差截断内部仍直接使用 `jt.cumsum`，不经这一 CPU 精度保护；
未复现对应 rank 错误，不把未测路径写成已改善或新核心缺陷。

## 4. 图重放的已验证边界

固定核心已有 `jt.capture_step`。2026-10-27 的 `8657475f` 和 10-30 的
`81d0bdf2` 探针曾验证：内部 AD 的数值正确，但对捕获/重放返回值再求导时
静默丢失梯度；历史原始结果见[10-30 replay 边界](results/2026-10-30-fix-flaw-verification/README.md#24-replay-与其他保留边界)。
`b930ee102` 加入拒绝保护后仍有 mixed 漏报，证据仅保留在[10-31 历史报告](results/2026-10-31-fix-flaw-verification/README.md)。

11-01 的 d373 direct/mixed 两类、`record=False` 独立探针已执行实际捕获及重放，
四次外部 AD 均明确拒绝，eager 梯度和前向值正确。这个有界安全拒绝关闭旧反例，
不等于为捕获输出实现了可组合外部 AD，也不是 CUDA graph 性能验收；
来源和完整控制见[11-01 报告](results/2026-11-01-fix-flaw-verification/README.md)。

本轮新增 `K.capture_step` 和非平凡线路内部 `value_and_grad` 回归，涵盖数值、
shape/dtype/kwargs 变化、重复调用、输出快照、真实设备及外部 AD 拒绝。
只接受普通 tensor/tuple/list/dict 动态输入；rich container 会保留 eager，避免
按对象身份重放旧叶子。插件 RNG 明确拒绝捕获，并将随机原语作为已完成独立叶子
物化，避免 refused 收尾重复消费；一般核心 exactly-once 仍见 core-gaps §3.22。
该接口不承诺任意副作用、外部 NumPy callback 或优化器更新捕获。`record=True`
只是申请设备图，必须查看 `stats["graph"]`；数值通过不能称 CUDA graph 性能通过。
11-03 冻结源码结果见[该批报告](results/2026-11-03-plugin-closeout/README.md)，不替代新组合复验。

### 4.1 从 TensorFlow 路径借鉴什么

已检查固定 TensorCircuit 源码的
[TensorFlow backend](https://github.com/tensorcircuit/tensorcircuit-ng/blob/e606e50b3b692315ea67f8c9da0378094570e77c/tensorcircuit/backends/tensorflow_backend.py)
和 [TFIM 示例](https://github.com/tensorcircuit/tensorcircuit-ng/blob/e606e50b3b692315ea67f8c9da0378094570e77c/examples/vqetfim_benchmark.py)。
值得借鉴的是复用固定结构、每次重新计算动态数值，而不是复制另一后端的全部实现。
这里尚未运行 TensorFlow 性能对照，不能宣称已达到 TensorFlow 的编译性能。

| TensorFlow/示例中的做法 | Jittor 插件侧可借鉴的方向 | 边界 |
| --- | --- | --- |
| `jit` 调用 `tf.function`，复用跟踪后的数据流图 | 已接入显式确定性、内部 AD 的 capture；按真实整步衡量收益 | 不支持捕获输出的外部 AD；metadata 缓存和 capture 都不能替换 `K.jit` |
| `vvag` 先建立并复用 `vmap(f)`，再对批量输出求导 | 已保留 callable 复用并补齐有界 native 内部 AD/alias 集成 | 默认 loop 不自动改成 native，异常后不重跑用户函数 |
| `_densify` 缓存编译 callable，而非每次张量结果 | 只复用固定结构；全局 shape/axes 缓存已撤回，CUDA-only 精简实现按有限收益保留 | 不按 Var 或 NumPy identity 缓存可能变化的 shape、数据或常量；不能因 TF 有缓存就推定 eager 缓存有收益 |
| `vqe2` 先算一次 state，再批量测量 Pauli 项；`vqe4` 提前构造 sparse Hamiltonian | 增设相同算法的 Jittor/PyTorch workload，评估减少重复 TN 图操作 | 属于调用方式/算法变体，须单独验证和报告，不能混入现有 plain A/B |

现有基准的 `expectation_ps` 已使用默认 `reuse=True`，同一线路的 state 会复用，
不是每个 Pauli 项都重新执行 ansatz。可另测的是批量构建测量图或改变 Hamiltonian
表示所带来的收益，不能把已有的 state 复用算成新增优化。

纯 `tensordot` 规划缓存已经做过固定核心 A/B：减少了 planner 调用，但 CPU
收益不稳定；CUDA 两轮的小线路前向收益则保留为继续优化的依据。后续已将其
收窄为 CUDA-only 实现并独立验收，不能把旧候选数字直接赋予新实现。
native batching 与内部 AD capture 的有界集成已在本轮收口，收益见本轮正式逐点结果。
新增 Pauli workload 输出并核对每项期望值，仍沿用逐项 `expectation_ps` 和既有
state reuse，不是新批量收缩算法；不把“补齐基准”写成已经实现算法加速。

`tf.function` 的收益来自 Python-independent graph；Python/NumPy 调用和副作用有
trace 语义，不能照搬为 eager 下的任意输入缓存，见
[TensorFlow 官方指南](https://www.tensorflow.org/guide/function)。
`tf.vectorized_map` 的不支持算子 fallback 是图内局部循环，不是失败后重跑整个
Python 函数；其状态、shape 和内存约束也仍需满足，见
[官方接口说明](https://www.tensorflow.org/api_docs/python/tf/vectorized_map)。

## 5. 后续验收门槛

任何运行时优化先跑受影响接口的差分和负向测试，再执行 CPU 全量及 CUDA 定向；影响线路构图、AD、device、batching 或生命周期时，重新执行完整 CUDA profile。严格 xfail 边界不放宽，不删除失败或降低容差换取速度。

以下全量及静态检查均保留旧核心 `8657475f` 的来源；后续 `fix-flaw` 候选的当前范围以本页开头及开发计划为准。规划缓存试验之前，`558b52a3` 已独立完成 CPU 1130 passed/8 环境 skip、CUDA 1137 passed/1 个预期严格 xfail，两端同为 1138 节点。旧 1043 节点全部保留，8 个 CPU skip 在 CUDA 上全过；来源、完整节点与失败边界见[当前验收](development-plan.md#当前验收)及[该批次验收摘要](results/2026-10-28-plugin-optimization/correctness.json)。这组历史全量证据保持原节点集合，不自动覆盖之后新增的测试。

`9e53d77f` 规划缓存候选仅完成 CPU/CUDA 各 82 项定向，候选全量 **NOT RUN**。
恢复精确 `558b52a3` 后，新增 33 个通用回归与原 135 项组合为 CPU/CUDA 各
**168 passed**，两端节点及顺序一致。该恢复批次未运行扩展后的完整套件，不将旧 1138 加
新增 33 项写成已经完成全量验收。新 wheel 的构建和独立安装验收仍未执行。

`86cef497` 在旧核心上新增 20 项路由、缓存边界、显式 CPU placement 与
FollowRuntime host staging 测试，最终文件 CPU/CUDA 各 20 passed，保留上述
33 项通用收缩回归。随后独立完成全量 CPU **1183 passed、8 skipped**，
CUDA **1190 passed、1 strict xfail**，双端 1191 节点同序，旧 1171 项全部
保留、新增 20 项、无删除；8 个 CPU skip 在 CUDA 全部通过，运行时来源未变。
这是真正重跑的完整套件，不是拼接 `558b52a3` 的历史通过数。

该批唯一严格 xfail 是 CuPy 13.6.0 导出负 stride 时使用 unsigned division 的 producer DLPack 问题，不计为通过。Black、mypy、capability drift 和 diff check 均通过；未提高能力矩阵评级，也未构建或发布新 wheel。

本轮新增 `sample_state` 基准只覆盖共同显式 status 的纯态采样，正式结果见[11-03 报告](results/2026-11-03-plugin-closeout/README.md)；它不是整个测量/采样家族或跨框架 RNG 同 seed 的性能证明。仍需扩展 DMCircuit/U1Circuit、其他测量/采样、RNG、稀疏吞吐、SVD 动态截断、峰值内存等 GPU 覆盖。还需补更多矩阵尺寸、非连续布局、qubit/depth/batch、不同 dtype、first-call 与长循环稳定性。已有功能回归不能代替这些测量；选定热点的 kernel/同步 trace 也不等于全 workload 的资源报告。CPU 多线程扩展性也未验收，但不属于本轮性能任务。先按 workload 给出结论，再讨论总体对标，不设置未经测量的“所有接口都必须更快”保证。较大的核心修改继续只提交精确需求与验收标准，等待上游。

## 6. 插件 metadata、matmul 与 AD 包装的优化边界

已有二维 matmul 分流只接受普通、同 dtype 的连续 dense Var，并检查收缩维、非空维及 live last-two-axis transpose view；其余输入保留原有 einsum 路径。检查读取 metadata，不增加 host fetch 或逐样本同步。`81d0bdf2` 已通过旧中间节点 AD 复现及广播、HVP、self-alias 等扩围，见[新候选验证报告 §2.1](results/2026-10-30-fix-flaw-verification/README.md#21-已闭合的旧复现)。插件本轮仍保留 transpose 守护，未改该数学路径；后续解除守护须独立验证实际 operand/base 梯度、布局和变换组合，并做固定新核心的性能 A/B，不能直接把核心修复等同于插件路径已经验收。

10-28 metadata/matmul 批次将这种保守分流扩展到 batch shape 完全一致的普通 dense Var，直接使用已有原生 batched matmul。广播 batch、未满足布局保护条件的输入、变换中的 BatchedVar 与未覆盖的 dtype 保留原路径，不把已有核心算子误列成上游缺失能力。

`shape_tuple` 对 Var/BatchedVar 的 shape 直接构造 tuple，省去逐轴重复 `int()` 与生成器调用；非 Jittor 输入仍归一化维度。没有缓存 shape、读取设备数据或增加同步。两项改动的 CPU/CUDA 定向各 135 项通过，包含真实 operand/base 梯度、broadcast/strided cotangent、别名、HVP、native batching、空张量及 lazy metadata；随后完成同源码双端全量回归，见 §5。

固定核心 A/B 的全部结果和尾延迟反例见[主表](#已验收基线的性能结果)。它衡量两项插件改动合计，不是逐条代码各自的因果分解；本节说明可保留优化的语义范围，不据此扩大 fast path。

既有 `grad/vvag` 包装复用保留：只复用 callable，不复用每次调用的目标、pytree、梯度或异常状态。AD 目标 clone 用于别名隔离，不能直接删除。包装微基准的收益与 TensorCircuit 端到端收益分开判断，且 CPU 与 CUDA 都需要各自证据。

### 6.1 分层 profile 给出的具体方向

本节 25 项 Python/native profile 与 8 组无 step-trace 的 CUPTI 控制均属于旧核心 `8657475f`、插件 `558b52a3`，不自动覆盖后续 `fix-flaw` 候选 或插件 `86cef497`；这些观察通过完整
最终输出的真实 PyTorch 对照。它们独立于正式 A/B；每步同步、检查设备，但只对
最终输出逐元素比较。外层驱动负责封存 PyTorch 数组的差分；单独运行公开 profiler
只比较插桩前后输出，不等于重新完成跨框架门禁。

先看构图层：n12/d4 前向各 10 步的 Python frame exclusive self 归属如下。
它包括 frame 内部不可再分的原生调用，且 cProfile 本身有明显开销，不能当作
正常运行的严格组件成本分解，也不能把累计时间相加。

| frame 归属 | CPU | CUDA |
| --- | ---: | ---: |
| TensorNetwork | 43.53% | 44.05% |
| 插件 | 13.92% | 12.82% |
| Jittor Python | 12.43% | 10.33% |
| TensorCircuit | 8.39% | 8.47% |
| builtin/未归属 | 19.39% | 22.08% |
| 工具及其他库 | 2.35% | 2.25% |

双方每 10 步仍有 81,290 次 `shape_tuple` 查询。已验收改动消除旧路径的
824,910 次生成器调用，CPU 该方法累计时间从 313.116 ms 降至 119.805 ms，
CUDA 从 304.690 ms 降至 118.586 ms；这是调用结构证据，实际收益仍以未插桩
A/B 为准。剩余热点包含 TN 的图复制、`add_edge`、Edge 创建与 `Node.shape`，
不能据此把 CPU 差距全部归为核心 BLAS 或全部归为插件。

| 观察 | 应推进的层 | 不应采用的简化结论 |
| --- | --- | --- |
| batch8×32 matmul 旧路径出现 einsum 解析/配对，新路径直接进入已有原生 batch matmul | 插件选择更合适的表达方式，保留布局和 AD 守护 | 不是新增 BLAS kernel，也不能只按插件 frame self 比例判断收益 |
| n12 前向每 10 步仍有 81,290 次 shape 查询 | 继续检查 TN 重复查询/图复制和核心批量 metadata 绑定 | 不按 Var identity 缓存可能由 `assign` 改变的 shape |
| CUDA n12 每次前向 1,473 个 kernel/20 个 executor batch，AD 4,213 个 kernel/1 个 batch | 核心评估有界、形状稳定的短 scalar 链融合，保留编译缓存与高阶 AD 合同 | AD 的小 kernel 多不能全部用前向切图解释，也不直接删除 scalar fusion 守护 |
| CUDA n12 每次前向 242 次 HtoD、共 16,000 bytes，来自初态/gate/Pauli 小常量 | 核心小上传路径；调用方已知常量复用 | 不是大张量带宽不足；不按 NumPy identity 缓存用户输入 |
| CUDA n6/d3/b16 的 10 次 loop/native 求导为 306,600/18,150 个算子、242,740/8,180 个 kernel，函数体 160/10 次 | 插件继续扩展显式 native batching 的安全集成 | batching、融合、batched BLAS 同时变化，不能只归功于某条融合规则，仍保持 opt-in |
| CUDA batch solve 每次前向经 CuPy 回调，12 个 kernel/一次 1-byte 状态 DtoH；AD 三次 solve/三次状态读取 | Jittor 原生 batch solve、错误检查与高阶联系 | 不是 CPU fallback；不能删除错误检查或用于高阶联系的第三次求解来换速度 |
| CPU MPS 35 步中每调用 batch 从 39 增至 2,656；step 26/27 的 compile/lookup 分别达 1,279/658 ms | 核心与插件联合追踪生命周期、切图原因和缓存 | compile/lookup 不全是新编译；缺少 live_ops、flush reason 与 cache miss 证据，尚未确认根因 |

MPS 这次 profile 使用已恢复的旧 QR 路径：前 25 步约 47–52 ms，step 25–27
约 630/1,347/725 ms，后续约 61–67 ms 且 batch 膨胀持续。完整最终能量/梯度
通过，trace 未截断；但不能据较短诊断中的停顿规模，宣称历史数百秒长尾已消失。
仍未闭合热点的源码位置和上游关闭条件见 core-gaps §3.14、§3.16–§3.17；
有界融合已有实现，未测 CUDA 扩围与收益归开发计划。

亲和性/async 两轮控制中，允许更多 CPU 后确实有异步 handover，但 kernel/
上传数完全相同；关闭 async 的 p50 略低，p90 却未一致改善，因此不改默认配置。
这些控制没有同轮 PyTorch 计时，不生成新的跨框架倍数；CUPTI busy/wall 也不是
无插桩的正常 GPU 利用率。CPU `operator_launch` 包含实际 CPU 计算，native
trace 的 residual 包含 Python、构图和其他 host 工作，不是插件专属时间。
较大的核心修改继续只记录需求与验收条件。完整归因见
[Python frame](results/2026-10-28-plugin-optimization/python-ownership.json)、
[native 热点](results/2026-10-28-plugin-optimization/native-hotspots.json)和
[activity 控制](results/2026-10-28-plugin-optimization/activity-summary.json)。

### 6.2 未保留的 tensordot 规划缓存试验

候选 `9e53d77f` 对比的是已验收的 `558b52a3`，不是原始 `6c0b4c26` 文件。
它缓存有界、不可变的 shape/axes 计划，不保留用户张量；最终没有保留这项
运行时改动。以下为候选/基线耗时比，每格 **p50 / p90**，小于 1 表示改善：

| 线路 | CPU 第 1 轮 | CPU 第 2 轮 | CUDA 第 1 轮 | CUDA 第 2 轮 |
| --- | ---: | ---: | ---: | ---: |
| n6/d3 前向 | 1.090 / 1.122 | 1.000 / 1.015 | 0.890 / 1.025 | 0.941 / 0.919 |
| n6/d3 value-and-grad | 0.939 / 0.948 | 1.035 / 1.025 | 1.004 / 0.981 | 0.985 / 0.944 |
| n12/d4 前向 | 0.965 / 0.965 | 1.010 / 0.696 | 0.948 / 0.971 |  |
| n12/d4 value-and-grad | 0.902 / 0.899 | 0.982 / 1.478 | 0.964 / 0.917 | 0.983 / 0.730 |

CUDA n6 前向有两轮约 6%–11% 的 p50 改善，不能说完全无收益；CPU 改善则
不稳定，n12 AD 第 2 轮 p90 回退约 48%。结合额外分流/缓存的维护成本，
暂不保留全局缓存。未改变的 64×64 matmul 控制组也有波动，不用它归一化线路结果。

四批共 48 组数值通过，但只有 47 组可用 oracle 计时与 23 组有效直接 A/B。
表中空格对应 CUDA 第 2 轮候选 n12 前向：数值通过，结束后的 GPU 边界检查
却发现计算进程，来源及是否干扰测量尚未定位。该项和对应直接比值均排除，
原始失败与样本保留，不重跑挑选结果。

两份 CPU n12 前向 profile 均通过固定源码和完整最终输出检查：每 10 次调用，
原生 planner 调用从 1,720 降至 110，但插件 `tensordot` self 从 16.964 ms
升至 29.196 ms，shape 查询仍为 81,290 次。布局查询增加、通用规划减少是
调用结构证据；原生 matmul cumulative 的变化不能因果归因为 kernel 变慢，
也不能拿插桩计时相减推导稳定加速。

全部六个工作流、CPU/CUDA 两轮的 p50/p90、源码、失败与已完成的双端 168 项恢复定向验收见
[规划缓存试验报告](results/2026-10-28-contraction-planning/README.md)。候选补丁
仅归档供复现，不把撤回的候选数字标成当前运行时，也不因此新增 Jittor core-gap。

### 6.3 CUDA-only 规划缓存候选

本节固定的历史验收快照 `backend.py` SHA256 为
`86cef49700c6ec88e8ae0bb62c5261a2894e656f70390ebcc1bd5d1736a2b64d`；
它标识本节测量源码，不是随当前工作树变化的哈希。
本节实现验收、双端全量与 A/B 均固定于旧核心 `8657475f`；数学路径虽保持不变，
这些结果也不能转记为后续 `fix-flaw` 候选的完整验收。
它基于 `558b52a3` 重新实现有界 256 项的不可变 shape/axes 缓存，只缓存置换、
矩阵形状和输出形状，不保留 Var、计算图、用户输入或结果。CUDA 模式还需经
只读 `jt.core.dispatch_context` 确认实际分派，显式 CPU placement 不进入缓存。

范围限普通 Var、同 dtype 的 float32/64 或 complex64/128、显式收缩轴，
且收缩维一致并大于 1；整数 axes、BatchedVar、空维、singleton 收缩及其他
未满足条件的输入继续走原生 planner。每次仍读取新 shape 快照，不按 Var
identity 缓存可变元数据。非连续和 transpose 输入沿用原生 planner 相同的
permute → reshape → `jt.matmul` → reshape 顺序，不删除已有 `K.matmul`
快路对实际 transpose operand AD 的保护。

相较已撤回的 `9e53d77f`，这个版本移除了四次重复布局查询，并让 CPU 提前
回到原路径。它不是新的 kernel、函数编译或 state 缓存，也不改变 native
batching 的默认策略。双端全量与两轮 CUDA A/B 完成后，按有限范围保留当前
实现：n6 求导两轮有收益，其他点与尾延迟仍需跟踪，不宣称所有 CUDA 路径
加速，也不因此关闭 core-gap。

以下旧核心 `8657475f` 上的两轮 CUDA 六工作流 A/B 已完成，24 组真实 oracle、12 组直接对照通过各自
门禁。对比精确 `558b52a3`，包含 n6/n12 前向与完整 value-and-grad，以及
未改变的 64×64 matmul 前向/AD 控制组，反转执行顺序，不与旧候选的 48 组
计时合并。下表各格为第 1 / 第 2 轮，比值小于 1 表示分子较快；
候选/PyTorch 使用各自独立 pair 的 oracle，不用它反推插件直接收益。

| CUDA 工作流 | 候选/558b p50 | 候选/558b p90 | 候选/PyTorch p50 |
| --- | ---: | ---: | ---: |
| 64×64 matmul 控制组 | 1.031 / 1.003 | 1.102 / 1.004 | 0.815 / 0.848 |
| 同项 value-and-grad 控制组 | 1.032 / 0.891 | 1.107 / 0.853 | 0.229 / 0.206 |
| n6/d3 前向 | 0.991 / 0.985 | 1.307 / 0.993 | 0.918 / 0.887 |
| n6/d3 value-and-grad | 0.935 / 0.943 | 0.933 / 0.952 | 0.590 / 0.581 |
| n12/d4 前向 | 1.018 / 0.991 | 0.991 / 0.993 | 0.896 / 0.938 |
| n12/d4 value-and-grad | 0.959 / 1.051 | 0.990 / 1.207 | 0.605 / 0.663 |

n6/d3 求导两轮 p50 下降约 6.5%/5.7%，p90 下降约 6.7%/4.8%；前向 p50
仅下降 0.9%/1.5%，第 1 轮 p90 却回退约 30.7%。n12/d4 求导第二轮
p50/p90 回退约 5.1%/20.7%，未改动的 matmul 控制组也有波动，不用控制组
归一化抵消这些反例。旧候选的 6%–11% 前向幅度不能直接沿用。

所测六项在两轮的候选/PyTorch p50 均小于 1；这只覆盖表内测试点，不能外推
CPU、MPS、solve 或全部主要功能，而且多数跨框架优势原本已存在于 `558b52a3`。
本轮没有 CPU 计时，保留原生 planner 不等于已经证明零开销。
双端完整回归及来源检查通过，全部绝对值、p90、失败尝试与审计索引见
[CUDA-only 试验报告](results/2026-10-28-cuda-contraction-planning/README.md)。

<a id="2-发布-wheel-的-cpu-基线"></a>
<a id="6-插件二维-matmul-快速路径"></a>
<a id="7-当前-p3-候选批量线路与-cuda-扩围"></a>
<a id="7-历史-p3-基线批量线路与-cuda-扩围"></a>

## 7. 历史链接导航

旧版文档中的发布 wheel CPU 基线、二维 matmul 初测和早期 P3 批量/CUDA 表格已不适用于当前核心，故不再在本页展示旧数字。既有发布附件与原始归档保留，不回写为新版本结果。上述旧锚点保留用于兼容既有链接；native/loop 的两轮正式计时见[上一轮 batching 对照](results/2026-10-28-p3-performance/README.md#4-默认-batching-与显式-native-batching)，10-28 批次另有分层 profile，旧测量与新候选源码身份分别见下节。

<a id="current-baseline"></a>

## 8. 核心来源、历史对照与新候选

### 8.1 来源与公平比较

旧核心 `8657475f` 的测量来源以 §1 为准；`81d0bdf2` 的历史定向、性能抽测及诊断见 §8.4–§8.5 和[10-30 报告](results/2026-10-30-fix-flaw-verification/README.md)。`b930ee102` 的正式性能与有限回归见[10-31 历史报告](results/2026-10-31-fix-flaw-verification/README.md)。同一 `d373fc34b` 核心须进一步区分[11-01 旧插件 `70fe430d` / `09cf208c`](results/2026-11-01-fix-flaw-verification/README.md)与[11-03 插件收尾源码](results/2026-11-03-plugin-closeout/README.md)，各批证据不混算。旧核心上的 220 对广覆盖扫描与 64 对插件 A/B 的 Jittor、TensorCircuit 和 PyTorch 固定版本相同，但插件候选不同。双方共用依赖版本一致，CPU BLAS 实现仍不同；CUDA 使用各自框架栈。因此对比的是公开 eager 工作流，不是相同底层 kernel。

220 对数据来自带秩亏 QR 因子复用的 f5 候选，216 对通过、4 对 CPU n20 能量差分失败；该候选后来撤回。恢复源码的独立正确性记录见[历史验收摘要](results/2026-10-28-p3-performance/correctness.json)。10-28 的 `558b52a3` 与精确旧插件 `6c0b4c26` 的 64 对/32 组 A/B 单独记录，不将整批历史数据重新标记为当前源码。包版本号 `0.1.0b1` 本身不足以区分发行 wheel、测量候选和开发源码。

历史前向推理、CPU 默认设备策略、缓存与同步口径按 §1 保留；11-03 的独立协议见本轮报告，不把不同协议结果相除后声称是某个上游提交或绑核策略的加速比。未覆盖项与新候选验收门槛见 §5。

### 8.2 选择性合入及被拒绝的候选

`514flowey/jittor-backend-fix` 早期改动已适配整合并保留作者署名；当时的 `99091a3/4a6083d` 经逐项审查，没有直接 cherry-pick 或用旧文件覆盖扩展后的合同。两类 QR 候选均未保留：“全部正则化反向”未通过 n8/d3 CUDA MPS 完整梯度门禁；“仅秩亏时复用因子”数值通过，但无稳定性能收益且 CUDA n4 两轮 p50 回退。因此已验收基线继续使用原满秩 native backward/秩亏正则化路径，保留 rank 检查、高阶边界与新增完整梯度回归。

候选失败、A/B 与具体源码身份保留在[上一轮 QR 报告 §6](results/2026-10-28-p3-performance/README.md#6-qr-因子复用-ab撤回而非宣布优化完成)，不改写为当前快照。默认 `vmap` 仍为 loop，不在 native 异常后重跑用户函数；AD 目标隔离和注册无同步合同也不因性能目标而放宽。

### 8.3 CPU 20 比特参考精度边界

旧核心 `8657475f`、f5 候选的 CPU complex64 n20/d4 TFIM 在正式两轮前向与求导共 4 项中未通过能量差分；完整梯度通过不能使整项算过。相同输入的完整量子态最大差约 `5.59e-9`，独立高精度重算及纯 PyTorch 复现把问题缩小到 PyTorch 2.5.1 CPU complex64 长 K、窄输出、布局敏感的收缩精度。尚未确认具体 MKL/kernel 根因，不记为 Jittor core-gap；原失败与空速度比保留，不调宽容差。

完整能量、梯度和复现边界见[报告 §7](results/2026-10-28-p3-performance/README.md#7-cpu-n20-的四个失败)及[独立诊断](results/2026-10-28-p3-performance/diagnostic-notes.md)。诊断数据、正式计时和新候选验收分别保存，不能互相替代。

<a id="84-fix-flaw-新核心的代表性性能抽测"></a>

### 8.4 `81d0bdf2` 的历史代表性性能抽测

本批固定 `81d0bdf2` 核心与插件 `ccc63f61` / `86cef497`，完成 CPU/CUDA 各两轮运行，
覆盖 n12/d4 TFIM 前向和 value-and-grad、batch4×32×32 solve value-and-grad
（RHS 为 batch4×32×4）、n4/d2 MPS value-and-grad，共 16 个 Jittor/PyTorch pair。
普通项 warmup 3、repeat 30；MPS repeat 35，用于覆盖此前出现长尾的调用位置。
两轮反转设备、工作负载大类及框架顺序，dense12 内部仍先前向后求导；保持独立解释器、
相同输入、真实设备、完整同步和来源冻结。数值线程 1，complex64 状态/矩阵；本批从
独立的新性能缓存开始，之后跨案例和轮次复用，first-call 不等于每项统一冷编译时间。

16 个配对中，15 个通过完整数值、来源和设备门禁；CUDA MPS 第一轮 Jittor worker
在 900 秒时限内未完成，保留 `not_compared`，不生成速度比。该时限不是单次调用延迟。
下面为 p50 耗时比 Jittor/PyTorch，越小越快；每格按第一轮/第二轮排列：

| 工作负载 | CPU | CUDA | 所测范围内的结论 |
| --- | --- | --- | --- |
| n12/d4 TFIM 前向 | 1.455 / 1.584 | 0.854 / 0.886 | CPU 仍慢；CUDA 两轮较快 |
| n12/d4 TFIM value-and-grad | 0.844 / 0.926 | 0.588 / 0.618 | 两端两轮均较快 |
| batch4×32×32 solve value-and-grad | 1.164 / 1.196 | 1.647 / 2.009 | 两端仍慢，CUDA 原生 batch 扩围仍有价值 |
| n4/d2 MPS value-and-grad | 0.776 / 0.794 | 超时 / 0.581 | 不能凭 p50 宣称更快，须同时看下表 |

MPS 每个有效配对的 35 个样本全部保留，包括热身后的慢样本：

| MPS 配对 | Jittor 均值 | PyTorch 均值 | 均值耗时比 | Jittor 最大值 |
| --- | ---: | ---: | ---: | ---: |
| CPU 第一轮 | 4.9606 s | 0.0580 s | 85.57 | 117.121 s |
| CPU 第二轮 | 0.1251 s | 0.0607 s | 2.06 | 1.607 s |
| CUDA 第一轮 | 无完整样本 | 已完成 | 不比较 | 不推定 |
| CUDA 第二轮 | 6.8152 s | 0.1006 s | 67.73 | 234.790 s |

CPU 第一轮与 CUDA 第二轮都在第 29/30 个计时样本出现停顿；CUDA 第二轮 first-call
只有 7.745 s，不能将其 234.790 s 慢样本说成首次调用本身。第二轮沿用同设备缓存，
包括首轮已完成的编译；该批计时本身没有逐轮机制 trace。后续 GPU 诊断已确认阈值
切图、新编译及分层延迟回收，见 §8.5；不能反向为旧超时补造缺失的阶段数据。
该批次的 MPS 长尾是当时首要 GPU 性能阻塞；当前候选的修复复验与优先级见页首，不能沿用旧状态。

全部 p50/p90、first-call、最大值和逐次样本见下方报告及 JSON；失败、超时或设备边界
不满足的项不生成认可的速度比。该抽测仅比较固定新核心下
的 Jittor 与同组真实 PyTorch，不是新旧核心 A/B，不能将旧表相除归因于上游提交；
也不替代新核心完整插件回归、wheel 验收或新的分层 profile。即使所测点通过，也不能外推
全部主要接口已快于 PyTorch，或据 35 次 MPS 采样宣称长期稳定性与存活图问题闭合。

完整来源、命令与证据入口见[新候选报告 §3](results/2026-10-30-fix-flaw-verification/README.md#3-代表性性能抽测)。

### 8.5 CUDA MPS 长尾定位

本节是 2026-10-30、核心 `81d0bdf2` 的历史 GPU 诊断，保持当时相同插件、输入与数学：

- 默认路径第 33 次调用（正式样本 29）从 97,112 跨到 100,607 个存活算子；
  单轮执行器次数从 39 升至 394，之后达到 2,694。
- 原生栈在 `submit_pending → run_sync → parallel_compile_all_ops` 等待
  `cache_compile` 外部编译。Python profile 中 QR backward 占慢调用的主要时间，
  但不能把其中 `conj/index` 的等待算成相应 GPU kernel 的计算成本。
- `auto_flush_ops=0` 同样触发。每轮 GC 的 74/114-call 对照避开了阈值，
  却保留约 8 万个旧算子，114-call 计时段的 GC 本身平均 53.82 ms；未采用该规避。
- 结束后的连续完整 GC，累计第 64 轮 live_ops 才归零。纯 Jittor QR 则需两轮；
  局部 Function 类捕获 Var 的控制可复现延迟回收，模块级 Function 控制无累积。
  这是可回收的分层持有，不称永久内存泄漏；当时提出的上游改造及关闭条件保留在原报告，本轮修复复验见页首。

四组 MPS 的完整数值、dense 一致性与实际设备检查通过，对既有独立 CUDA Torch
oracle 的能量/梯度最大误差为 `3.34e-6/1.32e-5`。全部计数及失败记录保留。
这些是温缓存、带日志/计数/cProfile/GDB 的诊断，不是新的正式性能 A/B；原 900 s
worker 没有逐轮日志，无法还原其每个阶段，超时状态不被后续成功覆盖。

详细复现、Python profile、原生栈、编译日志与原生最小探针见
[CUDA MPS 定位报告](results/2026-10-30-cuda-mps-timeout/README.md)；
上游建议及关闭条件见 [core-gaps §3.14](jittor-core-gaps.md#314-全局-live_ops-阈值的规模与启动边界)。
