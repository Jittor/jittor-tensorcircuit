# 固定 d373 的插件慢路径诊断

2026-11-03；只分析已完成的 profile。正式速度比仍使用此前独占 GPU 的两轮报告；
本文件不把旧 Torch 时间与新 profile/无插桩基线组合成新的比值。
完整十二项数值/来源审计已通过：`profile-audit.json` 为 `accepted=true`、`issues=[]`。
本文均为修改前 `6d27bd99` 运行时的诊断；候选取舍、额外测试和 A/B 另见 [复审报告](README.md)。

## 1. cumsum 前向：真实执行链已确认

输入 32×4099 complex64、axis=-1、inference；每份 profile 各 10 步。
证据：`profiles/cumsum-{python,native}.profile.json` 及原始 `.prof/.trace.json`。
两份状态均为 `ok`、source stable；原始完整结果保留。各自无插桩基线
p50 为 109.006/112.652 µs；这些只是该诊断请求的基线，不产生新 Torch 比值。

native CUPTI 记录未截断，设备活动 100% 可归属算子：

| 实际执行项 | 10 步次数 | device 总时间 µs |
| --- | ---: | ---: |
| float32 BlockScan | 20 | 89.344 |
| setitem 重组 | 20 | 37.664 |
| 实分量 cast 抽取 | 10 | 17.888 |
| 虚分量 imag 抽取 | 10 | 17.920 |
| reshape | 40 算子、0 kernel | 0 |
| empty / reinterpret_view | 各 10 算子、0 kernel | 0 |

合计 120 个算子、60 次真实 kernel launch；即每个复数 scan 执行
2 次实数扫描和 4 次分量拆/组 kernel。CUPTI 未记录 copy/memset 事件，
但这不等于没有重组数据搬运：两个 setitem kernel 确实运行。
`.contiguous()` 请求本身不能按次数计作复制；这里的结论来自实际 kernel。

插桩 wall 为 3.052610 ms，device busy 为 0.162816 ms（该插桩区间的 5.33%）；
executor planning 0.084558 ms、compile/lookup 0.079329 ms、launch 0.787264 ms、
显式 device wait 0.047206 ms。核心 profiler 给出 host-bound 判断。
其余 2.054253 ms 是 `_report.py::_host_split` 的 wall 剩余项，包含 Python/
构图以及未单独标识的主机时间；不是纯 Python 采样，更不是插件专属时间。
profile 区间还包括 baseline 计时区之外的 input/output 元信息检查，
不能把这里的比例直接套到约 110 µs 的无插桩单次延迟。

cProfile 的 10 步中，插件 `K.cumsum` self 为 0.101175 ms，cumulative 为
1.427416 ms；核心 `ops/scan.py::cumsum` cumulative 为 1.237236 ms。
后者包含在前者中，不能累计相加或把整个 `K.cumsum` cumulative 归因插件。
`dispatch_context` 10 次总计 0.014675 ms，当前证据不支持删除正确性所需的
placement 查询能获得显著收益。`jittor_core.sync` 为 0.696100 ms；lazy
执行包含在 sync 内，因此它也不能解读为纯设备等待。

可据此向核心提出的方向是减少复数分量拆/组、scan 调度/图构建与多 kernel
提交链的开销；不是已经证明某个新 kernel 能获得指定倍数，也不是认为扫描
算术本身完全免费。插件形状/元数据精简仍可评估，实际收益必须用同合同 A/B。

## 2. cumsum AD：Python 请求已与 native 执行核对

`profiles/cumsum_value_and_grad-python.profile.json` 的 10 步中，复数
`_scan_2d` 顶层调用 20 次、包含实/虚递归后总调用 60 次，CUDA
`_scan_2d_cuda` 请求 40 次。随后完成的 native profile 也记录 40 次真实
BlockScan kernel（0.172833 ms），因此这组请求数与执行数相符。

native 10 步合计 390 算子、150 kernel、10 个 DtoD copy；wall 6.934039 ms，
device busy 0.493788 ms（7.12%，全部设备活动已归属，未截断）。其中拆实/虚
各 20 kernel，setitem 重组 40 kernel；损失归约 20 kernel，梯度元素运算 10 kernel。
10 个 DtoD copy 对应当前插件逐次克隆目标（`backend.py:1832`），device 总计
0.057728 ms，op host 总计 0.298924 ms。这是别名隔离的实际成本，但不能据此
删除 clone；需要同等位置别名/闭包别名/共享叶子/高阶合同的替代方案。

插件 `_prepare_gradient_args` cumulative 0.374193 ms、self 0.093508 ms；
`_gradients_for_args` cumulative 2.047792 ms，其中核心 `jt.grad` cumulative
1.654356 ms，不能把整段累计耗时都归因 pytree 包装。
`tree_flatten` / `tree_unflatten` 各 20 次，累计 0.084001/0.068935 ms；
这支持考虑有严格合同的单 Tensor 快路，但不支持删除 alias clone 或一般 pytree
支持，更不能将这些插桩微秒数当作正式可回收收益。

已离线复核 Python AD 的完整输出：对旧 Torch，profile 最大梯度绝对差
0.006875063、标量 loss 差 0.296875；profile 对自身无插桩 baseline 的梯度
完全相同，loss 差 0.09375。均通过原有 rtol=2e-4、atol=2e-5，不能称 bitwise
一致，也不为这些报告改容差。标量绝对误差需要结合其量级理解。

## 3. eigh 前向：回调执行与投影 kernel 分开看

输入 2×8×8 complex64、inference；Python/native 各 10 步。
证据：`profiles/eigh-{python,native}.profile.json` 及原始 profile/trace。
Python 侧确实执行 `_eigh_forward` 10 次、CuPy `eigh` / `cusolver.syevj`
各 10 次、`copyto` 20 次，CuPy bridge 包装 30 个数组。这里是每步处理整个
batch，而不是每个矩阵各调用一次 Python solver。

cProfile 中 `_eigh_forward` cumulative 2.168121 ms，包含 CuPy `eigh`
1.492844 ms 和 `copyto` 0.633840 ms；这三者不能相加。
`numpy2cupy` cumulative 0.341152 ms；插件 `K.eigh` 的构图 cumulative
0.732245 ms、self 0.135914 ms。lazy callback 在 `sync` 执行阶段发生，
不能只从插件 `K.eigh` 的 cumulative 时间推断整个公开调用耗时。

native 10 步 wall 5.355945 ms、device busy 0.694908 ms（12.97%）、
50 个算子、90 次 kernel，未截断；有 47.648 µs / 30 个 CuPy copy kernel
未关联到某个 op，device 归属率 93.14%，不能称 100% 归属。

| 实际执行项 | 10 步次数 | device 总时间 µs |
| --- | ---: | ---: |
| numpy_code 算子 | 10 | 585.180（已归属部分） |
| batched Jacobi solver kernel | 10 | 563.038 |
| syevj_music kernel | 10 | 22.142 |
| Hermitian 投影：conj | 10 | 15.104 |
| Hermitian 投影：CUTT transpose | 10 | 17.568 |
| Hermitian 投影：add/scale | 10 | 13.824 |
| eigenvalues 取实数 cast | 10 | 15.584 |
| 未归属的 complex→complex CuPy copy kernel | 20 | 33.472 |
| 未归属的 float→complex CuPy copy kernel | 10 | 14.176 |

表中的 solver 两行包含在 numpy_code 的设备总时间内，不再重复求和。
numpy_code op-host 为 2.517757 ms：占 op-host 表总和约 80%，不是 wall 的
80%，也不是已拆分的纯 solver 时间。CuPy copy 的来源与 callback 输出 dtype/
预分配复制及 solver 工作副本一致，但 trace 没有把这 30 个 kernel 关联给 op，
不能强行把它们都列入已归属 callback。

插件候选不是去掉 Hermitian 投影，而是保持数学表达式与 dtype 合同，考虑
将 `conj(A).transpose(-1,-2)` 换成 `A.transpose(-1,-2).conj()`：后置 conj
可能与 add/scale 融合。本节确认的是旧路径的三个独立 kernel；候选的 kernel 计数、
延迟和 AD 验证单独记录在 [复审报告](README.md)，不改写本节基线计数。
直接改成 reindex 融合需要额外覆盖布局、设备和 nested native batching，
不应当成上述次序交换同等风险的小改动。real 输出转换不能直接删掉。

## 4. eigh AD：重复 solver 已有双重运行证据

`profiles/eigh_value_and_grad-{python,native}.profile.json` 两份均已写出
`status=ok`、`sources_unchanged=true`，各 10 步。完整序列和离线 oracle
门禁已由 `profile-audit.json` 确认，不仅依据单个 profile 状态判断整轮验收。

| 项目 | 前向 10 步 | AD 10 步 |
| --- | ---: | ---: |
| 插件 K.eigh Python 调用 | 10 | 10 |
| 核心 eigh Python 调用/构图请求 | 10 | 20 |
| 实际 `_eigh_forward` / CuPy eigh / syevj 回调 | 各 10 | 各 20 |
| Python `copyto` | 20 | 40 |
| native numpy_code 算子实际执行 | 10 | 20 |
| CUPTI batched Jacobi / syevj_music kernel | 各 10 | 各 20 |

AD 的第二次 solver 并非仅存在于 lazy 构图：Python 实际回调、native op 与
CUPTI solver kernel 三层计数一致。源码 `_Eigh.grad` 构建 live `eigh(x)`，
用 `_reconnect(cached, live)` 将已缓存值连回高阶可微图；本次一阶 AD 中这条
live 路径实际又执行一次求解。优化目标可以是“保留同样高阶数学合同，减少
额外 solver 执行”，但不能由插件删除 live/reconnect 或把高阶断开换取速度。

AD native 10 步 wall 27.434763 ms，device busy 2.365013 ms（8.62%），
990 算子、690 kernel 和 60 个 copy 事件，未截断；归属 op 的设备时间
2.269271 ms，尚有 95.742 µs / 60 个 CuPy copy kernel 未归属（约 4.05%）。
numpy_code op-host 5.771919 ms，已归属设备时间 1.162845 ms；其中 batched
Jacobi 为 1.119228 ms、syevj_music 为 0.043617 ms。不能把这里的 op-host
或设备比例视为未经插桩的 wall 分解，更不能声称删除一次 solver 就能减半总时间。

已只读调用 `audit_profiles.audit_one` 对四份 eigh profile 独立复核：全部通过。
前向规范化后的完整 eigenvalues/eigenvectors 与旧 Torch 数组相等；AD 的
profile/baseline value 相等，完整 gradient 对旧 Torch 最大绝对误差
9.56794679e-7，profile 对 baseline 完全相等；另存的完整谱因子也与旧 Torch
相等，并通过重构与正交性检查。该事实只适用于当前良态固定输入，不外推到
退化谱或其他尺度，也不是重新执行了 Torch。

还有 70 个 cublas batched matmul 与 70 个 CUTT transpose kernel；这与
伴随矩阵运算、重构/正交残差和谱保护的实际执行相符。Python `_resolution`
10 次 cumulative 2.177090 ms、`_spectral_gaps` 10 次 cumulative 0.236497 ms；
这些是构图调用时间，不能据此独立分配各个矩阵 kernel 的设备耗时。

每步五次单位矩阵构建也有明确证据：Python `np.eye` / `jt.array` 各 50 次，
native array 50 次，CUPTI HtoD 50 次，总设备复制时间 0.036063 ms。
这些 array 对应核心 `_eye_like` 的 `jt.array(np.eye(k), ...)`；每步
`_diag_of` 两次、`_diag_embed` 两次及 `_resolution` 一次会调用该 helper。
native 记录这些 array 的 wait 合计 0.700523 ms。可评估设备侧构造/安全复用
单位阵或直接对角算子，避免每步小型 host staging；这属于核心 helper 的候选，
需保留 dtype、显式 placement、batch、生命周期及高阶合同，尚无收益 A/B。
另有 10 次 DtoD copy 属插件目标克隆，设备 0.014111 ms，仍须保留别名隔离。

插件 `_prepare_gradient_args` 10 次 cumulative 0.530141 ms；
`_gradients_for_args` 10 次 cumulative 9.646824 ms，其中核心 `jt.grad`
9.112545 ms，核心 `_Eigh.grad` 8.488808 ms。不能将嵌套累计时间相加，
也不能把整个通用 AD wrapper 的累计时间写成插件可删除开销。

## 5. vvag：默认 loop 的主要重复是线路图，不是每样本一次 grad

输入 n6/d3、batch4；`vqe_vvag-{python,native}` 中的文件后缀 native 是
native profiler 模式，**仍然测默认 loop vvag**；`vqe_vvag_native` 才是
显式 native batching 的 workload。两类 native 不能混淆。

默认 loop 的 Python profile 10 步中，`f/vqe/tfim_circuit` 各调用 40 次，
核心 `jt.grad` 只调用 10 次。源码先 loop 映射，随后 `sum(values)` 并求一次
联合梯度；不能说默认慢是“每步独立反向四次”。每条线路有 11 个 Pauli 项，
所以 `expectation_ps` 为 440 次；其默认 `reuse=True` 已启用，不是每项重新
模拟整个线路，也不能把未启用 reuse 当作本次原因。

10 步 cProfile 中，TN `add_edge` 65,120 次，插件 `shape_tuple` 89,760 次、
self 102.043026 ms；插件 `tensordot` 2,640 次、self 42.696131 ms。
`shape_tuple` 已采用 `tuple(tensor.shape)` 快路，不能把调用频率本身当作
还存在等额可删除成本的证据。loop wrapper self 0.245055 ms、cumulative
1406.853638 ms；后者包含重复线路构图，不能全归为 wrapper 自身开销。
`tfim_circuit` cumulative 347.766372 ms、`tfim_energy` cumulative
1055.161004 ms 均包含更深层调用；`expectation_ps`、TN 网络操作以及
backend 累计时间不能继续加在它们上面。

默认 loop 的 native profile 10 步 wall 1483.794541 ms，device busy
106.697375 ms（7.19%）；76,680 实际算子、60,700 kernel、3,770 copy，
未截断且设备时间全部归属。cublas_matmul 为 6,960 个 op、9,320 个 kernel，
不能按一算子等于一次 kernel 来解释。array 3,760 次对应 HtoD，另有 10 次
目标 clone 的 DtoD；array wait 合计 80.4795 ms。其余显著执行项包括
10,560 个单独 conj kernel 与 6,680 个 CUTT transpose kernel。

默认 loop 的两份无插桩基线 p50 为 109.670071 / 105.439231 ms。
它们只用于确认诊断工作负载的量级，不与旧 Torch 时间重新生成性能比。
后续 native-batching 计数必须来自它自己的 profile，不能先按 batch4
把以上数字除四推算。通用 loop 的 side-effect/kwargs/pytree 合同仍必须保留；
不能悄悄改为 native 或失败后重复调用用户函数来制造默认优势。

四份 vvag profile 现已全部完成，状态均为 `ok`、source stable。显式 native
batching 的 Python 计数与上述 loop 相比，确实减少了重复线路构图；以下所有
计数均为各自 10 步的实际记录，不是按 batch 大小推算：

| 同类观测 | 默认 loop | 显式 native batching |
| --- | ---: | ---: |
| Python `f/vqe/tfim_circuit`，各自调用数 | 40 | 10 |
| Python 核心 `jt.grad` 调用数 | 10 | 10 |
| Python `expectation_ps` 调用数 | 440 | 110 |
| Python TN `add_edge` 调用数 | 65,120 | 16,280 |
| Python 插件 `shape_tuple` 调用数 | 89,760 | 22,440 |
| Python 插件 `tensordot` 调用数 | 2,640 | 660 |
| native 实际执行算子 | 76,680 | 18,150 |
| CUPTI kernel launch | 60,700 | 8,180 |
| CUPTI HtoD copy | 3,760 | 940 |
| CUPTI DtoD copy（目标 clone） | 10 | 10 |
| native 插桩区间 wall，ms | 1,483.794541 | 380.376971 |
| native device busy，ms | 106.697375 | 17.047659 |

上表的 Python 行来自 cProfile，执行与时间行来自另一次 native profile；
不把两种插桩的耗时加起来。两份 native 记录均未截断，设备活动均 100% 归属。
这些是诊断区间的工作量及耗时，不是新的跨框架性能结论。native batching
两份无插桩基线 p50 为 31.467100 / 31.780585 ms，同样不与旧 Torch 拼比值。

native batching 实际执行 1,290 个 `cublas_batched_matmul` op/kernel，
设备时间 4.236235 ms；另有 430 个 `cublas_matmul` op、490 个 kernel，
设备时间 1.062291 ms。CUTT transpose 为 1,670 个 kernel、3.041749 ms，
单独 conj 为 1,130 个 kernel、1.618423 ms。kernel 数的下降并不严格等于
四倍，记录中存在批量矩阵乘与不同融合图；不能把超过四倍的部分全归因某一种
融合优化，尚无控制其他路径不变的单因素实验。

native batching 的 940 次 HtoD 总设备时间 0.739042 ms，array wait
11.392580 ms；10 次 DtoD 总设备时间 0.012928 ms。核心 profiler 的 host
剩余项为 242.173151 ms、planning 13.462268 ms、compile/lookup
1.934036 ms、launch 111.297599 ms、显式 wait 11.509917 ms。两种模式
均以主机端工作为主；native 的 device busy / wall 降至 4.48% 不能解读为
它更慢或 GPU 优化失败，因为总 wall 和总设备工作同时减少。该剩余项仍不是
插件专属成本，且包含 profile 内额外检查，不能直接套到无插桩基线。

Python 侧仍有可定位但尚未 A/B 的成本：native `shape_tuple` self
27.902912 ms、cumulative 70.660119 ms；核心 `BatchedVar.shape` 全部
23,460 次累计 50.653291 ms（除 `shape_tuple` 外还有调用者），因此不能
按四分之一调用数宣称 metadata 耗时也降至四分之一。核心
`__tensordot_native` 650 次 self 13.399082 ms、cumulative 107.438754 ms，
累计项含子调用，不能全计为该函数可删除开销。核心 `jt.grad` 仍为 10 次，
累计 17.605283 ms，而非通过减少四次独立反向获得收益。

后续安全方向是继续减少明确重复的元数据查询、验证批量 contraction 路线和
常量构造的端到端成本；不能省略高阶连接/别名隔离、缓存有生命周期或设备风险
的 Tensor、扩大 native batching 的算子支持声明，或替换默认 loop 合同。
本轮只能证明已有显式 native 路线减少了当前工作负载的重复构图和执行工作；
不证明剩余时间全部属于 Jittor，也不预先承诺新插件改动的收益。

## 6. 全局边界

- 当前只验证确定输入与既有规模。接口覆盖、任意 shape 或长期稳定性不由 profile 扩张。
- profile 最终完整 value/gradient 对照自身无插桩 baseline，再由离线审计对旧 Torch；
  中间每步有执行设备检查，但并未保存每一步完整数值快照。
- eigh 的 Hermitian 投影、real eigenvalue dtype、高阶 reconnect、近简并谱保护不能删除。
- 求导时出现递归 eigh/scan 的 Python 请求，并不自动代表 solver/kernel 重复执行；
  必须以 callback、native op 和 CUPTI 记录核对。
- 已确认的 scan/eigh 核心性能方向分别记录于 [core-gaps](../../jittor-core-gaps.md) §3.25–§3.26；插件仍可继续做同合同适配和优化，不以本诊断证明所有插件优化已用尽。
