# 插件优化 A/B 与分层性能定位

日期：2026-10-28。本文对应固定核心上的 shape metadata 与等 batch matmul 改动，
不是新 wheel 验收，也不替代[上一轮广覆盖扫描](../2026-10-28-p3-performance/README.md)。

## 1. 结论与证据边界

插件层确有可优化项。普通 dense Var、batch shape 完全相同的 matmul 改为使用
已有原生实现；shape 查询删除逐轴 Python `int()` 与生成器，不缓存元数据。
广播、空张量、混合 dtype、布局/transpose、BatchedVar 与实际 operand AD
保护继续保留。核心和 TensorCircuit 运行时没有修改。

固定核心、两轮反转执行顺序的 64 组真实 PyTorch 差分和 32 组新旧插件直接
对照全部通过。批量矩阵乘前向 p50 在 CPU 降低约 55%，CUDA 降低约 58%–61%；
CPU n6/n12 线路前向降低约 8%–12%。CUDA 线路前向改善较小，n12 求导没有
稳定中位数收益，且若干 p90 回退。不能据此宣称主要功能全面快于 PyTorch。

归因分三层：插件调用路径、TensorCircuit/TensorNetwork 构图、Jittor 核心
绑定/规划/提交/库调用/设备执行。Python profile 的 frame 归属不是纯 Python
或某组件的可消除成本；native trace 的 residual 也不是插件专属时间。
所有优化倍数来自未插桩 A/B，不来自 profile 时间的相除。

25 项分层 profile、8 组 activity-only 控制全部通过完整最终输出门禁。
完整 CPU 为 1130 passed/8 环境 skip，CUDA 为 1137 passed/1 个预期严格
xfail；两端 1138 个节点，保留全部旧节点，来源与跨设备节点审计通过。

## 2. 来源与复现口径

| 项目 | 固定来源 |
| --- | --- |
| 旧插件 | 精确 checkout `6c0b4c26aee5bbc36d322240f6dfed8d2978ca14` |
| 当前插件 | 同一 HEAD 加本轮补丁；`backend.py` SHA256 `558b52a3d78647ae8798ffe043df438000a903423cc44dc8686690c4b38cb78f` |
| Jittor | `8657475f510f28a3157d1316b8132b905a081037`，tree `aac8abdcf21fb2ee02d769582a3218d980f7d3f0`，包含 `a4d3d41a` 与 replay 输入复制修复 |
| TensorCircuit-NG | `e606e50b3b692315ea67f8c9da0378094570e77c`，1.8.0；运行时不变，既有文档改动仍保留本地 |
| 依赖 | Python 3.11.13、NumPy 1.26.4、SciPy 1.17.1、TensorNetwork-NG 0.5.1 |
| 独立参考 | 真实 PyTorch 2.5.1+cpu / 2.5.1+cu121，不与 Jittor 同解释器 |
| CUDA | 同一 NVIDIA L20Z，UUID `GPU-04c7f6a8-7ff5-8cac-32ff-3e838a6f8611`；Jittor CUDA 12.2/cuDNN 8/CuPy 13.6.0，PyTorch 使用其 wheel 栈；关闭 TF32 |
| CUPTI | 仅临时目录安装 `nvidia-cuda-cupti-cu12==12.2.142`；库 SHA256 `f62379902936a3a6d316d65a6836b3de45b0e891f77c5c6e7b54c371a693d566`，未修改 beta 环境 |
| 公开 profiler | `tools/performance/profile_workload.py`，SHA256 `30715d7277c83f19859a39ab259965978447d69d5245d49ce896f48cd3cad35a` |

Jittor 核心在 `jittor-lab/worktrees/p3-20261027-jittor`，插件开发仍在
`jittor-tensorcircuit`；旧插件隔离 checkout 仅用作 A/B。环境、原始请求、数组、
逐样本与日志保存在共同父目录 `jittor-lab/_state/p3-plugin-opt-20261028.4Y8DVt/`。
摘要记录各来源和原始证据 SHA，不将虚拟环境、编译缓存或大体积 trace 放入仓库。

同一 TFIM、RZZ/RX ansatz、`expectation_ps` 和 `plain` contraction；
complex64 状态/矩阵、float32 参数与损失/梯度。每项独立解释器，先首次调用，
再 warmup 3、repeat 30。每次 fresh call 并同步全部结果，完整梯度参与计时和
逐元素差分。前向为 inference；host fetch、输入迁移、设备和来源断言在计时窗外。
`rtol=2e-4, atol=2e-5` 不变。未清空 JIT cache，first-call 不是保证冷缓存时间。

两轮反转配置、插件和框架运行顺序。数值线程 1，父进程 `taskset 40-47`；
因 `OMP_PROC_BIND=close`、`OMP_PLACES=cores`，加载 OpenMP 后双方主线程实际
affinity 都为 `[40]`。这是受控单线程比较，不是八核吞吐或正常使用的性能上限。
GPU 单独空闲边界检查和 UUID 门禁不等于连续独占监测。

正式批次：`formal-plugin-ab-cpu-r1.n7ywzms0`、
`formal-plugin-ab-cpu-r2.3gyg15ao`、`formal-plugin-ab-cuda-r1.hv2kyn2g`、
`formal-plugin-ab-cuda-r2.j0xlosz3`。运行方法见[工具说明](../../../tools/performance/README.md)。

## 3. 未插桩插件 A/B

表内均为 p50 耗时比，第 1 / 第 2 轮；小于 1 表示左侧较快。
“新/旧”固定 Jittor 核心，用于衡量这两项插件改动合计的收益；
“新/PyTorch”是每组独立 oracle pair 的比值，不互相借用参考计时。

| 工作流 | CPU 新/旧 | CUDA 新/旧 | CPU 新/PyTorch | CUDA 新/PyTorch |
| --- | ---: | ---: | ---: | ---: |
| batch8，32×32 matmul | 0.453 / 0.451 | 0.394 / 0.416 | 1.481 / 1.457 | 0.785 / 0.914 |
| 同项 value-and-grad | 0.527 / 0.722 | 0.617 / 0.757 | 0.331 / 0.364 | 0.212 / 0.244 |
| 64×64 matmul 控制组 | 0.899 / 1.022 | 1.006 / 0.997 | 1.305 / 0.899 | 0.565 / 0.712 |
| 同项 value-and-grad 控制组 | 0.998 / 0.964 | 0.924 / 0.844 | 0.312 / 0.310 | 0.211 / 0.191 |
| n6/d3 线路前向 | 0.901 / 0.921 | 0.980 / 0.965 | 1.377 / 1.540 | 0.953 / 0.912 |
| n6/d3 value-and-grad | 0.888 / 0.965 | 0.909 / 0.930 | 0.757 / 0.786 | 0.616 / 0.538 |
| n12/d4 线路前向 | 0.875 / 0.891 | 0.949 / 0.966 | 1.451 / 1.567 | 0.945 / 0.978 |
| n12/d4 value-and-grad | 0.958 / 0.922 | 0.865 / 1.002 | 0.913 / 0.854 | 0.613 / 0.596 |

二维控制组并非新分流的目标，也有运行波动；尤其 PyTorch 侧时间变化不能算成
插件收益。两轮 30 样本不足以证明所有形状或长期运行的尾延迟稳定性。

必须保留的反例：CPU n12 前向第 2 轮、求导第 1 轮，新/旧 p90 分别为
1.352/1.352；CUDA n12 求导第 2 轮为 1.364。CPU n12 求导第 1 轮虽 p50
快于 PyTorch，p90 却为其 1.303 倍。CUDA batch matmul AD 第 2 轮 p90 也
没有随 p50 同比例改善（新/旧 1.010）。不删长样本，不将中位数领先写成每次调用领先。

64 对 oracle 与 32 对直接 A/B 都检查完整值/梯度、shape/dtype、有限性、
实际设备、相同输入与源码稳定性。直接 A/B 不是全部 bitwise identical，
例如 CUDA batch matmul AD 的标量 loss 有约 `1.22e-4` 差值，但通过原相对/绝对容差。
完整样本、p90、first-call、最大值和每项误差见 [ab.json](ab.json)/[ab.csv](ab.csv)。

## 4. profile 定位与责任划分

公开工具重用原请求，在新进程先跑正常调用，再单独采集 Python/native
profile；每步同步和检查设备，最后完整输出与该进程的正常调用比较。
本轮外层 `profile_cases.py` 再将数组与封存的真实 PyTorch NPZ 差分；
单独运行公开 CLI 不等于重新完成跨框架 oracle 门禁。计时不混入正式 A/B。
native 采用 `sync=False`，不额外触发全局
无关 retained graph；失败或截断报告保留，不当成完整归因通过。

CPU/CUDA n12 前向各 10 步的 shape 查询均为 81,290 次。旧插件还产生
824,910 次该方法的生成器调用；新插件消除它们。CPU `shape_tuple` cumulative
从 313.116 ms 降为 119.805 ms，CUDA 从 304.69 ms 降为 118.59 ms。
这些是插桩的调用结构证据，实际收益仍引用 §3。

batch8×32 matmul 的旧路径包含 einsum 解析和配对，新路径直接进入原生
`blas_batched_matmul`/CUDA 对应实现。减少的是插件选择的通用规划路径，
不是新增了原来不存在的 BLAS kernel；不能只按插件 frame self 比例判断改善。

CPU n12 当前前向的 Python frame exclusive self 分布为：TensorNetwork
43.53%、插件 13.92%、Jittor Python 12.43%、TensorCircuit 8.39%、
builtin/未归属 19.39%，其余为工具和其他库。内含不可再分的原生工作，且
cProfile 总时间明显高于普通调用；这不是正常运行的严格组件成本饼图。
它支持继续处理图复制/边维护、shape 元数据，而非将 CPU 差距全部归为 BLAS。

当前 CUDA n12/d4 的每次前向记录 1,473 个 kernel、20 个 executor batch；
value-and-grad 则为 4,213 个 kernel，但只有 1 个 batch。因此 AD 的大量小
kernel 不能全部用前向切图解释。核心 scalar fusion 守护及 shape 元数据批量导出
的精确源码和验收需求已写入 core-gaps §3.17/§3.18。

每次 n12 前向还有 242 次 HtoD、共 16,000 bytes，来自初态/gate/Pauli 小常量。
这是高频小上传问题，不是大张量带宽不足；核心已有 scalar 常量化和 ordered
小上传优化，但当前 ArrayOp 迁移未走后者。优化必须保留 host buffer 生命周期、
alias、device 和 capture 合同，不在插件按 NumPy identity 缓存用户输入。

batched solve 的插件包装仅调用 `jt.linalg.solve`。当前三维输入经 `numpy_code`
进入 CuPy `batched_gesv`，每次前向记录 12 个 kernel 和一次 1-byte 状态 DtoH；
AD 每次三次 solve/三次 info 读取。CuPy 内部等待和部分 Driver API activity
未被原生 profiler 完整归因，不能将未归因事件解释为 callback 之外的工作。
原生 batch 扩围、状态检查整合及高阶联系需要核心处理，不能通过关闭错误检查提速。

CUDA n6/d3/b16 的 10 次完整求导中，默认 loop 与显式 native 分别产生
306,600/18,150 个算子、242,740/8,180 个 kernel；VQE 函数体调用从
160 次降至 10 次，shape 查询从 359,040 次降至 22,440 次。native trace
中出现 physical `complex64[16]` 的 sin/cos/conj/multiply 融合链。
批量构图、融合与 batched BLAS 同时变化，不能把收益只归于 scalar fusion
守护；完整能量/梯度门禁通过，不代表任意 pytree/aliasing 已可切换默认实现。

CPU n4/d2 MPS 的 35 步 native profile 在旧 QR 路径上仍复现执行形态突变：
step 0–24 每调用 39 batch/3,312 ops、约 47–52 ms；step 25–27 分别
629.532/1,346.924/724.778 ms，batch 增至 40/1,640/2,656；
step 28–34 持续 2,656 batch/4,115 ops、约 61–67 ms。
最终完整能量/梯度与 PyTorch 误差为 `4.29e-6/2.80e-6`，trace 未截断。
step 26–27 的 compile/lookup phase 为 1,279.069/657.741 ms；
step 25 则主要落在 fused operator host 中。该范围也可包含 cache miss
后的同步编译，不能简单称为 kernel 本体耗时；lookup phase 也不全是新编译。
当前缺少逐步 live_ops、flush reason 和 cache miss 事件，不能把旧诊断的
100,000 live_ops 阈值相关性写成已确认因果，也不能据本次较短停顿宣称历史
数百秒尾延迟已消失。

## 5. 插桩与异步提交的边界

`jt.profile` 的 step trace 本身会拒绝异步 executor handover。但本轮正式协议
主线程只有 `[40]`，无插桩时也找不到同 L3 中另一个 allowed CPU，因此不能说
本轮 native profile 关闭了原本正在工作的异步执行。

两次 CUDA n12 前向 native trace 的算子/kernel/上传计数一致，插桩 wall 却从
早期 smoke 的 1.361 s 变为正式 profile 的 0.755 s。不能据此声称性能优化，
也不能拿 device busy/wall 的 2.4% 或 4.3% 当普通运行的 GPU 利用率。
CPU `operator_launch` 包含实际 CPU 计算；`executor_compile` 包括 kernel/cache
查找而不只是新编译；`python_and_graph_build` 是混合 residual，不是插件专属。

另用不启用 step trace 的 CUPTI activity-only 工具，比较 `OMP_PROC_BIND`
close/false 与 async default/0，两轮反转顺序。其结果仍为 Jittor-only 诊断，
没有新的同步 PyTorch 计时；CUPTI 仍有开销，且 reader 不暴露 dropped-record
检测。不得从该控制组推导新的跨框架速度比。

8 组均通过，普通调用先执行 warmup 3/repeat 30，再采集 10 次 activity；
所有完整输出通过原容差，activity/normal 数组相同，对封存 PyTorch 的最大
绝对误差均为 `5.6266785e-5`。下表是 Jittor-only 普通调用，不是 activity wall：

| 轮次 | OMP_PROC_BIND | async | p50 / p90 / max（ms） |
| --- | --- | --- | ---: |
| 1 | close | 默认 1 | 59.625 / 66.412 / 102.057 |
| 1 | close | 0 | 56.382 / 83.284 / 105.107 |
| 1 | false | 默认 1 | 59.642 / 66.941 / 109.175 |
| 1 | false | 0 | 57.648 / 66.139 / 112.622 |
| 2 | false | 0 | 56.894 / 90.131 / 109.364 |
| 2 | false | 默认 1 | 58.701 / 65.498 / 102.168 |
| 2 | close | 0 | 56.933 / 64.730 / 108.742 |
| 2 | close | 默认 1 | 61.092 / 78.157 / 125.804 |

`close` 的真实 affinity 为 `[40]`，没有 async handover；`false/default`
为 `[40..47]`，两轮都实测每调用完成 3 个 async batch。所有窗口
`step_trace_active=0`；8 组均为每 10 调用 14,730 kernels、
2,420 HtoD/160,000 bytes、230 memset。异步 worker 启用并未消除这些事件，
关闭 async 的 p50 略低也不伴随一致的 p90 收益，不据此修改默认策略。
activity-only 没有 inline executor batch/flush reason，不能证明差异具体
来自提前切图。全部 240 个普通样本、实际 flags/counters 和来源见附件。

## 6. 正确性、失败尝试与未覆盖项

CPU/CUDA shape、matmul、contraction 定向各 135 项通过。完整 CPU 为
1130 passed、8 skipped，pytest 用时 1290.44 s；1138 节点保留旧 1043 项，
新增 95 项，无删除。完整 CUDA 为 1137 passed、1 strict xfail，1328.10 s，
两端节点集合与顺序相同。独立审计确认 CPU 的 8 个 skip 在 CUDA 上全过；
唯一 xfail 是 `test_producer_dlpack_exports_signed_negative_strides`，
原因仍为 CuPy 13.6.0 以 unsigned division 导出 negative strides，不计为通过。
新增 95 项分别是 batch matmul 39 项、shape metadata 18 项、profile 工具 38 项。
CPU 的 4 条 warning 包含禁用 CUDA 时 CuPy seed 提示及空输入 std 的 NumPy
参考警告；没有转成额外 skip。CUDA 有 2 条空输入 std 的 NumPy 参考 warning。

四轮正式 A/B、profile、定向与完整回归的运行时和原始请求均无漂移；独立审计
核对了 37 个测试文件、15 个公开 Python 工具、实际 import 来源及 JUnit。
`black --check src tests example.py tools`（58 文件）、`mypy src`（5 文件）、
capability check、diff check 通过；证据导出器的 8 个纯测试也通过。

正式 64 对之前有一次工具命名失败：最初 `tools/performance/profile.py`
遮蔽标准库 `profile`，导致 PyTorch AD 导入 `cProfile` 时失败。该批开始 7 对，
4 对前向通过、3 对 AD oracle 导入失败，另外 9 对尚未开始；没有复用这些计时。
改名为 `profile_workload.py` 并补两种工作目录的标准库导入回归后，从头重跑
全部 64 对。原失败完整保留在 `aborted-import-shadow/`，不计入成功正式批次，
也不当作 Jittor 数值失败。

本轮 A/B 不覆盖整个 12-workload 矩阵；旧 QR 候选、CPU n20 参考精度失败与
MPS 极长尾保留原来源。没有提高能力矩阵评级，没有构建/发布新 wheel，
也没有提交、推送或修改 Jittor 核心。DMCircuit/U1Circuit、测量/采样、RNG、
SVD 截断、峰值内存、多线程吞吐与更多 dtype/形状仍需独立性能覆盖。

## 7. 后续工作与附件

先处理 MPS 长循环稳定性；插件继续扩展有完整语义门禁的显式 native batching。
上游侧按实际热点评估短 scalar 链融合、小常量上传、批量 solve 和 shape 元数据
导出。TensorNetwork 图结构操作是调用方工作，不包装成 Jittor 缺失算子。
具体优先级和关闭条件以 [core-gaps](../../jittor-core-gaps.md) 为准。

- [ab.json](ab.json)、[ab.csv](ab.csv)：64 对真实 oracle 与 32 对直接 A/B，保留全部普通样本、误差、来源和 p90/最大值。
- [profiles.json](profiles.json)：本轮 25 项与此前 2 项 smoke 分开记录，共 27 次；旧工具名/哈希保持原样。
- [python-ownership.json](python-ownership.json)：14 项 Python frame 的 exclusive self 归属、主要函数和原始 `.prof` 哈希。
- [native-hotspots.json](native-hotspots.json)：MPS 35 步逐步 phase、batch/算子计数，以及 loop/native 的融合与 kernel 观察。
- [activity-summary.json](activity-summary.json)：8 组亲和性/async 控制、240 个普通样本及原始 flags/counters/CUPTI 证据。
- [correctness.json](correctness.json)：定向与全量 JUnit、节点集合、skip/xfail、完整源码和工具来源。
- [final-source-audit.json](final-source-audit.json)：最终独立源码/测试/工具与跨设备节点审计；文档修改与运行时代码分开处理。
- [excluded-attempt.json](excluded-attempt.json)：首次工具命名失败的 7 个已完成 pair、9 个未启动项及原始证据哈希；不进入正式 A/B。
- [evidence-index.json](evidence-index.json)：上述生成附件与归档器的 SHA256；大体积原始 trace/NPZ 保留在工作区，不改写历史证据。
