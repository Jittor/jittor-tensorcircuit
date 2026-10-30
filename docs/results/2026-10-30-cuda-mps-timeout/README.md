# CUDA MPS 长尾与超时定位

日期：2026-10-30。范围只限 GPU 性能与长尾诊断；没有修改插件或 Jittor 运行时，
没有新增 CPU 性能扫描，也不构成新的完整 beta/wheel 验收。

## 1. GPU 上目前能否快于 PyTorch

正式计时沿用同日[候选验证](../2026-10-30-fix-flaw-verification/README.md#3-代表性性能抽测)，
不是用本页插桩数据重新排名。下表为同设备、同输入的 p50 耗时比 Jittor/PyTorch，越小越快。

| GPU 工作负载 | 两轮耗时比 | 当前判定 |
| --- | --- | --- |
| n12/d4 TFIM 前向 | 0.854 / 0.886 | 所测点有优势 |
| 同线路 value-and-grad | 0.588 / 0.618 | 所测点有明显优势 |
| batch4×32×32 solve value-and-grad | 1.647 / 2.009 | 仍落后，需要原生 batch 路径 |
| n4/d2 MPS value-and-grad | 首轮超时 / 次轮 p50 0.581 | 不能判定胜出：次轮均值为参考的 67.73 倍，最大 234.790 s |

因此只可声明这些 dense 线路测试点领先，不能声明 GPU 主要功能整体领先。
MPS 是当前 GPU 性能线的首要阻塞，solve 排在其后；CPU 既有数据保留为历史证据，
暂不作为当前性能优化的推进目标，CPU 正确性回归要求不变。

## 2. 固定来源与诊断口径

- Jittor `514flowey/jittor:fix-flaw@81d0bdf2ec023ccf2cf86b42a2c8f99a92c81b0d`；
  开始前重新 fetch，目标远端与独立 worktree 相同，tree 为 `4e86d4d5e2773acd885bff9ce962ff875feb13d0`。
- 插件 `ccc63f616c6fe1eb1c6225102caa9f85e32883d6`；backend.py SHA256
  `86cef49700c6ec88e8ae0bb62c5261a2894e656f70390ebcc1bd5d1736a2b64d`。
- TensorCircuit-NG `e606e50b3b692315ea67f8c9da0378094570e77c`；环境与工具链同候选验证，
  实际 GPU 为 L20Z，UUID `GPU-04c7f6a8-7ff5-8cac-32ff-3e838a6f8611`。
- MPS 复用原请求的相同输入（SHA256 `494fd5c95da5ab3e053651f7d2ab1092338801c8749411e4e41dbf5ce7197868`）：
  n4/d2、complex64、无截断 QR、warmup 3，参数/损失为 float32。
- 框架进程串行；MPS 诊断沿用已经执行过正式 R1/R2 的性能缓存。原生小探针使用独立单测缓存。
  这是温缓存诊断，不是新一轮冷缓存性能验收，也不能将不同诊断之间的时间差归因于开关。
- 流式记录每轮构图/求导调用、末次同步、live ops/vars/holders、执行器调用数和 GC 计数。
  每两秒采样本进程组及 GPU 活动。baseline 的第 34 次调用另外带 cProfile，并在该慢段
  采集一次 GDB 原生栈；这些观察都会扰动耗时，不用于正式速度比，也不是 CUPTI kernel 时间。
- 沿用 worker 的数学、首末输出一致性、host fetch 前设备检查及完整 MPS/dense state、能量、梯度门禁。
  末次输出再与原请求的独立 PyTorch CUDA oracle 数组比较，容差仍为 `rtol=2e-4, atol=2e-5`。
  不声称每个中间样本都做了跨框架差分。

所有成功诊断均核对前后运行时来源稳定，MPS 运行核对同一 GPU 的前后进程边界。
完整请求、返回值误差、逐次计数、计时及来源见 [summary.json](summary.json)。

## 3. 已确认的长尾触发链

```text
重复构图后旧图仍存活
    → live_ops 跨过 100,000
    → submit_pending 强制 run_sync，切分/融合形态变化
    → 新的 JIT 编译任务
    → Python 求导调用等待编译完成，形成长尾
```

默认路径保持自动 GC 开启。call 1 为 first-call，2–4 为 warmup，
call 5 才是正式计时样本 1，因此 call 33/34 对应旧报告的第 29/30 个计时样本。

| 调用 | 进入时 live_ops | 同步后 live_ops | 本轮执行器调用数 | call 耗时 | 末次同步耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 | 94,042 | 97,482 | 39 | 46.68 ms | 16.70 ms |
| 33 | 97,112 | 100,607 | 394 | 1.559 s | 0.059 ms |
| 34 | 100,237 | 101,044 | 1,671 | 24.327 s | 0.059 ms |
| 35 | 100,674 | 104,086 | 2,694 | 914.52 ms | 0.030 ms |
| 39 | 112,480 | 115,681 | 2,694 | 96.32 ms | 0.023 ms |

第 34 次的 Python profile 中，`jt.grad` 累积 23.798 s，QR backward 累积 23.507 s；
`conj`/`index` 的 Python 调用看起来很慢，但不能据此断言它们的 GPU kernel 很慢。
原生栈直接显示主线程在
`Executor::submit_pending → run_sync → parallel_compile_all_ops` 等待编译线程，
编译线程在 `cache_compile → system_with_check/system_popen` 等外部编译器。
编译日志有新的 `Compile FusedOp`，进程采样有 nvcc/cicc 活动；该次最终正常完成，
不支持将这次暂停判为死锁。详见 [Python profile](baseline-profile.txt)、
[原生栈](baseline-native-stack.txt)和[编译日志](baseline-compiler.log)。

源码位置相对上述 Jittor 提交：`src/core/executor.cc:194–208`。
`lazy_execution=1` 只在 live_ops 小于 100000 时返回；超过后经相应守护进入
`run_sync({target}, true)`。这不是普通 `auto_flush_ops=128` 的提前提交路径：
后者另有 `auto_flush_bytes=8 MiB`，且在 backward 构图时被 `grad_construction_depth`
守护禁用（同文件 114–118 行）。

### 3.1 关闭普通 auto-flush 与每步 GC 的对照

| 诊断条件 | 总调用数（含 first-call/热身） | 主要观察 |
| --- | ---: | --- |
| 默认路径 | 39 | 第 33 次跨 100,000；每轮执行数由 39 升至 2,694；结束一次 GC 后仍 112,613 个算子 |
| `auto_flush_ops=0` | 39 | 第 33 次同样从 97,112 跨到 100,607；后续仍每轮 2,694 次执行，不消除阈值切图 |
| 每轮开始前完整 GC | 74 / 114 | 两轮均保持每调用 39 次执行；后段调用前稳定在 80,130，GC 后 76,893，未达到阈值 |

每轮 GC 确实改变了触发条件，但不是已采用的优化：114-call 对照的计时段平均 GC
本身花费 53.82 ms，且仍保留数万个旧算子；记录的诊断 p50 为 127.25 ms，
不能将去掉 GC 耗时后的 call 时间冒充真实加速。每步 GC 计入相应诊断样本；
结束后的连续 GC 扫描单独记录，不计入样本。
不同开关顺序复用缓存，且只有 baseline 带 cProfile/GDB；不比较这些行之间的速度比。

结束后继续完整 GC，在关闭 auto-flush 组中，live_ops 从 115,230 经第一次 GC
降至 112,548，累计第 64 次完整 GC 才归零，第 65 次回到只保留输入的一个 holder。
114-call 的每步 GC 组结束后也需同样的分层释放。这里是**旧图可回收但回收节奏严重滞后**，
不是已证实的永久泄漏；也不能把“一个 gc.collect() 后仍有节点”当作泄漏证明。

四组 MPS 完整数值与设备检查均通过；对原独立 Torch oracle，能量/梯度最大绝对误差
分别为 `3.34e-6 / 1.32e-5`，未放宽容差。

## 4. 为什么旧图释放不及时

原生探针不导入插件和 TensorCircuit。固定 full-rank complex64 的 3×2 矩阵，
重复 QR 及 `||Q||²+||R||²` 求导，每次检查完整重构、解析能量及梯度 `2A`，
检查真实 CUDA 驻留，再释放本次局部结果。为隔离周期回收，16 步阶段显式关闭自动 GC，
之后手动完整 GC；它是生命周期实验，不是正常执行延迟基准。

| 原生 QR 对照 | 16 步后 live_ops | 第一次完整 GC 后 | 第二次完整 GC 后 |
| --- | ---: | ---: | ---: |
| 默认 retain_graph=True | 1,076 | 64 | 0 |
| retain_graph=False，仅诊断 | 676 | 64 | 0 |

默认组的 `_QR` 类从热身后的 2 个增至 34 个，`grad` 闭包均捕获 Var 输入 `x`；
第一次 GC 后仍有 32 个这样的类，第二次后全部消失。这证明存在**可回收、分层释放**，
不应写成不可回收的 native 内存泄漏。

另一组 15 个纯 Jittor 控制（5 类 × forward-only / 默认 backward / 不保留图 backward）
每项重复 20 次并检查全部值/梯度：原生乘法、模块级无状态 Function、模块级保存输入、
模块级保存 detached 输入均没有存活算子累积；只有每次新建且闭包捕获输入的局部
Function 类增长到 60 个算子，完整 GC 后归零。三种执行方式都出现，
因此不能把它简单归因于默认 `retain_graph=True`，更不能直接削减高阶合同来规避。

对应源码：`python/jittor/linalg/decompositions.py:470–539` 每次 QR 新建 `_QR`，
其 `grad` 捕获本次 `x`，并在 backward 中再次 `qr(x)`；`_helpers.py:352–372`
通过 `_reconnect` 保留高阶路径。动态类型循环、闭包及 native callback 对前图的持有，
会让一个 GC 阶段释放的对象进一步暴露下一层待回收对象。
`Function._run_call`、`Tapes` 与 `GradCallback` 的生命周期也必须一起考虑。
这些原生对照收敛了上游排查方向，但尚未通过 QR 类定义重构 A/B 证明它是 MPS
全部残留节点的唯一来源，不将所有通用 Function 都列为有同样缺陷。

## 5. 历史 900 秒超时能确定到什么程度

原首轮 worker 只在结束时写完整结果，没有逐轮事件；900 秒是进程级时限，
不是测得单次 MPS 调用耗时。本轮确认了同源码、同输入、相同调用位置的
阈值切图和编译长尾，提供了该性能故障的直接机制，但没有重新创建全冷缓存，
也无法追溯旧 worker 在第几次调用消耗了多少时间。旧超时仍保留 `not_compared`，
不以温缓存成功覆盖，不把历史 900 秒全部记到某个 kernel 或某次编译。

上游建议先检查局部 linalg Function 类捕获 Var 的实现，评估模块级/仅缓存元数据的
Function 加 per-call 保存输入，并保留完整高阶 AD、alias、同步和异常合同；
同时为 `submit_pending` 暴露触发原因、存活图/编译计数，避免图释放节奏导致执行形态剧变。
这是待验证的修复方向，本轮没有修改核心来宣称已解决。

关闭条件：在不强制逐轮 GC、不提高阈值、不删除样本、不关闭高阶 AD 的默认路径，
完成跨原触发位置的长循环、冷热缓存复验、同设备完整数值门禁与存活图稳定性检查；
保留 first-call、均值、p50/p90、最大值和完整样本。然后重新评估 MPS 是否真正快于 PyTorch。
当前优先事项汇总在 [core-gaps §3.14](../../jittor-core-gaps.md#314-重复-mps-value-and-grad-的长尾与存活图定位)。

## 6. 复现与附件

先按[候选验证的环境说明](../2026-10-30-fix-flaw-verification/README.md#4-独立复现与证据)
准备固定源码的独立 CUDA 环境，所有 profile 设置在首次 import 前完成。
原生最小探针可直接运行，不需要 PyTorch 或 TensorCircuit：

```bash
python native_qr_lifetime.py --output /absolute/new/path/qr.json
python native_qr_lifetime.py --retain-graph 0 --output /absolute/new/path/qr-no-retain.json
python function_lifetime.py --output /absolute/new/path/function.json
```

使用插件现有 `tools/performance/run.py` 的 MPS 请求和输入即可复现逐轮跟踪：

```bash
python gpu_timeout_trace.py --worker /absolute/plugin/tools/performance/worker.py \
  --request /absolute/benchmark/request.json --output /absolute/new/path/trace
```

请求应为本报告 n4/d2、warmup 3、repeat 至少 35；`--no-auto-flush`、`--collect`
仅作诊断对照，不能成为隐藏的正式基准默认项。每步 GC 开销计入诊断时间。
输出父目录应预先存在，目标文件必须是新文件。脚本、来源与附件哈希见
[manifest.json](manifest.json)。当前 trace 脚本是 no-auto-flush/114-call 实际版本；
较早默认路径版本另存为 [baseline_trace.py](baseline_trace.py)，其哈希与运行 receipt 一致。
QR 脚本为多轮 GC 两个最终对照的实际版本。JSON 保留全部逐步计数与
原始正式结果身份；文本 stack/profile/编译日志做路径归一化，profile 去除末尾空行，
原文件哈希保留；CSV 使用 LF 换行，数值不变。

### 6.1 未混入工作负载结论的探针失败

- 首次 launcher 的 worker 参数顺序错误，在导入框架前失败；修正后用新标签运行，未覆盖原记录。
- 启用 30 秒定时 faulthandler dump 的一次导入阶段进程以 SIGSEGV 退出，未进入 measure；
  栈输出位于 SciPy 文档解析，原因未定位。后续不启用定时 dump，使用外部 GDB 在目标慢段采栈。
  该失败不是旧 MPS 超时的复现，也不据此新增一个已确认的核心缺陷。
- 原生 QR 初稿错误地给解析梯度多取了一次共轭；按该实标量损失的梯度 `2A` 修正，
  保留原失败，未放宽容差；后续所有重构、能量及梯度检查通过。

这些运行及成功记录均保存在 summary 的独立字段，不记为性能样本或成功回归数量。
