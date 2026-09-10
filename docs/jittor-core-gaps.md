# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

状态：当前问题清单

更新日期：2026-09-10

当前基线：`063531e5`（包含 `514flowey/jittor` master `c8cc3c26` 与 PR #4 的 cast batching）。下文注明旧基线复现的条目，其对应核心代码在本基线上仍未修改；不把源码核对等同于重新执行测试。

## 1. 边界

本文只记录阻碍 JittorBackend 对齐 TensorCircuit PyTorchBackend 的 Jittor 核心问题。

以下情况不算 Jittor 核心阻塞：

- 插件尚未为已有 Jittor 算子编写薄包装。
- 插件缺少 PyTorch 差分或边界测试。
- 能在插件中用现有可微 Jittor 原语正确组合实现的算法。
- PyTorchBackend 自身也未实现的完整 ExtendedBackend 接口。

判断为核心问题需要满足至少一项：

- Jittor Var、dtype、autograd 或 device 模型无法表达目标语义。
- 必须修改 batch transform、计算图、kernel、allocator 或对象生命周期。
- 插件只能通过错误的 silent cast/no-op，或无法接受的 host round-trip、densify、逐样本循环实现 PyTorch 常用路径。

## 2. 当前结论

当前最高优先级的剩余核心正确性问题是 CUDA float64 多行 CUB cumsum、SGD 非零 dampening 更新规则，以及原生 CUDA float64 Generator 从非零状态恢复后的序列不一致。RNG 权重校验还涉及 CPU 融合比较的 NaN 语义和 float64 `isfinite` 精度缺口。其他缺口是 native vmap 的剩余算子及变换组合、复数 linalg 与通用 `numpy_code` 回调链的高阶 AD、DLPack 原生 stride/非连续零拷贝与细粒度 stream、Generator 的 lazy 状态和设备合同、CPU 函数图缓存可用性、不同 profile 的共享配置非原子读写，以及 sparse 矩阵操作的批处理和设备内 coalesce。

本文只保留未解决项；已解决问题及验收记录见 `development-plan.md`。partial/unverified 项应先完成插件差分；只有出现可复现的核心失败后再升级为 Jittor issue。

## 3. 需要 Jittor 核心处理的问题

排序规则：P0 为直接阻塞当前 beta 的崩溃/正确性问题；P1 为其他已复现的数值错误及核心变换、互操作能力缺口；P2 为原生性能、构建可靠性和扩展功能。同级按当前 TensorCircuit 工作流影响排序。

### 3.1 CUDA float64 多行 CUB cumsum 的数值正确性

优先级：P1；原生基础算子静默返回错误结果

影响接口：当前 sm90 构建的 CUDA float64 `jt.cumsum` 多行路径及其梯度，间接影响采用该原语的 backend 归约与高阶 AD；其他架构尚未验证。

源码位置：`jittor/python/jittor/misc.py::{cub_cumsum,cumsum}` 与 `extern/cuda/cub/ops/cub_cumsum_op.cc`。

独立进程复现：完整 GPU profile 下执行 `python tools/probe_core_enhancements.py --case cumsum --device cuda --real-dtype float64`。输入 `[[2,0.2],[0.2,1.5]]` 沿末轴累加，在下述旧基线复现中得到全零，正确前向应为 `[[2,2.2],[0.2,1.7]]`。对输出平方和求导，一阶应为 `[[8.4,4.4],[3.8,3.4]]`，再对梯度和求导应为 `[[6,4],[6,4]]`，当时也均错误。该独立复现没有前置 linalg 异常图，因此不是只能归因于前例失败污染。

2026-09-06 在 `aecc9eed` 的 sm90 构建中已闭环定位：多行 `BlockScanKernel<double>` 每线程使用 91 个寄存器，代码固定每块 1024 线程，需求 93184 超过设备单块 65536 的寄存器上限。`--pre-sync --cuda-errors` 在第一次输出同步后从同一 CUDA runtime 取得错误 701：`too many resources requested for launch`。核心没有检查该 launch 错误，因而读出未写入的缓冲区（独立进程中为零，复合进程中也可能是前例残留值）。当前基线的 CUB kernel 仍未修改，`numpy_cumsum` 的高阶 AD 改动不解决此资源超限问题。

对照中 float32 `(2,2)` 多行内核使用 56 个寄存器/线程并通过；float64 一维长度 4 使用不同的 `DeviceScan`，也通过前向与两阶导数。完整 4096 列和 `no_fuse`/预同步均不能修复 float64 多行失败，因此该问题不是仅短行参与条件、融合或前例异常污染。修复需依据 kernel 资源用量调整线程配置并检查 launch 错误，验证不同架构/编译器配置。短行 collective 参与条件仍是单独需覆盖的边界，不能据此代替已确认的资源超限原因。插件已采用设备内可微扫描 fallback 绕过，但不能因此把原生 CUB 路径标记为通过。

核心验收：float32/64 的一维、多行、不同轴和短行/跨 tile 长度均通过前向与一阶、二阶解析检查；检查 CUDA launch 错误，不能读出未写入的输出缓冲区；不通过降 dtype 或 host round-trip 修复。

### 3.2 SGD 非零 dampening 的更新规则

优先级：P1；影响显式配置 dampening 的训练正确性，不阻塞当前已验收的默认配置

影响接口：`jt.optim.SGD` 及使用原生 optimizer factory 的 TensorCircuit optimizer adapter。

源码位置：`jittor/python/jittor/optim.py::SGD.step`，以及 `torch_compat.py` 安装的 `_step_torch_closure`。

当前机制：`optim.py:345` 每步都执行 `v = momentum*v + (gradient + weight_decay*p)*(1-dampening)`，并以零初始化 momentum buffer。这样既会把首次动量更新缩小，也会在 `momentum=0` 时错误应用 dampening。兼容 wrapper 转调同一原生 step，并没有补充这两条 PyTorch 更新规则。2026-09-10 在 `063531e5` 纯 CPU 核心探针中再次得到下表结果。

纯核心复现（不经过插件）运行 `python tools/probe_core_enhancements.py --case sgd_dampening`。初始 `p=1`，每步 `optimizer.step(2*p)`，传入线性损失使梯度恒为 2，`lr=0.1, dampening=0.2`：

| momentum | 当前 Jittor 三步参数 | 隔离 PyTorch 三步参数 |
| --- | --- | --- |
| 0 | 0.84, 0.68, 0.52 | 0.8, 0.6, 0.4 |
| 0.8 | 0.84, 0.552, 0.1616 | 0.8, 0.48, 0.064 |

插件不通过修改梯度或猜测原生 buffer 初始化状态修补此算法；当前保留明确记录的原生语义。核心验收需覆盖无动量时忽略 dampening、首个有效梯度直接初始化 momentum buffer、后续更新、多参数组与 checkpoint 恢复；默认 dampening=0 的 SGD/Nesterov 不得回归。

### 3.3 RNG 的 CUDA float64 状态恢复、CPU 浮点校验及 lazy/设备合同

优先级：P1；CUDA float64 同设备非零状态恢复和 CPU 非有限值校验均已复现错误。原有 lazy、设备与变换合同仍是本节的 P2 边界。

影响接口：`set_random_state`、`stateful_randn`、`stateful_randu`、`stateful_randc`、implicit random API，以及 random 与 vmap/compile 的组合。已确认的数值失败是 CUDA float64 uniform 流的非零 checkpoint 重放；插件 categorical 使用同一 float64 uniform 原语，也不能据此保证 checkpoint 重放。

源码位置：

- `jittor/python/jittor/__init__.py`：`jt.random`、`jt.rand`、`jt.randn`
- `jittor/python/jittor/src/misc/random_generator.{h,cc}`：独立 generator 状态
- `jittor/python/jittor/src/ops/random_op.cc` 与 `extern/cuda/curand/ops/curand_random_op.cc`：状态实际推进位置
- `jittor/python/jittor/extern/cuda/curand/src/curand_wrapper.cc`：cuRAND seed/offset 恢复
- `jittor/python/jittor/batch_transform.py`：vmapped random 的 ambient batch context
- `jittor/python/jittor/torch_compat.py`：设备参数与状态兼容层
- `jittor/python/jittor/misc.py` 与 `compiler.py`：浮点分类及 CPU 融合 kernel 的编译选项

P1 数值错误：

2026-09-10 在 `063531e5`、完整 `gpu-jtcuda` profile 的 GPU0 上，纯核心同设备 save/restore 复现如下，不经过插件扫描、索引或随机数包装：

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 1
g = jt.core.Generator("cuda:0").manual_seed(59)
warm = jt.random((65536,), "float64", "uniform", generator=g)
warm.sync()
saved = g.get_state()
first = jt.random((65536,), "float64", "uniform", generator=g)
first.sync()
expected = first.numpy().copy()
advanced = g.get_state()
g.set_state(saved)
second = jt.random((65536,), "float64", "uniform", generator=g)
second.sync()
actual = second.numpy().copy()
print(saved, advanced, g.get_state())
print(np.array_equal(actual, expected), np.count_nonzero(actual != expected))
```

`saved` 为 `"59 0 65536 59"`，自然继续采样后的 `advanced` 与恢复后再次采样的最终 state 都为 `"59 0 131072 59"`，但实际 `array_equal=False`，65536 个元素全部不同。相同流程的 float32 对照逐项一致。每次采样都已显式 `sync()`，因此这不是仅由待执行随机图或插件 lazy 输出造成的状态时序问题；状态字符串相同也不足以证明随机流一致。本轮小 shape 的 float32/64、normal/uniform 混合状态重放通过，不能将这些局部结果外推到上述大样本非零 checkpoint。

源码已确认的实现路径是：`curand_random_op.cc:39/54` 对 float64 uniform 调用 `curandGenerateUniformDouble`，但 `:66` 对 uniform 分支统一执行 `advance_cuda_offset(num)`；`random_generator.cc:55-73` 恢复保存的 offset，随后经 `curand_wrapper.cc:73` 调用 `curandSetGeneratorOffset`。上述复现证明当前序列化/恢复没有重建该位置的实际随机流，但尚未独立验证正确的 offset 计量与修复公式，不能预设将 `num` 改为 `num*2` 就能闭环修复；还需核对 dtype、分布、长度和连续调用之间的关系。

插件当前保留 `native=True` 为 experimental opt-in，创建 CUDA native generator 时发出 `RuntimeWarning`；需要可靠 checkpoint 重放时继续使用默认 NumPy Generator，默认路径不受此核心错误影响。`tests/test_native_random.py::test_native_large_float64_nonzero_state_restore` 保留独立纯核心精确比较：CUDA 标记 strict xfail，CPU 保持普通断言；xfail 不是数值验收通过。前向分布和从 seed 重新生成的测试独立保留，不用它们替代非零 state 恢复合同。

RNG 校验依赖的 CPU 浮点分类与融合比较（P1）：

2026-09-10 在同一基线的 CPU profile 中，以下纯核心表达式将包含 NaN 的权重判为合法：

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
p = jt.array(np.array([1, np.nan], dtype=np.float64))
valid = (p == p) & (p.abs() != float("inf")) & (p >= 0)
print(bool(valid.all().item()))  # True，正确应为 False
x = jt.array(np.array([2e307, 1.4e308, np.inf, np.nan], dtype=np.float64))
print(jt.isfinite(x).numpy())  # [False, False, False, False]
# 正确应为 [True, True, False, False]
```

两个问题的源码路径不同：`compiler.py:1173` 默认以 `-Ofast` 编译 CPU 融合 kernel，不能依赖 `p == p` 保留 NaN 检查；`misc.py:2716-2717` 也明确提醒了 self-compare 被优化为全 True 的陷阱。融合关系改变会影响组合比较的结果，单独物化部分比较通过不能证明融合路径正确。另一方面，`misc.py:2738` 的 `isfinite` 显式使用 `float(x)`，在 CPU 上将上述有限 float64 值降为 Inf；它不能作为保持 float64 范围的替代检查。本轮 GPU 大有限值探针通过，以上精度失败只按 CPU 证据记录。

插件改用独立 `jt.isnan` mask，再以 float64 判断 Inf 和负数，避免 NaN 自比较和 `isfinite` 降精度；`_simple_for` 为独立 code op 附加 `-O2`，不会将 NaN 检查并入原来的比较融合。该绕过不修改全局编译参数，也不把概率向量取回主机。核心仍需保证 CPU 浮点分类在完整 float32/64 范围内正确，并明确 NaN 比较在融合/非融合时的一致性。

其余 lazy、设备与变换边界（P2）：

以下前两项已在 2026-09-10 的 `063531e5` GPU0 纯核心探针中确认；多 GPU 实际采样及完整变换组合尚未验收：

- `random_op.cc:38` 与 `curand_random_op.cc:24` 在构图时捕获共享状态指针，实际随机生成发生在 `jit_run()`；CUDA offset 也在 `curand_random_op.cc:66` 的执行阶段更新。`random_generator.cc:49` 的 `get_state()` 仅序列化当前状态，不物化待执行的随机图。因而构图后、物化前的 `get_state/set_state/manual_seed`，以及同一 generator 多个输出的不同物化顺序，需要明确采样顺序和状态快照合同，不能直接假定等同于 eager 框架。
- `torch_compat.py:1507-1508` 将兼容层 device 转为仅 `"cuda"` 或 `"cpu"`，没有传递 `cuda:N` 的编号；原生构造器虽可解析编号，兼容层会丢失该信息。实际多 GPU 生成、device mismatch 检查及状态恢复时的设备归属仍需验收，不应依据单 GPU smoke 宣称支持。
- 另有尚未跨设备运行验证的源码边界：`random_generator.cc:63-68` 的 `RandomGeneratorState::set_state` 从状态字符串读入并覆盖内部 `device_id`；`:122-124` 的公开 `Generator.set_state` 仅转调该方法，不同步外层 `device_str`，而 `get_device` 在 `:127-128` 返回的仍是 `device_str`。因此导入另一设备的状态后，公开 `.device` 与内部状态的设备信息可能不一致。插件 `_native_random.py::_check_device` 当前只比较 `.device`，不能用该检查保证跨设备状态导入安全；插件只面向同设备状态操作，其中 CUDA float64 非零恢复仍受上述 P1 错误限制。本项仅确认源码字段更新关系，没有运行跨设备恢复或据此断言具体输出错误。
- native vmap 的 `same/different` 与独立 generator、嵌套 vmap、函数图缓存重放的组合需要逐项定义和验证。生成器对象存活、状态恢复与随机图重放不能依赖调用者额外猜测全局 seed 或同步时机。

纯核心 lazy 状态复现：`g = jt.core.Generator("cuda:0").manual_seed(17)` 的初始 `g.get_state()` 为 `"17 0 0 17"`。构造 `draw = jt.random((17,), "float64", "uniform", generator=g)` 后，state 仍是同一字符串；`draw.sync()` 后才变为 `"17 0 18 17"`（17 个请求元素按偶数长度填充为 18）。这确认状态在执行时推进，未在采样构图时预留，不代表偶数填充本身有误。

兼容层编号复现：`compat = jt.Generator(device="cuda:1")` 的 `compat.device` 显示 `cuda:1`，但 `compat._native.device` 为 `cuda`。这里只检查对象和参数传递，没有在 GPU1 上执行采样；已确认的是编号丢失，不能据此声称已验证跨设备输出的具体错误。插件通过原生 core 绑定保留设备编号，并显式完成设备采样来维持其 eager 状态合同；这不修复上面的 float64 非零状态数值错误，核心的无额外同步合同仍需完善。

核心验收：

1. 上述大样本 float64 非零 checkpoint 恢复逐项一致，并覆盖 float32/64、normal/uniform、奇偶与跨长度连续调用、dtype/分布混合；同时比较真实样本与 state，不能仅检查 seed/offset 字符串。
2. 对 lazy 构图、显式物化、状态保存/恢复、重新设 seed 的交错序列给出稳定、可复现的语义，覆盖同一 generator 的多次待执行采样。
3. `cuda:N` 编号完整传递；generator 与输出设备不匹配时按明确规则处理，不能静默改设备。
4. 状态恢复前后公开 `.device`、内部 `device_id` 和已创建的 CUDA generator 保持一致，或在不支持的跨设备状态导入时先明确拒绝；源 generator 提前释放不使已构建的随机图失效。
5. 与 native vmap 的 `same/different`、嵌套 vmap 和函数图缓存重放组合时，状态推进正确且不污染其他 generator 或全局 RNG。

### 3.4 native `vmap` 的剩余算子与变换组合

优先级：P1

影响接口：

- `vmap`
- `vectorized_value_and_grad`
- `jacfwd`、`jacrev`、Hessian 的 batched/组合路径
- TensorCircuit batched circuit evaluation
- 任何尚无 batching rule 的 Jittor op

源码位置：

- `jittor/python/jittor/batch_transform.py`：`BatchedVar` 与 native `vmap`
- `jittor/python/jittor/gradfunctional/functional.py`：`_as_tuple`、`_grad_preprocess`、VJP/JVP seed 构造

当前机制：

2026-09-10 在 `063531e5` 的 CUDA profile 已确认一个 nested vmap 正确性问题：内层函数若返回仅携带外层 batch level 的共享值，输出会重复外层批轴，梯度也重复累加。纯核心最小复现（在 CUDA profile 中运行）：

```python
import jittor as jt

x = jt.ones((2, 3, 4))
w = jt.ones((2, 4))
out = jt.vmap(lambda rows, shared: jt.vmap(lambda row: shared)(rows))(x, w)
print(out.shape)
print(jt.grad(out.sum(), w).numpy())
```

预期输出 shape 为 `(2,3,4)`，`w` 的每个元素梯度为 3；实际 shape 为 `(2,3,2,4)`，梯度全为 6。`batch_transform.py:812-817` 在 `o.level != 当前 level` 时直接取 `o.value`，丢失外层 wrapper，再用 `_ORIG_BROADCAST` 添加当前轴；外层 vmap 随后再次广播该值，造成重复。插件原先转交核心的路径同样复现；现已在 `_native_vmap.py` 对这种特定输出精确 fail-fast，保留依赖当前 level 的正常 nested 输出与普通未 batch 的共享 Var。该防护没有修复核心计算语义。

顶层 `jt.real/imag` 的兼容别名也未正确处理 `BatchedVar`：`torch_compat.py:10150-10151` 仅识别 `ComplexNumber` 和 `Var`，对 `BatchedVar` 分别原样返回输入或返回 `zeros_like`。GPU 参数化线路已确认 real expectation 因此仍为 complex64，触发 VVAG 的实标量检查。插件改用已有正确 batching rule 的 `.real/.imag` 属性，并让 complex-to-real cast 复用该路径；对应 dtype、值、梯度及线路 VVAG 回归通过只说明插件绕过有效，不能视为核心顶层别名已修复。

GPU native VVAG 的 alias 回归首先触发了 `3 * norm(row)` 的分派错误。本轮进一步在 `063531e5` 的独立纯核心 GPU 探针中确认：对 `x = jt.ones((2,3), dtype="float32")`，native vmap 内的 `3 + row.sum()`、`3 - row.sum()`、`3 * row.sum()`、`3 / row.sum()` 均报 descriptor 首参为 `int` 的 `TypeError`，分别涉及 `add`、`subtract`、`multiply`、`divide`。`batch_transform.py:950-953` 为这些算子保存的是 `Var` 方法 descriptor；反向 dunder 在 `:872-877` 把 Python 标量放在首参，递归剥离 batch wrapper 后，`:397-408` 最终调用该 descriptor 的首参仍是 `int`，而不是 `Var`。普通 `Var` 的 reverse dunder 和 tensor-first 写法不走同一失败路径。已实际执行的乘法最小复现：

```python
import jittor as jt
from jittor.batch_transform import vmap

x = jt.ones((2, 3), dtype="float32")
out = vmap(lambda row: 3 * row.sum())(x)  # 预期 [9, 9]，实际 TypeError
```

同一探针的 `3 ** row.sum()` 对照通过：输出 shape 为 `(2,)`、值为 `[27,27]`，输出总和对 `x` 的梯度全为 `29.6625328064`，符合 `27*ln(3)`。`pow` 使用不同的 Python 包装，不属于上述四类 descriptor 缺口；不能宣称所有 reverse 算符都失效。插件不通过执行失败后的 loop 重试掩盖这些缺口。

`batch_transform.py` 仍没有双输入 `solve` 的 batching rule，也没有为 `cumsum`、sparse 和自定义 `numpy_code` 建立完整的批轴合同。不能把矩阵原语支持前导 batch 维直接等同于可接受 `BatchedVar`；多输入 batch shape 广播、共享参数及多输出包装需分别实现和验证。

`vmap` 的 patch 安装仍是首次调用时发生：若在安装前捕获 `jt.linalg` 的原函数引用，再把该引用交给 `vmap`，可能调用未经过 batching dispatch 的函数。源码文档要求通过 lambda 在调用时重新取函数；这属于剩余 API 一致性边界。

完整 pytree、多输入/输出和 nested `vmap` 与 JVP/VJP/grad 的组合应按具体算子验收。尚未运行的组合属于覆盖缺口，不预先声称都会失败。

插件当前处理：

原生 vmap 只能在已验证的算子和变换子集内启用。尚无 batching rule 的路径需明确选择 loop fallback 或稳定 fail-fast，不能在执行失败后自动重跑有随机性或副作用的函数。

核心验收：

1. nested vmap 返回外层共享值时保留外层 level，只添加当前批轴；上述复现输出 `(2,3,4)`、梯度全为 3，并覆盖输出 pytree 和非默认批轴，正常 nested 路径不得回归。
2. TensorCircuit 实际进入 vmapped 函数的 `solve`、`cumsum`、sparse 和自定义 op 有 batching rule，未支持路径稳定 fail-fast。
3. 新增 batching rule 的 `vmap(jvp(f))`、`vmap(vjp(f))`、`vmap(grad(f))` 和 `grad(sum(vmap(f)))` 与逐样本/PyTorch 参考一致。
4. 新增规则覆盖多输入/输出、pytree、共享参数、complex64/128 和 nested vmap，不产生 silent detach、重复求和或 seed shape 错误。
5. 顶层 `jt.real/imag` 与张量 `.real/.imag` 在 vmap 内保持一致的实 dtype、值和梯度，不能把 complex 输入原样返回或把虚部静默归零。
6. Python 标量位于左侧的加、减、乘、除在 vmap 内保持正确的值、dtype、参数顺序和梯度，并能组合 VVAG；已通过的标量左幂和普通未 batch 的 reverse dunder 不得回归。其他 reverse 算符逐项验收。

### 3.5 复数 linalg 与通用 `numpy_code` 回调链的高阶 AD

优先级：P1

影响接口：复数 `inv`/`qr`，`svd`/`eigh`，以及仍使用不透明 `numpy_code` backward 的自定义算子与 `jacrev`/Hessian/嵌套 VJP 的组合。

源码位置：

- `jittor/python/jittor/linalg.py`、`misc.py`：基于 `jt.numpy_code` 的 forward 和解析 backward
- `jittor/python/jittor/src/ops/numpy_code_op.cc::NumpyCodeOp::grad`
- `jittor/python/jittor/test/_internal/opinfo/definitions/linalg.py` 与 `reductions_extra.py`

当前机制：

`linalg.py:815/1436` 的 native complex `inv`/`qr` 仍提前转入 `complex_inv`/`complex_qr`；这些分支的 backward 在 NumPy/CuPy 回调中计算，没有继续定义可微 backward。`svd` 和 `eigh` 的相应回调链同样需要处理。复数 QR/RQ 的前向或一阶梯度通过，不代表这些复数分支具备高阶 AD。

通用 `NumpyCodeOp::grad` 在 `numpy_code_op.cc:100-103` 仍对未注册 backward 的回调链报错；仅有解析一阶公式并不足以支持二阶。修复需用可微 Jittor 原语表达 backward，或继续定义 backward-of-backward，并分别验证 real/complex 与多输出依赖。CUDA 上回调可能使用 CuPy，不能把此可微性缺口统一归因于 host round-trip。

此外，`unary_op.cc:908-940` 对 complex 输入的 cast 仅为目标 real dtype 返回梯度；complex64/complex128 之间的精度转换会落入无梯度分支，而同 dtype 转换为 identity。该源码边界独立于 cast batching，需要核心补齐跨复数精度 cast 的 AD 合同；不能由 vmap 前向转换测试推导梯度已支持。

核心验收：

1. 对每个宣称支持高阶 AD 的算子分别通过 gradgradcheck。
2. real/complex、batched/unbatched 和多输出 factorization 都覆盖。
3. 与 `jvp/vjp/vmap` 的组合具有明确、可测试的支持矩阵，未支持路径继续稳定 fail-fast。

### 3.6 DLPack 空张量、输入校验、stride 与 stream

优先级：P1

影响接口：`to_dlpack`、`from_dlpack`、外部框架互操作和多 GPU 数据交换。

源码位置：

- `jittor/python/jittor/__init__.py::from_dlpack`
- `jittor/python/jittor/src/pyjt/dlpack.cc`
- `jittor/python/jittor/src/mem/allocator/foreign_allocator.*`
- `jittor/python/jittor/src/executor.cc` 与 `src/var_holder.h`

当前限制：

- 2026-09-10 CUDA 回归确认合法空 buffer 导入后的同步失败。`jt.from_dlpack(cupy.empty((0,3), dtype="float32")).sync()` 在 `executor.cc:797` 报 `v->mem_ptr || ...` 断言。CuPy 的零元素数组允许 `data=nullptr`；`dlpack.cc:533` 直接导入该指针，但执行器的结果检查没有零元素例外。`VarHolder::location/device_id` 也将空指针归为未分配，无法仅靠现有返回值正确报告其外部设备。插件保留独立 CUDA strict xfail，不用主机空数组或取消同步/设备检查掩盖问题；CPU 非空指针形式不能代替此合同。
- 超范围 flat span 缺少消费 capsule 前的验证。`dlpack.cc:493` 的 `PyLong_AsLongLong(flat_len)` 后未检查 Python 异常/范围，`:522` 仍继续重命名并消费 capsule。实际探针传入 span 长度 `11529215046068469750`，得到 `SystemError: ... returned a result with an exception set`；必须在构造 Var、执行地址偏移及接管 ownership 前明确拒绝非法长度。此次触发源是 CuPy 13.6.0 的负 stride 导出错误，不是 Jittor 对合法负 stride 的索引计算错误；该生产端缺陷本身不归为 Jittor core gap。
- Jittor Var 仍没有原生 stride 模型；非连续外部 tensor 不能零拷贝共享为原生 view。复制导入后的别名、写回及内存布局不能与外部非连续 tensor 等同。
- 非连续导入的设备内 gather 通过 `from_dlpack` 末尾的 `result.sync()` 保证复制在返回前完成，仍需同步；不具备细粒度异步 copy 合同。
- `dlpack.cc:546` 仍通过 `cudaDeviceSynchronize()` 实现保守 producer/consumer 同步，没有细粒度 stream event 语义。

这些限制不阻塞当前非空连续 tensor 的 TensorCircuit 示例，但阻塞更广泛的 PyTorch 互操作 parity。

核心验收：

1. CPU/CUDA 空 tensor 的 null/non-null buffer 均可导入、同步和导出，保留 shape、dtype、device id 及正确 deleter 生命周期，不能把零元素视为尚未物化的数据。
2. 非法 shape/stride/span、整数和地址偏移溢出在消费 capsule 前明确报错，无 pending Python exception、错误地址运算或 ownership 泄漏。
3. 若扩展非连续零拷贝，需原生 stride/view 模型及明确的别名、写回合同；不能将复制导入标为零拷贝。与 NumPy/CuPy/PyTorch 做 CPU/CUDA 双向差分。
4. producer/consumer stream 通过细粒度同步保证读写正确性，不依赖全设备同步。
5. 非连续输入和跨 stream 路径的 ownership、源 tensor 提前释放及多 GPU device id 行为正确。

### 3.7 函数级 compile 的 CPU 可用性与统一合同

优先级：P2

影响接口：`jit(..., jit_compile=True)`，以及 AD/vmap/control-flow 的整函数优化。

当前机制：

插件 `jit_compile=False` 返回原函数，与 PyTorchBackend 默认行为一致；显式 `jit_compile=True` 仍 fail-fast。兼容层的 `jt.compile(f)` 目前也返回原函数，不能当成已实现的函数编译。

`jittor.vcompiler.build/CachedGraph` 的 CPU 可移植性仍受 `vcompiler.cc:38` 在 `HAS_CUDA` 保护外包含 `cuda_fp16.h` 限制。`aecc9eed` 的 CPU profile 已复现因缺少 CUDA 头而编译失败，当前基线该文件未修改。不能从 CUDA 简单表达式的缓存重放能力推导 CPU 构建或 TensorCircuit compile 的完整合同已通过。

需核心完善 CPU 可独立构建和运行的可移植性，以及对外明确的图缓存、同步与变换支持合同。真实线路、AD/vmap/random 组合以及插件接入目前仍需验证，不能在未复现失败前把这些全部归因为缺少核心实现。复查命令：`python tools/probe_core_enhancements.py --case vcompiler --device cpu`（或完整 GPU profile 下 `--device cuda`）。

这不是当前 eager correctness 的阻塞，但属于完整 PyTorchBackend 行为和性能对标的一部分。

核心验收：

1. 可编译 TensorCircuit expectation 和 value-and-grad 函数。
2. 定义 static arguments、cache key、动态 shape 和重编译规则。
3. 与 grad、vmap、random 和控制流组合时结果不变。
4. `jit_compile=True` 有可观测的 trace/compile cache，而不是 no-op。

### 3.8 不同 JIT profile 的共享配置竞争

优先级：P2；影响 CPU/CUDA 并行开发验证与多进程编译的可靠性

源码位置：`jittor/python/jittor_utils/__init__.py::home`，`jittor/python/jittor/utils/asm_tuner.py`。

即使 `JITTOR_HOME` 与编译缓存按 profile 分开，`home()` 仍统一读取 `~/.cache/jittor/config.json`。当环境中的 `JITTOR_HOME` 不同于文件记录时，源码直接 `open(..., "w")` 后 `json.dump`；没有跨 profile 的文件锁或原子替换。另一个进程可在截断与写完之间读到空文件。

2026-09-06 在 `aecc9eed` 并发编译时已实际触发：`asm_tuner.py:15 → jittor_utils.find_cache_path():345 → home():43 → json.load` 抛 `JSONDecodeError: Expecting value: line 1 column 1 (char 0)`，随后 `parallel_compiler.cc:361` 报编译失败。失败发生在编译子进程导入阶段，并未进入该 cumsum 测试的数值比较。当前基线的对应配置读写代码仍未修改。

当前应串行不同 profile 的整个 JIT 编译阶段，不只是首次 `import jittor`。核心需使用跨 profile 的安全配置读写（如临时文件原子替换与必要锁），或避免显式环境变量覆盖反复修改共享默认值；验收应在不同 `JITTOR_HOME` 的 CPU/CUDA 子进程并发导入和编译时无损坏 JSON、无配置串用，并保留现有用户配置。

### 3.9 sparse 的矩阵操作范围与设备内 coalesce

优先级：P2

影响接口：COO/CSR、sparse-dense matmul、较大 Hamiltonian 与稀疏模拟。

当前限制：

- SparseCSR、`spmm`、COO `coalesce/to_csr` 仅支持二维矩阵；batched/higher-rank 的这些操作仍不支持。
- 不能把这个限制扩大到 COO 存储和 `to_dense`：核心 rank-3 COO 的重复索引累加及 values 梯度已通过 CPU probe。插件 `coo_sparse_matrix` 的 rank-2 限制属于 adapter 当前公开范围，不是核心不能表示高维 COO。
- `_CoalesceCOO.execute` 会把 row、col、values 全部转为 NumPy 处理，不只是同步一个动态 nnz 标量，仍需要设备内去重归约与明确的动态 shape 合同。

这些限制应先由 TensorCircuit 实际 workload 决定优先级，不要求为了完整 ExtendedBackend 提前扩展。

核心验收：

1. zero-nnz、重复索引、空行、非方阵和大 shape 不 densify。
2. float32/64、complex64/128 CPU/CUDA 前向和 backward。
3. 明确定义 batch sparse 的 shape/layout 合同。
4. COO/CSR 转换保持 device、dtype、gradient 和 duplicate 语义。

## 4. 尚未判定为核心问题的验证项

以下能力已有核心实现或可在插件组合，当前缺的是系统 parity 证据。发生失败前不应直接归因于 Jittor：

- complex inverse trigonometric/hyperbolic 的 branch cut 和梯度
- VJP 的多 `argnums`、pytree 和组合边界
- complex jacfwd/jacrev/Hessian
- cond/switch 的 eager 边界
- 多 GPU per-tensor migration
- `optimizer` adapter 的更多 optimizer/state 边界与 PyTorch pytree 细节
- sparse 的 layout、coalesced flag 和完整异常语义

处理流程：先增加 PyTorch 隔离进程差分；确认最小失败；读取对应 Jittor 源码；能在插件修复则留在插件，只有涉及核心模型或 kernel 才提交 Jittor issue。

## 5. 给维护者的问题优先级

以下顺序与正文 §3 一致：

1. P1：CUDA float64 多行 CUB cumsum 数值错误（§3.1）。
2. P1：SGD 非零 dampening 更新规则（§3.2）。
3. P1：Generator 的 CUDA float64 非零状态恢复数值错误与 RNG 校验依赖的 CPU 浮点分类/融合比较缺口，并保留其 lazy/设备合同边界（§3.3）。
4. P1：native vmap 的剩余 batching rule 与变换组合（§3.4）。
5. P1：复数 linalg 与通用 `numpy_code` 回调链的高阶 AD（§3.5）。
6. P1：DLPack 空张量与输入校验正确性，以及 stride/非连续零拷贝/细粒度 stream（§3.6）。
7. P2：CPU 函数图缓存可用性与统一 compile 合同（§3.7）。
8. P2：不同 JIT profile 的共享配置非原子读写（§3.8）。
9. P2：由实际 TensorCircuit workload 驱动的 sparse 矩阵扩展与设备内 coalesce（§3.9）。

## 6. 反馈模板要求

每个 Jittor issue 应至少包含：

- 精确 Jittor commit 和 CPU/CUDA profile
- 不依赖 TensorCircuit 的最小 Jittor 复现
- 实际输出或 traceback
- PyTorch 对应行为和允许容差
- 涉及的 Jittor 源码文件/symbol
- 建议验收测试，不预设未经验证的根因

插件层不得通过 silent dtype downgrade、silent CPU fallback、silent device no-op 或全局 shape 归一化掩盖核心问题。
