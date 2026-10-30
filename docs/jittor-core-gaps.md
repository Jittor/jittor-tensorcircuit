# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

状态：本文仅记录未解决的核心边界；整体验收范围见 [当前验收](development-plan.md#当前验收)，本轮候选定向验证见 [fix-flaw 验证报告](results/2026-10-30-fix-flaw-verification/README.md)，不等同新的完整 beta 或 wheel 验收。

更新日期：2026-10-30。

本轮验证基线：`514flowey/jittor:fix-flaw`，Jittor `81d0bdf2ec023ccf2cf86b42a2c8f99a92c81b0d`，源码 tree `4e86d4d5e2773acd885bff9ce962ff875feb13d0`，包版本 `2.0.0`；TensorCircuit-NG 固定为 `e606e50b3b692315ea67f8c9da0378094570e77c`。插件为 `ccc63f616c6fe1eb1c6225102caa9f85e32883d6`，运行时 backend.py SHA256 为 `86cef49700c6ec88e8ae0bb62c5261a2894e656f70390ebcc1bd5d1736a2b64d`，本轮未修改运行时代码。

已发布 beta 的声明范围见[发布说明](releases/0.1.0b1.md)。skip/xfail 不计为功能通过，局部通过不扩展为全 API、完整 complex128 或所有变换组合支持。

§3.1–3.13 的 CPU/CUDA 结果来自本轮独立探针和定向回归，源码审查及未新增实测的范围分别注明；原生探针在 NumPy 读取前同步并检查真实设备，不将进程正常结束等同数值合同通过。独立复现、逐项结果与来源哈希见[验证报告及附件](results/2026-10-30-fix-flaw-verification/README.md#4-独立复现与证据)，源码路径均相对 Jittor 仓库。

旧核心 `8657475f510f28a3157d1316b8132b905a081037`、tree `aac8abdcf21fb2ee02d769582a3218d980f7d3f0` 的全量验收和旧性能/profile 数值仍只属于旧来源，不能改标为 `81d0bdf2`。§3.14 已补新核心 CUDA 存活图、编译与原生栈诊断；§3.15–3.18 的既有分层 profile 尚未在新核心重做，不以旧倍数或 kernel 计数断言新核心的当前差距。

当前性能推进只聚焦 GPU。请上游优先看 **§3.14 的 MPS 延迟回收与阈值编译长尾**，其次是 §3.15 的 CUDA batched solve，再看 §3.16–3.18。完整诊断、原生复现与 profile 见[CUDA MPS 定位报告](results/2026-10-30-cuda-mps-timeout/README.md)。CPU 性能扫描暂缓，既有正确性合同不变。

## 1. 边界与记录口径

本文只记录阻碍 JittorBackend 对齐 TensorCircuit PyTorchBackend 的未解决核心问题。已解决条目删除，证据留在回归测试、对应提交和实验归档中；当前整体范围见 `development-plan.md`，不在这里保留修复历史。

以下不算核心阻塞：插件缺少薄包装或差分测试、可由现有可微原语正确组合的算法，以及 PyTorchBackend 自身未实现的接口。只有涉及 dtype、计算图、batching rule、kernel、device、allocator 或生命周期，或插件只能通过错误降精度、不可接受的 host round-trip/densify/逐样本循环才能实现时，才升级为核心问题。

推进边界：仅在本地处理范围小、可独立验证的核心修补。涉及存储体系、跨优化器/兼容层/FSDP 状态合同或 checkpoint 迁移的较大修改，只记录复现、原因和验收条件，等待上游修复；不在插件中绕过这些合同。

性能责任边界：当前性能优化需以新基线的数值门禁、实际 dispatch 和分层 profile 为依据；不能继续把旧版本的缺失实现或慢速倍数列为当前缺口。插件包装、批处理选择、已有 capture_step 的内部 AD 整步集成及现有 placement 的插件适配属于插件待办，见 [性能开发的责任划分](performance.md#3-优化顺序与责任划分)。

下文 `558b52a3` 的 profile 仍指旧核心上的已验收插件快照，不自动覆盖当前
CUDA-only 收缩缓存实现 `86cef497`。缓存与 dispatch 适配已完成插件独立回归，
不新增核心缺陷，也不关闭 MPS 长尾或上传/融合/元数据需求。

优先级：P0 为当前 complex64 beta 的正确性阻塞或未闭合验收前置；P1 为其他数值错误及必要能力缺口；P2 为原生性能与扩展合同。同级按 TensorCircuit 工作流影响排序。源码核对与实测证据分开记录，不将旧失败冒充为新基线运行结果。

## 2. 当前未闭合清单

本节是 §3 的优先级索引，条目编号不表示优先级；具体复现、责任边界和关闭条件见相应小节。

| 优先级 | 问题 | 当前证据 |
| --- | --- | --- |
| P1 | 自定义 `jt.Function` 在 execute 内同步保存输入后的二阶断链 | CPU/CUDA 两 dtype × 直接/嵌套保存 × 三类内部同步共 12 项二阶错零；普通 lazy 控制组正确，见 §3.1 |
| P1 | 原生复数 `pow` 的极值稳定性与 complex128 Python 指数精度 | CPU/CUDA 各 6 项有限非零输入数值错误；另有 14 项零底参考约定差异，不混记为同类缺陷，见 §3.2 |
| P1（非 CPU/CUDA 前置） | ACL fused SGD 暂停动量覆盖已有 buffer | 本候选源码仍有覆盖路径，未在 ACL 真机验证，见 §3.4 |
| P2（GPU 性能首要） | MPS 图延迟回收触发阈值切图与编译长尾 | 新核心 CUDA 已证实跨 100,000 live_ops 后每轮执行由 39 升至 2,694；原生 QR/局部 Function 闭包可复现延迟回收，非永久泄漏；修复仍待上游，见 §3.14 |
| P2（性能） | CUDA batched solve 的原生路径扩围 | 本候选原生路径仍只接收二维输入；新核心 batch 求导 p50 为 PyTorch 的 1.65–2.01 倍，见 §3.15 |
| P2（性能） | CUDA ArrayOp 多元素小常量的重复上传与等待 | 旧核心 n12/d4 前向每调用 242 次 HtoD、仅 16 KB；本候选相关迁移路径未变，见 §3.16 |
| P2（性能） | 有界、shape-stable 的 scalar gate/AD 链融合 | 本候选仍保留防止标量累加链编译膨胀的守护；旧 profile 和待复测需求见 §3.18 |
| P2（性能候选） | 高频 shape 元数据的批量 Python 导出 | 插件仍需遍历 NanoVector；旧 profile 及一次性 tuple 导出的待验证收益见 §3.17 |
| P2 | 自定义 backward 抛错后的重试破坏 callback 生命周期 | CPU/CUDA 同一预建 loss 第一次抛用户异常，第二次变为内部 callback.deleter 检查失败，见 §3.13 |
| P2 | 图重放输出的外部 AD 合同 | CPU/CUDA capture/replay 的外部梯度错误为零，内部 AD 控制组正确，见 §3.9 |
| P2 | DLPack 非连续导出、stream 与输入校验边界 | 本候选源码仍限制导出布局和 stream；额外校验风险未逐项注入验证，见 §3.5 |
| P2 | 原生整数零除数与 PyTorch 的异常合同差异 | CPU/CUDA 不崩溃并按 NumPy 返回零，但未抛 PyTorch 式可捕获异常，见 §3.3 |
| P2 | native vmap 的 sparse/custom batching | 相应 batching rule 未实现，自定义 numpy_code 明确拒绝，见 §3.8 |
| P2 | 通用 callback 高阶规则与 legacy eig/pinv 求导 | callback 二阶明确拒绝，legacy eig/pinv backward 仍未实现；不泛化到其他 legacy linalg，见 §3.1 |
| P2 | sparse 矩阵批处理范围 | CSR、coalesce/to_csr 与 spmm 的二维矩阵限制仍存在，见 §3.10 |

## 3. 需要继续处理的问题

### 3.1 Function 内部同步后的高阶 AD 与 callback 边界

优先级：自定义 `jt.Function` 在 execute 内同步保存输入后的二阶断链为 P1；通用 callback 高阶规则和 legacy eig/pinv 求导扩展为 P2。不将它们套用于所有原生 complex 或 legacy linalg 算子。

Owner：`python/jittor/_core/function.py::_rebind_saved_inputs`、`src/core/var_holder.h::_input` 与 tape/grad；另有 `src/ops/composite/{numpy_code_op,code_op}.cc` 和 `python/jittor/linalg/complex.py`。

当前 CPU/CUDA 实测的未闭合边界是 **execute 内部同步**：Cube 保存输入后，在 execute 返回前同步输入、输出或两者，直接属性与嵌套容器两种保存方式均出现二阶断链。每设备 float32/complex64 × 两类保存 × 四类同步策略共 16 项，前向及一阶全部正确；12 项内部同步案例二阶错误为零，4 项普通 lazy 控制组正确。同步输出也会物化它依赖的 taped input；本复现不是 Function 返回后再同步输出。

float32 输入 `[2,-1.5]` 的一阶为 `[12,6.75]`、二阶应为 `[12,-9]`；complex64 输入 `[2+1j,-1.5+0.5j]` 使用共轭 VJP，对一阶梯度实部求导，二阶应为 `[12-6j,-9-3j]`。默认 `missing_grad_error=0` 返回错误零；严格模式下 nested/shared-cycle × 两 dtype 的四项均在第二次求导报 missing differentiable path。

最小复现（新进程、对应 Jittor profile；默认 CPU，CUDA profile 中将 `use_cuda` 改为 1）：

```python
import jittor as jt

use_cuda = 0
jt.flags.use_cuda = use_cuda
jt.flags.missing_grad_error = 0

class Cube(jt.Function):
    def execute(self, x):
        self.saved = {"outer": {"x": x}}
        result = x * x * x
        jt.sync([x, result], device_sync=True, weak_sync=False)
        return result

    def grad(self, g):
        x = self.saved["outer"]["x"]
        return 3 * x * x * g

x = jt.array([2.0, -1.5], dtype="float32").start_grad()
first = jt.grad(Cube.apply(x).sum(), x)
second = jt.grad(first.sum(), x)
jt.sync([first, second], device_sync=True, weak_sync=False)
expected_device = "device" if use_cuda else "cpu"
assert all(str(v.location()) == expected_device for v in (first, second))
print(first.numpy(), second.numpy())
```

当前输出一阶 `[12,6.75]`、二阶 `[0,0]`；二阶应为 `[12,-9]`。仅删除 execute 内的同步则控制组正确；改为直接属性保存也不能修复同步边界。

源码因果：`Function._run_call` 先 tape 输入，再执行 execute，之后 `tape_together` 并调用 `_rebind_saved_inputs`（第 138–168 行）。保存的 taped input 若已 finished，重绑逻辑在第 211–214 行跳过它；tape 输入被停止求导，backward 图失去到调用方输入的联系。不能简单删除该 guard：`VarHolder::_input`（第 814 行起）禁止读取已执行 Var 的输入。修复需保留同步前的输入对应关系、alias 和生命周期，不能要求调用者保持 lazy 才得到正确二阶导数。

通用 callback 与剩余 legacy 边界分别记录：

- `numpy_code`、`jt.code`、multi-grad code 的独立 CPU/CUDA 测试均为前向/一阶正确、重复二阶请求明确拒绝。`numpy_code_op.cc:98` 及 `code_op.cc:117–165` 的 backward 标记和检查防止静默误算，但没有提供下一阶规则；明确拒绝不等于已支持高阶 AD。
- legacy `complex_eig` 和 `complex_pinv` 仍通过 numpy_code 实现，`linalg/complex.py:67,183` 的 backward 直接抛 `NotImplementedError`；这是源码确认的两项求导边界，未新增它们的数值实测，不扩大为所有 legacy linalg 不支持高阶。

插件秩亏 QR/RQ 的显式高阶拒绝不能替代核心支持。验收需覆盖内部同步的输入/输出时机、直接与嵌套保存、共享/别名及循环容器、dtype、batch、真实设备和 gradgrad/HVP、JVP/VJP/vmap 组合；重根/零奇异值等数学不可微边界与实现缺失分开。callback 抛错后的重试另见 §3.13。

### 3.2 原生复数 pow 的数值稳定性与标量精度

优先级：有限非零输入数值错误为 P1；零底与 PyTorch 的约定差异另作 P2 合同选择，不混记为同类数值缺陷。

Owner：`src/type/complex_compute.h` 的复数 log/除法，及 `src/bindings/pyjt/py_array_op.cc`、`src/ops/binary_op.cc` 的 Python 标量精度与类型提升。

CPU/CUDA 各 58 项扩围均完成且无框架异常；对同设备 PyTorch 为 38 项对齐、20 项差异，对 NumPy 仅前向为 52 项对齐、6 项差异。有限非零输入的六项问题是：

- 极值稳定性四项：`z=s+si`，complex64 的 `s=1e20/1e-30`、complex128 的 `s=1e200/1e-200`。`z**0.5` 产生 NaN，`z**-1` 产生错误零或 Inf，而参考值均可表示。`complex_compute.h:35–37,51–52,119–121,133–134` 的复数 log/除法直接使用实虚部平方和，中间溢出或下溢，不是输出 dtype 无法表示结果。
- complex128 Python 标量指数两项：指数 `1.2345678901234567` 或 `1.2345678901234567+0.345678901234567j` 的 CPU 前向最大绝对误差约为 `1.85e-8/1.10e-8`，同值显式 complex128 张量指数控制通过。`py_array_op.cc:93–122` 先按 float32/complex64 暂存 Python 指数，`binary_op.cc:487` 的 widening 仅补救 float64，未覆盖 complex128。CPU 与“先将指数分量舍入 float32，再以 NumPy complex128 求幂”的最大差为 `0/1.01e-16`，支持该精度链路判断。

另外 14 项差异仅涉及零底：四项张量指数 1 的底数梯度，Jittor 给出固定指数 identity 的正确解析导数，而 PyTorch 给出 NaN；不应为了机械匹配而破坏正确导数。另十项为张量指数 `0^0`（Jittor/NumPy 为 1，PyTorch 为 NaN）及 `0^-1` 的 NaN/Inf 掩码约定差异，需要上游明确兼容策略。

独立复现与完整数值见[报告 §2.3](results/2026-10-30-fix-flaw-verification/README.md#23-pow-的数值错误与参考约定分开记录)及 `pow_edges.py`；使用 `--filter magnitude/` 或 `--filter precision/` 可单独运行有限非零输入边界。每种指数表示方式独立比较，不用 Python scalar 的结果冒充 tensor exponent；极值组绝对容差为零，并独立比较 NaN/Inf 掩码，不把错误零判为小数值通过。

验收需在 CPU/CUDA、complex64/128 保持可表示极值结果，避免中间溢出/下溢及 Python 指数先降精度；同时回归整数/非整数/复数指数、广播、branch cut、底数/指数两路梯度与非零二阶。零底约定应单独声明；插件组合实现或显式构造高精度张量指数不等于原生入口已经满足精度合同。

### 3.3 原生整数零除数

优先级：P2；剩余问题是与 PyTorch 的异常合同差异，不是当前 CPU/CUDA 的原生崩溃。Owner：`src/ops/binary_op.cc` 及 `src/type/floor_divide_compute.h`。

当前 CPU/CUDA 实测显式 int64 `x=[7,9]`、`y=[0,2]`：`jt.fmod` 和 `jt.mod` 返回 `[0,1]`，`jt.floor_divide` 返回 `[0,4]`，每种设备的三个独立子进程均正常结束。这与核心采用的 NumPy 零除返回值一致，但不符合 PyTorch 对整数零除抛可捕获 `RuntimeError: ZeroDivisionError` 的合同。`floor_divide_compute.h` 已显式防护零除，不能继续描述为 SIGFPE。

插件对普通整数除数保留同步零值检查和 `RuntimeError("ZeroDivisionError")`；这是异常语义适配及一次标量同步的代价，也不自动覆盖 native vmap 的所有整数路径。若需要原生 PyTorch 式异常，应由上游明确选择并实现合同；验收分别覆盖 CPU/CUDA、三种操作和 native vmap，不以 NumPy 返回值正确代替异常合同通过。

### 3.4 ACL fused SGD 的动量暂停/恢复

优先级：P1；ACL 数值语义问题，不是当前 CPU/CUDA beta 的前置。

Owner：`python/jittor/optim/algorithms/sgd.py`、`backends/acl/kernels/ops/fused_sgd_op.py` 与 `backends/acl/kernels/native/fused_sgd_op_acl.cc`。

本候选相关文件与旧基线相比未变；以下为源码审查，**未在真实 ACL 设备实测**：`sgd.py:341` 在无动量时仍按 `step=1` 调用 fused 并保留原初始化标记；ACL runner 的 `fused_sgd_op_acl.cc:57–65,92–93` 未按 `momentum==0` 跳过 velocity 写入，仍清零后写入当前梯度。恢复非零动量后使用了暂停期间覆盖的 buffer，不符合 PyTorch 保留既有 buffer 的语义。

最小待运行输入：`p=1, lr=0.1, dampening=0.2, weight_decay=0, nesterov=False`，依次令 `(momentum, grad)=(0.8,2),(0,3),(0.8,4)`。正确 buffer 约为 `[2,2,4.8]`、参数约为 `[0.8,0.5,0.02]`；当前 ACL 源码推导 buffer 约为 `[2,3,5.6]`、最终参数约为 `-0.06`。这些不是本机实测输出。

验收需真实 ACL fused 开/关与隔离进程真实 PyTorch 对齐，逐步检查参数及 buffer，覆盖暂停/恢复、first-touch、Nesterov 和状态恢复；CPU/CUDA 结果不能外推。由上游 ACL 维护者处理，本轮不做未验证的跨后端状态修改。

### 3.5 DLPack 的非连续导出、stream 与消费边界

优先级：P2。

Owner：`python/jittor/_core/var.py::from_dlpack`、`src/bindings/pyjt/dlpack.cc`、`src/core/` 存储布局及 foreign allocator。

本轮复核了候选源码，相关导入/导出实现未变；未新增布局/stream 扩围或非法 capsule 注入实测。

- 非连续导出尚未实现：原生与插件入口均要求连续布局，非连续输入明确拒绝并提示先 `.contiguous()`，包含原生 `copy=True`。正确拒绝不等于支持 stride 导出或 strided copy；`fill_dl_tensor` 仍输出 `strides=nullptr`。
- 非连续导入是 flat-span 加设备内 gather，并在返回前同步，不能称共享原生 view。导出不使用消费者 stream，导入仅保守同步设备，尚无细粒度 stream-event 合同。
- 当前源码保留 metadata/span 校验与 ownership 清理，不能描述为完全没有校验。Python 整数转换异常、shape/stride/span 溢出以及 capsule 改名/构造失败的清理边界尚未逐项注入非法 capsule 验证，不作为已确认的新崩溃或泄漏结论。需以独立子进程复现决定是否追加具体缺陷。

后续存储/布局支持交上游。插件保留同步后的布局检查和 native vmap 导出拒绝，不静默复制。验收包括正/负/零 stride、offset、真实设备、`copy=False` 别名或明确拒绝、`copy=True` 独立存储、跨 stream 和多 GPU；不能由连续单设备回归外推完整互操作合同。

### 3.8 native vmap 的 sparse/custom batching

优先级：P2。

Owner：`python/jittor/vmap.py` 与对应 sparse/custom op。

本候选 `vmap.py` 与旧基线相比未变，SparseVar 尚无相应 batching rule；`vmap.py:1373–1386` 对包含 BatchedVar 的自定义 `numpy_code` 明确抛 `NotImplementedError`。通用回调需要显式声明批处理规则，不能仅凭原算子接受前导 batch 推定兼容；此处为源码边界，不扩展为本轮完整 sparse/custom vmap 实测。

验收覆盖非默认批轴、nested、输出 pytree、shared/alias 和梯度。插件默认 pytree-aware loop 与显式 native 路径必须区分；未支持路径稳定 fail-fast，不在执行失败后重跑可能有副作用的函数。

### 3.9 图重放输出的外部 AD 合同

优先级：P2；不阻塞 eager correctness。

Owner：`python/jittor/_runtime/step_capture.py::_results`、`src/core/var_holder.cc::copy_into`。

核心已有 `jt.capture_step`，缺口是返回值的外部 AD，而不是缺少图缓存入口。当前 CPU/CUDA 实测 `f(x)=sum(x*x)`、`step=jt.capture_step(f, record=False)`，依次传入新的 float32 `[2]`、`[3]`、`[4]`：value 为 `4/9/16`，但 `jt.grad(step(x), x)` 为 `4/0/0`，应为 `4/6/8`；后两次出现 missing-gradient 警告。stats 确认为一次 eager、一次 captured、一次 replayed，`refused=None`。将 value 和 grad 都放入捕获函数内部的控制组结果正确。

原因：`StepCapture._results`（第 735 行起）为返回值分配 buffer，再通过 `copy_into`（`var_holder.cc:483` 起）的原始 storage copy 写入，没有建立返回值到新输入的外部 AD 边。本候选 replay 写入前对外部 forward 读取者的保护不改变这条返回链路，不能据此认定外部 AD 合同已闭合。整步 replay 不能直接替代可组合的 differentiable function。两种设备的简单标量控制组均复现该边界；复杂 pytree 及高阶组合尚未扩围，不由本例外推。

插件保留 identity `jit` 和显式 `jit_compile=True` 拒绝。已有 step capture 可用于内部完成 value-and-grad 的确定性整步实验，但需逐次检查新输入、stats/refused、shape/dtype 重捕获和真实设备。上游若支持外部 VJP/JVP/高阶链，应正确保留链路或明确拒绝，而不是返回错误零。随机流与 RNG 状态另需独立验收，不能由此确定性控制组推定。

### 3.10 sparse 矩阵批处理范围

优先级：P2；由实际 Hamiltonian/稀疏模拟 workload 决定扩展顺序。

Owner：`python/jittor/sparse/{coo,csr}.py`。

本候选相关 sparse 文件与旧基线相比未变，未新增完整 sparse 实测。源码 `csr.py:92`、`coo.py:137/148/176` 中，SparseCSR、spmm、COO coalesce/to_csr 仍限制二维矩阵；不要扩大为 COO 不能存储高维坐标或 to_dense 不支持高维。动态 nnz 与不同 batch 稀疏结构需要明确表示合同，不能用逐样本 Python loop 冒充原生批处理。

验收包括重复索引、zero-nnz、空行、非方阵、大 shape 不 densify、values/RHS 梯度、dtype/device 保持，以及 batched sparse 的明确 layout 合同。

### 3.13 自定义 backward 异常后的重试

优先级：P2；异常路径的 callback 生命周期问题，独立于 §3.1 的 execute 内部同步高阶 AD。

Owner：`src/ops/composite/tape_op.cc::Tapes::grads`。

当前 CPU/CUDA 独立原生复现：自定义 Function 的 `execute(x)` 返回 `x*x`，`grad` 主动抛 `RuntimeError("deliberately rejected derivative")`；预建同一个 loss，再连续两次调用 `jt.grad(loss,x)`。第一次保留用户异常，第二次变为 `JittorError: tape_op.cc:65: [check failed: callback.deleter]`。两种设备均先同步并检查真实驻留；独立复现见[AD 扩围探针](results/2026-10-30-fix-flaw-verification/ad_edges.py) 的 `--probe-callback-retry`，原始异常和来源见[验证汇总](results/2026-10-30-fix-flaw-verification/verification-summary.json)。

最小复现（默认 CPU；CUDA profile 中将 `use_cuda` 改为 1）：

```python
import jittor as jt

use_cuda = 0
jt.flags.use_cuda = use_cuda

class Reject(jt.Function):
    def execute(self, x):
        return x * x

    def grad(self, g):
        raise RuntimeError("deliberately rejected derivative")

x = jt.array([2.0], dtype="float32")
x.sync(device_sync=True, weak_sync=False)
assert str(x.location()) == ("device" if use_cuda else "cpu")
loss = Reject.apply(x).sum()
for attempt in range(2):
    try:
        jt.grad(loss, x)
    except Exception as error:
        print(attempt, type(error).__name__, str(error))
```

首次异常消息包含 `deliberately rejected derivative`；第二次变为
`tape_op.cc:65: [check failed: callback.deleter]`，而不是再次保持用户异常。

原因：`Tapes::grads` 第 64–75 行捕获 callback 异常后调用 deleter 并置为 nullptr；同一 tape 重试先检查非空，因而不再得到原始异常。插件秩亏 QR/RQ 保留 first-order-only 的显式高阶拒绝；这不能代替通用 Function 的回调异常生命周期修复。

验收应在同一预建 loss 上重复捕获自定义 backward 异常，保持明确稳定的异常合同，不能转为内部检查失败；同时覆盖 CPU/CUDA、保留图与相关对象释放，验证正常 backward 不回归。涉及通用 tape 生命周期，不在插件中重写其内存管理。

### 3.14 重复 MPS value-and-grad 的长尾与存活图定位

优先级：P2，当前 GPU 性能线首要阻塞；不是已复现的数值错误，超时不计数值通过。
责任主要在核心 linalg Function/图生命周期与执行器阈值，插件保留完整数学与 AD 合同。

`81d0bdf2` 核心、`86cef497` 插件的 CUDA n4/d2、无截断 MPS 正式抽测中，
首轮 worker 900 s 超时；第二轮 p50 为 58.208 ms，却有 234.790 s 的单次长尾，
均值 6.815 s，远高于 PyTorch 的 100.622 ms。原始结果见[候选验证 §3](results/2026-10-30-fix-flaw-verification/README.md#3-代表性性能抽测)。

后续同源码、同输入的 GPU 诊断已确认直接触发机制：

- 第 33 次调用（正式样本 29）live_ops 从 97,112 跨到 100,607；每调用执行器次数
  从 39 升至 394，随后达到 2,694。`src/core/executor.cc:194–208` 在存活算子
  达到 100000 后强制 `run_sync`，改变切图与融合形态。
- 慢段的原生栈是 `submit_pending → run_sync → parallel_compile_all_ops`；
  编译线程在 `cache_compile/system_popen` 等外部编译器，日志确认新的融合 kernel
  编译。本轮捕获慢段主要发生于 QR backward 内算子创建触发的编译等待，而非最后
  GPU 同步；不能据此还原历史 234.790 秒慢样本及 900 秒超时的全部组成。
  具体诊断耗时受 cProfile/GDB 扰动，不作为新速度比。
- `auto_flush_ops=0` 仍在同一位置触发：这不是普通 128-op auto-flush 的问题。
- 每步完整 GC 的 74/114-call 对照可避开阈值，但后段仍滞留约 8 万个算子；
  114-call 计时段平均 GC 本身花费 53.82 ms，不是可无成本加入插件的优化。
- MPS 停止构图后，连续完整 GC 到第 64 轮 live_ops 才归零。这证明是严重的
  **分层延迟回收**，不能写成无法回收的永久泄漏。

原生最小复现进一步收敛到 linalg 局部 Function 类的输入闭包：
`python/jittor/linalg/decompositions.py:470–539` 每次新建 `_QR`，`grad` 捕获输入
`x`，backward 中再次调用 `qr(x)`，再由 `_helpers.py:352–372` 重连高阶路径。
不含插件/TC 的 16 步 QR 实验，自动 GC 关闭时 live_ops 增至 1,076，
第一次完整 GC 后仍 64、第二次归零；捕获输入 Var 的 `_QR` 类也由 34 降至 32 再归零。
`retain_graph=False` 仍需两轮 GC。15 个原生控制中，模块级保存输入等 Function
没有累积，只有每次新建且捕获 Var 的局部类产生可回收的残留。
这是核心可独立复现的结构，不将所有 Function 泛化为同一问题；尚未做类定义重构
A/B，也未证明 MPS 的每个残留节点都来自 QR。

建议上游优先评估模块级/只缓存元数据的 linalg Function 类及 per-call 输入保存，
并一并审查 callback/native 图对旧输入的持有与释放；为执行阈值暴露原因和编译计数。
不要通过提高 100000 阈值、强制每轮 GC、关闭高阶 AD 或删掉长尾样本来宣称解决。
涉及生命周期和 AD 合同的修改留给上游，本轮没有核心补丁。

四组 MPS 诊断完整值/梯度、dense 一致性及实际设备通过，对原 Torch oracle 的
能量/梯度最大误差为 `3.34e-6/1.32e-5`。完整计数、profile、原生栈、编译日志和
独立脚本见[CUDA MPS 定位报告](results/2026-10-30-cuda-mps-timeout/README.md)。
原 900 s worker 缺少逐轮事件，不能回溯到具体调用，也不能把其全部时间归于本次
采到的编译栈；旧超时继续保留，温缓存成功不等于冷启动问题已关闭。

关闭条件：默认路径长循环越过原触发位置，保持完整数值、高阶/alias/设备合同，
证明旧图及时释放及执行批次数稳定，复验冷热缓存，报告全部样本、均值与尾延迟。
当前优先 CUDA，修复共享生命周期后仍须补 CPU 正确性回归；旧 profile 仅留在
[历史归档](results/2026-10-28-plugin-optimization/README.md)，不再作为当前原因描述。

### 3.15 CUDA batched solve 的原生支持与性能

优先级：P2；当前功能及一阶两路梯度正确，是原生覆盖与性能需求。
现有二维 cuSOLVER 实现已经存在，不应笼统写成“CUDA solve 未实现”。

本轮新核心 `81d0bdf2`、插件 `86cef497` 的 complex64、A=(4,32,32)、
B=(4,32,4) value-and-grad 两轮均通过完整值和 A/B 两路梯度门禁。
Jittor p50 为 `1.816/1.940 ms`，对应 PyTorch 为 `1.102/0.966 ms`，
比值 `1.647/2.009`；p90 比值为 `1.739/2.068`。同设备、数值线程 1、
warmup 3/repeat 30，第二轮反转框架顺序；这不是新旧核心 A/B。
本轮未重测该形状的纯前向，也未重做分层 trace，不能把旧前向倍数或具体
callback/kernel 占比改标为新核心结果。逐次样本和完整来源见
[本轮报告](results/2026-10-30-fix-flaw-verification/README.md#3-代表性性能抽测)。

下表正式对比属于旧核心 `8657475f`、上一轮插件 `f5bf852b…` 会话；solve 路径未被 QR 撤回修改，不代表新核心的当前时延。
在同一 NVIDIA L20Z、complex64、A=(4,32,32)、B=(4,32,4)、
数值线程 1、相同物理设备与输入、warmup 3/repeat 30 的两轮正式测试中：

| 接口 | Jittor p50 | PyTorch p50 | 同轮 Jittor/PyTorch |
| --- | ---: | ---: | ---: |
| solve 推理前向 | 0.4608–0.4932 ms | 0.1210–0.1212 ms | 3.802–4.077 |
| solve value-and-grad | 1.8597–1.8864 ms | 0.9455–0.9565 ms | 1.967–1.972 |

完整输出和 A/B 两路梯度通过原 `rtol=2e-4, atol=2e-5`，不是仅检查梯度范数。
这里比较公开接口含构图、AD 和同步的调用时延，不是裸 kernel 时间。

源码调用链明确：插件 `JittorBackend.solve` 直接调用 `jt.linalg.solve`；
`python/jittor/linalg/solving.py:335–357` 统一 RHS 与广播形状，
`:388–392` 经 `select_kernel("linalg_solve", ...)` 选原生实现，否则 `numpy_code`。
`python/jittor/linalg/_helpers.py:278–279,308–309` 的 CUDA 原生支持条件
要求 A/B 均二维；`backends/cuda/kernels/cusolver/cusolver_solve_op.cc:24,38`
也明确要求单个二维矩阵。因此上述三维 batch 在当前注册规则下进入回调；
`solving.py:367–372` 的二维 `_cuda_gesv` 特例同样不适用，CUDA 回调使用
CuPy `linalg.solve`，并保留 `cupyx.errstate(linalg="raise")`。
这不是回退到 CPU，亦不是缺少复数计算能力。

旧核心 `8657475f`、插件快照 `558b52a3` 的同形状独立 profile 已验证上述回调路径，完整数组与
原 PyTorch oracle 一致。10 次前向的 Python profile 中，callback 累计
4.602 ms，CuPy `batched_gesv` 累计 3.697 ms，其中 info 检查 1.323 ms；
这些 inclusive 时间彼此嵌套，不能相加。原生 trace 的 10 次调用均为
`numpy_code`，插桩 wall 7.361 ms、callback/operator launch 5.994 ms，
GPU kernel 120 个、合计 0.737 ms，每调用还有一次 1-byte DtoH 状态读取。
这支持优先检查回调/库调用/状态同步，而不是在插件包装内手写优化。

CuPy Driver API 有 80 条 activity、合计约 0.123 ms 未取得外部 correlation；
不能将 profiler 的未归因事件解释为不属于 callback。核心 `device_wait` 也
不包含所有 CuPy 内部等待。上述插桩窗口不替代未插桩耗时，也不证明整个
3.8–4.1 倍差距都由一个 kernel 或状态读取造成。

Backward `solving.py:395–399` 还包含 adjoint solve、经 `_reconnect` 保留高阶联系的
forward solve 与 matmul。该旧基线 10 次 AD trace 实际记录 30 次 `numpy_code` solve、
460 个 kernel、30 次 info DtoH；完整值及 A/B 两路梯度通过原门禁。
Python profile 还定位到自定义 Function 图封装，但其插桩 self 时间不能直接作为
普通运行占比。不能仅为减少第三次 solve 而删除高阶联系。
请上游评估原生 batched solve（含 broadcast、vector/matrix RHS、复数、一阶两路及高阶 AD、
奇异输入异常）的扩围及状态读取整合，分别量化 callback/dispatch、复制/布局、库调用、
同步和 AD 成本；不能简单关闭 CuPy 的 linalg 错误检查。
不以删除高阶合同、改变异常行为或插件手写逐 batch 循环作为默认优化。
关闭条件应同时包含这些合同回归和相同协议的多轮性能复测。

### 3.16 CUDA ArrayOp 小常量的重复上传

优先级：P2；性能需求，不是数值或设备正确性阻塞。核心仍有 scalar 内联和常量化，
不能写成“缺少 scalar constant folding”。这里涉及多元素数组。

在旧核心 `8657475f`、插件 `558b52a3`、CUDA complex64 n12/d4 TFIM 推理前向的
10 次 fresh-call 原生 trace 中，CUPTI 记录每次 242 个 HtoD，共 16,000 bytes：
12×16 B、142×32 B、88×128 B。对应初态和重复 gate/Pauli 常量创建；
不是大张量传输带宽不足。插桩窗口中的等待不能直接当作未插桩的耗时占比。

另有两轮反转顺序的 8 组 CUPTI-only 控制，未启用 step trace：
`OMP_PROC_BIND=close` 时实际 affinity `[40]`、无 async handover；
`false` 加默认 async 时为 `[40..47]`，每调用实测完成 3 个 async batch。
八组均保留每调用 1,473 个 kernel、242 次 HtoD/16 KB 和 23 次 memset，
完整能量差分通过。因此这些细碎事件不是仅由原生 profiler 排除异步执行造成。
关闭 async 的普通 p50 略低，但 p90 未一致改善，不据此修改默认策略。
该控制没有 inline executor batch/flush reason 计数，不能进一步断言切图的具体原因。

源码链为 `src/core/exec_runner.cc:1094` → `src/mem/allocator.cc:552`
的 `migrate_to_gpu` → 默认 `ordered=false` 的 `backend_copy` →
`backends/cuda/runtime/driver.cc` 的 `cudaMemcpy`。同文件已经有
`ordered=true` 小 pinned HtoD 的 bounce/`cudaMemcpyAsync` 路径，
但该 ArrayOp 迁移没有请求它。这是可定位的优化候选，尚未实测改变该路径的收益。

请上游评估多元素小常量的安全 stream-ordered 上传或显式常量复用机制，
保持 host buffer 生命周期、别名、跨设备、capture/replay 以及错误传播合同。
不能只把阻塞复制改成异步后立即释放输入，也不在插件 `convert_to_tensor`
中按 NumPy 对象 identity 缓存：后者会破坏输入快照、mutation、dtype/device 语义。
TensorCircuit 对自身已知常量的显式复用是另一个调用方优化方向，不属于核心缺失算子。

控制组逐样本与来源见[2026-10-28 分层报告](results/2026-10-28-plugin-optimization/README.md)。
验收需包含同输入完整能量/梯度、实际设备、可变 host 输入及长循环生命周期测试，
并在无插桩的 CPU/CUDA fresh-call 计时中确认收益；CUPTI 只用于解释上传、
kernel 与等待变化，不作为未插桩性能比。小规模前向的改善不能外推大线路或 AD。

### 3.17 高频 shape 元数据的批量导出

优先级：P2，性能接口候选，不是 shape 数值或 lazy 合同错误，也尚无核心补丁收益。

旧核心 `8657475f`、插件 `558b52a3` 的 CPU n12/d4 前向 Python profile 中，10 次调用产生
81,290 次 `shape_tuple`，该 frame 的 exclusive self 为 112.65 ms。
这是插桩结果，不是普通运行中可直接消除的耗时：同一窗口的 TensorNetwork
图复制/边维护也有大量调用，不能把整个构图成本归为这个接口。
插件已经使用 `tuple(tensor.shape)`，省去了逐轴 Python `int()` 和生成器；
两轮端到端 A/B 的已有收益不能冒充下述核心接口的收益。

当前源码 `src/core/var_holder.h:467` 返回 NanoVector；
`src/bindings/pyjt/py_converter.h:431` 每次包装成新的 PyjtNanoVector，
`src/type/nano_vector.h:143,252` 提供 `__len__`/`__getitem__`。
该类型没有一次性 tuple 导出入口，构造 Python tuple 仍需经过序列逐项访问。
已核对旧基线缓存生成的 `gen/pyjt_nano_vector.cc`：没有专用 iterator，`sq_item`
逐项进入 `GraphEntryScope` 并构造 Python int；对应生成逻辑位于
`python/jittor/build/pyjt_compiler.py:897,982`。这说明存在重复绑定入口，
不等于已经证明 mutex 等待是主要成本。C++ `to_vector()` 和内部 hash 的 tuple
构造也没有作为公开的批量 shape 导出入口暴露。
建议评估 Var 的不可变 shape 快照批量导出，或等价的低开销 metadata 绑定，
保留现有 `shape` 类型和行为；已有通用 tuple converter 不等于 Var 已暴露此入口。

不要在插件按 Var identity 缓存 shape：`assign` 等操作可以改变同一对象的形状。
新接口需无数据 fetch、无设备同步，覆盖 scalar、零维度、高 rank/spilled shape、
reshape/transpose、assign 后新旧快照及 CPU/CUDA；native vmap 的逻辑 shape
不能错用底层物理 batch shape。先测独立绑定开销，再按相同输入、完整数值和
设备门禁做未插桩线路 A/B，确认收益后才适配插件。TensorNetwork 减少重复元数据
查询与图结构复制是调用方的另一条优化路径，不属于缺少核心算子。

### 3.18 有界 scalar gate 与 AD 链融合

优先级：P2，性能策略需求，不是原生复数算子缺失，也不是“尚未使用 fusion”。

旧核心 `8657475f`、插件快照 `558b52a3`、CUDA n12/d4 的 10 次 value-and-grad 原生 trace 记录
42,130 个 kernel，且每次调用只有一个 executor batch。仅输入明确为
`complex64[]` 的独立 scalar op 就有 divide 2,800、sin/cos 各 1,840、
conj 3,720 次；不能把这些全部归因于前向的多 batch auto-flush。
完整值/梯度通过同输入 PyTorch 门禁，计数属于插桩观察，不是收益预测。

源码 `src/core/fuser.cc:147–156` 的 `edge_fusable` 对 `num<=1` 的
producer→非 broadcast consumer 拒绝融合，例外是 Python number 常量进入
scalar consumer；`_force_fuse` 判断在此守护之后。注释明确要避免
`x += a[i]` 这类 scalar 累加链按链长生成不同 kernel。因此动态 gate 参数的
cast/divide/trig 与部分 scalar AD 链会保留独立 kernel；不是简单遗漏一个开关。
其他 transpose、矩阵 conj 或整个 AD 成本不能由这个条件一并解释。

请上游评估有长度/形状边界的短 scalar 链融合或稳定可复用的等价表示，
保留防止 JIT key、编译数量与缓存随 Python 循环长度膨胀的保护。
不直接删掉 scalar 守护或全局强制融合，也不在插件硬编码特定线路的 CUDA kernel。
验收应覆盖 CPU/CUDA、complex64/128、参数值变化、不同 qubit/depth、alias、
一阶/二阶及 native batching，并同时记录完整数值、kernel/编译数量、缓存增长、
first-call 与未插桩稳态/长尾。

同一旧核心及插件快照的 CUDA n6/d3/b16 loop/native 对照中，10 次完整求导的 kernel 数为
242,740/8,180，算子数为 306,600/18,150；native trace 已观察到
`complex64[16]` 的 sin/cos/conj/multiply 融合链。函数体调用也从 160 次
降至 10 次，且涉及 batched BLAS，所以不能将全部差异只归于 scalar 守护。
完整输出/梯度门禁通过，但 profile 计数不是新的跨框架性能比，默认 loop 不变。

## 4. 反馈与关闭条件

按 §2 优先级清单推进。每个 issue 或关闭结论记录精确 commit 与未提交改动、真实 CPU/CUDA profile/硬件、独立最小复现、实际输出/traceback、参考值/容差、对应 owner，以及验收范围和未覆盖项。

本地补丁、上游报告、源码中有实现、strict xfail、环境 skip 都不等于验收通过。确认关闭后从本文删除问题，将证据留在对应提交、回归测试和实验归档；不得通过 silent dtype downgrade、CPU fallback、device no-op 或全局 shape 归一化掩盖核心问题。

尚未覆盖且没有确认缺陷的测试扩围列在 `development-plan.md`，不作为本清单中的已知核心问题。
