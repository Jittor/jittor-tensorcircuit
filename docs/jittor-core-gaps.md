# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

状态：本文仅记录未解决的核心边界；新基线的完整验收状态见 [当前验收](development-plan.md#当前验收)，不沿用旧版本的通过结论。

更新日期：2026-10-28。

基线：Jittor `8657475f510f28a3157d1316b8132b905a081037`，源码 tree `aac8abdcf21fb2ee02d769582a3218d980f7d3f0`，包版本 `2.0.0`；TensorCircuit-NG 固定为 `e606e50b`。以下 CPU/CUDA 实测和源码审查均针对该核心；仅源码支持或风险与已实测结果分别注明，不用旧分支结果代替。

已发布 beta 的声明范围见[发布说明](releases/0.1.0b1.md)。skip/xfail 不计为功能通过，局部通过不扩展为全 API、完整 complex128 或所有变换组合支持。

当前独立原生探针为共同父目录 `jittor-lab/_state/tensorcircuit-p3-20261027/native_gap_probe.py`，逐项结果和运行快照为同目录 `native-{cpu,cuda}-initial.jsonl`、`.done.json`；CPU/CUDA 各 57 个 case 均已完成独立进程隔离，无崩溃或超时，并在 NumPy 读取前检查真实设备；复数 pow 在物化编译阶段、kernel 执行前报 JIT 不支持异常，不计为设备执行通过。原生探针未导入插件或 PyTorch，逐项核心来源固定；外层 wrapper 因额外比较到运行中变化的插件哈希而退出 2，核心 HEAD/tree 未变、内层探针正常完成。不能将外层非零混写为核心漂移，也不能将 case 退出 0 写成数值合同通过。下文的最小复现无需这些本地归档即可运行，源码路径均相对 Jittor 仓库。

## 1. 边界与记录口径

本文只记录阻碍 JittorBackend 对齐 TensorCircuit PyTorchBackend 的未解决核心问题。已解决条目删除，证据留在回归测试、对应提交和实验归档中；当前整体范围见 `development-plan.md`，不在这里保留修复历史。

以下不算核心阻塞：插件缺少薄包装或差分测试、可由现有可微原语正确组合的算法，以及 PyTorchBackend 自身未实现的接口。只有涉及 dtype、计算图、batching rule、kernel、device、allocator 或生命周期，或插件只能通过错误降精度、不可接受的 host round-trip/densify/逐样本循环才能实现时，才升级为核心问题。

推进边界：仅在本地处理范围小、可独立验证的核心修补。涉及存储体系、跨优化器/兼容层/FSDP 状态合同或 checkpoint 迁移的较大修改，只记录复现、原因和验收条件，等待上游修复；不在插件中绕过这些合同。

性能责任边界：当前性能优化需以新基线的数值门禁、实际 dispatch 和分层 profile 为依据；不能继续把旧版本的缺失实现或慢速倍数列为当前缺口。插件包装、批处理选择、已有 capture_step 的内部 AD 整步集成及现有 placement 的插件适配属于插件待办，见 [性能开发的责任划分](performance.md#3-优化顺序与责任划分)。

下文 `558b52a3` 的 profile 仍指该已验收插件快照，不自动覆盖当前 CUDA-only
收缩缓存实现 `86cef497`。缓存与 dispatch 适配已完成插件独立回归，不新增
核心缺陷，也不关闭现有 transpose AD、MPS 长尾或上传/融合/元数据需求。

优先级：P0 为当前 complex64 beta 的正确性阻塞或未闭合验收前置；P1 为其他数值错误及必要能力缺口；P2 为原生性能与扩展合同。同级按 TensorCircuit 工作流影响排序。源码核对与实测证据分开记录，不将旧失败冒充为新基线运行结果。

## 2. 当前未闭合清单

| 优先级 | 问题 | 当前证据 |
| --- | --- | --- |
| P1 | GEMM 绕过 transpose 中间节点的梯度 | CPU/CUDA 每种设备四 dtype、左右/双侧转置共 12 项均丢失 operand 梯度，base/前向正确，见 §3.12 |
| P1 | 自定义 `jt.Function` 保存输入容器的二阶导断开 | CPU/CUDA 的 dict 及嵌套 tuple/list/dict 二阶均错误为零；只记录尚未闭合的容器边界，见 §3.1 |
| P1 | 原生复数 `pow` 缺少 kernel | CPU/CUDA complex64/complex128 的整数、非整数、复数标量指数均报缺 kernel，见 §3.2 |
| P1（非 CPU/CUDA 前置） | ACL fused SGD 暂停动量覆盖已有 buffer | 当前源码仍有覆盖路径，未在 ACL 真机验证，见 §3.4 |
| P2（性能，联合定位） | MPS 重复求导的极长尾与存活图增长 | CPU/CUDA 数值通过，但重复调用出现秒至数百秒停顿；根因未定，见 §3.14 |
| P2（性能） | CUDA batched solve 的原生路径扩围 | 当前原生路径只接收二维输入；所测 batch 前向及求导慢于 PyTorch，见 §3.15 |
| P2（性能） | CUDA ArrayOp 多元素小常量的重复上传与等待 | n12/d4 前向每调用 242 次 HtoD、仅 16 KB；现有 ordered 小上传优化未用于该迁移路径，见 §3.16 |
| P2（性能） | 有界、shape-stable 的 scalar gate/AD 链融合 | 当前防止标量累加链编译膨胀的守护也阻断短标量链融合；不能直接删除守护，见 §3.18 |
| P2（性能候选） | 高频 shape 元数据的批量 Python 导出 | 插件已删除重复 `int()`/生成器，但仍需遍历 NanoVector；一次性 tuple 导出的收益待实测，见 §3.17 |
| P2 | 自定义 backward 抛错后的重试破坏 callback 生命周期 | CPU/CUDA 同一预建 loss 第一次抛用户异常，第二次变为内部 callback.deleter 检查失败，见 §3.13 |
| P2 | 图重放输出的外部 AD 合同 | CPU/CUDA capture/replay 的外部梯度错误为零，内部 AD 控制组正确，见 §3.9 |
| P2 | DLPack 非连续导出、stream 与输入校验边界 | 当前源码仍限制导出布局和 stream；额外校验风险未逐项注入验证，见 §3.5 |
| P2 | 原生整数零除数与 PyTorch 的异常合同差异 | CPU/CUDA 不崩溃并按 NumPy 返回零，但未抛 PyTorch 式可捕获异常，见 §3.3 |
| P2 | native vmap 的 sparse/custom batching | 相应 batching rule 未实现，自定义 numpy_code 明确拒绝，见 §3.8 |
| P2 | 通用 callback 与 legacy ComplexNumber 高阶 AD | 当前源码未给通用 backward 回调自动注册下一阶规则，不能外推所有 native complex 算子，见 §3.1 |
| P2 | sparse 矩阵批处理范围 | CSR、coalesce/to_csr 与 spmm 的二维矩阵限制仍存在，见 §3.10 |

## 3. 需要继续处理的问题

### 3.1 自定义 Function、通用 callback 与 legacy 高阶 AD

优先级：自定义 `jt.Function` 的保存输入容器二阶断链为 P1；通用 callback/legacy 扩展为 P2。不将它们套用于所有原生 complex 算子。

Owner：`python/jittor/_core/function.py::_rebind_saved_inputs` 与 tape/grad；另有 `src/ops/composite/{numpy_code_op,code_op}.cc` 和 `python/jittor/linalg/complex.py`。

当前 CPU/CUDA 实测的未闭合边界：仅通过 dict、nested tuple、nested list、nested dict 或混合嵌套容器保存输入的 Cube，其前向和一阶正确，二阶错误为零并发出 missing-gradient 警告。float32 输入 `[2,-1.5]` 的一阶为 `[12,6.75]`，二阶应为 `[12,-9]`；complex64 输入 `[2+1j,-1.5+0.5j]` 使用共轭 VJP，对一阶梯度实部求导，二阶应为 `[12-6j,-9-3j]`，实际均为零。每种设备的两 dtype × 五类容器共 10 项失败。

最小复现（新进程、对应 Jittor profile；默认 CPU，CUDA profile 中将 `use_cuda` 改为 1）：

```python
import jittor as jt

use_cuda = 0
jt.flags.use_cuda = use_cuda

class Cube(jt.Function):
    def execute(self, x):
        self.saved = {"outer": {"x": x}}  # 不再另存直接属性 alias
        return x * x * x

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

当前嵌套 dict 输出一阶 `[12,6.75]`、二阶 `[0,0]`；二阶应为 `[12,-9]`。

源码因果：`_rebind_saved_inputs`（第 171 行起）只重绑直接属性和一层 tuple/list 内的输入 Var，没有递归处理 dict 或嵌套容器；保存的原输入与 tape 输入未在这些容器中一致替换。修复需保持容器结构及 alias，不应要求调用者额外保存一个直接属性来掩盖断链。

通用 callback/legacy 的以下限制来自当前源码审查，尚未扩展为逐算子高阶验收：

- `NumpyCodeOp::grad`（`numpy_code_op.cc:133`）用 backward callback 构造的新 op 没有自动注册下一阶 backward；对应构造器位于第 86 行。
- `CodeOp::grad`（`code_op.cc:136`）创建空 grad-source 的新 op；不能笼统描述为所有 callback 都明确报错。
- legacy ComplexNumber 的部分 linalg 仍通过上述 numpy_code 回调实现；需要继续注册高阶规则或改写为可微原语。

插件秩亏 QR/RQ 的显式高阶拒绝不能替代核心支持。验收需覆盖不同保存容器、共享/别名、dtype、batch、真实设备及 gradgrad/HVP、JVP/VJP/vmap 组合；重根/零奇异值等数学不可微边界与实现缺失分开。callback 抛错后的重试另见 §3.13。

### 3.2 原生复数 pow

优先级：P1。Owner：`src/type/complex_op_type.cc` 的 compute 注册及原生 binary pow/Python 运算符入口。

当前 CPU/CUDA complex64/complex128 的 `x ** exponent`，以非实底数 `[1+1j,-2j]` 和 Python 标量指数 `3`、`0.5`、`1+0.25j`，每种设备各六项复验，均在物化时抛 `Op 'pow' is not supported for dtype(s)`，未发生进程崩溃；前向与梯度无法完成。`complex_op_type.cc` 尚无一般 pow 注册，错误由 `src/codegen/op_compiler.cc:356` 报出。这是当前固定核心的两设备结果；报错发生在物化阶段，不能将导入成功或输入驻留检查算作 pow kernel 执行通过。

直接 `tc.quantum.PauliString2COO` 内部使用 Var 运算符，插件 registry 的 Pauli sum builder 不拦截任意用户 `Var ** exponent`；插件 `power` 的组合实现也不能补齐原生入口。

验收需覆盖整数/非整数/复数指数、广播、精度、零底和 branch cut、底数/指数梯度。平方特例不等于一般幂支持；Python 标量指数和张量指数在 PyTorch 零底梯度处并不等价，需分别比较。

### 3.3 原生整数零除数

优先级：P2；剩余问题是与 PyTorch 的异常合同差异，不是当前 CPU/CUDA 的原生崩溃。Owner：`src/ops/binary_op.cc` 及 `src/type/floor_divide_compute.h`。

当前 CPU/CUDA 实测显式 int64 `x=[7,9]`、`y=[0,2]`：`jt.fmod` 和 `jt.mod` 返回 `[0,1]`，`jt.floor_divide` 返回 `[0,4]`，每种设备的三个独立子进程均正常结束。这与核心采用的 NumPy 零除返回值一致，但不符合 PyTorch 对整数零除抛可捕获 `RuntimeError: ZeroDivisionError` 的合同。`floor_divide_compute.h` 已显式防护零除，不能继续描述为 SIGFPE。

插件对普通整数除数保留同步零值检查和 `RuntimeError("ZeroDivisionError")`；这是异常语义适配及一次标量同步的代价，也不自动覆盖 native vmap 的所有整数路径。若需要原生 PyTorch 式异常，应由上游明确选择并实现合同；验收分别覆盖 CPU/CUDA、三种操作和 native vmap，不以 NumPy 返回值正确代替异常合同通过。

### 3.4 ACL fused SGD 的动量暂停/恢复

优先级：P1；ACL 数值语义问题，不是当前 CPU/CUDA beta 的前置。

Owner：`python/jittor/optim/algorithms/sgd.py`、`backends/acl/kernels/ops/fused_sgd_op.py` 与 `backends/acl/kernels/native/fused_sgd_op_acl.cc`。

当前基线源码审查，**未在真实 ACL 设备实测**：`sgd.py:341` 在无动量时仍按 `step=1` 调用 fused 并保留原初始化标记；ACL runner 的 `fused_sgd_op_acl.cc:57–65,92–93` 未按 `momentum==0` 跳过 velocity 写入，仍清零后写入当前梯度。恢复非零动量后使用了暂停期间覆盖的 buffer，不符合 PyTorch 保留既有 buffer 的语义。

最小待运行输入：`p=1, lr=0.1, dampening=0.2, weight_decay=0, nesterov=False`，依次令 `(momentum, grad)=(0.8,2),(0,3),(0.8,4)`。正确 buffer 约为 `[2,2,4.8]`、参数约为 `[0.8,0.5,0.02]`；当前 ACL 源码推导 buffer 约为 `[2,3,5.6]`、最终参数约为 `-0.06`。这些不是本机实测输出。

验收需真实 ACL fused 开/关与隔离进程真实 PyTorch 对齐，逐步检查参数及 buffer，覆盖暂停/恢复、first-touch、Nesterov 和状态恢复；CPU/CUDA 结果不能外推。由上游 ACL 维护者处理，本轮不做未验证的跨后端状态修改。

### 3.5 DLPack 的非连续导出、stream 与消费边界

优先级：P2。

Owner：`python/jittor/_core/var.py::from_dlpack`、`src/bindings/pyjt/dlpack.cc`、`src/core/` 存储布局及 foreign allocator。

- 非连续导出尚未实现：原生与插件入口均要求连续布局，非连续输入明确拒绝并提示先 `.contiguous()`，包含原生 `copy=True`。正确拒绝不等于支持 stride 导出或 strided copy；`fill_dl_tensor` 仍输出 `strides=nullptr`。
- 非连续导入是 flat-span 加设备内 gather，并在返回前同步，不能称共享原生 view。导出不使用消费者 stream，导入仅保守同步设备，尚无细粒度 stream-event 合同。
- 当前源码保留 metadata/span 校验与 ownership 清理，不能描述为完全没有校验。Python 整数转换异常、shape/stride/span 溢出以及 capsule 改名/构造失败的清理边界尚未逐项注入非法 capsule 验证，不作为已确认的新崩溃或泄漏结论。需以独立子进程复现决定是否追加具体缺陷。

后续存储/布局支持交上游。插件保留同步后的布局检查和 native vmap 导出拒绝，不静默复制。验收包括正/负/零 stride、offset、真实设备、`copy=False` 别名或明确拒绝、`copy=True` 独立存储、跨 stream 和多 GPU；不能由连续单设备回归外推完整互操作合同。

### 3.8 native vmap 的 sparse/custom batching

优先级：P2。

Owner：`python/jittor/vmap.py` 与对应 sparse/custom op。

当前源码中 SparseVar 尚无相应 batching rule；`vmap.py:1373–1386` 对包含 BatchedVar 的自定义 `numpy_code` 明确抛 `NotImplementedError`。通用回调需要显式声明批处理规则，不能仅凭原算子接受前导 batch 推定兼容；此处为源码边界，不扩展为本轮完整 sparse/custom vmap 实测。

验收覆盖非默认批轴、nested、输出 pytree、shared/alias 和梯度。插件默认 pytree-aware loop 与显式 native 路径必须区分；未支持路径稳定 fail-fast，不在执行失败后重跑可能有副作用的函数。

### 3.9 图重放输出的外部 AD 合同

优先级：P2；不阻塞 eager correctness。

Owner：`python/jittor/_runtime/step_capture.py::_results`、`src/core/var_holder.cc::copy_into`。

核心已有 `jt.capture_step`，缺口是返回值的外部 AD，而不是缺少图缓存入口。当前 CPU/CUDA 实测 `f(x)=sum(x*x)`、`step=jt.capture_step(f, record=False)`，依次传入新的 float32 `[2]`、`[3]`、`[4]`：value 为 `4/9/16`，但 `jt.grad(step(x), x)` 为 `4/0/0`，应为 `4/6/8`；后两次出现 missing-gradient 警告。stats 确认为一次 eager、一次 captured、一次 replayed，`refused=None`。将 value 和 grad 都放入捕获函数内部的控制组结果正确。

原因：`StepCapture._results`（第 735 行起）为返回值分配 buffer，再通过原始 storage copy 写入，没有建立返回值到新输入的外部 AD 边。整步 replay 不能直接替代可组合的 differentiable function。两种设备的简单标量控制组均复现该边界；复杂 pytree 及高阶组合尚未扩围，不由本例外推。

插件保留 identity `jit` 和显式 `jit_compile=True` 拒绝。已有 step capture 可用于内部完成 value-and-grad 的确定性整步实验，但需逐次检查新输入、stats/refused、shape/dtype 重捕获和真实设备。上游若支持外部 VJP/JVP/高阶链，应正确保留链路或明确拒绝，而不是返回错误零。随机流与 RNG 状态另需独立验收，不能由此确定性控制组推定。

### 3.10 sparse 矩阵批处理范围

优先级：P2；由实际 Hamiltonian/稀疏模拟 workload 决定扩展顺序。

Owner：`python/jittor/sparse/{coo,csr}.py`。

当前源码 `csr.py:92`、`coo.py:137/148/176` 中，SparseCSR、spmm、COO coalesce/to_csr 仍限制二维矩阵；不要扩大为 COO 不能存储高维坐标或 to_dense 不支持高维。动态 nnz 与不同 batch 稀疏结构需要明确表示合同，不能用逐样本 Python loop 冒充原生批处理。

验收包括重复索引、zero-nnz、空行、非方阵、大 shape 不 densify、values/RHS 梯度、dtype/device 保持，以及 batched sparse 的明确 layout 合同。

<a id="312-cuda-gemm-对-transpose-中间节点的求导"></a>

### 3.12 GEMM 对 transpose 中间节点的求导

优先级：P1。插件快速路径需排除两侧 transpose view，保留正确的 contraction 路径；不能因前向及 base 梯度正确而解除保护。

Owner：`python/jittor/nn/functional/matrix.py::_transpose_base_last2/matmul` 与 `src/core/var_holder.cc::transpose_view_base`。二维加速 dispatch 识别转置输入后替换为 base 并设置 GEMM transpose flag，计算图绕过实际中间 Var；按节点可达性求导时，base 的正确梯度不能补回被绕过节点。

当前 CPU/CUDA 原生复验：每种设备 float32、float64、complex64、complex128 × 左/右/双侧转置共 12 项，`A.shape=(2,3)`、`B.shape=(3,4)`，转置输入由 `base.transpose((1,0))` 构造并保持 base 活跃。损失为 `sum(real(C*conj(C)))`，其中 `C=A@B`；同时对 `[A,B,全部转置 base]` 求导。每种设备 12 项前向与 base 梯度正确，但实际转置 operand 的 16 路梯度全部为零并发出 missing-gradient 警告；未转置 operand 的梯度正确。

解析参考为 `dA=2*C@B.H`、`dB=2*A.H@C`，base 梯度为对应 operand 梯度的转置。float32 单侧探针中丢失梯度的最大绝对误差分别约为 `0.4072/0.059876`。探针固定 `transpose_storage_view=0`，转置 metadata 为 True，物理连续标记也为 True，因此不能把问题仅归于非连续 storage。CPU/CUDA 均在上述四 dtype、左右/双侧转置矩阵中复现，不借用旧基线的 dtype 范围作为当前证据。

最小复现（以下输入与当前两设备探针相同；默认 CPU，切换设备需在对应 profile 的新进程运行）：

```python
import jittor as jt
import numpy as np

use_cuda = 0
jt.flags.use_cuda = use_cuda
jt.flags.transpose_storage_view = 0
a_np = (np.arange(6).reshape(2, 3) * 0.07 - 0.23).astype(np.float32)
b_np = (np.arange(12).reshape(3, 4) * 0.07 - 0.12).astype(np.float32)
base = jt.array(a_np.T.copy(), dtype="float32").start_grad()
a = base.transpose((1, 0))
b = jt.array(b_np, dtype="float32").start_grad()
c = jt.matmul(a, b)
ga, gb, gbase = jt.grad((c * c).sum(), [a, b, base])
jt.sync([ga, gb, gbase], device_sync=True, weak_sync=False)
expected_device = "device" if use_cuda else "cpu"
assert all(str(v.location()) == expected_device for v in (ga, gb, gbase))
expected_a = 2 * (a_np @ b_np) @ b_np.T
expected_b = 2 * a_np.T @ (a_np @ b_np)
np.testing.assert_allclose(gbase.numpy(), expected_a.T, rtol=3e-5, atol=3e-6)
np.testing.assert_allclose(gb.numpy(), expected_b, rtol=3e-5, atol=3e-6)
np.testing.assert_allclose(ga.numpy(), expected_a, rtol=3e-5, atol=3e-6)
```

当前 CPU/CUDA 最后一条断言失败：`ga` 全零；其前的 base 和另一输入梯度断言通过。

插件 `K.grad` 准备目标副本可能掩盖问题，回归应直接对实际 operand 调用 `jt.grad`。上游修复需同时保留中间节点和 base 的一阶/二阶 AD，覆盖左右/双侧 transpose、lazy/已物化输入、batch、四种 dtype 和真实设备；不能增加 host 同步或只检验叶子梯度来关闭本项。

### 3.13 自定义 backward 异常后的重试

优先级：P2；异常路径的 callback 生命周期问题，独立于 §3.1 的保存容器高阶 AD。

Owner：`src/ops/composite/tape_op.cc::Tapes::grads`。

当前 CPU/CUDA 独立原生复现：自定义 Function 的 `execute(x)` 返回 `x*x`，`grad` 主动抛 `RuntimeError("deliberately rejected derivative")`；预建同一个 loss，再连续两次调用 `jt.grad(loss,x)`。第一次保留用户异常，第二次变为 `JittorError: tape_op.cc:65: [check failed: callback.deleter]`。两种设备均先同步并检查真实驻留；复现及日志为当前归档中的 `test_callback_retry.py`、`callback-retry-{cpu,cuda}.log`。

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

优先级：P2；性能稳定性问题，不是本组数值门禁失败。需核心与插件联合定位，
尚未证明是核心缺陷、缓存淘汰、自动调优或内存泄漏。

已验收插件快照 `558b52a3` 使用恢复后的旧 QR 路径。CPU complex64 n4/d2 MPS、
RZZ/RX TFIM、`split={}` 的 35 次 fresh value-and-grad 原生 profile
仍复现执行形态突变，最终完整能量/梯度与 PyTorch 的最大绝对误差为
`4.29e-6/2.80e-6`，trace 未截断：

| profile step（从 0 计） | wall | executor batch/调用 | 主要观察 |
| --- | ---: | ---: | --- |
| 0–24 | 约 47–52 ms | 39 | 每调用 3,312 个算子 |
| 25 | 629.532 ms | 40 | operator host 合计 589.300 ms，主要落在首次出现的 fused rows |
| 26 | 1,346.924 ms | 1,640 | compile/kernel-lookup phase 1,279.069 ms |
| 27 | 724.778 ms | 2,656 | compile/kernel-lookup phase 657.741 ms |
| 28–34 | 约 61–67 ms | 2,656 | 每调用 4,115 个算子，切碎状态持续存在 |

这些是插桩定位，不是新的未插桩性能比。`executor_compile` 包含查找，
不能全部称为冷编译；`src/core/exec_runner.cc:863–1087` 的算子计时也包含
prepare/execute。`src/core/fused_op.cc:368–399` 在 fused cache miss 时
可以同步 `do_compile`，因此 step 25 的 operator host 大值也不能解释成
小矩阵 kernel 本体很慢。需要更细的 cache miss/编译事件才能区分。

[上一轮归档](results/2026-10-28-p3-performance/README.md)保留了更严重的
未插桩长尾：f5 QR 候选 CPU n4 最大 129.9 s、CUDA n4 最大 429.6 s；
旧插件 `6c0b4c26` 同样有秒级长尾。来源不改标为当前源码，当前较短的 profile
也不能用于宣称这些极端尾延迟已消失。

旧独立计数观察到 live_ops 从约 93,000 增至 102,000、每调用执行次数从
39 增至 1,772；Python GC 区间仅毫秒级，不能解释秒级暂停。
源码 `src/core/executor.cc:194–208` 的 `submit_pending` 在 lazy 且
live_ops < 100000 时返回，否则经过其他守护后可提前 `run_sync`。
当前 trace 没有记录实时 live_ops 或 flush reason，旧诊断也未直接记录
该分支命中；**不能仅凭相关性认定阈值就是长尾根因**。

请上游协助追踪重复 eager AD 后仍存活的 holder/Function/图，关联每次
flush reason、kernel lookup/cache miss、新编译与执行批次。插件也需保留
完整返回值生命周期检查，而不是先提高阈值、强制每轮 GC、关闭高阶 AD
或删除长尾样本。原始步骤与来源见[当前分层报告](results/2026-10-28-plugin-optimization/README.md)。
关闭条件应包括跨原触发位置的 CPU/CUDA 长循环、完整数值和设备门禁、存活图计数
及尾延迟稳定性；当前不能宣称已修复。

### 3.15 CUDA batched solve 的原生支持与性能

优先级：P2；当前功能及一阶两路梯度正确，是原生覆盖与性能需求。
现有二维 cuSOLVER 实现已经存在，不应笼统写成“CUDA solve 未实现”。

下表正式对比属于上一轮 `f5bf852b…` 会话；solve 路径未被 QR 撤回修改。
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

插件快照 `558b52a3` 的同形状独立 profile 已验证上述回调路径，完整数组与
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
forward solve 与 matmul。当前 10 次 AD trace 实际记录 30 次 `numpy_code` solve、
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

在当前核心、插件 `558b52a3`、CUDA complex64 n12/d4 TFIM 推理前向的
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

控制组逐样本与来源见[当前分层报告](results/2026-10-28-plugin-optimization/README.md)。
验收需包含同输入完整能量/梯度、实际设备、可变 host 输入及长循环生命周期测试，
并在无插桩的 CPU/CUDA fresh-call 计时中确认收益；CUPTI 只用于解释上传、
kernel 与等待变化，不作为未插桩性能比。小规模前向的改善不能外推大线路或 AD。

### 3.17 高频 shape 元数据的批量导出

优先级：P2，性能接口候选，不是 shape 数值或 lazy 合同错误，也尚无核心补丁收益。

插件 `558b52a3` 的 CPU n12/d4 前向 Python profile 中，10 次调用产生
81,290 次 `shape_tuple`，该 frame 的 exclusive self 为 112.65 ms。
这是插桩结果，不是普通运行中可直接消除的耗时：同一窗口的 TensorNetwork
图复制/边维护也有大量调用，不能把整个构图成本归为这个接口。
插件已经使用 `tuple(tensor.shape)`，省去了逐轴 Python `int()` 和生成器；
两轮端到端 A/B 的已有收益不能冒充下述核心接口的收益。

当前源码 `src/core/var_holder.h:467` 返回 NanoVector；
`src/bindings/pyjt/py_converter.h:431` 每次包装成新的 PyjtNanoVector，
`src/type/nano_vector.h:143,252` 提供 `__len__`/`__getitem__`。
该类型没有一次性 tuple 导出入口，构造 Python tuple 仍需经过序列逐项访问。
已核对当前生成的 `gen/pyjt_nano_vector.cc`：没有专用 iterator，`sq_item`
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

插件快照 `558b52a3`、CUDA n12/d4 的 10 次 value-and-grad 原生 trace 记录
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

当前 CUDA n6/d3/b16 的 loop/native 对照中，10 次完整求导的 kernel 数为
242,740/8,180，算子数为 306,600/18,150；native trace 已观察到
`complex64[16]` 的 sin/cos/conj/multiply 融合链。函数体调用也从 160 次
降至 10 次，且涉及 batched BLAS，所以不能将全部差异只归于 scalar 守护。
完整输出/梯度门禁通过，但 profile 计数不是新的跨框架性能比，默认 loop 不变。

## 4. 反馈与关闭条件

按 §2 优先级清单推进。每个 issue 或关闭结论记录精确 commit 与未提交改动、真实 CPU/CUDA profile/硬件、独立最小复现、实际输出/traceback、参考值/容差、对应 owner，以及验收范围和未覆盖项。

本地补丁、上游报告、源码中有实现、strict xfail、环境 skip 都不等于验收通过。确认关闭后从本文删除问题，将证据留在对应提交、回归测试和实验归档；不得通过 silent dtype downgrade、CPU fallback、device no-op 或全局 shape 归一化掩盖核心问题。

尚未覆盖且没有确认缺陷的测试扩围列在 `development-plan.md`，不作为本清单中的已知核心问题。
