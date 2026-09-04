# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

状态：当前问题清单

更新日期：2026-09-04

验证基线：`514flowey/jittor` 的 `master@487baf2f`。另有本地待提交的小修复分支 `xiazhuo/vmap-cast-batching`。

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

能力矩阵已同时覆盖两个抽象合同和 PyTorchBackend 额外公开的类 API。当前 `pytorch_parity_gaps = 0`；这只表示同名实现路径齐备，不表示 partial/unverified 语义已经完成。

在抽象合同范围内，0-D、complex128、复数 JVP/VJP、原生 vmap 核心算子集、主要复数线性代数、rank-2 sparse、DLPack、稳定排序和 per-tensor device 已经具备可接入的核心基础。

基线已合入 `6111c359`、`7a423457` 和 `66d896a6` 的 wrapped scalar、0-D indexing 与 complex wide QR 前向修复。`c0fd58a1` 进一步加入 native vmap/gradfunctional 组合、矩形 QR/RQ backward、complex solve backward、random dtype、稳定 lexsort、DLPack 协议和 `numpy_code` 安全 fail-fast；`487baf2f` 修正了合并后的 wide QR 测试。插件发布仍依赖该 fork，不能只按包版本 `1.3.11.1a1` 判断能力。

当前 beta 不再被 complex64 矩形分解、complex solve、DLPack 或稳定排序阻塞；CPU 的基础 measure/sample 也已覆盖。CUDA MPSCircuit measure/sample 仍被 lazy tensor-index 的未登记依赖阻塞。其他剩余问题是 native vmap 的算子覆盖、CUDA complex128 矩形 QR/RQ backward、函数级 compile、独立设备内 RNG、完整 sparse，以及 `numpy_code` 真正的高阶 AD。其他 partial 项应先完成插件差分；只有出现可复现的核心失败后再升级为 Jittor issue。

## 3. 需要 Jittor 核心处理的问题

### 3.1 native `vmap` 的 TensorCircuit 算子覆盖不完整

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

`487baf2f` 中的 `BatchedVar` 已覆盖 gradfunctional 所需的类型检查、detach、requires-grad、seed、共享参数、nested vmap 和 graph retention。CPU/CUDA 的 `vmap(jvp)`、`vmap(vjp)`、complex64 expectation 及 `randomness="same"/"different"` 已有核心测试。

剩余问题是逐算子 batching rule。基线覆盖 elementwise、reduction、reshape/transpose/broadcast、matmul/einsum、基础索引、autograd bookkeeping 和 random；linalg、sparse、自定义 `numpy_code`、部分 NN op 仍 fail-fast。TensorCircuit `num_to_tensor` 必经 `.astype()`，而基线没有 cast batching rule；本地 `xiazhuo/vmap-cast-batching` 已用一个 shape-preserving rule 修复并通过 CPU `TestVmap` 31 项以及参数化 `rx_gate` 插件回归。

插件当前处理：

默认继续使用 pytree-aware Python loop 后 stack，保证任意插件函数的 eager 数值正确。原生 vmap 只在已验证的核心算子子集内使用。

核心验收：

1. `vmap(jvp(f))` 与逐样本参考一致。
2. `vmap(vjp(f))` 与逐样本参考一致。
3. `vmap(grad(f))`、`grad(sum(vmap(f)))` 与 PyTorch 一致。
4. 支持单/多输入、单/多输出、pytree 和 `in_dims=None` 的共享参数。
5. complex64、complex128 的 Wirtinger 语义正确。
6. nested vmap 和 graph retention 不产生 silent detach、重复求和或 seed shape 错误。
7. TensorCircuit 实际进入 vmapped 函数的 linalg、sparse 和自定义 op 有 batching rule，未支持路径稳定 fail-fast。
8. 明确定义并测试 `randomness="same"` 与 `randomness="different"`。

### 3.2 CUDA complex128 的矩形 QR/RQ backward 仍不正确

优先级：P2；不阻塞 complex64 beta

影响接口：`qr`、`rq`，以及使用矩形分解的 TensorNetwork contraction 和梯度。

源码位置：`jittor/python/jittor/linalg.py::{qr, complex_qr, rq}`

当前机制：

当前 CPU 的 float32/64、complex64/128 square/tall/wide QR/RQ 前向和 backward 均通过；CUDA complex64 同样通过，因此 TensorCircuit complex64 beta 可以直接使用。CUDA complex128 的 square/tall QR 可用，但 wide QR backward、部分 tall/wide/batched RQ backward 与有限差分不一致。该错误只在同步梯度时显现，不能用“前向重构通过”替代验证。

核心验收：

1. float32/64、complex64/128 的 square、tall、wide reduced QR。
2. `Q @ R == A`，Q 满足对应正交/酉约束。
3. phase-normalized diagonal 的重构方向正确。
4. batched matrix、0-size 合法 shape 和退化矩阵行为与 PyTorch 对齐。
5. 一阶 backward 通过 PyTorch 差分和有限差分。

### 3.3 complex `solve` backward：已解决

状态：`c0fd58a1` 已解决

影响接口：`solve`，以及通过线性求解构建的 complex value-and-grad、Jacobian 和优化流程。

源码位置：`jittor/python/jittor/linalg.py::solve` 的 `backward_code1`、`backward_code2`

当前机制：

`solve` 的两条 backward 已改为共轭转置。核心的 CPU/CUDA complex64/128 向量 RHS 定向测试通过；插件进一步以 complex64 的向量 RHS 和 batched matrix RHS 对解、A 梯度及 RHS 梯度做隔离 PyTorch 差分，CPU/CUDA 均通过。complex128 的 batched matrix RHS 和退化矩阵异常仍属于插件验证面，不再作为已确认 core bug。

核心验收：

1. vector RHS 和 matrix RHS 的 `A`、`b` 两条梯度分别通过。
2. unbatched/batched complex64、complex128 与 PyTorch 对齐，并通过有限差分。
3. real float32/64 现有语义不回归。
4. transpose 与 conjugate-transpose 用例能区分，避免纯实测试假通过。

### 3.4 DLPack 协议仍是受限子集

优先级：P1

影响接口：`to_dlpack`、`from_dlpack`、外部框架互操作和多 GPU 数据交换。

源码位置：

- `jittor/python/jittor/__init__.py::from_dlpack`
- `jittor/python/jittor/src/pyjt/dlpack.cc`
- `jittor/python/jittor/src/mem/allocator/foreign_allocator.*`

当前已支持：

- contiguous CPU/CUDA tensor 零拷贝导入导出
- capsule 单次消费和 deleter ownership
- dtype、shape、device id
- 通过全设备同步保证默认 stream 上的正确性

当前限制：

- 非连续外部 tensor 会被拒绝，因为 Jittor Var 没有 stride 模型。
- stream 参数通过保守全同步处理，没有细粒度 producer/consumer stream event 语义。

`c0fd58a1` 已补齐 classic/versioned capsule、`copy=True` 的独立存储、`dl_device`、多 GPU device id、complex dtype、单次消费和 ownership。对 TensorCircuit 抽象接口所需的连续 CPU/CUDA round-trip 已可用；剩余差距主要是非连续 stride 表达和 stream 性能，而不是基础功能阻塞。

这些限制不阻塞当前连续 tensor 的 TensorCircuit 示例，但阻塞更广泛的 PyTorch 互操作 parity。

核心验收：

1. NumPy/CuPy/PyTorch 的 CPU/CUDA 双向 round-trip。
2. ownership、未消费 capsule、重复消费和源 tensor 提前释放均无泄漏或 use-after-free。
3. 明确定义非连续输入是支持 stride、显式 copy，还是稳定 fail-fast。
4. 导出端 `copy`、`dl_device`、`max_version` 和 stream 参数符合选定 DLPack 版本。
5. 多 GPU device id 和跨 stream 读写无全局设备误判。

### 3.5 函数级 compile

优先级：P2

影响接口：`jit(..., jit_compile=True)`，以及 AD/vmap/control-flow 的整函数优化。

当前机制：

插件 `jit_compile=False` 返回原函数，与 PyTorchBackend 默认行为一致；显式 `jit_compile=True` 会 fail-fast。Jittor 有 op-level JIT，但当前没有可直接对齐 `torch.compile` 的 backend 函数变换合同。

这不是当前 eager correctness 的阻塞，但属于完整 PyTorchBackend 行为和性能对标的一部分。

核心验收：

1. 可编译 TensorCircuit expectation 和 value-and-grad 函数。
2. 定义 static arguments、cache key、动态 shape 和重编译规则。
3. 与 grad、vmap、random 和控制流组合时结果不变。
4. `jit_compile=True` 有可观测的 trace/compile cache，而不是 no-op。

### 3.6 sparse 的范围与批处理

优先级：P2

影响接口：COO/CSR、sparse-dense matmul、较大 Hamiltonian 与稀疏模拟。

当前已支持：

- rank-2 COO/CSR
- duplicate COO accumulation
- COO↔CSR、to_dense、SciPy/CuPy conversion
- CPU/CUDA sparse-dense matmul
- values 和 dense operand 的自动微分

当前限制：

- SparseCSR 仅二维。
- batched/higher-rank sparse 未定义。
- 动态 nnz 的 coalesce 需要 Python/host 参与 shape 决定。
- 与 PyTorch sparse 的 layout、coalesced flag 和完整异常语义尚未系统差分。

这些限制应先由 TensorCircuit 实际 workload 决定优先级，不要求为了完整 ExtendedBackend 提前扩展。

核心验收：

1. zero-nnz、重复索引、空行、非方阵和大 shape 不 densify。
2. float32/64、complex64/128 CPU/CUDA 前向和 backward。
3. 明确定义 batch sparse 的 shape/layout 合同。
4. COO/CSR 转换保持 device、dtype、gradient 和 duplicate 语义。

### 3.7 独立、设备内的随机数生成器

优先级：P1（dtype）/P2（独立 generator 与性能）

影响接口：`set_random_state`、`stateful_randn`、`stateful_randu`、`stateful_randc`、implicit random API，以及 random 与 vmap/compile 的组合。

源码位置：

- `jittor/python/jittor/__init__.py`：`jt.random`、`jt.rand`、`jt.randn`
- `jittor/python/jittor/misc.py::set_global_seed` 与 `src/init.*`：全局 RNG seed/state
- `jittor/python/jittor/batch_transform.py`：vmapped random 的 ambient batch context
- `jittor/python/jittor/torch_compat.py`：轻量 `Generator` 兼容层

当前机制：

`c0fd58a1` 已使 `jt.random(shape, dtype=...)` 正确生成 float32/float64，并为 native vmap 实现 `randomness="same"/"different"`。剩余核心差距是 Jittor 原生 random 仍主要使用全局 seed；torch compatibility 中的轻量 `Generator` 只保存 `_seed`，`set_state` 没有恢复真实 RNG 状态，也不能让多个 generator 彼此独立推进。插件因此仍使用 NumPy `Generator` 保存独立状态，再把 host sample 转成 Jittor Var。

该 fallback 能保证基础可复现性和采样功能，但每次采样都有 host 生成/传输，CUDA 上不是 device-native，并且无法自然对齐多个 generator、函数级 compile 和并发执行。复数正态分布约定还需要插件侧差分，当前不宣称与 PyTorch 分布完全一致。它不阻塞当前 eager Circuit；剩余问题是 generator/device 语义与性能。

核心验收：

1. 两个 generator 使用相同 seed 产生相同序列，交错调用时状态彼此独立。
2. CPU/CUDA 上直接生成请求的 float32/float64、目标 device 和 shape，不经过 NumPy host sample；dtype 参数不得静默失效。
3. normal、uniform、categorical/multinomial 都可显式接收 generator。
4. generator state 可保存/恢复；重复运行和进程隔离行为明确。
5. 与 native vmap 的 `same/different` 策略及未来 function compile 组合时没有全局 seed 污染。

### 3.8 设备内稳定排序与 lexsort：常用路径已解决

优先级：P2

影响接口：`lexsort`，以及任何依赖稳定多关键字排序的 device-resident 路径。

源码位置：`jittor/python/jittor/misc.py::sort` 与底层 `jt.argsort`

当前机制：

`c0fd58a1` 已把 `stable` 传入 CPU `stable_sort` 和 CUDA CUB 排序，并提供基于 repeated stable argsort 的设备内 `jt.lexsort`。插件的一维 PyTorchBackend 对标路径已改用原生实现并通过 CPU/CUDA 回归，不再产生 host round-trip。Jittor `jt.lexsort` 当前只接受一维同长 key；TensorCircuit 抽象接口若需要高维 `axis`，插件仍保留 NumPy fallback。

核心验收：

1. CPU/CUDA 上相同 key 的相对次序稳定。
2. 支持 axis、升降序、空维、重复 key 和整数/浮点 key。
3. 多关键字结果与 `numpy.lexsort` 一致，且输出保持在输入 device。
4. 不通过 `.numpy()` 或隐式 host synchronization 实现。

### 3.9 `numpy_code` 高阶 AD 的可微性与安全性

优先级：P1

影响接口：所有带自定义 backward 的 `numpy_code` 算子；TensorCircuit 直接相关的包括 `inv`、`det`、`solve`、`qr`、`svd`、`eigh`、`cumsum` 与 `jacrev`/Hessian/嵌套 VJP 的组合。

源码位置：

- `jittor/python/jittor/linalg.py`、`misc.py`：基于 `jt.numpy_code` 的 forward 和解析 backward
- `jittor/python/jittor/src/ops/numpy_code_op.cc::NumpyCodeOp::grad`
- `jittor/python/jittor/test/_internal/opinfo/definitions/linalg.py` 与 `reductions_extra.py`

当前机制：

这些算子在 CPU 上由 NumPy、CUDA 上由 CuPy 执行，因此 CUDA 主路径不一定是 host round-trip；其解析 backward 本身仍通常没有继续注册 backward。`c0fd58a1` 已在 `NumpyCodeOp::grad` 增加 callback 边界检查，原先会 segfault 的二阶求导现在稳定抛出 RuntimeError。安全性问题已关闭；要对标 PyTorch 高阶 AD，仍需用可微 Jittor 原语或继续定义 backward-of-backward。

核心验收：

1. 所有不支持二阶 AD 的 `numpy_code` 路径稳定 fail-fast，不能 silent zero 或崩溃。
2. 对每个宣称支持高阶 AD 的算子分别通过 gradgradcheck。
3. real/complex、batched/unbatched 和多输出 factorization 都覆盖。
4. 与 `jvp/vjp/vmap` 的组合具有明确、可测试的支持矩阵。

### 3.10 lazy getitem/setitem 的 JIT 元数据生命周期

优先级：P1

影响接口：带 tensor index 的 `getitem`/`setitem`，以及 MPSCircuit 在 CUDA 上的逐位 `measure` 与 `sample`。

源码位置：

- `jittor/python/jittor/src/ops/getitem_op.{h,cc}`
- `jittor/python/jittor/src/ops/setitem_op.{h,cc}`
- `jittor/python/jittor/src/var_slices.h`
- `jittor/python/jittor/src/fused_op.cc` 与 `opt/var_relay.cc`

当前机制：

`GetitemOp`/`SetitemOp` 把动态索引保存在 `VarSlices` 的 raw `Var*` 中，却没有把它登记为普通 op input；`FusedOp::update_ops()` 则只通过每个 op 的 `inputs()` 收集融合图依赖。TensorCircuit MPSCircuit 的 CUDA 测量会构造 `ps[outcome]`、`basis[outcome]` 和后续矩阵分解组成的 lazy graph；物化最终 outcome 时，已确认有 `GetitemOp::jit_prepare` 在 `_inputs.size() == 0` 的状态下被再次调用，原行为是进程级 segfault。

`66d896a6` 已修复两个独立的小问题：0-D tensor index 的 `VD-1` 模板展开，以及 `jit_prepare` 在 `iv < 0` 时提前引用 `vs.slices[iv]`。它们通过 CPU/CUDA 单算子回归，但没有改变上述 raw `Var*` 依赖结构。更新到 `487baf2f` 后曾有一次 MPSCircuit Bell state 的 CUDA smoke 通过，但隔离 pytest 已稳定复现：第一次物化 `circuit.measure` 的 outcome 时，Python 栈进入 `backend.numpy`，原生栈在 `jittor::GetitemOp::jit_prepare(jittor::JitKey&)` 崩溃，随后进程以 SIGABRT/exit 134 退出。因此该路径继续跳过，不能作为可用能力宣称。

正确修复需要把每个 tensor-valued slice 注册为真正的 op input，并保存 slice 位置到 input 编号的稳定映射；fusion、relay、反向构图和 JIT codegen 都应读取重映射后的输入，而不是未跟踪的 raw `Var*`。同时应在 `jit_prepare` 对非法空输入图 fail-fast，避免进程级 segfault。

核心验收：

1. 不插入 `.sync()`/`.numpy()`，MPSCircuit Bell state 的 CUDA `measure(..., with_prob=True)` 返回 `[0,0]` 或 `[1,1]` 及概率 0.5。
2. 同一线路批量 `sample(format="sample_bin")` 保持 Bell correlation，且结果驻留 CUDA。
3. 0-D、rank-1 和 broadcast tensor index 的 getitem/setitem 在 CPU/CUDA lazy graph 中均不崩溃。
4. 与 matmul/QR、stack、cast 和反向图组合后输入边与 slice Var 生命周期有效。
5. 不通过强制 host round-trip 或每次索引全局同步实现。

## 4. 尚未判定为核心问题的验证项

以下能力已有核心实现或可在插件组合，当前缺的是系统 parity 证据。发生失败前不应直接归因于 Jittor：

- complex inverse trigonometric/hyperbolic 的 branch cut 和梯度
- 多 `argnums`、pytree、`has_aux` 的 grad/value-and-grad/VJP
- complex jacfwd/jacrev/Hessian
- random state、cond/switch 的 eager 边界
- 多 GPU per-tensor migration
- `optimizer` adapter 的更多 optimizer/state 边界与 PyTorch pytree 细节

其中 optimizer/pytree 项属于插件层：插件现已实现基础 pytree 求导、PyTorch `has_aux` 返回结构和显式 gradient optimizer adapter，并正确推进 Jittor optimizer step counter；其他 optimizer 类型、state 和容器边界仍需插件测试。complex `eigh/eigvalsh` 的数学实值输出已在 adapter 边界取 real，并通过 Hermitian 投影把 Jittor 下三角折叠 backward 适配为 PyTorch 的完整 Hermitian 梯度；batched complex64 差分已通过，不再列为 core-gap。TensorNetwork PyTorchBackend 的 SVD 则有意把 singular values 转回输入 dtype，插件已保持这一公开合同。TensorNetwork-NG 0.5.1 的 PyTorch complex SVD 还存在 `torch.svd` 返回 `V` 后只转置、不共轭的问题，complex MPS 截断不能以该结果为真值，应改用 NumPy reconstruction oracle。以上都不应作为 Jittor core issue 反馈。

处理流程：先增加 PyTorch 隔离进程差分；确认最小失败；读取对应 Jittor 源码；能在插件修复则留在插件，只有涉及核心模型或 kernel 才提交 Jittor issue。

## 5. 给维护者的问题优先级

建议按以下顺序反馈或推进：

1. lazy getitem/setitem 的 JIT 元数据生命周期与压力回归。
2. native vmap 缺失的 TensorCircuit 常用 batching rule；cast/astype 小修复已在本地完成。
3. CUDA complex128 wide QR 与 tall/wide/batched RQ backward。
4. 独立、设备内的 stateful RNG。
5. `numpy_code` 真正的高阶 AD 合同。
6. DLPack 非连续/stream 性能边界。
7. 函数级 compile。
8. 由实际 TensorCircuit workload 驱动的 batched sparse 扩展。

其中第 1 项直接阻塞 CUDA MPSCircuit 的 beta 测量验收；第 2 项限制原生 transform 覆盖；第 3 项不阻塞 complex64 beta。complex solve、random dtype、`numpy_code` 崩溃安全性、DLPack 基础协议及一维 stable lexsort 已从待反馈阻塞中移除。

## 6. 反馈模板要求

每个 Jittor issue 应至少包含：

- 精确 Jittor commit 和 CPU/CUDA profile
- 不依赖 TensorCircuit 的最小 Jittor 复现
- 实际输出或 traceback
- PyTorch 对应行为和允许容差
- 涉及的 Jittor 源码文件/symbol
- 建议验收测试，不预设未经验证的根因

插件层不得通过 silent dtype downgrade、silent CPU fallback、silent device no-op 或全局 shape 归一化掩盖核心问题。
