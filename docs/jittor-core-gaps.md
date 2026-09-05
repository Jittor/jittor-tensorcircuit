# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

状态：当前问题清单

更新日期：2026-09-05

验证基线：`514flowey/jittor` 的 `aecc9eed`。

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

CUDA MPSCircuit measure/sample 被 lazy tensor-index 的未登记依赖阻塞，是当前 complex64 CPU/CUDA beta 的直接核心阻塞。

其他剩余问题是 native vmap 的算子覆盖、CUDA complex128 矩形 QR/RQ backward、DLPack 非连续输入与 stream 语义、函数级 compile、独立设备内 RNG、batched/higher-rank sparse、高维 lexsort，以及 `numpy_code` 高阶 AD。partial/unverified 项应先完成插件差分；只有出现可复现的核心失败后再升级为 Jittor issue。

## 3. 需要 Jittor 核心处理的问题

排序规则：P0 为直接阻塞当前 beta 的崩溃/正确性问题；P1 为核心变换与互操作能力缺口；P2 为增强精度、原生性能和扩展功能。同级按当前 TensorCircuit 工作流影响排序。

### 3.1 CUDA MPSCircuit measure/sample：lazy 索引依赖生命周期

优先级：P0；直接阻塞 complex64 CPU/CUDA beta

影响接口：带 tensor index 的 `getitem`/`setitem`，以及 MPSCircuit 在 CUDA 上的逐位 `measure` 与 `sample`。

源码位置：

- `jittor/python/jittor/src/ops/getitem_op.{h,cc}`
- `jittor/python/jittor/src/ops/setitem_op.{h,cc}`
- `jittor/python/jittor/src/var_slices.h`
- `jittor/python/jittor/src/fused_op.cc` 与 `opt/var_relay.cc`

当前机制：

`GetitemOp`/`SetitemOp` 把动态索引保存在 `VarSlices` 的 raw `Var*` 中，却没有把它登记为普通 op input；`FusedOp::update_ops()` 则只通过每个 op 的 `inputs()` 收集融合图依赖。TensorCircuit MPSCircuit 的 CUDA 测量会构造 `ps[outcome]`、`basis[outcome]` 和后续矩阵分解组成的 lazy graph；物化最终 outcome 时，已确认有 `GetitemOp::jit_prepare` 在 `_inputs.size() == 0` 的状态下被再次调用，原行为是进程级 segfault。

隔离 pytest 已稳定复现：第一次物化 `circuit.measure` 的 outcome 时，Python 栈进入 `backend.numpy`，原生栈在 `jittor::GetitemOp::jit_prepare(jittor::JitKey&)` 崩溃，随后进程以 SIGABRT/exit 134 退出。因此该路径继续跳过，不能作为可用能力宣称。

正确修复需要把每个 tensor-valued slice 注册为真正的 op input，并保存 slice 位置到 input 编号的稳定映射；fusion、relay、反向构图和 JIT codegen 都应读取重映射后的输入，而不是未跟踪的 raw `Var*`。同时应在 `jit_prepare` 对非法空输入图 fail-fast，避免进程级 segfault。

核心验收：

1. 不插入 `.sync()`/`.numpy()`，MPSCircuit Bell state 的 CUDA `measure(..., with_prob=True)` 返回 `[0,0]` 或 `[1,1]` 及概率 0.5。
2. 同一线路批量 `sample(format="sample_bin")` 保持 Bell correlation，且结果驻留 CUDA。
3. 0-D、rank-1 和 broadcast tensor index 的 getitem/setitem 在 CPU/CUDA lazy graph 中均不崩溃。
4. 与 matmul/QR、stack、cast 和反向图组合后输入边与 slice Var 生命周期有效。
5. 不通过强制 host round-trip 或每次索引全局同步实现。

### 3.2 native `vmap` 的 TensorCircuit 算子覆盖不完整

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

缺口是逐算子 batching rule：linalg、sparse、自定义 `numpy_code` 和部分 NN op 仍 fail-fast，限制了 TensorCircuit 实际函数的 native vmap 覆盖。

插件当前处理：

默认继续使用 pytree-aware Python loop 后 stack，保证任意插件函数的 eager 数值正确。原生 vmap 只在已验证的核心算子子集内使用。

核心验收：

1. TensorCircuit 实际进入 vmapped 函数的 linalg、sparse 和自定义 op 有 batching rule，未支持路径稳定 fail-fast。
2. 新增 batching rule 的 `vmap(jvp(f))`、`vmap(vjp(f))`、`vmap(grad(f))` 和 `grad(sum(vmap(f)))` 与逐样本/PyTorch 参考一致。
3. 新增规则覆盖多输入/输出、pytree、共享参数、complex64/128 和 nested vmap，不产生 silent detach、重复求和或 seed shape 错误。

### 3.3 `numpy_code` 高阶 AD 的可微性

优先级：P1

影响接口：所有带自定义 backward 的 `numpy_code` 算子；TensorCircuit 直接相关的包括 `inv`、`det`、`solve`、`qr`、`svd`、`eigh`、`cumsum` 与 `jacrev`/Hessian/嵌套 VJP 的组合。

源码位置：

- `jittor/python/jittor/linalg.py`、`misc.py`：基于 `jt.numpy_code` 的 forward 和解析 backward
- `jittor/python/jittor/src/ops/numpy_code_op.cc::NumpyCodeOp::grad`
- `jittor/python/jittor/test/_internal/opinfo/definitions/linalg.py` 与 `reductions_extra.py`

当前机制：

这些算子在 CPU 上由 NumPy、CUDA 上由 CuPy 执行，因此 CUDA 主路径不一定是 host round-trip；其解析 backward 本身仍通常没有继续注册 backward，二阶求导会抛出 RuntimeError。要对标 PyTorch 高阶 AD，仍需用可微 Jittor 原语或继续定义 backward-of-backward。

核心验收：

1. 对每个宣称支持高阶 AD 的算子分别通过 gradgradcheck。
2. real/complex、batched/unbatched 和多输出 factorization 都覆盖。
3. 与 `jvp/vjp/vmap` 的组合具有明确、可测试的支持矩阵，未支持路径继续稳定 fail-fast。

### 3.4 DLPack 协议仍是受限子集

优先级：P1

影响接口：`to_dlpack`、`from_dlpack`、外部框架互操作和多 GPU 数据交换。

源码位置：

- `jittor/python/jittor/__init__.py::from_dlpack`
- `jittor/python/jittor/src/pyjt/dlpack.cc`
- `jittor/python/jittor/src/mem/allocator/foreign_allocator.*`

当前限制：

- 非连续外部 tensor 会被拒绝，因为 Jittor Var 没有 stride 模型。
- stream 参数通过保守全同步处理，没有细粒度 producer/consumer stream event 语义。

这些限制不阻塞当前连续 tensor 的 TensorCircuit 示例，但阻塞更广泛的 PyTorch 互操作 parity。

核心验收：

1. 明确定义非连续输入的 stride 或显式 copy 合同，与 NumPy/CuPy/PyTorch 做 CPU/CUDA 双向差分。
2. producer/consumer stream 通过细粒度同步保证读写正确性，不依赖全设备同步。
3. 非连续输入和跨 stream 路径的 ownership、源 tensor 提前释放及多 GPU device id 行为正确。

### 3.5 CUDA complex128 的矩形 QR/RQ backward 仍不正确

优先级：P2；不阻塞 complex64 beta

影响接口：`qr`、`rq`，以及使用矩形分解的 TensorNetwork contraction 和梯度。

源码位置：`jittor/python/jittor/linalg.py::{qr, complex_qr, rq}`

当前机制：

CUDA complex128 的 wide QR backward、部分 tall/wide/batched RQ backward 与有限差分不一致。该错误只在同步梯度时显现，不能用“前向重构通过”替代验证。

核心验收：

1. CUDA complex128 的 wide QR 及 tall/wide/batched RQ 一阶 backward 通过 PyTorch 差分和有限差分。
2. 对应分解满足重构、正交/酉约束及 phase-normalized diagonal 约定。
3. 同时覆盖 batched matrix、0-size 合法 shape 和退化矩阵边界。

### 3.6 独立、设备内的随机数生成器

优先级：P2（独立 generator 与性能）

影响接口：`set_random_state`、`stateful_randn`、`stateful_randu`、`stateful_randc`、implicit random API，以及 random 与 vmap/compile 的组合。

源码位置：

- `jittor/python/jittor/__init__.py`：`jt.random`、`jt.rand`、`jt.randn`
- `jittor/python/jittor/misc.py::set_global_seed` 与 `src/init.*`：全局 RNG seed/state
- `jittor/python/jittor/batch_transform.py`：vmapped random 的 ambient batch context
- `jittor/python/jittor/torch_compat.py`：轻量 `Generator` 兼容层

当前机制：

Jittor 原生 random 仍主要使用全局 seed；torch compatibility 中的轻量 `Generator` 只保存 `_seed`，`set_state` 没有恢复真实 RNG 状态，也不能让多个 generator 彼此独立推进。

插件使用 NumPy `Generator` fallback，因此每次采样仍有 host 生成/传输，不能表达 Jittor 原生设备 RNG、函数级 compile 或 native vmap 随机合同。它不阻塞当前 eager Circuit。

核心验收：

1. 两个 generator 使用相同 seed 产生相同序列，交错调用时状态彼此独立。
2. CPU/CUDA 上直接生成请求的 float32/float64、目标 device 和 shape，不经过 NumPy host sample；dtype 参数不得静默失效。
3. normal、uniform、categorical/multinomial 都可显式接收 generator。
4. generator state 可保存/恢复；重复运行和进程隔离行为明确。
5. 与 native vmap 的 `same/different` 策略及未来 function compile 组合时没有全局 seed 污染。

### 3.7 函数级 compile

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

### 3.8 sparse 的范围与批处理

优先级：P2

影响接口：COO/CSR、sparse-dense matmul、较大 Hamiltonian 与稀疏模拟。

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

### 3.9 高维 `lexsort` 的设备内执行

优先级：P2

影响接口：`lexsort`，以及任何依赖稳定多关键字排序的 device-resident 路径。

源码位置：`jittor/python/jittor/misc.py::sort` 与底层 `jt.argsort`

当前机制：

Jittor `jt.lexsort` 当前只接受一维同长 key；TensorCircuit 抽象接口需要高维 `axis` 时，插件仍使用 NumPy fallback，产生 host round-trip。

核心验收：

1. 高维 key 的 CPU/CUDA 排序保持稳定性。
2. 支持合法正/负 axis、空维、重复 key 和整数/浮点 key，并明确非法 axis 的异常语义。
3. 高维多关键字结果与 `numpy.lexsort` 一致，且输出保持在输入 device。
4. 不通过 `.numpy()` 或隐式 host synchronization 实现。

## 4. 尚未判定为核心问题的验证项

以下能力已有核心实现或可在插件组合，当前缺的是系统 parity 证据。发生失败前不应直接归因于 Jittor：

- complex inverse trigonometric/hyperbolic 的 branch cut 和梯度
- VJP 的多 `argnums`、pytree 和组合边界
- complex jacfwd/jacrev/Hessian
- cond/switch 的 eager 边界
- 多 GPU per-tensor migration
- `optimizer` adapter 的更多 optimizer/state 边界与 PyTorch pytree 细节

处理流程：先增加 PyTorch 隔离进程差分；确认最小失败；读取对应 Jittor 源码；能在插件修复则留在插件，只有涉及核心模型或 kernel 才提交 Jittor issue。

## 5. 给维护者的问题优先级

以下顺序与正文 §3 一致：

1. P0：CUDA MPSCircuit measure/sample 的 lazy 索引依赖生命周期（§3.1），直接阻塞 beta。
2. P1：native vmap 缺失的 TensorCircuit 常用 batching rule（§3.2）。
3. P1：`numpy_code` 真正的高阶 AD 合同（§3.3）。
4. P1：DLPack 非连续输入与 stream 性能边界（§3.4）。
5. P2：CUDA complex128 wide QR 与 tall/wide/batched RQ backward（§3.5）。
6. P2：独立、设备内的 stateful RNG（§3.6）。
7. P2：函数级 compile（§3.7）。
8. P2：由实际 TensorCircuit workload 驱动的 batched sparse 扩展（§3.8）。
9. P2：高维 lexsort 的设备内执行（§3.9）。

## 6. 反馈模板要求

每个 Jittor issue 应至少包含：

- 精确 Jittor commit 和 CPU/CUDA profile
- 不依赖 TensorCircuit 的最小 Jittor 复现
- 实际输出或 traceback
- PyTorch 对应行为和允许容差
- 涉及的 Jittor 源码文件/symbol
- 建议验收测试，不预设未经验证的根因

插件层不得通过 silent dtype downgrade、silent CPU fallback、silent device no-op 或全局 shape 归一化掩盖核心问题。
