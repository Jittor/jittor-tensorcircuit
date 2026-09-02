# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

状态：当前问题清单

更新日期：2026-09-02

验证基线：`514flowey/jittor` 的 `xiazhuo/scalar-newaxis-getitem@66d896a6`；该分支基于 `xiazhuo/tensorcircuit-backend-followup@cc63603b`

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

在抽象合同范围内，0-D、complex128、复数 JVP/VJP、部分原生算子的高阶 AD、主要复数线性代数、rank-2 sparse、DLPack 和 per-tensor device 已经具备可接入的核心基础。

基线包含 `xiazhuo/complex-scalar-promotion-grad`（`6111c359`）的 wrapped scalar 类型提升修复：`complex64 Var * np.pi / 2` 现在保持 complex64 并正确回传梯度，TensorCircuit `iswap` 和 U1Circuit 参数梯度不再静默为零。`7a423457` 进一步修复 0-D Var 的 newaxis/0-D tensor getitem，并补齐 complex wide reduced QR 前向；`66d896a6` 补齐带未索引维度的 0-D tensor getitem/setitem 模板边界。这些修复使 U1 与 MPS 的 CPU 基础测量路径以及 U1 CUDA 路径可运行，在合入 Jittor 发布基线前仍是插件安装与发布依赖。

当前最明确的正确性/组合阻塞是 native `vmap` 与 `gradfunctional` 不兼容，以及 lazy getitem/setitem 的元数据无法安全跨越部分融合图生命周期。wide QR/tall RQ backward、complex `solve` backward 和 `numpy_code` 二阶求导崩溃属于已从源码与最小复现确认的正确性/安全性缺口；DLPack 完整协议、函数级 compile、独立设备内 RNG 和设备内稳定排序属于互操作或性能能力缺口。其他 partial 项应先完成插件差分；只有出现可复现的核心失败后再升级为 Jittor issue。

## 3. 需要 Jittor 核心处理的问题

### 3.1 native `vmap` 与 `jvp/vjp` 无法组合

优先级：P0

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

`vmap` 把 mapped 输入包装为 `BatchedVar`。`gradfunctional._as_tuple` 只接受 `jt.Var` 和 legacy `ComplexNumber`，会直接拒绝 `BatchedVar`。即使只放宽类型检查，后续 `detach()`、`start_grad()`、`stop_grad()`、reshape copy、requires-grad 和 grad-output seed 仍没有 batching 语义，因此不是增加一个 `isinstance` 就能正确解决。

此外，native vmap 依赖逐算子 batching rule。当前只覆盖 elementwise、reduction、reshape/transpose/broadcast、matmul/einsum、基础索引和 random 等核心集合；未覆盖的 linalg、sparse、自定义 `numpy_code` 和部分 NN op 会 fail-fast。`randomness="same"` 也未实现。这是 PyTorch `torch.vmap` 常用组合面的第二类差距，不能只用“已经有 native vmap”概括。

插件当前处理：

使用 pytree-aware Python loop 后 stack，保证 eager 数值正确；不启用 native vmap。

核心验收：

1. `vmap(jvp(f))` 与逐样本参考一致。
2. `vmap(vjp(f))` 与逐样本参考一致。
3. `vmap(grad(f))`、`grad(sum(vmap(f)))` 与 PyTorch 一致。
4. 支持单/多输入、单/多输出、pytree 和 `in_dims=None` 的共享参数。
5. complex64、complex128 的 Wirtinger 语义正确。
6. nested vmap 和 graph retention 不产生 silent detach、重复求和或 seed shape 错误。
7. TensorCircuit 实际进入 vmapped 函数的 linalg、sparse 和自定义 op 有 batching rule，未支持路径稳定 fail-fast。
8. 明确定义并测试 `randomness="same"` 与 `randomness="different"`。

### 3.2 QR/RQ 的矩形 backward 覆盖不完整

优先级：P1

影响接口：`qr`、`rq`，以及使用矩形分解的 TensorNetwork contraction 和梯度。

源码位置：`jittor/python/jittor/linalg.py::{qr, complex_qr}`

当前机制：

基线 `7a423457` 已把 complex reduced QR forward 从 `M >= N` 扩展到任意 `M,N`，因此 complex QR/RQ 的两种矩形方向前向均可用，MPS canonical-center 移动及基础测量不再被 wide QR 阻塞。complex backward 仍要求 QR 的 `M >= N`；实数 QR forward 支持任意 `M,N`，但 backward 同样只支持 `M >= N`。wide QR 和由其伴随变换得到的 tall RQ backward 会明确 fail-fast。PyTorch `torch.linalg.qr(mode="reduced")` 支持两种矩形方向及其 backward。

核心验收：

1. float32/64、complex64/128 的 square、tall、wide reduced QR。
2. `Q @ R == A`，Q 满足对应正交/酉约束。
3. phase-normalized diagonal 的重构方向正确。
4. batched matrix、0-size 合法 shape 和退化矩阵行为与 PyTorch 对齐。
5. 一阶 backward 通过 PyTorch 差分和有限差分。

### 3.3 complex `solve` backward 缺少共轭转置

优先级：P1

影响接口：`solve`，以及通过线性求解构建的 complex value-and-grad、Jacobian 和优化流程。

源码位置：`jittor/python/jittor/linalg.py::solve` 的 `backward_code1`、`backward_code2`

当前机制：

对 `x = solve(A, b)`，复数反向需要先计算 `g_b = solve(Aᴴ, dout)`，再计算 `g_A = -g_b xᴴ`。当前两条 backward 都只使用 `np.swapaxes` 形成普通转置，没有取共轭；因此实数梯度成立，但 complex64/complex128 的 `A` 和 `b` 梯度不符合 PyTorch 的 Wirtinger 语义。

插件可暂时用已有可微原语组合出正确 fallback，但 Jittor 公共 `jt.linalg.solve` 本身仍应修复，不能由后端 silent 接受错误梯度。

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
- `Var.__dlpack__(copy=True)` 的导出 copy 请求明确不支持。
- stream 参数通过保守全同步处理，没有细粒度 producer/consumer stream event 语义。
- DLPack versioned capsule 路径未作为主要协议实现。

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

`jt.random(shape, dtype=...)` 当前把底层输出 dtype 硬编码为 `float32`，传入 `float64` 等 dtype 会被静默忽略。Jittor 原生 random 主要使用全局 seed。torch compatibility 中的轻量 `Generator` 只保存 `_seed`，`set_state` 没有恢复真实 RNG 状态；兼容 sampler 收到 generator 后会用这个 seed 重设 Jittor 全局 RNG，而不是推进一个彼此独立的 generator state。插件因此使用 NumPy `Generator` 保存独立状态，再把 host sample 转成 Jittor Var。

该 fallback 能保证基础可复现性和采样功能，但每次采样都有 host 生成/传输，CUDA 上不是 device-native，并且无法自然对齐多个 generator、vmap randomness、函数级 compile 和并发执行。复数正态分布约定还需要插件侧差分，当前不宣称与 PyTorch 分布完全一致。它不阻塞当前 eager Circuit，但原生 dtype 静默错误以及 generator/device 语义属于 PyTorchBackend random parity 的核心缺口。

核心验收：

1. 两个 generator 使用相同 seed 产生相同序列，交错调用时状态彼此独立。
2. CPU/CUDA 上直接生成请求的 float32/float64、目标 device 和 shape，不经过 NumPy host sample；dtype 参数不得静默失效。
3. normal、uniform、categorical/multinomial 都可显式接收 generator。
4. generator state 可保存/恢复；重复运行和进程隔离行为明确。
5. 与 native vmap 的 `same/different` 策略及未来 function compile 组合时没有全局 seed 污染。

### 3.8 设备内稳定排序与 lexsort

优先级：P2

影响接口：`lexsort`，以及任何依赖稳定多关键字排序的 device-resident 路径。

源码位置：`jittor/python/jittor/misc.py::sort` 与底层 `jt.argsort`

当前机制：

`misc.sort(..., stable=False)` 暴露了 `stable` 参数，但当前实现没有把它传入底层 `jt.argsort`；底层接口也没有公开可验证的稳定排序合同。插件为了得到正确 lexicographic 顺序只能调用 NumPy `lexsort`，产生 device→host→device round-trip，并切断 function transform/compile 的性能语义。

这不是 eager correctness 阻塞；如果只需要小规模索引，插件 fallback 可以继续使用。若要求对齐 PyTorchBackend 使用的 repeated stable `argsort` 路径，则需要 Jittor 核心提供稳定、设备内的 argsort 或 lexsort。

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

这些算子在 CPU 上由 NumPy、CUDA 上由 CuPy 执行，因此 CUDA 主路径不一定是 host round-trip；但其解析 backward 本身由 `NumpyCodeOp::grad` 创建为另一个没有继续注册 backward 的 `numpy_code`。再次求导会重新进入 `NumpyCodeOp::grad`，当前可能访问空 callback 并导致进程崩溃，而不只是返回“不支持”。Jittor 的 linalg OpInfo 已把相关算子标记为 `supports_gradgrad=False`，reductions OpInfo 也记录了同类 cumsum 二阶崩溃。

最小复现 `y = jt.linalg.inv(x).sum(); g1 = jt.grad(y, x); jt.grad(g1.sum(), x)` 已确认在第二次求导时 segfault。第一阶段至少必须安全 fail-fast；要对标 PyTorch 高阶 AD，则还需用可微 Jittor 原语或继续定义 backward-of-backward。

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

`66d896a6` 已修复两个独立的小问题：0-D tensor index 的 `VD-1` 模板展开，以及 `jit_prepare` 在 `iv < 0` 时提前引用 `vs.slices[iv]`。它们通过 CPU/CUDA 单算子回归，但没有解决上述整图生命周期问题。实验中，逐 outcome 调用 `.numpy()` 强制物化只能通过 host round-trip 绕开问题；把索引改写为 one-hot/einsum，或给 0-D getitem 输出设置 `_stop_fuse`，在更完整的融合或多结果同步图中仍会失败，因此都不是可靠的插件或核心修复。

正确修复需要把每个 tensor-valued slice 注册为真正的 op input，并保存 slice 位置到 input 编号的稳定映射；fusion、relay、反向构图和 JIT codegen 都应读取重映射后的输入，而不是未跟踪的 raw `Var*`。同时应在 `jit_prepare` 对非法空输入图 fail-fast，避免进程级 segfault。

核心验收：

1. 不插入 `.sync()`/`.numpy()`，MPSCircuit Bell state 的 CUDA `measure(..., with_prob=True)` 返回 `[0,0]` 或 `[1,1]` 及概率 0.5。
2. 同一线路批量 `sample(format="sample_bin")` 保持 Bell correlation，且结果驻留 CUDA。
3. 0-D、rank-1 和 broadcast tensor index 的 getitem/setitem 在 CPU/CUDA lazy graph 中均不崩溃。
4. 与 matmul/QR、stack、cast 和反向图组合后输入边与 slice Var 生命周期有效。
5. 不通过强制 host round-trip 或每次索引全局同步实现。

## 4. 尚未判定为核心问题的验证项

以下能力已有核心实现或可在插件组合，当前缺的是系统 parity 证据。发生失败前不应直接归因于 Jittor：

- `eigvalsh` 的 complex/batched backward
- complex inverse trigonometric/hyperbolic 的 branch cut 和梯度
- 多 `argnums`、pytree、`has_aux` 的 grad/value-and-grad/VJP
- complex jacfwd/jacrev/Hessian
- random state、cond/switch 的 eager 边界
- 多 GPU per-tensor migration
- SVD truncation policy
- `optimizer` adapter 的更多 optimizer/state 边界与 PyTorch pytree 细节

其中 optimizer/pytree 项属于插件层：插件现已实现基础 pytree 求导、PyTorch `has_aux` 返回结构和显式 gradient optimizer adapter，并正确推进 Jittor optimizer step counter；其他 optimizer 类型、state 和容器边界仍需插件测试。complex `eigh/eigvalsh` 的数学实值输出也已在 adapter 边界取 real；TensorNetwork PyTorchBackend 的 SVD 则有意把 singular values 转回输入 dtype，插件已保持这一公开合同。TensorNetwork-NG 0.5.1 的 PyTorch complex SVD 还存在 `torch.svd` 返回 `V` 后只转置、不共轭的问题，complex MPS 截断不能以该结果为真值，应改用 NumPy reconstruction oracle。以上都不应作为 Jittor core issue 反馈。

处理流程：先增加 PyTorch 隔离进程差分；确认最小失败；读取对应 Jittor 源码；能在插件修复则留在插件，只有涉及核心模型或 kernel 才提交 Jittor issue。

## 5. 给维护者的问题优先级

建议按以下顺序反馈或推进：

1. lazy getitem/setitem 的 JIT 元数据生命周期。
2. `BatchedVar` 与 `gradfunctional` 的组合语义。
3. real/complex wide reduced QR、tall RQ 的 backward。
4. complex `solve` backward 的共轭语义。
5. `numpy_code` 高阶 AD 的安全 fail-fast 与可微合同。
6. random dtype 静默失效，以及独立、设备内的 stateful RNG。
7. DLPack 非连续/copy/stream 协议边界。
8. 函数级 compile。
9. 设备内 stable argsort/lexsort。
10. 由实际 TensorCircuit workload 驱动的 batched sparse 扩展。

其中第 1 项直接阻塞 MPSCircuit 的 CUDA 基础采样；第 2 项会阻止插件启用原生 PyTorch 风格 transform composition；第 3 项会阻止部分矩形 TensorNetwork 分解；第 4 项若直接调用 Jittor solve 会产生错误的复数梯度。插件应对已知错误路径提供正确 fallback 或 fail-fast。其余能力都有正确性 fallback、受限子集或明确 fail-fast，可以与插件的 PyTorch 语义差分并行推进。

## 6. 反馈模板要求

每个 Jittor issue 应至少包含：

- 精确 Jittor commit 和 CPU/CUDA profile
- 不依赖 TensorCircuit 的最小 Jittor 复现
- 实际输出或 traceback
- PyTorch 对应行为和允许容差
- 涉及的 Jittor 源码文件/symbol
- 建议验收测试，不预设未经验证的根因

插件层不得通过 silent dtype downgrade、silent CPU fallback、silent device no-op 或全局 shape 归一化掩盖核心问题。
