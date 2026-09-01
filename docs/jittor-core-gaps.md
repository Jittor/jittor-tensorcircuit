# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

状态：当前问题清单

更新日期：2026-09-01

验证基线：`514flowey/jittor@cc63603b`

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

当前 PyTorch parity 的同名实现缺口为 0。0-D、complex128、复数 JVP/高阶 AD、主要复数线性代数、rank-2 sparse、DLPack 和 per-tensor device 已经具备可接入的核心基础。

当前最明确的正确性/组合阻塞是 native `vmap` 与 `gradfunctional` 不兼容。complex wide QR、DLPack 完整协议和函数级 compile 属于边界或性能能力缺口。其他 partial 项应先完成插件差分；只有出现可复现的核心失败后再升级为 Jittor issue。

## 3. 需要 Jittor 核心处理的问题

### 3.1 native `vmap` 与 `jvp/vjp` 无法组合

优先级：P0

影响接口：

- `vmap`
- `vectorized_value_and_grad`
- `jacfwd`、`jacrev`、Hessian 的 batched/组合路径
- TensorCircuit batched circuit evaluation

源码位置：

- `jittor/python/jittor/batch_transform.py`：`BatchedVar` 与 native `vmap`
- `jittor/python/jittor/gradfunctional/functional.py`：`_as_tuple`、`_grad_preprocess`、VJP/JVP seed 构造

当前机制：

`vmap` 把 mapped 输入包装为 `BatchedVar`。`gradfunctional._as_tuple` 只接受 `jt.Var` 和 legacy `ComplexNumber`，会直接拒绝 `BatchedVar`。即使只放宽类型检查，后续 `detach()`、`start_grad()`、`stop_grad()`、reshape copy、requires-grad 和 grad-output seed 仍没有 batching 语义，因此不是增加一个 `isinstance` 就能正确解决。

插件当前处理：

使用 pytree-aware Python loop 后 stack，保证 eager 数值正确；不启用 native vmap。

核心验收：

1. `vmap(jvp(f))` 与逐样本参考一致。
2. `vmap(vjp(f))` 与逐样本参考一致。
3. `vmap(grad(f))`、`grad(sum(vmap(f)))` 与 PyTorch 一致。
4. 支持单/多输入、单/多输出、pytree 和 `in_dims=None` 的共享参数。
5. complex64、complex128 的 Wirtinger 语义正确。
6. nested vmap 和 graph retention 不产生 silent detach、重复求和或 seed shape 错误。

### 3.2 complex QR 的 shape 覆盖不完整

优先级：P1

影响接口：`qr`、`rq`，以及使用矩形分解的 TensorNetwork contraction。

源码位置：`jittor/python/jittor/linalg.py::complex_qr`

当前机制：

complex QR 只支持 reduced QR 的 `M >= N`。因此插件可以支持 square/tall QR；RQ 通过对伴随矩阵做 QR，可支持 square/wide RQ。wide QR 和 tall RQ 会 fail-fast。PyTorch `torch.linalg.qr(mode="reduced")` 支持两种矩形方向。

核心验收：

1. complex64/complex128 的 square、tall、wide reduced QR。
2. `Q @ R == A`，Q 满足对应正交/酉约束。
3. phase-normalized diagonal 的重构方向正确。
4. batched matrix、0-size 合法 shape 和退化矩阵行为与 PyTorch 对齐。
5. 一阶 backward 通过 PyTorch 差分和有限差分。

### 3.3 DLPack 协议仍是受限子集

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
- `copy=True` 明确不支持。
- stream 参数通过保守全同步处理，没有细粒度 producer/consumer stream event 语义。
- DLPack versioned capsule 路径未作为主要协议实现。

这些限制不阻塞当前连续 tensor 的 TensorCircuit 示例，但阻塞更广泛的 PyTorch 互操作 parity。

核心验收：

1. NumPy/CuPy/PyTorch 的 CPU/CUDA 双向 round-trip。
2. ownership、未消费 capsule、重复消费和源 tensor 提前释放均无泄漏或 use-after-free。
3. 明确定义非连续输入是支持 stride、显式 copy，还是稳定 fail-fast。
4. `copy`、`dl_device`、`max_version` 和 stream 参数符合选定 DLPack 版本。
5. 多 GPU device id 和跨 stream 读写无全局设备误判。

### 3.4 函数级 compile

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

### 3.5 sparse 的范围与批处理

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

## 4. 尚未判定为核心问题的验证项

以下能力已有核心实现或可在插件组合，当前缺的是系统 parity 证据。发生失败前不应直接归因于 Jittor：

- `eigvalsh`、`solve` 的 complex/batched backward
- complex inverse trigonometric/hyperbolic 的 branch cut 和梯度
- 多 `argnums`、pytree、`has_aux` 的 grad/value-and-grad/VJP
- complex jacfwd/jacrev/Hessian
- random state、cond/switch 的 eager 边界
- 多 GPU per-tensor migration
- SVD truncation policy

处理流程：先增加 PyTorch 隔离进程差分；确认最小失败；读取对应 Jittor 源码；能在插件修复则留在插件，只有涉及核心模型或 kernel 才提交 Jittor issue。

## 5. 给维护者的问题优先级

建议按以下顺序反馈或推进：

1. `BatchedVar` 与 `gradfunctional` 的组合语义。
2. complex wide reduced QR 及 backward。
3. DLPack 非连续/copy/stream 协议边界。
4. 函数级 compile。
5. 由实际 TensorCircuit workload 驱动的 batched sparse 扩展。

其中第 1 项是当前唯一会直接阻止插件启用原生 PyTorch 风格 transform composition 的核心问题。其余能力都有正确性 fallback、受限子集或明确 fail-fast，可以与插件的 PyTorch 语义差分并行推进。

## 6. 反馈模板要求

每个 Jittor issue 应至少包含：

- 精确 Jittor commit 和 CPU/CUDA profile
- 不依赖 TensorCircuit 的最小 Jittor 复现
- 实际输出或 traceback
- PyTorch 对应行为和允许容差
- 涉及的 Jittor 源码文件/symbol
- 建议验收测试，不预设未经验证的根因

插件层不得通过 silent dtype downgrade、silent CPU fallback、silent device no-op 或全局 shape 归一化掩盖核心问题。
