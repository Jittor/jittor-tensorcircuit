# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

状态：当前问题清单

更新日期：2026-09-06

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

CUDA MPSCircuit measure/sample 被 lazy tensor-index 优化图中的输入生命周期异常阻塞，是当前 complex64 CPU/CUDA beta 的直接核心阻塞；导致输入失效的具体路径尚未完成因果定位。

其他剩余问题是 CUDA 多行 cumsum 的数值正确性、SGD 非零 dampening 更新规则、native vmap 的算子覆盖、`numpy_code` 高阶 AD、DLPack 非连续输入与 stream 语义、CPU 函数图缓存可用性、独立设备内 RNG、不同 profile 的共享配置非原子读写，以及 sparse 矩阵操作的批处理和设备内 coalesce。partial/unverified 项应先完成插件差分；只有出现可复现的核心失败后再升级为 Jittor issue。

## 3. 需要 Jittor 核心处理的问题

排序规则：P0 为直接阻塞当前 beta 的崩溃/正确性问题；P1 为其他已复现的数值错误及核心变换、互操作能力缺口；P2 为原生性能、构建可靠性和扩展功能。同级按当前 TensorCircuit 工作流影响排序。

### 3.1 CUDA MPSCircuit measure/sample：lazy 索引依赖生命周期

优先级：P0；直接阻塞 complex64 CPU/CUDA beta

影响接口：带 tensor index 的 `getitem`/`setitem`，以及 MPSCircuit 在 CUDA 上的逐位 `measure` 与 `sample`。

源码位置：

- `jittor/python/jittor/src/ops/getitem_op.{h,cc}`
- `jittor/python/jittor/src/ops/setitem_op.{h,cc}`
- `jittor/python/jittor/src/var_slices.h`
- `jittor/python/jittor/src/fused_op.cc` 与 `opt/var_relay.cc`

当前证据与未闭环部分：

TensorCircuit MPSCircuit 的 CUDA 测量会构造 `ps[outcome]`、`basis[outcome]` 和后续矩阵分解组成的 lazy graph；此前隔离复现记录了物化最终 outcome 时，`GetitemOp::jit_prepare` 在 `_inputs.size() == 0` 的状态下被再次调用并触发进程级 segfault。

2026-09-06 重新核对 `compiler.py:498-506` 和生成的 `gen/jit_op_maker.h`：`make_getitem`/`make_setitem` 会遍历 `VarSlices`，并通过 `add_inputs(svars)` 登记 tensor slice，故不能把“构造时未登记输入”当作已确认根因。`var_relay.cc:66-84` 会在准备 JIT 后剔除部分输入，`GetitemOp::jit_prepare` 则无空输入保护；这构成后续排查线索，但尚未证明哪一次优化或重放使该 MPSCircuit 图失效。本轮未重新执行可能崩溃的 CUDA MPS 测量。

隔离 pytest 已稳定复现：第一次物化 `circuit.measure` 的 outcome 时，Python 栈进入 `backend.numpy`，原生栈在 `jittor::GetitemOp::jit_prepare(jittor::JitKey&)` 崩溃，随后进程以 SIGABRT/exit 134 退出。因此该路径继续跳过，不能作为可用能力宣称。

后续需跟踪同一 op 在 fusion/relay、反向构图和 JIT 重放前后的输入边、slice 映射及存活状态，找到从合法图变成空输入图的具体转换；据此修复输入保留或重映射合同，不能仅凭首次注册输入提出补丁。同时应在非法状态提供可诊断的 fail-fast，避免进程级 segfault。

核心验收：

1. 不插入 `.sync()`/`.numpy()`，MPSCircuit Bell state 的 CUDA `measure(..., with_prob=True)` 返回 `[0,0]` 或 `[1,1]` 及概率 0.5。
2. 同一线路批量 `sample(format="sample_bin")` 保持 Bell correlation，且结果驻留 CUDA。
3. 0-D、rank-1 和 broadcast tensor index 的 getitem/setitem 在 CPU/CUDA lazy graph 中均不崩溃。
4. 与 matmul/QR、stack、cast 和反向图组合后输入边与 slice Var 生命周期有效。
5. 不通过强制 host round-trip 或每次索引全局同步实现。

### 3.2 CUDA float64 多行 CUB cumsum 的数值正确性

优先级：P1；原生基础算子静默返回错误结果

影响接口：当前 sm90 构建的 CUDA float64 `jt.cumsum` 多行路径及其梯度，间接影响采用该原语的 backend 归约与高阶 AD；其他架构尚未验证。

源码位置：`jittor/python/jittor/misc.py::{cub_cumsum,cumsum}` 与 `extern/cuda/cub/ops/cub_cumsum_op.cc`。

独立进程复现：完整 GPU profile 下执行 `python tools/probe_core_enhancements.py --case cumsum --device cuda --real-dtype float64`。输入 `[[2,0.2],[0.2,1.5]]` 沿末轴累加，当前得到全零，正确前向应为 `[[2,2.2],[0.2,1.7]]`。对输出平方和求导，一阶应为 `[[8.4,4.4],[3.8,3.4]]`，再对梯度和求导应为 `[[6,4],[6,4]]`，当前也均错误。该独立复现没有前置 linalg 异常图，因此不是只能归因于前例失败污染。

当前 sm90 构建已闭环定位：多行 `BlockScanKernel<double>` 每线程使用 91 个寄存器，代码固定每块 1024 线程，需求 93184 超过设备单块 65536 的寄存器上限。`--pre-sync --cuda-errors` 在第一次输出同步后从同一 CUDA runtime 取得错误 701：`too many resources requested for launch`。核心没有检查该 launch 错误，因而读出未写入的缓冲区（独立进程中为零，复合进程中也可能是前例残留值）。

对照中 float32 `(2,2)` 多行内核使用 56 个寄存器/线程并通过；float64 一维长度 4 使用不同的 `DeviceScan`，也通过前向与两阶导数。完整 4096 列和 `no_fuse`/预同步均不能修复 float64 多行失败，因此该问题不是仅短行参与条件、融合或前例异常污染。修复需依据 kernel 资源用量调整线程配置并检查 launch 错误，验证不同架构/编译器配置。短行 collective 参与条件仍是单独需覆盖的边界，不能据此代替已确认的资源超限原因。插件已采用设备内可微扫描 fallback 绕过，但不能因此把原生 CUB 路径标记为通过。

核心验收：float32/64 的一维、多行、不同轴和短行/跨 tile 长度均通过前向与一阶、二阶解析检查；检查 CUDA launch 错误，不能读出未写入的输出缓冲区；不通过降 dtype 或 host round-trip 修复。

### 3.3 SGD 非零 dampening 的更新规则

优先级：P1；影响显式配置 dampening 的训练正确性，不阻塞当前已验收的默认配置

影响接口：`jt.optim.SGD` 及使用原生 optimizer factory 的 TensorCircuit optimizer adapter。

源码位置：`jittor/python/jittor/optim.py::SGD.step`，以及 `torch_compat.py` 安装的 `_step_torch_closure`。

当前机制：`optim.py:345` 每步都执行 `v = momentum*v + (gradient + weight_decay*p)*(1-dampening)`，并以零初始化 momentum buffer。这样既会把首次动量更新缩小，也会在 `momentum=0` 时错误应用 dampening。兼容 wrapper 转调同一原生 step，并没有补充这两条 PyTorch 更新规则。

纯核心复现（不经过插件）运行 `python tools/probe_core_enhancements.py --case sgd_dampening`。初始 `p=1`，每步 `optimizer.step(2*p)`，传入线性损失使梯度恒为 2，`lr=0.1, dampening=0.2`：

| momentum | 当前 Jittor 三步参数 | 隔离 PyTorch 三步参数 |
| --- | --- | --- |
| 0 | 0.84, 0.68, 0.52 | 0.8, 0.6, 0.4 |
| 0.8 | 0.84, 0.552, 0.1616 | 0.8, 0.48, 0.064 |

插件不通过修改梯度或猜测原生 buffer 初始化状态修补此算法；当前保留明确记录的原生语义。核心验收需覆盖无动量时忽略 dampening、首个有效梯度直接初始化 momentum buffer、后续更新、多参数组与 checkpoint 恢复；默认 dampening=0 的 SGD/Nesterov 不得回归。

### 3.4 native `vmap` 的 TensorCircuit 算子覆盖不完整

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

缺口是逐算子 batching rule，而不是 vmap/JVP/VJP 完全不可组合。当前 CPU `vmap(qr)`、`vmap(inv)` 和 `vmap(cumsum)` 仍在 `BatchedVar` 传入 `numpy_code` 的 `vector<VarHolder*>` 时抛可捕获 RuntimeError。linalg、sparse、自定义 op 与完整 pytree 的覆盖还不足，限制了 TensorCircuit 实际函数的 native vmap 使用范围。可运行 `tools/probe_core_enhancements.py --case vmap` 复核失败边界。

插件当前处理：

默认继续使用 pytree-aware Python loop 后 stack，维持已覆盖 eager 工作流的语义；未验证的 batch/输出结构等边界仍需测试。原生 vmap 只在已验证的核心算子子集内使用。

核心验收：

1. TensorCircuit 实际进入 vmapped 函数的 linalg、sparse 和自定义 op 有 batching rule，未支持路径稳定 fail-fast。
2. 新增 batching rule 的 `vmap(jvp(f))`、`vmap(vjp(f))`、`vmap(grad(f))` 和 `grad(sum(vmap(f)))` 与逐样本/PyTorch 参考一致。
3. 新增规则覆盖多输入/输出、pytree、共享参数、complex64/128 和 nested vmap，不产生 silent detach、重复求和或 seed shape 错误。

### 3.5 `numpy_code` 高阶 AD 的可微性

优先级：P1

影响接口：所有带自定义 backward 的 `numpy_code` 算子；TensorCircuit 直接相关的包括 `inv`、`det`、`solve`、`qr`、`svd`、`eigh`、`cumsum` 与 `jacrev`/Hessian/嵌套 VJP 的组合。

源码位置：

- `jittor/python/jittor/linalg.py`、`misc.py`：基于 `jt.numpy_code` 的 forward 和解析 backward
- `jittor/python/jittor/src/ops/numpy_code_op.cc::NumpyCodeOp::grad`
- `jittor/python/jittor/test/_internal/opinfo/definitions/linalg.py` 与 `reductions_extra.py`

当前机制：

采用 `numpy_code` 的路径在 CPU 上由 NumPy、CUDA 上由 CuPy 执行，因此 CUDA 主路径不一定是 host round-trip；其解析 backward 本身仍通常没有继续注册 backward，二阶求导会抛出 RuntimeError。CPU 原生 `jt.linalg.inv/solve` 与 `jt.cumsum` 已在当前基线逐项复查，一阶可执行，二阶均在 `numpy_code_op.cc:101` 以缺少 backward 报错，不再是原生崩溃。要对标 PyTorch 高阶 AD，仍需用可微 Jittor 原语或继续定义 backward-of-backward。原生 `jt.cumsum` 必须区分设备路径：CPU 使用 `numpy_code`，CUDA 使用 CUB，不能仅根据 CPU 结果判定 CUDA 同样缺失；插件现已使用独立的可微扫描 fallback。

核心验收：

1. 对每个宣称支持高阶 AD 的算子分别通过 gradgradcheck。
2. real/complex、batched/unbatched 和多输出 factorization 都覆盖。
3. 与 `jvp/vjp/vmap` 的组合具有明确、可测试的支持矩阵，未支持路径继续稳定 fail-fast。

### 3.6 DLPack 协议仍是受限子集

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

### 3.7 独立、设备内的随机数生成器

优先级：P2（独立 generator 与性能）

影响接口：`set_random_state`、`stateful_randn`、`stateful_randu`、`stateful_randc`、implicit random API，以及 random 与 vmap/compile 的组合。

源码位置：

- `jittor/python/jittor/__init__.py`：`jt.random`、`jt.rand`、`jt.randn`
- `jittor/python/jittor/misc.py::set_global_seed` 与 `src/init.*`：全局 RNG seed/state
- `jittor/python/jittor/batch_transform.py`：vmapped random 的 ambient batch context
- `jittor/python/jittor/torch_compat.py`：轻量 `Generator` 兼容层

当前机制：

Jittor 原生 random 仍主要使用全局 seed；缺口是 generator 状态模型，不是 uniform/normal 缺少 float32/float64 内核。`torch_compat.py:1479` 的轻量 `Generator` 只保存 `_seed`，`set_state` 是 no-op；`:4289` 的 `_seed_from` 在每次传入 generator 时重置全局 seed，且不恢复原全局状态。

当前 CPU `--case rng` 已实测：同一个 generator 连续两次采样得到完全相同的数组；保存 seed=456 的状态、改为 789 后恢复，`initial_seed()` 仍为 789。因此它不能实现独立推进、真实状态恢复及隔离其他调用者的 RNG 合同。

插件使用 NumPy `Generator` fallback，因此每次采样仍有 host 生成/传输，不能表达 Jittor 原生设备 RNG、函数级 compile 或 native vmap 随机合同。它不阻塞当前 eager Circuit。

核心验收：

1. 两个 generator 使用相同 seed 产生相同序列，交错调用时状态彼此独立。
2. CPU/CUDA 上直接生成请求的 float32/float64、目标 device 和 shape，不经过 NumPy host sample；dtype 参数不得静默失效。
3. normal、uniform、categorical/multinomial 都可显式接收 generator。
4. generator state 可保存/恢复；重复运行和进程隔离行为明确。
5. 与 native vmap 的 `same/different` 策略及未来 function compile 组合时没有全局 seed 污染。

### 3.8 函数级 compile 的 CPU 可用性与统一合同

优先级：P2

影响接口：`jit(..., jit_compile=True)`，以及 AD/vmap/control-flow 的整函数优化。

当前机制：

插件 `jit_compile=False` 返回原函数，与 PyTorchBackend 默认行为一致；显式 `jit_compile=True` 仍 fail-fast。兼容层的 `jt.compile(f)` 目前也返回原函数，不能当成已实现的函数编译。

核心另有 `jittor.vcompiler.build/CachedGraph` 图缓存实现，不能笼统声称“没有函数图缓存”。当前 CPU profile 导入该模块时，`vcompiler.cc:38` 在 `HAS_CUDA` 保护外包含 `cuda_fp16.h`，导致缺少 CUDA 头而编译失败。CUDA profile 已能对 `x*x+x` 缓存并重放图，两组同 shape/dtype、不同值的输入结果正确，Python 函数只执行一次；但这不是 TensorCircuit compile 的完整验收。

需核心完善 CPU 可独立构建和运行的可移植性，以及对外明确的图缓存、同步与变换支持合同。真实线路、AD/vmap/random 组合以及插件接入目前仍需验证，不能在未复现失败前把这些全部归因为缺少核心实现。复查命令：`python tools/probe_core_enhancements.py --case vcompiler --device cpu`（或完整 GPU profile 下 `--device cuda`）。

这不是当前 eager correctness 的阻塞，但属于完整 PyTorchBackend 行为和性能对标的一部分。

核心验收：

1. 可编译 TensorCircuit expectation 和 value-and-grad 函数。
2. 定义 static arguments、cache key、动态 shape 和重编译规则。
3. 与 grad、vmap、random 和控制流组合时结果不变。
4. `jit_compile=True` 有可观测的 trace/compile cache，而不是 no-op。

### 3.9 不同 JIT profile 的共享配置竞争

优先级：P2；影响 CPU/CUDA 并行开发验证与多进程编译的可靠性

源码位置：`jittor/python/jittor_utils/__init__.py::home`，`jittor/python/jittor/utils/asm_tuner.py`。

即使 `JITTOR_HOME` 与编译缓存按 profile 分开，`home()` 仍统一读取 `~/.cache/jittor/config.json`。当环境中的 `JITTOR_HOME` 不同于文件记录时，源码直接 `open(..., "w")` 后 `json.dump`；没有跨 profile 的文件锁或原子替换。另一个进程可在截断与写完之间读到空文件。

本轮并发编译已实际触发：`asm_tuner.py:15 → jittor_utils.find_cache_path():345 → home():43 → json.load` 抛 `JSONDecodeError: Expecting value: line 1 column 1 (char 0)`，随后 `parallel_compiler.cc:361` 报编译失败。失败发生在编译子进程导入阶段，并未进入该 cumsum 测试的数值比较。

当前应串行不同 profile 的整个 JIT 编译阶段，不只是首次 `import jittor`。核心需使用跨 profile 的安全配置读写（如临时文件原子替换与必要锁），或避免显式环境变量覆盖反复修改共享默认值；验收应在不同 `JITTOR_HOME` 的 CPU/CUDA 子进程并发导入和编译时无损坏 JSON、无配置串用，并保留现有用户配置。

### 3.10 sparse 的矩阵操作范围与设备内 coalesce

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

1. P0：CUDA MPSCircuit measure/sample 的 lazy 索引输入生命周期（§3.1），直接阻塞 beta。
2. P1：CUDA float64 多行 CUB cumsum 数值错误（§3.2）。
3. P1：SGD 非零 dampening 更新规则（§3.3）。
4. P1：native vmap 缺失的 TensorCircuit 常用 batching rule（§3.4）。
5. P1：`numpy_code` 真正的高阶 AD 合同（§3.5）。
6. P1：DLPack 非连续输入与 stream 性能边界（§3.6）。
7. P2：独立、设备内的 stateful RNG（§3.7）。
8. P2：CPU 函数图缓存可用性与统一 compile 合同（§3.8）。
9. P2：不同 JIT profile 的共享配置非原子读写（§3.9）。
10. P2：由实际 TensorCircuit workload 驱动的 sparse 矩阵扩展与设备内 coalesce（§3.10）。

## 6. 反馈模板要求

每个 Jittor issue 应至少包含：

- 精确 Jittor commit 和 CPU/CUDA profile
- 不依赖 TensorCircuit 的最小 Jittor 复现
- 实际输出或 traceback
- PyTorch 对应行为和允许容差
- 涉及的 Jittor 源码文件/symbol
- 建议验收测试，不预设未经验证的根因

插件层不得通过 silent dtype downgrade、silent CPU fallback、silent device no-op 或全局 shape 归一化掩盖核心问题。
