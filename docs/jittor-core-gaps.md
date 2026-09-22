# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

状态：refactor-2.0 定向复验后的未闭合问题；不代表全量接口审计

更新日期：2026-09-22

基线：`514flowey/jittor` 的 `refactor-2.0@f3481766`，加回迁提交 `94b3642c` 及本地 native vmap 修补 `7575cf92`。裸上游提交不自动具备修补后的能力；补丁与验证范围见 [development-plan.md §3.9–3.10](development-plan.md)。下文区分源码核对、实测结果和后续验收条件。

核心通用门禁尚未全通过：native 的调度顺序及存活对象计数断言仍有失败，独立进程的 `relu_memopt` 也未通过，完整原因未定位。隔离结果见 development-plan.md；不将计数超阈值直接断言为内存泄漏，也不将本清单视为完整门禁验收。

本轮设备名为 NVIDIA L20Z；NVML/`nvidia-smi` 报告 compute capability 8.9，但实际加载的 CUDA Driver API 报告 9.0，Jittor 据此生成 sm90 构建。运行时证据与该环境绑定，不仅凭设备名推定物理架构，也不直接替代旧机器的验收。源码路径均相对同级 `jittor/` 仓库；插件路径另行注明。

## 1. 边界与记录口径

本文只记录阻碍 JittorBackend 对齐 TensorCircuit PyTorchBackend 的未解决核心问题。已闭环的问题及完整验收记录放在 `development-plan.md`，不在这里保留修复历史。

以下不算核心阻塞：插件缺少薄包装或差分测试、可由现有可微原语正确组合的算法，以及 PyTorchBackend 自身未实现的接口。只有涉及 dtype、计算图、batching rule、kernel、device、allocator 或生命周期，或插件只能通过错误降精度、不可接受的 host round-trip/densify/逐样本循环才能实现时，才升级为核心问题。

优先级：P0 为当前 complex64 beta 的直接迁移/正确性阻塞；P1 为其他数值错误及必要能力缺口；P2 为原生性能与扩展合同。同级按 TensorCircuit 工作流影响排序。源码核对与实测证据分开记录，不将旧失败冒充为新基线运行结果。

## 2. 当前未闭合清单

| 优先级 | 问题 | 当前证据 |
| --- | --- | --- |
| P0 | complex128 未注册，连带阻塞部分 complex64 门构造 | CPU 已复现 `Circuit.ry` 的 complex128 中间常量转换失败 |
| P0 | complex64 SVD 联合重构损失的一阶梯度错误 | 本轮回迁后原生 CPU/CUDA strict xfail 均确认数值错误 |
| P1 | SGD 非零 dampening 规则 | 本轮 CPU 已复现 |
| P1 | native vmap 的普通 broadcast 与剩余变换组合 | CPU 的隐式/显式插轴 broadcast 均失败；部分算子仍缺 batching rule |
| P1 | DLPack 与原生 stride、空 buffer、输入校验衔接 | CPU/CUDA 非连续 slice 的 copy=False/True 导出均错误；null 空 CUDA buffer 丢失导出设备元数据 |
| P1 | CUDA float64 uniform、float32/64 normal 非零 RNG checkpoint 重放 | 本轮各 65536 个样本全部不匹配；float32 uniform 对照通过 |
| P1 | 复数 linalg 与通用 numpy_code 回调链高阶 AD | 不透明 backward 链仍存在 |
| P1 | sparse COO 元数据接口与构造校验迁移遗漏 | CPU 构造级探针确认三个接口缺失、四类非法输入未拒绝；不执行非法输入的稀疏运算 |
| P2 | 函数级 compile/图缓存合同 | vcompiler 已退役且无直接替代 |
| P2 | sparse 设备内 coalesce 与矩阵批处理范围 | host coalesce 和二维矩阵限制仍存在 |

## 3. 需要继续处理的问题

### 3.1 complex128 原生 dtype 的迁移缺口

优先级：P0；既阻塞 complex128/high-precision，也阻塞部分 complex64 线路的门构造，不代表所有 complex64 路径都不可用。

Owner：`src/type/nano_string.{h,cc}`、`complex_compute.h`、`complex_op_type.cc`、`src/bindings/pyjt/numpy.cc`、`py_converter.h`、`src/core/var_holder.h`，以及 `python/jittor/nn/functional/complex.py`、`nn/legacy_complex.py` 和 linalg bridge。

当前 `FOR_ALL_NS` 只注册 `complex64`，NumPy `NPY_CDOUBLE` 在 `numpy.cc` 仍映射 `ns_void`，复数 codegen 也只覆盖 complex64。不能因为 NumPy/CuPy 或插件接受字符串 `complex128` 就认为原生 Var 支持该 dtype。

CPU 已复现 `tests/test_native_vmap.py` 的参数化线路失败：`tc.Circuit.ry` → `gates.array_to_tensor(_i_matrix, _y_matrix)` → `backend.convert_to_tensor` 先按 NumPy complex128 常量创建 Var，再计划 cast 到全局 complex64；创建阶段即因 dtype 未注册失败。裸 `tc.Circuit(1).ry(0, theta=0.2)` 也经过这条路径，与是否启用 native vmap 无关。不得通过插件无条件将 complex128 输入转成 complex64 来掩盖它。

旧 `7609dab5` 是可供对照的功能来源，不适合整 commit cherry-pick：旧目录、dtype 位域、标量表示、兼容层和重构后的 storage/绑定边界均需重新核对。应按现 owner 移植 registry、promotion、kernel、NumPy bridge、标量转换、view/cast 与 AD，再单独验证 linalg bridge；只补注册名不构成支持。

验收至少包含无损 NumPy 往返、真实 16-byte dtype、混合精度 promotion、CPU/CUDA 基础运算与梯度、标量 `.item()`、complex64↔complex128 cast 的值及梯度，以及分解/求解的 high-precision 差分。不得 silent cast 到 complex64。

### 3.2 complex64 SVD 联合相位项

优先级：P0；影响分解梯度、MPSCircuit 截断及已依赖复数谱分解的 complex64 路径。

Owner：`python/jittor/linalg/complex.py::complex_svd`、`linalg/decompositions.py`，以及 `src/ops/composite/numpy_code_op.cc` 的多输出 cotangent 合同。

旧 `32001665` 的 complex SVD 公式不能直接当作完整修复：它对 U/Vh 分支的投影分别乘 `1-eye`，删除全部对角项。U、S、Vh 联合参与重构损失时，成对相位自由度不等于可以删除输入矩阵的相位方向梯度。当前回归用非退化复矩阵 `A`、复权重 `P` 验证 `loss=Re〈(U*S)@Vh,P〉`，正确输入梯度应为 `P`。原生 CPU/CUDA 均触发数值断言的 strict xfail；独立 PyTorch 参考最大误差约 `5.96e-7`。分别验证奇异值或 `abs(U/Vh)**2` 的损失不足以覆盖此项。相关回归是核心 `tests/linalg/test_complex_spectral_gradients.py`。

修复应核对复数 SVD 联合 cotangent 的相位项与多输出回调组合，不通过冻结 U/Vh、只求 S 梯度或降为实数规避。验收覆盖 square/tall/wide、batch、complex64、CPU/CUDA、独立有限差分或隔离 PyTorch，以及联合 reconstruction loss。高阶 AD 另见 §3.7，不因一阶回迁而关闭。

### 3.3 SGD 非零 dampening 的更新规则

优先级：P1；影响显式 dampening 的训练，不阻塞默认 dampening=0 配置。

Owner：portable 更新及状态初始化在 `python/jittor/optim/algorithms/sgd.py::{sgd_update,SGD}`；CUDA fused 在 `backends/cuda/kernels/optim/fused_sgd_cuda.py`；ACL 入口在 `backends/acl/kernels/ops/fused_sgd_op.py`，算子及执行在 `src/ops/composite/fused_sgd_op.cc`、`backends/acl/kernels/native/fused_sgd_op_acl.cc`；FSDP 分片调用在 `compat/fsdp2/optimizer.py::_sgd_update_for_param`。

本轮 CPU 已复现。当前只在 `momentum==0 and dampening==0` 时走无动量直接更新；其他情况执行 `velocity = momentum*velocity + dp*(1-dampening)`，buffer 又从零初始化。因此无动量时错误缩放梯度，首次有动量更新也错误应用 dampening。

源码确认 CUDA/ACL fused 也实现该带 dampening 的 velocity 公式，FSDP 复用 `sgd_update` 并可从零初始化分片 buffer；这些路径未在本轮独立实测，不能只修 portable 就宣布闭环。

复现：`python tools/probe_core_enhancements.py --case sgd_dampening --device cpu`。初始 `p=1`、固定梯度 2、`lr=0.1,dampening=0.2`：

| momentum | Jittor 三步参数 | PyTorch 对应规则 |
| --- | --- | --- |
| 0 | 0.84, 0.68, 0.52 | 0.8, 0.6, 0.4 |
| 0.8 | 0.84, 0.552, 0.1616 | 0.8, 0.48, 0.064 |

验收：无动量忽略 dampening；首个有效梯度直接初始化 momentum buffer；后续更新、weight decay、多参数组和 checkpoint 正确；默认 SGD/Nesterov 不回归。CPU portable、CUDA fused 开/关、ACL 和 FSDP 各自与隔离进程中的真实 PyTorch oracle 对齐，不能以 Jittor Torch 兼容层、fused 对 portable 的自比或直接抄实现公式替代独立参考。插件不通过修改传入梯度猜测核心 buffer 状态。

### 3.4 native vmap 的普通 broadcast 与剩余变换组合

优先级：P1。

Owner：`python/jittor/vmap.py`、`python/jittor/autograd/functional.py`；可选 Torch 别名由 `compat/torch/installers/numerical/complex.py` 拥有。

普通 broadcast 的 batching rule 仍有批轴映射错误，CPU 独立探针已复现：

```python
x = jt.ones((2, 4))
out = jt.vmap(lambda row: jt.broadcast(row, (3, 4)))(x)
```

预期 shape 为 `(2,3,4)`；实际在 shape inference 阶段因 2 与 3 不匹配而失败。显式 `jt.broadcast(row, (3,4), [0])` 同样失败。`_apply_broadcast` 把已有的 batch 轴也放入 `bcast_dims`，而原生 BroadcastToOp 的该参数表示新插入轴；现有 batch 轴不应再计为插入轴。旧 `063531e5` 的 helper 同样如此，不属于 refactor-2.0 新引入的问题。

复现：`python tools/probe_core_enhancements.py --case vmap_broadcast --device cpu`。该普通算子路径应独立验收，不能由 vmap 输出包装的共享值测试替代。

其他未闭合合同：

- 双输入 `solve`、`cumsum`、sparse、自定义 `numpy_code` 尚无完整 batching rule；原矩阵接受前导 batch 不等于接受 BatchedVar。
- 首次调用才安装 patch，安装前保存的 linalg 函数引用可能绕开 batching dispatch。
- 可选 Torch 的 `real/imag` 别名仅识别 ComplexNumber/Var，不识别 BatchedVar；需与原生入口、张量属性分开验收，不能混用兼容模式的失败描述原生模式。
- 新增规则与 JVP/VJP/grad、嵌套 vmap、pytree/shared parameters 的组合需逐算子验证。

验收覆盖隐式广播、显式插轴、singleton 扩展、多层 batch、非默认批轴、输出 pytree 及一/二阶梯度。未支持路径稳定 fail-fast；插件默认 loop fallback 与显式 native 路径必须区分，不在执行失败后重跑可能有副作用的函数。

### 3.5 DLPack 与原生 stride、空 buffer、输入校验的衔接

优先级：P1；细粒度 stream 和非连续零拷贝为 P2 扩展边界。

Owner：`python/jittor/_core/var.py::from_dlpack`、`src/bindings/pyjt/dlpack.cc`、`src/core/{var.cc,var_holder.h,exec_runner.cc}` 与 `src/mem/allocator/foreign_allocator.*`。

本轮原生 CPU/CUDA 均复现非连续 slice 导出错误。当前缺口与验证边界如下：

- 原生 Var 已有 `storage_strides`，正步长 getitem 可生成非连续 view；但 `dlpack.cc::fill_dl_tensor` 固定导出 `strides=nullptr`，`resolve_export` 仅同步。显式 `copy=True` 也在 `make_materialized_copy` 按逻辑 `var->size` 连续复制，没有按 stride gather。本轮 CPU/CUDA 的 `export-slice` 在 `copy=False/True` 下均失败：shape 为 `[3,2]`，`storage_strides=[4,2]`、非连续，导出的 `capsule_strides=null`；消费者实际读到 `[[0,1],[2,3],[4,5]]`，预期为 `[[0,2],[4,6],[8,10]]`。CPU `export-transpose` 两种 copy 均通过，但其 `storage_contiguous=true`，不能证明非连续 stride 导出正确。零 stride 广播还可能使逻辑大小大于物理 span；本轮不运行可能越界的放大输入。
- 合法空 buffer 的执行结果检查已允许 `size==0`。非 null 空 CPU tensor 已通过往返，不代表所有空 tensor 都失败。CuPy `(0,3)` float64 的 null 空 CUDA buffer 本轮导入和同步成功，shape/dtype/device_id 保留；但 `location()` 为 `none`，`__dlpack_device__` 和导出均报 `dlpack: cannot export a Var with location none`。问题已收窄为设备元数据/空存储衔接，不能再写成 executor 拒绝空输入。`free_var` 的普通路径也仅在非空指针时调用 allocator，空外部 buffer 的 deleter 生命周期仍待验收。
- `from_dlpack_capsule` 在 `PyLong_AsLongLong(flat_len)` 后不检查 Python 异常，随后继续消费 capsule 和做地址偏移。必须在构造 Var、偏移计算及 ownership 转移前拒绝非法 shape/stride/span 和整数溢出。CuPy 13.6.0 的负 stride 导出缺陷属于生产端，不能替代消费者自己的校验责任。
- 另有两项旧有 deleter 风险，仅源码确认，未执行危险用例：`dlpack.cc` 的版本不兼容分支先调用 producer deleter，再读取 `managed_v->version.major` 生成错误信息，存在释放后读取风险；导入后的 `fire_deleter` 对两个 capsule 版本均无条件调用回调，但同目录 `dlpack.h` 明确允许 deleter 为 NULL。应先保存报错所需字段、调用前判空，并独立验收失败消费语义及恰好一次释放。
- 非连续导入仍是 flat-span 加设备内 gather，并在 `from_dlpack` 返回前 `sync()`；它是独立复制，不是共享原生 view。问题是 DLPack 尚未接上已有 stride 模型，而不是核心完全没有 stride 模型。
- 导出接受但不使用消费者 stream；导入通过 `backend_synchronize` 保守同步设备。尚无细粒度 stream-event 合同。

安全复验：`python tools/probe_refactor_interop.py --case export-slice --device cpu --copy false`，再分别运行 `--copy true`、`export-transpose`、`empty`；CUDA 在完整 profile 中用 `--device cuda` 启动独立进程。工具只使用合法小尺寸输入，不向当前未校验实现注入 oversized span。

验收覆盖值/shape/dtype/device、`copy=False` 别名或明确拒绝、`copy=True` 独立存储、空 buffer 恰好一次 deleter、消费前校验、跨 stream 和多 GPU。上述最小探针不等于完整合同验收。

### 3.6 CUDA RNG checkpoint 与 lazy/设备合同

优先级：P1；lazy/设备/变换扩展为本节 P2 边界。

Owner：`src/runtime/random_generator.{h,cc}`、`src/ops/composite/random_op.cc`、`backends/cuda/kernels/curand/curand_random_op.cc`、`backends/cuda/libraries/curand/src/curand_wrapper.cc` 与 `python/jittor/vmap.py`。

本轮已在真实 CUDA 复现：独立 generator seed=59，连续采样 65536 个元素并逐次同步；保存第一次采样后的非零 state，比较“自然继续采样”与“恢复 state 后采样”的真实数组。float64 uniform、float32 normal、float64 normal 均 **65536/65536 不匹配**，最大差分别约 0.9986、6.6103、6.7513；float32 uniform 对照逐项一致。四组的最终 state 字符串全部相同，因此只验字符串或从 seed 重放会漏掉错误。

当前源码对 uniform 的 float32/64 都按输出 `num` 推进 offset，normal 偶数长度按 `num/2` 推进，再通过 `curandSetGeneratorOffset` 恢复。已测结果说明当前状态表示/恢复路径不能重建相同序列；具体 offset 单位、分布内部状态和流同步的完整因果仍需隔离核对，不能预设乘二就是完整修复。重构已改变 normal 奇数尾项和 offset 路径，也不能将旧分布/长度覆盖直接迁移。插件 `tests/test_native_random.py::test_native_large_nonzero_state_restore` 保留三种失败组合的 CUDA strict xfail；默认 NumPy Generator 不依赖此路径。

其余尚未闭合的源码合同：

- random op 构图时持有共享 generator state，执行时才推进；`get_state` 只序列化现有状态，没有物化待执行图。同一 generator 多个 lazy draw 的顺序与保存/恢复交错需要明确合同。
- `RandomGeneratorState::set_state` 更新内部 `device_id`，外层 `device_str` 不同步；已经创建的 CUDA generator 也没有在此重建到另一设备。跨设备状态导入应明确定义或提前拒绝。
- 独立 generator 与 native vmap 的 randomness、嵌套变换及图重放组合尚待覆盖。

验收覆盖 float32/64、uniform/normal、奇偶和跨长度混合、非零 checkpoint、真实设备编号、源 generator 释放与全局流隔离。不得用小 shape/seed 重放代替大样本非零状态测试。

### 3.7 复数 linalg 与通用 numpy_code 回调链的高阶 AD

优先级：P1；独立于 §3.2 的一阶梯度迁移。

Owner：`python/jittor/linalg/{complex,decompositions,solving,_helpers}.py`、`src/ops/composite/numpy_code_op.cc::NumpyCodeOp::grad` 与 `src/ops/unary_op.cc::UnaryOp::grad`。

复数 inv/QR 仍进入 ComplexNumber/NumPy-CuPy 回调链，SVD/eigh 的一阶回迁也没有自动提供 backward-of-backward。`NumpyCodeOp::grad` 对没有继续注册 backward 的回调明确报错。真实设备上的 CuPy 回调同样可能不透明，不能将此问题统一归因为 CPU round-trip。

修复需以可微原语表达 backward，或明确定义更高阶 callback，分别验证 real/complex、多输出和 batch。complex64↔complex128 精度转换的 AD 也需随 §3.1 单独补齐；当前 complex unary cast 分支只对目标实 dtype 明确返回梯度，cast batching 通过不证明跨复数精度梯度可用。

验收是每个宣称支持算子的 gradgradcheck，以及 JVP/VJP/vmap/Hessian 组合；不把实数 inv/solve/QR 的高阶结果外推到复数分支。重根/零奇异值等数学不可微边界需明确，与实现缺失分开。

### 3.8 sparse COO 元数据接口与构造校验的迁移遗漏

优先级：P1；接口正确性与非法输入拒绝，独立于设备内 coalesce 性能。

Owner：`python/jittor/sparse/coo.py::SparseVar`；CSR 对照在 `python/jittor/sparse/csr.py::SparseCSR`。

相对旧 `063531e5` 存在迁移遗漏，CPU 构造级独立探针已确认：

- COO 缺少原有 `.nnz`、`.dtype` 和 `is_sparse()`，CSR 仍保留这些接口。插件 `backend.dtype` 直接读取 `.dtype`，不能用稠密化补偿元数据缺失。
- 构造器仅检查输入类型，未保留 `indices.ndim==2`、`indices.shape[0]==len(shape)`、values/indices 的 nnz 一致及整数索引 dtype 校验。插件只检查 COO 索引外形，不能替代核心公共构造器的完整校验。

复现：`python tools/probe_core_enhancements.py --case sparse_contract --device cpu`。探针使用 float32 values；合法 COO 的三个元数据入口均报 `AttributeError`，四类非法输入均完成构造而未抛异常。探针不物化非法稀疏对象，不调用其 gather/scatter，不能据此声称 CUDA kernel 已复验。

可先恢复上述接口和消费前校验；验收覆盖合法/zero-nnz COO 的元数据、CPU/CUDA dtype/device 保持和 COO→CSR 往返，以及非法 rank、坐标维数、nnz 和索引 dtype 的即时拒绝。非法输入测试停在构造阶段，不执行可能越界的 gather/scatter。

### 3.9 函数级 compile/图缓存合同

优先级：P2；不阻塞 eager correctness。

Owner：原生图执行及公开 compile API；可选 Torch 门面在 `compat/torch/installers/compiler.py`。

`refactor-2.0` 已刻意移除 `jittor.vcompiler`。`docs/releases/2.0.md` 明确说明其静态图装饰器没有直接替代品，因此当前不是补上旧 `cuda_fp16.h` 依赖就能恢复的 CPU 构建问题。可选 Torch 的 `compile` 仍返回 eager callable，不能描述为默认原生 `jt.compile` 已支持函数编译。

插件 `jit_compile=False` 返回原函数，显式 `jit_compile=True` 仍 fail-fast。后续需要稳定的函数 trace/cache、static arguments、shape/recompile、随机状态和 grad/vmap/control-flow 合同，并以 TensorCircuit expectation/value-and-grad 验收；算子级 JIT 或 no-op wrapper 不等于函数级 compile。

### 3.10 sparse 的设备内 coalesce 与矩阵批处理范围

优先级：P2；由实际 Hamiltonian/稀疏模拟 workload 决定扩展顺序。

Owner：`python/jittor/sparse/{coo,csr}.py`。

- SparseCSR、spmm、COO coalesce/to_csr 仍限制二维矩阵；不要扩大为 COO 不能存储高维坐标或 to_dense 不支持高维。
- `_CoalesceCOO.execute` 将 row、col、values 全部取回 NumPy 做 unique/add.at，不只是同步动态 nnz 标量；需要设备内去重归约及动态 shape 合同。
- CSR 转换已使用原生 argsort/searchsorted/index_select；SpMM 复用 COO gather/scatter，不应仍按旧 SciPy/CuPy owner 诊断，也不应直接移植旧 CUDA row-expansion 补丁覆盖新实现。

验收包括重复索引、zero-nnz、空行、非方阵、大 shape 不 densify、values/RHS 梯度、dtype/device 保持，以及 batched sparse 的明确 layout 合同。CUDA coalesce 的 host 计算不能冒充设备内实现。

## 4. 反馈与关闭条件

按 §3 的 P0/P1/P2 顺序推进。每个 issue 或关闭结论记录精确 commit 与未提交改动、真实 CPU/CUDA profile/硬件、独立最小复现、实际输出/traceback、参考值/容差、对应 owner，以及验收范围和未覆盖项。

本地补丁、上游报告、源码中有实现、strict xfail、环境 skip 都不等于验收通过。确认关闭后从本文删除问题，将证据留在 `development-plan.md`；不得通过 silent dtype downgrade、CPU fallback、device no-op 或全局 shape 归一化掩盖核心问题。

尚未覆盖且没有确认缺陷的测试扩围列在 `development-plan.md`，不作为本清单中的已知核心问题。
