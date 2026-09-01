# TensorCircuit 后端所需的 Jittor 核心能力

状态：历史清单，已按新基线补充勘误

日期：2026-09-01

面向：Jittor 核心维护者
验证基线：`514flowey/jittor@cc63603b`、TensorCircuit-NG 1.8.0、TensorNetwork-NG 0.5.1、PyTorch 2.5.1+cpu

## 0. 2026-09-01 基线更新

本文主体记录的是上一轮核心缺口分析。`514flowey/jittor` 合入相关改动后，以下能力已经解除原先的硬阻塞：真实 0-D `Var`、原生 `complex128`、复数 JVP/二阶自动微分、复数线性代数的主要前向与反向路径、原生 DLPack、per-tensor device migration、非 densify 的 rank-2 COO 稀疏乘，以及第一版原生 `vmap`。插件已开始接入这些能力。

当前最明确的新核心阻塞是变换组合：`jittor/python/jittor/gradfunctional/functional.py` 的 `_as_tuple` 不接受 `BatchedVar`，而后续 `detach/start_grad/stop_grad` 与 seed 构造也没有定义 batching 规则。因此 `vmap(jvp)`、`vmap(vjp)` 以及依赖它们的原生 `jacfwd/jacrev` 组合尚不能安全启用。插件目前保留 pytree-aware Python 循环作为正确性 fallback；这不是性能型 `vmap`。

仍需单独处理或扩大验证的边界包括：wide complex QR / tall complex RQ、函数级 `jit_compile=True`、DLPack 非连续 tensor 与外部 CUDA stream、完整 sparse API/高阶 sparse、复杂 pytree AD 组合，以及 `schur/special_jv/eigs/gmres` 等高级接口。下文凡写作“当前未支持”的 `complex128`、DLPack、per-tensor device、复数 JVP 等结论，均应视为旧基线历史记录，由本节取代。

## 1. 目的与判定标准

`jittor-tensorcircuit` 的长期目标是对齐 TensorCircuit 的 PyTorch 后端。能力矩阵有 177 个合同方法。本轮开始时有 60 个方法属于“PyTorch 有具体实现、Jittor 插件仍落到抽象 stub”；补齐现有 Jittor 原语可实现的接口后，该数字已降到 2，均为 DLPack。初始的 60 个差距不能解释成 60 个 Jittor 核心缺陷：大多数是插件适配工作。

本文只把满足以下任一条件的工作归入 Jittor 核心：

1. Jittor `Var`、dtype、自动微分、设备或内存模型无法表达目标语义。
2. 正确实现必须修改 Jittor 的算子、codegen、反向图、CUDA/CPU kernel 或对象生命周期。
3. 插件只能通过 NumPy/CuPy host round-trip、逐样本 Python 循环或 densify 得到结果，无法达到后端应有的可微性、设备语义或复杂度。

如果一个接口能用现有 Jittor 原语正确实现，即使插件尚未实现，也归入插件层。性能型原生算子另列为“核心增强项”，不与正确性硬阻塞混淆。

下文源码路径均相对于当前工作区根目录。

## 2. 插件层可以完成的接口

这些工作不要求修改 Jittor 核心。实现时仍需逐项验证 value、dtype、shape、device、gradient 和错误语义。

| 类别 | TensorCircuit / TensorNetwork 接口 | 可用的 Jittor 基础 | 插件工作 |
| --- | --- | --- | --- |
| 数学与激活 | `acos`、`asin`、`atan2`、`tanh`、`sigmoid`、`relu`、`softmax` 等 | unary/binary op、`jt.nn` | 薄包装并对齐 axis、dtype 和复数拒绝语义 |
| 聚合与排序 | `min/max`、`argmin/argmax`、`sort/argsort/top_k`、`all/any` | reduce、argsort、topk | 对齐 axis、keepdims、索引 dtype 和稳定排序 |
| 索引与 shape 操作 | `where`、`scatter`、`repeat`、`searchsorted`、`onehot`、`cumsum`、`meshgrid` | `jt.where`、reindex/setitem、reshape/concat | 组合实现并测试 0-D 与零长度维度 |
| 基础线性代数 | `solve`、`cholesky`、`eigvalsh`、`det`、`inv` | `jt.linalg` | 薄包装；复数反向能力按第 3.4 节单独限制 |
| TensorNetwork 语义 | broadcast、SVD 截断选择、`eps`、serialize/deserialize | reshape、切片、NumPy 序列化 | 截断策略和协议属于插件逻辑；不得静默降精度 |
| 一阶反向 AD | `grad`、`value_and_grad`、`vjp` | `jt.grad`、`jt.gradfunctional.vjp` | 补多 `argnums`、pytree、`has_aux` 和 Wirtinger 语义 |
| 实数前向 AD | 实数 `jvp/jacfwd` | `jt.gradfunctional.jvp` | 适配 TensorCircuit 签名；复数路径见第 3.3 节 |
| 随机数 | stateful/implicit random API | Jittor random op 或 NumPy Generator | 先完成 eager 可复现语义，明确 key/state 生命周期 |
| eager 控制流 | `cond`、`switch`、`scan` | Python 分支和循环 | 实现 eager 合同并明确不是图内控制流 |
| pytree 与优化器 | tree utilities、optimizer adapter | Python 容器、Jittor optimizer | 处理嵌套结构和 Jittor 以 loss 为中心的更新方式 |
| 当前设备迁移 | `device`、CPU/GPU `device_move` | `Var.location()`、`Var.migrate_to_cpu()`、`Var.migrate_to_gpu()` | 当前可识别真实 residency；跨设备迁移在完整语义建立前 fail-fast |
| 稀疏功能语义 | COO、`is_sparse`、`to_dense` | `jittor.sparse.SparseVar` | 可先实现正确但会 densify 的功能型路径；不得标为高性能稀疏 |
| 高级算法的功能版本 | `expm`、Lanczos、LOBPCG、`special_jv` | matmul、solve、QR、循环和基础数学 op | 可在插件中实现可微组合算法；原生性能版本见第 4 节 |

当前插件中的 `jit` 返回原函数，和 PyTorchBackend 默认 `jit_compile=False` 的行为兼容；只有 `jit_compile=True` 的函数级编译需要新的核心能力。当前 `vmap` 是逐样本 Python 循环，只能标为 functional fallback。

### 2.1 当前插件补齐进度

本轮已直接实现或接入 60 个合同路径，PyTorch parity stub 差距从 60 降到 2：

- 数学与激活：实数 `acos/acosh/asin/asinh/atan/atan2/atanh`，以及支持 complex64 前向的 `cosh/sinh/tan/tanh`、`sigmoid/relu/softmax`。
- 聚合、排序和编码：`min/max/argmin/argmax/sort/argsort/top_k/unique_with_counts/onehot/cumsum`。
- 数值、布尔和索引：`mod/floor_divide/floor/clip`、移位与位运算、`all/any/searchsorted/where/repeat/meshgrid`。
- 线性代数与协议：`kron/eigvalsh/solve/eps/serialize_tensor/deserialize_tensor`。
- 自动微分：接入 `vjp`、实数 `jvp` 和循环版 `vectorized_value_and_grad/vvag`；complex64 JVP 明确 fail-fast。
- shape 与设备：真实 0-D 已贯通 TensorNetwork shape 合同；`device/_dev2str/_str2dev` 已接入当前 residency，跨设备迁移不再静默 no-op。
- 进阶功能：加入 scatter、rank-2 COO/稀疏乘、`lexsort/popc`、可微 eager `expm`、dense-eigh LOBPCG fallback 和 callable Lanczos。

这些接口组已有 CPU 与官方 CUDA 12.2 + cuDNN 8 profile 测试；代表性线路、广播和数组算子另有独立 PyTorch 2.5.1 差分。能力边界仍保守记录：复数反三角/反双曲尚无 Jittor native kernel；`eigvalsh/solve` 只确认前向，复数 backward 不宣称支持；稀疏乘会 densify，`lexsort` 会 host round-trip，序列化走安全的 NumPy bytes 协议。

当前余下的 2 个 PyTorch parity stub 是 `from_dlpack` 和 `to_dlpack`，都属于明确的核心阻塞。完整复数 JVP 虽不再是接口 stub，仍属于第 3.3 节的上游能力阻塞。

## 3. Jittor 核心正确性能力

### 3.1 已解除：真实 0-D `Var` 与空 shape tensor

当前行为：Jittor 提交 `a5745885` 已加入真实 0-D `Var`。接入 TensorCircuit 后又发现三条遗留路径，并已在当前工作区做最小修复：torch-compatible `tensordot` 全收缩不再强制 `(1,)`；complex64/real bridge 的标量反向恢复 `()`；标量 `pow` 反向常量创建为 0-D。

源码证据：

- `jittor/python/jittor/src/var.cc`、`reshape_op.cc` 现已允许空 shape。
- `jittor/python/jittor/torch_compat.py`，`_tensordot`：全收缩必须 `reshape([])`。
- `jittor/python/jittor/nn.py`，`_real2_to_complex64_raw`：标量 bridge 输出 shape 必须保留为空。
- `jittor/python/jittor/src/ops/binary_op.cc`，`BinaryOp::grad` 的 `pow` 分支：常量 1 必须创建为 0-D。
- `jittor-tensorcircuit/src/jittor_tensorcircuit/backend.py`：逻辑 shape provenance workaround 已删除，直接返回物理 shape。

已通过的 parity 接口：

- `reshape`、`shape_tuple`、`shape_tensor`、`shape_concat`、`ones([])`、`zeros([])`。
- 所有 full reduction、索引得到的标量、标量 loss 和全收缩 `tensordot/einsum`。
- TensorCircuit `jvp/jacfwd/hessian` 的标量 seed、`vmap` 的标量输出堆叠。
- TensorNetwork `reshaped` 的 size-one case现在返回物理 `()`。

剩余要求：将上述三处补丁合入 Jittor 主分支，并继续审计带有“Jittor 无 0-D”注释或显式 `(1,)` 标量 workaround 的兼容层代码。rank 与 numel 必须持续分开处理。

验收测试：

1. `jt.array(np.asarray(1.0)).shape == ()`，而 `jt.array([1.0]).shape == (1,)`。
2. `x.reshape(())`、`jt.ones(())`、`jt.zeros(())` 在 CPU/CUDA 都产生 0-D `Var`。
3. 1-D full reduction、整数索引、dot/full `tensordot` 返回 0-D；`keepdims=True` 保留维度。
4. 0-D 与 `(1,)` 的 broadcast、stack、concat、getitem、setitem、serialize/deserialize 分别符合 NumPy/PyTorch。
5. 0-D real/complex loss 的一阶和二阶梯度通过解析值与 PyTorch 差分。
6. TensorCircuit 的标量 expectation/value-and-grad 与 `reshaped` 合同通过，不允许 xfail。

### 3.2 原生 `complex128`

当前行为：原生复数 dtype 只有 `complex64`；NumPy `complex128` 无法无损进入 Jittor。插件不能通过两路 float64 或降为 complex64 冒充原生 `complex128`，否则类型提升、JIT、线性代数、序列化和自动微分语义都会分叉。

源码证据：

- `jittor/python/jittor/src/misc/nano_string.h`，`FOR_ALL_NS`：只注册 `complex64`，没有 `complex128`。
- `jittor/python/jittor/src/misc/nano_string.cc`，`init_ns()`：仅配置 `complex64` 的大小和类型属性。
- `jittor/python/jittor/src/type/complex_compute.h`，`struct complex64`：存储为两个 float32，CPU/CUDA 数学函数也固定为 `*f` 版本。
- `jittor/python/jittor/src/type/complex_op_type.cc`，`ComplexOpType`：codegen 只识别 `complex64`。
- `jittor/python/jittor/src/pyjt/numpy.cc`，`npy2ns`/`ns2npy`：`NPY_CFLOAT -> ns_complex64`，`NPY_CDOUBLE -> ns_void`。

影响的 parity 接口：

- `tc.set_dtype("complex128")`、`convert_to_tensor`、`cast`、`dtype`、`i`、random complex。
- 所有 TensorCircuit `highp` 测试、深线路数值稳定性和高精度梯度检查。
- PyTorchBackend 的 `torch.complex128` 数学、收缩、线性代数、DLPack 和 device 路径。

建议核心设计：新增 `complex128` NanoString/dtype，使用两个 float64 的 CPU/CUDA 表示，并贯通 dtype promotion、binary/unary/reduce、atomic、array/NumPy bridge、reinterpret、serialization、codegen 和外部线性代数调用。`complex64 + float64` 等提升规则需显式对齐目标规则。

验收测试：

1. NumPy `complex128` 零拷贝/拷贝导入导出保持 dtype 和位级可接受精度，不得降为 complex64。
2. CPU/CUDA 覆盖 arithmetic、conj/real/imag/abs、exp/log/sin/cos/sqrt、reduce、broadcast、matmul、einsum。
3. 覆盖 mixed-dtype promotion，和 PyTorch 的预期差异必须有明确文档。
4. complex128 的 `inv/solve/qr/svd/eigh` 前向与 PyTorch/NumPy 差分。
5. 一阶 VJP 和第 3.3 节的二阶/JVP 测试同时覆盖 complex64、complex128。
6. TensorCircuit `highp` 后端用例不允许 skip 或静默放宽到 complex64 容差。

### 3.3 原生复数二阶自动微分与 forward-mode JVP

当前行为：native complex64 的一阶 VJP 可用，但 JVP 使用 double-backward trick，并明确拒绝 native complex64。`jacfwd`、Hessian 和需要二阶图的 value-and-grad 组合因此受阻。

源码证据：

- `jittor/python/jittor/gradfunctional/functional.py`，`jvp`：注释说明没有 forward-mode AD，并在 native complex 输入/输出上抛出 `NotImplementedError`。
- `jittor/python/jittor/test/test_complex64_gradfunctional.py`：当前回归合同明确要求 native complex JVP 抛错，而 real JVP 和 legacy `ComplexNumber` JVP 可运行。
- `jittor-tensorcircuit/backend-capabilities.overrides.toml`：实数 `jvp/jacfwd` 标为 partial，complex64 路径和 `hessian` 仍记录上游阻塞。

影响的 parity 接口：

- TensorCircuit `jvp`、`jacfwd`、`hessian`、部分 `jacrev`/高阶 `value_and_grad`。
- 依赖参数切向量的 QML、量子 Fisher、Hessian-vector product 和二阶优化。
- PyTorchBackend 的 `torch.autograd.functional.jvp` 与 `torch.func` 路径。

建议核心设计：至少先让 native complex backward graph 自身可微，补齐 complex-to-real/real-to-complex bridge、conj、cast 和复数基础 op 的 double backward；长期应提供真正 forward-mode AD，避免用 double backward 模拟 JVP 的时间和内存开销。梯度约定必须固定为与 PyTorch/TensorCircuit 一致的共轭 Wirtinger 语义。

验收测试：

1. complex64/complex128 的逐元素 holomorphic 与 non-holomorphic 函数 JVP/VJP，与闭式解和 PyTorch 对齐。
2. 多输入、多输出、pytree、`create_graph=True/False`、zero tangent 和 unused input。
3. real-valued complex loss 的 Hessian/HVP 通过有限差分；CPU/CUDA 一致。
4. 将 `jittor/python/jittor/test/test_complex64_gradfunctional.py::test_jvp_native_complex_raises` 改为数值通过测试。
5. TensorCircuit 的 `jvp/jacfwd/hessian` 通用 PyTorch parity 用例加入 Jittor fixture。

### 3.4 复数线性代数的完整 shape 与 backward

当前行为：native complex64 会桥接到 `nn.ComplexNumber` 路径。前向覆盖已有进展，但关键分解仍不完整：complex QR 只接受方阵；complex SVD、eigh、eig 的 backward 明确未实现；多数实现经 `jt.numpy_code` 调用 NumPy/CuPy，不是完整的原生 CPU/CUDA 线性代数路径。

源码证据：

- `jittor/python/jittor/linalg.py`，`_native_to_cn`/`_cn_to_native`：native complex64 经 real/imag pair bridge 进入旧实现。
- 同文件 `complex_qr`：`assert x.shape[-2] == x.shape[-1]`，只支持方阵；其 square backward 已有实现，不能笼统标为“QR 无 backward”。
- 同文件 `complex_svd`、`complex_eigh`、`complex_eig`：`backward_code` 直接 `raise NotImplementedError`。
- `jittor/python/jittor/test/test_complex64_linalg.py`：主要验证 CPU/CUDA forward reconstruction；general eig 在 CUDA 因 `cupy.linalg` 无 `eig` 被 skip。
- `jittor-tensorcircuit/src/jittor_tensorcircuit/backend.py`，`qr/rq/svd/eigh`：插件只能包装上述能力；当前 complex QR/RQ 仅在方阵用例通过。

影响的 parity 接口：

- TensorNetwork `qr`、`rq`、`svd` 及其任意 pivot-axis/矩形矩阵合同。
- TensorCircuit `eigh`、`eigvalsh`、`svd`，以及 MPS 截断、密度矩阵、谱函数和可微 VQE 工作流。
- PyTorchBackend 对 complex QR/SVD/eigh 的 autograd 和 batched shape 语义。

建议核心设计：

1. complex QR 支持 `M>=N` 和 `M<N` 的 reduced shape，复数相位规范和 backward 同时覆盖 batched 输入。
2. 实现稳定的 complex SVD backward，明确重复/接近重复奇异值的行为；singular values 应返回实 dtype，而不是 imag=0 的 complex tensor。
3. 实现 Hermitian `eigh/eigvalsh` backward，处理 eigenvector phase、简并或近简并谱。
4. CUDA 路径不依赖 CuPy 缺失的 general eig；优先使用 cuSolver 或明确 CPU-only capability。

验收测试：

1. QR/RQ 覆盖 `(6,3)`、`(3,6)`、batch 和高阶 pivot-axis；验证 reconstruction、unitarity、输出 shape、非负对角相位及梯度。
2. SVD 覆盖方阵/高瘦/矮宽/batch，验证 reconstruction、奇异值排序与实 dtype；对 `U/S/Vh` 分别做 gradcheck。
3. Eigh 覆盖 complex Hermitian batch，分别对 eigenvalue-only 和 eigenvector-dependent loss 做 gradcheck。
4. 非简并随机矩阵先与 PyTorch complex64 差分；简并/近简并 case 明确 warning/error/有限值合同。
5. CPU/CUDA 均不得发生无说明的 host round-trip；profiler 或测试 hook 验证设备驻留。
6. TensorNetwork decomposition tests 和 TensorCircuit MPS/VQE gradient tests 加入 Jittor fixture。

### 3.5 真正的 batch transform / `vmap`

当前行为：Jittor 没有面向任意函数的原生 batching transform。插件和 torch compatibility 层都通过 Python `for` 循环逐样本调用再 stack；结果可以正确，但编译次数、Python 开销、随机/控制流语义和嵌套变换无法对齐 PyTorch `torch.vmap`。

源码证据：

- `jittor-tensorcircuit/src/jittor_tensorcircuit/backend.py`，`JittorBackend.vmap`：显式 `for i in range(size)`。
- `jittor/python/jittor/torch_compat.py`，`_vmap`：注释标为 loop-based，并显式逐样本执行。
- `jittor/python/jittor/torch_shim/torch__init__.py`，`register_vmap`：当前为兼容 stub。

影响的 parity 接口：

- TensorCircuit `vmap`、`vectorized_value_and_grad`、batched circuit evaluation。
- QML mini-batch、parameter-shift 批处理、batched sampling/noise trajectory。
- PyTorchBackend 的 `torch.vmap`、嵌套 `vmap(grad(...))`。

建议核心设计：为 IR/op 建立 batching rule，或提供等价的 graph transform；至少支持 elementwise、reduction、reshape/transpose、index、matmul/einsum、random 和常用 linalg。需要定义 `in_dims/out_dims`、pytree、嵌套 vmap、randomness 和不支持 op 的 fail-fast 行为。

验收测试：

1. 单/多 vectorized argnums、不同 `in_dims/out_dims`、pytree 输入输出和标量输出。
2. `vmap(grad(f))`、`grad(sum(vmap(f)))`、嵌套 vmap 与 PyTorch 数值一致。
3. 确认不会按 batch size 触发 N 次 Python 函数调用或 N 份 JIT 编译；增加编译计数断言。
4. CPU/CUDA 覆盖 Circuit state、expectation 和 value-and-grad；对循环 fallback 建立性能对照。

### 3.6 原生稀疏格式与稀疏 kernel

当前行为：`SparseVar` 能保存 COO 元数据，但 `spmm` 有明确 TODO，并立即 `to_dense()` 后调用 dense matmul。接入插件时还发现 `to_dense()` 的切分索引保留 `(1, nnz)`，导致 values 的梯度 shape 错为 `(1, nnz)`；当前工作区已将每个索引 reshape 为 `(nnz,)` 并加入回归。插件可以提供功能型 API，却无法满足大 Hamiltonian、LOBPCG 或稀疏梯度的内存复杂度。

源码证据：

- `jittor/python/jittor/sparse.py`，`SparseVar`、`spmm`：`# TODO` 后执行 `x = spase_x.to_dense()`。
- 当前没有完整 CSR/CSC 类型、格式转换、稀疏加法和 CPU/CUDA sparse autograd 合同。

影响的 parity 接口：

- `coo_sparse_matrix`、`sparse_csr_from_coo`、`is_sparse`、`to_dense`、`sparse_dense_matmul`。
- TensorCircuit sparse Hamiltonian expectation、LOBPCG/Lanczos 和大规模 VQE。
- PyTorchBackend COO/CSR device、dtype 和 gradient 路径。

建议核心设计：把 COO/CSR 作为真正 tensor/storage 类型，接入 CPU sparse 和 CUDA cuSPARSE kernel；为 values 与 dense operand 定义 backward，并支持格式转换、coalesce、transpose 和 batch 限制。

验收测试：

1. COO/CSR create、coalesce、transpose、to_dense round-trip 和重复 index 语义。
2. SpMV/SpMM CPU/CUDA 与 SciPy/PyTorch 差分；测试不得调用 `to_dense()`，并加入峰值内存门槛。
3. 对 sparse values 和 dense RHS 做 gradient check；索引不可微时明确 stop-gradient。
4. complex64/complex128、空矩阵、零 nnz、非方阵和大稀疏矩阵。
5. TensorCircuit sparse expectation 与 LOBPCG workflow 在不 densify 的条件下通过。

### 3.7 DLPack ownership、device 与 stream 语义

当前行为：Jittor 没有可调用的 DLPack 导入导出；torch shim 明确抛出 `NotImplementedError`。插件无法可靠实现 capsule ownership、deleter、设备指针和 CUDA stream 同步。

源码证据：

- `jittor/python/jittor/torch_shim/torch__init__.py`，`_dlpack_not_implemented`。
- `jittor/python/jittor/torch_compat.py`，`torch.utils.dlpack` compatibility stub。
- `jittor/python/jittor/src/mem/allocator/foreign_allocator.*` 已有 foreign allocation 基础，可作为 ownership 实现入口，但目前没有 DLPack adapter。

影响的 parity 接口：

- TensorCircuit `to_dlpack`、`from_dlpack`。
- 与 PyTorch、CuPy、JAX 的零拷贝互操作，以及跨后端验证工具。

建议核心设计：实现 `DLManagedTensor`/versioned capsule adapter，明确一次消费、引用生命周期、deleter、read-only/contiguous 限制、CPU/CUDA device id 和 producer/consumer stream 协议。

验收测试：

1. Jittor -> PyTorch/CuPy 和反向 CPU/CUDA round-trip，验证数值、dtype、shape、stride、device。
2. 指针相等或等价的零拷贝断言；修改共享视图能被另一端观察到。
3. capsule 只能消费一次，producer 提前释放后 consumer 仍有效，deleter 恰好调用一次。
4. 非默认 CUDA stream 下无竞态；多轮压力测试配合 sanitizer/显存检查。
5. 覆盖 float/int/bool/complex64，complex128 在第 3.2 节完成后加入。

### 3.8 完整 per-tensor / multi-device 模型

当前行为：`Var.location()` 和 storage migration 已能表达“当前 CPU 或当前 GPU 驻留”，所以插件的基本 `device_move` 不属于核心阻塞。但算子选择仍主要受全局 `jt.flags.use_cuda` 和 `device_id` 控制；切换 device id 甚至可能重启进程。这不足以完全对齐 PyTorch 的同进程 per-tensor、多 GPU 和设备不匹配错误语义。

源码证据：

- `jittor/python/jittor/src/var_holder.h`，`VarHolder::location`、`migrate_to_cpu_`、`migrate_to_gpu_`。
- `jittor/python/jittor/src/misc/cuda_flags.cc`，全局 `use_cuda`、`device_id` 及 `setter_device_id` 的进程重启路径。
- `jittor/python/jittor/src/op.cc`：执行设备选择读取全局 `use_cuda`。
- `jittor/python/jittor/torch_compat.py`，`_make_cpu_resident`/`_make_cuda_resident`：通过全局 flag scope 和迁移模拟部分 device API。

影响的 parity 接口：

- 基础 `device/device_move` 可由插件先完成。
- 完整 PyTorch parity 涉及 `cpu`、`gpu:0`、`gpu:1` 同时存在、跨设备 op 的报错/复制规则和 optimizer state device。
- 多 GPU batched circuit、分布式 contraction 和 DLPack device id。

建议核心设计：让 Var/storage 持有明确 device type/id，并让 op 的 placement 从输入/显式目标推导，而不是只读全局 flag；定义跨设备 op、copy、stream 和 allocator 规则。保留全局 flag 作为默认创建设备即可。

验收测试：

1. 同一进程同时保有 CPU、GPU0、GPU1 tensor，`device()` 始终报告真实驻留。
2. `.to()`/migration 的 copy 与 in-place 语义明确，源 tensor 不被意外迁移。
3. 同设备 op 留在该设备；跨设备 op 按合同报错或显式 copy，不受当前全局 flag 误导。
4. 梯度、optimizer state、serialization 和 DLPack 保持 device id。
5. 不通过修改环境变量或重启进程完成普通 device move。

### 3.9 系统 CUDA/cuDNN 发现与 CPU/GPU cache 隔离

这不是 TensorCircuit 接口本身，但会阻塞标准系统 CUDA profile 和可重复 GPU 开发。当前可通过 Jittor CUDA 12.2 + cuDNN 8 隔离包运行正式 GPU profile；系统 CUDA 12.9 + cuDNN 9 只能用 `conv_opt=1` 做基础 smoke。

源码证据：

- `jittor/python/jittor/compile_extern.py`，`setup_cuda_lib`：header 搜索包含 CUDA include 和 `/usr/include`，未包含 Debian `/usr/include/<arch>-linux-gnu`。
- 同函数的 cuDNN 分支固定加载 cuDNN 8 的 `ops_infer/ops_train/cnn_infer/cnn_train` 分拆库布局；cuDNN 9 不提供相同布局。
- `jittor/python/jittor/compiler.py`：先把基础 cache path 加入 `sys.path`，再追加 CUDA-key 子目录；CPU/GPU 共用 cache 时曾加载到错误的 CPU `jittor_core`。

影响的 parity 接口：

- 所有 GPU backend 测试的可安装性和干净 cache 可重复性。
- cuDNN 相关算子，以及不应依赖 `conv_opt=1` 绕过的正式 CUDA profile。

验收测试：

1. Ubuntu/Debian multiarch 路径下自动发现 cuDNN 8 和 cuDNN 9 header/library。
2. 针对两种 ABI/库布局分别编译、import 并运行最小 cuDNN op。
3. 同一源码先 CPU import、再由独立进程 GPU import，无需手工清 cache 且不会加载错误 `jittor_core`。
4. 干净 cache、热 cache、system CUDA 和 Jittor CUDA 四组 CI smoke。
5. 错误信息区分“header 未发现”“ABI 不支持”“动态库缺失”，不能统一误报为未安装开发包。

### 3.10 Python 大整数标量被静默截断为 int32

当前行为：Jittor 把 Python `int` 标量无条件写入 `tmp_data.i32`。例如 int64 `Var` 乘以 `0x0101010101010101` 时，右侧常量先被截成 `0x01010101`，结果虽仍推导为 int64，但高 32 位已经丢失。本轮实现 `popc` 时已稳定复现。插件目前改用只含小常量的逐位算法，并对负数 fail-fast；这只是正确性 workaround。

源码证据：

- `jittor/python/jittor/src/pyjt/py_array_op.cc`，`ArrayOp::ArrayOp(PyObject*)` 的 `PyLong_CheckExact` 分支固定写入 `tmp_data.i32`。
- `jittor/python/jittor/src/pyjt/py_converter.h`，`from_py_object<ArrayArgs>` 有相同的固定 int32 转换。
- `jittor/python/jittor/src/pyjt/numpy.h`，`tmp_data_t` 目前没有 int64 成员。

建议核心设计：Python 整数在 int32 范围内继续使用 int32，超出范围时无损创建 int64；超过 int64/uint64 可表达范围时明确报错。列表、元组和 NumPy scalar 也必须使用同一套有范围检查的规则，不能先截断再由 binary dtype promotion 扩宽。

验收测试：

1. `jt.array(0x0101010101010101)` 返回数值无损的 int64 0-D Var。
2. int64 Var 与大 Python 整数执行乘法、位与、位或和异或时与 NumPy/PyTorch 一致。
3. int32 边界、int64 边界、负数以及溢出 int64 的 Python 整数分别有明确合同。
4. CPU/CUDA 均覆盖，避免 codegen literal 或 host conversion 再次截断。

## 4. 核心增强项：插件可做正确版本，但原生实现更合适

以下项目不是插件正确性的硬阻塞。应先允许插件实现可微组合版本，再根据 profiling 决定是否进入核心。

| 能力 | 插件可行路径 | 进入核心的收益 | 建议验收 |
| --- | --- | --- | --- |
| `matrix_exp/expm` | scaling-and-squaring + Padé/Taylor，使用 matmul/solve | 更少 kernel launch、更稳定的 backward、CPU/CUDA 优化 | 与 `torch.linalg.matrix_exp` 比前向/梯度、病态矩阵和 batch |
| Lanczos/LOBPCG | 用 matvec、QR、循环组合 | 稳定迭代、稀疏融合、减少 host sync | 收敛、残差、正交性、稀疏内存和梯度策略 |
| `schur` | CPU SciPy host fallback 或插件算法 | device-native、避免 host round-trip | real/complex Schur reconstruction 与 batch/device |
| `special_jv` | recurrence 组合实现 | 数值稳定 kernel 和高阶导 | 小/大阶数、极小/极大参数、JVP/VJP |
| 函数级 compile | 默认 `jit` 保持 no-op | 对齐 `jit_compile=True`、static args 和整函数优化 | 单次 trace、cache key、动态 shape、grad/vmap 组合 |

任何 NumPy/SciPy fallback 都必须在 capability matrix 标为 host fallback，并且不得用于宣称 GPU-native 或可微支持。

## 5. 建议的核心实施顺序

建议按依赖关系推进，而不是按 TensorCircuit 方法数量推进：

1. 合入并持续回归已完成的 0-D `Var` 和 shape 语义。
2. complex64 二阶 autograd/JVP，以及 complex QR/SVD/eigh shape/backward。
3. `complex128` dtype 全链路；随后复用第 2 步的复数 AD/linalg 测试。
4. DLPack 和明确的 tensor device/id 模型，为外部差分和多 GPU 奠定基础。
5. 原生 COO/CSR 与 sparse kernels。
6. 真正的 batch transform/vmap。
7. 系统 cuDNN 9 与 cache/module 搜索修复。
8. 按 benchmark 结果选择 matrix exponential、高级谱算法和函数级 compile。

其中 0-D 已完成第一轮贯通；complex 二阶 AD、complex linalg backward 和 complex128 仍是量子后端正确性优先项。稀疏、vmap 和原生高级算法主要决定可扩展性与性能。

## 6. 联合验收方式

每个核心能力应同时通过三层测试：

1. **Jittor core test**：放在 `jittor/python/jittor/test/`，独立验证 CPU/CUDA、dtype、shape、device 和 autograd。
2. **Backend primitive test**：在 `jittor-tensorcircuit/tests/` 中验证 TensorNetwork/TensorCircuit 合同，不依赖量子线路偶然覆盖。
3. **跨进程 PyTorch differential**：使用独立 PyTorch 2.5.1+cpu 环境，通过 JSON + NPZ 协议交换数组；Jittor 与 PyTorch 不在同一进程 import。

差分结果必须保留原始 dtype 和 physical shape。不得全局把 Jittor `(1,)` 与 PyTorch `()` 归一化，也不得把 complex128 降为 complex64 后比较。随机 API 不比较两套框架同 seed 的逐元素序列，应比较预生成输入驱动的确定性结果或统计性质。

完成标准不是“插件不再抛异常”，而是：声明支持的 CPU/CUDA profile 中结果正确、dtype/shape/device 合同明确、需要的梯度阶数通过、无静默 host/dense/loop fallback，并且 capability matrix 从 `blocked-upstream` 更新为有测试依据的状态。
