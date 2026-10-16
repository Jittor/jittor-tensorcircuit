# Jittor TensorCircuit 后端开发规划

状态：按 TensorCircuit PyTorchBackend 对标

更新日期：2026-10-16

## 1. 目标与范围

最终目标是在 TensorCircuit-NG 中提供一个较完整、行为明确的 Jittor backend。当前里程碑先对齐 `PyTorchBackend` 已有能力，而不是立即实现 `ExtendedBackend` 的全部理论接口。

本阶段的完成标准是：对于 PyTorchBackend 已有具体实现的接口，JittorBackend 具备一致或有明确边界的 value、dtype、shape、device、自动微分和异常语义，并通过 CPU/CUDA 测试或隔离进程差分。

对标依据按以下优先级解释：

1. TensorNetwork `AbstractBackend` 与 TensorCircuit `ExtendedBackend` 的公共合同是最终 API 边界。
2. TensorCircuit `PyTorchBackend` 是当前实现范围和常见语义的首要参考；它已实现而 Jittor 缺失的路径属于当前里程碑缺口。
3. `Circuit`、`DMCircuit`、`MPSCircuit`、`U1Circuit` 等真实工作流的正确性高于机械复制单个 backend 的内部细节。
4. 当 PyTorchBackend 与公共合同冲突、存在已确认错误，或其组合路径本身不可运行时，不复制该缺陷；应保留正确实现、增加差分或解析测试，并记录有意差异。
5. PyTorchBackend 也未实现的接口继续保留在完整矩阵中，但暂不阻塞当前里程碑。

因此，“对标 PyTorch”表示阶段性兼容基线，不表示 PyTorchBackend 是高于公共合同和量子工作流的最终规范。

以下接口因 PyTorchBackend 本身也没有具体实现，暂不进入当前主线：

- `_gmres`
- `cholesky`
- `eigs`
- `eigsh`
- `schur`
- `special_jv`

它们保留在自动生成的完整合同矩阵中，但不作为 PyTorch parity 的验收阻塞。

## 2. 基线与仓库职责

### 2.1 固定基线

- Jittor：2026-10-15 候选复验使用 `73bffaed`，源码 tree `e0d9446` 与上游 `Jittor/jittor` 的 `2.0-refactor@659e6a47` 完全相同；记录提交、tree 和实际导入来源，旧 `316e1fe79`、`063531e5` 只作历史对照
- 插件：以 `27593ac` 为基础整合 `514flowey/jittor-backend-fix` 的 `1079f70`、`a11f8fe`，保留两边测试覆盖；最终源码冻结于本地 `67c98560a6b651b7890c83671224af2104b08df3`，整合中的局部修正与未采纳项见 §3.16
- TensorCircuit-NG：工作区本地源码 `e606e50b3b692315ea67f8c9da0378094570e77c`，版本 `1.8.0`
- TensorNetwork-NG：`0.5.1`
- PyTorch 参考环境：`2.5.1+cpu`
- Python：`3.11.13`

当前核心包版本为 `2.0.0`，插件依赖声明同步该版本；旧 `1.3.11.0` 名称不能代表当前重构源码。开发环境必须 editable 安装选定的 Jittor、TensorCircuit-NG 和插件；核心按新分支环境指引使用 `editable_mode=compat`，避免可选 compat 包的 namespace 遮蔽。更新源码后应重新安装 editable 元数据，避免残留旧版本依赖信息；隔离验收不得由 pip 静默替换其他工作区的依赖。

### 2.2 代码所在层级

本项目实现的是 backend adapter，不重新实现 `Circuit`、`DMCircuit`、`MPSCircuit` 等线路类。

TensorCircuit 的线路、gate、expectation 和 contraction 逻辑继续使用原实现；它们通过统一 backend API 创建张量、执行线性代数和自动微分。Jittor 插件负责把这些 backend API 映射到 Jittor。

TensorNetwork-NG 是直接依赖。插件需要同时注册 TensorCircuit 和 TensorNetwork 两套 backend factory，并实现 TensorNetwork `AbstractBackend` 与 TensorCircuit `ExtendedBackend` 中 PyTorchBackend 实际使用的合同。当前没有修改 TensorNetwork-NG 的必要；只有发现其公共合同本身存在框架无关错误时才考虑 fork。

## 3. 当前状态

基线迁移提示：能力矩阵以旧核心 `063531e5` 的历史证据为基础，结合重构分支复验逐项更新。初次重构迁移见 §3.9，`316e1fe79` 的集成与完整 CPU/CUDA 验收见 §3.14–§3.15；当前 Jittor 2.0.0 的完整复验见 §3.16。新基线已通过声明范围内的基础 eager complex64 CPU/CUDA beta 功能验收，但全量测试不等于所有接口、dtype 和变换组合均有定向覆盖。`mod/floor_divide` 保留 partial；新增整数零除数保护尚不能代表全部类型/异常边界。

自动生成的 capability matrix 合并两层抽象、公开 alias 和 PyTorchBackend 额外公开 API 后包含 180 个能力。当前源码解析结果为：

- Jittor concrete path：145
- 上游 generic fallback：29
- abstract stub/missing：6
- PyTorch parity stub gap：0

六个 abstract stub 正是第 1 节暂缓的接口。PyTorchBackend 在抽象合同外提供的 `optimizer` adapter 已在插件实现基础 pytree/Adam 路径，因此同名实现缺口重新归零。

这不代表 parity 已完成。§3.15 对应的历史 CPU complex64 矩阵为 53 项 targeted verified-pass、72 项 unverified、33 项 partial、16 项 functional fallback 和 6 项 missing。当前新增 norm/tile/sparse_shape/eye/power 仅作保守定向声明，实际计数以重新生成的矩阵为准，不复用候选远端统计作为本轮结果。混合类型、空 shape 和异常合同仍需扩围；inv/det 的精确定向 HVP 引用保持，但不称完整高阶 parity。后续重点是验证和收紧可观察语义。

当前阶段：**基础 eager complex64 CPU/CUDA beta 功能及插件 wheel 安装验收通过，v0.1.0b1 以 GitHub 预发布分发**。Jittor 2.0.0 官方 core 双会话合计 322 passed、42 skipped、1 xfailed，两个完成标记及退出码均已核对；旧三节点仅按上游新断言通过，不外推旧调度/内存阈值。冻结代码的源码 CPU 为 777 passed、9 skipped，源码 CUDA 为 784 passed、1 skipped、1 strict xfailed；独立安装 beta wheel CUDA 全量为 785 passed、1 strict xfailed、0 skipped，均退出 0。三个插件会话同为 786 节点，旧 703 项全部保留、新增 83 项，完整性检查通过。安装边界和发布范围见 §3.17；本次不上传 PyPI、不改变仓库可见性，也不合并默认 main。验收范围以本轮线路、一阶 AD、真实设备及 linalg/sparse 证据为准，不自动扩为全 API 或完整 complex128 支持。

本项目 beta 的验收范围固定为“基础、普遍的电路构建和运行”：

- CPU/CUDA eager、complex64 为必须 profile；complex128 是增强 profile。
- `Circuit` 的常用固定门、参数化单比特门、常用双比特门、state、expectation 和一阶参数梯度通过。
- `Circuit` 的基础 `measure`、实现概率、完整状态/张量网络两种 `sample` 路径、常用 sample format 和固定生成器可复现性通过。
- `DMCircuit` 的基础 density-matrix 输入、常见 Kraus/noise channel 和一阶噪声参数梯度通过。
- `DMCircuit` 的混态 `measure` 结果/实现概率，以及完整状态/张量网络两种 `sample` 路径通过。
- `MPSCircuit` 的无截断基础线路、梯度、`measure` 和 `sample` 通过；最大 bond-rank 与绝对/相对误差截断满足 SVD 数学 oracle、state/expectation 自洽和稳定 rank 区间梯度。本轮 CUDA 全量保留并通过 2/3/5 比特重复 lazy 构图、概率与真实设备检查，五种端到端误差截断覆盖相对阈值与 rank 上限组合；最新基线复验见 §3.16。
- `U1Circuit` 的初始化、常用守恒门、to-dense、expectation、一阶参数梯度、`measure` 和保持粒子数的 `sample` 通过。
- 不在 beta 支持范围的路径必须明确 fail-fast，不能 silent zero、silent cast 或 silent device no-op。

beta 不要求 PyTorchBackend 自身未实现的六个接口，也不要求 native `vmap`、函数级 compile 和所有 fallback 的性能等价。

### 3.1 已建立的能力

- TensorCircuit/TensorNetwork 双注册和 `tc.set_backend("jittor")`。
- 基础线路、expectation、state、`value_and_grad`。
- dense Circuit、带 SVD 的 MPSCircuit、DMCircuit Kraus 流程和 U1Circuit 的跨进程 PyTorch 工作流差分。
- 常用固定门/参数化门组合、DMCircuit 噪声参数梯度和 U1Circuit `iswap` 梯度的 PyTorch 差分。
- Circuit/DMCircuit/MPSCircuit/U1Circuit 的基础 `measure`、实现概率和 `sample` 工作流回归；覆盖显式 `status`、两种 Circuit 采样路径、常用格式、固定 seed 可复现性、Bell/GHZ correlation 与 U1 粒子数守恒。本轮四类工作流通过 CPU/CUDA 全量，保留 host fetch 前的 shape/dtype/真实设备检查；最新基线复验见 §3.16。
- 任意秩 TensorNetwork outer product、complex SVD 最大 rank 与绝对/相对误差截断 oracle，以及截断 MPS 的 state/expectation 和稳定 rank 梯度测试。
- pytree/multi-argnum 求导、`has_aux` 返回结构和基础 Jittor optimizer adapter。求导按参数位置隔离重复叶子、闭包引用和相关输入，保留普通输入的嵌套梯度连接；覆盖 OrderedDict/defaultdict/namedtuple、空容器、未使用及 stopped 叶子、负 argnums 与非法实标量输出。VVAG 同样隔离别名并按 batch 汇总共享参数梯度。
- NumPy 数组及标量转换保留原 dtype，显式 dtype 在创建 Var 时生效，避免先降为 float32/int32 再 cast 导致的不可恢复精度损失。
- 随机接口的生成器状态恢复、独立推进、implicit 重置、seed=0、scalar/empty shape、实数/复数分布与隔离 PyTorch 差分；`randc` 支持未归一化非负权重、多维候选，并保留候选 dtype 和梯度。
- 真实 0-D Var 和长度一向量区分。
- complex64、complex128 基础张量、线路前向和一阶梯度。
- 实数及复数 JVP、VJP，实数 jacfwd 和 Hessian 基础路径。
- 常用数组、排序、激活、编码、索引、scatter 和基础线性代数接口。
- complex64 QR/RQ 的矩形前向、backward 及相位规范化；旧基线 `063531e5` 的 CPU/CUDA complex128 非退化 tall/wide/batched QR/RQ 曾通过逐元素有限差分复查。重构分支现已注册 complex128，但不由 dtype 注册自动继承旧高精度覆盖范围。
- rank-2 COO/CSR、duplicate accumulation、sparse-dense matmul。
- CPU/CUDA DLPack 连续张量 round-trip。
- per-tensor CPU/GPU migration 和物理 device id。
- CPU-only PyTorch 差分环境及 JSON/NPZ 跨进程协议。
- 自动生成并检查漂移的 capability matrix。

### 3.2 当前 functional fallback

以下路径功能正确或已有基本测试，但尚不等价于 PyTorch 的原生实现：

| 能力 | 当前实现 | 主要差距 |
| --- | --- | --- |
| `vmap` | 默认 pytree-aware Python loop；`native=True` 显式选择核心 transform | native 算子覆盖仍有限，不失败后自动重试 |
| `vectorized_value_and_grad` | 对 batched value 求和后一次反向；支持 `native=True` | 默认仍使用循环式 vmap，native 模式保留 alias 隔离与共享参数梯度求和 |
| `jit` | 默认返回原函数 | 与 PyTorch 默认 eager 行为兼容；`jit_compile=True` fail-fast |
| `expm` | eager scaling-and-squaring/Taylor | 非原生优化实现 |
| `lobpcg_standard` | dense `eigh` fallback | 不具备迭代稀疏复杂度 |
| `eigsh_lanczos` | Python eager Lanczos | 非编译变换 |
| `cumsum` | 设备内可微 doubling scan | O(log N) 轮；原生 CUDA float64 多行缺陷已按 §3.9 复验关闭，替换 fallback 仍需更多轴/架构及性能对比 |
| stateful/implicit random | 默认 NumPy Generator；`set_random_state(..., native=True)` 实验性选择设备 RNG | native 每个随机原语同步；CUDA 新 Philox 状态已通过 float32/64 uniform/normal 非零状态重放，旧非零 CUDA state 需重新 seed；无 compile/native-vmap random 合同 |

### 3.3 语义边界与待验证项

以下是 beta 功能验收通过后仍保留的接口边界，不是未完成的基础 CPU/CUDA 全量门禁；§3.16 的通过不能自动升级整个 partial 或增强 profile。

- `grad/value_and_grad` 的 complex64 eager 合同已通过定向验证。pytree 沿用 generic 语义：None 是空节点、普通 dict 按排序 key 遍历，不复制 PyTorch 的 None 叶子语义；`has_aux` 继续兼容既有多个辅助输出，并保留 `grad` 的 `result[1:]` 结构。单样本非实标量输出必须显式归约，否则 fail-fast。
- `convert_to_tensor`：Python scalar/list 的默认 dtype、大整数、复数、空容器及 NumPy scalar/list 已有差分；负 stride 数组单独按 NumPy 检查值，不宣称与 PyTorch 的布局接受/异常合同一致。更广泛混合容器和布局边界仍为 partial。
- `sum/mean/std`：归约轴、0-D、空维度和 real/complex64 前向及梯度已有定向测试；整数 sum 提升为 int64，mean/std 拒绝整数。std 使用 FP64 实/虚分量的缩放和平移实现总体标准差，覆盖 float32/complex64 极端幅值和小 spread；输出保留原实 dtype，但有 FP64 运算成本，不宣称 float64 任意极端输入已稳定，保持 partial。
- `optimizer`：历史 SGD/Adam 多步训练、稳定参数身份与六类动量轨迹测试继续保留，精确范围见 §3.14。native clone 是共享 view；插件 checkpoint 测试改用实际复制、严格同步、独立 CPU 观察器与真实设备检查后，CUDA SGD/Adam 两项均通过并撤除 xfail，SGD 另确认 22 个参数更新条目实际进入 fused dispatch，证据见 §3.16。原直传 state_dict 探针的共享现象在真实 PyTorch 同样存在，不能单独算 parity 错误，也不据此宣称任意 lazy 保存或跨设备 checkpoint 已验收。自动收集梯度时的缺席参数也不能由显式 None 测试替代；该核心问题与 ACL 风险见 core-gaps。复数参数及跨设备 checkpoint 仍待扩围，保持 partial。
- 高精度多目标梯度：当前基线保留 float64/complex128 alias 差分，已纳入本轮 CPU/CUDA 全量。历史 scalar ArrayOp JIT key 修复的根因与复现见 §3.4；不据此宣称完整 complex128 parity。
- `vjp`：数值和 complex64 基础路径通过；当前保留计算图以支持抽象层 Hessian，而 PyTorchBackend 默认 detach 且其继承 Hessian 在 `vmap` 组合中报错，需由 TensorCircuit 明确统一合同。
- `jacfwd`、Hessian：实数基础路径通过；复杂 pytree 与复数差分不足。
- QR/RQ：本轮保留普通 eager 的矩形前向、梯度和良态高阶回归；秩亏正则化仅支持一阶，高阶拒绝及 identity/reshape/clone 传播、nested grad 已进入完整 CPU/CUDA 回归。native vmap 不进入正则化分支，不能外推秩亏 batching 支持；精确范围和同步成本见 §3.16，旧高精度结果不等于当前完整 complex128 profile 验收。
- `power`：整数及整数值实数 Python 标量保留可微乘法组合；通用 exp/log 分支可求导时同步一次零底检查，零底反向明确拒绝，非零 complex64/complex128 二阶已有回归。native vmap 只支持整数值标量路径；插件组合实现不等于原生复数 `**` kernel 或完整奇异点 AD 已支持。
- SVD：按最大 rank、绝对/相对 truncation error 以及两者组合的截断合同均通过 CPU/CUDA complex64 oracle；MPSCircuit 的误差截断 state 和稳定 rank 区间梯度也已验证。动态保留 rank 需要同步一个标量，尚不属于函数级 compile 路径。TensorNetwork-NG 0.5.1 PyTorch 路径对 complex `torch.svd` 返回的 `V` 只转置而未共轭，不能作为 complex MPS 截断真值，Jittor 不对齐该已确认缺陷。
- `eigh/eigvalsh`：complex eigenvalue dtype 已在插件边界归一化为 PyTorch 的实 dtype；batched complex eigenvalue 和相位不变 eigenvector loss 的 backward 已通过 CPU/CUDA PyTorch 差分。Jittor core 返回下三角折叠梯度，插件先投影到 Hermitian 子空间，使合法 Hermitian 输入的梯度对齐 PyTorch 的完整 Hermitian 语义。
- `solve`：real/complex 已走原生实现；complex64 的向量 RHS 和 batched matrix RHS 已通过 CPU/CUDA 隔离进程 PyTorch 前向及两路梯度差分。complex128 batched matrix RHS 和退化矩阵异常属于增强 profile 后续验证。
- complex inverse trigonometric/hyperbolic：实数路径可用；复数 branch cut 与梯度尚未对齐 PyTorch。
- DLPack：连续 CPU/CUDA、classic/versioned capsule、copy、device id 和 ownership 已具备核心测试；非连续输入新增同设备连续拷贝导入，不是 stride view 或非连续零拷贝，外部 stream 仍采用保守同步。
- sparse：插件公开 rank-2 COO/CSR；核心 rank-3 COO 的 `to_dense` 及 values 梯度已在 CPU 验证，但 `coalesce`、CSR 和 `spmm` 仍限二维，完整格式互转尚未验证。
- device：已有 CPU/GPU0 及有限跨 GPU lazy placement 历史覆盖；不声称完整 GPU-to-GPU 迁移或外部互操作。继续报告物理 residency，不采纳候选按 ambient CUDA flag 标记逻辑 GPU 的启发式，host fetch 后回 GPU 必须实际迁移。

### 3.4 多目标梯度核心修复记录

2026-09-05：在 Jittor `67c6f7b5` 基线上确认跨 dtype 的 scalar ArrayOp JIT 缓存冲突，修复提交为 [`aecc9eed`](https://github.com/514flowey/jittor/commit/aecc9eed)。

复现脚本 [reproduce_grad_dtype_order.py](../tools/reproduce_grad_dtype_order.py) 只依赖 Jittor 和 NumPy：

```bash
source scripts/activate_cpu.sh
python tools/reproduce_grad_dtype_order.py
```

同一进程依次执行 float32、float64、complex64、complex128，令 `a,b` 为输入的两个 clone，对 `sum(real(a*conj(a))) + 3*sum(real(b*conj(b)))` 求 `[a,b]` 梯度，预期为 `2*a, 6*b`。修复前高精度多目标路径出错，但新进程单独验证 float64/complex128 可以通过。CPU 纯核心复现和 CUDA 插件差分均确认此错误；`stop_fuse()` 或全局 `no_fuse=1` 不能可靠消除它。脚本支持 `--dtypes float64`、`--stop-fuse`、`--no-fuse` 和 `--device cuda` 对照。

根因位于 `python/jittor/src/ops/array_op.cc::ArrayOp::jit_prepare`：原实现仅在输出 `_force_fuse` 为真时写入 dtype。共享标量在图优化后可以失去该标志，但仍为 `OpType::element`，继续进入融合内核。执行日志确认 float32/float64 的共享 seed 使用同一个缺少 dtype 的 key：

```text
«opkey0:array«JIT:1«JIT_cpu:1«graph:«var_info::21«index_t:int32
```

生成内核固定使用 `ptr<float32>()`，只写入 4 字节。float64 的 `1.0` 低 32 位为零，输出缓冲区高 32 位残留旧数据：例如旧值 `0.65` 被改写成 `0.6499996185302734`，乘以 `[0.8, -1.4]` 正好得到实际错误梯度 `[0.5199996948242188, -0.9099994659423828]`。这是缓存键冲突，不是求导公式错误。

修复只把条件改为稳定的 `type() == OpType::element`，始终为标量 JIT 编入 dtype；非标量仍走原来的非 JIT 路径。不增加同步、拷贝或关闭融合。新增核心测试 `python/jittor/test/test_scalar_array_jit_key.py` 在修复前稳定失败，修复后 CPU/CUDA 均通过，覆盖四 dtype 切换、两路梯度及重复执行。

该批插件 CPU 全量 **82 passed**；CUDA 求导定向 **17 passed**；原始纯核心复现通过。两个高精度 alias xfail 已移除。该批能力矩阵维持 complex64 主验收范围：52 verified-pass、27 partial、15 functional fallback、80 unverified、6 missing；其他 partial/unverified 并未全部完成。

扩展执行 Jittor `test_grad` 与 `test_array` 共 29 项：22 通过、4 跳过、3 失败。三项失败（`test_int_enable_grad`、`test_int_grad` 的 `jt.int` 不可调用，以及 `test_scalar_fuse_unary` 的 profiler 条目数断言）在撤去本次核心补丁的 `67c6f7b5` 基线上同样复现，因此未在本次修复中扩大处理范围。

### 3.5 基础张量与多步训练验证记录

2026-09-05：在核心 `aecc9eed` 基线上继续完善插件，不修改 Jittor 核心，也不解除 CUDA MPSCircuit measure/sample 的跳过。

- Python 整数及整数列表显式创建为 int64，避免核心默认 int32 截断；Python float/complex 分别按 float32/complex64 推断，NumPy 标量和数组保留 dtype。显式 dtype 仍在创建时应用。
- sum 对整数和 bool 使用 int64 累加；sum/mean/std 统一校验重复、越界及负轴，支持标量的 0/-1 轴和空轴全归约。空复数 mean 的实部、虚部均为 NaN。
- std 使用 `mean(real((x-mean(x))*conj(x-mean(x))))` 的平方根实现总体标准差，零方差分支避免 sqrt 的奇异梯度。选择分支使用同形状原生 ternary，避开兼容 where 把 `()` 扩成 `(1,)` 的行为；空归约直接返回相应 dtype/shape 的 NaN。
- optimizer 先完整校验参数、梯度、pytree 和工厂参数顺序，再初始化或改变状态；后续调用必须使用同一组 Var。detach 创建新梯度视图，避免原地污染调用方。当前核心会安装 torch-style step wrapper，adapter 使用其已有标记避免 `n_step` 被推进两次。
- 原生 optimizer 状态可经 factory 恢复，已覆盖 clone 的 Var buffers 和同 dtype/结构参数；SGD checkpoint 不保存全局 `n_step`，需要额外保存恢复该计数。本轮未增加通用 checkpoint API。

测试位于 `tests/test_tensor_semantics.py`、`tests/test_optimizer.py`；PyTorch 参考在独立进程执行。optimizer 对 SGD/Adam 分别比较六步的 loss、gradient、parameter 和计数，覆盖 float32/float64 quadratic 与 float32 两比特量子线路。

参考框架例外：PyTorch 2.5.1 的 `std(dim=(), correction=0)` 前向全归约，但 backward 没有除以元素数。对 12 元素用例，首项梯度为 `-1.59325501`；显式 `dim=(0,1,2)`、默认 dim 和解析公式均为 `-0.13277125`。测试保留空轴前向 oracle，梯度使用显式全轴 oracle，并独立验证 `(x-mean(x))/(N*std(x))`，不复制参考框架的这一错误。

原生 SGD 边界：`p=1, g=2, lr=0.1, momentum=0.8, dampening=0.2` 的首步，当前 Jittor 得到 `0.84`，PyTorch 的初始 momentum buffer 规则应得到 `0.8`。本轮保留原生算法语义，不把该参数组合标记为已对齐。

本轮 CPU 全量 **145 passed in 1434.68s**；CUDA 新增张量语义与 optimizer 定向 **63 passed in 1819.38s**。本批包含新分支 profile 的首次内核编译，耗时不作为性能基准。Black、mypy、capability drift 和 `git diff --check` 均通过。

能力矩阵更新为 **54 verified-pass、28 partial、15 functional fallback、77 unverified、6 missing**：sum/mean 从 unverified 提升为 verified-pass；std 从 unverified 提升为 partial；convert_to_tensor 与 optimizer 扩展验证范围但仍为 partial。CUDA MPSCircuit measure/sample 的 P0 核心阻塞未解除。

### 3.6 收缩、稳定归约与核心增强审计

2026-09-06：继续在 Jittor `aecc9eed` 上实现插件，不修改核心，不解除 CUDA MPSCircuit measure/sample 的 skip。

- `tensordot`：使用现有 `jt.nn.tensordot`，补充负轴规范化与重复/越界检查。当前顶层 `jt.tensordot` 实际是兼容层简化包装，缺少部分轴校验和单例收缩广播，不能据此断言核心没有相应能力。
- `matmul`：按 TensorNetwork 公共合同和 TC PyTorchBackend 的 einsum 实现拒绝 rank≤1，覆盖矩阵、batch 和单例收缩。`einsum` 原生已支持 trace、隐式转置、ellipsis 全归约与三输入组合。
- 空收缩：CUDA cuBLAS 的零 K 路径会因非法 leading dimension 报错；插件保留 native shape/dtype 校验，但不物化这条空 GEMM 图，直接构建设备内恒零输出，并验证空/非空输入的零梯度。
- `matmul/einsum` 仍为 partial：例如 float32 `(2,3)` 与 complex64 `(3,2)` 收缩，Jittor 会提升为 complex64，而 TC/PyTorch 拒绝；但单例收缩和外积又允许混合 dtype，不能加过宽的全局同 dtype 限制。该对齐边界不列为必须修改核心的问题。
- `std`：FP64 实/虚分量按切片缩放，再用实际样本平移和中心化，避免平方上下溢、巨大偏移的小 spread 丢失及常量输入的伪方差；输出转回输入对应的实 dtype。测试覆盖 1e-30、1e20、1e37、0-D、常量/空张量和普通幅值二阶导数。PyTorch 2.5.1 complex64 std 自身也有平方上下溢，因此该极端值 oracle 显式升精度并保留 native 输出，另用 NumPy 高精度核验；不是放宽容差接受零。
- `lexsort`：按轴稳定 argsort 与显式 reindex extras 组合，无 NumPy round-trip；覆盖多维、大整数、复数、NaN/Inf/signed-zero、空形状与标量。复数按实/虚及 NaN 类别排序；不依赖只支持一维的 `jt.lexsort` 包装。测试使用 NumPy 的公共 axis/排序合同，不复制 TC PyTorchBackend 当前忽略 axis 的限制。
- `cumsum`：使用可微 reindex 零填充与 doubling scan，每轮保留独立 kernel；支持整数/bool 提升、负轴、展平、标量和空张量。不降 dtype、不转到 CPU，但相对原生 prefix scan 有 O(log N) 轮成本，归类为 functional fallback。

增强能力需要区分“核心已具备，可继续接入”和“确有核心缺口”：

| 能力 | 当前已验证的核心基础 | 仍需推进的部分 |
| --- | --- | --- |
| native vmap | CPU complex128 cast/乘法/real/归约与 grad；float64 JVP/VJP/nested VJP 二阶；same/different 随机策略 | linalg/numpy_code/sparse batching 与完整 pytree；插件默认 loop 不变，不做可能重复副作用的自动重试 |
| complex128 QR/RQ | CPU/CUDA 各 8 组非退化 tall/wide/batched 重构、正交性和相位不变加权平方损失的逐元素有限差分 | 退化/空矩阵及更多高精度组合仍需验证；旧“CUDA backward 仍错误”条目已删除 |
| DLPack | 连续张量、零拷贝与 ownership 基础 | 非连续布局与 stream 细粒度同步 |
| 随机 | CPU 原生 uniform/normal float32/64 | 真正独立推进与可恢复的 device generator，现有兼容 Generator 不满足 |
| 函数图缓存 | GPU `vcompiler.build(x*x+x)` 两组同 shape/dtype、不同值的输入正确，Python 仅执行一次 | CPU vcompiler 的 CUDA 头依赖需修；真实线路和变换组合先在插件验证，不把未验证等同于核心缺失 |
| sparse | CPU 核心 rank-3 COO to_dense、重复累加及 values 梯度 | coalesce/CSR/spmm 的二维限制与 coalesce 全量 host 处理；插件仍只公开 rank-2 matrix |

核心审计工具为 `tools/probe_core_enhancements.py`，每个 case 可独立执行并输出 JSON。QR/RQ 复查的最大逐元素梯度绝对误差小于 1e-9，不仅检查方向导数或前向重构。新增核心问题还包括 SGD dampening、sm90 CUDA float64 多行 CUB cumsum 的寄存器资源超限，以及多 profile 编译对共享 config.json 的非原子读写，详见 core-gaps。

P0 文档的证据边界已纠正：生成代码实际会登记 tensor slice inputs，因此撤销“首次没有登记输入”的根因断言；保留既有 CUDA 崩溃/空输入记录，具体优化失效链仍需定位。测试继续跳过该路径。

本批 CUDA 定向回归 **131 passed**：收缩 **38 passed in 1288.41s**，lexsort/std/optimizer **71 passed in 1662.98s**，cumsum **22 passed in 1303.71s**。其中 std 的两个 NumPy 空切片警告为预期；首次 JIT 编译及同 profile 并发等待计入耗时，不作为性能基准。这是本批定向回归，不代表完整 CUDA 或 complex128 profile 已验收。

所有 CUDA 编译进程结束后，CPU 全量回归 **257 passed in 1502.13s**，同样仅有上述两个预期警告。Black、mypy、capability drift 与 `git diff --check` 均通过；本批未修改 Jittor 核心或 TensorCircuit 仓库。

能力矩阵更新为 **55 verified-pass、29 partial、16 functional fallback、74 unverified、6 missing**：tensordot 与 lexsort 提升为 verified-pass；matmul/einsum 从 unverified 改为 partial，保留 mixed dtype 接受规则差异；cumsum 按实际执行路径改为 functional fallback。std 与 optimizer 扩充证据但维持 partial。

### 3.7 新核心验收与显式原生路径

2026-09-10：核心基线更新为 `063531e5`，同步 master 的 `c8cc3c26`；插件依赖版本更新为 `1.3.11.2`。本批不修改 Jittor 核心或 TensorCircuit 源码。

- CUDA MPS：上游 `a67c6be2` 为仍有 lazy consumer 的输入增加图结构存活计数，`d5604982` 将修复打入默认 `data.gz`。插件新测试覆盖 2/3/5 比特 Bell/GHZ、每种规模两次独立构图、两种 outcome、概率 0.5 和四次 batch sample，最终物化前不插入逐索引同步。首个隔离 CUDA 进程 **3 passed in 84.29s**，输出设备检查位于 host fetch 之前。旧 P0 条目从 core-gaps 删除，历史原因和验收保留于此。
- native vmap/VVAG：新增 keyword-only `native=True`，扁平化/重建插件 pytree，对 mapped 叶子和 batch size 提前校验。默认 loop 不变；native 函数只执行一次，不支持时直接报错且不自动重试。VVAG 在 transform 外准备求导目标，保留别名隔离和共享参数梯度求和。stateful random 在 native vmap 内提前拒绝，防止一次采样被静默广播。
- 接入时发现顶层 `jt.real/imag` 的兼容包装不识别 BatchedVar，导致 real expectation 仍是 complex dtype。插件改用已有正确 batching rule 的张量属性，complex-to-real cast 同样走该路径；保留严格实标量检查，新增 float/complex dtype 与梯度回归。另确认 nested vmap 直接返回外层共享 BatchedVar 会重复批轴和梯度；插件在核心错误广播前精确 fail-fast，未支持范围及纯核心复现保留于 core-gaps。
- 完整 native 回归另发现 `3 * BatchedVar` 的核心反向乘法分派把整数传给 `Var.multiply` descriptor，因首参数类型错误失败。纯核心 GPU 探针确认标量左侧加、减、乘、除均有同类错误；幂运算是通过前向与梯度的对照，不能泛化为所有反向算符失败。alias 梯度测试使用等价的 `BatchedVar * 3` 隔离别名合同，另对 scalar-left 乘法失败、不重试和 transform 上下文恢复建立显式回归；该核心边界没有被修复或隐藏。
- 原生 RNG：`set_random_state(seed, get_only=True, native=True)` 返回当前设备的 `jt.core.Generator`，绕过兼容包装丢失 CUDA ordinal 的路径。uniform/normal/categorical 保留 dtype、空形状与候选梯度；随机原语在设备上同步，状态按 Python 调用顺序推进，不能把它宣称为无同步或函数编译随机合同。categorical 使用现有设备扫描/searchsorted，避免原生多行 CUB 缺陷。
- RNG 验收另确认核心 CUDA float64 大批量采样的非零状态恢复错误：65536 个原始 uniform 样本全部无法重放，float32 对照正确，两条路径最终序列化状态却相同。原生路径明确标为 experimental，CUDA 工厂给出 RuntimeWarning；可靠 checkpoint 继续使用默认 NumPy。已将该核心失败拆为独立 strict xfail，前向分布和重新设 seed 的回归不随之豁免；不能用已通过的小形状恢复推导完整快照合同。
- CPU 全量首验在 176 项通过后发现 NaN 权重未被拒绝：原校验的自比较在核心 `-Ofast` 融合下失效。插件改用独立 `jt.isnan` mask，补充 float32/64 设备权重中 NaN/Inf 的前置拒绝、状态不推进及禁止 host fetch 回归；不使用 CPU 会将超大有限 float64 值误判的 `isfinite`。两条仍未解决的核心浮点语义问题均记录于 core-gaps。
- 高阶 AD：新增实数 inv/det、矩形与 batched native QR/RQ 的 Hessian-vector product，real/complex solve 的双参数 HVP，以及真实纠缠线路 Hessian 差分。PyTorch 始终隔离进程；wide QR 参考使用其可微方块 QR 组合，不调用 PyTorch 未实现的 wide backward。complex inv/QR/SVD/eigh 的高阶缺口不因此关闭。
- DLPack：新增 transpose/step/reverse、scalar/empty/singleton、源对象释放、连续 alias 与 capsule 单次消费的 CPU/CUDA 回归；非连续路径验证即时独立拷贝及物理设备，不把它描述为非连续零拷贝。
- GPU reverse 首验暴露 CuPy 13.6.0 的生产端缺陷：字节 strides `(-32,-8)` 被导出为 `(2305843009213693948,2305843009213693951)`，原因是其 [`size_t itemsize` 的无符号除法](https://github.com/cupy/cupy/blob/v13.6.0/cupy/_core/dlpack.pyx#L141-L235)。原始导出保留独立 strict xfail；消费者回归通过测试专用的合法有符号 stride capsule 验证，不在插件生产路径猜测修复 metadata。另记录 Jittor 超范围 flat span 转换未先检查异常的输入校验缺口，不能把这次失败描述为合法负 stride 不可用。
- 合法负 stride 的两种 CUDA dtype 均已通过；随后空形状 `(0,3)` 暴露独立核心缺口：CuPy 的零元素 null buffer 被导入为 `mem_ptr=nullptr` 的 Var，`executor.cc` 同步仍要求非空指针。该 CUDA 用例保留单独 strict xfail，不取消设备检查或用主机空数组绕过；空外部张量的完整互操作尚未验收。

本批完整 CUDA 回归：**356 passed、3 xfailed、27 warnings in 7238.78s**，共 359 项，无非预期失败。三个 strict xfail 分别为 Jittor 的 CUDA float64 非零 RNG checkpoint 恢复、CUDA 空 DLPack null buffer 同步，以及 CuPy 13.6.0 的原始负 stride 导出；不将外部生产端缺陷归因于 Jittor。警告包含 25 次实验性 CUDA Generator 的明确提示和两次 NumPy 空切片的预期警告。首次 JIT 编译包含在耗时内，不作为性能基准。

NaN 权重校验修复后的完整 CPU 重跑：**361 passed、2 warnings in 2183.26s**，无 skip/xfail，两条警告均为上述 NumPy 空切片预期警告。新增的两项设备权重 NaN/Inf 参数化回归使测试总数从 359 增至 361；此前 §3.6 的 257 项 CPU 全量属于旧核心基线，不作为本轮结果。修复后的原生 RNG CPU 整文件定向回归另为 **26 passed in 35.46s**。

最后的 RNG 权重校验小修改已追加 CUDA 整文件复验：**25 passed、1 xfailed、24 warnings in 69.97s**。新增的两项设备 NaN/Inf 校验均通过；唯一 strict xfail 仍为核心 float64 非零 checkpoint 恢复，24 次警告均为实验性 CUDA Generator 的明确提示。上面的 359 项 CUDA 全量发生在此小修改之前，本次按影响范围重跑全部 26 项原生 RNG 测试，不能将两批结果误写为最终 361 项单次完整 CUDA 回归。

Black、mypy、能力矩阵一致性和 `git diff --check` 均通过。当前能力矩阵为 **55 verified-pass、31 partial、16 functional fallback、72 unverified、6 missing**；显式 native 扩展仍为 experimental，不能将定向高阶 AD 与互操作通过扩大为完整 PyTorch parity 或 complex128 profile 验收。

### 3.8 refactor-2.0 基线迁移

2026-09-21：按后续实验统一基线要求，将本地 Jittor 从 `xiazhuo/scalar-array-jit-key@063531e5` 切换到跟踪 `origin/refactor-2.0` 的本地分支，目标提交为 `f34817660f239487d327c189fd4503da5e1c1f5e`。旧分支与提交保留，不将旧架构补丁自动合并或 cherry-pick 到重构分支。本次只更新基线、依赖元数据和验证口径，不修改核心或插件算子实现。

静态核对发现：新核心的原生 batching 模块为 `jittor.vmap`，插件仍直接引用 `jittor.batch_transform`，需要后续定向适配；函数式求导实现迁至 `jittor.autograd`，但核心明确保留了 `jittor.gradfunctional` 的别名，不能仅因旧文件不在就认定该入口失效。新分支安装、CUDA 工具链发现和兼容层边界也需按其环境指引核对。源码包版本仍为 `1.3.11.0`，已据此调整插件精确依赖；这不是功能降级或兼容验收结论。

后续顺序：

1. 核对 editable 来源、模块别名、原生 vmap 入口及 CPU/GPU profile；先做最小 CPU 导入、真实张量运算和线路 smoke，不以导入成功代替数值验收。
2. 在同一新基线上串行复验多目标 AD、CUDA MPS measure/sample、native vmap/VVAG、Generator 与 DLPack；保留 PyTorch 隔离进程参考。
3. 逐项复验旧 core-gaps 和 strict xfail；新分支通过后再删除已解决项、调整 fallback 或失败预期，不盲目移植旧修复。
4. 用新基线结果更新能力矩阵，扩大到 CPU 全量与受影响的 CUDA 回归。旧 CPU 361 passed、旧 CUDA 全量及 RNG 追加回归仍只属于 §3.7 的 `063531e5`。

安装与静态检查：已用 `editable_mode=compat` 重装本地核心和插件；核心元数据为 `1.3.11.0`，editable 来源及无需执行模块的 `find_spec("jittor")` 均指向本地 checkout，插件依赖与之匹配。`uv pip check`、Black、mypy、能力矩阵一致性和 `git diff --check` 均通过。本次未执行 Jittor 运行时导入或新基线 CPU/CUDA 数值测试，不宣称安装成功或上游验证报告等同于本地 TensorCircuit 后端通过。

### 3.9 refactor-2.0 定向回迁与核心缺口复验

2026-09-21：验证基线为 `f3481766` 加本轮本地修补，不代表裸上游提交已具备回迁能力。
本轮核心补丁现为 `94b3642c5d3380087fcf04831eb8dea78f0e0273`。原验证提交 amend 时仅撤出三个报告/索引/问题总账文档，代码与测试未变；报告暂留本地，不随核心补丁提交。
旧目录与 owner 已变化，因此按相关旧提交核对移植，没有整批 cherry-pick。

- 核心回迁 cast batching、BatchedVar 与函数式 AD 的组合、complex64 标量桥接及 `.item()`、基础复数 JVP、SVD/eigh 的部分一阶梯度；修正 vmap 对新 max/min 返回值的处理。
- 新发现并局部修复双 scalar 类型提升：`3 * sum(float64)` 原先得到 float32，反序为 float64。修正在核心宽度推断，不给插件最终结果补 cast。新回归覆盖真 0D/归约、换序、精度、ternary 和一二阶梯度，CPU **9 passed、9 CUDA skips**。
- 插件迁移 `jittor.vmap` 入口、归约位置参数与原生返回值、实数 `sign` 和设备属性。RQ 已能由 QR 正确组合；高阶差分改用对应的 TensorNetwork RQ 约定，不把已移除的 native `rq` 当作插件必需能力。
- 插件归约补齐显式轴的并列极值首项梯度、logical scalar 的 sum/mean identity 和轴边界校验；不将 adapter 的规避视为原生 vmap 已修复。设备迁移改用可微 `cpu()/to_device()`，即使 lazy tensor 当前报告同一设备，也建立 copy 节点固定位置，避免它随另一 GPU 的输入漂移。
- 新基线已含 scalar ArrayOp JIT key 修补；显式 `JITTOR_HOME` 不再改写共享配置；CPU 的融合 NaN 分类和 float64 isfinite 探针通过。已解决问题不再保留在 core-gaps。
- complex128 尚未注册，连带阻塞部分 complex64 门常量构造；SVD 联合重构梯度仍错，不能把移植的分别相位不变损失公式当作完整修复。两者列为 P0。

构建条件：Python 3.11.13、Jittor 1.3.11.0 editable，PyTorch 2.5.1 CPU 在独立进程。
JuiceFS 的 oneDNN 解包等待导致一轮中断，未计为通过或数值失败；后续使用独立的本机临时 lab 缓存和 `use_mkl=0`，不宣称默认 oneDNN profile 已验收。CPU/CUDA 首次 JIT 串行，pytest 使用 `--capture=sys`。

核心 CPU 定向回归（复数标量/函数式 AD、vmap、谱分解、既有 complex64 linalg、整数 promotion）：**93 passed、51 CUDA skips、1 SVD joint xfail**。SVD 的严格预期失败已确认发生在数值断言，不是构建失败；隔离 PyTorch 的联合重构梯度参考误差约 `5.96e-7`。

核心 CUDA 定向回归：**65 passed、48 CPU deselected、1 SVD joint strict xfail**，1511.01 秒。通过项为 9 项双标量精度提升、6 项复数标量/JVP、32 项谱分解一阶梯度及 18 项 native vmap；SVD 联合重构数值错误在 CUDA 同样确认。

插件 CUDA 最终定向回归：**265 passed、6 deselected、4 strict xfailed**，1278.51 秒，无非预期失败。范围包含 161 项归约边界、14 项设备语义、sign、AD/aliasing、native vmap、10 项 QR/RQ value/grad/HVP 差分，以及 RNG checkpoint 与 DLPack 标量/空/单例输入。4 个预期失败是 null 空 CUDA DLPack 的导出元数据和三种 RNG checkpoint 组合；6 个排除项是 complex128 相关用例及其间接影响的参数化线路，不算通过。7 次警告均为实验性 CUDA Generator 的明确提示。

插件 CPU 最终定向回归：**271 passed、5 CUDA skips、6 deselected**，386.69 秒，无非预期失败。在上述插件定向范围上加全部基础 measure/sample；排除项同样是 complex128 及间接受其影响的参数化线路，不算通过。1 次警告为上游环境变量旧名的弃用提示。

核心 `--tier core` 两模式门禁：native **95 passed、3 failed、41 skipped、1 xfailed**，Torch 兼容模式 **212 passed、3 skipped**；整体未通过。native 首个失败是 `test_node_order` 的固定调度序号阈值，随后两项对象计数失败；独立进程复查及边界见核心报告。不修改或放宽门禁断言，也不以定向数值回归通过覆盖它。

两项计数另在新 native 进程隔离执行：`number_of_hold_vars` 通过，`relu_memopt` 仍以 43 个非空 Var 超过阈值 33，结果 **1 passed、1 failed**。因此不能把所有计数失败都归因于前序 traceback；尚未定位的门禁问题与已确认的数值/接口核心缺口分开记录。

结构检查曾分别停止于旧分支残留字节码目录（68 passed、1 failed）和新增报告缺少 toctree 入口（88 passed、1 failed）。已将三个仅含 `.pyc` 的退役目录移到 lab 备份、补齐导航，两处独立回测 **2 passed**；完整 1378 项结构检查未完成，不将局部结果记为全量验收。插件 Black、mypy、能力矩阵漂移、静态合同、shell 语法及双方 diff check 均通过；核心仓库布局/文档治理及绑定生成对照通过。

原始日志未版本化，位于同级 lab 的 `_state/tensorcircuit-refactor-20260921/`；核心报告为 `jittor/docs/results/2026-09-21-tensorcircuit-refactor-verification.md`。

CUDA 基础 measure/sample 本轮 **7 passed**：包含 Circuit、DMCircuit、MPSCircuit（2/3/5 比特、重复 lazy 构图）与 U1Circuit。MPSCircuit 旧生命周期错误未复现。首次失败实际是 CuPy 从系统 CUDA 12.9 加载 cuSOLVER，而 Jittor 已加载所选 CUDA 12.2 的 cuBLAS；GPU profile 统一 `CUDA_PATH` 和动态库搜索顺序后通过，并核对了真实加载路径。该环境错误不列为核心缺陷。大样本 float64 非零 RNG checkpoint 同轮仍 **1 strict xfail**。

原生 CUDA CUB cumsum：float32/float64 × `(2,2)`、`(4,)`、`(2,2047)`、`(2,2048)`、`(2,2049)`、`(2,4096)` 共 **12 组前向及一二阶梯度通过**，输出真实驻留 device，CUDA 错误码均为 0。当前包含 `cb823778` 的线程配置修补，旧 float64 多行错误从 core-gaps 删除；更多轴和其他实际架构可继续扩围，不是仍未修复的同一缺陷。插件原有扫描 fallback 本轮不替换。

原生 CUDA RNG 的独立 checkpoint 探针发现范围扩大：float64 uniform、float32/float64 normal 各 65536 个样本全部不匹配，float32 uniform 对照通过；四组最终状态字符串均相同。警告及 strict xfail 扩到已实测的三种失败组合。DLPack 非连续 slice 的 CPU/CUDA copy=False/True 均错误；null 空 CUDA buffer 已能导入/同步，剩余错误位于导出设备元数据。原始结果见 `cuda/core-boundaries.log`，不把这些探针混算为 pytest passed。

最终 CPU 独立探针确认 float32/float64/complex64 多目标梯度的值、dtype 和设备检查通过，float64 使用 `2e-12` 容差；RNG 四种 65536 元素非零 checkpoint 均逐项一致。原生 vmap 的外层共享值、逻辑标量归约和非法负轴三项缺陷在 CPU/CUDA 均复现。工具日志与 pytest 计数分开保留。

后续测试扩围（不是已确认核心缺陷）：更长的 MPS 对象释放压力、complex jacfwd/jacrev/Hessian、inverse trigonometric/hyperbolic 的 branch cut/梯度、cond/switch eager 语义、更多 optimizer state/稀疏异常边界，以及全量插件 CPU 回归。未跑的覆盖不自动提升能力矩阵状态。

### 3.10 旧分支差异审计与 native vmap 边界修补

2026-09-22：重新 fetch 后，远端 `refactor-2.0` 仍为 `f3481766`，修复分支为 `94b3642c`。本节基于此提交加 native vmap 补丁，对应提交 `7575cf92d0bf7326ed43a2cf5d98686b921bb2ba`；不把原始 `063531e5` 的完整回归统计外推到新分支。

| 范围 | 与旧 `063531e5` 的区别 | 当前判断 |
| --- | --- | --- |
| complex128 | 旧分支的 registry、NumPy/DLPack 和计算链路没有完整迁入 | 明确迁移退化，P0；部分 complex64 门也受中间常量影响 |
| DLPack 非连续导出 | 新原生 stride view 与仍按连续内存导出的桥接不匹配 | CPU/CUDA 已确认错误，P1 |
| sparse COO | 丢失旧元数据入口与 rank/nnz/整数索引校验 | CPU 构造级探针确认，新增 P1；不执行非法稀疏对象 |
| SVD 联合梯度 | 旧公式同样删除 U/V 对角相位项，旧通过项未覆盖联合重构损失 | 扩围发现的 P0，不据此声称是重构新增 |
| SGD、CUDA RNG | dampening 和 float64 uniform checkpoint 为旧问题；normal 大 checkpoint 为新增发现范围 | 保留 P1，缺旧分支同尺寸对照时不称迁移回归 |
| MPSCircuit、CUB cumsum | 旧阻塞在新基线对应定向测试通过 | 按 §3.9 关闭，不重新加入活动缺口 |

本轮 native vmap 修补三处逻辑/物理批轴边界：

- 逻辑标量使用临时 singleton 轴执行原生归约，保留 dtype 提升与梯度，不让空 dims 归约 batch；显式空轴序列也只归约逻辑轴。
- 在位移轴编号前校验逻辑 rank，非法正/负轴不得落入 batch 轴。
- 内层输出仅携带外层 wrapper 时，只插入当前 batch 轴并保留全部外层 level；插件移除对应 fail-fast guard，仍只追踪一次，不自动回退重跑。

新增核心回归在修复前得到 **4 failed、4 CUDA skips、62 deselected**，证明能捕获原错误。修复后首轮有 10 个测试参考构造错误（float64 默认降精度、NumPy bool 标量未被接受），已显式传 dtype 修正参考，而非放宽结果断言。最终 CPU 核心 vmap **56 passed、38 CUDA skips**，插件 native vmap/归约 **201 passed、4 deselected**；排除项为 complex128 与受其影响的参数化线路，不计为通过。

核心 CUDA vmap 同一组回归 **56 passed、38 CPU deselected**，595.48 秒；session sentinel 确认 collected/executed 均为 56。新增边界测试在 host 转换前核对输出/梯度真实驻留 device。范围为 native 模式，不宣称可选 Torch paired-return max/min 的逻辑 0D 合同已验证。

插件 CUDA native vmap/归约 **201 passed、4 deselected**，59.38 秒；排除范围与 CPU 相同。CPU/CUDA 均使用所选源码树及已有本机隔离缓存、`use_mkl=0`，首次 JIT 串行。上述三项 native vmap 缺陷关闭；插件解除外层共享输出的精确 guard 后要求配套核心补丁，不能搭配裸上游基线宣称安全。Black、mypy、能力矩阵漂移检查、双方 diff check 及核心布局/文档治理检查通过。

本轮重跑核心 `--tier core`，native **95 passed、3 failed、41 skipped、1 xfailed**，Torch **212 passed、3 skipped**，合计 **307 passed、3 failed、44 skipped、1 xfailed**。仍是 §3.9 的 `test_node_order`、`test_number_of_hold_vars`、`test_relu_memopt`，不声称通用门禁已通过，也不放宽阈值。

按 Torch 进程模式启动完整 `tests/structure`（`-x --capture=sys`），运行约 8 分钟后主动中断。此前只有通过进度，尚无完整 pytest 结束摘要；因此记为**未完成**，不计为结构门禁通过。三个暂缓提交的核心文档仍只保留本地改动，不混入本轮源码提交。

该批新增 `vmap_broadcast`、`sparse_contract` 只读探针，并将已修 `vmap_edges` 的 shape/梯度/非法轴转成明确通过断言。当时普通 broadcast batching 仍失败，未随外层共享输出修复关闭；DLPack 两项 deleter 源码风险、sparse 迁移遗漏及 SGD 多后端 owner 一并记入 core-gaps。前三项的后续修补见 §3.11。原始日志未版本化，位于同级 lab 的 `_state/tensorcircuit-followup-20260922/`。

PR #5 的公开 CI 与数值结论分开：2026-09-22 核对 [PR 检查](https://github.com/514flowey/jittor/actions/runs/35690109033) 和 [f3481766 基线检查](https://github.com/514flowey/jittor/actions/runs/35586703099)，基线的 Structure 八项及英文文档构建已失败。CPU/CUDA workflow 的 job-level `env` 引用了该位置不可用的 `runner.temp`，Python 3.7 任务在 Ubuntu 24.04 的解释器安装阶段失败，均未开始对应数值测试；相关配置不在回迁 diff 中。其余 nox、文档及镜像失败缺少完整日志，不能全部归为环境原因或证明补丁无新增问题。匿名 job-log 下载返回权限错误；后续需要登录后的日志，不要求把 token 发到聊天中。

### 3.11 推送前的局部安全修补

2026-09-22：再次 fetch 确认上游 `refactor-2.0` 仍为 `f3481766`。在 §3.10 的核心提交之上继续修补三处已定位的问题，不扩展为 dtype、存储模型或优化器状态的重构。补丁分别为广播 `f1cc2414`、SparseVar `78c9c92a`、DLPack `38b5b3ca`；最终配套核心提交为 `38b5b3ca82edd5abdf8e1aba13469754eeb9948d`。

- **broadcast batching**：`_apply_broadcast` 将已有物理批轴误作新插入轴，隐式扩维又可能让右对齐跨入批轴。现在先按逻辑 rank 补齐插轴，再平移到批轴之后；补上 BatchedVar 方法及 `jt.broadcast_var` 别名。回归覆盖隐式/显式/负轴、部分插轴、singleton、标量、较短目标 shape、两层 vmap、非默认 in/out axes、四个入口、mapped target/shared source、dtype 和梯度。float32 检查二阶梯度，complex64 检查一阶梯度；重复插轴编号在 vmap 内明确拒绝，不声称与普通 broadcast 的去重行为相同。
- **SparseVar 迁移遗漏**：恢复 `.nnz`、`.dtype`、`is_sparse()` 及 indices rank/坐标维数、values 的 nnz、整数索引 dtype 校验。保留高维 COO 存储、zero-nnz、values 尾维和输入对象身份，不引入复制或稠密化。非法输入只检查构造时报错；有效 int32/int64 索引的 COO→CSR→COO 与 values 梯度实际执行。complex64/uint8 的元数据测试不等于所有稀疏 kernel 已验收。
- **DLPack deleter**：版本检查移到读取 `dl_tensor` 之前，报错用版本号在 producer 回调前的副本，正常导入的 classic/versioned 释放回调允许 NULL。安全测试 producer 保留全部内存，回调仅计数并可将 major 改成 777，从而捕获旧实现释放后读取字段的问题，不主动制造悬空地址。只读 peek/公共导入的预检失败保留原 capsule；直接核心导入不兼容版本时消费 capsule 并释放一次。另检查有效 capsule 的别名寿命、未消费 GC、校验失败后重试；NULL deleter 在隔离子进程中执行并检查完成 sentinel。

新增测试修复前：broadcast **20 failed、20 CUDA skipped、76 deselected**；SparseVar **22 failed、40 deselected**；DLPack 三项安全版本探针 **3 failed、8 deselected**，旧报错确实读取到被回调改写的 777。修复后 CPU 合并回归 **157 passed、97 deselected**，95.53 秒；包括核心新旧 vmap、COO/CSR、原有 DLPack 及新增生命周期测试，session sentinel 确认 collected/executed 均为 157。插件 native vmap/VVAG、归约及 DLPack 布局 **215 passed、4 deselected**，45.13 秒；complex128 及其影响的参数化线路仍排除，不计为通过。

同一源码树的 CUDA 核心定向回归 **143 passed、97 deselected**，629.71 秒，session sentinel 确认 collected/executed 均为 143。其中 132 项是 CUDA profile 的 vmap/COO/CSR 测试，11 项是 CUDA 构建下使用 CPU producer 的 DLPack 生命周期测试，后者不冒充 GPU buffer 验收。有效 CUDA 运算在 host fetch 前核对设备；非法稀疏输入仍停在构造阶段。CPU/CUDA 首次 JIT 串行，`use_mkl=0`，使用 §3.10 相同本机缓存及 CUDA 12.2/sm90 环境。CUDA 预检首次因探针把 `location()` 的期望误写为 `cuda` 而失败；改为源码实际的 `device` 并同时核对 `__dlpack_device__()==(2,0)` 后，正确源码路径及完成 sentinel 均通过，未为此修改核心或放宽测试。

插件 CUDA 同组集成回归 **213 passed、4 deselected、2 strict xfailed**，159.04 秒，无非预期失败。两个 xfail 分别为 CuPy 13.6.0 的负 stride 导出及 Jittor null 空 CUDA buffer 的导出设备元数据；真实 GPU DLPack 的连续别名、versioned copy 及非连续导入副本由该组覆盖。广播 VVAG 的新增 float32/complex64 用例同时验证 trace 一次、值、梯度及物理设备。

再次运行 `tools/run_test_suite.py --tier core -- --capture=sys`：native **95 passed、3 failed、41 skipped、1 xfailed**（58.46 秒），独立 Torch 会话 **212 passed、3 skipped**（191.53 秒）；合计 **307 passed、3 failed、44 skipped、1 xfailed**。失败仍为 §3.10 的三个相同测试，没有新增失败，但不能称通用门禁全绿。两种模式均先完成正确源码树的镜像预热并输出 ready sentinel。

新增测试的三项结构检查 **3 passed**（34.08 秒）：无测试模块互相导入、无收集阶段后端副作用、全部测试文件被 CPU 门禁覆盖。此次只执行这三个节点；§3.10 的完整 structure 会话仍记为未完成。核心仓库布局/文档治理、测试文件 Python 3.7 格式检查，以及插件 Black、mypy、能力矩阵漂移和双方 diff check 均通过。

非连续 DLPack 导出、null 空 CUDA buffer 元数据/释放、span 校验和 ownership 转移异常安全不随 deleter 局部修补关闭。SGD 的 portable/CUDA/ACL/FSDP 需统一验收，不在本批只改一条路径。P0 的 complex128 与 SVD 联合重构梯度保持未闭合。原始日志位于同级 lab 的 `_state/tensorcircuit-followup-20260922/safe-fix-*.log`，未纳入版本控制；三个暂缓提交的核心文档不混入源码提交。

### 3.12 上游合入后的集成修补与扩围

2026-09-24：同步 `origin/refactor-2.0@e40cb0db7150ce2ab7eef8af3ae0b73a3dd15844`，从原修复分支 `38b5b3ca` fast-forward；上游已合入 PR #5，并增加 complex128、SVD 联合相位项、SGD 常规 dampening、cumsum/solve batching rule。以该提交加本节局部补丁验证，不从旧 `063531e5` 继承结果。

最终核心修复提交为 `d698dded85b1245d3301a98e4580102a1d4262b5`。本节保留各轮先后次序；官方 core 和完整 structure 会话先于最后的 bridge 高阶补丁，不能当成最终树的全量复验。

集成时发现并修补以下局部遗漏，先保留修前失败证据，再做定向复验：

- 通用复数 bridge 的 `shape[:-1] or [1]` 再次把标量 `()` 改为 `(1,)`；保留空 shape，覆盖 complex64/128、reinterpret view/备用 kernel 的标量前向。原测试的一/二阶直接复数求导没有穿过 roundtrip bridge，不将其计为 bridge 高阶验证；补充 roundtrip 与两个单向桥接的不等权实虚损失，CPU 修前 **6 failed、6 passed、12 CUDA skipped、18 deselected**（40.93 秒）。失败均为 fallback 二阶链路：反向直接调用无梯度的 raw `jt.code`，继续求导时还将 None cotangent 传给 raw helper。两种反向改为调用互为伴随的 Function 包装并保留 None，不只添加空值检查；修后结果另列。legacy 私有 complex64-only 类未改动，不外推其高阶能力。
- binary 仅提升输出 dtype，实际仍对原宽度操作数计算。`complex64 * float64` 物化时报 C++ 无法将 complex64 赋给 complex128；构造 binary 时将两输入显式 cast 到共同复数宽度。回归包含加减乘除、比较、双顺序、乘法两路梯度、广播和二阶梯度；比较另检查相等、仅差 `2**-40` 及 NaN。未改写原有 promotion 规则，不据此声明与 PyTorch 全类型提升矩阵一致。
- DLPack 导入遗漏 `kDLComplex/bits=128` 映射，合法 NumPy complex128 producer 被拒绝；补齐映射，检查 classic/versioned、scalar/vector、精度、源引用释放后值仍可用及二次消费拒绝。stride/空存储/异常 ownership 的独立缺口仍保留。
- COO coalesce 在 `jt.array(np64).cast(original_dtype)` 中先降位，float64 小量丢失、int64 值及大坐标损坏。改为创建时显式 dtype，inverse 保持 int64；测试只用 3 个 nnz，大坐标禁止 densify。修前 **4 failed、4 CUDA skipped**；仍是 host coalesce，不冒充设备内去重。
- 原生 complex64 scan 单独物化复现缺少 `operator+=`。在核心物理 Var 的 `_scan_2d` 入口复用实部/虚部的实数扫描 kernel，再以实虚对 view 重组；先处理非连续输入，不依赖 BatchedVar 的 stack/view 规则。最初“虚部乘 i”的候选在 4 个 Inf/NaN 测试中污染实部，已弃用；最终不做该复数乘法，也不经 `jt.stack` 的默认 array dtype 转换。新增原生测试包含 complex64/128、长度 4099、非连续 slice、非末轴、一阶梯度和非有限分量独立性。

- `tensordot` 全轴收缩仍按旧约定强制返回 `(1,)`；插件的 float32/complex64 现有测试均在与 PyTorch 零维 shape 对照时失败。当前 reshape 已支持空 shape，改为按剩余自由轴直接 reshape；新增 float32/complex64/complex128 的整型/显式收缩轴、两路解析梯度和非收缩 singleton 保留回归，不使用全局 squeeze。另将内部 `jt.nn.matmul` 改为已安装 batching dispatch 的 `jt.matmul`，避免 native vmap 的 BatchedVar 落入原始 storage-view 探测；新增 mapped left/shared right 的前向及求和后两路梯度测试。
- 稳定排序参数未随重构迁移，插件 lexsort 的 `stable=True` 被拒绝。只恢复旧补丁中必要的构造参数、CPU `std::stable_sort` 与 STABLE JIT key，保留新 backend capability 路由和默认不稳定行为；CUDA CUB 仍使用其已有稳定排序。公开 `sort` 同步透传该参数，新增长重复键、升降序、非末轴、int32/64 index、交替 JIT 模式和值梯度测试，不扩展为 ACL/native vmap 支持声明。
- `_Cumsum.grad` 直接暴露不透明的反向 scan kernel，高阶 AD 中还会收到 `None` cotangent 并触发 `x.dtype` 异常。改为保存扫描方向，backward 调用可继续求导的相反方向 `_Cumsum`，且保留缺失 cotangent 为 `None`。验收使用非零 HVP 和实数三阶导数，不通过只添加 None guard 来掩盖断链。
- 原生 `mod` 的除数梯度漏乘 `dout`。修前加权 scalar/broadcast × float32/64 四项均失败；乘回上游梯度，保留原生 floor remainder 合同，与插件的 fmod 合同分开验证。

插件同时适配原生 API：不依赖可选 Torch 门面的 `~Var`/`jt.complex`，改用显式 `logical_not` 与实虚对 view；去掉已过时的 floor-divide 二次取整修正，并把原生 floor remainder 转为 PyTorchBackend 的 fmod 符号约定。随机算法、采样次数和默认 NumPy 状态策略不变。设备移动旧测试只对已物化的同设备 tensor 检查对象身份，懒 tensor 显式固定设备时允许合同要求的复制；未为此改变生产设备逻辑。

插件只对 native vmap 的 BatchedVar 启用原生 cumsum 规则，保留普通 Var 的高阶可微 fallback。新增 45 项覆盖 float32/64、complex64/128、axis=None/0/-1、嵌套、整数提升、标量、轴异常、非有限分量及一阶 AD；不取回输入、不逐样本循环。这组测试不推广为 native vmap 的任意高阶变换支持，原生 scan 高阶导数另由核心 HVP/三阶测试验收。SGD 常规非零 dampening 测试由断言旧错误轨迹改为独立 PyTorch 三步轨迹对齐。

插件 DLPack 导出增加 fail-fast：物化原生 Var 的布局元数据后，非连续存储明确拒绝并提示 `.contiguous()`；不取回 host、不隐式复制，也不展开 native vmap 的物理 batch。连续且带 offset 的 view 仍走原生零拷贝路径。新增 slice/零 stride 广播的前置拒绝、显式连续化及 offset alias 测试，并用导出后再修改外部 producer 的方式加强原有零拷贝验收；具体执行结果单列，原生 stride 导出缺口仍保留。

新增联合 SVD 回归每个 profile 16 项：backend/native × complex64/128 × square/tall/wide/batched-tall。使用非零且分离的受控谱，`Re〈(U*S)@Vh,P〉` 的解析梯度为 P；核对 dtype/shape，并在任何 host fetch 前检查输入、因子、重构、loss 与梯度的真实驻留。backend batch 明确使用默认 loop vmap，不宣称新增 native SVD batching。

核心 CPU 定向回归 **123 passed、111 CUDA skipped**，351.86 秒；追加 mixed 比较/广播二阶边界 **2 passed、2 CUDA skipped、80 deselected**，30.95 秒。包括上游 complex128 和 SVD 联合重构的解析、有限差分、独立 PyTorch 对照，以及本轮四处修补和 DLPack 生命周期旧回归。session sentinel 与逐项结果均存在；CUDA skips 不计通过。

补齐上述排序/高阶 AD/API 适配前，完整插件 CPU 执行 **626 项：583 passed、38 failed、5 CUDA skipped**，2962.79 秒。38 个失败归为稳定排序 20、scan 高阶 2、除法适配 2、原生 weighted choice 10、native vmap 线路收缩 1、懒设备对象身份旧断言 1、复数随机构造 2。新 division 边界文件在该轮收集后加入，不包含在 626 项中。此完整结果保留在 `plugin-full-cpu-final.log`；后续修补复验须单列，不将定向通过改写为完整测试全绿。

扩大修补后的核心 CPU 定向复验 **194 passed、179 CUDA skipped**，274.22 秒，日志 `core-cpu-final.log`；不包含其后新增的 bridge 组合回归。原生 scan 的 12 项四 dtype/三轴形状非零 HVP、2 项实数非零三阶导数，稳定排序的 16 项及 3 项旧公开 API 回归，tensordot 的 12 项形状/梯度和 6 项 batching/共享输入梯度，以及 4 项加权 mod 两路梯度均通过。CUDA 结果独立记录，不计入 CPU 通过数。

CUDA 首轮核心定向数值回归 **179 passed、180 deselected**，2332.86 秒（`core-cuda.log`），但门禁退出码为 1：`_is_accelerator_case` 只识别 `_cuda`、`/cuda/` 等名称，漏掉 `[cuda-float64]` 参数化用例，导致加速器计数为 0。测试内 GPU 驻留断言已通过，不等于整个门禁成功；补充完整 backend 参数标签识别及九项正/反例，最终带最低执行计数的重跑结果见下，没有关闭执行门禁。

插件 CUDA 的 native cumsum **45 项**、SVD 联合梯度 **16 项**均通过；MPSCircuit `measure/sample` 的 **2/3/5 比特三项**也全部通过，保持重复 lazy 构图并核对关联、概率及实际 GPU 驻留。该结果来自 `plugin-target-cuda.log`，整个批次汇总另列；不能把其中已完成的子集当成整个 CUDA profile 的验收。旧 MPS 测量阻塞不再列入 core-gaps。

该 CUDA 定向批次最终为 **237 passed、10 failed、3 strict xfailed、32 deselected**，3089.14 秒，共执行 250 项。10 个失败全部来自新增浮点特殊值：fmod 零符号、有限数/Inf 的 floor_divide 与 fmod，以及十进制除数的两种运算，各含 float32/64；除法的有限输入、加权梯度和 floor_divide 零符号对照通过。三项 xfail 是原生 RNG 非零 checkpoint。复杂 pytree/aliasing、native vmap/VVAG、lexsort、随机常规合同、设备拷贝及全轴收缩回归均通过，未选入的 32 项普通收缩用例不计通过。该批 31 个 warning 包含 30 次实验性 RNG 提示和一次旧环境变量命名弃用提示；耗时含 JIT 编译，不作性能结论。

插件修补后 CPU 定向复验 **149 passed、6 failed**，386.22 秒（`plugin-repaired-cpu.log`）。完整 CPU 中原先 38 个失败均在对应定向回归中转为通过；六项失败全部来自新增浮点边界：float32/64 的 fmod signed zero、有限数除 Inf 的 floor division/fmod。整数和精确二进制有限数、广播、大 int64、加权两路梯度及 floor-divide signed zero 对照通过。不能由这批定向复验宣称完整 CPU 重新全绿。后来加入的十进制除数 CPU 用例另以未标记会话复现 **4 failed、24 deselected**（10.91 秒，`decimal-division-cpu.log`），与 CUDA 的四项失败一致。两设备各十个已复现的数值缺口改为 strict xfail；形状、dtype、设备检查单独抛 RuntimeError，不能被这些数值 xfail 掩盖。

独立真实 PyTorch `2.5.1+cpu` 进程另核对 signed zero、finite-over-inf、decimal-divisor × float32/64 × floor_divide/fmod **12 组**，与新增测试的 NumPy oracle 逐元素及零符号完全一致；确认未导入 Jittor。日志为 `torch-division-oracle.log`，不计入 Jittor pytest 通过数。这些失败不是参考框架之间的语义差异。

09-24 原始 DLPack 独立探针再次确认：CPU/CUDA 非连续 slice 的 `copy=False/True` 四种组合都丢失 stride，shape/dtype/device 正确但值错误；CUDA `(0,3)` float64 null buffer 导入后设备查询/导出仍报 `location none`。分别记录在 `interop-slice-{cpu,cuda}-{false,true}.log` 和 `interop-empty-cuda.log`，五项探针均以非零退出，不混作 pytest 通过数，也不被插件新增的拒绝保护关闭。

官方 `tools/run_test_suite.py --tier core` 的 native CPU 会话为 **95 passed、3 failed、41 skipped、1 xfailed**，611.89 秒。失败是 `TestCore.test_node_order`（更新顺序从 35 开始，阈值从 14 开始）、`test_number_of_hold_vars`（42，期望 0）及 `test_relu_memopt`（75，上限 33）。独立 Torch 兼容层为 **212 passed、3 skipped**，1041.13 秒；两会话合计 **307 passed、3 failed、44 skipped、1 xfailed**，门禁退出码 1。独立 cache 的首次核心编译成功，耗时不作运行性能结论。

三个失败节点随后分别用独立 CPU 进程复验：hold-vars **1 passed**（13.80 秒）；relu **1 failed**（16.07 秒），存活 Var 为 43、bool 为 10；node-order **1 failed**（15.92 秒）。两项独立失败均未放宽阈值，不能把 relu 失败完全归因于先前失败帧，也不直接诊断为内存泄漏。源码表明 node-order 比较的是绝对执行段序号，MKL 与非 MKL 图分段不同；本机 `use_mkl=0`，完整因果仍待执行计划对照。

完整 structure 会话为 **1380 passed、3 failed、4 skipped**（2386.81 秒）。三项分别为：暂缓提交的未跟踪报告使生成 MANIFEST 多一条 include；旧 `python/jittor/extern` 只残留三个 `.pyc`；新增 stable argsort 后端能力检查被旧统计算入维度检查。未修改 MANIFEST，也未提交该报告；旧缓存可恢复移至 lab 的 `legacy-extern-cache.GvAaxo/`；维度统计单独断言并扣除新增后端检查，原维度总数仍为 11。后两项及硬件计数/错误分类整组静态复验 **91 passed**（1.71 秒）。完整 structure 未重跑为全绿；另有一个 ACL dtype 文件收集 0 项、会话中仅提示，不能视为该文件已验收。

插件 DLPack 布局/导出保护 CPU 首轮 **21 passed**（2.67 秒，`dlpack-guard-cpu.log`），包括四种非连续输入前置拒绝、显式连续化、带 offset 的外部别名和 native vmap 导出拒绝。CUDA 结果另列，不从 CPU 外推。

argsort 的两个 `.pyi` 签名通过真实 native binding 加生成器转换逻辑的定向核对，包含参数名、默认值、stable bool 类型与文档。完整 `gen_ops_stub` 会在多行 `Var.dlpack` 声明处因单行正则解析抛 IndexError，日志 `argsort-stub.log`；定向检查仅选择 argsort，结果在 `argsort-stub-scoped.log`，不宣称整个 stub 已重新生成。该工具链限制不混作 TensorCircuit 数值核心缺口。

加入 bridge 高阶修复后的最终核心定向回归：CPU **206 passed、191 CUDA skipped**（104.16 秒），CUDA **191 passed、206 deselected**（222.61 秒），均退出 0。新增 bridge roundtrip 和双向不等权损失每设备 12 项全部通过，含 complex64/128 与 reinterpret/fallback；不外推非连续 bridge、任意高阶或生命周期压力测试。CUDA 保持 `JITTOR_TEST_REQUIRE_CUDA=1` 和最低执行数 1，session sentinel 记录实际执行 191 项；`test_dlpack_lifetime.py` 和旧 `TestSortStable` 在 CUDA 过滤下没有执行，不计入该设备结果。

最终插件 CPU 收尾批次 **106 passed、10 strict xfailed**（53.14 秒），共 116 项，覆盖 native cumsum、SVD 联合 AD、除法、DLPack、SGD 常规 dampening 与 RNG 非零状态恢复。十项 xfail 仅为前述浮点数值缺口；CPU 四种 RNG checkpoint 组合均通过。日志为 `final-{core,plugin}-{cpu,cuda}.log`，不替代前述完整 626 项 CPU 会话的记录。

同一收尾批次 CUDA 为 **101 passed、15 strict xfailed**（150.94 秒），共 116 项，无非预期失败。15 项为浮点边界 10、RNG 非零 checkpoint 3、DLPack 空 CUDA 元数据 1 和 CuPy 负 stride producer 1；后者是已知 producer 边界，不误列为 Jittor 数值缺陷。DLPack 的新增拒绝、显式连续化和带 offset 零拷贝回归在 CUDA 也全部通过，整组为 **19 passed、2 xfailed**。最终验证脚本五个命令均退出 0，核心 CUDA 保持真实加速器执行门禁。

插件 Black（41 个文件）、配置范围内 mypy（4 个源码文件）、能力矩阵漂移与双方 diff check 均通过。当前阶段是上游集成后的语义扩围与 beta 门禁收口；关键 TensorCircuit 路径的定向通过不等于完整 CPU/CUDA profile 或整个 Jittor 分支已验收。

09-24 的独立 CPU 最小探针还确认：SGD 中途开启 momentum 得 0.64 而非 0.6；native vmap 对共享 target 求梯度返回三行总梯度 6 而非逐样本 1/2/3；mapped A/shared matrix RHS 的 solve 在 NumPy 1.26.4 报 RHS 维度不匹配。源码进一步定位 solve 输出分配/广播梯度归约、SGD buffer 首次参与、ACL 及旧 checkpoint 的边界；只做源码核对的路径不冒充实测。core-gaps 删除已过时条目，并将未闭合的 DLPack 静默错值等 P1 项前移。

本批仍使用独立本机 CPU/CUDA 缓存和 `use_mkl=0`，首次 JIT/数值链串行；真实 PyTorch 为独立环境中的 `2.5.1+cpu`。原始日志与最小探针位于同级 lab 的 `_state/tensorcircuit-followup-20260924/`，不纳入版本控制。三个暂缓提交的核心文档继续原样保留在工作区，不混入本批提交。

09-24 GPU 环境核对：NVML 显示 NVIDIA L20Z、compute capability 8.9，CUDA Driver API 对设备 0 报 9.0；实际 Jittor 编译 key 为 `cu12.2.140_sm_90`，driver `550.127.08`。不根据商品名推断内核实际架构，也不将单机结果外推为其他架构已验收。

### 3.13 小范围核心保护与较大修改上游化

2026-09-26：重新 fetch 后 `origin/refactor-2.0` 仍为 `e40cb0db7150ce2ab7eef8af3ae0b73a3dd15844`，本地基于已推送的 `d698dded85b1245d3301a98e4580102a1d4262b5`，本轮核心提交为 `98a76e04d10a8d90bb1bcfe67167fbbc9aa5f5b0`。按本轮用户要求，较大的 Jittor 改动只记录到 core-gaps 等待上游；不继续本地扩展优化器状态或存储体系。

SGD 新增独立 PyTorch 子进程逐步参数/buffer 对拍，修前 CPU **9 failed、9 passed、18 CUDA skipped**（47.30 秒）。失败覆盖开启动量、晚解冻和缺失梯度后的首次动量，分别运行 float32 portable、float32 fused 配置（CPU 无 fused kernel，实际回退 portable）及 float64；零梯度首次参与、添加参数组和 Nesterov 暂停/恢复对照通过。当前没有这批探针的 CUDA 或真实 FSDP 结果。

源码确认完整修复会涉及逐参数 buffer 状态、CUDA fused 的 first-touch 分组、Torch state/get/set/reset 和 checkpoint 导入/导出，以及 FSDP 分片更新。旧 native checkpoint 的预分配零 buffer 和组计数不足以恢复初始化历史；Torch 格式在 momentum 为零时还会遗漏已有 buffer。状态改造候选曾使前述 CPU 18 项全部通过，但已按用户约束**完整撤回**，不计为当前能力；native、compat 和 FSDP 源码均恢复原提交。候选测试仅归档在 lab，不进入提交，后续由上游统一实现。

本轮保留的核心修补仅为 `src/bindings/pyjt/dlpack.cc::resolve_export` 在同步后、复制及 capsule 分配前检查 `Var::is_contiguous()`。它统一保护 `jt.to_dlpack`、`Var.dlpack` 和 `Var.__dlpack__` 的 classic/versioned、copy=None/False/True 路径；非连续输入明确提示先 `.contiguous()`，不隐式复制，也不宣称支持 stride 导出。

新增回归修前 CPU **18 failed、2 passed、20 CUDA skipped**（14.91 秒），18 个失败均为非连续导出未拒绝。测试保留足够 backing allocation，避免触发旧 copy=True 的潜在越界；从不消费错误放行的 capsule。修后新增测试加原有 DLPack/complex/lifetime 回归共 **52 passed、28 CUDA skipped**（49.77 秒），退出 0。正向控制检查真实 NumPy 消费者的连续 offset 指针别名、源释放后存活及显式连续化的 complex128 精确值。

CUDA 对新增导出布局和 complex DLPack 两个测试文件以 `-k cuda` 选择，**28 passed、29 deselected**（12.82 秒），退出 0；保持 `JITTOR_TEST_REQUIRE_CUDA=1` 与 `JITTOR_TEST_ACCELERATOR_MIN_EXECUTED=1`，sentinel 记录实际执行 28 项，无 CUDA skip。外部消费者使用 CuPy，先检查实际设备和指针，再取回 host 核对数值。不将未在 CUDA 选择中的 lifetime 等旧用例计作该设备通过。

随后为旧 NumPy/CuPy 补充外部 `from_dlpack` 消费 API 的可用性检查；缺少 API 时仅跳过外部消费者正向用例，非连续拒绝用例不依赖消费者。最终测试树按上述相同范围再串行复跑：CPU **52 passed、28 CUDA skipped**（47.24 秒），CUDA **28 passed、29 deselected**（13.55 秒），均退出 0。本机 NumPy/CuPy 正向用例均实际执行，CUDA sentinel 仍记录 28 项执行、零跳过。

插件 DLPack 整组及能力矩阵检查 CPU **22 passed**（3.96 秒）；DLPack 整组 CUDA **19 passed、2 strict xfailed**（20.08 秒），均退出 0。两个 xfail 仍为原生空 CUDA buffer 的设备元数据，以及 CuPy producer 的负 stride 编码；前者保留在 core-gaps，后者不误归为 Jittor 核心缺陷。插件生产代码没有本轮修改，保护仍保留；没有重新跑完整 CPU/CUDA profile。

官方 core tier 的 native CPU 会话 **95 passed、3 failed、41 skipped、1 xfailed**（1147.44 秒，冷缓存）。失败仍为 `test_node_order`（35 > 14）、`test_number_of_hold_vars`（42 != 0）、`test_relu_memopt`（75 > 33），与 09-24 会话对应断言一致；不据此宣称已定位完整原因，也没有放宽断言或扩大本轮修复。

同一官方 core tier 的 Torch 兼容 CPU 会话 **212 passed、3 skipped**（1835.92 秒，独立冷缓存），退出 0。两个会话合计 **307 passed、3 failed、44 skipped、1 xfailed**，整体退出 1；不能记为 core 门禁通过，也不代替 CUDA 或插件完整 profile 验收。

完整 structure 会话 **1382 passed、1 failed、4 skipped**（2438.93 秒），退出 1。失败仅为 `test_manifest_covers_runtime_trees_without_cache_payloads`：只读对比确认生成的核心 MANIFEST 仅多一行 `include docs/results/2026-09-21-tensorcircuit-refactor-verification.md`，compat MANIFEST 完全一致。报告及另外两个文档仍按用户要求暂缓提交，没有修改 MANIFEST 或移动报告以消除失败。`tests/structure/backends/acl/test_acl_dtype_preservation.py` 仍收集 0 项，不能将完整会话的其他通过项当成该文件已验收。

仓库布局与文档治理检查通过（225 个 active Markdown）；新增核心测试的 Python 3.7 Black 检查、插件 Black（29 个文件）、mypy（4 个源文件）、能力矩阵漂移及双方 diff check 通过。以上门禁状态分别记录，不合并成“全部通过”。

CPU/CUDA 继续使用分离缓存，Jittor 数值链串行执行。原始日志与未合入的 SGD 草稿位于同级 `jittor-lab/_state/tensorcircuit-followup-20260926/`，不纳入版本控制；三个暂缓提交的核心文档保持原样。

### 3.14 上游合入后的集成复验

2026-10-01：fetch 后将核心修复分支 fast-forward 到上游 `refactor-2.0@316e1fe792af92ea041575553b432b8efebdcdf4`（包含 PR #6 的合并 `5a1048f8a`）。本轮不新增 Jittor 核心源码补丁；三个暂缓提交的核心文档保持原样。插件修改及测试在此基线上验证，不沿用旧分支的 xfail 作为新版本结论。

CPU 修前先以 `--runxfail` 执行插件 division、native RNG、DLPack 三组，得到 **74 passed、4 failed**（386.28 秒）。四项均为插件 `mod` 的 float32/64 signed-zero 与 finite-over-inf；上游 floor division 的旧十进制/Inf 缺口已在相应对照中通过。插件仍从 floor remainder 手工转换 fmod，遇到零符号和 Inf 不等价；改为直接调用新增的 `jt.fmod`，不再重构余数，也不改变 dtype promotion。

上游受影响的 CPU 定向回归为 **132 passed、91 skipped**（588.32 秒），覆盖 `test_float_division_ieee.py`、`test_random_generator.py`、`test_dlpack_lifetime.py`、`test_vmap_solve_and_shared_grad.py`、`test_linalg_higher_order.py`、`test_sparse_coalesce_device.py` 和 `test_sgd_dampening_pytorch_oracle.py`。跳过项不计为 CUDA 通过。会话末报告 linalg 高阶测试的 held/lived graph 计数变化（hold 0→24、ops 0→104、vars 0→138）；仅作为生命周期观察，不由数值通过外推无泄漏，也不据该计数断言泄漏。

官方命令 `python tools/run_test_suite.py --tier core -- --capture=sys` 的 native CPU 会话仍为 **95 passed、3 failed、41 skipped、1 xfailed**（599.84 秒）。失败与旧基线一致：node-order 首更新序号 35 > 14、hold-vars 42 != 0、relu 非空存储 Var 数 75 > 33。源码核对确认这两个阈值分别约束绝对队列序号和 Var 数，不是就绪后等待量和独立 allocation 数；portable matmul 的 storage views 会影响图结构，但完整因果尚未闭合。本轮不放宽断言、不改核心调度/存储体系，验收门禁列在 core-gaps 最前。后续 Torch 全量会话在独立冷缓存预热时主动中止（warmup exit -15、尚未执行 pytest），优先推进 SGD 兼容层定向与插件 CPU/CUDA 集成；官方命令整体退出 1，不声称本轮完成了两个会话。

SGD 兼容层另以 `JITTOR_TORCH_SHIM=1` 执行 `compat/tests/torch/test_sgd_momentum_state.py` 与 `compat/tests/fsdp2/test_fsdp_optimizer_math.py`，**7 passed**（70.48 秒），无 skip；这不是前述完整 Torch 门禁的结果。

新增插件回归采用隔离真实 PyTorch 进程或 NumPy 解析参考，不用 Jittor 自比：SGD 六类五步轨迹 × float32 portable/fused、float64 fallback；complex64 native vmap solve 共享 A/RHS × vector/matrix RHS；共享 target 逐样本梯度和总梯度；complex64 coalesce/spmm 的重复 values 与 RHS 梯度；native complex64 inv/tall QR/tall SVD/Hermitian eigh 的单矩阵及 batch HVP。SGD 先读 buffer 再读参数，记录实际 fused kernel 调用；晚解冻/缺失梯度是 native-only 回归，不扩展 adapter 的输入合同。vmap 检查单次 Python trace；coalesce/spmm 禁止 `.numpy()` 整数组回取并在 host fetch 前检查所有输出/梯度设备。

插件修后 CPU 定向执行 `tests/test_refactor_division.py`、`tests/test_optimizer_lifecycle.py`、`tests/test_refactor_native_regressions.py` 和整个 `tests/test_native_linalg_ad.py`，**85 passed**（806.21 秒），无 xfail/skip。包括旧实数/solve 高阶回归，不能只用新增复数测试替代共享 oracle 修改后的旧用例复验。浮点数值的十项旧 xfail 已删除，metadata、真实设备、signed-zero 与两路加权梯度断言保留。

随后新增 float32/64 的 native vmap fmod 共享除数与两路梯度回归，进入后续 CUDA 定向及完整 CPU；不计入上述 85 项。

CUDA 先完成预热并确认 `location()==device`。使用 CUDA 12.2.140、NVIDIA L20Z、driver 550.127.08；本轮 NVML 报 compute capability 8.9，而 Jittor 日志探测到 `[90,90,90,90,90,90,90,90]` 并使用 sm90。保留这一实际环境差异，不由设备名推定架构或将结果外推到其他机器。

CUDA 旧阻塞以 `--runxfail` 执行非零 RNG checkpoint 四组合及 DLPack scalar/empty/singleton 三形状，**7 passed**（71.02 秒）。随后删除三项 RNG 与一项空 DLPack 的失效 strict xfail，移除原生 CUDA 工厂的旧 RuntimeWarning，保留 device/dtype/逐元素精确重放检查与每原语同步。CuPy 13.6.0 负 stride producer 的单独 strict xfail 不属于 Jittor 核心缺陷，不随此批删除。

CUDA 主批次（division、SGD lifecycle、native transform/sparse、完整 linalg AD、measure/sample）首先得到 **89 passed、5 failed**（2807.84 秒）。全部失败来自旧 SGD 测试观察器的 `location()==device` 断言，实际为 `cpu`：三种配置的 late-parameter，以及 float32 fused 的 toggle/Nesterov。它们没有报告数值失配，但提前失败也不代表后续数值已验收。`VarHolder::fetch_sync` 会将 `.numpy()` 的原 Var 迁往 CPU；迟激活参数在 setup 也未显式放到 GPU。修正测试为 setup 一次性放置参数、逐步只读取独立严格同步的 CPU 副本，不修改生产更新逻辑，不放宽驻留断言；随后单独复验。

上述 CUDA 批次中，30 项除法（含新增 native vmap fmod）、8 项 native vmap/sparse、31 项旧/新 linalg AD 和 7 项电路 measure/sample 均通过。8 项新 complex64 HVP 的单矩阵/batch 均通过；MPSCircuit 2/3/5 比特的重复 lazy 构图、概率及真实设备检查没有恢复旧 skip，也未引入逐索引同步。

同一组上游核心文件在 CUDA 以 `-k cuda` 定向执行，**91 passed、132 deselected、零 skip**（1578.90 秒）。保持 `JITTOR_TEST_REQUIRE_CUDA=1` 与 `JITTOR_TEST_ACCELERATOR_MIN_EXECUTED=1`，未用环境跳过替代真实加速器执行。高阶 linalg 文件末同样报告 held/lived graph 计数变化（hold 0→36、ops 0→131、vars 0→186），仍仅作为生命周期观察，不据此宣称无泄漏或确认泄漏；它不改变官方 core 门禁未闭合的结论。

对此仅作静态核对：核心 `state_leaks.snapshot` 在快照前已执行 Python GC，调查器仅保存变化字符串；linalg 测试没有模块级 Var 缓存，`_reconnect` 也没有全局缓存。Function backward 闭包和 tape callback 有强引用，但尚未闭合到不可释放环；文件末检查不显式完成全部待执行工作，也不验证同一调用重复后的增长趋势。后续应独立区分前向/一阶/HVP、同步前后与重复次数，不将这组计数直接关联为通用 core 门禁三项失败的原因。

插件完整 CPU 会话为 **694 passed、5 skipped**（3347.27 秒），无失败/xfail，包含修正观察器后的全部 18 项 SGD 生命周期及新增 native vmap fmod 两项。CPU profile 的 GPU 放置/跨设备测试跳过，不计为 CUDA 验收。三条 warning 为旧环境变量名称的弃用提示，以及 NumPy 空样本 std 的两条预期自由度警告。前述集成脚本整体退出 1 仅保留了最初 CUDA SGD 观察器批次的失败，不代表这次完整 CPU 失败。

CUDA 收尾完整执行 `test_native_random.py`、`test_dlpack_layouts.py`、`test_optimizer_lifecycle.py`，**67 passed、1 strict xfailed**（984.92 秒），零 skip、零非预期失败。SGD 的 18 个场景在严格同步、独立 CPU 快照和实际 fused dispatch 检查下全部通过，最初五项驻留失败由测试输入放置/观察方式修正闭合，没有修改 Jittor 核心或优化器生产代码。唯一 xfail 为 CuPy 13.6.0 的负 stride producer，不是 Jittor 的空 buffer 或 ownership 缺陷。随后能力矩阵 metadata 单项回归 **1 passed**。

最后将 core 的三个失败项分别放在全新 CPU 进程复验：`test_node_order` **1 failed**（33.88 秒，35 > 14），`test_number_of_hold_vars` **1 passed**（13.30 秒），`test_relu_memopt` **1 failed**（17.17 秒，43 > 33），均无 skip。hold-vars 单独通过，不能将整批 42 个 held Var 直接认定为独立泄漏；另外两项可独立复现，完整原因仍待上游定位。

收尾静态检查全部通过：Black `--check src tests tools`（41 文件）、mypy `src`（4 源码文件）、capability `check` 和 `git diff --check`。收尾脚本整体退出 1 仅来自上述两个独立 core 失败，不是插件或静态检查失败。本轮完成完整 CPU 和受影响 CUDA 定向回归，尚未执行插件完整 CUDA profile，也未闭合官方 core 门禁；当前仍为集成回归阶段，不宣告重新通过 beta。

兼容性与验收边界：

- CUDA 独立 Generator 使用带 `philox` 标记的新状态，构图时预留 raw32 位置；CPU 仍在执行随机算子时推进。插件保持逐原语同步的 eager 合同，默认 NumPy RNG 不变。旧非零 CUDA state 不能无损迁移，核心要求重新 seed；旧 CPU state 保留读取，跨设备 state 明确拒绝。
- SGD 旧 native checkpoint 没有逐参数初始化历史，迁移政策是旧 `n_step=0` 视为未初始化、正步数或缺失步数视为已有 buffer；这是明确兼容政策，不声称恢复了旧文件未保存的信息。新增插件测试每步物化状态，不能代替完全 lazy 后直接保存或序列化快照别名的验收。观察端已改为 buffer-first、源 Var 及独立 CPU 副本均 `weak_sync=False` 的严格同步，避免 `.numpy()` 迁移活跃参数/状态或弱同步顺带执行别的更新；仅在 setup 将参数一次性放置目标设备，不在步骤间回迁。Torch/FSDP 数学 helper 通过不等于真实多 rank checkpoint 验收。
- 共享 target 的 native vmap 梯度目前由核心逐样本 backward 组装；单次 Python trace 不代表无逐样本 AD 开销。插件默认仍为 pytree-aware loop。
- coalesce 已改为设备内排序/归约，只同步动态 nnz 标量；不宣称 batched sparse、无同步 compile 或性能加速。native complex HVP 只覆盖本节 dtype/shape/非退化谱，不包括 legacy ComplexNumber、通用 callback、wide complex QR 或所有 transform 组合。

本轮日志位于同级 `jittor-lab/_state/tensorcircuit-followup-20261001/`，编译缓存使用本机 `/tmp/jittorquantum-refactor-20260921.0Ujini/`。首次默认 NFS cache 预热已主动停止，未执行测试，不计为测试失败或通过；CPU/CUDA 首次 import 与数值链始终串行。测试时长包含新基线的内核编译、同步和独立 PyTorch 进程启动，不作为稳态吞吐或性能回归结论。

### 3.15 基础 complex64 beta 完整验收

2026-10-02：重新 fetch `refactor-2.0` 后仍为 `316e1fe792af92ea041575553b432b8efebdcdf4`，与 §3.14 相同。插件基于 `976cecdcb7b871a8f79e747f666225140f3a217e` 加两轮未提交改动；TensorCircuit-NG 为 `e606e50b3b692315ea67f8c9da0378094570e77c`。本轮不修改生产实现或 Jittor 核心，仅补强验收测试；三个暂缓提交的核心文档不动。

验收范围仍按 §3 的 CPU/CUDA eager complex64 基础电路合同，不要求 complex128 全 profile、native vmap 性能等价、函数级 compile 或 ACL。官方 core 门禁仍是独立的未闭合前置，不能把插件工作流通过写成全部 beta 条件通过。

覆盖审查补强：

- 四类电路差分在 host fetch 前检查整组 state/value/gradient 的真实设备、dtype 和 shape；测量采样也补入这些断言，不在观察时迁移输出。
- MPS 端到端误差截断从一项扩为五项：绝对误差、相对误差保留/截断，以及 rank 与绝对/相对误差组合。相同 `0.3` 在绝对模式保留 rank 1、相对模式保留 rank 2，另验 rank 上限优先；检查解析 state、bond shape、保留范数及稳定 rank 梯度。
- DMC 的 `dminputs` 从不随原门/channel 改变的最大混态改为非平凡复数混态，向独立 PyTorch 传入相同输入，比较完整输出密度矩阵及期望值。
- MPS measure/sample 仍先构造全部重复 lazy 图，再检查最终输出，没有逐索引同步；未放宽任何数值容差或设备断言。

补强后的 CPU 定向 **23 passed**（120.44 秒），CUDA 定向 **23 passed**（933.50 秒），均零 skip/xfail。首轮 CPU 的 **17 passed、6 failed** 来自新增测试错误地统一了采样 dtype 预期；核对调用源码并以独立 PyTorch 2.5.1 确认后修正测试，未改生产输出。TensorCircuit 的 network bin 为 int32、state/U1 bin 为 int64，MPS 显式 status 的 measure outcome 为 int32，而 Circuit/DMC/U1 measure outcome 为 float32；小规模 U1 integer samples 为 int32。环境探针另有一次把 `device_id` 属性写成方法的脚本错误，在 pytest 前失败，修正后 CUDA 实体张量及设备检查通过，不计为框架失败。

完整 CPU/CUDA 各收集 **703 项**，相较 §3.14 增加四个 MPS 配置，没有减少测试范围：

| 验证 | 结果 | 耗时 |
| --- | --- | --- |
| 插件完整 CPU | **698 passed、5 skipped**，exit 0 | 1698.89 秒 |
| 插件完整 CUDA | **702 passed、1 xfailed**，exit 0 | 6281.99 秒 |
| 官方 core native CPU 会话 | **95 passed、3 failed、41 skipped、1 xfailed**，exit 1 | 56.23 秒 |
| 官方 core Torch 兼容 CPU 会话 | **212 passed、3 skipped**，exit 0 | 1030.70 秒 |

CPU 的五项 skip 仅限跨 GPU 固定 lazy 设备和 CPU/CUDA 往返复制，五项均在完整 CUDA 中通过。CUDA 唯一 strict xfail 是 CuPy 13.6.0 producer 将负 stride 错误地按无符号除法导出；对应 CPU producer 测试通过，不代表 Jittor 已支持任意非连续 DLPack 导出。两套插件日志各有三个 warning：一个旧环境变量命名弃用提示，两个来自空输入 NumPy 标准差参考值；没有额外失败或跳过。

`check_results.py` 将收集清单与两套 JUnit XML 按测试节点逐一匹配：各 703 项，无重复、遗漏或额外项，skip/xfail 的精确节点和跨 profile 对应通过均已核对，输出 `BETA_PLUGIN_COMPLETENESS_OK`。不以退出码或进度点单独代替完成性证据。

官方命令为 `python tools/run_test_suite.py --tier core -- --capture=sys --tb=short -ra`。native 会话有 `JITTOR-SESSION-COMPLETE collected=140 executed=131` 标记；三个失败仍为 node-order 首个更新序号 35 > 14、hold-vars 42 != 0、relu 非空指针 Var 计数 75 > 33。与 §3.14 的 10-01 独立进程证据结合看，hold-vars 整批失败不能直接称为独立泄漏，另外两项也尚未证明仅为过时测试阈值。本轮不放宽断言或扩大核心修改。

Torch 兼容会话这次完成独立缓存预热与 pytest，有 `JITTOR-SESSION-COMPLETE collected=215 executed=215` 标记，不再沿用 §3.14 的“尚未执行”。三项 skip 为一个 CUDA 条件，以及上游测试声明的 `.long()` 与完整 mixed-dtype promotion 差异；后两项本轮未解除 skip、未实际验证，不能计为通过，也不能仅凭注释认定新核心错误。官方双会话合计 **307 passed、3 failed、44 skipped、1 xfailed**，exit 1 仅来自 native 的三项失败；该 Torch 兼容门禁与插件的独立真实 PyTorch oracle 是不同验证。

Black `--check src tests tools`（41 文件）、mypy `src`（4 源码文件）、capability `check` 与 diff check 全部通过。串行验收脚本输出 `BETA_COMPLETE failed_commands=1`，唯一非零命令为官方 core 门禁。源码与测试在完整回归期间保持不变，收尾只更新文档；Jittor 核心仍只有用户原有的三个暂缓提交文档改动，TensorCircuit-NG 保持干净。本轮未提交或推送。

阶段结论：**插件基础 eager complex64 CPU/CUDA 功能验收通过；正式 beta 验收仍未通过**。当前最优先工作是闭合官方 core 的执行顺序与内存优化门禁，并确认整批 hold-vars 失败的因果。MPSCircuit measure/sample、SGD、除法与 RNG 的现有回归均已通过。ACL、通用非连续 DLPack、native sparse/custom batching 等扩展合同继续按 core-gaps 的 P1/P2 排序推进，不把未验证接口整体升级为 verified-pass。

环境沿用 §3.14 的独立本机 CPU/CUDA 缓存、`use_mkl=0`、CUDA 12.2.140、CuPy 13.6.0、隔离 PyTorch 2.5.1 CPU；8 张 NVIDIA L20Z 可见，实际 probe 驻留 GPU 0。原始日志、收集清单、全量 JUnit XML 及 `completeness.log` 位于同级 `jittor-lab/_state/tensorcircuit-beta-20261002/`，未版本化。CUDA 定向及完整回归耗时包含新增图的 JIT 编译，不作为性能结论。

### 3.16 候选分支整合与 Jittor 2.0.0 复验

2026-10-15：隔离整合 `514flowey/jittor-backend-fix@a11f8fe0f507a0d9c151585b296df45c29838a77`。它从 `976cecd` 分叉，未包含 `27593ac` 的完整验收增强，因此采用两边测试并集，不以候选较小的收集数替换 §3.15 的 703 项覆盖。核心 `73bffaed` 的 tree `e0d9446` 与上游 `659e6a47` 完全相同，包版本 `2.0.0`；TC 固定 `e606e50b`。原工作区和三个暂缓提交的 Jittor 文档不混入整合。

环境加载边界：数值回归使用共享 `.venv` 的解释器，以显式 `PYTHONPATH` 将隔离 Jittor `python/` 和插件 `src/` 放在首位，并核对实际 `__file__`。共享环境未重装，其 Jittor distribution metadata 仍为 `1.3.11.0`，实际加载源码为 `2.0.0`。另在全新 venv 安装三个项目的 editable 版本并通过 `pip check`，无源码路径注入的 CPU smoke 核对实际来源及 Jittor metadata `2.0.0`，记录 `EDITABLE_INSTALL_SMOKE_COMPLETED` 和退出 0。随后构建并安装插件 wheel，确认插件从该 venv 的 site-packages 加载，CPU smoke 得到 `PLUGIN_WHEEL_SMOKE_COMPLETED` 和退出 0。独立安装环境另补 cotengra 0.8.2、autoray 0.11.0、pytest 7.4.4，21 个包的 `pip check` 通过；插件 wheel 的 `tests/test_pytorch_parity.py::test_strip_exponent_contraction_through_autoray` 得到 **1 passed，41.54 秒**，证据为 `wheel-cotengra.log`、XML 与 `.done=0`。主全量环境未安装 cotengra，对应 skip 保留；独立 CPU 补验不能外推 CUDA。Jittor 核心和 TensorCircuit 仍为 editable；这不等于 Jittor wheel、PyPI 或整个安装后 CUDA profile 验收，也未改共享环境。PyTorch oracle 始终使用独立真实 `2.5.1+cpu`，不使用 Jittor torch shim。

安装后的 wheel 中五个 Python 源文件与冻结提交 `67c98560` 逐字节一致，`wheel-source-match.log` 记录 `WHEEL_SOURCE_MATCH_OK`；这证明上述安装 smoke 使用相同插件实现，不扩展其 CPU 验证范围。

候选新增实现进入隔离复验：

- 全轴 norm、reshape/broadcast tile、Python-int sparse_shape/eye 和序列 searchsorted，补充 MPS 外部 tensors、projected subsystem 与 sample-expectation 工作流。
- 用现有 `PauliString2COO_jit` registry 构建 Pauli sum，host 整数位运算及相位查表避开核心复数 `**`；直接调用原 `PauliString2COO` 仍受核心限制。原 sum 路径本就读取 NumPy，不额外承诺可微 Hamiltonian 参数。
- 复数 backend power 使用整数乘法组合或 exp/log；整数值 Python float 指数也路由到二进制幂，通用零底求导和 native vmap 加入明确拒绝，已通过下述 CUDA 定向回归。零底、标量/张量指数及 promotion 仍分开声明，保持 partial。
- 秩亏 QR/RQ 采用 PyTorchBackend 的正则化一阶反向；良态仍保留 native 高阶路径。first-order-only 标记与拒绝保护已通过下述 CUDA 整合回归，覆盖 identity/reshape/clone 传播及 nested grad；显式 stop_gradient 使用新 detach，不改变原输入。
- `tc.interfaces` 后端识别、autoray log2/log10，以及 Jittor 2.0 依赖和 `JT_BUILD_*` 激活脚本适配。

未采纳两项候选合同变化：其一，`jit_compile=True` 继续明确拒绝，Pauli registry 已绕过该请求，不需全局静默忽略；其二，`device()` 继续报告真实 location，不能把 host buffer 仅按 ambient CUDA flag 报告为 GPU 并让 `device_move` 短路。补充 host fetch 后实际迁移回归。

正则化 QR/RQ 的新增保证仅适用于普通 eager Var：每次可微调用会同步一次 R 对角线阈值判断，秩亏时会再执行一次 QR。native vmap 的 BatchedVar 提前返回原生 QR，不进入正则化分支，因此不能把普通输入的一阶修复推广为 native-vmap 秩亏支持，也不作为无同步或编译性能声明。

本轮已取得的独立证据：CPU/CUDA 自定义 Cube Function 在 x=2 的一阶/二阶导均为 `12/0`，解析应为 `12/12`；native complex64/complex128 一般 pow 在两个设备都缺 kernel。

**SGD 对照口径纠正**：原 `core_probe.py` 直接执行 `ob.load_state_dict(oa.state_dict())`，CUDA 默认 `fused=None` 的源参数为 `[0.11368501,-0.13247438]`，CPU 及 CUDA `fused=False` 为 `[0.35142088,0.06750667]`；两个 CUDA 输出均在 fetch 前确认真实 device。随后独立真实 PyTorch 2.5.1 probe 证明直传同样共享 momentum，源参数为 `[0.11368495,-0.13247438]`；先递归 `tensor.clone().detach()` 或 `copy.deepcopy` 才得到独立轨迹 `[0.35142088,0.06750667]`。因此原探针把独立轨迹直接当作直传 expected 的判断不成立，撤回“该直传数值已证明 Jittor 独有错误”的结论。

源码中 Jittor `load_state_dict` 调用 clone、CloneOp `share_with` 和 CUDA fused SGD 原地写 momentum 均是已核实事实，解释了共享更新机制，但不证明 load_state_dict 自身承诺独立复制。进一步核对 `clone_op.h`、`storage-layout.md`、Torch frontend 的 copy 及 native deepcopy：**native clone 按合同是共享 storage 的 view，真正独立快照应使用 `.copy()` 或 `copy.deepcopy`**。插件 `test_optimizer_factory_restores_native_state` 原先使用 `clone().stop_grad()`，把 native clone 当成 PyTorch clone 的快照假设不成立。

新增 CUDA 原生探针分别比较 direct、clone、copy、deepcopy，读取前核对真实 device：默认 `fused=None` 的 direct/clone 为 `[0.11368501,-0.13247438]`，copy/deepcopy 为独立轨迹 `[0.35142094,0.06750667]`；`fused=False` 的四种方式均为 `[0.35142088,0.06750667]`。默认 fused 的真正复制与非 fused 对照、独立真实 PyTorch 快照结果对齐。插件 checkpoint 测试随后改用真实 copy、严格同步、独立 CPU 观察器和真实设备检查，CUDA 的 SGD/Adam 两项均通过（**2 passed、19 deselected，66.18 秒**，`optimizer-copy-cuda.log`）。SGD 通过 spy 确认 22 个参数更新条目实际进入 fused dispatch，不把它称为 22 次 GPU kernel launch。原 xfail 已撤除，SGD checkpoint 不再列为 P0；这是纠正测试对快照/观察方式的假设，不是修改 Jittor 核心后修复缺陷，也不外推任意 lazy 保存或跨设备 checkpoint。

原候选 CUDA 设备探针也已完成：`numpy_fetch` 与 `native_cpu` 分别在实际 CPU 时报告 `gpu:0`，请求移回 GPU 返回相同对象、sync 后仍为 CPU；`backend_cpu` 对照会创建新对象并真正回到 device。因此该启发式不采纳，不能仅靠标签断言设备。候选 complex64/complex128 的 Python `1.0` 指数零点梯度在 CUDA 同样为 0，而独立 PyTorch oracle 为 1；这是修补前证据，修补后结果以以下定向和最终全量为准。

`candidate-cuda-probe.log`、`core-cuda-probe.log`、`torch-probe.log` 和 `sgd-copy-cuda.log` 分别有 `PROBE_COMPLETED`、`CORE_PROBE_COMPLETED`、`TORCH_PROBE_COMPLETED`、`SGD_CLONE_PROBE_COMPLETED`，对应 `.done` 均为 0。最后一项覆盖真正 copy/deepcopy 的独立轨迹，不仅是 clone 路径。探针退出 0 只代表完整执行，不能代替正确参考合同或将其记录的错误结果计为通过。本轮日志、脚本、退出码及最终 CPU/CUDA XML、完整性结果已归档到共同父目录的 `jittor-lab/_state/tensorcircuit-beta-20261015/`；临时运行目录为 `/tmp/jttc-beta-20261015.zXqJFs/`。

官方 core 双会话已完整结束：native **98 passed、41 skipped、1 xfailed**（664.99 秒），完成标记为 `JITTOR-SESSION-COMPLETE collected=140 executed=131`；Torch 兼容会话 **224 passed、1 skipped**（1260.74 秒），完成标记为 `JITTOR-SESSION-COMPLETE collected=225 executed=225`。合计 **322 passed、42 skipped、1 xfailed**，两会话均退出 0，`official-core.done` 为 0。原 `test_node_order`、`test_number_of_hold_vars`、`test_relu_memopt` 三节点均通过，但断言已由上游修改，只能按新指标范围解释，不能声称旧固定阈值重新满足或证明所有调度/内存优化目标等价；skip/xfail 不计为功能通过。

CPU 修复前定向收集 52 项，结果 **45 passed、3 failed、4 skipped**，251.30 秒。三个真实失败为新增的 complex64/complex128 Python `1.0` 指数零点梯度，以及秩亏 QR 二阶未明确拒绝；四项 skip 为三项 CUDA 迁移和缺失可选 cotengra。候选原有 `test_pytorch_parity.py`、`test_pauli_power.py` 除 cotengra 外均通过，不能因此覆盖新增边界失败。除 power/QR 修正外，tile 重复次数改用整数协议并拒绝负数，设备与 jit 合同恢复原 fail-fast/真实 residency。随后 CUDA 整合定向 **27 passed**（308.30 秒，`integration-cuda-targeted.log`），覆盖 scalar `1/1.0` 零底梯度、三种 host 来源真实迁回、秩亏 QR/RQ 高阶拒绝与传播、tile 非法输入及 detach 边界。

独立真实 PyTorch oracle 表明零底 complex power 的梯度依赖指数表示：Python int/float 1 的梯度为 1，张量指数 1 的梯度为 NaN。候选将零底结果改成常量会丢失该区别。先将整数值实数 Python 标量统一路由到乘法组合，再新增通用零底 AD 与 native-vmap 边界的负向测试：修补前 CUDA **7 failed、27 deselected**（85.05 秒，`power-boundary-before-cuda.log`）。修补后 power/Pauli 合并定向 **29 passed、23 deselected**（491.66 秒，`power-boundary-after-cuda.log`），包括六个通用零底求导明确拒绝用例、native vmap 仅保留整数值标量路径，以及 complex64/complex128 非零二阶导两项。

普通 eager Var 的通用 exp/log 分支在可求导时执行一次 `zero.any().item()` 标量同步；含零底的前向保留定义，反向显式 `NotImplementedError`，不返回错误零梯度。整数及整数值实数 Python 标量不走该 guard，正常保留可微乘法路径；native vmap 的通用分支提前拒绝。非零输入保留 native 可微图而不经过自定义 Function guard。该实现有明确同步成本及支持边界，保持 partial，不把拒绝当成 PyTorch 零底奇异 AD 已支持，也不将插件问题归因为核心缺少 pow kernel。

新增原生边界探针仅在独立 Jittor 2.0.0 CPU 环境执行：int64 的 fmod/mod/floor_divide 零除均触发 signal 8，由核心 handler 退出 1，独立真实 PyTorch 均抛可捕获异常。SGD 自动求导对未参与 loss 的参数提前物化零梯度并初始化 momentum，第二步 b 为 0.84、PyTorch 为 0.8；显式零梯度和显式 None 两个控制组分别都对齐。证据为 `native-boundaries-cpu.log` 与完成标记；主探针退出 0 只说明隔离复现完成，不代表这些原生合同通过。详细复现与原因留在 core-gaps，不外推 CUDA，也不把显式梯度插件 optimizer 的通过用于关闭自动收集缺席梯度的问题。

测试完整性要求：保留 optimizer lifecycle 18 项、native vmap/shared target 与 sparse 回归、complex linalg HVP、四类电路实际设备/shape/dtype、非平凡 DMC oracle 和五种 MPS 截断参数。首轮 CPU 并行开发回归已完成 **768 passed、9 skipped**（2571.86 秒），XML 核对保留旧版全部 703 节点。但这轮 777 项没有加载最终新增的九项测试和后续修补，不能作为最终版本验收。

最终源码冻结于本地提交 `67c98560a6b651b7890c83671224af2104b08df3`。最终完整结果如下；各会话退出 0，插件两个 XML 均有 786 节点且无 failure/error：

| 验证 | 结果 | 耗时 | 证据 |
| --- | --- | --- | --- |
| 插件 CPU 全量 | 777 passed、9 skipped、2 warnings | 1789.66 秒 | `integration-cpu-release-final` 的 log/XML/`.done=0` |
| 插件 CUDA 全量 | 784 passed、1 skipped、1 strict xfailed、2 warnings | 10230.99 秒 | `integration-cuda-full-final` 的 log/XML/`.done=0` |
| 官方 core native | 98 passed、41 skipped、1 xfailed | 664.99 秒 | `official-core.log`、native 完成标记 |
| 官方 core Torch 兼容 | 224 passed、1 skipped | 1260.74 秒 | `official-core.log`、Torch 完成标记、`.done=0` |
| 独立 wheel CPU cotengra | 1 passed | 41.54 秒 | `wheel-cotengra` 的 log/XML/`.done=0` |

`completeness.log` 输出 `BETA_INTEGRATION_COMPLETENESS_OK`：两个插件 profile 的节点集合相同，原 703 节点全部保留、新增 83 节点；CPU 跳过的八项 CUDA 专用测试全部在 CUDA 通过。唯一环境 skip 是未在主全量环境安装的 cotengra，已在独立 wheel CPU 环境补验，未单独补验 CUDA。CUDA 唯一严格 xfail 是 CuPy 13.6 producer 把负 stride 按无符号除法导出；它是外部 producer 限制，不能记作非连续互操作通过。官方 core 的 42 skip、1 xfail 也不计为功能通过。

阶段结论：**基础 eager complex64 CPU/CUDA beta 功能验收通过，进入发布准备**。本轮完整验证涵盖四类电路、非平凡混态 DMC 独立 oracle、五种 MPS 截断及稳定 rank 梯度、重复 lazy 测量/采样和 host fetch 前 shape/dtype/真实设备检查；不扩为全 API、完整 complex128、ACL、函数级 compile、native vmap 或 fallback 的性能等价。数值全量是在共享解释器中加载隔离源码；独立 editable 与插件 wheel 安装验证仅覆盖 CPU，不能替代安装后完整 CUDA profile 或 Jittor wheel/PyPI 验收。

最终静态检查全部通过：Black `--check src tests tools`（45 文件）、mypy `src`（5 源码文件）、capability `check` 与暂存/未暂存 diff check。源码、测试、激活脚本和包配置相对冻结提交 `67c98560` 无变化；完整性脚本再次通过，收尾脚本输出 `FINAL_STATIC_AND_COMPLETENESS_OK`，退出 0。能力说明只修改 override 后 generate/check，未扩大未验证接口的状态。

本地整合分支为 `xiazhuo/beta-upstream-integration-20261015`，位于隔离 worktree `jittor-lab/worktrees/beta-20261015.lndasg/integration-plugin`，未切换原工作区或共享安装环境，尚未推送、打 tag 或发布 PyPI。历史 §3.15 保持原记录，当前未解决的 P1/P2 以 core-gaps 为准，不把已闭合问题继续列作活动阻塞。

### 3.17 独立安装 CUDA 验收与 v0.1.0b1 发布

2026-10-15：用户选择 `v0.1.0b1` GitHub prerelease，不上传 PyPI、不改变仓库可见性。GitHub 仓库当前为私有，发布内容只对有权限的用户可见。发布必须使用整合分支的显式 tag，不能从尚未包含整合的默认 main 自动创建 tag。

验收继续使用独立 venv 的插件 wheel，清除 `PYTHONPATH`，逐模块核对五个 Python 文件与发布源码完全一致，并检查 distribution metadata、wheel 安装来源及真实 CUDA。Jittor 2.0.0 与 TensorCircuit-NG 仍为固定源码的 editable 安装，不外推三项目的 PyPI/wheel 全链路验收。复用既有 CUDA JIT 缓存；新解释器首次启动实际触发 JIT 工具重建并退出 3，未执行测试，保留原日志后按提示重启，不能计为通过。

初始已安装 `0.1.0` wheel 的 CUDA 定向回归为 **16 passed**（107.98 秒），覆盖 cotengra strip-exponent 和真实设备迁移。cotengra 测试新增读取结果前的 scalar shape、float32 dtype、真实设备驻留断言。随后安装 `0.1.0b1` 候选 wheel，CPU 受影响回归为 **2 passed**（9.66 秒），含 cotengra 与 capability 一致性。

beta wheel CUDA 全量最终为 **785 passed、1 strict xfailed、0 skipped、2 warnings**（11350.82 秒），退出 0。`INSTALLED_CUDA_SESSION_COMPLETE collected=786 failed=0 exit=0` 与 `INSTALLED_BETA_CUDA_COMPLETENESS_OK` 均存在；XML 节点集合与 §3.16 的 786 项完全相同。cotengra、重复 lazy MPS 测量/采样、RNG 大样本状态恢复、复杂 pytree/aliasing 和 SGD/Adam checkpoint 等回归在安装环境通过；唯一 xfail 仍为 CuPy 13.6.0 负 stride producer，warning 来自 NumPy 空输入参考计算。没有添加 skip/xfail 或修改运行时计算实现来放行验收。

独立环境检查发现两个发布工具问题并已安全修正：能力矩阵原先将 venv/checkout 绝对路径写入 `sources`，造成换环境就误报过期；现使用稳定的项目内路径，验证共享环境、独立 venv 以及 venv 嵌套于源码目录的映射。上一轮收尾的说明文字还漏掉一致性测试要求的 `historical`/`scoped revisions` 标记，已恢复其历史证据含义，定向回归通过。没有因此升级任何接口能力状态，也没有改 Jittor 核心。

发布包版本及源码 fallback 同步为 `0.1.0b1`，运行时计算实现不变。补 Apache-2.0 标准 LICENSE 与 MANIFEST.in，确保源码包包含 conftest、独立 PyTorch oracle、脚本、能力矩阵数据与文档。发布附件为 beta wheel、源码包和 SHA256SUMS；发布前检查 metadata、许可证、五模块一致性及源码包内容，并重装最终附件进行 CPU/CUDA 定向复验。最终附件的 Python 模块必须与完整 CUDA 验收的 beta wheel 逐字节相同；打包日志、哈希和定向结果单独归档，不能上传旧 `0.1.0` 验收 wheel。

PyPI 尚无 `jittor==2.0.0`，且 TensorCircuit-NG 的 PyPI 1.8.0 与实测 `e606e50b` 并非相同源码；安装说明因此固定两个公开源码提交，不放宽依赖冒充兼容。具体安装配方与发布范围见 [v0.1.0b1 说明](releases/0.1.0b1.md)。本轮运行目录为 `/tmp/jttc-wheel-cuda-20261015.pHZWVg/`，持久证据归档为 `jittor-lab/_state/tensorcircuit-beta-20261015/installed-wheel-cuda/`。本轮无 Jittor 核心修改，原工作区及三个暂缓提交的核心文档保持原状。

### 3.18 上手文档验收与性能阶段启动

2026-10-16：按用户优先级，先直接修改 TensorCircuit-NG 的 `docs/source`，沿用原英文 RST 格式与语气，不重新实现或修改其线路代码。新增 `jittor.rst` 上手指南和 `api/backends/jittor_backend.rst` 插件参考，并在 index、quickstart、infras、FAQ、sharpbits、advance、backend 索引及 platform 入口补充相关内容；与后端无关的页面和原历史性能图表不改。

指南覆盖固定源码依赖与 beta wheel 安装、私有仓库访问、显式注册、complex64 Bell 态、实标量损失/梯度、批处理、可复现采样、MPS 截断与 CUDA 真实设备检查。明确 identity jit、默认 loop/native opt-in、host fetch、complex128/高阶 AD 的边界，不把性能目标写成发布承诺。

新增 `tools/check_documentation.py` 从实际 RST 提取具名 Python 代码，在独立安装的 `0.1.0b1` wheel 环境串行验证：CPU **6 个代码块、15 项数值/合同检查**，CUDA **7 个代码块、17 项检查**，均退出 0。覆盖 Bell 解析态/范数/ZZ、解析 energy/gradient、两样本完整值和梯度、采样 shape/dtype/支撑与同 seed 重放、MPS 状态/bond rank，以及 host fetch 前 CUDA value/gradient 的真实驻留。最终只修正了一处 RST 标题下划线；源码哈希审计确认执行过的具名代码与最终文档完全一致。这是文档示例验收，不代替或扩展 §3.17 的全量 beta 证据。

按用户选择新建独立临时文档环境，未向共享/Jittor 验收环境安装 Sphinx 依赖。使用 Sphinx 9.0.4、nbsphinx 0.9.8、furo 和临时 Pandoc，禁用 Notebook 执行，对修改前 `e606e50b` 快照和最终文档执行相同的 `-E -a -n -W --keep-going` HTML 构建。两次均因既有 **6095 WARNING + 57 ERROR** 退出 1；归一化源码路径、行号及 property 对象地址后，完整诊断记录相同，**新增 0、减少 0**。两个新 HTML、首页/quickstart/API/platform 导航和最后的 FAQ/API/登录说明检查通过。结论是“增量无新增诊断、页面和入口有效”，不是全站严格构建通过；已有可选框架 autodoc、docstring 和引用等问题不在本轮扩成无关文档整修。

性能工具位于 `tools/performance/`，参考 TC-NG 的 TFIM VQE 示例，用相同 Pauli 项求和与固定 `plain` 收缩顺序，隔离真实 PyTorch 与已安装 beta wheel。CPU 先测 complex64 matmul、VQE forward/value-and-grad、默认及显式 native VVAG；记录完整值/梯度正确性、同步 first-call 和稳态分位数。结果及下一批优先级以 [性能基线](performance.md) 为准，不将 CPU 数字外推 CUDA，也不与原 sparse/OMECO 示例直接比较。

五项 CPU 对比完成两轮，每项 warmup 3/repeat 30，全部通过完整数值门禁。4 qubit/2 layer/batch 2 的稳态 Jittor/PyTorch p50 比：forward 1.05–1.10、value-and-grad 0.68–0.74、默认 VVAG 1.16–1.23、显式 native VVAG 0.81–0.82。64×64 complex matmul 慢 60.66–61.78 倍，256×256 单轮补测慢 149.48 倍。first-call 另行记录，不把稳定迭代收益外推短任务。诊断首轮前三项因工具路径名字误判真实 PyTorch，未给比值；修正安装来源核验并补回归后才执行上述两轮，不混用诊断数据。

源码审计并以 CPU 小探针确认：核心已有 `capture_step`，内部完成 value-and-grad 可重放新输入，但返回后的外部 AD 链断开，不能直接替换插件 `jit`；core-gaps §3.9 已删除“没有图缓存能力”的过时概括并记录精确复现。另记录当前复数 GEMM/batched GEMM 未接入 MKL/cuBLAS 的上游性能需求（§3.11）。普通稠密 TFIM native batching 可继续验证，不因 sparse/custom batching 不完整而整体等待。

本轮没有修改插件运行时或 Jittor 核心，没有更改能力矩阵状态；原三个暂缓的 Jittor 文档不动。工具测试、文档构建、运行示例、性能原始 JSON/NPZ 和独立探针归档到共同父目录的 `jittor-lab/_state/tensorcircuit-docs-perf-20261016/`。用户最初选择先修改和验收，随后授权仅提交、推送 `jittor-tensorcircuit` 的工具与记录；TensorCircuit-NG 文档源码仍不提交、不推送，不更新已有 release。

性能结论不是“插件暂无优化项”：当前最明确需要上游的是复数 GEMM 加速与可组合图重放的外部 AD 合同。插件可继续扩大 native VVAG 覆盖（本轮比默认 loop 快 1.45–1.52 倍），试验内部完成 AD 的确定性整步，以及 profile 包装/规划开销。后两项尚无整线路收益结论，不能把首次调用时间全部归为核心编译，详见 performance.md。

工作区说明：`jittor-lab/worktrees/beta-20261015.lndasg/integration-plugin` 是原 `jittor-tensorcircuit` 仓库的 Git worktree，分支为 `xiazhuo/beta-upstream-integration-20261015`，与原工作目录共享 Git 对象和 `origin`。它用于隔离整合与 beta 验收，不是独立项目；提交后推送该分支即可，无需上传整个 worktree、编译缓存或实验日志。原工作目录的 `xiazhuo/jittor-backend-p2` 分支不自动切换或合并。

最终新增工具回归 **42 passed（2.69 秒）**；Black 检查 50 个文件、mypy 5 个运行时源码文件、capability check 和两仓 diff check 均通过，固定 Jittor 核心 worktree 保持干净。没有重新运行全部 786 个 backend 节点；本轮运行时计算代码不变，新增证据限于文档示例、工具与性能 workload。CUDA 示例使用 NVIDIA L20Z 的设备 0、驱动 550.127.08、CUDA 12.2/cuDNN 8 profile，不将本机结果推广为所有 GPU。

明确上游/插件性能责任与 worktree 用途后，提交前再次运行工具回归：**42 passed（2.87 秒）**；Black、mypy、capability check 与 diff check 均通过。此次仅补充说明并提交已验证工具，未重跑性能基准或全量 backend 回归，不产生新的运行时性能结论。

### 3.19 插件二维 matmul 优化与正确性回归

2026-10-16：在固定 Jittor 2.0.0 / TC-NG 基线上优化插件层。profile 确认普通小矩阵的 einsum 解析与 reshape 规划有可削减开销，因此只为同 dtype、连续、非空、收缩维相等的二维浮点/复数 Var 增加直接 matmul 路径。BatchedVar、高秩、混合 dtype、singleton 收缩广播、空维和 strided 输入不改变实现，AD wrapper/pytree/alias clone 不改；具体性能口径见 performance.md §6。

源码审查与独立 CUDA 复现发现：核心 matmul 用 transpose base 与 GEMM flag 绕过中间 Var，导致直接对转置输入求导为零，而对 base 求导仍正确。插件额外排除双侧 live transpose view，不修改核心；未解决的原生缺口记录在 core-gaps §3.12。显式 float32/64 的 CUDA 原生路径左右各复现一次；同输入的旧 einsum 与加保护后的插件三路梯度全部正确，CPU 禁用 MKL 的 18 个控制场景均正确。complex64 控制不受影响，不从本组结果外推 CPU MKL 或其他 dtype。

新增 `test_matmul_fastpath.py` 36 项，覆盖四种 dtype、普通矩阵、连续/strided 转置及 base 已释放的转置、前向与两路 PyTorch 梯度、双侧原生中间节点/base 梯度、二阶导、单侧 strided、shared/mixed-rank/nested native vmap，以及必须保留 einsum 的异常边界。前两轮测试构造纠正均保留诊断记录：默认 transpose 是连续拷贝，必须显式选择 storage-view flag 才能测试 strided；base 的弱引用释放后不再有 live transpose metadata，必须同时测试保留/释放 base。未改数值容差或删除既有用例来消除失败。

性能工具新增显式源码候选模式和 14 项纯工具回归，默认 installed-wheel 限制不变。候选源码身份以模块哈希确认，不仅依赖仍为 `0.1.0b1` 的版本号。预保护条件的性能试验仅作诊断保留；最终性能和 CPU/CUDA 回归必须全部对应加保护后的相同运行时源码。

最终 CPU/CUDA 定向回归各 **74 passed**（477.11/489.28 秒），包含新增 36 项和既有 38 项收缩测试。纯工具回归 **56 passed**。最终性能两轮小矩阵均通过数值与来源门禁：2×2/4×4 complex64 matmul 加速 **3.61–3.87 倍**，16×16 加速 **2.17–2.19 倍**；一轮 VQE 控制组前后约 1–2% 差异，前三项候选略慢，不宣称整线路加速。64×64 候选仍明显落后于真实 PyTorch，不能关闭核心 complex GEMM 需求。原始数据与精确表格见 performance.md §6。

完整 CPU 回归 **870 passed、8 skipped**（4301.48 秒），8 项均要求物理 CUDA 设备；已安装 cotengra 的集成节点实际通过。正常退出及候选运行时源码哈希检查通过。完整回归使用默认 16 路 op 编译、数值线程仍为 1，其总耗时不是性能基准。

完整 CUDA 回归 **877 passed、1 strict xfailed、0 skipped**（2038.10 秒）；唯一 xfail 仍是 CuPy 13.6.0 负步长 DLPack 导出，未扩大边界。包括 MPSCircuit measure/sample、跨 GPU lazy 放置及真实 CPU/GPU 拷贝在内的既有用例均通过。两端各收集 878 项，自动核验原 beta 的 786 个节点全部保留，新增 92 项包含上一批 42 项工具用例及本批 14 项工具/36 项 matmul 用例。退出码、完成标记、XML、skip/xfail 集合及运行时源码哈希全部核验通过。

Black（52 文件）、mypy（5 个源文件）、capability check 与 diff check 通过。原始证据归档到 `jittor-lab/_state/tensorcircuit-plugin-perf-20261016/`。首次 CPU import 的退出 3 是核心要求重启进程的 bootstrap 路径；另一个使用串行编译的未完成 CPU 轮为主动中断，均单独保留且不计入验收。独立原生 CUDA 最小复现得到中间节点/另一输入/base 梯度 `0/12/24`，正确应为 `24/12/24`，核心问题仍开放。本轮不改核心、TC 运行时或 release，也不升级能力状态。

## 4. 正确性策略

### 4.1 不在同一进程加载 Jittor 与 PyTorch

Jittor 和 PyTorch 使用不同 OpenMP、CUDA 和运行时组件，同进程切换 backend 也会污染 TensorCircuit 的全局 backend singleton。正式差分必须使用三个进程：

1. PyTorch runner 在 `scripts/setup_torch_reference.sh` 管理的独立环境中运行，可用 `JTTC_TORCH_PYTHON` 指定解释器。
2. Jittor runner 在主 `.venv` 中运行。
3. NumPy comparator 比较两个结果。

输入和输出只通过禁用 pickle 的 JSON/NPZ 交换。随机接口不比较两套框架相同 seed 的逐元素结果；基础 `measure/sample` 优先使用显式 `status` 对照解析概率，并单独检查各 backend 固定 seed 的自身可复现性。真正随机采样只比较合法支撑集和统计分布。

### 4.2 每个接口的检查维度

一个接口只有同时满足以下适用项，才能从 partial/unverified 提升为 verified-pass：

- 数值及容差
- physical shape，特别是 0-D、空维和 batch 维
- dtype 与类型提升
- CPU/GPU device residency
- 一阶和必要的高阶梯度
- pytree、`argnums`、`has_aux` 等调用约定
- 非法输入的异常类型和 fail-fast 信息
- 是否发生 host round-trip、densify 或 Python loop

functional fallback 可以作为阶段性结果，但不能标记为原生性能等价。

### 4.3 测试层次

1. 插件单元测试：锁定接口合同、错误语义和回归。
2. PyTorch 差分：比较确定性数值、shape、dtype 和梯度。
3. TensorCircuit 场景测试：Circuit state/expectation、VQE value-and-grad、batched evaluation。
4. Jittor 核心测试：只用于插件无法修复的 dtype、AD、linalg、sparse、device 和 interop 问题。
5. 性能基准：只有正确性通过后才比较编译、吞吐、峰值显存和同步次数。

## 5. 开发顺序

### 阶段 A：完成 PyTorch 语义差分

优先扩展已有实现的测试，而不是增加 ExtendedBackend 新接口：

1. `value_and_grad`、VJP、JVP 的多输入、多输出、pytree、`has_aux` 和 complex128。
2. jacfwd/jacrev/Hessian 的实数、复数和 batched 组合。
3. QR/RQ/SVD/eigh/solve 的 dtype、batch、退化矩阵和 backward。
4. random、cond/switch、device 和 DLPack 的进程/设备边界；独立 generator 与 native vmap randomness、嵌套变换及图重放的组合需另做扩围，尚未覆盖不等于已确认核心缺陷。
5. sparse COO/CSR 的 duplicate、zero-nnz、non-square、gradient 和 CUDA parity。
6. TensorCircuit 官方 backend tests 中 PyTorch 参数化用例的 Jittor 等价接入。

等待较大核心修复期间，下一批优先验证三个已有实现的插件入口组：`convert_to_tensor/cast/item` 的常用 dtype、复实转换梯度及标量提取边界；继承的 `tree_flatten/tree_unflatten/tree_map` 的直接往返、重复叶子身份、空节点及结构错误；`cond/switch` 的选中分支、副作用、梯度与索引校验。先限定 CPU/CUDA eager 合同，不扩展到完整 dtype promotion、native vmap 或 compile；这里只列验证计划，不据源码或间接覆盖提升能力状态。

阶段出口：PyTorchBackend 已支持且 TensorCircuit 实际调用的常用接口，在声明 profile 内均有 targeted test；没有 silent cast、silent device no-op 或意外 host fallback。

### 阶段 B：解除 Jittor 核心阻塞

当前 §3.16 已完成新基线的源码 CPU/CUDA 全量及官方 core 双会话；§3.17 又完成独立安装 beta wheel 的 786 节点 CUDA 全量、cotengra CPU/CUDA 补验和完整性检查。基础 eager complex64 beta 验收通过，无仍未闭合的该范围 P0，发行版采用 `v0.1.0b1` GitHub prerelease，不上传 PyPI。核心与 TensorCircuit 固定源码 editable 安装的边界继续保留，不把插件 wheel 验收扩为三个项目的 wheel/PyPI 验收。

当前核心未解决事项按优先级继续推进：P1 为自定义 Function 二阶断链、原生 complex pow 缺 kernel、CPU 已实测的整数零除异常，以及不属于本轮 CPU/CUDA 范围的 ACL fused SGD 风险；P2 为复数 GEMM 加速、step-replay 外部 AD、SGD 自动收集缺席梯度、DLPack stride/stream、持久逻辑设备、sparse/custom batching、通用 callback/legacy 高阶 AD 和 sparse 批处理。CPU 证据不外推未测 CUDA，源码风险不冒充真机缺陷；问题明细与关闭条件只在 core-gaps 维护。它们不扩大本轮基础 beta 的支持声明。

§3.13 起，涉及跨层状态、存储体系或 checkpoint 迁移的较大核心修改交由上游；本地仅保留独立可验收的小修复及明确拒绝保护。等待期间继续推进插件差分、完整 profile 回归和已有 fallback 的语义验收，不把未验证接口都归类为核心阻塞。

native `vmap` 和 device RNG 保留显式入口；默认 loop、NumPy RNG 和设备扫描 fallback 不因源码出现新实现就机械删除。后续可继续推进无需核心大改的测试：SGD 大于 80 个参数的 fused 分块与 lazy 保存/快照别名、native vmap 非默认轴与 kwargs 旧函数引用、complex wide QR/RQ 的独立 HVP 参考、complex128 全 profile，以及 sparse 空输入和 dtype 扩围。这些尚未确认缺陷，不作为已知 core-gap。互操作 stream/多 GPU 和 batched sparse 按实际 workload 推进；不接入已退役的 `vcompiler`，先验证当前已有 `capture_step` 的确定性内部 AD 整步，不将它等同于完整函数级 compile。活动问题只在 `jittor-core-gaps.md` 中维护。

生命周期另做独立进程探针：重复高阶求导后释放用户引用、执行回收并观察 held/lived Var、op 与 allocator 指标是否持续增长，区分固定缓存、失败帧保留与真正的不可回收引用。§3.14 的文件末计数变化只是审计线索，不据此新增“已确认泄漏”的 core-gap。

### 阶段 C：替换性能 fallback

当前优先顺序已转为：先完成 TC-NG 用户文档的增量 beta 验收，再以固定基线性能工具定位瓶颈。上手示例 CPU/CUDA 结果与静态构建限制见 §3.18，实测与接口优化清单见 [performance.md](performance.md)。任何性能改动仍以前述数值、梯度、设备及完整性回归为前提。

在语义差分稳定后，逐步替换 Python loop、NumPy round-trip 和 dense fallback：

- native vmap/VVAG
- 原生或编译式 matrix exponential、Lanczos/LOBPCG
- prefix scan 等组合式 fallback 的原生替换（高维 lexsort 已移除 host round-trip）
- 更完整 sparse kernel
- 先验证已有 `capture_step` 的内部 AD 整步重放；完整函数级 compile 的外部 AD/RNG 合同单独推进

阶段出口：代表性 Circuit/VQE/batched workload 与 PyTorchBackend 做性能对比，且性能优化不改变阶段 A 的结果。

## 6. 当前验收命令

不同 profile 的整个测试/编译阶段必须串行。CUDA 先导入 Jittor 再调用 pytest，
避免首次 CUDA 配置重启解释器时丢失 pytest 参数。

```bash
source scripts/activate_cpu.sh
python -m pytest -q --jittor-device=cpu
python example.py
python tools/backend_capabilities.py check
black --check src tests example.py tools
mypy src/jittor_tensorcircuit

source scripts/activate_gpu_jtcuda.sh
CUDA_VISIBLE_DEVICES=0 python -c 'import jittor; import pytest; raise SystemExit(pytest.main(["-q", "tests", "--jittor-device=cuda"]))'

source scripts/activate_cpu.sh
python -m pytest -q -m reference --jittor-device=cpu
```

## 7. 决策原则

- 当前只以 PyTorchBackend 已支持能力为主线，完整 ExtendedBackend 暂缓。
- 能在插件中用 Jittor 原语正确表达的功能，优先在插件实现和测试。
- 只有涉及 Var/dtype、autograd graph、batch transform、kernel、allocator、device 或 DLPack 生命周期时才修改 Jittor 核心。
- 遇到大面积核心改动时先形成最小复现、源码定位和验收测试，再反馈维护者。
- capability matrix 当前的 `pytorch_parity_gaps = 0` 只代表同名实现路径齐备；大量 partial/unverified 语义仍未完成。
