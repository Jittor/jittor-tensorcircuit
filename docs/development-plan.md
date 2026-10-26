# Jittor TensorCircuit 后端开发规划

状态：按 TensorCircuit PyTorchBackend 对标

更新日期：2026-10-10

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

- Jittor：自 2026-10-13 起固定为上游 [`Jittor/jittor`](https://github.com/Jittor/jittor) `2.0-refactor` 分支的 [`659e6a47`](https://github.com/Jittor/jittor/commit/659e6a47f42466ba407f2d453c0d1224ba5ca0c6)（“Refactor 2.0 (#18042)”），包版本 `2.0.0`。不再跟随分支头：升级基线需要重新执行 §6 并在 §3 记录。此前使用 `514flowey/jittor` 的 `refactor-2.0`（最后验证的提交为 `34441610`）；旧 `063531e5` 分支仅保留用于历史对照
- TensorCircuit-NG：工作区本地源码 `/home/flowey/Code/tensorcircuit-ng`，自 2026-10-15 起为 `bc71d663`（版本 1.10.0），插件依赖声明为 `>=1.8,<1.11`；此前为 1.8.0
- TensorNetwork-NG：`0.5.1`
- PyTorch 参考环境：`2.5.1+cpu`
- Python：`3.11.13`

`659e6a47` 的包版本为 `2.0.0`，插件依赖相应声明为 `jittor==2.0.0`。旧 fork 声明的 `1.3.11.0` 与 PyPI 发布版同名，而 PyPI 版缺少插件需要的 `jittor.autograd` 等接口，导入即失败；按旧声明安装插件时，pip 还会用 PyPI 版替换本地 editable 核心。`2.0.0` 尚未发布到 PyPI，安装必须先从固定提交安装核心。开发环境 editable 安装本地 Jittor、TensorCircuit-NG 和插件；核心仍使用 `editable_mode=compat`，避免可选 compat 包的 namespace 遮蔽。更新源码后应重新安装 editable 元数据，避免残留旧版本依赖信息。

Jittor 2.0 的构建配置改用 `JT_BUILD_*` 环境变量，运行时开关改用 `JT_*`，例如 `JT_BUILD_NVCC_PATH`、`JT_BUILD_CONV_OPT`、`JT_LOG_SILENT`。旧的无前缀名（`nvcc_path`、`conv_opt`、`log_silent`）仍然有效，但每个进程会给出一次 `DeprecationWarning`。`scripts/activate_*.sh` 已改为只设置带前缀的名字。

### 2.2 代码所在层级

本项目实现的是 backend adapter，不重新实现 `Circuit`、`DMCircuit`、`MPSCircuit` 等线路类。

TensorCircuit 的线路、gate、expectation 和 contraction 逻辑继续使用原实现；它们通过统一 backend API 创建张量、执行线性代数和自动微分。Jittor 插件负责把这些 backend API 映射到 Jittor。

TensorNetwork-NG 是直接依赖。插件需要同时注册 TensorCircuit 和 TensorNetwork 两套 backend factory，并实现 TensorNetwork `AbstractBackend` 与 TensorCircuit `ExtendedBackend` 中 PyTorchBackend 实际使用的合同。当前没有修改 TensorNetwork-NG 的必要；只有发现其公共合同本身存在框架无关错误时才考虑 fork。

## 3. 当前状态

基线迁移提示：以下能力矩阵以旧核心 `063531e5` 的历史证据为基础，另按本轮已确认的浮点除法缺口收紧 `mod/floor_divide` 为 partial。初次重构迁移见 §3.9，最新 `e40cb0db` 的集成修补与复验见 §3.12；不自动继承旧基线的 verified-pass 或 beta 候选结论。

自动生成的 capability matrix 合并两层抽象、公开 alias 和 PyTorchBackend 额外公开 API 后包含 180 个能力。当前源码解析结果为：

- Jittor concrete path：145
- 上游 generic fallback：29
- abstract stub/missing：6
- PyTorch parity stub gap：0

六个 abstract stub 正是第 1 节暂缓的接口。PyTorchBackend 在抽象合同外提供的 `optimizer` adapter 已在插件实现基础 pytree/Adam 路径，因此同名实现缺口重新归零。

这不代表 parity 已完成。当前 CPU complex64 profile 中有 53 项标记为 targeted verified-pass；其余接口仍有 72 项 unverified、33 项 partial、16 项 functional fallback 和 6 项 missing。相对旧统计，两项除法接口因新增边界证据由 verified-pass 收紧为 partial，并非移除实现。inv/det 新增定向高阶差分但仍只标 partial。后续工作重点从“补同名方法”转为“验证和收紧可观察语义”。

旧基线曾进入基础 eager CPU/CUDA beta 候选验收；当前是上游修复合入后的集成回归阶段，原生 complex128 和 SVD 联合相位项已补入核心。正式 beta 的范围以主要线路工作流、核心一阶 AD、CPU/CUDA device residency 和常用 linalg/sparse 的新基线回归证据为准，不能继承旧分支的验收标签。

本项目 beta 的验收范围固定为“基础、普遍的电路构建和运行”：

- CPU/CUDA eager、complex64 为必须 profile；complex128 是增强 profile。
- `Circuit` 的常用固定门、参数化单比特门、常用双比特门、state、expectation 和一阶参数梯度通过。
- `Circuit` 的基础 `measure`、实现概率、完整状态/张量网络两种 `sample` 路径、常用 sample format 和固定生成器可复现性通过。
- `DMCircuit` 的基础 density-matrix 输入、常见 Kraus/noise channel 和一阶噪声参数梯度通过。
- `DMCircuit` 的混态 `measure` 结果/实现概率，以及完整状态/张量网络两种 `sample` 路径通过。
- `MPSCircuit` 的无截断基础线路、梯度、`measure` 和 `sample` 通过；最大 bond-rank 与绝对/相对误差截断满足 SVD 数学 oracle、state/expectation 自洽和稳定 rank 区间梯度。§3.9 的 CUDA 测量批次已通过 2/3/5 比特重复 lazy 构图、概率与设备驻留定向验收并撤除 skip；最新基线复验见 §3.12。
- `U1Circuit` 的初始化、常用守恒门、to-dense、expectation、一阶参数梯度、`measure` 和保持粒子数的 `sample` 通过。
- 不在 beta 支持范围的路径必须明确 fail-fast，不能 silent zero、silent cast 或 silent device no-op。

beta 不要求 PyTorchBackend 自身未实现的六个接口，也不要求 native `vmap`、函数级 compile 和所有 fallback 的性能等价。

### 3.1 已建立的能力

- TensorCircuit/TensorNetwork 双注册和 `tc.set_backend("jittor")`。
- 基础线路、expectation、state、`value_and_grad`。
- dense Circuit、带 SVD 的 MPSCircuit、DMCircuit Kraus 流程和 U1Circuit 的跨进程 PyTorch 工作流差分。
- 常用固定门/参数化门组合、DMCircuit 噪声参数梯度和 U1Circuit `iswap` 梯度的 PyTorch 差分。
- Circuit/DMCircuit/MPSCircuit/U1Circuit 的基础 `measure`、实现概率和 `sample` 工作流回归；覆盖显式 `status`、两种 Circuit 采样路径、常用格式、固定 seed 可复现性、Bell/GHZ correlation 与 U1 粒子数守恒。CPU 四类工作流已有回归，CUDA MPSCircuit 在 §3.9 批次通过并解除 skip；最新基线复验见 §3.12。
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
| `vmap` | 默认先走核心 batching，遇到无 batching rule 的算子回退为 pytree-aware Python loop；`native=True` 只用核心 transform，`native=False` 只用循环（§3.22） | 回退前的那次尝试会多执行一次函数；回退后的循环版耗时和内存随批量线性增长 |
| `vectorized_value_and_grad` | 对 batched value 求和后一次反向；`native` 取值同 `vmap` | native 模式保留 alias 隔离与共享参数梯度求和 |
| `jit` | 默认返回原函数 | 与 PyTorch 默认 eager 行为兼容；`jit_compile=True` 同 NumPy/CuPy 后端一样被忽略（TC 的 `PauliStringSum2COO` 会请求它） |
| `expm` | eager scaling-and-squaring/Taylor | 非原生优化实现 |
| `lobpcg_standard` | dense `eigh` fallback | 不具备迭代稀疏复杂度 |
| `eigsh_lanczos` | Python eager Lanczos | 非编译变换 |
| `cumsum` | 设备内可微 doubling scan | O(log N) 轮；原生 CUDA float64 多行缺陷已按 §3.9 复验关闭，替换 fallback 仍需更多轴/架构及性能对比 |
| stateful/implicit random | 默认 NumPy Generator；`set_random_state(..., native=True)` 选择设备 RNG | native 每个随机原语同步；自 Jittor `316e1fe7` 起 CPU/CUDA 非零状态均可精确恢复，工厂不再告警（§3.14）；无 compile/native-vmap random 合同 |

### 3.3 语义边界与待验证项

- `grad/value_and_grad` 的 complex64 eager 合同已通过定向验证。pytree 沿用 generic 语义：None 是空节点、普通 dict 按排序 key 遍历，不复制 PyTorch 的 None 叶子语义；`has_aux` 继续兼容既有多个辅助输出，并保留 `grad` 的 `result[1:]` 结构。单样本非实标量输出必须显式归约，否则 fail-fast。
- `convert_to_tensor`：Python scalar/list 的默认 dtype、大整数、复数、空容器及 NumPy scalar/list 已有差分；负 stride 数组单独按 NumPy 检查值，不宣称与 PyTorch 的布局接受/异常合同一致。更广泛混合容器和布局边界仍为 partial。
- `sum/mean/std`：归约轴、0-D、空维度和 real/complex64 前向及梯度已有定向测试；整数 sum 提升为 int64，mean/std 拒绝整数。std 使用 FP64 实/虚分量的缩放和平移实现总体标准差，覆盖 float32/complex64 极端幅值和小 spread；输出保留原实 dtype，但有 FP64 运算成本，不宣称 float64 任意极端输入已稳定，保持 partial。
- `optimizer`：SGD/Adam 多步 quadratic 与量子线路训练、稳定参数身份、状态恢复及失败调用不污染状态已有定向测试。上游已修复常规 SGD dampening，`316e1fe7` 起中途开启 momentum、晚激活参数的首次更新与旧 checkpoint 兼容也已对齐 PyTorch；未参与 loss 的参数被当作零梯度、ACL/FSDP 未验证，见 core-gaps §3.6；复数参数、其他 optimizer/scheduler、跨设备或跨框架 checkpoint 未验证，保持 partial。
- 高精度多目标梯度：已定位并修复 Jittor scalar ArrayOp 的 JIT key 缺少 dtype 问题，移除 float64/complex128 alias 差分的严格 xfail。该路径需要修复后的 Jittor fork，根因、复现与验收见 §3.4；不据此宣称完整 complex128 parity。
- `vjp`：数值和 complex64 基础路径通过；当前保留计算图以支持抽象层 Hessian，而 PyTorchBackend 默认 detach 且其继承 Hessian 在 `vmap` 组合中报错，需由 TensorCircuit 明确统一合同。
- `jacfwd`、Hessian：实数基础路径通过；复杂 pytree 与复数差分不足。
- QR/RQ 历史结果：重构前 CPU 的 real/complex64/128 与 CUDA complex64 矩形前向/backward 可用；2026-09-06 的旧核心 CUDA complex128 tall/wide/batched 复查也通过。refactor-2.0 的 dtype 与接口迁移范围以 §3.9 为准，不据旧结果宣称当前 complex128 可用。
- SVD：按最大 rank、绝对/相对 truncation error 以及两者组合的截断合同均通过 CPU/CUDA complex64 oracle；MPSCircuit 的误差截断 state 和稳定 rank 区间梯度也已验证。动态保留 rank 需要同步一个标量，尚不属于函数级 compile 路径。TensorNetwork-NG 0.5.1 PyTorch 路径对 complex `torch.svd` 返回的 `V` 只转置而未共轭，不能作为 complex MPS 截断真值，Jittor 不对齐该已确认缺陷。
- `eigh/eigvalsh`：complex eigenvalue dtype 已在插件边界归一化为 PyTorch 的实 dtype；batched complex eigenvalue 和相位不变 eigenvector loss 的 backward 已通过 CPU/CUDA PyTorch 差分。Jittor core 返回下三角折叠梯度，插件先投影到 Hermitian 子空间，使合法 Hermitian 输入的梯度对齐 PyTorch 的完整 Hermitian 语义。
- `solve`：real/complex 已走原生实现；complex64 的向量 RHS 和 batched matrix RHS 已通过 CPU/CUDA 隔离进程 PyTorch 前向及两路梯度差分。complex128 batched matrix RHS 和退化矩阵异常属于增强 profile 后续验证。
- complex inverse trigonometric/hyperbolic：实数路径可用；复数 branch cut 与梯度尚未对齐 PyTorch。
- DLPack：连续 CPU/CUDA、classic/versioned capsule、copy、device id 和 ownership 已具备核心测试；非连续输入新增同设备连续拷贝导入，不是 stride view 或非连续零拷贝，外部 stream 仍采用保守同步。
- sparse：插件公开 rank-2 COO/CSR；核心 rank-3 COO 的 `to_dense` 及 values 梯度已在 CPU 验证，`316e1fe7` 起 coalesce 在设备内完成，但 `coalesce`、CSR 和 `spmm` 仍限二维，完整格式互转尚未验证。
- device：CPU/GPU0 已验证；多 GPU tensor 独立迁移和外部互操作尚未验证。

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

### 3.14 `6a850ea5` 复验与官方测试差分审计

2026-10-09：上游提交 `6a850ea5`（基于 `316e1fe7`）处理了 10-05 评估报告提出的五个核心问题。插件 `976cecdc` 未变，本节记录复验、过时测试清理及对齐审计。环境为 conda `tensorcircuit`（Python 3.11.13，Jittor editable 安装，TC-NG 1.8.0 PyPI），RTX 4090 + CUDA 12.2，每条测试线独立 `JITTOR_HOME`；原始日志在同级 `jittor-lab/_state/tc-eval-20261009/`，详细报告在插件 `local/evaluation-report-2026-10-09.md`（不纳入版本控制）。

**核心修复复验（CPU/CUDA 均通过）**：张量维度上限提到 32，稠密线路 10/11/12/16/20 比特的 state 和 value_and_grad 正常，10–20 比特与 PyTorch 相差约 1e-6，33 维有明确报错；复数 `jt.norm` 返回实数 dtype；`Var * Gate` 回退正常，amplitude damping 前向 −0.4、梯度 2.0 与解析值一致；无 cmake 时 oneDNN 自动回退并警告一次；秩亏 QR 在 CPU/CUDA 上一致抛 `LinAlgError`。

**旧 core-gaps 逐项复验**：
- CUDA 原生 RNG：float32/64 uniform、normal 及无权重/加权 categorical 的非零状态恢复全部精确重放，自然延续与恢复结果不同（排除"永远相同"的假通过）。
- SGD：`momentum` 0→0.8 得 `[0.8, 0.6]`，晚解冻参数得 0.8，与 PyTorch 一致（`316e1fe7` 引入逐参数 `momentum_initialized` 标记）。未参与 loss 的参数仍被当作零梯度（Jittor 0.84，PyTorch 0.8），记入 core-gaps §3.6。
- native vmap：共享 target 的逐样本梯度为 `[1, 2, 3]`；映射 A + 共享 RHS 的 `solve` 与逐样本 NumPy 一致。
- 复数高阶 AD：`inv` 二阶导 0.453571、QR 二阶导 28.5，与独立 PyTorch 进程及解析值一致。SVD/eigh 本轮未复验。
- 浮点除法：核心 `jt.fmod` 的 signed zero 与 finite-over-inf 正确；`floor_divide` 的 Inf 与十进制除数通过。插件 `mod` 仍用 `jt.mod` 加修正拼 fmod，signed zero 和无穷除数仍错，属于插件问题。
- DLPack：零元素 CUDA null buffer 的设备元数据已正确；非连续导出仍明确拒绝。
- sparse：coalesce 已在设备内完成，只读回合并数量；仍限二维。

**过时测试与告警清理**：移除 10 个已 XPASS 的 strict xfail——`test_refactor_division.py` 中 floor_divide 的 finite-over-inf 与 decimal-divisor、`mod` 的 decimal-divisor（float32/64 共 6 个），`test_native_random.py` 中 CUDA 非零状态恢复 3 个，`test_dlpack_layouts.py` 中 `(0,3)` CUDA 空 buffer 1 个及其专用 try/except。`mod` 的 signed-zero 与 finite-over-inf（4 个）保留 strict xfail，reason 改为插件组合实现。`_native_random.py` 删除 CUDA 工厂的 RuntimeWarning，`set_random_state` 的 docstring 同步；原"CUDA 必须告警"的测试改为"两种设备都不告警"。三个测试文件 CPU **74 passed、4 xfailed**，CUDA **73 passed、5 xfailed**（多出的 1 个为 CuPy 负 stride producer）；`test_native_random.py` 以 `-W error::RuntimeWarning` 运行 CPU/CUDA 各 **29 passed**。

**插件全量**：默认 `use_mkl` 下 CPU **646 passed、8 failed**，CUDA **644 passed、12 failed**；失败均为上述过时 xfail（清理前）、能力矩阵工具缺少同级 TC 源码，以及 PyPI TC 1.8.0 中 PyTorch `softmax` 的参考端 bug。

**官方测试差分审计**：取 TC-NG v1.8.0 中使用 `tfb`/`jaxb`/`torchb` 的 973 个用例，把三个 fixture 映射到同一目标后端，在 PyTorch 与 Jittor（CPU）隔离环境中分别运行并按用例 ID 对比：都通过 628、都失败 134、PyTorch 通过而 Jittor 失败 **68**、Jittor 通过而 PyTorch 失败 74（其中 42 个是 `torch.func.vmap` 不允许 `.item()`/`requires_grad_()`）、PyTorch 通过而 Jittor 跳过 6（环境不含 torch）。68 个差距的归因：`tc.interfaces` 未注册 jittor 25，`K.tile` 调用已删除的 `jt.tile` 13，`Var` 缺 `__complex__` 6，`searchsorted` 3，秩亏 QR 3，分配器 block id 耗尽 3，autoray 未注册 3，`test_optimizers` 自身无 jittor 分支 3，`Var @ ndarray` 2，`K.norm` 多维语义 4（`projected_subsystem` 2、`init_tensors` 2，均为静默错误），`sparse_shape`/`eye` 1。`init_tensors` 失败于用外部张量构造的 `MPSCircuit`：`FiniteMPS` canonicalize 用 `backend.norm` 归一化三维张量，逐行范数广播后把末端 bond 从 1 变成 2，施加门后波函数长度为 16；进程内临时改为展平求范数后恢复正确。完整清单与优先级见 core-gaps §2、§5。

**性能**：稠密线路 10–20 比特 value_and_grad 的 Jittor CPU 耗时为 PyTorch CPU 的 1.1–1.3 倍，Jittor CUDA 在 20 比特时约快 2 倍。默认 `vmap`/`vvag` 慢 12–17 倍，`native=True` 与 PyTorch 持平。DMCircuit 因 transpose 置换写进 JIT key 而每次运行重编译，慢约 400 倍（core-gaps §3.3）。GPU 1/2 在测试期间被其他任务占用，CUDA 计时取自空闲的 GPU 3。

**能力矩阵**：同步 `vmap`、`set_random_state`/`get_random_state`、`stateful_rand*`/`implicit_rand*`、`optimizer`、`mod`、sparse 与 `to_dlpack`/`from_dlpack` 的 override 说明，不提升任何 status。`docs/backend-capabilities.{json,md}` 只按 override 文字变化同步；生成工具仍需同级 `../tensorcircuit-ng` 源码，本机没有，用 TC v1.8.0 tag 生成会额外改变 PyTorch `log` 等条目，因此只应用说明文字的差异。

### 3.15 插件对齐修复与 `34441610` 复验

2026-10-10：上游提交 `34441610` 处理了 core-gaps 中的分配器上限、`__complex__`、`__matmul__` 回退与 transpose JIT key。本轮只修改插件仓库，修复 §3.14 审计列出的插件缺陷，并对新发现的核心缺陷记录独立复现。环境同 §3.14，原始日志在同级 `jittor-lab/_state/tc-eval-20261010/`。

**核心修复独立复验**（只用 Jittor 与 NumPy，CPU 与 CUDA）：`complex(v)` 与 `np.asarray([复数 0 维 Var, ...])` 正常；`Var @ ndarray` 转换为 Var，`Var @ 自定义对象` 回退到其 `__rmatmul__`；4 个新的随机 12 维置换热身后 +0 编译、CPU 约 0 ms、CUDA 约 1 ms。分配器：官方 30 比特 `test_large_scale_sample` 现在通过，耗时 969 s；修复前在 `tot_block_id < ID_LIMIT - 1` 处失败并污染后续运算。

**插件修复**（均与 PyTorchBackend 逐项对照）：
- `norm`：改为 `jt.norm(tensor.reshape((-1,)))`。原实现沿 `dim=-1` 求范数，对矩阵返回逐行范数，静默破坏 `projected_subsystem`，以及 `FiniteMPS` canonicalize 时的归一化（用外部张量构造的 MPS 末端 bond 由 1 变成 2）。复数结果为实 dtype，零点梯度为 0，与 `torch.norm` 一致。
- `tile`：`refactor-2.0` 没有 `jt.tile`，改为 reshape 加 broadcast；形状对齐、零重复和梯度累加与 `torch.tile` 一致。
- `sparse_shape` 返回 Python int 元组，`eye` 把 `N`/`M` 转为 int，修复 TensorNetwork `FiniteMPS` 环境（`measure_local_operator`）。
- `searchsorted` 先把序列参数转为张量。
- `mod` 改用 `jt.fmod`（signed zero、无穷除数、十进制除数、大 int64 与两路梯度均正确）；整数 `mod`/`floor_divide` 先检查除数是否含 0，有则抛 `RuntimeError("ZeroDivisionError")`，与 PyTorch 一致，避免核心整数除零在 CPU 上崩溃、在 CUDA 上返回垃圾值。代价是整数除法一次标量同步。
- 秩亏 QR/RQ：移植 TensorCircuit `pytorch_ops.torchqr_grad`（把 |diag R| < 1e-8 夹到 1e-8 后求解，宽矩阵按 TC 分块）为 `_RegularizedQR`。为保留原生路径的高阶导和 native vmap，只有在需要梯度且 R 对角线有元素小于 1e-8 时才走正则化路径（一次标量同步）；该路径受 core-gaps §3.1 限制只有一阶导。良态输入下两条路径的一阶梯度在 float64/complex128 的高、方、宽矩阵上相差 < 1e-9。秩亏梯度与 PyTorchBackend 在 6 种形状上一致；其中两种（`qr` 的 3×2、`rq` 的 2×3）PyTorch 和 Jittor 都给出 1.77752，而中心差分约 2.690，说明在这些不可微点上有限差分不能作为参考，回归改用 PyTorch 数值。
- `device`：Jittor 的 `numpy()` 会把 CUDA buffer 迁到 host，且与 `.cpu()` 的结果不可区分（core-gaps §3.3）。插件对 `device_move(..., "cpu")` 和 host DLPack 导入的张量打实例标记；其余在 CUDA profile 下位于 host 的张量报告 `gpu:{device_id}`，与 PyTorch 读回后的设备一致。原 `("cpu", 3, "cpu") → cpu` 的属性单测改为显式标记 host 放置。
- `enable()` 把 `jittor`、`jittor_core` 注册到 `tc.interfaces.tensortrans.module2backend`，并在 autoray 可用时注册 `log10`/`log2`（cotengra `strip_exponent` 需要）。

**测试**：新增 `tests/test_pytorch_parity.py`（norm、tile、sample_expectation、sparse_shape/eye、MPS-from-tensors、projected_subsystem、searchsorted、秩亏 QR/RQ 与 PyTorch 数值、正则化与原生反向一致性、12/16 比特稠密线路、interfaces、cotengra strip_exponent）；`test_refactor_division.py` 删除最后 4 个 `mod` strict xfail，新增整数零除数测试；`test_refactor_device.py` 新增读回后逻辑设备测试。插件全量：CPU **686 passed、2 failed、6 skipped**（默认 `use_mkl`，16 分钟），CUDA **688 passed、2 failed、3 skipped、1 xfailed**（48 分钟）。两个失败为环境问题：能力矩阵工具需要同级 TC 源码；PyPI TC 1.8.0 中 PyTorch `softmax` 的参考端 bug。xfail 为 CuPy 负 stride 生产端。插件已不再有任何 strict xfail 指向 Jittor 数值缺陷。

**核心新缺陷**（独立复现写入 core-gaps）：`jt.Function` 二阶导静默为 0（CPU/CUDA）；整数零除数在 CPU 上 SIGFPE、在 CUDA 上返回 `4294967295`；`numpy()` 读回与 `.cpu()` 不可区分。审计中曾怀疑 64 位 `fmod` 有错，复查发现是探针用 `jt.array(np_int64)` 未传 dtype 导致输入先被收窄，并非核心缺陷，未记录。

**官方测试差分**：与 core-gaps §1.1 相同：比较 963 个用例，都通过 690、都失败 106、Jittor 通过而 PyTorch 失败 92、PyTorch 通过而 Jittor 未通过 12（上一轮 68）。12 个均非功能差距：6 个 `torch_interface` 因环境不含 torch 跳过，3 个 `test_optimizers` 测试本身无 jittor 分支，3 个是分组运行时首次 `import jittor` 的 `SystemExit: 3`，单独重跑通过。排除的 10 个用例（噪声模型与 classical shadows）在 PyTorch 上全部失败。第一次全量运行在 `test_noisemodel` 处、第二次在 shadows `test_jit` 处长时间占用 CPU 且 pytest-timeout 未能中断（Jittor 可能接管了信号处理），均手动终止后改为分组运行。

**循环 vmap 的规模问题**：修好 `tile`/interfaces 后，`test_noisemodel`（`nmc=100000`）进入插件默认的循环 vmap，82 分钟后占用 95 GB，被手动终止；单独测量 `sample_expectation_ps_noisfy` 每条轨迹约 4.5 ms、每 1000 条约 0.24 GB，结果正确（约 −0.13，期望 −0.12）。classical shadows 的 `test_jit` 也需数百秒。PyTorch 在这些用例上因 `torch.func.vmap` 不允许 `.item()` 而失败，不计入对齐差距；重跑差分时排除了 `test_noisemodel` 与 `test_general_noisemodel`。

**能力矩阵**：`mod`、`floor_divide` 由 partial 改为 verified-pass；新增 `norm`、`tile`、`sparse_shape`/`eye` 的 verified-pass 条目；修正 `searchsorted`（原标 verified-pass 但列表输入失败）、`qr`/`rq`（原标 verified-pass 但秩亏求导失败）和 `device` 的说明；基线改为 `34441610`。生成文件只按 override 与工具文字的变化打补丁（理由同 §3.14）；`tests/test_capabilities.py` 同步新基线与状态，其除 `check` 子进程以外的断言已对补丁后的 JSON 验证通过。上一轮改动工具文字时删掉了该测试断言的 `e40cb0db`、`local operand-cast fix` 与 `development-plan.md`，本轮一并修正。

### 3.16 切换到上游 Jittor 2.0.0（`659e6a47`）

2026-10-13：基线由 `514flowey/jittor` 的 `refactor-2.0` 改为上游 `Jittor/jittor` 的 `2.0-refactor@659e6a47`（包版本 `2.0.0`）。核心从该提交构建 wheel，装入独立 venv（Python 3.11.13、NumPy 1.26.4、SciPy 1.13.1、TensorCircuit-NG 1.8.0（PyPI）、TensorNetwork-NG 0.5.1、CuPy 13.6.0），不使用工作区里的核心源码树。验证期间该源码树先后经历两次提交和一次带冲突的合并，因此当天在它上面得到的结果不作为证据。另外用 `editable_mode=compat` 做了 editable 安装，确认 README 的开发环境流程可用。

**适配结论**：插件源码无需改动即可导入并运行，`example.py` 的值与梯度与上一基线逐位一致。需要跟进的是以下几处：
- **依赖声明**：`jittor==1.3.11.0` 改为 `jittor==2.0.0`。旧声明与 PyPI 发布版同名：在干净环境中安装插件 wheel 会得到 PyPI 的 1.3.11.0，导入时报 `No module named 'jittor.autograd'`；对已经 editable 安装 2.0.0 的环境执行 `pip install -e jittor-tensorcircuit`，pip 会把核心替换成 PyPI 版。改为新声明后，editable 核心保持不变。
- **环境变量**：核心改为 `JT_BUILD_*`/`JT_*` 命名空间，无前缀名每个进程给出一次 `DeprecationWarning`。三个激活脚本改为设置 `JT_BUILD_NVCC_PATH`、`JT_BUILD_CONV_OPT`，并清除旧名。
- **梯度警告**：`jt.grad` 现在对每个与 loss 无关的目标发出 `UserWarning`。插件合同允许未使用和 stop-grad 的输入并返回零梯度，因此 `_gradients_for_args` 只过滤这一条消息。代价见 core-gaps §5：经插件求秩亏 QR 正则化路径的二阶导时，看不到核心的这条提示。
- **新核心缺陷**：CUDA 默认的 fused SGD 在 `load_state_dict` 恢复状态后静默算错，并改坏源 optimizer，独立复现见 core-gaps §3.9。`fused=False` 与 CPU 结果正确，Adam 不受影响。`test_optimizer_factory_restores_native_state[sgd]` 在 CUDA 上标为 strict xfail。

**测试**（未安装 PyTorch 参考环境，差分用例跳过）：CPU **518 passed、1 failed、175 skipped**；CUDA **521 passed、1 failed、170 skipped、2 xfailed**。失败只有能力矩阵 `check`，它需要同级 TC 源码。xfail 为 CuPy 负 stride 与上述 SGD 缺陷。修改前在同一提交上，CUDA 的 SGD 用例是真实失败，两个 profile 都会出现 `jt.grad` 与无前缀环境变量的警告；修改后二者都消失。`black --check` 通过；`mypy` 报告 `tile` 中一个已有的标注错误（`backend.py:994`），在原始源码和上一基线上同样存在，与本次迁移无关。

**core-gaps 复验**：§3 的脚本在 CPU 与 CUDA 上逐项重跑，结果与 `34441610` 相同：`jt.Function` 二阶导仍为 0（新增 `UserWarning`）；整数 `fmod` 零除数在 CPU 上 SIGFPE、在 CUDA 上得 `4294967295`；`numpy()` 读回与 `.cpu()` 仍不可区分；sparse 仍限二维；SGD 对缺席参数仍得 0.84；仍无 `jt.compile`。

**工作流探针**：8 比特 VQE 能量与 numpy 后端一致（误差 6e-7），梯度与有限差分一致（1e-6）；Adam 50 步把能量从 −2.09 降到 −9.61；DMCircuit 噪声信道、MPSCircuit 截断、采样统计、complex128、`scipy_optimize_interface`、`numpy_interface` 均通过。在本基线上仍可复现、并已登记到 core-gaps §5 的有两项：`PauliStringSum2Dense` 因 `jit_compile=True` 报错；CPU 上 15 比特起每次求值约 0.6 s 的固定开销。

**能力矩阵**：基线文字加入 `659e6a47`，`optimizer` 的说明加入 CUDA SGD 恢复缺陷，状态不变（仍为 partial）。工作区没有生成当前矩阵所用的那份 TensorCircuit-NG 源码：v1.8.0 与当天的 master 都会引入无关差异，例如 master 新增的 `fft` 缺口。因此生成文件只按工具文字和 override 的变化打补丁。补丁内容取自同一份 TC 源码上修改前后两次生成的差异，修改过的字段与工具输出逐字一致。`tests/test_capabilities.py` 增加对 `659e6a47` 的断言，除 `check` 子进程外的断言已对补丁后的 JSON 验证通过。

### 3.17 插件侧修复：Pauli 串哈密顿量、复数 `power` 与 CPU 线程

2026-10-13，环境同 §3.16。

**Pauli 串哈密顿量**：`PauliStringSum2COO`/`PauliStringSum2Dense`，以及依赖它们的 `templates.hamiltonians`、`heisenberg_hamiltonian(sparse=True)`、`applications.vqes`，原先都失败，原因有两层：
- TC 用 `backend.jit(PauliString2COO, jit_compile=True)` 包装构造函数，而插件对 `jit_compile=True` fail-fast。现改为与 NumPy/CuPy 后端一致：忽略该参数，返回原函数。Jittor 没有函数级 compile，`jit` 本来就总是 eager。
- 绕过上一层后，TC 的 `ps2coo_core` 计算 `num_to_tensor(-1j) ** num_to_tensor(ny)`，而核心没有复数 `pow` kernel（core-gaps §3.10）。这是 Var 运算符，不经过 backend，插件无法拦截。`enable()` 现在把 `src/jittor_tensorcircuit/_quantum.py` 的 `pauli_string_to_coo` 注册为 TC 的 `quantum.PauliString2COO_jit["jittor"]`。TC 只在后端没有条目时才创建 jitted `ps2coo_core`。新函数在 host 上用整数位运算算出索引和符号，Y 的相位用 `(-1j)**k` 查表，结果精确。TC 在这条路径上会立刻 `backend.numpy()` 结果，所以不损失设备驻留或可微性。TC 的 `num_to_tensor` 把 Pauli 编码转成复数默认 dtype，函数先取实部，避免 `ComplexWarning`。直接调用 `tc.quantum.PauliString2COO` 仍会遇到核心缺口（core-gaps §5）。

**复数 `power`**：原实现是 `a**b`，在复数上同样失败（核心只把 `**2` 改写成 `sqr`，`**3` 及以上都会报错）。现在：实数操作数仍走原生 kernel；复数底配 Python 整数指数时用二进制幂（精确，保留高阶 AD，负指数用复数除法）；其余复数情形用主分支 `exp(b·log a)`。零底按 `torch.pow` 处理：`0**0 = 1`，`Re(b) > 0` 时为 0，否则非有限。类型提升与 PyTorch 一致（complex64 与 float64 得 complex128）。PyTorchBackend 本身没有实现 `power`，所以这是扩展，不是对齐项；能力矩阵中 CPU/CUDA complex64 改为 verified-pass。

**CPU“15 比特性能断崖”的结论**：按 tensordot 调用逐个计时，15 比特时 CNOT `(2,2,2,2)` 与 13 维态的一次收缩耗时 456 ms，14 比特时只要 0.25 ms。纯 Jittor 复现（core-gaps §3.11）表明：输出达到 2^15 个元素后，每次调用都有约 0.5 s 的固定开销，float32 同样如此；没有新的 JIT 文件；设置 `OMP_NUM_THREADS ≤ 32` 后降到 0.4 ms。测量时机器为 128 核、load average 约 150，原因应是 OpenMP 默认启动全部核心数的线程导致超订。§3.16 和 2026-10-13 早先评估中的 CPU 耗时都是在这种负载、默认线程数下测得的，不代表正常性能。`OMP_NUM_THREADS=8` 时：16 比特 TFIM 能量 0.09 s、value_and_grad 0.13 s，NumPy 后端 0.07 s；20 比特能量 0.82 s，NumPy 0.72 s；batch 256 的 native `vvag` warm 0.14 s。插件不修改进程级线程设置，README 增加了说明。

**其他**：`tile` 的 `rep` 标注改为 `Union[Tensor, Sequence[int]]`，并通过 `self.numpy` 转换，消除 §3.16 中提到的那个早已存在的 mypy 错误。`mypy` 与 `black --check` 均通过。

**测试**：新增 `tests/test_pauli_power.py`（16 个用例）。Pauli 和与独立的 Kronecker 积参考比较，覆盖 Y 个数模 4 的所有情形；Heisenberg 模板与稀疏期望值的梯度与有限差分比较；复数 `power` 的值、广播、类型提升、整数指数和零底与 NumPy 比较；底数和指数的梯度与有限差分比较。`test_plugin.py` 的 `jit_compile=True` 断言改为返回原函数。全量：CPU **534 passed、1 failed、175 skipped**；CUDA **537 passed、1 failed、170 skipped、2 xfailed**。失败仍只有需要同级 TC 源码的能力矩阵检查。用户工作流探针在 CPU 上 15/15 通过；之前失败的一项正是 `PauliStringSum2Dense`。

### 3.18 conda 版 PyTorch 参考环境与差分复验

2026-10-15：工作区没有 uv，新增 `scripts/setup_torch_conda.sh`，从 `tools/torch-reference/uv.lock` 读取版本约束，建立 conda 环境 `torch_tensorcircuit`：Python 3.11.13、`torch==2.5.1+cpu`、NumPy 1.26.4、SciPy 1.17.1、NetworkX 3.6.1、SymPy 1.13.1、TensorNetwork-NG 0.5.1，以及同级 `tensorcircuit-ng` 的 editable 安装（`bc71d663`，版本 1.10.0）。脚本生成的约束与锁文件中 registry 包的版本逐一一致。

**隔离**：该环境中无法导入 `jittor`/`jittor_tensorcircuit`，Jittor venv 中无法导入 `torch`；环境内不含 CuPy 和 NVIDIA 运行库，`torch.cuda.is_available()` 为 False。差分仍按 §4.1 在独立子进程中运行，通过 `JTTC_TORCH_PYTHON` 指定解释器。

**冒烟**：4 比特线路的值与 NumPy 后端一致；PyTorch 后端的 `value_and_grad` 与有限差分相差 4.5e-10；`PyTorchBackend.softmax` 正常（PyPI 1.8.0 中有缺陷）。

**差分**：在 `659e6a47`（CPU、`OMP_NUM_THREADS=16`）上运行 `-m reference`：**169 passed**，没有失败或跳过，用时 11 分钟。唯一的 warning 是参考端 NumPy 对空切片求 std 的 `RuntimeWarning`。

**版本不一致**：参考端是 TensorCircuit-NG 1.10.0 源码，而本轮 Jittor 侧的 venv 装的是 PyPI 1.8.0，插件依赖也声明为 `tensorcircuit-ng>=1.8,<1.9`。差分测试主要比较后端原语和固定线路，这次两边一致；但要做严格的同源对比，需要决定插件支持的 TC 版本范围，并让 Jittor 侧也使用同一份源码。

### 3.19 TC 1.10 兼容、性能环境与官方基准对比

2026-10-15，全部在 Slurm 计算节点上运行。

**环境**（全部放在 NFS 上的稳定位置）：
- 上游 `659e6a47` 检出到 `jittor-lab/_state/src/jittor-659e6a47`，构建出的 wheel 放在同目录的 `dist/`。
- conda 环境 `jittor_tensorcircuit`：jittor 2.0.0 wheel、TC 1.10 源码（editable）、本插件（editable），其他版本与 uv.lock 一致，另有 cupy-cuda12x 13.6.0。
- conda 环境 `torch_tensorcircuit_perf`：由 `scripts/setup_torch_conda.sh` 新增的 `JTTC_TORCH_VARIANT=cu121` 建立，即 torch 2.5.1+cu121 加 py-cpuinfo。
- 隔离检查：在计算节点上，两个环境都导入不了对方的框架。
- 访问方式：没有作业时 ssh 到计算节点会被拒绝；`srun --jobid` 可以在已分配的节点上执行命令。

**TC 1.10 兼容验证**（作业 26893/26894，qh04，`jittor-lab/slurm/jttc_tests.sbatch`）：
- CPU 534 passed；CUDA 535 passed、2 xfailed（CuPy 负 stride、CUDA SGD）；PyTorch 差分 169 passed。
- CUDA 多出 2 个 skipped，原因是作业只分配了 1 块 GPU，跳过了双卡用例。
- 唯一的失败是能力矩阵 `check`：同级的 TC 源码已是 1.10，旧矩阵因此过期。用 TC 1.10 重新生成后，合同方法数为 182，PyTorch 对齐缺口为 1（`fft`，P2）；新增的 `special_ive` 在两个后端都缺失；PyTorch 侧的 `sqrtmh` 变为专门实现。重新生成后测试通过。
- 依赖范围随之改为 `tensorcircuit-ng>=1.8,<1.11`。

**性能对比**：以官方 `benchmarks/scripts_v2` 为主体，`benchmarks/run_official.py` 只处理以下 4 处：启用 Jittor、设备同步、GPU 放置断言、固定 `-jit_compile 0`。参数网格见 `benchmarks/grid.py`，汇总由 `benchmarks/compare.py` 生成。结果与方法写在 `performance-comparison.md`（`RUN_ID=official-20261015b`，作业 26931–26940）。

过程中的发现：
- **官方 CLI 的计时**：只把第一次调用记为构造时间。而 Jittor 第二次调用通常仍比稳态慢（空闲节点上约 2.5 倍，期间没有产生新的 JIT 文件），带噪声的线路逐次波动约 2 倍，共享节点上尖峰更大，所以官方平均值会高估 Jittor 的稳态时间（本次数据中最多约 14 倍，出现在共享的 GPU 节点上）。最初在登录节点上看到的“第二次调用约 1 s”“噪声线路 9–24 s 尖峰”，在空闲节点上都没有复现。启动器因此逐次记录每次调用的耗时，报告同时列出官方迭代时间和稳态中位数。第一批作业（`official-20261015`）没有逐次记录，已取消重跑。
- **官方 CLI 不支持 complex128**：`dtype.replace("complex", "float")` 得到 longdouble，两个后端都无法转换。
- **PyTorch 后端的限制**：GPU 上的 `sample` 因随机数生成器在 CPU 上而报错；MPSCircuit 求梯度时，`svd_backward` 认为复数 SVD 的损失依赖相位而拒绝计算。这两个场景只有 Jittor 能完成。
- **两个核心性能缺口**（core-gaps §3.12、§3.13）：GPU 复数矩阵乘法不走 cuBLAS（complex64 2048³ 慢 43 倍）；CPU 矩阵乘法没有 BLAS（float32 2048³ 慢 421 倍）。这解释了 2D 格点、MPS 和 CPU `state()` 的大幅落后。
- **集群限制**：每块 GPU 最多配 120 GiB 内存，用户给的 128G 模板会被拒绝；qh04 只在 `s1` 分区。

### 3.20 本地 Jittor `7512faf8b` 复测（复数矩阵乘法修复）

2026-10-16：本地 `/home/flowey/Code/jittor` 的 `refactor-2.0@7512faf8b` 工作区干净。用 `git archive` 导出快照到 `jittor-lab/_state/src/jittor-local-7512faf8b`，构建 wheel（`dist-7512faf8b/`），装入新的 conda 环境 `jittor_tensorcircuit_7512`；原环境保留用于对照。与 `659e6a47` 的源码差异只有 3 个提交：`2bf7002e0`（SGD/`jt.Function`/`fmod`）、`d0c7ed163`（CUDA 复数 cuBLAS）、`7512faf8b`（CPU 复数 CBLAS）。

**脚本参数化**：
- `benchmarks/grid.py` 增加 `JTTC_JITTOR_PYTHON`、`JTTC_TORCH_PERF_PYTHON`、`JTTC_JITTOR_HOME_ROOT`，并在 Jittor 因重建 `jit_utils` 而要求重跑时自动重试一次；
- `jittor-lab/slurm/jttc_tests.sbatch` 同样支持 `JTTC_JITTOR_PYTHON` 和 `JTTC_JITTOR_HOME_ROOT`；
- `benchmarks/compare.py` 增加 `--baseline`，用于比较两个 Jittor 版本。

**插件测试**（作业 28471/28472）：CPU 534 passed，CUDA 535 passed、2 xfailed，PyTorch 差分 169 passed。唯一的失败是能力矩阵 `check`，原因是 JSON 中写死了 tensornetwork 的绝对路径。`tools/backend_capabilities.py` 已改为把 site-packages 中的源码记为 `site-packages/...`；重新生成后，两个环境下的 `check` 都能通过。

**正确性复验**：`jittor-correctness-report.md` 的 4 个复现在新版本的 CPU 和 CUDA 上都已正确。但插件的 CUDA SGD 恢复测试仍以相同的数值失败；用相同参数写的纯 Jittor 复现、以及 `clone()` 别名测试都通过了，原因待查。该 strict xfail 暂时保留。

**性能**（`RUN_ID=official-7512-20261016`，作业 28479–28488，PyTorch 一起重跑）：
- **2D 格点 n = 20**：CPU 上从慢 80 倍、带梯度超时，变为 1.11 / 1.00；GPU 上从慢 15 / 30 倍，变为 0.87 / 1.03；
- **CPU 1D `state()` n = 22**：从 9.47 变为 1.50；
- **其余维度**：J/P 与基线一致。

详见 `performance-comparison.md` 的复测一节。修复后仍然存在的差距：
- MPS 约 2 倍：主要来自逐算子开销、GPU 上 QR/SVD 经 CuPy 往返，以及插件 `_qr_matrix` 的 `.item()` 同步（GPU 上约占 17%）；
- CPU float32 矩阵乘法（没有 oneDNN）；
- 2D 求梯度的 GPU 峰值显存，从 12.7 GiB 升到 16.5 GiB。

**这次运行的问题**：
- 每个维度第一轮的第一次 Jittor 运行，因复制缓存后重建 `jit_utils` 而丢失（共 9 次），只剩第二轮的数据；
- GPU 作业所在的 qh07/qh15 与其他用户共享，绝对时间比基线所在的 qh17 慢 15–20%（两个后端都是），所以改进以同一运行内的 J/P 为准；
- qh06 在此期间进入 drain 状态。

### 3.21 CUDA SGD 恢复测试失败的根因：`Var.clone()` 共享存储

2026-10-19。

**排查**：在 `7512faf8b` 的 CUDA 上，用与插件测试相同的流程写了一个可调开关的脚本，逐项排除：

| 变体 | 结果 |
| --- | --- |
| 快照改用 `jt.copy` | 正确 |
| 在源 optimizer 继续 step 之前就创建恢复的 optimizer | 正确 |
| `fused=False` | 正确 |
| 去掉 0 维参数 | 仍然错误 |
| 绕过插件适配器，直接用 `step(loss)` | 仍然错误 |

所以插件适配器没有问题。进一步在完整流程中用 NumPy 参考值逐点检查，发现：`clone()` 快照用 `numpy()` 读到的是旧值，但 `load_state_dict` 内部的 `jt.copy(x.contiguous())` 拷到的却是源缓冲区被原地更新之后的值。

**根因**：`CloneOp` 用 `share_with` 实现，`clone()` 的结果与源共享存储；`jt.fused_sgd` 通过裸指针原地写入。新旧两个核心都有这个问题，只出现在 CUDA 上，fused Adam 不受影响。

最初几个“不物化”的别名检测没有复现，原因是比较的两侧都是惰性的，都在源更新之后才执行，读到的是同一个错误值。

**核心修复**（`refactor-2.0`，提交 `1a2366b4a`，按用户的选择：`clone()` 改为真拷贝）：
- `jt.clone`/`Var.clone` 改为拷贝（`python/jittor/ops/tensor_protocol.py`）：连续存储时用 `copy` op，带步长的视图用 `contiguous`；
- C++ 的 `CloneOp` 仍是视图，`detach`/`start_grad`/梯度计算不受影响；
- 需要别名语义的内部调用改用原生 `ops.clone`：`jt.array(var)`（`torch.as_tensor` 依赖它）、`torch.Tensor(var)`（`compat/torch/frontend.py`），以及 clamp 中只读的 NaN 值；
- 新增 `tests/ops/test_clone_storage.py`。

**插件**：`test_optimizer_factory_restores_native_state[sgd]` 的 strict xfail 改为按能力判断（`clone()` 仍共享存储且运行在 CUDA 上时才标记），原因指向正确性报告第 5 项。

**验证中的一个陷阱**：Torch 兼容层的 shim 运行时目录名由启动目录决定，从同一目录启动的“修复前”和“修复后”作业会共用一个运行时，导致修复后的测试加载修复前的兼容层代码，出现假失败。之后的作业都为每一方单独设置 `JITTOR_TORCH_CACHE_ROOT`，并从各自的源码目录启动。

**核心侧验证**（修复前为 `7512faf8b` 的 `git clone --local` 检出，修复后为工作区，两者都在 Slurm 上运行）：

| 测试 | 修复前 | 修复后 |
| --- | --- | --- |
| 与 clone 相关的 13 个测试文件 + 新测试，CPU | 129 passed，另有 4 个预期内的失败 | 129 passed，0 失败 |
| 同上，CUDA | 151 passed，5 failed（新测试 3 个和仓库外运行的 structure 检查 2 个） | 152 passed，0 失败 |
| `run_test_suite.py --tier core`，CPU | — | 322 passed（native 98、torch 224） |
| `run_test_suite.py --tier core`，CUDA | — | 353 passed（native 128、torch 225） |
| `run_test_suite.py --tier smoke`，CPU | 22 failed、1 error | 19 failed、1 error，**没有新增失败** |

- **smoke 的共有失败**（20 项）：diffusers/HF/peft 等需要外部模型的测试，导入环计数 165 > 164（HEAD 本身就是 165），以及作业脚本导出旧环境变量名所影响的几项检查。只在修复前出现的 3 项，是一个带随机性的 setitem 用例和 2 项与运行路径有关的 structure 检查。
- **CUDA 的 smoke**：两次都在 4 小时时限内未能跑完原生会话，已取消，所以 CUDA 的回归只由上面的文件级测试和 core 层级覆盖。
- **修改过程中修正的两处**：`torch.Tensor(var)` 和 `jt.array(var)` 需要别名，改用原生 `ops.clone`（否则 compat 的 `test_independent_frontend` 失败）；`misc` 公开名字的结构测试加入了 `clone`。

**插件侧验证**（`1a2366b4a` 的 wheel，conda 环境 `jittor_tensorcircuit_1a23`，作业 106058/106059）：
- CPU **535 passed**、0 失败；能力矩阵检查也通过了；
- PyTorch 差分 **169 passed**；
- CUDA **537 passed**、1 xfailed（只剩 CuPy 负 stride）。SGD 恢复测试已经真正通过。
- 在 `7512faf8b` 上，同一个测试仍按能力判断标记为 XFAIL。

### 3.22 去掉 QR 的主机同步、vmap 默认走原生 batching

2026-10-25。性能数据见 [`performance-comparison.md`](performance-comparison.md) 的 2026-10-25 复测。

**QR**：`_qr_matrix` 原来在每次带梯度的 QR 后用 `.item()` 检查 R 的对角线是否秩亏，只有秩亏时才走正则化反向，以便良态输入保留原生的高阶导。Jittor 的 Var 默认跟踪梯度，所以只做前向计算时也会同步（MPSCircuit n = 40、χ = 64 每次调用 534 次）。
- 直接改成"一律 `_RegularizedQR`"不行：它在 `execute` 里调用 QR，保存的 `q, r` 与输入断开，即使在修好 §3.1 的核心上，Hessian-vector product 与有限差分也相差约 100%。
- 现在的做法：在 `jt.Function` 外面算原生 QR，`q, r` 以关键字参数传入新的 `_RegularizedQRBackward`（关键字参数不被 tape），前向返回它们的 detach 副本，反向用它们计算正则化梯度。一阶反向因此不经过原生 QR 反向（秩亏时它会因奇异 solve 报错），二阶导则沿 `q(a)`、`r(a)` 的原生图走。良态输入上与原生 QR 的一阶导相差 < 5e-15，HVP 与有限差分相差 ~1e-9（float64），与原生 QR 相同。
- 新旧核心的版本号都是 `2.0.0`，所以 `enable()` 时用 core-gaps §3.1 的 Cube 例子探测一次 `jt.Function` 的二阶导：`1a2366b4a` 为是，走新路径；上游 `659e6a47` 为否，保留原来的检测和同步。
- 行为变化：在新核心上，秩亏点的二阶导会报错，不再是静默的 0。

**vmap**：`vmap`/`vvag` 的 `native` 默认值从 `False` 改为 `None`：先尝试核心 batching；失败时回退为 pytree-aware 循环，并在之后一直用循环。`native=True` 仍是严格模式（不回退），`native=False` 强制循环。
- 回退的前提是核心对不支持的情形抛错，而不是静默算错。在 `1a2366b4a` 上逐一确认过：`.item()`、`.numpy()`、`np.asarray`、`bool()`/`int()`、`cond` 都会抛错；stateful random 在插件中提前拒绝，且不推进随机状态。
- 官方基准中的 vmap 线路（1D、期望值，可选求梯度）在 native 与循环两种模式下，数值与梯度完全相同（b256、n = 14 时最大差为 0）。
- 代价：回退前的那次尝试已经执行过一次函数，函数外的副作用会多发生一次。`vvag` 的映射函数改为在包装时创建一次，使"回退后一直用循环"对多次调用都有效。

**测试**：
- `test_native_is_opt_in_and_default_keeps_loop` 改写为 `test_default_batches_natively_and_false_keeps_loop`；
- 新增 `test_default_falls_back_to_loop_once_and_remembers`（`.item()` 回退一次、之后只用循环、`vvag` 的值与梯度）、`test_default_falls_back_for_stateful_random_without_extra_draw`；
- 新增 `test_tracked_qr_has_no_rank_check_sync_when_function_ad_is_higher_order`（旧核心上跳过）。

**验证**（Slurm，qh04）：

| 环境 | CPU | CUDA |
| --- | --- | --- |
| `jittor_tensorcircuit_1a23`（`1a2366b4a`） | 707 passed、6 skipped | 709 passed、3 skipped、1 xfailed |
| `jittor_tensorcircuit`（上游 `659e6a47`） | 706 passed、7 skipped | 未跑 |

两者都包含 PyTorch 差分（`JTTC_TORCH_PYTHON` 指向 conda 的 `torch_tensorcircuit`），其中有 QR/RQ 的 HVP 与秩亏 QR 梯度对照。mypy 与能力矩阵检查通过（vmap/VVAG 的说明已更新并重新生成）；本机没有 black，只检查了行宽。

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

§3.14、§3.15 复验后，原清单中的 SGD 首次动量、原生 RNG checkpoint、native vmap 共享 target/solve、浮点除法边界、复数 inv/QR 高阶 AD、张量维度上限、设备内 coalesce、分配器上限、`Var` 的 `__complex__`/`__matmul__` 回退与 transpose 重编译均已关闭。当前按 core-gaps §2 推进：`jt.Function` 高阶导、整数零除数，以及持久设备放置、sparse 批处理、DLPack 剩余合同、SGD 未参与参数和函数级 compile。

§3.13 起，涉及跨层状态、存储体系或 checkpoint 迁移的较大核心修改交由上游；本地仅保留独立可验收的小修复及明确拒绝保护。等待期间继续推进插件差分、完整 profile 回归和已有 fallback 的语义验收，不把未验证接口都归类为核心阻塞。

native `vmap` 和 device RNG 保留显式入口；默认 loop、NumPy RNG 和设备扫描 fallback 不因源码出现新实现就机械删除。复数 linalg 高阶 AD、稀疏 coalesce/批处理、互操作 stream/lifetime 继续按 workload 扩围。`vcompiler` 在新分支已退役且没有直接替代，后续工作是明确函数级 compile 合同，而不是继续接入旧入口。活动问题只在 `jittor-core-gaps.md` 中维护。

### 阶段 C：替换性能 fallback

在语义差分稳定后，逐步替换 Python loop、NumPy round-trip 和 dense fallback：

- native vmap/VVAG
- 原生或编译式 matrix exponential、Lanczos/LOBPCG
- prefix scan 等组合式 fallback 的原生替换（高维 lexsort 已移除 host round-trip）
- 更完整 sparse kernel
- 函数级 compile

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
- capability matrix 当前的 `pytorch_parity_gaps = 1`：唯一的缺口是 TC 1.10 新增的 `fft`。即使缺口为 0，也只代表同名实现路径齐备，大量 partial/unverified 语义仍未完成。
