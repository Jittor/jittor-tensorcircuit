# Jittor TensorCircuit 后端开发规划

状态：按 TensorCircuit PyTorchBackend 对标

更新日期：2026-09-06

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

- Jittor：`514flowey/jittor`，分支 `xiazhuo/scalar-array-jit-key`，提交 [`aecc9eed`](https://github.com/514flowey/jittor/commit/aecc9eed)；包含 `master@487baf2f`、cast batching 和 scalar ArrayOp JIT key 修复
- TensorCircuit-NG：工作区本地源码，版本 `1.8.0`
- TensorNetwork-NG：`0.5.1`
- PyTorch 参考环境：`2.5.1+cpu`
- Python：`3.11.13`

Jittor 的包版本仍显示为 `1.3.11.1a1`，不能只根据版本号判断是否使用了正确源码。开发环境必须 editable 安装本地 Jittor、TensorCircuit-NG 和插件。

### 2.2 代码所在层级

本项目实现的是 backend adapter，不重新实现 `Circuit`、`DMCircuit`、`MPSCircuit` 等线路类。

TensorCircuit 的线路、gate、expectation 和 contraction 逻辑继续使用原实现；它们通过统一 backend API 创建张量、执行线性代数和自动微分。Jittor 插件负责把这些 backend API 映射到 Jittor。

TensorNetwork-NG 是直接依赖。插件需要同时注册 TensorCircuit 和 TensorNetwork 两套 backend factory，并实现 TensorNetwork `AbstractBackend` 与 TensorCircuit `ExtendedBackend` 中 PyTorchBackend 实际使用的合同。当前没有修改 TensorNetwork-NG 的必要；只有发现其公共合同本身存在框架无关错误时才考虑 fork。

## 3. 当前状态

自动生成的 capability matrix 合并两层抽象、公开 alias 和 PyTorchBackend 额外公开 API 后包含 180 个能力。当前源码解析结果为：

- Jittor concrete path：145
- 上游 generic fallback：29
- abstract stub/missing：6
- PyTorch parity stub gap：0

六个 abstract stub 正是第 1 节暂缓的接口。PyTorchBackend 在抽象合同外提供的 `optimizer` adapter 已在插件实现基础 pytree/Adam 路径，因此同名实现缺口重新归零。

这不代表 parity 已完成。当前 CPU complex64 profile 中有 55 项标记为 targeted verified-pass；其余接口仍有 74 项 unverified、29 项 partial、16 项 functional fallback 和 6 项 missing。后续工作重点从“补同名方法”转为“验证和收紧可观察语义”。

当前成熟度定位为 experimental alpha：常见 eager Circuit/VQE 路径已经可用于开发验证，但尚不能宣称覆盖任意 TensorCircuit 模型或具备 PyTorch 原生性能。发布 beta 前至少要让主要线路工作流、核心一阶 AD、CPU/CUDA device residency 和常用 linalg/sparse 路径形成稳定回归集合。

本项目 beta 的验收范围固定为“基础、普遍的电路构建和运行”：

- CPU/CUDA eager、complex64 为必须 profile；complex128 是增强 profile。
- `Circuit` 的常用固定门、参数化单比特门、常用双比特门、state、expectation 和一阶参数梯度通过。
- `Circuit` 的基础 `measure`、实现概率、完整状态/张量网络两种 `sample` 路径、常用 sample format 和固定生成器可复现性通过。
- `DMCircuit` 的基础 density-matrix 输入、常见 Kraus/noise channel 和一阶噪声参数梯度通过。
- `DMCircuit` 的混态 `measure` 结果/实现概率，以及完整状态/张量网络两种 `sample` 路径通过。
- `MPSCircuit` 的无截断基础线路、梯度、`measure` 和 `sample` 通过；最大 bond-rank 与绝对/相对误差截断满足 SVD 数学 oracle、state/expectation 自洽和稳定 rank 区间梯度。当前 CPU 已满足基础测量验收，CUDA 测量仍被 Jittor lazy tensor-index 原生崩溃阻塞。
- `U1Circuit` 的初始化、常用守恒门、to-dense、expectation、一阶参数梯度、`measure` 和保持粒子数的 `sample` 通过。
- 不在 beta 支持范围的路径必须明确 fail-fast，不能 silent zero、silent cast 或 silent device no-op。

beta 不要求 PyTorchBackend 自身未实现的六个接口，也不要求 native `vmap`、函数级 compile 和所有 fallback 的性能等价。

### 3.1 已建立的能力

- TensorCircuit/TensorNetwork 双注册和 `tc.set_backend("jittor")`。
- 基础线路、expectation、state、`value_and_grad`。
- dense Circuit、带 SVD 的 MPSCircuit、DMCircuit Kraus 流程和 U1Circuit 的跨进程 PyTorch 工作流差分。
- 常用固定门/参数化门组合、DMCircuit 噪声参数梯度和 U1Circuit `iswap` 梯度的 PyTorch 差分。
- Circuit/DMCircuit/MPSCircuit/U1Circuit 的基础 `measure`、实现概率和 `sample` 工作流回归；覆盖显式 `status`、两种 Circuit 采样路径、常用格式、固定 seed 可复现性、Bell correlation 与 U1 粒子数守恒。当前 CPU 四类工作流均通过；CUDA 的 Circuit、DMCircuit 和 U1Circuit 通过，MPSCircuit 用例因可复现的 `GetitemOp::jit_prepare` 原生崩溃跳过。
- 任意秩 TensorNetwork outer product、complex SVD 最大 rank 与绝对/相对误差截断 oracle，以及截断 MPS 的 state/expectation 和稳定 rank 梯度测试。
- pytree/multi-argnum 求导、`has_aux` 返回结构和基础 Jittor optimizer adapter。求导按参数位置隔离重复叶子、闭包引用和相关输入，保留普通输入的嵌套梯度连接；覆盖 OrderedDict/defaultdict/namedtuple、空容器、未使用及 stopped 叶子、负 argnums 与非法实标量输出。VVAG 同样隔离别名并按 batch 汇总共享参数梯度。
- NumPy 数组及标量转换保留原 dtype，显式 dtype 在创建 Var 时生效，避免先降为 float32/int32 再 cast 导致的不可恢复精度损失。
- 随机接口的生成器状态恢复、独立推进、implicit 重置、seed=0、scalar/empty shape、实数/复数分布与隔离 PyTorch 差分；`randc` 支持未归一化非负权重、多维候选，并保留候选 dtype 和梯度。
- 真实 0-D Var 和长度一向量区分。
- complex64、complex128 基础张量、线路前向和一阶梯度。
- 实数及复数 JVP、VJP，实数 jacfwd 和 Hessian 基础路径。
- 常用数组、排序、激活、编码、索引、scatter 和基础线性代数接口。
- complex64 QR/RQ 的矩形前向、backward 及相位规范化；当前核心的 CPU/CUDA complex128 非退化 tall/wide/batched QR/RQ 也已通过逐元素有限差分复查，完整高精度 profile 仍待扩展。
- rank-2 COO/CSR、duplicate accumulation、sparse-dense matmul。
- CPU/CUDA DLPack 连续张量 round-trip。
- per-tensor CPU/GPU migration 和物理 device id。
- CPU-only PyTorch 差分环境及 JSON/NPZ 跨进程协议。
- 自动生成并检查漂移的 capability matrix。

### 3.2 当前 functional fallback

以下路径功能正确或已有基本测试，但尚不等价于 PyTorch 的原生实现：

| 能力 | 当前实现 | 主要差距 |
| --- | --- | --- |
| `vmap` | pytree-aware Python loop | Jittor 原生核心集合已能组合 JVP/VJP，但尚未覆盖所有 TensorCircuit 算子 |
| `vectorized_value_and_grad` | 对 batched value 求和后一次反向 | 数值语义已覆盖，仍依赖循环式 vmap |
| `jit` | 默认返回原函数 | 与 PyTorch 默认 eager 行为兼容；`jit_compile=True` fail-fast |
| `expm` | eager scaling-and-squaring/Taylor | 非原生优化实现 |
| `lobpcg_standard` | dense `eigh` fallback | 不具备迭代稀疏复杂度 |
| `eigsh_lanczos` | Python eager Lanczos | 非编译变换 |
| `cumsum` | 设备内可微 doubling scan | O(log N) 轮，绕过原生 CUDA float64 多行 kernel 资源超限和 CPU numpy_code 高阶 AD 限制 |
| stateful/implicit random | NumPy Generator 采样；choice 索引原候选 Var | eager 状态与分布已验证，仍有 host 生成/传输，不能宣称原生设备 RNG 或 compile/vmap random 合同 |

### 3.3 语义边界与待验证项

- `grad/value_and_grad` 的 complex64 eager 合同已通过定向验证。pytree 沿用 generic 语义：None 是空节点、普通 dict 按排序 key 遍历，不复制 PyTorch 的 None 叶子语义；`has_aux` 继续兼容既有多个辅助输出，并保留 `grad` 的 `result[1:]` 结构。单样本非实标量输出必须显式归约，否则 fail-fast。
- `convert_to_tensor`：Python scalar/list 的默认 dtype、大整数、复数、空容器及 NumPy scalar/list 已有差分；负 stride 数组单独按 NumPy 检查值，不宣称与 PyTorch 的布局接受/异常合同一致。更广泛混合容器和布局边界仍为 partial。
- `sum/mean/std`：归约轴、0-D、空维度和 real/complex64 前向及梯度已有定向测试；整数 sum 提升为 int64，mean/std 拒绝整数。std 使用 FP64 实/虚分量的缩放和平移实现总体标准差，覆盖 float32/complex64 极端幅值和小 spread；输出保留原实 dtype，但有 FP64 运算成本，不宣称 float64 任意极端输入已稳定，保持 partial。
- `optimizer`：SGD/Adam 多步 quadratic 与量子线路训练、稳定参数身份、状态恢复及失败调用不污染状态已有定向测试。原生 SGD 非零 dampening 既会错误缩小首次 momentum buffer，也会在 momentum=0 时生效，已列入 core-gaps；复数参数、其他 optimizer/scheduler、跨设备或跨框架 checkpoint 未验证，保持 partial。
- 高精度多目标梯度：已定位并修复 Jittor scalar ArrayOp 的 JIT key 缺少 dtype 问题，移除 float64/complex128 alias 差分的严格 xfail。该路径需要修复后的 Jittor fork，根因、复现与验收见 §3.4；不据此宣称完整 complex128 parity。
- `vjp`：数值和 complex64 基础路径通过；当前保留计算图以支持抽象层 Hessian，而 PyTorchBackend 默认 detach 且其继承 Hessian 在 `vmap` 组合中报错，需由 TensorCircuit 明确统一合同。
- `jacfwd`、Hessian：实数基础路径通过；复杂 pytree 与复数差分不足。
- QR/RQ：CPU 的 real/complex64/128 与 CUDA complex64 矩形前向/backward 可用；2026-09-06 当前核心的 CUDA complex128 tall/wide/batched 复查也通过，已撤下旧的错误条目，但不据此宣称退化矩阵或完整高精度 parity。
- SVD：按最大 rank、绝对/相对 truncation error 以及两者组合的截断合同均通过 CPU/CUDA complex64 oracle；MPSCircuit 的误差截断 state 和稳定 rank 区间梯度也已验证。动态保留 rank 需要同步一个标量，尚不属于函数级 compile 路径。TensorNetwork-NG 0.5.1 PyTorch 路径对 complex `torch.svd` 返回的 `V` 只转置而未共轭，不能作为 complex MPS 截断真值，Jittor 不对齐该已确认缺陷。
- `eigh/eigvalsh`：complex eigenvalue dtype 已在插件边界归一化为 PyTorch 的实 dtype；batched complex eigenvalue 和相位不变 eigenvector loss 的 backward 已通过 CPU/CUDA PyTorch 差分。Jittor core 返回下三角折叠梯度，插件先投影到 Hermitian 子空间，使合法 Hermitian 输入的梯度对齐 PyTorch 的完整 Hermitian 语义。
- `solve`：real/complex 已走原生实现；complex64 的向量 RHS 和 batched matrix RHS 已通过 CPU/CUDA 隔离进程 PyTorch 前向及两路梯度差分。complex128 batched matrix RHS 和退化矩阵异常属于增强 profile 后续验证。
- complex inverse trigonometric/hyperbolic：实数路径可用；复数 branch cut 与梯度尚未对齐 PyTorch。
- DLPack：连续 CPU/CUDA、classic/versioned capsule、copy、device id 和 ownership 已具备核心测试；非连续 tensor 被明确拒绝，外部 stream 仍采用保守同步。
- sparse：插件公开 rank-2 COO/CSR；核心 rank-3 COO 的 `to_dense` 及 values 梯度已在 CPU 验证，但 `coalesce`、CSR 和 `spmm` 仍限二维，完整格式互转尚未验证。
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

## 4. 正确性策略

### 4.1 不在同一进程加载 Jittor 与 PyTorch

Jittor 和 PyTorch 使用不同 OpenMP、CUDA 和运行时组件，同进程切换 backend 也会污染 TensorCircuit 的全局 backend singleton。正式差分必须使用三个进程：

1. PyTorch runner 在 `.venv-pytorch-ref` 中运行。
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
4. random、cond/switch、device 和 DLPack 的进程/设备边界。
5. sparse COO/CSR 的 duplicate、zero-nnz、non-square、gradient 和 CUDA parity。
6. TensorCircuit 官方 backend tests 中 PyTorch 参数化用例的 Jittor 等价接入。

阶段出口：PyTorchBackend 已支持且 TensorCircuit 实际调用的常用接口，在声明 profile 内均有 targeted test；没有 silent cast、silent device no-op 或意外 host fallback。

### 阶段 B：解除 Jittor 核心阻塞

当前首要核心阻塞是 CUDA MPSCircuit 的基础 measure/sample 在物化 outcome 时，`GetitemOp::jit_prepare` 以空输入状态崩溃，且无法由插件安全 fail-fast。哪一次图优化或生命周期转换使输入失效尚未完成因果定位；不能再归因为构造时未登记 tensor slice。该问题需要在 Jittor 核心继续追踪并修复。

native `vmap` 与 `gradfunctional.jvp/vjp` 的基础组合已有验证，后续按实际 TensorCircuit workload 补齐 batching rule；GPU `vcompiler` 图缓存也已有可用基础，插件接入和真实线路支持需单独验证。当前新增核心正确性问题是 SGD dampening 与 CUDA float64 多行 cumsum，后者已在插件提供可微 fallback；CPU/CUDA JIT 编译还必须避开共享配置竞争。独立 device RNG、完整 sparse、CPU compile 可移植性与 DLPack stride/stream 可继续并行规划。具体证据与验收条件见 `jittor-core-gaps.md`。

### 阶段 C：替换性能 fallback

在语义差分稳定后，逐步替换 Python loop、NumPy round-trip 和 dense fallback：

- native vmap/VVAG
- 原生或编译式 matrix exponential、Lanczos/LOBPCG
- prefix scan 等组合式 fallback 的原生替换（高维 lexsort 已移除 host round-trip）
- 更完整 sparse kernel
- 函数级 compile

阶段出口：代表性 Circuit/VQE/batched workload 与 PyTorchBackend 做性能对比，且性能优化不改变阶段 A 的结果。

## 6. 当前验收命令

```bash
source scripts/activate_cpu.sh
python -m pytest -q --jittor-device=cpu
python example.py
python tools/backend_capabilities.py check
black --check src tests example.py tools
mypy src/jittor_tensorcircuit

source scripts/activate_gpu_jtcuda.sh
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_plugin.py tests/test_native_ops.py tests/test_measure_sample.py --jittor-device=cuda

source scripts/activate_cpu.sh
python -m pytest -q -m reference --jittor-device=cpu
```

## 7. 决策原则

- 当前只以 PyTorchBackend 已支持能力为主线，完整 ExtendedBackend 暂缓。
- 能在插件中用 Jittor 原语正确表达的功能，优先在插件实现和测试。
- 只有涉及 Var/dtype、autograd graph、batch transform、kernel、allocator、device 或 DLPack 生命周期时才修改 Jittor 核心。
- 遇到大面积核心改动时先形成最小复现、源码定位和验收测试，再反馈维护者。
- capability matrix 当前的 `pytorch_parity_gaps = 0` 只代表同名实现路径齐备；大量 partial/unverified 语义仍未完成。
