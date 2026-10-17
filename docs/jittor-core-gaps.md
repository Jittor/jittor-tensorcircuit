# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

状态：Jittor 2.0.0 基础 eager complex64 CPU/CUDA beta 功能验收已通过（限声明范围）；本文仅保留未解决的核心边界

更新日期：2026-10-17；正确性缺口的独立复现截止 2026-10-16，性能补测为 2026-10-17，未据文档更新推定上游已修复。

基线：Jittor `73bffaed`，源码 tree `e0d9446` 与上游 `Jittor/jittor` 的 `2.0-refactor@659e6a47` 完全相同，包版本 `2.0.0`；TensorCircuit-NG 固定为 `e606e50b`。转置梯度保护的插件源码为 `02c68b1`；§3.11 的新增 CUDA 对照使用当前 P3 候选，精确哈希见 [性能 §7](performance.md#7-当前-p3-候选批量线路与-cuda-扩围)，验证范围见[当前验收](development-plan.md#当前验收)。

基础 eager complex64 CPU/CUDA beta 已通过声明范围内的功能验收，当前无已确认的核心 P0。发布 wheel 与后续源码的证据分开记录，见[发布说明](releases/0.1.0b1.md)和[当前验收](development-plan.md#当前验收)。skip/xfail 不计为功能通过，不将结论扩展为全 API、完整 complex128 或所有变换组合支持。以下按 P1/P2 列出未解决的核心边界。

下文未另标日期的“本轮”指 2026-10-15 至 10-16 的固定基线验证；历史源码风险与未经本地复验的作者报告单独标注，不将其他机器或旧基线结果充作当前验收。源码路径均相对 Jittor 仓库；插件路径另行注明。

## 1. 边界与记录口径

本文只记录阻碍 JittorBackend 对齐 TensorCircuit PyTorchBackend 的未解决核心问题。已解决条目删除，证据留在回归测试、对应提交和实验归档中；当前整体范围见 `development-plan.md`，不在这里保留修复历史。

以下不算核心阻塞：插件缺少薄包装或差分测试、可由现有可微原语正确组合的算法，以及 PyTorchBackend 自身未实现的接口。只有涉及 dtype、计算图、batching rule、kernel、device、allocator 或生命周期，或插件只能通过错误降精度、不可接受的 host round-trip/densify/逐样本循环才能实现时，才升级为核心问题。

推进边界：仅在本地处理范围小、可独立验证的核心修补。涉及存储体系、跨优化器/兼容层/FSDP 状态合同或 checkpoint 迁移的较大修改，只记录复现、原因和验收条件，等待上游修复；不在插件中绕过这些合同。

性能责任边界：当前最明确的上游加速需求为 §3.11 的 complex GEMM，CPU 与 CUDA 的实测差距不同，也尚未证明它占据所有线路的主要耗时。插件已完成小型 CPU/CUDA native 批处理扩围和 AD 包装复用；更大线路、已有 capture_step 的内部 AD 整步集成、包装层 profile 等仍可独立推进，见 [性能开发的责任划分](performance.md#3-优化顺序与责任划分)。这些插件待办不列为新的 core-gap。

优先级：P0 为当前 complex64 beta 的正确性阻塞或未闭合验收前置；P1 为其他数值错误及必要能力缺口；P2 为原生性能与扩展合同。同级按 TensorCircuit 工作流影响排序。源码核对与实测证据分开记录，不将旧失败冒充为新基线运行结果。

## 2. 当前未闭合清单

| 优先级 | 问题 | 当前证据 |
| --- | --- | --- |
| P1 | CUDA GEMM 绕过 transpose 中间节点的梯度 | float32/float64 左右转置输入均返回错误零梯度；base/另一输入正确，插件保留 einsum 避免引入该回归，见 §3.12 |
| P1 | 自定义 `jt.Function` 的二阶导断开 | 本轮 CPU/CUDA Cube 一阶/二阶均为 `12/0`，应为 `12/12`；二阶返回错误零并发出警告，见 §3.1 |
| P1 | 原生复数 `pow` 缺少 kernel | 本轮 CPU/CUDA complex64/complex128 均报 unsupported dtype；插件 power 组合实现不能修复原生 `**`，见 §3.2 |
| P1 | 原生整数零除数异常合同 | 本轮 CPU int64 的 fmod/mod/floor_divide 均触发 signal 8 并由 handler 退出 1，真实 PyTorch 均抛可捕获异常；原生 CUDA 未复验，见 §3.3 |
| P1（非 CPU/CUDA 前置） | ACL fused SGD 暂停动量覆盖已有 buffer | 旧基线源码审查风险，当前仍无 ACL 真机复验，见 §3.4 |
| P2（性能优先） | complex GEMM/batched GEMM 加速路径缺失 | MKL/cuBLAS dispatch 不注册复数；CPU 64 阶候选单轮慢约 54.88 倍，CUDA 256 阶单轮慢约 2.24 倍，CUDA 4–64 阶接近参考，见 §3.11 |
| P2 | 图重放输出的外部 AD 合同 | 已有 `jt.capture_step`，但本轮 CPU capture/replay 后从外部求导为零；内部完成 value-and-grad 的控制组正确，见 §3.9 |
| P2 | DLPack 非连续导出、stream 与输入校验边界 | 已有拒绝和部分校验不等于完整布局/ownership 合同；额外风险区分源码审查与实测，见 §3.5 |
| P2 | 持久逻辑设备缺失 | host fetch 与显式 host 放置不能可靠区分；插件继续报告实际 residency，见 §3.6 |
| P2 | SGD 对未参与 loss 的参数初始化动量 | 本轮 CPU 自动求导把缺席参数补零并提前初始化，b 得 0.84 而 PyTorch 为 0.8；显式零梯度和 None 对照均对齐，见 §3.7 |
| P2 | native vmap 的 sparse/custom batching | 相应 batching rule 未实现，自定义 numpy_code 明确拒绝 |
| P2 | 通用 callback 与 legacy ComplexNumber 高阶 AD | 历史源码审查显示通用 backward 回调链没有自动注册继续求导实现，不能外推所有 native complex 算子 |
| P2 | sparse 矩阵批处理范围 | CSR、coalesce/to_csr 与 spmm 的二维矩阵限制仍存在 |

## 3. 需要继续处理的问题

### 3.1 自定义 Function、通用 callback 与 legacy 高阶 AD

优先级：自定义 `jt.Function` 二阶返回错误零并发出警告为 P1；其余通用 callback/legacy 扩展为 P2。不将它们套用于所有原生 complex 算子。

Owner：`python/jittor/_core/function.py` 与 tape/grad；另有 `src/ops/composite/{numpy_code_op,code_op}.cc` 和 `python/jittor/linalg/complex.py` 的 legacy 路径。

本轮 CPU/CUDA 独立复现：自定义 Cube 的 execute 为 `x*x*x`，grad 为 `3*self.x*self.x*g`，在 `x=2` 求一阶、二阶导均得到 `12,0`，解析值应为 `12,12`。核心会提示目标不存在可微路径，但结果仍为零；CUDA 日志确认真实设备路径。即使 backward 用可微原语实现，也不能据此认为 Function 已支持高阶。

插件秩亏 QR/RQ 正则化路径限定一阶并对高阶显式拒绝；这项安全边界不代替核心补齐 Function 的高阶计算图。良态 native QR 与既有 complex HVP 不属于本缺口。以下为历史源码审查，未扩展为完整 callback 高阶验收：

- 通用 `NumpyCodeOp::grad` 用回调构造的新 op 没有自动继续注册 backward，再次求导会明确报错。
- 通用 `CodeOp` 的 backward 创建空 grad-source 的新 op；继续求导可返回空梯度，不能笼统描述为所有 callback 都明确报错。
- legacy ComplexNumber 的部分 linalg 回调仍有该限制；自定义 backward 需要继续注册高阶规则，或改写为可微原语。

逐算子验收 gradgrad/HVP 及 JVP/VJP/vmap 组合，覆盖 dtype、batch 和真实设备；重根/零奇异值等数学不可微边界需与实现缺失分开。不能通过静默 CPU 回退或逐样本重跑掩盖变换限制。

### 3.2 原生复数 pow

优先级：P1。Owner：原生 binary pow 的 dtype 注册和 Python 运算符入口。

本轮 CPU/CUDA 中 complex64、complex128 的一般复数 `**` 均报缺少 kernel；CUDA 明确在 binary.pow 编译阶段报 `Op 'pow' is not supported for dtype(s)`。平方特例不能证明一般幂已支持。直接 `tc.quantum.PauliString2COO` 内部使用 Var 运算符，因此仍受限制；新插件通过 registry 单独支持 Pauli sum builder，但不拦截任意用户 `Var ** exponent`。

验收需覆盖整数/非整数/复数指数、广播、精度、零底和 branch cut、底数/指数梯度。插件 `power` 的组合实现与显式支持边界不等于原生 kernel 已具备该合同。尤其 Python 标量指数和张量指数在 PyTorch 零底梯度处并不等价，需分别比较。

### 3.3 原生整数零除数

优先级：P1。Owner：`src/ops/binary_op.cc` 的整数 `fmod/mod/floor_divide` 入口及对应 CPU binary JIT kernel；CUDA kernel 合同需另行复验。

本轮在 `73bffaed` 源码、独立 editable Jittor 2.0.0 环境的真实 CPU 复现：显式 int64 输入 `x=[7,9]`、`y=[0,2]`，分别调用 `jt.fmod(x,y)`、`jt.mod(x,y)`、`jt.floor_divide(x,y)` 并严格同步。三个独立子进程均出现 `Get signal 8, exit`，由核心 signal handler 以退出码 1 终止，未被 Python `RuntimeError/ZeroDivisionError` 捕获；binary JIT 栈分别指向对应整数运算。独立真实 PyTorch 2.5.1 CPU 的三条路径均抛可捕获的 `RuntimeError: ZeroDivisionError`。本轮未运行原生 CUDA 零除；候选作者的 CUDA 错误值报告仍非本轮复验证据，不从 CPU 外推。

复现脚本为 `native_boundaries_probe.py`，由 `run_native_boundaries.py` 为每个 backend/operation 启动独立进程，显式禁用 CUDA，并限制 core dump。脚本及 `native-boundaries-cpu.log`、`native-boundaries-cpu.done` 已归档到共同父目录的 `jittor-lab/_state/tensorcircuit-beta-20261015/`，原运行目录为 `/tmp/jttc-beta-20261015.zXqJFs/`。主进程退出 0 及 `NATIVE_BOUNDARIES_PROBE_COMPLETED` 只说明完成了隔离复现，不代表三个原生运算通过。

插件目前对普通整数除数同步检查零值并抛 `RuntimeError("ZeroDivisionError")`，这是安全适配及一次标量同步的代价，不代表核心已修复，也不自动覆盖 native vmap 的所有整数除法路径。本轮未修改核心；验收要求明确异常/结果合同且进程不崩溃，并分别验证 CPU/CUDA。

### 3.4 ACL fused SGD 的动量暂停/恢复

优先级：P1；ACL 数值语义问题，不是当前 CPU/CUDA beta 的前置。

Owner：`python/jittor/optim/algorithms/sgd.py`、`backends/acl/kernels/ops/fused_sgd_op.py` 与 `backends/acl/kernels/native/fused_sgd_op_acl.cc`。

基线 `316e1fe79` 的源码推导，**未在真实 ACL 设备实测**：SGD 无动量调用 fused 时传 `step=1` 并保留原初始化标记，但 ACL runner 仍将 velocity 写成当前梯度。恢复非零动量后使用了暂停期间覆盖的 buffer，不符合 PyTorch 保留既有 buffer 的语义。

最小待运行输入：`p=1, lr=0.1, dampening=0.2, weight_decay=0, nesterov=False`，依次令 `(momentum, grad)=(0.8,2),(0,3),(0.8,4)`。正确 buffer 约为 `[2,2,4.8]`、参数约为 `[0.8,0.5,0.02]`；当前 ACL 源码推导 buffer 约为 `[2,3,5.6]`、最终参数约为 `-0.06`。这些不是本机实测输出。

验收需真实 ACL fused 开/关与隔离进程真实 PyTorch 对齐，逐步检查参数及 buffer，覆盖暂停/恢复、first-touch、Nesterov 和状态恢复；CPU/CUDA 结果不能外推。由上游 ACL 维护者处理，本轮不做未验证的跨后端状态修改。

### 3.5 DLPack 的非连续导出、stream 与消费边界

优先级：P2。

Owner：`python/jittor/_core/var.py::from_dlpack`、`src/bindings/pyjt/dlpack.cc`、`src/core/` 存储布局及 foreign allocator。

- 非连续导出尚未实现：原生与插件入口均要求连续布局，非连续输入明确拒绝并提示先 `.contiguous()`，包含原生 `copy=True`。正确拒绝不等于支持 stride 导出或 strided copy；`fill_dl_tensor` 仍输出 `strides=nullptr`。
- 非连续导入是 flat-span 加设备内 gather，并在返回前同步，不能称共享原生 view。导出不使用消费者 stream，导入仅保守同步设备，尚无细粒度 stream-event 合同。
- 既有 metadata/span 校验与 ownership 清理已有历史回归，不能倒退描述为完全没有校验。候选审查另外提出 Python 整数转换异常、shape/stride/span 溢出以及 capsule 改名/构造失败的清理边界；这些尚未在本轮逐项注入非法 capsule 验证，不作为已确认的新崩溃或泄漏结论。需以当前源码和独立子进程复现决定是否追加具体缺陷。

后续存储/布局支持交上游。插件保留同步后的布局检查和 native vmap 导出拒绝，不静默复制。验收包括正/负/零 stride、offset、真实设备、`copy=False` 别名或明确拒绝、`copy=True` 独立存储、跨 stream 和多 GPU；不能由连续单设备回归外推完整互操作合同。

### 3.6 持久逻辑设备

优先级：P2。Owner：`Var` placement、host fetch、CPU/device copy。

原生仍缺少持久 logical-device 合同：host fetch 后的 CPU 驻留与显式 host 放置不能可靠区分，仅添加 Python 实例标记不能覆盖 clone、算术输出、导入与 AD 变换。该合同需上游设计，当前不承诺 PyTorch 式 sticky placement。

插件报告真实 `location()`/待执行 copy 目标，host fetch 后必须实际迁移才算驻留 GPU；这不是持久逻辑设备的替代实现。核心验收需区分逻辑归属和物理驻留，覆盖 host fetch、显式复制、多 GPU 及梯度。

### 3.7 SGD 对未参与 loss 的参数

优先级：P2。Owner：`python/jittor/optim/base.py::Optimizer.backward`、`src/core/grad.cc` 的 missing-gradient materialization，以及 `python/jittor/optim/algorithms/sgd.py::SGD.step` 的 active 参数筛选与初始化标记。

本轮与整数零除探针使用同一 `73bffaed` 独立 editable Jittor 2.0.0 CPU 环境及真实 PyTorch 2.5.1 子进程：`a=b=1`、`lr=0.1,momentum=0.8,dampening=0.2`，分别测试 `fused=False/None`。首步 loss 为 `2*a`，第二步为 `2*a+2*b` 时，Jittor 首步 `momentum_initialized=[True,True]`、第二步 b 为 `0.84`；PyTorch 首步仅 a 有 buffer，即 `[True,False]`、第二步 b 为 `0.8`。两种 fused 配置的结果相同；CPU 的默认配置不证明实际执行 CUDA fused kernel。

控制组区分缺席和零梯度：首步显式包含 `0*b` 时，两者均为 `[True,True]`、最终 b 为 `0.84`；首步显式给 b 的梯度 `None` 时，两者均为 `[True,False]`、最终 b 为 `0.8`。因此不应将其描述为 SGD 首次动量公式错误。

源码因果：`Optimizer.backward` 约第 404 行调用 `jt.grad(loss, params_has_grad, retain_graph)`；核心默认 `materialize_grads=True`，对不依赖 loss 的 target 发出警告并补同 shape 的零梯度。该梯度随后写入参数组，满足 `_grad_matches_param` 的类型/shape 检查而进入 SGD `active_index`，在非零 momentum 更新后标记为已初始化。下一次真正参与 loss 时因此进入带 dampening 的后续递推。显式 `None` 不满足 active 筛选，正确保留未初始化状态。

精确脚本、日志及完整性标记见 §3.3 整数零除条目的 `native_boundaries_probe.py` / `native-boundaries-cpu.log`，其中 SGD 两种配置 × 三种场景完整结束；主脚本退出 0 不是 PyTorch parity 全部通过的标记。本轮未改核心、未对该自动收集路径做 CUDA 复验。它不同于插件传入显式梯度的 optimizer 工作流，也不同于既有 `test_optimizer_lifecycle.py` 显式 `grads=None` 的 native 分支；这些回归通过不能关闭本项。验收应同时覆盖缺席参数、显式 None 与真实零梯度，并逐步比较 buffer 初始化时机；插件显式梯度合同不扩张为接受任意 None 叶子。

### 3.8 native vmap 的 sparse/custom batching

优先级：P2。

Owner：`python/jittor/vmap.py` 与对应 sparse/custom op。

SparseVar 尚无相应 batching rule；自定义 `numpy_code` 在 native vmap 下明确拒绝。通用回调需要显式声明批处理规则，不能仅凭原算子接受前导 batch 推定兼容。

验收覆盖非默认批轴、nested、输出 pytree、shared/alias 和梯度。插件默认 pytree-aware loop 与显式 native 路径必须区分；未支持路径稳定 fail-fast，不在执行失败后重跑可能有副作用的函数。

### 3.9 图重放输出的外部 AD 合同

优先级：P2；不阻塞 eager correctness。

Owner：`python/jittor/_runtime/step_capture.py::_results`、`src/core/var_holder.cc::copy_into`；可选 Torch 门面在 `compat/torch/installers/compiler.py`。

固定核心已公开 `jt.capture_step`。Torch 门面的 `compile` 在 `reduce-overhead`、`max-autotune` 或 `options.triton.cudagraphs` 模式使用 GraphReplay/StepCapture，其他模式返回原 callable。缺口是重放结果的外部 AD 合同，而不是缺少图缓存入口。

2026-10-16 在 `73bffaed`、独立 Jittor 2.0.0 环境 CPU 实测：`f(x)=sum(x*x)`，`step=jt.capture_step(f, record=False)`，依次传入新的 float32 `[2]`、`[3]`、`[4]`。value 为 `4/9/16`，但 `jt.grad(step(x), x)` 为 `4/0/0`，应为 `4/6/8`；后两次发出缺少可微路径警告。计数确认为一次 eager、一次 captured、一次 replayed，并非三次普通 eager。将 value 和 `jt.grad` 都放入捕获函数内部的控制组得到正确的 `4/6/8` 梯度，且输入变化生效。

原因：`StepCapture._results` 为返回值分配新 buffer，经 `_copy_into` 执行原始 storage copy，没有建立返回值到输入的外部 AD 边。这是整体 step replay 与可组合 differentiable function 的合同差异，不能把前者直接替换为插件的 `K.jit`。本轮仅 CPU 确认，未外推 CUDA/复杂 pytree/二阶组合。探针、完成标记与日志保存在 `jittor-lab/_state/tensorcircuit-docs-perf-20261016/`；探针退出 0 只表示完成复现，不表示外部求导正确。

插件继续保留 identity `jit` 和显式 `jit_compile=True` 拒绝，不改变 beta 合同。已有 step capture 可先用于“内部完成 value-and-grad 的确定性整步”性能实验，逐次检查新输入、stats/refused、shape/dtype 重捕获和真实设备；这类插件集成验证不算新的上游阻塞。上游若要支持可组合函数 compile，需保留外部 VJP/JVP/高阶链或明确拒绝，而不是返回错误零。随机合同也不能机械继承：源码中的显式 CUDA capture 可换用独立 Philox 流，`exact_random` 会拒绝换流，host RNG 不可直接进入 CUDA graph；这些是源码边界，尚非本轮 RNG 重放实测。

### 3.10 sparse 矩阵批处理范围

优先级：P2；由实际 Hamiltonian/稀疏模拟 workload 决定扩展顺序。

Owner：`python/jittor/sparse/{coo,csr}.py`。

SparseCSR、spmm、COO coalesce/to_csr 仍限制二维矩阵；不要扩大为 COO 不能存储高维坐标或 to_dense 不支持高维。动态 nnz 与不同 batch 稀疏结构需要明确表示合同，不能用逐样本 Python loop 冒充原生批处理。

验收包括重复索引、zero-nnz、空行、非方阵、大 shape 不 densify、values/RHS 梯度、dtype/device 保持，以及 batched sparse 的明确 layout 合同。

### 3.11 原生 complex GEMM/batched GEMM 加速

优先级：P2，当前性能阶段优先；不是新的 eager 数值正确性 P0。

Owner：`python/jittor/nn/functional/matrix.py` 的 kernel 注册与 dispatch、`python/jittor/linalg/contractions.py`，以及 `backends/cuda/kernels/cublas/{cublas_matmul_op,cublas_batched_matmul_op}.cc` 和 CPU 复数 BLAS 接入。

固定核心的源码事实：CUDA cuBLAS relay 仅注册 float16/bfloat16/float32/float64，CPU MKL relay 仅 float32；对应 cuBLAS C++ op 也要求 `dtype().is_float()`。complex64/complex128 因而进入广播、乘法和归约的通用路径。插件 `matmul` 的直接路径与 einsum 规划最终均调用 `jt.matmul`，`tensordot` 也依赖矩阵收缩，因此减少 adapter 包装不能补出原生 complex GEMM。CPU profile 禁用 MKL 不是复数未接入的唯一原因：即使启用，现有 MKL 注册也不含 complex dtype。

2026-10-16 使用 `tools/performance/run.py` 对比相同输入的 CPU complex64 `matmul` 和稠密 TFIM 工作流；数值/shape/dtype/完整梯度通过才给性能比，实测与限制见 [性能基线](performance.md)。源码证明缺少相应库加速路径，不证明所有线路的时间都耗在 GEMM，也不从 CPU 推断 CUDA 的慢速倍数或中间张量峰值内存。

已发布 wheel 的同线程、同输入 CPU 独立矩阵测试：64×64 两轮 p50 为 Jittor 2.874–2.878 ms、PyTorch 0.0466–0.0474 ms，慢 60.66–61.78 倍；256×256 单轮为 176.632/1.182 ms，慢 149.48 倍。全部数值门禁通过，最大绝对误差低于 `3.1e-7`。计时包含 adapter/原生构图与同步，不是独立 cuBLAS/MKL kernel profile；更大矩阵、batched/非连续与 backward 性能仍待扩围，CUDA 前向补测见下。

随后插件 guarded matmul 减少了普通二维输入的规划开销：两轮 2×2/4×4 complex64 前向加速 3.61–3.87 倍，但 64×64 单轮候选仍为 2.789 ms、约为同轮 PyTorch 的 54.88 倍；CPU 256×256 未重测。最终源码、完整数值门禁及前后表格见 performance.md §6。这证明插件仍有局部优化空间，但不能关闭本项原生库加速需求，也不能据此推断所有线路的主要耗时。

2026-10-17 在同一核心、P3 插件候选和 NVIDIA L20Z 上补测真实 CUDA PyTorch `2.5.1+cu121`：4/16/64 阶连续 complex64 matmul 的 Jittor/PyTorch p50 为 0.83–0.94（64 阶两轮，其余一轮）；256 阶单轮为 **0.11974/0.05342 ms，慢 2.24 倍**，p90 为 0.13716/0.07262 ms。全部输出、dtype、shape 和真实 GPU 检查通过，最大绝对误差低于 `2.41e-7`。这不是 CUDA 全尺寸 parity，也不能把 CPU 数十倍的差距套到 CUDA；Jittor CUDA 12.2/cuDNN 8 与 PyTorch CUDA 12.1/cuDNN 9.1 的栈差异已记录。

同轮小型稠密 TFIM 的 native VVAG 扩围数值通过，batch 8 相对默认 loop 的 p50 在 CPU/CUDA 分别快约 6.10–6.13/6.40–6.60 倍；该结果表明插件可以独立推进批处理使用，不是本项 complex GEMM 已修复。独立 batched GEMM、矩阵 backward、非连续布局、较大线路及峰值内存仍未做该性能扫描。上游可优先关注已量化的 CPU 复数收缩，再以门收缩/较大矩阵 profile 确定 CUDA 加速范围；详细条件、原始归档与逐项结果见 performance.md §7。

上游需求为可微的 complex64 GEMM 与 batched GEMM（complex128 后续扩围），正确处理共轭梯度、transpose/adjoint、batch 和 singleton contracted-axis 广播、非连续输入与空维，且维持真实设备。应同时测小型门收缩与中大型矩阵，避免只优化一种 shape。涉及 dispatch、kernel、布局和复数 backward，不做未经完整回归的大补丁，也不在插件中以 host NumPy/CuPy round-trip 伪装原生加速。

### 3.12 CUDA GEMM 对 transpose 中间节点的求导

优先级：P1。插件快速路径已排除两侧 transpose view，继续使用原有 einsum，因此不是新增的基础 beta P0；原生 `jt.matmul` 仍需上游修复。

Owner：`python/jittor/nn/functional/matrix.py::_transpose_base_last2/matmul` 与 `src/core/var_holder.cc::transpose_view_base`。二维加速 dispatch 将转置输入替换为 base 并设置 GEMM transpose flag，计算图绕过原来的中间 Var；`grad.cc` 按节点可达性求导，无法从 base 的正确梯度补回该中间节点。

2026-10-16，在上述固定 Jittor 2.0.0 源码、NVIDIA L20Z、CUDA 12.2/cuDNN 8 profile 实测：以 `A.shape=(2,3)`、`B.shape=(3,4)`，分别把左/右输入构造为 `base.transpose((1,0))`，保留 base 活跃，损失为 `sum((A@B)**2)`（实际用乘法构造平方）。直接 `jt.grad(loss, [A, B, base])` 中，转置中间节点的梯度错误为零并发出 missing-path 警告；另一输入和 base 梯度正确，前向也正确。**显式 float32、float64 均复现**，不是只测转置前的叶子，也不是非连续 storage 才触发：默认转置 `_storage_is_contiguous()` 与 `_is_last2_transpose_view()` 均为 True。解析参考为 `dA=2*(A@B)@B.T`、`dB=2*A.T@(A@B)`；本组输入中错误梯度的最大绝对误差分别为约 `0.4072/0.059876`。

相同 CUDA 输入经 `K.einsum("...ab,...bc->...ac", A, B)` 及加保护后的 `K.matmul`，三路梯度均正确；complex64 原生控制组也正确，不能外推为所有 dtype 的 GEMM 都断链。CPU 禁用 MKL 的三种 dtype/左右输入/三条调用路径控制组共 18 项均正确，不以该配置推定 CPU MKL 加速路径正确。插件 `K.grad` 会准备 clone 目标，可能掩盖这一问题，因此新增回归直接调用 `jt.grad`，覆盖左右输入、float32/64、真实设备与 base 梯度。

复现脚本 `probe_transpose_ad.py`、最终显式 dtype 的 `transpose-ad-final-{cpu,cuda}` 日志/JSON 位于 `jittor-lab/_state/tensorcircuit-plugin-perf-20261016/`。初轮诊断脚本的 float64 数组未显式传 dtype，被原生 array 默认转换为 float32；该轮不算 float64 证据，以最终脚本的运行时 dtype 断言为准。探针退出 0 仅表示完成复现，不表示原生梯度正确。

不加载插件的独立最小复现（在上述 CUDA profile 实测）：

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 1
jt.flags.transpose_storage_view = 0
base = jt.array(np.ones((3, 2)), dtype="float64")
t = base.transpose((1, 0))
assert t._storage_is_contiguous() and t._is_last2_transpose_view()
b = jt.array(np.ones((3, 4)), dtype="float64")
y = jt.matmul(t, b)
gt, gb, gbase = jt.grad((y * y).sum(), [t, b, base])
jt.sync([gt, gb, gbase], device_sync=True, weak_sync=False)
assert all(g.location() == "device" for g in (gt, gb, gbase))
print([np.unique(g.numpy()).tolist() for g in (gt, gb, gbase)])
```

实际输出 `[[0.0], [12.0], [24.0]]`，并警告 target 0 缺少可微路径；正确结果应为 `[[24.0], [12.0], [24.0]]`。归档中的 `repro_native_transpose_matmul.py` / `native-transpose-minimal.log` 保留该次独立复现，不能用 base 梯度正确代替对转置中间节点的检查。

上游修复需同时保留中间节点和 base 的一阶/二阶 AD，覆盖左右/双侧 transpose、lazy/已物化输入、batch、真实设备及未来 complex GEMM；不能仅用对 base 的梯度正确关闭本项。本轮不改核心 AD/view 体系，也不通过去掉目标 clone 或增加 host 同步绕过问题。

## 4. 反馈与关闭条件

按 §2 优先级清单推进。每个 issue 或关闭结论记录精确 commit 与未提交改动、真实 CPU/CUDA profile/硬件、独立最小复现、实际输出/traceback、参考值/容差、对应 owner，以及验收范围和未覆盖项。

本地补丁、上游报告、源码中有实现、strict xfail、环境 skip 都不等于验收通过。确认关闭后从本文删除问题，将证据留在对应提交、回归测试和实验归档；不得通过 silent dtype downgrade、CPU fallback、device no-op 或全局 shape 归一化掩盖核心问题。

尚未覆盖且没有确认缺陷的测试扩围列在 `development-plan.md`，不作为本清单中的已知核心问题。
