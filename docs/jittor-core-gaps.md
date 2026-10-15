# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

状态：Jittor 2.0.0 基础 eager complex64 CPU/CUDA beta 功能验收已通过（限声明范围）；本文仅保留未解决的核心边界

更新日期：2026-10-15

基线：Jittor `73bffaed`，源码 tree `e0d9446` 与上游 `Jittor/jittor` 的 `2.0-refactor@659e6a47` 完全相同，包版本 `2.0.0`；TensorCircuit-NG 固定为 `e606e50b`。插件整合候选 `1079f70`、`a11f8fe` 并保留 `27593ac` 的回归覆盖。本轮证据见 [development-plan.md §3.16](development-plan.md#316-候选分支整合与-jittor-200-复验)。

基础 eager complex64 CPU/CUDA beta 已通过声明范围内的功能验收，当前无已确认的核心 P0。最终插件 CPU 为 777 passed、9 skipped，CUDA 为 784 passed、1 skipped、1 strict xfailed；两个 profile 均完整收集 786 项，保留原 703 项并新增 83 项，完整性检查通过。官方 core 双会话合计 322 passed、42 skipped、1 xfailed，两个完成标记及退出码均已核对。skip/xfail 不计为功能通过，也不将本轮结论扩展为全 API、完整 complex128 或所有变换组合支持。以下按 P1/P2 列出当前未解决的核心边界，实测范围与扩展合同分别说明。

下文明确区分本轮实测、候选作者报告和源码审查。历史 CPU/CUDA 全量及硬件边界见开发记录 §3.15，不将其他机器或旧基线结果充作本轮验收。源码路径均相对 Jittor 仓库；插件路径另行注明。

## 1. 边界与记录口径

本文只记录阻碍 JittorBackend 对齐 TensorCircuit PyTorchBackend 的未解决核心问题。已闭环的问题及完整验收记录放在 `development-plan.md`，不在这里保留修复历史。

以下不算核心阻塞：插件缺少薄包装或差分测试、可由现有可微原语正确组合的算法，以及 PyTorchBackend 自身未实现的接口。只有涉及 dtype、计算图、batching rule、kernel、device、allocator 或生命周期，或插件只能通过错误降精度、不可接受的 host round-trip/densify/逐样本循环才能实现时，才升级为核心问题。

推进边界：仅在本地处理范围小、可独立验证的核心修补。涉及存储体系、跨优化器/兼容层/FSDP 状态合同或 checkpoint 迁移的较大修改，只记录复现、原因和验收条件，等待上游修复；不在插件中绕过这些合同。

优先级：P0 为当前 complex64 beta 的正确性阻塞或未闭合验收前置；P1 为其他数值错误及必要能力缺口；P2 为原生性能与扩展合同。同级按 TensorCircuit 工作流影响排序。源码核对与实测证据分开记录，不将旧失败冒充为新基线运行结果。

## 2. 当前未闭合清单

| 优先级 | 问题 | 当前证据 |
| --- | --- | --- |
| P1 | 自定义 `jt.Function` 的二阶导断开 | 本轮 CPU/CUDA Cube 一阶/二阶均为 `12/0`，应为 `12/12`；二阶返回错误零并发出警告，见 §3.1 |
| P1 | 原生复数 `pow` 缺少 kernel | 本轮 CPU/CUDA complex64/complex128 均报 unsupported dtype；插件 power 组合实现不能修复原生 `**`，见 §3.2 |
| P1 | 原生整数零除数异常合同 | 本轮 CPU int64 的 fmod/mod/floor_divide 均触发 signal 8 并由 handler 退出 1，真实 PyTorch 均抛可捕获异常；原生 CUDA 未复验，见 §3.3 |
| P1（非 CPU/CUDA 前置） | ACL fused SGD 暂停动量覆盖已有 buffer | 旧基线源码审查风险，当前仍无 ACL 真机复验，见 §3.4 |
| P2 | DLPack 非连续导出、stream 与输入校验边界 | 已有拒绝和部分校验不等于完整布局/ownership 合同；额外风险区分源码审查与实测，见 §3.5 |
| P2 | 持久逻辑设备缺失 | host fetch 与显式 host 放置不能可靠区分；插件继续报告实际 residency，见 §3.6 |
| P2 | SGD 对未参与 loss 的参数初始化动量 | 本轮 CPU 自动求导把缺席参数补零并提前初始化，b 得 0.84 而 PyTorch 为 0.8；显式零梯度和 None 对照均对齐，见 §3.7 |
| P2 | native vmap 的 sparse/custom batching | 相应 batching rule 未实现，自定义 numpy_code 明确拒绝 |
| P2 | 通用 callback 与 legacy ComplexNumber 高阶 AD | 历史源码审查显示通用 backward 回调链没有自动注册继续求导实现，不能外推所有 native complex 算子 |
| P2 | 函数级 compile/图缓存合同 | vcompiler 已退役且无直接替代 |
| P2 | sparse 矩阵批处理范围 | CSR、coalesce/to_csr 与 spmm 的二维矩阵限制仍存在 |

## 3. 需要继续处理的问题

### 3.1 自定义 Function、通用 callback 与 legacy 高阶 AD

优先级：自定义 `jt.Function` 二阶返回错误零并发出警告为 P1；其余通用 callback/legacy 扩展为 P2。不将它们套用于所有原生 complex 算子。

Owner：`python/jittor/_core/function.py` 与 tape/grad；另有 `src/ops/composite/{numpy_code_op,code_op}.cc` 和 `python/jittor/linalg/complex.py` 的 legacy 路径。

本轮 CPU/CUDA 独立复现：自定义 Cube 的 execute 为 `x*x*x`，grad 为 `3*self.x*self.x*g`，在 `x=2` 求一阶、二阶导均得到 `12,0`，解析值应为 `12,12`。核心会提示目标不存在可微路径，但结果仍为零；CUDA 日志确认真实设备路径。即使 backward 用可微原语实现，也不能据此认为 Function 已支持高阶。

插件秩亏 QR/RQ 正则化路径限定一阶并已对高阶显式拒绝，定向及完整 CPU/CUDA 回归均已覆盖；这项安全边界不代替核心补齐 Function 的高阶计算图。完整插件验证记录见 development-plan §3.16，良态 native QR 与既有 complex HVP 不属于本缺口。以下为历史源码审查，未在本轮扩展为完整 callback 高阶验收：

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

整合版按真实 `location()`/待执行 copy 目标报告设备；host fetch 后必须实际迁移才算驻留 GPU。NumPy fetch、原生 `.cpu()` 与 backend CPU move 三种来源的真实 CUDA 迁回定向及全量测试均已通过，不是当前核心阻塞。证据为已归档的 `integration-cuda-targeted.log`（所在批次 27 passed、308.30 秒）与 `integration-cuda-full-final.log`/XML，完整记录见 development-plan §3.16。后续核心验收需区分逻辑归属和物理驻留，覆盖 host fetch、显式复制、多 GPU 及梯度。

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

### 3.9 函数级 compile/图缓存合同

优先级：P2；不阻塞 eager correctness。

Owner：原生图执行及公开 compile API；可选 Torch 门面在 `compat/torch/installers/compiler.py`。

`refactor-2.0` 已移除 `jittor.vcompiler`，`docs/releases/2.0.md` 明确说明其静态图装饰器没有直接替代品。可选 Torch 的 `compile` 仍返回 eager callable，不能描述为默认原生 `jt.compile` 已支持函数编译。

插件默认返回 eager callable，显式 `jit_compile=True` 维持 fail-fast；未采纳候选静默忽略该请求的改动。Pauli sum 的 registry 适配已绕过原调用方请求 compile 的路径，不需要放宽全局合同。后续需要稳定的函数 trace/cache、static arguments、shape/recompile、随机状态和 grad/vmap/control-flow 合同，并以 TensorCircuit expectation/value-and-grad 验收；算子级 JIT 或 no-op wrapper 不等于函数级 compile。

### 3.10 sparse 矩阵批处理范围

优先级：P2；由实际 Hamiltonian/稀疏模拟 workload 决定扩展顺序。

Owner：`python/jittor/sparse/{coo,csr}.py`。

SparseCSR、spmm、COO coalesce/to_csr 仍限制二维矩阵；不要扩大为 COO 不能存储高维坐标或 to_dense 不支持高维。动态 nnz 与不同 batch 稀疏结构需要明确表示合同，不能用逐样本 Python loop 冒充原生批处理。

验收包括重复索引、zero-nnz、空行、非方阵、大 shape 不 densify、values/RHS 梯度、dtype/device 保持，以及 batched sparse 的明确 layout 合同。

## 4. 反馈与关闭条件

按 §3 的 P0/P1/P2 顺序推进。每个 issue 或关闭结论记录精确 commit 与未提交改动、真实 CPU/CUDA profile/硬件、独立最小复现、实际输出/traceback、参考值/容差、对应 owner，以及验收范围和未覆盖项。

本地补丁、上游报告、源码中有实现、strict xfail、环境 skip 都不等于验收通过。确认关闭后从本文删除问题，将证据留在 `development-plan.md`；不得通过 silent dtype downgrade、CPU fallback、device no-op 或全局 shape 归一化掩盖核心问题。

尚未覆盖且没有确认缺陷的测试扩围列在 `development-plan.md`，不作为本清单中的已知核心问题。
