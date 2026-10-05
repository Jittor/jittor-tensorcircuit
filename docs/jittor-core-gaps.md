# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

状态：refactor-2.0 插件完整 CPU/CUDA 回归及官方 core 门禁后的未闭合问题；不代表全量接口审计

更新日期：2026-10-02

基线：`514flowey/jittor` 的 `refactor-2.0@316e1fe792af92ea041575553b432b8efebdcdf4`，已合入 PR #6。本轮只补强插件验收测试，没有新增核心源码补丁；精确验收范围由 [development-plan.md §3.15](development-plan.md#315-基础-complex64-beta-完整验收) 记录。

最高优先级是通用 core 验收门禁：10-02 的 native CPU 会话仍为 **95 passed、3 failed、41 skipped、1 xfailed**。`test_node_order` 首个更新序号为 35（阈值 14），随后 `test_number_of_hold_vars` 得 42（应为 0），`test_relu_memopt` 得 75（上限 33）。当前 `use_mkl=0`；前者断言绝对执行队列序号，后者统计非空 mem_ptr 的 Var 数而非独立分配数，不能直接断言调度退化或内存泄漏。10-01 同基线分别在全新进程复验，node-order 仍为 35 > 14，relu 为 43 > 33，hold-vars 单项通过；完整因果尚未闭合，未放宽断言。

10-01 验证设备名为 NVIDIA L20Z，driver 550.127.08、CUDA 12.2.140；NVML 报 compute capability 8.9，Jittor 日志探测为 90 并使用 sm90 构建。运行时证据与该环境绑定，不仅凭设备名推定物理架构，也不直接替代其他机器的验收。源码路径均相对同级 `jittor/` 仓库；插件路径另行注明。

## 1. 边界与记录口径

本文只记录阻碍 JittorBackend 对齐 TensorCircuit PyTorchBackend 的未解决核心问题。已闭环的问题及完整验收记录放在 `development-plan.md`，不在这里保留修复历史。

以下不算核心阻塞：插件缺少薄包装或差分测试、可由现有可微原语正确组合的算法，以及 PyTorchBackend 自身未实现的接口。只有涉及 dtype、计算图、batching rule、kernel、device、allocator 或生命周期，或插件只能通过错误降精度、不可接受的 host round-trip/densify/逐样本循环才能实现时，才升级为核心问题。

推进边界：仅在本地处理范围小、可独立验证的核心修补。涉及存储体系、跨优化器/兼容层/FSDP 状态合同或 checkpoint 迁移的较大修改，只记录复现、原因和验收条件，等待上游修复；不在插件中绕过这些合同。

优先级：P0 为当前 complex64 beta 的正确性阻塞或未闭合验收前置；P1 为其他数值错误及必要能力缺口；P2 为原生性能与扩展合同。同级按 TensorCircuit 工作流影响排序。源码核对与实测证据分开记录，不将旧失败冒充为新基线运行结果。

## 2. 当前未闭合清单

| 优先级 | 问题 | 当前证据 |
| --- | --- | --- |
| P0（验收前置） | 官方 core 门禁未闭合 | 10-02 native CPU 仍有上述三项失败；Torch 兼容会话 212 passed、3 skipped，双会话已完整执行，需区分执行计划、存储 view 与失败帧保留的影响 |
| P1（非 CPU/CUDA 前置） | ACL fused SGD 暂停动量覆盖已有 buffer | 当前源码在 momentum=0 时仍写 velocity；恢复后使用被覆盖值，未做 ACL 真机复验 |
| P2 | DLPack 非连续导出与 stream 合同 | 非连续导出含 copy=True 仍明确拒绝；没有细粒度 stream-event 合同 |
| P2 | native vmap 的 sparse/custom batching | 相应 batching rule 未实现，自定义 numpy_code 明确拒绝 |
| P2 | 通用 callback 与 legacy ComplexNumber 高阶 AD | 通用 backward 回调链没有自动注册继续求导实现 |
| P2 | 函数级 compile/图缓存合同 | vcompiler 已退役且无直接替代 |
| P2 | sparse 矩阵批处理范围 | CSR、coalesce/to_csr 与 spmm 的二维矩阵限制仍存在 |

## 3. 需要继续处理的问题

### 3.1 官方 core 验收门禁

优先级：P0（验收前置）；不能将失败门禁作为 beta 已重新通过。

Owner：`tests/core/test_core.py`、`src/core/` 执行与图生命周期；需要结合 portable matmul/storage view 的实际执行计划判断。

复现：CPU profile、`use_mkl=0`，执行 `python tools/run_test_suite.py --tier core -- --capture=sys --tb=short -ra`；10-02 native 会话的三项失败及数值见开头。Torch 兼容会话完成 **212 passed、3 skipped**；两会话均有 `JITTOR-SESSION-COMPLETE`，整体 exit 1 来自 native 三项失败。Torch 的三项 skip 包括一项 CUDA 条件和两项上游声明的 dtype/promotion 差异，不能计作通过，也不能仅凭 skip 注释新增已确认核心错误。

10-01 同基线三个全新 CPU 进程分别执行 `tests/core/test_core.py::TestCore::test_node_order`、`test_number_of_hold_vars`、`test_relu_memopt`：结果依次为 **1 failed**（35 > 14）、**1 passed**、**1 failed**（43 > 33），均无 skip。因此 hold-vars 的整批失败不能直接认定为独立泄漏；node-order 与 relu 则不依赖此前测试失败也能复现。

`test_node_order` 比较绝对执行队列序号；`test_relu_memopt` 计数的是持有非空存储指针的 Var，同指针 view 可能重复计数。前一失败的 traceback 也可能保留图对象；这些是需要区分的机制，不是已经确认的完整原因。

上游需在独立进程与完整门禁中定位失败，区分实际调度/生命周期错误和重构后失效的测试假设；若需改断言，必须提供与原优化目标等价的新指标和回归，而非单纯提高阈值。涉及执行器/存储体系的大改不在插件层绕过。

### 3.2 ACL fused SGD 的动量暂停/恢复

优先级：P1；ACL 数值语义问题，不是当前 CPU/CUDA beta 的前置。

Owner：`python/jittor/optim/algorithms/sgd.py`、`backends/acl/kernels/ops/fused_sgd_op.py` 与 `backends/acl/kernels/native/fused_sgd_op_acl.cc`。

基线 `316e1fe79` 的源码推导，**未在真实 ACL 设备实测**：SGD 无动量调用 fused 时传 `step=1` 并保留原初始化标记，但 ACL runner 仍将 velocity 写成当前梯度。恢复非零动量后使用了暂停期间覆盖的 buffer，不符合 PyTorch 保留既有 buffer 的语义。

最小待运行输入：`p=1, lr=0.1, dampening=0.2, weight_decay=0, nesterov=False`，依次令 `(momentum, grad)=(0.8,2),(0,3),(0.8,4)`。正确 buffer 约为 `[2,2,4.8]`、参数约为 `[0.8,0.5,0.02]`；当前 ACL 源码推导 buffer 约为 `[2,3,5.6]`、最终参数约为 `-0.06`。这些不是本机实测输出。

验收需真实 ACL fused 开/关与隔离进程真实 PyTorch 对齐，逐步检查参数及 buffer，覆盖暂停/恢复、first-touch、Nesterov 和状态恢复；CPU/CUDA 结果不能外推。由上游 ACL 维护者处理，本轮不做未验证的跨后端状态修改。

### 3.3 DLPack 的非连续导出与 stream 合同

优先级：P2。

Owner：`python/jittor/_core/var.py::from_dlpack`、`src/bindings/pyjt/dlpack.cc`、`src/core/` 存储布局及 foreign allocator。

- 非连续导出尚未实现：原生与插件入口均要求连续布局，非连续输入明确拒绝并提示先 `.contiguous()`，包含原生 `copy=True`。正确拒绝不等于支持 stride 导出或 strided copy；`fill_dl_tensor` 仍输出 `strides=nullptr`。
- 非连续导入是 flat-span 加设备内 gather，并在返回前同步，不能称共享原生 view。导出不使用消费者 stream，导入仅保守同步设备，尚无细粒度 stream-event 合同。

后续存储/布局支持交上游。插件保留同步后的布局检查和 native vmap 导出拒绝，不静默复制。验收包括正/负/零 stride、offset、真实设备、`copy=False` 别名或明确拒绝、`copy=True` 独立存储、跨 stream 和多 GPU；不能由连续单设备回归外推完整互操作合同。

### 3.4 native vmap 的 sparse/custom batching

优先级：P2。

Owner：`python/jittor/vmap.py` 与对应 sparse/custom op。

SparseVar 尚无相应 batching rule；自定义 `numpy_code` 在 native vmap 下明确拒绝。通用回调需要显式声明批处理规则，不能仅凭原算子接受前导 batch 推定兼容。

验收覆盖非默认批轴、nested、输出 pytree、shared/alias 和梯度。插件默认 pytree-aware loop 与显式 native 路径必须区分；未支持路径稳定 fail-fast，不在执行失败后重跑可能有副作用的函数。

### 3.5 通用 callback 与 legacy ComplexNumber 的高阶 AD

优先级：P2；不将通用 callback 的限制套用于所有原生 complex 算子。

Owner：`src/ops/composite/{numpy_code_op,code_op}.cc` 与 `python/jittor/linalg/complex.py` 的 legacy 路径。

- 通用 `NumpyCodeOp::grad` 用回调构造的新 op 没有自动继续注册 backward，再次求导会明确报错。
- 通用 `CodeOp` 的 backward 创建空 grad-source 的新 op；继续求导可返回空梯度，不能笼统描述为所有 callback 都明确报错。
- legacy ComplexNumber 的部分 linalg 回调仍有该限制；自定义 backward 需要继续注册高阶规则，或改写为可微原语。

逐算子验收 gradgrad/HVP 及 JVP/VJP/vmap 组合，覆盖 dtype、batch 和真实设备；重根/零奇异值等数学不可微边界需与实现缺失分开。不能通过静默 CPU 回退或逐样本重跑掩盖变换限制。

### 3.6 函数级 compile/图缓存合同

优先级：P2；不阻塞 eager correctness。

Owner：原生图执行及公开 compile API；可选 Torch 门面在 `compat/torch/installers/compiler.py`。

`refactor-2.0` 已移除 `jittor.vcompiler`，`docs/releases/2.0.md` 明确说明其静态图装饰器没有直接替代品。可选 Torch 的 `compile` 仍返回 eager callable，不能描述为默认原生 `jt.compile` 已支持函数编译。

插件 `jit_compile=False` 返回原函数，显式 `jit_compile=True` 仍 fail-fast。后续需要稳定的函数 trace/cache、static arguments、shape/recompile、随机状态和 grad/vmap/control-flow 合同，并以 TensorCircuit expectation/value-and-grad 验收；算子级 JIT 或 no-op wrapper 不等于函数级 compile。

### 3.7 sparse 矩阵批处理范围

优先级：P2；由实际 Hamiltonian/稀疏模拟 workload 决定扩展顺序。

Owner：`python/jittor/sparse/{coo,csr}.py`。

SparseCSR、spmm、COO coalesce/to_csr 仍限制二维矩阵；不要扩大为 COO 不能存储高维坐标或 to_dense 不支持高维。动态 nnz 与不同 batch 稀疏结构需要明确表示合同，不能用逐样本 Python loop 冒充原生批处理。

验收包括重复索引、zero-nnz、空行、非方阵、大 shape 不 densify、values/RHS 梯度、dtype/device 保持，以及 batched sparse 的明确 layout 合同。

## 4. 反馈与关闭条件

按 §3 的 P0/P1/P2 顺序推进。每个 issue 或关闭结论记录精确 commit 与未提交改动、真实 CPU/CUDA profile/硬件、独立最小复现、实际输出/traceback、参考值/容差、对应 owner，以及验收范围和未覆盖项。

本地补丁、上游报告、源码中有实现、strict xfail、环境 skip 都不等于验收通过。确认关闭后从本文删除问题，将证据留在 `development-plan.md`；不得通过 silent dtype downgrade、CPU fallback、device no-op 或全局 shape 归一化掩盖核心问题。

尚未覆盖且没有确认缺陷的测试扩围列在 `development-plan.md`，不作为本清单中的已知核心问题。
