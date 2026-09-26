# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

状态：refactor-2.0 定向复验后的未闭合问题；不代表全量接口审计

更新日期：2026-09-26

基线：`514flowey/jittor` 的 `refactor-2.0@e40cb0db7150ce2ab7eef8af3ae0b73a3dd15844`，加核心修复至 `98a76e04d10a8d90bb1bcfe67167fbbc9aa5f5b0`（包含此前的 `d698dded8` 及本轮 DLPack 非连续导出保护）。09-26 fetch 确认上游未前进；09-24 的 CPU/CUDA 定向结果不代替新补丁的复验，全量 profile、通用门禁仍未闭合；精确验收范围由 [development-plan.md](development-plan.md) 记录。下文的 09-22 实测属于当时基线，不自动视为新版本运行结果；源码确认与待复验项分别标明。

09-24 的核心 native 通用门禁仍有三项失败：`test_node_order` 的首个更新序号为 35（阈值 14），随后 `test_number_of_hold_vars` 得 42（应为 0），`test_relu_memopt` 得 75（上限 33）。09-26 含本轮 DLPack 保护的 native core 会话再次得到相同三项失败及断言数值（95 passed、3 failed、41 skipped、1 xfailed）。09-24 独立进程复验中 hold-vars 通过，node-order 仍失败，relu 的存活 Var 数为 43，仍高于 33；不能将后两项都归因于第一个失败，也不能直接断言内存泄漏。当前 `use_mkl=0`，绝对执行序号及存活图计数可能受计算路径影响，但尚未确定这两个独立失败的完整原因，未放宽断言；完整门禁未验收。

09-24 验证设备名为 NVIDIA L20Z；NVML/`nvidia-smi` 报告 compute capability 8.9，但实际加载的 CUDA Driver API 报告 9.0，Jittor 据此生成 sm90 构建。运行时证据与该环境绑定，不仅凭设备名推定物理架构，也不直接替代其他机器的验收。源码路径均相对同级 `jittor/` 仓库；插件路径另行注明。

## 1. 边界与记录口径

本文只记录阻碍 JittorBackend 对齐 TensorCircuit PyTorchBackend 的未解决核心问题。已闭环的问题及完整验收记录放在 `development-plan.md`，不在这里保留修复历史。

以下不算核心阻塞：插件缺少薄包装或差分测试、可由现有可微原语正确组合的算法，以及 PyTorchBackend 自身未实现的接口。只有涉及 dtype、计算图、batching rule、kernel、device、allocator 或生命周期，或插件只能通过错误降精度、不可接受的 host round-trip/densify/逐样本循环才能实现时，才升级为核心问题。

推进边界：仅在本地处理范围小、可独立验证的核心修补。涉及存储体系、跨优化器/兼容层/FSDP 状态合同或 checkpoint 迁移的较大修改，只记录复现、原因和验收条件，等待上游修复；不在插件中绕过这些合同。

优先级：P0 为当前 complex64 beta 的直接迁移/正确性阻塞；P1 为其他数值错误及必要能力缺口；P2 为原生性能与扩展合同。同级按 TensorCircuit 工作流影响排序。源码核对与实测证据分开记录，不将旧失败冒充为新基线运行结果。

## 2. 当前未闭合清单

| 优先级 | 问题 | 当前证据 |
| --- | --- | --- |
| P1 | DLPack 非连续布局支持、空 buffer 与消费前校验 | 原生导出已增加连续性保护（本轮复验见开发记录）；空 CUDA 元数据和消费者校验仍未解决 |
| P1 | SGD momentum 首次参与、checkpoint 状态及 ACL dampening | 09-26 CPU 开启动量、晚解冻及缺失梯度后的首次动量共九项对拍失败；跨层修复交上游 |
| P1 | CUDA 非零 RNG checkpoint 重放 | 09-24 三种 dtype/分布组合的 65536 样本 checkpoint 回归仍为 strict xfail；float32 uniform 对照通过 |
| P1 | native vmap 的 solve 广播、共享 target 梯度及未支持入口 | 09-24 CPU 共享 target 返回重复总梯度；solve 等边界见 §3.4 |
| P1 | 复数 linalg 与不透明回调的高阶 AD | backward 链缺少继续求导的实现；逐算子验收 |
| P1 | 浮点除法/余数的舍入与 IEEE 边界 | 09-24 CPU/CUDA 的 Inf 除数、fmod 零符号及十进制除数各十项失败 |
| P2 | 函数级 compile/图缓存合同 | vcompiler 已退役且无直接替代 |
| P2 | sparse 设备内 coalesce 与矩阵批处理范围 | host coalesce 和二维矩阵限制仍存在 |

## 3. 需要继续处理的问题

### 3.1 DLPack 的 stride、空 buffer 与输入校验

优先级：P1；空 buffer 和消费前校验仍有正确性风险。非连续布局、细粒度 stream 和非连续零拷贝为 P2 扩展边界。

Owner：`python/jittor/_core/var.py::from_dlpack`、`src/bindings/pyjt/dlpack.cc`、`src/core/{var.cc,var_holder.h,exec_runner.cc}` 与 `src/mem/allocator/foreign_allocator.*`。

- 非连续导出尚未实现：原生 `resolve_export` 与插件入口均要求连续布局，非连续输入明确拒绝并提示先 `.contiguous()`，包含原生 `copy=True`。正确拒绝不等于支持 stride 导出或 strided copy；`fill_dl_tensor` 仍输出 `strides=nullptr`，仅对已经检查的连续布局有效。后续存储/布局支持由上游处理。
- 空 CUDA 存储：09-24 CuPy `(0,3)` float64 null buffer 导入后 `location()` 为 `none`，设备查询/导出报错。不要扩大为所有空 tensor 都失败。`free_var` 普通路径仅在非空指针时调用 allocator，空外部 buffer 的 deleter 生命周期仍需独立验收。
- 输入及 ownership：`PyLong_AsLongLong(flat_len)` 后未检查 Python 异常；shape/stride/span、地址偏移与整数溢出须在消费前校验。正常路径先改 capsule 名再构造 foreign allocation，改名失败与后续构造异常的清理尚待验收。生产端的 stride 缺陷不能替代消费者的校验责任。
- 非连续导入仍是 flat-span 加设备内 gather，并在返回前同步，不能称共享原生 view。导出不使用消费者 stream，导入仅保守同步设备，尚无细粒度 stream-event 合同。

安全复验使用插件 `tools/probe_refactor_interop.py` 的 `export-slice`、`export-transpose`、`empty`，每个 case/copy/device 启动独立进程。只使用合法小尺寸输入，不向未校验实现注入 oversized span 或可能越界的零 stride 放大输入。

插件保留同步后的布局检查及 native vmap 导出拒绝，不自动复制；本轮核心保护覆盖直接 `jt.to_dlpack`/`Var.dlpack`/`Var.__dlpack__`。这不解决空 CUDA buffer 或消费者校验，也不改变连续 offset view 的零拷贝合同，不能据此关闭整个 DLPack 缺口。

验收覆盖值/shape/dtype/device、`copy=False` 别名或明确拒绝、`copy=True` 独立存储、空 buffer 恰好一次释放、失败消费语义、跨 stream 和多 GPU。上述最小探针不等于完整合同验收。

### 3.2 SGD 的 momentum 首次参与与状态边界

优先级：P1；关注每个 momentum buffer 的首次有效更新，不等于优化器或参数组的第一步。

Owner：portable 更新及状态初始化在 `python/jittor/optim/algorithms/sgd.py::{sgd_update,SGD}`；CUDA fused 在 `backends/cuda/kernels/optim/fused_sgd_cuda.py`；ACL 入口在 `backends/acl/kernels/ops/fused_sgd_op.py`，算子及执行在 `src/ops/composite/fused_sgd_op.cc`、`backends/acl/kernels/native/fused_sgd_op_acl.cc`；FSDP 分片调用在 `compat/fsdp2/optimizer.py::_sgd_update_for_param`。

09-24 CPU 已复现 momentum 从零开启的问题：`p=1,g=2,lr=0.1,dampening=0.2`，先 `momentum=0` 更新，再切为 `0.8`，参数轨迹为 `[0.8,0.64]`，正确首次动量 buffer 应由原梯度初始化，得到 `[0.8,0.6]`。不能沿用 09-22 常规三步轨迹描述当前实现。

09-26 新增独立 PyTorch 子进程对拍：开启动量、晚解冻、此前缺失梯度的三种场景，在 float32 portable、float32 fused 配置（CPU 实际回退 portable）及 float64 配置下共 **9 failed**；零梯度首次参与、添加新参数组和 Nesterov/动量暂停恢复对照共 **9 passed**。检查每步参数及已有 buffer，不仅检查 loss。没有本轮 CUDA 或分布式运行证据。

- native `SGD.step` 在筛选 active 参数前调用参数组 `_advance_step_count`，portable/CUDA 共用该步数。晚解冻参数、此前被 active 筛选跳过（`requires_grad=False` 或梯度不是同 shape Var）的参数，以及中途开启 momentum 时，首次 buffer 更新会错误进入 dampening 递推。零值梯度本身不等于未参与更新。FSDP 虽逐参数计步，但“先无 momentum、后开启”的 buffer 首次参与仍需正确识别。
- ACL fused 的 retained 仅取决于 `isFirstStep`，没有无 momentum 特例；后续步骤仍把梯度乘 `(1-dampening)`。需要真实 ACL 验证，不能由 CPU/CUDA 通过外推。
- 旧 native checkpoint 可能已有 velocity 却没有参数组 `n_step`；加载后被当成首次更新并覆盖旧 buffer。更一般地，旧状态没有逐参数“动量已初始化”信息：全零 buffer 既可能从未参与，也可能是合法零梯度的结果，组步数也不足以恢复历史。新增初始化标记需要明确旧状态迁移合同，不能猜测。
- Torch 兼容层 `compat/torch/optimizer_api.py` 的 `_OptState.get` 与 `_state_dict_torch` 根据**当前** momentum 是否非零暴露/导出 buffer；动量暂停期间保存会遗漏已有 buffer。导入、显式 state 写入/清除和 FSDP 导出必须与新标记一起调整。此项和上一项为源码证据，尚未对旧 checkpoint / Torch 格式逐项实测，不扩展为所有 checkpoint 都失败。

完整修复还需对 CUDA fused 的批次级 first-touch 标志按逐参数状态分组，并让 FSDP 分清参数更新次数与 buffer 首次参与。它不是单点小补丁：本轮状态改造候选已撤回，仅保留未版本化探针和问题记录，等待上游统一实现；不算已修复。

最小验收包含晚激活参数、多个参数组、momentum 从零开启、非零 dampening 连续训练及 checkpoint 恢复。CPU portable、CUDA fused 开/关、ACL 和 FSDP 分别与隔离进程中的真实 PyTorch oracle 对齐，检查参数及 buffer；不能用 fused 对 portable 的自比代替独立参考。插件不通过修改传入梯度猜测核心 buffer 状态。

### 3.3 CUDA RNG checkpoint 与 lazy/设备合同

优先级：P1；lazy/设备/变换扩展为本节 P2 边界。

Owner：`src/runtime/random_generator.{h,cc}`、`src/ops/composite/random_op.cc`、`backends/cuda/kernels/curand/curand_random_op.cc`、`backends/cuda/libraries/curand/src/curand_wrapper.cc` 与 `python/jittor/vmap.py`。

09-22 CUDA 实测：独立 generator seed=59，连续采样 65536 个元素并逐次同步；保存第一次采样后的非零 state，再比较自然继续与恢复后的数组。float64 uniform、float32 normal、float64 normal 均 **65536/65536 不匹配**，最大差约 0.9986、6.6103、6.7513；float32 uniform 对照逐项一致。四组最终 state 字符串相同，只验字符串或从 seed 重放会漏掉错误。09-24 对应的三项 65536 样本恢复回归仍为 strict xfail，float32 uniform 对照通过；上述逐元素差值统计保留原日期，不冒充本轮重新统计值。

当前 uniform 按输出 `num` 推进 offset，normal 偶数长度按 `num/2` 推进，再调用 `curandSetGeneratorOffset` 恢复。offset 单位、分布内部状态及流同步的完整因果尚未定位，不能预设乘二就是完整修复。插件 `tests/test_native_random.py::test_native_large_nonzero_state_restore` 记录三种失败组合，默认 NumPy Generator 不依赖此路径。

- generator 在 lazy 执行时推进；`get_state` 不物化待执行图，需要明确多个 draw 与保存/恢复交错的顺序合同。
- `RandomGeneratorState::set_state` 更新内部 `device_id`，外层 `device_str` 不同步，已有 CUDA generator 也未在此重建到另一设备。跨设备状态导入应明确定义或提前拒绝。

验收覆盖 float32/64、uniform/normal、奇偶与跨长度混合、非零 checkpoint、真实设备编号、源 generator 释放和全局流隔离。小 shape/seed 重放不能代替大样本非零状态测试。

### 3.4 native vmap 的剩余算子与变换组合

优先级：P1。

Owner：`python/jittor/vmap.py`、`python/jittor/autograd/functional.py` 与 `python/jittor/linalg/solving.py`。

09-24 核对的未闭合合同：

- `solve` 的规则直接解包输入，底层以 RHS shape 分配输出，backward 直接 reshape 到原输入而未消除广播维。映射 A/共享 RHS 的输出分配、共享 A/映射 RHS 的 A 梯度均不满足广播合同；嵌套时也没有为只携带外层 batch 的输入插入内层 batch 维。09-24 CPU 实测映射 `(2,2,2)` 的 A、共享 `(2,1)` 的 RHS，在 NumPy 1.26.4 被解释为向量 RHS 后报维度不匹配；换 NumPy 版本也不能消除源码中的输出分配/梯度归约缺口。矩阵 RHS 的简单双映射不能覆盖共享输入、嵌套或向量 RHS。
- `_apply_grad` 先对物理 loss 求和。target 是未映射的共享参数时，所得梯度已跨样本累加，再由 vmap 输出处理广播。CPU 实测 `x=[[1],[2],[3]],w=[2]`，`jt.vmap(lambda r: jt.grad((r*w).sum(),w))(x)` 得 `[[6],[6],[6]]`，应为 `[[1],[2],[3]]`。这与正确要求累加的 `grad(sum(vmap(f)), shared_target)` 是不同合同。
- batching patch 延迟到首次构造 vmap 时安装，之前保存的 linalg 函数引用可能绕开 dispatch；动态查找的 lambda 通过不证明旧引用可用。
- sparse 尚无对应 batching rule；自定义 `numpy_code` 在 native vmap 下明确拒绝。通用自定义回调需要单独声明批处理规则，不能仅凭原矩阵算子接受前导 batch 推定兼容。

最小验收分别覆盖上述 solve 输入组合、共享 target 的逐样本梯度，以及旧函数引用；新增规则还需检查非默认批轴、nested、输出 pytree、shared/alias 和一阶 AD。高阶 AD 另见 §3.5，不由一阶通过外推。插件默认 pytree-aware loop fallback 与显式 native 路径必须区分，未支持路径稳定 fail-fast，不在执行失败后重跑可能有副作用的函数。

### 3.5 复数 linalg 与回调链的高阶 AD

优先级：P1。

Owner：`python/jittor/linalg/{complex,decompositions,solving,_helpers}.py` 与 `src/ops/composite/{numpy_code_op,code_op}.cc`。

- 复数 inv/QR 仍进入 ComplexNumber/NumPy-CuPy 回调链，SVD/eigh 的一阶 backward 也没有自动提供 backward-of-backward。`NumpyCodeOp::grad` 对没有继续注册 backward 的回调明确报错；CUDA 的 CuPy 回调同样可能不透明，不能统一归因为 CPU round-trip。
- 通用 `jt.code`/`numpy_code` 回调需要继续注册高阶 backward，或将 backward 写成可微原语；不能通过静默 CPU 回退或逐样本重跑掩盖变换限制。

验收是每个宣称支持算子的 gradgradcheck、HVP 及 JVP/VJP/vmap 组合，覆盖 dtype、batch 和真实设备；不将实数 inv/solve/QR 的结果外推到复数分支。重根/零奇异值等数学不可微边界需与实现缺失分开。

### 3.6 浮点 floor division 与 remainder/fmod 的边界

优先级：P1；不是整数符号取整或普通二进制有限数值的旧适配错误。

Owner：`src/type/common_op_type.cc` 的 CPU/CUDA `floor_divide`、`mod` 模板，以及 `src/type/floor_divide_compute.h`；插件 `backend.py::{floor_divide,mod}` 消费这些原语。

浮点路径仍分别计算 `floor(x/y)` 与 `x-floor(x/y)*y`。前者没有依据 remainder 校正已舍入的商，后者会发生消减并丢失 signed zero；遇到有限数除以 Inf，乘回除数还产生 `0*Inf`。TensorCircuit 的 PyTorchBackend `mod` 使用 fmod，不能把原生 floor remainder 当成相同合同。

新增三类特殊值、两种 dtype、两种运算的 12 组参考值已在独立 PyTorch `2.5.1+cpu` 进程与 NumPy oracle 核对，包括零符号；不是参考框架间的差异。

09-24 CPU/CUDA 均确认 float32/64 的 fmod signed-zero、floor-divide finite-over-inf、fmod finite-over-inf 共六项失败，以及十进制除数 `±1 / ±0.1` 的两种 dtype × 两种运算四项失败，各十项。CPU 十进制除数以独立未标记会话复现 **4 failed**，不是从 CUDA 外推。整数/有限二进制输入、加权两路梯度和 floor-divide signed-zero 两项对照通过。十个已复现数值失败转为 strict xfail，metadata/device 不匹配另抛 RuntimeError，不能被数值 xfail 掩盖。

需要 remainder-aware 浮点 quotient 与原生 remainder/fmod 语义，验收覆盖舍入到整数的商、正负零、有限数/Inf、NaN、极值和大商，以及 fmod 两路梯度。不能通过降精度、host NumPy 回退或整数 quotient 乘除数重构，掩盖浮点合同；也不能让修正零符号的 where 分支破坏原有梯度。当前新增回归为 `tests/test_refactor_division.py`。

### 3.7 函数级 compile/图缓存合同

优先级：P2；不阻塞 eager correctness。

Owner：原生图执行及公开 compile API；可选 Torch 门面在 `compat/torch/installers/compiler.py`。

`refactor-2.0` 已移除 `jittor.vcompiler`，`docs/releases/2.0.md` 明确说明其静态图装饰器没有直接替代品。可选 Torch 的 `compile` 仍返回 eager callable，不能描述为默认原生 `jt.compile` 已支持函数编译。

插件 `jit_compile=False` 返回原函数，显式 `jit_compile=True` 仍 fail-fast。后续需要稳定的函数 trace/cache、static arguments、shape/recompile、随机状态和 grad/vmap/control-flow 合同，并以 TensorCircuit expectation/value-and-grad 验收；算子级 JIT 或 no-op wrapper 不等于函数级 compile。

### 3.8 sparse 的设备内 coalesce 与矩阵批处理范围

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
