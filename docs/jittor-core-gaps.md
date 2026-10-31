# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

> 未证实存在缺陷的扩围测试属于 development-plan，而不是 core-gap。已闭合项的证据归报告，不保留为当前问题。

状态：本文只保留未闭合的核心能力与性能边界；局部验证不等于完整 beta、wheel、全 API 或所有变换组合验收。

更新日期：2026-10-31。

源码核对基线：`514flowey/jittor:fix-flaw`，Jittor `b930ee102a6722b2cd3024bef1a6b58e0bf54701`，tree `971f5612e5ce7e55eee545cff39d2717e61f3d23`。本轮性能与原生探针冻结于插件 `0feb7324f51bfe7234dcacbc57c49e4ccd673e35`、backend.py SHA256 `86cef49700c6ec88e8ae0bb62c5261a2894e656f70390ebcc1bd5d1736a2b64d`，TensorCircuit-NG `e606e50b3b692315ea67f8c9da0378094570e77c`（保留其已有文档改动）。收尾回归的 backend hash 为 `09cf208cd37782364104283c4537dd288c1011e3a4a0deb6345e845ddcea8571`，仅修改注释和错误提示；不将两个来源混写。源码路径相对 Jittor 仓库；每项结果须以自身来源记录为准。单卡 GPU 实测使用 NVIDIA L20Z、逻辑 CUDA 0；§3.20 另验证 CUDA 0/1 的跨卡设备合同。profile、库版本、独立参考框架与运行前后来源核验见[本轮报告](results/2026-10-31-fix-flaw-verification/README.md)。

已关闭项的修复历史、复验和设备合同核对只保留在[本轮报告及原始附件](results/2026-10-31-fix-flaw-verification/README.md)，不列入本文。

2026-10-30 的 `81d0bdf2` 结果见[前一轮报告](results/2026-10-30-fix-flaw-verification/README.md)及[CUDA MPS 定位附件](results/2026-10-30-cuda-mps-timeout/README.md)；`8657475f` 和插件 `558b52a3` 等更早来源的 profile 见[旧分层报告](results/2026-10-28-plugin-optimization/README.md)。这些结果不能改标为本轮来源。

## 1. 边界与优先级

本文只记录涉及 dtype、计算图、batching rule、kernel、device、allocator 或生命周期的核心边界。插件薄包装、差分测试和可用现有可微原语正确实现的组合不列作核心缺口。插件默认 loop vmap、保守 DLPack 导出策略及 capture_step 集成分别属于插件适配，不能据此声称核心没有相应实现。

仅本地处理范围小、可独立验证的修补。存储体系、跨优化器/兼容层/FSDP 状态合同等大改保留证据与验收条件，等待上游；不得通过 silent CPU fallback、降精度、densify、逐样本循环或丢失梯度掩盖问题。

P0 为当前 complex64 beta 正确性阻塞或未闭合验收前置；P1 为其他数值错误及必要能力缺口；P2 为原生扩展与性能。源码事实、历史实测、本轮实测分开记录。本候选尚未替换完整验收基线，当前确证的正确性边界按 P1 排列。先处理默认 eigh/SVD 的近非零谱隙求导错误（§3.19），再处理混合 capture 外部 AD（§3.9）及多 GPU 梯度 placement（§3.20）；性能首先推进 §3.15 batched solve，再评估 §3.16–3.18。§3.14 只保留规模与启动边界，不再列作当前首要生命周期阻塞。CPU 性能扫描暂缓，但正确性门禁不豁免。

## 2. 当前未闭合清单

本节是同一批未闭合问题的优先级索引，第 3 节给出对应证据与验收条件，不是两份清单；条目编号不表示优先级。

| 优先级 | 问题 | 当前证据 |
| --- | --- | --- |
| P1，GPU 求导正确性首要 | 默认 eigh/SVD 将小但非零谱隙视为重根 | CUDA complex64 对角非重根的向量相关光滑损失，前向正确但梯度/HVP 全零，相对独立解析误差均为 1，见 §3.19 |
| P1，GPU 求导正确性 | capture_step 混合路径静默丢失捕获分支梯度 | CUDA capture/replay 对 x²+x 返回梯度 1，解析值为 7/9；拒绝 guard 未覆盖已存在普通梯度的目标，见 §3.9 |
| P1，多 GPU 限定 | 常量导数落到 ambient GPU，而非求导目标设备 | 源在 GPU0、ambient 为 GPU1，最小 float64 grad(x,x) 及 sum/real/clone 链均数值正确却将梯度分配在 GPU1；Torch 保持 GPU0，见 §3.20 |
| P1，非 CPU/CUDA 前置 | ACL fused SGD 暂停动量覆盖已有 buffer | 源码路径仍存在；未在 ACL 真机验证，见 §3.4 |
| P2，GPU 性能首要 | CUDA batched solve 的原生路径扩围 | 原生 dispatch 仍要求二维 A/B；本轮两种顺序 AD p50 为 PyTorch 的 1.887/1.959 倍，见 §3.15 |
| P2，性能 | CUDA ArrayOp 多元素小常量上传 | 旧 profile 只作定位依据，当前收益未验证，见 §3.16 |
| P2，性能 | 有界 scalar gate/AD 链融合 | 保留防止按链长编译膨胀的守护；需有界策略，见 §3.18 |
| P2，性能候选 | 高频 shape 元数据的批量导出 | NanoVector 的逐项 Python 访问仍存在，收益待量化，见 §3.17 |
| P2，规模/启动边界 | 全局 live_ops 阈值与冷编译扩围 | `KI-EXEC-018` 机制仍在；已验 MPS 生命周期不再是当前阻塞，见 §3.14 |
| P2 | native vmap 的 sparse/custom batching | 相应通用 batching rule 未实现，见 §3.8 |
| P2 | 通用 callback 高阶规则与 legacy eig/pinv 求导 | 明确拒绝不等于已支持；不泛化到其他 linalg，见 §3.1 |
| P2 | sparse 矩阵批处理范围 | CSR、coalesce/to_csr 与 spmm 的二维限制，见 §3.10 |

## 3. 需要继续处理的问题

### 3.19 小但非零谱间隙被阈值截断的梯度边界

优先级：P1，当前 GPU 求导正确性首要。Owner：`python/jittor/linalg/decompositions.py::_resolution/_spectral_gaps` 及 SVD/eigh backward。

`:27–40` 按矩阵计算 `tol=32*size*eps*max(abs(values))`，`:53–68` 仅在 `abs(values_j-values_i)>tol` 时保留逆谱隙，否则对应系数为零。这不只保护精确重根，也把阈值内仍可微的非零谱隙截断。

本轮 `spectral-jittor.json` 的两个 CUDA complex64 `diagonal_below` 用例已确认错误：输入 `H=diag(1,1+2^-19)`，实际间隙 `1.90735e-6`，内部阈值约 `7.62941e-6`。对最大特征值/奇异值对应的左向量构造相位不变投影 `P`，损失 `Re tr(CP)`；两种分解的投影及损失完全符合解析值，梯度和 HVP 却均为零。独立解析梯度的 `G12=C12/gap=162529.28125+120586.2421875j`、`G21=conj(G12)`、对角为零；完整梯度/HVP 的相对 L2 误差均为 1。解析参考使用实际 dtype 舍入后的输入，非有限差分猜测，也不依赖另一框架宣布失败。来源前后不变，CUDA 0 在 host fetch 前检查。

独立 GPU PyTorch 进程对同一对角输入的 eigh 梯度误差为零、HVP 相对误差约 `3.25e-8`；SVD 对应误差约 `9.65e-7/1.95e-6`，并未把非零谱隙导数截断为零。原始输入、探针脚本和设备合同已逐例核对，解析重算与交叉结果保存在 `spectral-summary.json`；20 个用例完成不代表 20 个数值通过。

阈值上方的 `gap=2^-15` 控制需区别解释：Jittor eigh 的梯度误差为零、HVP 相对误差约 `3.25e-8`；SVD 约为 `1.93e-3/3.86e-3`，其返回的奇异值间隙已有舍入偏移，不能统称“above 全部精确”，也不把这组误差直接归为阈值截断。PyTorch SVD 的同组误差约 `1.52e-5/3.05e-5`，不是精确解析 oracle。旋转、batched 及 float32/complex128 结果详见报告；近重谱也会放大分解舍入，部分 Torch 控制存在大误差或异常，不用另一框架的完成状态代替数学判断。本节的确定结论以非重根对角解析控制为依据，不冒称 CPU 或未覆盖 dtype/规模已经验收。

探针运行原生 `jt.linalg.eigh/svd`，未直接运行插件入口。插件 `backend.py:683–688` 的 eigh 仅增加同样的 Hermitian 投影；`:463–474` 的 SVD reshape 后直接委托原生 reduced SVD，未修正该逆谱隙规则。因而这不是仅在显式 native vmap 下才存在的限制；不扩大为所有 linalg 或仅依赖谱值的损失均失败。

关闭需同时保留精确重根/零谱的有限结果策略，并对可区分的非零近邻谱提供正确导数或明确的可选稳定化合同；覆盖相位/符号不变损失、整块简并子空间不变损失、dtype/尺度/维度、阈值两侧及一阶/HVP。精确重根处依赖任意单个基向量的损失没有唯一导数，不能将该数学边界与本例混同。

<a id="39-图重放输出的外部-ad-合同"></a>

### 3.9 capture_step 混合路径静默丢失捕获分支梯度

优先级：P1，GPU 求导正确性。Owner：`python/jittor/_runtime/step_capture.py::_results`、`src/core/grad.cc`。

`step_capture.py:743–757` 在 no_grad 下复制输出，并为应可微的捕获/重放结果标记 `_replay_result`。`grad.cc:270–277,543–551` 的拒绝 guard 只在目标梯度缺失且需要 materialize 时进入；若普通分支已给该目标产生梯度，捕获分支缺失不会触发检查。

本轮 CUDA float32 的 `interop.json::capture-mixed` 已复现：step 计算 x²，外部 `loss=step(x)+x.sum()`。输入 2 的首次 eager 调用值为 6、梯度为 5；输入 3/4 的 capture/replay 值为 12/20 正确，梯度却都为 1，而解析值分别为 7/9，未抛异常。stats 明确分别进入 captured/replayed 路径；来源前后未变，物理 CUDA 0 在 host fetch 前检查。

直接 `grad(step(x),x)` 控制组的 capture/replay 会明确拒绝，说明缺口仅用该直接路径测试无法覆盖。最小验收应让所有会静默丢失捕获分支梯度的混合路径明确拒绝或得到完整梯度，同时保留内部 AD 和 no_grad 常量使用；还需覆盖闭包参数、shared targets、不同容器输出与重复调用。

这仍是整步重放而非通用可微函数编译。允许在 step 内计算 value-and-grad，不代表其复制输出可任意接入外部 AD；backend.jit 的 identity 行为与不支持的 jit_compile 合同不得混淆。关闭需明确支持或拒绝的边界，并覆盖闭包参数、共享目标、状态/RNG、shape/dtype 重捕获和真实设备。

### 3.20 多 GPU 常量导数的 placement 丢失

优先级：P1，多 GPU 限定，不外推为单卡 pow 数值失败。Owner：`src/core/grad.cc`、`src/ops/op_utils.cc`、`src/ops/broadcast_to_op.cc` 的梯度种子及设备继承。

本轮 `focused-device-jittor.json`/`focused-device-torch.json` 的 `pow/cuda0-to-current1/complex128/complex1` 已复现：DLPack 源与导入后的 x 均先物化到 CUDA 0，再切 ambient CUDA 1，计算 `loss=(x**(1+0j)).real.sum()`。两端 value 与梯度数值完全一致，但 Jittor 的全 1 梯度 `device_id` 和 CUDA driver allocation 都是 1，目标 x 仍在 0；Torch 梯度留在 0。设备断言先于 host fetch，前后 ambient 均保持 1、来源核验未变。另一方向的 complex64 `x**0` 控制数值及设备均通过，不能宣称所有 pow 或所有跨卡路径都失败。

源码链与现象吻合：`grad.cc:395–396` 用 `make_number(1,loss)` 创建种子，`:239–242` 的 `assign_attrs` 仅复制 stop_fuse。`op_utils.cc:16–32` 先按 ambient 构造 scalar array，再广播到参考 shape；scalar loss 触发 `broadcast_to_op.cc:23–25` 的直接 forward，未继承 loss placement。sum backward（`reduce_op.cc:381–385`）只广播 dout；广播推形状时又在设备传播前移除参考输入（`broadcast_to_op.cc:116–122`、`op.cc:431–433`）。real backward 只 cast dout（`unary_op.cc:1027–1028`）；pow1 shortcut 位于 `python/jittor/_core/var.py:1382–1383`，经 `python/jittor/ops/tensor_protocol.py:52–65` 调用 native copy，其 backward 直接返回 dout（`src/ops/composite/copy_op.cc:52–54`）。这条导数链不读取 x 的数据来重新确定设备。

本轮已追加五组独立新进程对照：float64 scalar 的 `loss=x`、float64 `sum(x)`、complex128 `sum(real(x))` 和 `sum(real(clone(x)))` 四种 AD 路径，均是目标/value/loss 在 GPU0，而全 1 梯度落到 ambient GPU1；独立 PyTorch 均保持 GPU0。两端所有数值、shape/dtype 与解析参考一致，物理 allocation 在 host fetch 前核对，观察前后 ambient 均保留 GPU1。因此本例不依赖 pow 或复数运算才能触发，最小 `grad(x,x)` 已暴露种子的设备继承缺口；不外推所有导数或反向 GPU1→0 同样失败。

第五组 `ones_like` 两端均在 GPU0；Python `ones_like` 已有 `device_scope_like`，不是 AD 调用的 C++ `make_number` 路径。五对结果及来源审计见报告的 `gradient-placement-summary.json`；Jittor 四项仅 gradient placement 失败，其余观察均通过。验收需覆盖目标在 GPU0/1、ambient 相反或相同、常量零/一导数及真实 allocation，并保持 caller ambient；不能只检查数值、强制整体切卡或在 adapter 事后搬运梯度掩盖核心问题。

### 3.4 ACL fused SGD 的暂停/恢复动量

优先级：P1，非 CPU/CUDA beta 前置。Owner：`python/jittor/optim/algorithms/sgd.py`、`backends/acl/kernels/ops/fused_sgd_op.py`、`backends/acl/kernels/native/fused_sgd_op_acl.cc`。

源码确认、未在 ACL 真机实测：`sgd.py:335–351` 在 momentum=0 时仍以首步参数调用 fused 路径；ACL native `:57–65,92–93` 无条件更新 velocity。暂停期虽不需要动量参与参数更新，已有 buffer 仍可能被覆盖，从而改变恢复后的递推。不能把 CPU/CUDA 常规路径通过外推到 ACL。

独立 oracle 用例：初值 p=1、lr=0.1、dampening=0.2、weight_decay=0、nesterov=False，三步 `(momentum, grad)=(0.8,2),(0,3),(0.8,4)`。正确 buffer 为 `[2,2,4.8]`、参数为 `[0.8,0.5,0.02]`；ACL 源码对应的覆盖风险预计得到 buffer `[2,3,5.6]`，但这不是运行结果。

关闭需在 ACL 真机分别测试 fused 开/关，并通过独立 PyTorch 进程核对首次参与、暂停/恢复、Nesterov、缺失梯度与 checkpoint 恢复；不能只互比 Jittor 的两条路径。

<a id="315-cuda-batched-solve-的原生支持与性能"></a>

### 3.15 CUDA batched solve 的原生路径扩围

优先级：P2。二维 CUDA solve 已有原生实现，不能笼统写成“CUDA solve 未实现”。Owner：`python/jittor/linalg/{solving,_helpers}.py`、`backends/cuda/kernels/cusolver/cusolver_solve_op.cc`。

`_helpers.py:278–279,308–309` 的原生 dispatch 要求 A/B 均二维；`cusolver_solve_op.cc:24,38` 同样限制单矩阵。`solving.py:389–397,419–423` 的 callback 二维特例不覆盖三维 batch，后者在 CUDA 上调用 CuPy linalg，不是 CPU fallback。

`solving.py:429–431` 的 backward 包含 adjoint solve、通过 `_reconnect` 保留高阶联系的 forward solve 和 matmul。不能只为减少 solve 次数删除高阶边，也不能关闭库的奇异矩阵状态检查。

旧 `81d0bdf2` 的两路一阶门禁和性能属于 2026-10-30 报告；更早 `8657475f`/插件 `558b52a3` 的 callback、kernel、状态读取 profile 只归 2026-10-28 报告。它们是定位线索，不是当前慢速倍数或成本占比。

本轮 NVIDIA L20Z、complex64、A=(4,32,32)/B=(4,32,4) 的 value-and-grad 两轮完整差分均通过 `rtol=2e-4, atol=2e-5`，value 最大绝对误差不超过 `4.77e-7`，A/B 两路梯度差均为零。线程 1、warmup 3/repeat 30，分别 PyTorch-first/Jittor-first；Jittor/PyTorch p50 为 `1.7147/0.9089 ms`、`1.8344/0.9363 ms`，比值 `1.8866/1.9591`。来源前后未变，逐样本和实际设备门禁见本轮报告。这是公开接口含构图/AD/同步的时延，不是裸 kernel 时间；两轮一致的差距也不能直接归因于 callback 中某一步。

本轮同输入的独立 native profile 已完成 10 步、270 个 operator：wall 22.595 ms，其中 Python/构图 4.311 ms；30 次 `numpy_code` 的 host 合计 14.547 ms，占所有 operator host 时间 17.351 ms 的 83.8%，不是 wall 的 83.8%。GPU busy 为 2.478 ms（wall 的 11.0%），CUPTI 记录 460 次 kernel、50 次 copy/memset，无截断；其中 30 次 getrf 和 30 次 DtoH 与三次 solve/步的源码链吻合。Python profile 中状态检查累计 3.799 ms，不等于纯传输时间或全部 callback 成本。两种 profile 的末步完整 value/A/B 梯度均通过独立 GPU PyTorch 差分，两路梯度差为零；不冒称逐步数值均已导出验证，也不将插桩时间替代正式 p50。

当前证据支持优先减少 batched callback/host 调度成本，不证明删除任一检查或第三次 solve 可保持合同；纯前向未按本协议扩围。后续须覆盖 broadcast、vector/matrix RHS、复数、A/B 两路及高阶 AD、奇异输入异常，分别量化 dispatch、布局/复制、库调用和状态同步；不用插件逐 batch 循环替代核心方案。

### 3.16 CUDA ArrayOp 多元素小常量上传

优先级：P2，性能需求。Owner：`src/ops/composite/array_op.*`、`src/core/exec_runner.cc`、`src/mem/allocator.cc` 和 CUDA runtime。

核心已有 scalar 内联与常量化，本节仅指多元素小数组。旧 `8657475f`/插件 `558b52a3` 的 n12/d4 profile 显示重复细碎 HtoD；详细计数与 async 控制组留在旧报告，不改标为新基线结果。

当前 `exec_runner.cc:1103` 的 ArrayOp 迁移经 `allocator.cc` 的 `migrate_to_gpu` 调用默认非 ordered 的 `backend_copy`。runtime 虽有 stream-ordered 上传支持，但不能直接断言切换后有收益。本轮未独立重做该上传路径的 profile 或补丁 A/B。

候选是安全的 stream-ordered 上传或显式常量复用，必须保留 host buffer 生命周期、mutation 快照、alias、多设备、capture/replay 和错误传播；不能只改异步复制后立即释放输入，也不能按 NumPy 对象 identity 缓存转换结果。TensorCircuit 已知常量的显式复用属于独立调用方优化。

### 3.18 有界 scalar gate 与 AD 链融合

优先级：P2，性能策略需求，不是缺少复数算子或未使用 fusion。Owner：`src/core/fuser.cc::edge_fusable`。

`fuser.cc:147–156` 对 `num<=1` 的 producer→非 broadcast consumer 设置守护，Python number 常量进入 scalar consumer 是例外，`_force_fuse` 在守护之后。目的明确：避免 `x += a[i]` 等累加链随链长生成不同 kernel。因此需要有长度/形状边界的短 scalar 链融合，而非删除全局保护。

旧 `8657475f`/插件 `558b52a3` 的 gate/AD kernel 计数和 native batching 融合证据留在旧报告；native batching 还改变 Python 调用数与 BLAS 形状，不能把所有收益归于 scalar 守护。本轮未独立重做此项 profile，保留为有源码依据的策略需求而非已验证收益。

验收同时覆盖 CPU/CUDA、complex64/128、参数变化、qubit/depth、alias、一阶/二阶、native batching，记录完整数值、kernel/JIT key/编译数量、缓存增长和 first-call/稳态/长尾。不能全局强制融合或在插件硬编码特定线路 kernel。

### 3.17 高频 shape 元数据的批量导出

优先级：P2，性能接口候选，尚无核心补丁收益。Owner：`src/core/var_holder.h`、`src/bindings/pyjt/py_converter.h`、`src/type/nano_vector.h` 和绑定生成器。

`var_holder.h:473` 返回 NanoVector；Python tuple 构造仍通过序列逐项访问，而没有公开的一次性不可变 shape 快照入口。旧 profile 中的高频 shape_tuple 与生成绑定检查只是定位依据，不证明 mutex 是瓶颈，也不能把插桩 self 时间当作可直接消除的端到端成本。插件已经使用 `tuple(tensor.shape)`。

建议先量化批量 metadata 导出的独立绑定收益，再做同输入未插桩 A/B；当前 CPU 性能扫描暂缓。接口必须无数据 fetch/设备同步，覆盖 scalar、零维度、高 rank/spilled shape、assign 后快照及 native vmap 的逻辑 shape。不能按 Var identity 缓存形状，调用方减少重复查询也不属于核心缺少算子。

<a id="314-重复-mps-value-and-grad-的长尾与存活图定位"></a>

### 3.14 全局 live_ops 阈值的规模与启动边界

优先级：P2，规模与启动扩围，不是当前已验 MPS 的生命周期阻塞。Owner：`src/core/executor.cc` 的调度阈值；调用方 Python 循环引用与 JIT 冷编译需分别定位。

`executor.cc:195` 仍用全局 `Op::number_of_lived_ops < 100000` 决定是否保持 lazy，达到阈值后可逐次 `run_sync`。上游 `agent/manuals/known-issues.md` 的 `KI-EXEC-018` 明确：已经执行、但仍被 Python 循环垃圾保留的图也参与该计数。TensorNetwork BaseMPS 的闭包可保留 self，需要将调用方的循环引用与核心计数/调度策略分别定位；不能仅因 live_ops 增长就宣称永久泄漏。

旧 QR/MPS 生命周期问题的闭环证据归本轮报告，不再保留为当前缺陷。剩余范围是超过已验规模后的全局计数策略，以及未隔离清楚的启动/编译成本；较小规模的长循环通过不能证明所有规模都不会触及 100,000 阈值。

本轮 n4/d2 首轮 900 s worker timeout 继续保留在报告中，不能因后续成功删去；该轮缺少逐调用诊断，不作为阈值触发或永久泄漏的证据，也不把全部时间归于冷编译。补充的 n4/d2、n12/d4 未插桩同输入测试均完成 warmup 3/repeat 200，完整 value/gradient、首尾重复性及 dense 参考检查通过，来源前后不变。这限定了当前已验规模，不覆盖更大规模或隔离冷缓存；这些扩围列入 development-plan。不得用插桩计时替代正式性能、提高阈值、周期性强制 GC 或禁用 AD 掩盖边界。

### 3.8 native vmap 的 sparse/custom batching

优先级：P2。Owner：`python/jittor/vmap.py` 和相应 sparse/custom op。

`vmap.py:1373–1386` 对 custom `numpy_code` 中的 BatchedVar 明确抛 `NotImplementedError`，SparseVar 也没有通用 batching rule。这里不包括已经有专门 batching 入口的 linalg 或普通实/复数原语，不沿用旧的 cumsum/solve 无 rule 描述。

扩展需说明哪些 callback 可表达为 batched 算子，覆盖负轴、nested vmap、pytree、shared/alias 与梯度。默认 loop fallback 和显式 native 模式保持分离；不能在 native 失败后自动重跑带副作用的函数，也不把逐样本循环称为原生 batching。

### 3.1 通用 callback 高阶规则与 legacy 求导

优先级：P2。Owner：`src/ops/composite/{numpy_code_op,code_op}.cc`、`python/jittor/linalg/complex.py`。

`numpy_code_op.cc:98` 与 `code_op.cc:117–165` 对没有下一阶规则的 callback backward 明确拒绝，避免静默误算，但不提供通用高阶 AD。该条依据当前源码；旧基线前向/一阶及二阶拒绝结果归历史报告，不冒充本轮扩围结果。

legacy `complex_eig`、`complex_pinv` 的 backward 仍直接抛 `NotImplementedError`（`complex.py:67,183`）。这里只是这两个入口的源码确认边界，不代表所有 legacy 或复数 linalg 均不支持求导。

验收需给出明确的 callback 高阶合同，覆盖重复请求、dtype、batch、真实设备与 HVP/JVP/VJP/vmap 组合；数学不可微输入与实现缺失分开。

### 3.10 sparse 矩阵批处理范围

优先级：P2。Owner：`python/jittor/sparse/{coo,csr}.py` 及 sparse matmul kernels。

`csr.py:92` 与 `coo.py:137,148,176` 的 CSR、spmm、coalesce/to_csr 路径仍限定二维矩阵。不能扩大为“COO 不能表达高维”或“高维 to_dense 全部不支持”。

需要的是明确的批矩阵布局及 kernel 合同，包括每批不同 nnz/结构、重复索引、zero-nnz、空行、非方阵，以及 values/RHS 梯度和 dtype/device。大稀疏形状不得隐式 densify；逐 batch Python 循环不算原生批处理支持。

## 4. 回填与关闭规则

每个关闭结论记录精确 commit/dirty patch、真实 profile/硬件、独立复现、实际输出/traceback、参考值/容差、owner 和未覆盖项。skip、xfail、本地实现或上游自报不等于通过。

通过项从本文删除，证据留在报告/测试；未运行且没有确认缺陷的范围归 development-plan；只保留有明确机制或复现的未闭合项。不通过降低正确性、设备、梯度、alias 或异常合同关闭性能需求。
