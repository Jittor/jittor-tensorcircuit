# Jittor TensorCircuit 开发计划

更新日期：2026-10-31。本文维护当前基线、验收范围与下一步工作，不再逐批追加开发日志。

## 当前阶段

基础 eager complex64 CPU/CUDA beta 已通过功能和插件 wheel 安装验收，发布版本为
`v0.1.0b1`。当前处于第三阶段（阶段 C / P3）：正确性约束下的性能优化，
同时补齐用户文档和接口边界测试。前两阶段的回归要求继续作为每项优化的前置条件。

本轮性能/边界冻结的插件快照 `0feb7324`、运行时 `86cef497` 保留已验证的等 batch matmul、
shape metadata 与 AD 包装复用，并保留 CUDA-only 不可变收缩计划缓存。
CPU 保留原生 planner；QR 仍使用原生满秩/秩亏分流，布局、实际 transpose
operand AD 与仅一阶边界保护不变。该源码在核心 `8657475f` 上已完成双端完整回归；收益与尾延迟
按 workload 分别判断，继续推进安全批量集成与构图开销，不以局部提速扩大支持合同。

当前候选为 `fix-flaw@b930ee102`。已完成 CUDA linalg/MPS 定向 48 项回归，
原生 QR 16 轮无残留图累积；n4/n12 MPS 各 204 次插桩调用通过完整门禁。
正式 GPU 两轮 10 个配对中 9 个通过，R1 n4 MPS worker 900 秒超时、未比较。
随后 n4/n12 各 200 个未插桩样本、同输入 solve 的 Python/native profile 均通过各自完整门禁，
不覆盖原超时。同设备 pow、execute 内同步后的高阶 AD 和最小 callback 异常重试已完成定向复验。
收尾源码 `09cf208c` 仅修改注释/docstring 与 DLPack 拒绝提示，未改计算分支；
DLPack CPU/CUDA、CUDA MPS sampling 及工具回归已通过各自门禁；完整 CPU 回归已完成
1195 passed、8 个 CUDA 专用 skip、4 warnings，来源前后不变。完整 CUDA/core tier 与 wheel 尚未验收，三个 P1 独立反例仍开放。
不能沿用旧核心的完整套件或 wheel 验收。来源与范围见[本轮验证](results/2026-10-31-fix-flaw-verification/README.md)；
上一候选 `81d0bdf2` 的详细结果保留在[10-30 归档](results/2026-10-30-fix-flaw-verification/README.md)。

`514flowey/jittor-backend-fix` 的改动已选择性适配，不是整个分支原样合并；
署名与未采用候选的说明见[合入边界](performance.md#82-选择性合入及被拒绝的候选)。

新候选已确认近非零谱隙向量求导、capture_step 混合外部 AD，以及有界多 GPU
梯度 placement 的 P1 正确性缺口；它们优先于 solve 性能优化，详见[下一步优先级](#下一步优先级)。
本候选尚未采用为完整验收基线。同设备 pow 差分通过不覆盖多 GPU 梯度设备合同。

本轮交付为新核心验证、独立复现与文档更新；P3 开发源码尚未构建、安装验收或发布新的 wheel。
当前包版本号不足以区分候选与 `v0.1.0b1`，必须记录精确源码及模块哈希。
发布版固定结果见 [v0.1.0b1 说明](releases/0.1.0b1.md)，当前性能结论与
分层 profile 见[性能报告](performance.md)。当前性能推进只聚焦 GPU：
所测 dense 前向/求导及有效 MPS 配对有局部优势；CUDA batched solve 两轮 AD
p50 为 PyTorch 的 1.887/1.959 倍，是首要性能优化项；同请求 solve profile
指向主机侧 CuPy CUDA 回调/提交，非 CPU solve 回退。MPS 旧 QR 持有链复现已闭合，
插桩与温态未插桩补测各自通过，仍需扩展规模/启动验证并保留 R1 超时。
CPU 性能扫描暂缓，正确性回归要求不变；不能声明 GPU 主要功能普遍快于 PyTorch。

## 范围与职责

插件实现 TensorNetwork `AbstractBackend` 和 TensorCircuit `ExtendedBackend`，
不重新实现线路类。以公共 API 合同和真实量子工作流为准，阶段性对标
`PyTorchBackend` 的已有实现；不复制参考后端已确认的数值或合同错误。

- 插件负责适配、可微原语组合、明确拒绝不支持的路径及差分测试。
- Jittor 核心负责 dtype、计算图、batching rule、kernel、设备和存储生命周期。
  范围小且能独立验证的修补可本地处理；跨层状态、存储体系等较大改动记录到
  [core-gaps](jittor-core-gaps.md)，等待上游。
- TensorCircuit-NG 保留线路、gate、expectation 和 contraction 实现；
  TensorNetwork-NG 为直接依赖，不维护单独 fork。

`_gmres`、`cholesky`、`eigs`、`eigsh`、`schur`、`special_jv` 在当前
PyTorchBackend 也没有具体实现，保留为 missing，但不阻塞本阶段对标。

## 固定基线

以下区分已完成双端全量的历史组合与完成本轮 CPU 全量及 CUDA 定向的新候选，不表示新 wheel 已验收，也不代表之后的上游提交。

| 组件 | 固定版本 / 来源 |
| --- | --- |
| 插件性能/边界冻结快照 | `0feb7324f51bfe7234dcacbc57c49e4ccd673e35`；`backend.py` SHA256 为 `86cef49700c6ec88e8ae0bb62c5261a2894e656f70390ebcc1bd5d1736a2b64d`；保留等 batch matmul、shape metadata 和 CUDA-only 收缩计划缓存，原性能证据固定于此 |
| 插件收尾正确性快照 | `backend.py` SHA256 `09cf208cd37782364104283c4537dd288c1011e3a4a0deb6345e845ddcea8571`；仅注释/docstring 与 DLPack 拒绝提示变化，另更新测试/工具/文档；不重标旧性能来源 |
| 插件已验收对照 | 不含 CUDA-only 缓存的 `backend.py` SHA256 `558b52a3d78647ae8798ffe043df438000a903423cc44dc8686690c4b38cb78f`；历史 QR 候选、该快照及后续候选各保留自己的源码与证据 |
| 已发布插件 | `v0.1.0b1` wheel；本轮源码候选尚未发布，不混用验收结论 |
| Jittor 已完成全量组合 | `2.0.0`；`8657475f510f28a3157d1316b8132b905a081037`，tree `aac8abdcf21fb2ee02d769582a3218d980f7d3f0` |
| Jittor 本轮候选 | `514flowey/jittor:fix-flaw`；`b930ee102a6722b2cd3024bef1a6b58e0bf54701`，tree `971f5612e5ce7e55eee545cff39d2717e61f3d23`；包版本同为 `2.0.0`，不能据版本号混用验收结果 |
| Jittor 上游关系 | `8657475f`、`81d0bdf2` 均为 `b930ee102` 的祖先，无需补 cherry-pick；保留此前优化及修复，不把“源码包含”替代功能验收 |
| TensorCircuit-NG | `e606e50b3b692315ea67f8c9da0378094570e77c`；用户文档改动仍仅在本地 |
| 依赖与参考 | Python 3.11.13、NumPy 1.26.4、SciPy 1.17.1、TensorNetwork-NG 0.5.1；独立 PyTorch 2.5.1+cpu 与 2.5.1+cu121 |
| CUDA 验证环境 | CUDA 12.2.140、cuDNN 8、CuPy 13.6.0、NVIDIA L20Z；实际编译目标 sm90；物理设备标识随验收快照归档 |
| CUDA 性能参考 | 独立真实 PyTorch CUDA 环境，使用 wheel 的 CUDA 12.1/cuDNN 9.1；同一物理 GPU、关闭 TF32，不混入 Jittor toolkit |

旧全量基线固定在隔离 worktree `jittor-lab/worktrees/p3-20261027-jittor`，
Python 环境位于 `/tmp/jttc-p3-lab-20261027.t8BDQQ/_state/venv`；
CPU oracle 使用同一隔离目录的 `_state/torch-reference`，Jittor 与 PyTorch 不同进程。
CPU/CUDA 的单元验证和正式性能缓存分开；Jittor CPU 保持 `JT_BUILD_USE_MKL=0`、
`JT_BUILD_USE_BLAS=1`。原有 beta/共用环境未替换，主目录分支切换不改变安装来源。

本轮候选位于 `jittor-lab/worktrees/fix-flaw-20261031`，独立 Python 为
`/tmp/jttc-fix-flaw-20261031.Lu4gnM/venv/bin/python`；仍使用独立真实 CPU/CUDA
PyTorch oracle，精确路径与来源见验证附件。没有切换主目录 Jittor 的分支或共用安装。

源码回归显式选择插件 checkout，记录环境、来源和冻结哈希；wheel 验收则需清除
`PYTHONPATH` 并核对 site-packages 来源，两者不能混记。
通用安装和 profile 配置见[安装指南](installation.md)。旧完整验收的原始证据位于
共同父目录 `jittor-lab/_state/p3-cuda-contraction-20261028.P640as/`；
既有快照保留原来源，索引见文末，不覆盖或复用旧验收结论。

## 当前验收

### 新核心 `b930ee102`：定向验证与 GPU 性能

| 验收项 | 本轮状态 |
| --- | --- |
| 原生 QR 生命周期 | CUDA complex64 16 轮无旧图累积，每轮 live_ops 为 0；不含插件/TC |
| 插件 linalg/MPS 定向 | CUDA 48 passed，无 skip/xfail；完整值、梯度及实际设备门禁通过 |
| 上游相关定向 | CUDA 150 passed、160 deselected；不是完整 core tier |
| execute 内同步后的高阶 AD | CPU/CUDA 各 16/16 前向、一阶与二阶通过；CPU AD 边界另有 23 passed，不累加为全量套件 |
| callback 异常重试 | 同一预建 loss 的最小反向重试及异常后普通求导通过；不等于 opaque callback 高阶 AD 已实现 |
| 原计划正式 GPU 性能 | 两轮 10 对中 9 对通过；R1 n4 MPS worker 900 秒超时，保留未比较与缺失阶段证据 |
| 插桩 MPS 长循环 | n4/n12 各 204 次调用通过完整门禁；executor 增量恒为 39/269，结束后首次完整 GC 均归零 |
| 未插桩 MPS 补测 | n4/n12 各 200 个样本通过完整数值、来源与设备门禁，p50 J/T 为 0.522/0.601；独立温态补测，不覆盖原超时或两轮表 |
| 同请求 solve profile | 两模式各 10 步，最终完整值及两路梯度对 GPU Torch 通过；native trace 未截断，CuPy CUDA 回调占 operator-host 83.8%，device busy 占插桩 wall 11.0%，不是新的速度比 |
| 原生 pow 边界 | CPU/CUDA 各 58/58 对独立同设备 Torch 的已记录前向/导数差分通过；不是全接口或多 GPU 合同验收 |
| 原生整数零除 | CPU 上游 3 项回归通过，无本轮独立 CPU Torch 零除对照；CUDA 两端三种操作均不抛错，非零分母处相同，零分母值不评分 |
| 多 GPU AD placement | 目标 GPU0 / ambient GPU1 的最小标量 grad(x,x) 及三项 sum 控制数值正确却将梯度分配在 GPU1；Torch 均在 GPU0，普通 ones_like 控制通过，详见 §3.20 |
| 近非零谱隙与混合 capture | 已确认静默错梯度，按 P1 保留；谱探针 completed 不计作数值通过，详见 §3.19/§3.9 |
| 收尾插件定向（09cf208c） | DLPack CPU 27 passed、CUDA 26 passed/1 strict xfail；CUDA MPS sampling 3 passed；CuPy producer 负 stride 的严格 xfail 保留，不算通过 |
| 工具与静态检查 | 框架无关 harness/profile/capability 204 passed；Black、mypy、capability check、diff check 均通过；能力评级/优先级/计数不变 |
| 新核心完整 CPU（09cf208c） | 1195 passed、8 个 CUDA 专用 skip、4 warnings，pytest 4079.88 秒；退出 0、无 timeout、来源前后相同，不是拼接定向通过数 |
| 新核心完整 CUDA/core tier、wheel | 尚未完成；CPU 全量及 CUDA 定向通过不能覆盖三项 P1 独立反例或升级 beta 声明 |

当前已完成项的来源前后检查通过；完整数值、原始超时与诊断证据见
[本轮报告](results/2026-10-31-fix-flaw-verification/README.md)。插桩日志可能改变对象分配和 GC 节奏，
不能独立证明默认未插桩长跑稳定；原生 QR 复现闭合也不等于全局 live_ops
阈值或任意 Function 的生命周期问题全部解决。上一候选的旧失败不作为当前
缺口重复列出，活动边界按本轮复验更新 [core-gaps](jittor-core-gaps.md)。

### 已完成全量的组合：`86cef497` + 核心 `8657475f`

以下结果仅属于这个固定组合，不是后续 `fix-flaw` 候选的全量验收：

| 验收项 | 当前状态 |
| --- | --- |
| 新增路由、缓存与 placement 定向 | 最终 20 项在 CPU/CUDA 各 20 passed；保留值、真实设备及梯度检查 |
| 两轮 CUDA 性能与数值 | 六工作流共 24 组真实 oracle、12 组直接 A/B 通过各自门禁；源码稳定 |
| 完整 CPU/CUDA 源码回归 | CPU 1183 passed、8 skipped；CUDA 1190 passed、1 个既有 strict xfail；双端均为 1191 节点，来源无漂移 |
| CPU 性能比较 | 本轮未运行；保留原生 planner 不等于已证明零开销 |
| 静态与来源检查 | Black 60 个文件、mypy 5 个源文件、capability check、diff check 通过；双端 done 的 issues 均为空 |
| 新 wheel 构建与独立安装 | 未执行，仍未发布新版本 |

节点审计确认双端同序，旧 1171 项全部保留、新增 20 项、无删除；8 个 CPU
skip 在 CUDA 全部通过，没有新增 skip/xfail。机器可读证据见
[当前审计汇总](results/2026-10-28-cuda-contraction-planning/summary.json)。

该组合 n6 求导两轮有收益，n12 求导第二轮及部分尾延迟有回退；按 CUDA-only
有限范围保留当前实现，不宣称普遍加速。strict xfail 对应已有 CuPy 13.6.0
负 stride 导出问题，不算功能通过；8 个 CPU skip 需要 CUDA 环境。
完整值、原始计时、前期测试失败及修正原因见
[当前试验报告](results/2026-10-28-cuda-contraction-planning/README.md)。
未修改 Jittor 核心，不改变既有 matmul 布局/transpose AD 保护，
不以局部提速或旧快照通过数代替本轮完整验收。

历史来源分开保留：[metadata/matmul 基线](results/2026-10-28-plugin-optimization/README.md)、
[已撤回全局缓存](results/2026-10-28-contraction-planning/README.md)、
[更早的广覆盖/QR 试验](results/2026-10-28-p3-performance/README.md)。
各自的节点、失败与性能只属于各自快照，不能重新标为当前源码。

持续回归范围包括四类基础线路、测量/采样、一阶 AD、真实设备迁移和 complex64 eager：

- Circuit 的常用门、state/expectation、实标量损失及一阶梯度。
- DMCircuit 的非平凡混态输入、常见噪声通道及噪声参数梯度。
- MPSCircuit 的 state、最大 rank 与绝对/相对误差组合截断、稳定 rank 梯度；
  CUDA 测量/采样保留 2/3/5 比特重复 lazy 构图、概率和真实设备检查，无逐索引同步。
- U1Circuit 的常用守恒门、to-dense、expectation、梯度及保持粒子数的采样。
- 多参数/pytree/alias 求导、SGD/Adam 独立快照、随机状态恢复和设备合同的既有回归。

定向高阶测试包含良态 linalg/HVP，但不覆盖任意退化谱、callback、变换组合或完整
complex128 profile。详细使用边界见[使用指南](usage.md)，未解决核心问题只在
[core-gaps](jittor-core-gaps.md)维护；通用高阶 AD 等边界不包含在基础 beta 声明中。

能力矩阵覆盖 180 项，逐项范围以[生成矩阵](backend-capabilities.md)为准。
CPU complex64 仍为 51 verified-pass、40 partial、16 functional-fallback、
67 unverified、6 missing；本轮更新证据与边界说明，不自动提升评级。
新核心不会自动提升接口状态；完成对应 dtype、shape、batch、gradient、device
及异常合同验证后，再更新 overrides 与评估元信息。
能力评估元信息仍对应旧核心上的既有评估；本轮新候选验证单独记录，不自动改写评估基线或提升未测范围。

## 下一步优先级

1. **先关闭新候选的 P1 正确性缺口。** 默认 eigh/SVD 的近非零谱隙
   向量相关梯度/HVP 截断优先；CUDA complex64 的相位不变投影损失已出现前向
   正确而梯度/HVP 全零，见 [§3.19](jittor-core-gaps.md#319-小但非零谱间隙被阈值截断的梯度边界)。
   随后补齐 capture_step 混合外部 AD 的安全拒绝：普通分支不能掩盖捕获分支
   丢失的梯度，见 [§3.9](jittor-core-gaps.md#39-capture_step-混合路径静默丢失捕获分支梯度)。
   多 GPU 常量导数还需保持目标设备，不能以数值相同掩盖实际 allocation 不符，
   见 [§3.20](jittor-core-gaps.md#320-多-gpu-常量导数的-placement-丢失)；最小标量 grad(x,x)
   及三项 sum 控制已复现，不要求出现 pow，普通 ones_like 控制则正确；不泛化为所有跨卡路径失败。
   同设备 CPU/CUDA pow 各 58 项通过与此分开记录。同步 saved-input、最小 callback 重试
   及 DLPack 的有界复验和本轮完整 CPU 回归已完成；先修复上述 P1，再补完整 CUDA/core tier
   及必要的双端回归，之后才决定替换开发/发布基线。
   新候选尚未采用为完整验收基线；矩阵的旧 `8657475f` assessment 不自动沿用，
   本轮只修订证据边界，不自动升级或降级。通用 callback 高阶等未实现合同仍按
   [core-gaps](jittor-core-gaps.md)保留；旧 transpose、一般复数 pow kernel 及已闭合
   QR 复现不继续列作等待实现。插件守护的放开另做集成回归和固定核心 A/B。
2. **GPU 性能优化与稳定性。** 优先定位并优化 CUDA batched solve；两轮正式 AD
   p50 为 PyTorch 的 1.887/1.959 倍，p90、均值和最大值也较慢。同输入
   Python/native profile 确认 batch 仍走 CuPy CUDA，主机回调/提交占主导；
   原生 batch 扩围与重复布局/状态同步优化优先，但保留两路梯度、高阶连接及错误检查。
   MPS 的旧原生 QR 残留复现已闭合，n4/n12 各 204 次插桩调用未出现 executor 膨胀，
   各 200 个未插桩样本也通过；继续扩展规模/启动验证，保留并定位 R1 900 秒超时。
   不以逐步 GC、提高阈值、减少同步或缩减 AD 合同换取速度。CPU 性能暂缓，
   CPU 正确性仍是运行时改动的回归门禁。
3. **插件集成与性能扩围。** 当前 CUDA-only 缓存在旧核心上已完成双端完整回归并按
   有限范围保留；继续跟踪已有 A/B 的尾延迟反例，补更多形状和长循环对照。
   按[性能计划](performance.md#3-优化顺序与责任划分)继续推进安全批量集成及构图开销。
   优先另测批量 Pauli 测量、显式 native batching 与内部 AD capture；现有
   `expectation_ps(reuse=True)` 已复用 state，不把它当作新增优化。
   native `vmap/vvag` 继续显式 opt-in，与默认 pytree-aware loop 分开报告；
   `capture_step` 先限内部完成 AD 的确定性整步，不接成通用 `K.jit`；
   显式 placement 已有核心能力，下一步验证插件创建、复制、算术输出和 AD
   的逻辑归属与实际驻留。默认 loop、NumPy RNG、eager jit 不自动切换。
   正式性能数字及适用形状写入[性能报告](performance.md)，不使用预热或并发诊断代替计时。
4. **语义扩围。** 从 `convert_to_tensor/cast/item`、tree 往返和 `cond/switch` eager
   合同继续补测试；再扩展 complex128、复杂 Jacobian/Hessian、退化 linalg、
   optimizer 大参数组/快照、sparse 空输入和跨设备互操作。未测项目不自动列为核心缺陷。
5. **TensorCircuit 文档交付收口。** 既有上手示例已在旧独立 beta 环境验证，源码仍按约定
   仅保留本地，未推送或上线；全站严格构建尚未通过。按新核心更新相关设备/性能边界后
   复验示例，再单独确认提交和发布范围。本轮仅推送插件仓库文档与验证附件。

已有可运行路径可以继续推进，不必整体等待 Jittor。任何优化都先明确支持条件与回退
边界，再证明数值和性能收益；小矩阵提速不能外推为 VQE 或 CUDA 整体加速。

## TensorCircuit-NG 文档交付

截至 2026-10-31，`docs/source/jittor.rst`、backend API 页面及相关导航的既有改动
仍仅在本地，未推送或发布；沿用上游英文 RST 格式，未修改 TensorCircuit 运行时代码。
下列示例/构建结果属于旧独立 beta 环境，不自动升级为本轮新核心的文档验收。

2026-10-16 使用独立 beta wheel 环境执行实际 RST 中的具名代码块：CPU 6 个代码块、
15 项检查，CUDA 7 个代码块、17 项检查，均通过。覆盖 Bell 态、解析梯度、完整批量
值/梯度、采样重放、MPS 截断和 host fetch 前真实设备；不替代后端全量验收。

独立 Sphinx 9.0.4 文档环境禁用 Notebook 执行，以相同严格参数构建原版和修改版。
两者均有 6095 WARNING、57 ERROR 并退出 1；归一化后诊断一致、增量为零，新页面
与导航有效。因此结论仅为“示例通过、增量无新增诊断”，不是全站严格构建通过。
后续需明确处理或隔离既有构建问题，再按单独授权提交和发布 TensorCircuit 文档。

## 验证与维护

Jittor 与真实 PyTorch 必须在独立解释器运行，通过 JSON/禁用 pickle 的 NPZ 交换。
随机分布不比较跨框架同 seed 的逐元素序列；分别检查各自重放、支撑集和统计分布。
测试使用 `jittorb`/`jittor_device` fixture，设备断言放在 host fetch 前。

以下通用命令只适用于已核对依赖来源的开发环境；本轮隔离验收使用上述固定 worktree、
独立环境与归档中的验证 driver，不通过切换共享环境冒充固定基线。
不同 profile 的首次导入和编译串行进行，正式计时与数值测试/预热错开：

```bash
bash scripts/setup_torch_reference.sh
export JT_BUILD_USE_MKL=0
export JT_BUILD_USE_BLAS=1
source scripts/activate_cpu.sh
python -m pytest -q --jittor-device=cpu
python example.py

source scripts/activate_gpu_jtcuda.sh
CUDA_VISIBLE_DEVICES=0 python -c 'import jittor; import pytest; raise SystemExit(pytest.main(["-q", "tests", "--jittor-device=cuda"]))'

black --check src tests example.py tools
mypy src
python tools/backend_capabilities.py check
git diff --check
```

先跑受影响的定向差分，再跑完整 CPU；涉及构图、AD、设备、batching 或生命周期时，
重跑完整 CUDA。检查完成标记、退出码、节点集合和 skip/xfail 原因，不把编译等待、
中断或缺少 oracle 算通过。保留既有测试，不放宽容差换取速度。

能力状态只编辑 `backend-capabilities.overrides.toml` 后运行
`python tools/backend_capabilities.py generate` 和 `check`，不手改生成文件。
更新评估元信息时同步生成器；已解决问题从 core-gaps 删除，证据保留在回归测试、
对应提交和实验归档中，不再向本计划追加历史流水账。

## 工作区与证据

插件开发仍在共同父目录下的 `jittor-tensorcircuit`，分支为
`xiahzuo/jittor-backend-p3`。本轮 Jittor 核心固定于
`jittor-lab/worktrees/fix-flaw-20261031`；旧 `fix-flaw-20261030` 与 `p3-20261027-jittor` 保留各自基线，
`p3-plugin-ab-6c0b` 是精确旧插件的
只读 A/B 对照，不是第二套待发布项目。旧 integration-plugin 仅保留历史验收用途。
CUDA-only 批次的正式计时与回归已串行完成，公开汇总随源码归档。
所有批次保留原冻结来源；报告中的提交/推送状态描述指测量时点，
不因后续源码提交而改写历史附件或源码哈希。
主目录切换分支不自动切换已安装的 Jittor 核心，运行前仍需核对上述依赖基线。
不要上传虚拟环境、编译缓存或原始运行目录。

以下证据保存在开发工作区的共同父目录中，未随仓库分发：

| 归档目录 | 内容 |
| --- | --- |
| `jittor-lab/_state/fix-flaw-20261031.Zlx0p4/` | 当前 b930 候选的定向、GPU 正式计时及生命周期诊断；公开范围见 `docs/results/2026-10-31-fix-flaw-verification/` |
| `jittor-lab/_state/fix-flaw-20261030.IkDZJJ/` | 上一候选 81 的定向、原生边界与代表性性能；公开复现及汇总见 `docs/results/2026-10-30-fix-flaw-verification/` |
| `jittor-lab/_state/tensorcircuit-beta-20261015/` | beta 源码、官方 core、独立 wheel 验收与完整性检查 |
| `jittor-lab/_state/tensorcircuit-docs-perf-20261016/` | TC 文档示例/构建、发布 wheel 性能基线、capture 探针 |
| `jittor-lab/_state/tensorcircuit-plugin-perf-20261016/` | `02c68b1` 性能对照、CPU/CUDA 全量、转置 AD 复现及源码哈希 |
| `jittor-lab/_state/tensorcircuit-p3-perf-20261017/` | 旧基线包装复用对照、性能比较、CUDA oracle、927 节点 CPU/CUDA 全量与完整性审计 |
| `jittor-lab/_state/tensorcircuit-p3-20261027/` | 新核心探针、QR 候选、广覆盖性能与 MPS 诊断；详见 `docs/results/2026-10-28-p3-performance/` |
| `jittor-lab/_state/p3-plugin-opt-20261028.4Y8DVt/` | `558b52a3` 的 metadata/matmul 优化、独立回归与分层 profile；详见 `docs/results/2026-10-28-plugin-optimization/` |
| `jittor-lab/_state/p3-contraction-opt-20261028.XsvXQa/` | `9e53d77f` 全局缓存候选、撤回与恢复复验；详见 `docs/results/2026-10-28-contraction-planning/` |
| `jittor-lab/_state/p3-cuda-contraction-20261028.P640as/` | `86cef497` CUDA-only 规划缓存：双端定向、两轮 CUDA A/B 与双端全量回归；详见 `docs/results/2026-10-28-cuda-contraction-planning/` |

旧阶段日志从活动文档中移除，仍可通过 Git 历史和既有归档追溯；不将旧失败或旧 skip
当作当前状态，也不删除原始实验材料。
