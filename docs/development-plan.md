# Jittor TensorCircuit 开发计划

更新日期：2026-11-01。本文维护当前基线、验收范围与下一步工作，不再逐批追加开发日志。

## 当前阶段

基础 eager complex64 CPU/CUDA beta 已通过功能和插件 wheel 安装验收，发布版本为
`v0.1.0b1`。当前处于第三阶段（阶段 C / P3）：正确性约束下的性能优化，
同时补齐用户文档和接口边界测试。前两阶段的回归要求继续作为每项优化的前置条件。

本轮测试冻结于插件 `70fe430d`、`backend.py` SHA256 前缀 `09cf208c`，
保留等 batch matmul、shape metadata、AD 包装复用及 CUDA-only 不可变收缩计划缓存。
CPU 保留原生 planner；QR 原生满秩/秩亏分流、布局、实际 transpose operand AD
与仅一阶边界保护不变。旧核心上的优化收益和全量验收按原来源保留，不转记为新核心结果。

当前候选为 `fix-flaw@d373fc34b`。已完成旧固定谱隙清零反例、capture direct/mixed
外部 AD 安全拒绝、双方向五类原生 AD placement 和原生 batch solve 的有界复验；
具体范围见[当前验收](#当前验收)及[11-01 报告](results/2026-11-01-fix-flaw-verification/README.md)。
GPU 正式两轮已完成：10 个配对中 9 passed、1 worker timeout，汇总无全局问题；
同请求 solve 的 Python/native profile 均通过独立门禁。当前完整 CPU/CUDA、完整
core tier 与新 wheel 验收尚未执行，不能沿用旧候选的完整套件或安装验收结论。

旧候选结果归档于 [b930 / 10-31 报告](results/2026-10-31-fix-flaw-verification/README.md)及
[81 / 10-30 报告](results/2026-10-30-fix-flaw-verification/README.md)；b930 R1 n4 MPS 的
900 秒 worker 超时仍保留，不以新补测覆盖或反推旧阶段。

`514flowey/jittor-backend-fix` 的改动已选择性适配，不是整个分支原样合并；
署名与未采用候选的说明见[合入边界](performance.md#82-选择性合入及被拒绝的候选)。

旧三项 P1 反例及原生 batch solve 的性能缺口已在所测范围闭环，不再作为当前待修复项。
仍需界定旋转/批量及 complex128 近重谱的精度边界，见
[P2 §3.21](jittor-core-gaps.md#spectral-near-degenerate-precision)；
四个对角解析控制通过不等于所有谱探针数值通过。capture 安全拒绝不是通用外部 AD，
双方向五类 placement 控制也不替代所有多 GPU/stream/interop 组合验收。

本轮交付为新核心定向验证、GPU 性能复验与文档更新；P3 开发源码尚未构建、
安装验收或发布新的 wheel。包版本号不足以区分候选与 `v0.1.0b1`，
必须记录精确源码及模块哈希。发布版固定结果见 [v0.1.0b1 说明](releases/0.1.0b1.md)。

性能推进只聚焦 GPU：d373 的原生 CUDA batch solve 及一阶前向解复用已完成同请求
两轮计时和 profile 核验。以下为所测工作负载的稳态 p50 耗时比 Jittor/PyTorch，
小于 1 表示 Jittor 较快；不含启动成本，也不外推任意形状或全流程收益。

| 工作负载 | R1 | R2 |
| --- | ---: | ---: |
| n12/d4 dense 前向 | 0.900746 | 0.955531 |
| 同线路 value-and-grad | 0.604526 | 0.626201 |
| batch4×32×32 solve value-and-grad | 0.551874 | 0.467071 |
| n4/d2 MPS value-and-grad | worker 超时，未比较 | 0.513742 |
| n12/d4 MPS value-and-grad | 0.569380 | 0.541307 |

旧 b930 的 solve AD p50 为 PyTorch 的 1.887/1.959 倍，CuPy 主机回调/提交归因
仅适用于旧路径；旧 dense/MPS 的局部优势同样不改标为当前结果。
本轮 R1 n4 MPS 的最后日志已进入末尾 dense 验证，尚未结束即触及整个 worker 的
900 秒时限；R2 通过不覆盖该失败。启动与末尾验证成本尚未完整定位，不能将该超时
直接归为启动、死锁或旧生命周期缺陷，也不据源码修复关闭任意规模风险。
CPU 性能扫描暂缓，正确性回归要求不变；当前结论和原始证据统一见[性能报告](performance.md)。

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

以下区分当前 d373 定向验证、b930 历史性能/CPU 全量与更早完成双端全量的组合。任何一组都不代替当前完整 CPU/CUDA、core tier 或新 wheel 验收。

| 组件 | 固定版本 / 来源 |
| --- | --- |
| 当前插件冻结快照 | `70fe430da24530f0b204c32137460a4f3573a1b3`，tree `c8954337de260ce8e912af188048e088a708866d`；`backend.py` SHA256 `09cf208cd37782364104283c4537dd288c1011e3a4a0deb6345e845ddcea8571`；冻结的文档/能力元信息 dirty 状态另随回执记录 |
| b930 历史性能快照 | `0feb7324f51bfe7234dcacbc57c49e4ccd673e35`；`backend.py` SHA256 `86cef49700c6ec88e8ae0bb62c5261a2894e656f70390ebcc1bd5d1736a2b64d`；旧性能证据固定于此，不因数学路径一致而重标 |
| b930 收尾正确性快照 | `backend.py` 为 `09cf208c`，相对 `86cef497` 仅注释/docstring 与 DLPack 拒绝提示变化；另更新测试/工具/文档，CPU 1195 项通过属于该历史组合 |
| 插件已验收对照 | 不含 CUDA-only 缓存的 `backend.py` SHA256 `558b52a3d78647ae8798ffe043df438000a903423cc44dc8686690c4b38cb78f`；历史 QR 候选、该快照及后续候选各保留自己的源码与证据 |
| 已发布插件 | `v0.1.0b1` wheel；本轮源码候选尚未发布，不混用验收结论 |
| Jittor 已完成全量组合 | `2.0.0`；`8657475f510f28a3157d1316b8132b905a081037`，tree `aac8abdcf21fb2ee02d769582a3218d980f7d3f0` |
| Jittor 本轮候选 | `514flowey/jittor:fix-flaw`；`d373fc34b4a1ad692d43ef104a4ebd9a501279f7`，tree `c2cc198c6518a5f8eff451b7b96bca3d009f6010`；包版本仍为 `2.0.0`，不能据版本号混用验收结果 |
| Jittor 历史候选 | `b930ee102a6722b2cd3024bef1a6b58e0bf54701`，tree `971f5612e5ce7e55eee545cff39d2717e61f3d23`；更早 `81d0bdf2` / `8657475f` 也各保留原结果，源码包含旧修复不替代当前验收 |
| TensorCircuit-NG | `e606e50b3b692315ea67f8c9da0378094570e77c`；用户文档改动仍仅在本地 |
| 依赖与参考 | Python 3.11.13、NumPy 1.26.4、SciPy 1.17.1、TensorNetwork-NG 0.5.1；独立 PyTorch 2.5.1+cpu 与 2.5.1+cu121 |
| CUDA 验证环境 | CUDA 12.2.140、cuDNN 8、CuPy 13.6.0、NVIDIA L20Z；实际编译目标 sm90；物理设备标识随验收快照归档 |
| CUDA 性能参考 | 独立真实 PyTorch CUDA 环境，使用 wheel 的 CUDA 12.1/cuDNN 9.1；同一物理 GPU、关闭 TF32，不混入 Jittor toolkit |

旧全量基线固定在隔离 worktree `jittor-lab/worktrees/p3-20261027-jittor`，
Python 环境位于 `/tmp/jttc-p3-lab-20261027.t8BDQQ/_state/venv`；
CPU oracle 使用同一隔离目录的 `_state/torch-reference`，Jittor 与 PyTorch 不同进程。
CPU/CUDA 的单元验证和正式性能缓存分开；Jittor CPU 保持 `JT_BUILD_USE_MKL=0`、
`JT_BUILD_USE_BLAS=1`。原有 beta/共用环境未替换，主目录分支切换不改变安装来源。

本轮数值回归沿用 `/tmp/jttc-fix-flaw-20261031.Lu4gnM/venv/bin/python`，
以 `PYTHONPATH` 选择 `jittor-lab/worktrees/fix-flaw-20261101` 并核对实际模块来源，
使用本轮独立缓存。正式性能及 profile 则使用
`/tmp/jttc-fix-flaw-20261101.5msCgF/performance-venv/bin/python`：依赖版本相同，
新核心、插件与 TensorCircuit-NG 均 editable 安装；清除 `PYTHONPATH` 后的模块 spec
仍指向新核心。这是源码环境，不是 wheel 验收；旧数值解释器及共用安装未改装，
PyTorch oracle 仍在独立解释器运行，具体来源见[本轮报告](results/2026-11-01-fix-flaw-verification/README.md)。

首次正式计时因 worker 清除 `PYTHONPATH` 后导入旧 editable，在 setup 阶段人工中止；仅保留为[报告中的 rejected 记录](results/2026-11-01-fix-flaw-verification/README.md#一次被拒绝的环境启动)，不是 900 秒超时或核心缺口。

源码回归显式选择插件 checkout，记录环境、来源和冻结哈希；wheel 验收则需清除
`PYTHONPATH` 并核对 site-packages 来源，两者不能混记。
通用安装和 profile 配置见[安装指南](installation.md)。旧完整验收的原始证据位于
共同父目录 `jittor-lab/_state/p3-cuda-contraction-20261028.P640as/`；
既有快照保留原来源，索引见文末，不覆盖或复用旧验收结论。

## 当前验收

### 当前核心 `d373fc34b`：定向验证与正式性能

| 验收项 | 本轮状态与范围 |
| --- | --- |
| capture 安全拒绝 | direct/mixed 两类、`record=False`，实际捕获/重放后的四次外部 AD 均明确拒绝；eager 梯度和前向值正确，不实现通用外部 AD |
| 原生 AD placement | source/ambient 双方向 × 五类控制，共 10 对独立 Jittor/Torch；完整值、shape/dtype、实际设备与 ambient 保持检查通过，不覆盖任意多 GPU 组合 |
| 近非零谱隙 | 四个 complex64 对角 eigh/SVD 梯度/HVP 解析控制关闭旧清零反例；旋转/批量及 complex128 精度限制见 [§3.21](jittor-core-gaps.md#spectral-near-degenerate-precision)，不将 completed 当作数值通过 |
| 原生 CUDA batch solve | 上游四项定向通过，包含 native 分派、一阶 AD、前向、错误及大矩阵回退选择；n257 仅验证分派，不能写成 n257 数值/性能通过 |
| 插件 CUDA linalg/MPS/DLPack 定向 | linalg 48 passed（1605.57 秒）；DLPack/MPS 29 passed、1 个既有 CuPy strict xfail（117.39 秒），xfail 不计通过 |
| 上游 CUDA 边界/谱/solve/高阶/SGD 定向 | boundaries 7、spectral 55、solve 4、HVP 14、SGD 2 passed；solve 4 即上文原生 CUDA batch solve 控制，不重复计数。SGD 节点内部覆盖 CPU/CUDA portable/fused，Torch 参考为 CPU；各组不拼接为完整 core tier |
| 插件 CPU linalg/谱控制 | 与 CUDA 同组插件 linalg 48 passed（597.71 秒）；上游 spectral 55 passed、55 skipped（131.06 秒）。跳过项均为 CUDA 参数：`tests/_helpers/pytest_policy.py` 为该目录所有项自动标记 cpu，使 `-k cpu` 也收集 CUDA 参数，随后由 CPU build fixture 跳过；不是 deselected，也不表示本轮 CUDA 谱控制未测 |
| 正式 GPU 两轮 | 序列 complete；10 个配对中 9 passed、1 worker timeout，`global_issues=[]`；R1 n4 MPS 未比较。保留 first-call、全部样本与各统计量，超时不生成认可比值 |
| 同请求 solve Python/native profile | 两项 passed；完整末步 value/两路梯度与独立 Torch 对齐，实际设备门禁通过。native 的 10 步为 20 次原生 batched solve、0 次 `numpy_code`；不以插桩耗时代替正式速度比 |
| 工具与静态检查 | Black（46 files）、mypy（5 source files）、capability check 与 diff check 通过；122 个本地链接无问题，284 份归档文件哈希核对通过（其中 283 份原始材料逐字节一致）；能力评级、优先级和计数保持不变 |
| 当前完整 CPU/CUDA、完整 core tier、新 wheel | 未执行；本轮定向通过不能作为新完整 beta 验收 |

完整来源、节点、原始失败及当前边界见[11-01 报告](results/2026-11-01-fix-flaw-verification/README.md)。
新 worker 的粗阶段日志只能定位本轮卡在哪一阶段，不能逐阶段重建历史超时，也不替代逐样本机制 trace。

### b930 历史验收（2026-10-31）

`b930ee102` 的 CUDA linalg/MPS 48 passed、上游定向 150 passed、原生 QR 16 轮、
同步 saved-input CPU/CUDA 各 16 项及 pow 各 58 项属于旧候选。
其正式两轮 10 对中 9 对有效，R1 n4 MPS 900 秒超时；n4/n12 各 204 次插桩调用和
各 200 个未插桩样本，以及两个 10-step solve profile 独立通过各自门禁，不覆盖原超时。
收尾 `09cf208c` 的 DLPack CPU 27 passed/CUDA 26 passed 加 1 strict xfail、
CUDA MPS sampling 3 passed、工具 204 passed、四项静态检查和完整 CPU
1195 passed/8 CUDA 专用 skip/4 warnings（4079.88 秒）仍只属于该来源。
当时完整 CUDA/core tier 与 wheel 未完成；旧独立反例保留原始报告，不继续列为当前 P1。
全部证据见[10-31 历史报告](results/2026-10-31-fix-flaw-verification/README.md)。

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

1. **先收口当前正确性范围。** 旧固定谱隙清零、capture 混合外部 AD 漏报和原生
   梯度 placement 反例已在所测范围闭环，不重复列为等待上游修复。
   当前优先界定旋转/批量及 complex128 近重谱精度，见
   [P2 §3.21](jittor-core-gaps.md#spectral-near-degenerate-precision)，
   保留独立解析/Torch 对照和精确重谱的导数约定，不把病态条件或 completed 混为通过。
   完成固定源码定向与必要的完整 CPU/CUDA/core tier 验收后，才决定替换开发/发布基线；
   当前完整套件及新 wheel 尚未执行。capture 集成仍限内部 AD，通用 callback 高阶等
   未实现合同继续列 [core-gaps](jittor-core-gaps.md)。能力评估不因上游修复自动升降级，
   插件守护的放开另做集成回归及固定核心 A/B。
2. **GPU 启动、完整验证与性能扩围。** 正式两轮和同请求 Python/native profile 已完成，
   原生 batch solve 的旧 §3.15 性能缺口在所测 batch4×32×32 范围闭环；继续针对更多
   形状决定布局、状态同步、分配或提交开销的优化责任，不以单一工作负载外推收益。
   旧 b930 solve AD p50 为 PyTorch 的 1.887/1.959 倍、三次 CuPy solve 的 profile
   仅作历史定位；不能改标为 d373 或直接相除推导某一上游提交的加速倍数。
   旧 MPS n4/n12 的各 204 次插桩调用及各 200 个未插桩样本保留原来源，
   旧 R1 900 秒 worker 超时不被覆盖。本轮 R1 n4 同样超时，已完成采样及输出验证，
   最后停在 dense 验证阶段；须将启动成本与末尾验证分别定位，不能据日志反推旧超时
   同因或关闭全局 live_ops 阈值的所有规模风险。R2 成功不替代缺失的 R1 完整结果。
   不以逐步 GC、提高阈值、减少同步或缩减 AD 合同换取速度。
   CPU 性能暂缓，CPU 正确性仍是运行时改动的回归门禁。
3. **插件集成与性能扩围。** 当前 CUDA-only 缓存在旧核心上已完成双端完整回归并按
   有限范围保留；继续跟踪已有 A/B 的尾延迟反例，补更多形状和长循环对照。
   按[性能计划](performance.md#3-优化顺序与责任划分)继续推进安全批量集成及构图开销。
   优先另测批量 Pauli 测量、显式 native batching 与内部 AD capture；现有
   `expectation_ps(reuse=True)` 已复用 state，不把它当作新增优化。
   native `vmap/vvag` 继续显式 opt-in，与默认 pytree-aware loop 分开报告；
   `capture_step` 先限内部完成 AD 的确定性整步，不接成通用 `K.jit`；
   双方向五类原生 AD placement 控制已通过；下一步仍需独立验证插件创建、复制、
   算术输出和 AD 的逻辑归属与实际驻留，不把集成待办称为已复现核心失败。
   默认 loop、NumPy RNG、eager jit 不自动切换。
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

截至 2026-11-01，`docs/source/jittor.rst`、backend API 页面及相关导航的既有改动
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
`jittor-lab/worktrees/fix-flaw-20261101`；旧 `fix-flaw-20261031`、`fix-flaw-20261030` 与 `p3-20261027-jittor` 保留各自基线，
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
| `jittor-lab/_state/fix-flaw-20261101.UAEpCv/` | 当前 d373 候选的定向与 GPU 性能复验；已完成范围及未完成项见 `docs/results/2026-11-01-fix-flaw-verification/` |
| `jittor-lab/_state/fix-flaw-20261031.Zlx0p4/` | 历史 b930 定向、GPU 正式计时及生命周期诊断；公开范围见 `docs/results/2026-10-31-fix-flaw-verification/` |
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
