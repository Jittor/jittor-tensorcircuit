# Jittor TensorCircuit 开发计划

更新日期：2026-11-15。本文维护当前基线、验收范围与下一步工作，不再逐批追加开发日志。

## 当前阶段

基础 eager complex64 CPU/CUDA beta 已通过功能和插件 wheel 安装验收，发布版本为
`v0.1.0b1`。当前处于第三阶段（阶段 C / P3）：正确性约束下的性能优化，
同时补齐用户文档和接口边界测试。前两阶段的回归要求继续作为每项优化的前置条件。

本轮同步上游并开展有限重点复验：Jittor `quantum-core-compat@c23193fd7`
（2.0.2）、TensorCircuit-NG `85b41063`（1.10.0）、TensorNetwork-NG 0.5.4。
所选 CPU 插件 49 项、核心机制 9 项及 CUDA 42 项重点测试已通过，
一个近简并 SVD 旧最小反例的误差明显改善，但精度合同仍保留边界。本轮不跑全套，不构建或发布新 wheel，
随后补了 scan/eigh 四项 GPU 小范围复测，8/8 配对通过原数值门槛，
scan 前向与 eigh 前向/AD 仍落后，见[性能报告](performance.md)。
最近完整源码回归仍属于 11-03 的旧依赖组合，不能转记为
新组合通过。11-15 修复了四后端基准中发现的 shape 元数据 host 同步，并随核心
`52571d644` 修复 capture 回放读取上一次回放派生输入的静默错误；本插件源码的 CPU
全量为 1537 passed、59 skipped，范围见[11-15 报告](results/2026-11-15-benchmark-fixes/README.md)。上游已有实现与本地实测分开记录，未完成复验的核心条目继续保留。

### 11-03 历史源码收尾

该批 P3 插件收尾基于 `ef66b6c`，实际源码身份为 `ef66b6cb38bee75a57e4ccd503a5c04b0bcb5a33` 加归档源码补丁（逐文件哈希与可重建补丁见 11-03 报告），
`backend.py` SHA256 为 `6d27bd994da7fec121683087d793184385e0dbe8150a09cfecf88dd99f2f8a2a`；Jittor 固定 `fix-flaw@d373fc34b`。
保留等 batch matmul、shape metadata、AD 包装复用及 CUDA-only 不可变收缩计划缓存。
CPU 保留原生 planner；QR 原生满秩/秩亏分流、布局、实际 transpose operand AD
与仅一阶边界保护不变。旧核心上的优化收益和全量验收按原来源保留，不转记为新核心结果。

该批已落地原生 scan、显式 native batching 的内部 AD/alias 隔离、确定性内部
AD capture 及其输入/随机拒绝保护，并补齐设备、eager 与有界增强语义测试。
默认 loop、NumPy RNG、eager jit 均未自动切换。最终源码验收、GPU 性能与文档
示例结果见[当前验收](#当前验收)及[11-03 报告](results/2026-11-03-plugin-closeout/README.md)。
这不是完整 complex128、通用 capture 外部 AD 或任意变换组合的支持声明。

随后对同一 `6d27bd99` 基线补齐 12 份 Python/native profile 和短 scan
交叉点，完整数值/设备/来源审计通过，见[性能复审](results/2026-11-03-plugin-performance-review/README.md)。
该追加诊断不产生新 PyTorch 速度比，不覆盖后来候选的正确性或性能，
也不改变本页原完整回归的源码身份与计数。
额外窄 Tensor 包装/投影组合候选虽然通过定向与 A/B 数值门禁，但性能
不足以接受组合 runtime 变更；当时保留已全量验收的 `6d27bd99` 主仓基线，
并保留负结果，不据此宣称插件没有进一步优化余地。

11-01 使用同一核心、旧插件 `70fe430d` / `09cf208c` 的定向结果和正式性能
继续保留原来源：10 个配对中 9 passed、1 worker timeout，solve profile 通过。
旧结果不转记为本轮修改后插件的全量回归或性能，见
[11-01 报告](results/2026-11-01-fix-flaw-verification/README.md)。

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

11-03 交付为插件实现收尾、冻结源码验收、GPU 性能及文档更新；P3 开发源码尚未构建、
安装验收或发布新的 wheel。包版本号不足以区分候选与 `v0.1.0b1`，
必须记录精确源码及模块哈希。发布版固定结果见 [v0.1.0b1 说明](releases/0.1.0b1.md)。

### 11-01 历史性能摘要

以下数字固定于当时的 `70fe430d` / `09cf208c` 插件，不是本轮修改后源码的计时。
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
11-01 R1 n4 MPS 的最后日志已进入末尾 dense 验证，尚未结束即触及整个 worker 的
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

当前同步与重点复验组合如下；实际插件补丁、模块来源和环境依赖随本轮验证记录，
不以旧 `backend.py` 哈希标识修改后的源码。

| 组件 | 当前开发验证来源 |
| --- | --- |
| Jittor | `514flowey/jittor:quantum-core-compat`；`c23193fd7e287706012b82e90ef56e68280805d1`；2.0.2 |
| TensorCircuit-NG | `85b410631164907fa8be88f94720a5a4f677e97f`；1.10.0；原本地文档修改已备份移出源码 |
| TensorNetwork-NG | 0.5.4；Jittor 与独立 PyTorch 参考环境分别核对实际版本 |
| 验收边界 | 所选 CPU 插件 49 项、CPU 核心 9 项及 CUDA 42 项通过；单例谱诊断另列，不是全套、正式性能或发行 wheel 验收 |

以下保留 11-03 插件收尾、11-01 d373 定向与性能、b930 历史性能/CPU 全量及更早双端全量组合。历史结果不代替当前源码或新 wheel 验收。

| 组件 | 固定版本 / 来源 |
| --- | --- |
| 11-03 插件冻结快照 | `ef66b6cb38bee75a57e4ccd503a5c04b0bcb5a33` 加归档源码补丁（逐文件哈希与可重建补丁见 11-03 报告）；`backend.py` SHA256 `6d27bd994da7fec121683087d793184385e0dbe8150a09cfecf88dd99f2f8a2a`；逐文件来源与稳定性见 11-03 回执 |
| 11-01 历史插件快照 | `70fe430da24530f0b204c32137460a4f3573a1b3`，tree `c8954337de260ce8e912af188048e088a708866d`；`backend.py` SHA256 `09cf208cd37782364104283c4537dd288c1011e3a4a0deb6345e845ddcea8571`；只对应该批定向与性能 |
| b930 历史性能快照 | `0feb7324f51bfe7234dcacbc57c49e4ccd673e35`；`backend.py` SHA256 `86cef49700c6ec88e8ae0bb62c5261a2894e656f70390ebcc1bd5d1736a2b64d`；旧性能证据固定于此，不因数学路径一致而重标 |
| b930 收尾正确性快照 | `backend.py` 为 `09cf208c`，相对 `86cef497` 仅注释/docstring 与 DLPack 拒绝提示变化；另更新测试/工具/文档，CPU 1195 项通过属于该历史组合 |
| 插件已验收对照 | 不含 CUDA-only 缓存的 `backend.py` SHA256 `558b52a3d78647ae8798ffe043df438000a903423cc44dc8686690c4b38cb78f`；历史 QR 候选、该快照及后续候选各保留自己的源码与证据 |
| 已发布插件 | `v0.1.0b1` wheel；本轮源码候选尚未发布，不混用验收结论 |
| Jittor 已完成全量组合 | `2.0.0`；`8657475f510f28a3157d1316b8132b905a081037`，tree `aac8abdcf21fb2ee02d769582a3218d980f7d3f0` |
| Jittor 11-01 / 11-03 核心 | `514flowey/jittor:fix-flaw`；`d373fc34b4a1ad692d43ef104a4ebd9a501279f7`，tree `c2cc198c6518a5f8eff451b7b96bca3d009f6010`；包版本为 `2.0.0`，不能据版本号混用验收结果 |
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

11-01 数值回归曾使用 `/tmp/jttc-fix-flaw-20261031.Lu4gnM/venv/bin/python`，
以 `PYTHONPATH` 选择 `jittor-lab/worktrees/fix-flaw-20261101` 并核对实际模块来源，
使用本轮独立缓存。正式性能及 profile 则使用
`/tmp/jttc-fix-flaw-20261101.5msCgF/performance-venv/bin/python`：依赖版本相同，
新核心、插件与 TensorCircuit-NG 均 editable 安装；清除 `PYTHONPATH` 后的模块 spec
仍指向新核心。这是源码环境，不是 wheel 验收；旧数值解释器及共用安装未改装，
PyTorch oracle 仍在独立解释器运行，具体来源见[本轮报告](results/2026-11-01-fix-flaw-verification/README.md)。

11-01 首次正式计时因 worker 清除 `PYTHONPATH` 后导入旧 editable，在 setup 阶段人工中止；仅保留为[报告中的 rejected 记录](results/2026-11-01-fix-flaw-verification/README.md#一次被拒绝的环境启动)，不是 900 秒超时或核心缺口。

11-03 重新建立独立源码环境，实际模块来源、环境变量、编译缓存、进程亲和性及
测试前后哈希均记录在本轮回执中；独立于历史临时解释器，也不改装共用
beta 安装。Jittor 与 PyTorch 仍分进程，正式性能与回归/插桩诊断分开执行。

源码回归显式选择插件 checkout，记录环境、来源和冻结哈希；wheel 验收则需清除
`PYTHONPATH` 并核对 site-packages 来源，两者不能混记。
通用安装和 profile 配置见[安装指南](installation.md)。旧完整验收的原始证据位于
共同父目录 `jittor-lab/_state/p3-cuda-contraction-20261028.P640as/`；
既有快照保留原来源，索引见文末，不覆盖或复用旧验收结论。

## 当前验收

### 11-14 上游同步：有限重点复验

新开发组合的 CPU 插件定向 49 passed（27.68 s）、CPU 核心融合/切片梯度定向
9 passed（110.75 s）、CUDA 精选 42 passed（115.01 s）均正常完成且来源前后稳定，
CUDA 无 skip。范围包含后端注册与新 gather/CSR、AD 包装、代表性 native 线路、
batched complex eigh 一阶差分及两比特 MPS Bell 测量/采样控制。
完整节点、回执与边界见[本轮报告](results/2026-11-14-upstream-sync/README.md)。

CPU r1、CUDA r1/r2 的三次 600 s 预算超时保留为未完成记录，不计为数值断言失败
或整组通过。CUDA r3 移除了三个高阶节点，因此普通 SVD/eigh HVP 与纠缠线路
Hessian 没有因该轮完成而通过补验。后续仅保留 `svd/complex64/below` 旧最小反例
单例诊断已完成：projector/G/HVP 相对误差降至约 0.90%/2.19%/5.02%，不算精度合同闭合。
原拟六例谱诊断和三项短 GPU 性能采样已取消，不补写该阶段的完成状态。
随后另行完成 scan/eigh 前向与 AD 的两轮有界复测，8/8 配对通过，记录在
[小范围性能报告](results/2026-11-14-gpu-gap-retest/README.md)。两批均不跑完整
CPU/CUDA 套件、不验收新 wheel，也不继承以下历史全量数字。

本次补齐 `gather` 与 CSR 构造/导入，并适配新的 Pauli 稀疏分派。
新上游的 `fft`、`special_ive` 仍未在插件实现；`flip`、batched/奇异 PSD
`sqrtmh`、双随机数分块 `probability_sample` 以及扩展后的 Jacobian 选择参数合同
另列后续专项覆盖，不由本轮测试自动认证。这些目前属于插件适配/验证范围，
没有底层最小反例前不登记为 Jittor 核心缺陷。

### 11-03 插件收尾：固定核心 `d373fc34b`

| 验收项 | 本轮结果与边界 |
| --- | --- |
| 完整 CPU 源码回归 | 1484 passed、57 skipped；完整 1541 节点，exit 0、source_unchanged=true |
| 完整 CUDA 源码回归（full-cuda-r3） | 1538 passed、2 skipped、1 xfailed；完整 1541 节点，exit 0、source_unchanged=true；r2 整轮超时单列保留，不拼接为完整通过 |
| 核心门禁 | 本轮未执行完整 core tier；定向节点不拼接为完整 core tier |
| GPU 正式性能 | 跨框架 16/16 配对、scan 算法 16/16 配对、capture 8/8 模式配对通过，来源稳定；三类分母不同，不合并为 PyTorch 胜点；数值 smoke/插桩不作为正式速度比 |
| 文档示例 | CPU/CUDA 均 exit 0、source_unchanged=true，README/example.py/usage 示例实际执行；不替代 TensorCircuit RST/Sphinx 验收 |
| 静态与来源审计 | Black（49 文件）、mypy（5 源文件）、capability drift、能力生成测试（1 passed）、测量协议/审计/格式化测试（40 passed）及 diff check 均通过 |
| 新 wheel 与发布 | 尚未执行；源码通过不等于独立安装或新版本发布 |
| 后续同源码 GPU 分层诊断 | 6 workload×Python/native 共 12 份，完整数组/谱因子、设备、输入与来源审计通过；无新 Torch 计时，不作为正式速度比 |
| 短 CUDA scan 交叉点 | 48 case×2 轮×3 臂，值/梯度、设备、来源与重复性门禁通过；限普通连续二维输入与已测长度，不据此启用默认阈值或宣称 HVP/native batching 扩围通过 |
| 额外组合候选：未合入 | CPU/CUDA 定向各 164 passed；20 worker / 10 A/B 配对正确性与协议通过，但包装快路无一致收益，eigh AD 局部改善未作分离归因，前向不稳；不替代候选全量验收，也不生成新 Jittor/PyTorch 比值 |

本轮新增实现与回归范围：

- 公共 `K.cumsum` 委托原生 scan；CPU float32/complex64 以宽精度累加后恢复输出 dtype，
  通过原生 placement resolver 选路径，不以 host staging 或 ambient flag 误判执行设备。
  布局/cotangent、整数、空输入、非有限值、有界高阶和嵌套 batching 均纳入回归。
  该保护不覆盖 `backend.svd` 误差截断内部直接调用的 `jt.cumsum`；当前未复现
  对应 rank 错误，不因此增加核心缺陷或扩大扫描精度声明。
- 显式 native `vmap/vvag` 补充非平凡线路的完整 state/value/gradient 独立 Torch 对照，
  内部 AD 的 pytree/alias/shared/kwargs 与嵌套 batch level；默认 loop 也统一前置校验。
- `capture_step` 只提供确定性、内部完成 AD 的整步；检查动态输入、输出快照和
  direct/mixed 外部 AD 拒绝。rich container 拒绝重放，插件 RNG 保持 eager 推进；
  该局部保护不修复核心任意副作用算子的 exactly-once 合同。
- pending 显式 placement 与实际 residency 分开处理，覆盖构造、复制、算术和常量
  导数；不把 legacy `.cpu()` staging 与显式 placement 的 CPU copy 混为同一语义。
- `convert_to_tensor/cast/item`、rich tree 往返、`cond/switch` eager 边界，以及
  complex128 中间量的显式实坐标 Jacobian/Hessian、24 叶/3 组 SGD 快照和空 COO/CSR。
  这些是有界增强测试，不代表完整 complex128、任意高阶或跨设备 checkpoint。

未闭合核心需求以 core-gaps 的当前清单为准；插件收尾新增 §3.22–§3.24，后续性能复审新增 §3.25–§3.26。已解决的问题不再列为插件待开发。
TensorNetwork-NG 0.5.1 complex SVD 的参考失败保留在
[11-03 报告](results/2026-11-03-plugin-closeout/README.md)，不转列 Jittor 缺口。
11-14 已独立核对发行包修正并将开发环境同步至 0.5.4；新旧组合的数值与性能结果
分开记录，见[本轮报告](results/2026-11-14-upstream-sync/README.md)，不回填旧失败为通过。

### 11-01 同核心、旧插件：定向验证与正式性能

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
| 11-01 当时完整 CPU/CUDA、完整 core tier、新 wheel | 未执行；该批定向通过不能作为新完整 beta 验收 |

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

同步新上游后能力矩阵覆盖 186 项，逐项范围以[生成矩阵](backend-capabilities.md)为准。
complex64 分级为 CPU/CUDA 各 53 verified-pass、51 partial、15 functional-fallback、59 unverified、8 missing；本轮仅为 gather/CSR 三个新接口新增 partial 证据，其余沿用注明来源的历史评估，
不把一个 profile 的通过数量当作完整 API 或任意 dtype/变换支持。
新核心不会自动提升接口状态；完成对应 dtype、shape、batch、gradient、device
及异常合同验证后，再更新 overrides 与评估元信息。
历史逐项评估与本轮新增证据分别保留来源；全量源码回归不自动提升未测 profile。

## 下一步优先级

1. **在新组合上按需扩展接口与回归。** 固定 c231 / TC 85b410 / TN 0.5.4，
   CPU 49 / 核心 9 / CUDA 42 项、单例谱诊断及静态检查已有记录；本轮不跑全套。
   scan/eigh 小范围性能复测已单列，不据有限通过宣布新的完整发布验收。后续补普通 SVD/eigh HVP、
   线路 Hessian 及新上游 API 合同。已实现的 scalar/tiny fusion 与切片梯度聚合
   不再列作缺少核心实现；CUDA kernel/JIT key、不同 dtype/规模、缓存增长及收益
   留作独立扩围，保留数值、alias 和高阶合同，不用强制融合或特定线路 kernel 代替。
   历史收尾仍以各批退出码、节点、skip/xfail 与来源为准。
   内部 AD capture、native 内部 AD/alias、scan、设备和 eager 合同不再列为待实现；
   后续发现的回归先分类为插件、核心或参考问题，不以缩小合同换取通过。
2. **只按正式 GPU 结果选择优化。** 保留旧超时和完整样本，区分启动、采样、末尾校验。
   已增加 scan、分解/截断、采样及逐项 Pauli 数值门禁；逐项 Pauli workload 仍沿用
   既有 state reuse，不是新的批量收缩算法。更多形状属于按需求的后续覆盖，
   不把单个工作负载外推为主要功能全部领先；CPU 性能继续暂缓。
   c231 小范围复测仍见 scan 前向与 eigh 前向/AD 落后，scan AD 保持优势；
   不将跨版本差异归因于单项核心修改。11-03 历史测量已发现短 scan 原生算法较 doubling 慢，以及 GPU cumsum 前向、
   小矩阵 eigh 和默认 loop vvag 的落后点；匹配输入的 12 份 Python/native
   profile 和 48 case 短 scan 交叉点现已完成。已证实核心 scan 拆组/调度、
   eigh callback/AD 重算和常量/metadata 工作；默认 loop 的重复主要是
   线路构图，不是每样本各一次反向。窄快路/投影组合候选已通过 CPU/CUDA
   各 164 项定向及 10 个 A/B 配对门禁，但收益不足以接受组合 runtime
   改动，本轮保留原基线；投影后续可独立验证。短 scan 暂不加入硬阈值。
   `K.copy`、`expm` 和一般 complex power 的 native 限制先按插件适配审查，
   不能统一转交核心；Python 副作用/数据依赖语义与缺 batching rule 分开，
   不把“集成完成”写成“插件已无优化空间”，未测策略不报收益。
3. **跟进已复现上游缺口。** core-gaps 当前 12 项均为 P2；近谱精度与
   §3.22–§3.24 一般合同继续保留，GPU 性能新增 §3.25 scan、§3.26 小矩阵
   eigh，§3.16–§3.17 补本轮执行证据。插件局部保护不能写成核心已修复，
   较大的核心改动等待上游。SparseVar/opaque callback 通用 batching rule
   与默认 loop 策略分开；任意高阶、完整 complex128 和多 GPU/stream 组合
   仍需独立扩围，不能用既有有界通过扩大声明。
4. **发布作为独立阶段。** 源码验收完成后再构建新 wheel，开展独立 CPU/CUDA 安装验证，
   确认版本、tag 与 release；不能把开发环境通过复用为发行包验收。
5. **文档交付保持仓库边界。** 插件指南与示例随本轮源码更新；TensorCircuit-NG 既有
   RST 仍仅本地保存，提交/上线另行确认。其历史 Sphinx 增量零诊断不等于全站严格通过，
   本轮插件 Markdown 示例也不替代 TC RST 的复验。

已有可运行路径可以继续推进，不必整体等待 Jittor。任何优化都先明确支持条件与回退
边界，再证明数值和性能收益；小矩阵提速不能外推为 VQE 或 CUDA 整体加速。

## 后续研究路线候选

检索日期：2026-11-03。以下是源码收尾和正式发布之后的候选路线，尚未实施或验收，
不扩大本轮发布合同。核心问题是能否在研究者实际使用的完整工作流中，提供可复现的
精度、时间或显存收益；“GPU、自动微分、比 eager PyTorch 快”本身不是完整产品定位。

### 生态与版本先行

插件已经向 TensorNetwork 与 TensorCircuit
两套 factory 注册，不需要再迁移一次。TensorNetwork-NG 是底层 node/edge 与张量网络
合同层，不替代 Circuit/算法层；通用收缩路径搜索继续优先复用 cotengra 等现有工具。
见[官方架构说明](https://tensorcircuit-ng.readthedocs.io/en/latest/infras.html#relation-between-tensorcircuit-ng-and-tensornetwork-ng)。

本轮开发组合升级到 TensorNetwork-NG 0.5.4，并重点复验接口、complex SVD、梯度与
截断合同；升级本身不算通过。历史来源仍保留：2026-11-03 只读核对上游默认分支
`base@9f1712ae29ec2a00b730e571a1187cf7572f26ca`，源码版本为 0.5.2，
[PyTorch SVD 源码](https://github.com/refraction-ray/TensorNetwork-NG/blob/9f1712ae29ec2a00b730e571a1187cf7572f26ca/tensornetwork/backends/pytorch/decompositions.py)
已使用 `torch.transpose(torch.conj(v), 0, 1)`；
[PyPI 0.5.2](https://pypi.org/project/tensornetwork-ng/0.5.2/) 上传于 2026-10-25。
当时只确认上游源码修正与发行版本存在，未安装或执行 0.5.2；本轮选用 0.5.4
也不覆盖旧冻结 0.5.1 的参考失败，更不能据此生成正式 SVD 比值。
开发依赖范围现为 `>=0.5.4,<0.6`，安装与发布验收必须记录实际解析版本，
不能直接沿用历史 0.5.1 环境的通过结论。

2026-11-03 研究时核对的 TC master 为 `614ad38799cf95f6037977ea4f4a681e16e3108d`、1.10.0；
本轮开发组合改为 `85b410631164907fa8be88f94720a5a4f677e97f`、1.10.0，
插件依赖范围为 `>=1.10,<1.11`。重点兼容复验不等于 TenCirPauli、全部新接口
或下列研究应用已经实现；旧 `e606e50b`、1.8.0 的验收来源不变。
[新化学示例](https://github.com/tensorcircuit/tensorcircuit-ng/blob/614ad38799cf95f6037977ea4f4a681e16e3108d/examples/tencirpauli_pyscf_vqe.py)
提供 PySCF、TenCirPauli 与 TC 的集成入口，但不是当前插件已完成的化学或分子力支持。

### 应用优先级与交付门槛

| 顺序 | 候选研究工作流 | 第一份可验证交付 | 扩围门槛 |
| --- | --- | --- | --- |
| 1A | 分子解离曲线、多初值能量/梯度优化 | 固定活性空间约定及逐几何点 Hamiltonian 输入的 H 链或小分子，逐项验证参数/系数梯度；分块批处理几何点或初值 | 独立验证 complex128，比较同算法 TC+Torch/JAX 及 TenCirChem compact-CI/CuPy；不能把表示压缩收益归给后端 |
| 1B | 可微相干噪声与逻辑信道 | 小型 `[[5,1,3]]` 码、固定恢复、过旋转与振幅阻尼；枚举 syndrome，输出完整逻辑信道及梯度 | 独立高精度密度矩阵/有限差分；检查 trace、Hermiticity、正性、完整概率，Pauli 极限与 Stim 作可比控制 |
| 2 | 结构化 Hamiltonian/RDM 与固定拓扑 TN 后验 | 分块 Pauli/MVP、1/2-RDM 接成熟轨道优化器；或 d=3 小码的全部逻辑类别后验及噪声 NLL 拟合 | 先 profile 再优化；核对完整 RDM/后验及梯度，稀有逻辑错误报告置信区间；不对硬 argmax 或采样 bit 直接 AD |
| 3 | SQD 经典后处理、leakage/MPS、多体与神经量子态 | 固定采样数据的选定子空间求解，或 qutrit 小码/MPS 收敛扫描，择一展开 | matrix-free/显存预算、截断与统计误差、强方法级 baseline；不把任意大规模、多轮网络或实时解码列为初期承诺 |

1A/1B 是两个候选应用线，不要求同时扩成大型软件包。先各做一个小规模独立 oracle，
再按用户合作、实测收益和维护成本决定主要投入。每个案例应交付一键运行环境、
固定输入、完整验证、profile、端到端报告和教程，并尽量贡献给上游示例生态。

### 热点与已有工具的分工

- 化学应从能量/参数/系数梯度走向 RDM 与轨道优化；
  [2026-06 的 RDM 驱动轨道优化预印本](https://arxiv.org/abs/2606.17761)
  提供求解器与轨道优化器分离的研究入口。核坐标/分子力需另验积分导数、Pulay
  及相关响应项，不因一次 PySCF 预处理自动获得；SQD 的离散组态筛选也不自动可微。
- [TenCirChem-NG 后端工具](https://github.com/tensorcircuit/TenCirChem-NG/blob/d00c442720566980bd29828df247511a3581fa40/tencirchem/utils/backend.py)
  存在 JAX/NumPy/CuPy 特定路径，不能宣称整包已支持 Jittor；
  [高级指南](https://tensorcircuit.github.io/TenCirChem-NG/advanced.html)中的 compact-CI
  与专用梯度应作为强基线。复制或打包实现前核对其
  [独立许可](https://github.com/tensorcircuit/TenCirChem-NG/blob/d00c442720566980bd29828df247511a3581fa40/LICENSE)。
- 量子纠错中的 Clifford/Pauli 噪声采样复用
  [Stim](https://github.com/quantumlib/Stim)，匹配解码复用
  [PyMatching](https://pymatching.readthedocs.io/en/stable/)。
  TC 的 [StabilizerCircuit](https://tensorcircuit-ng.readthedocs.io/en/latest/advance.html#stabilizer-circuit-simulator)
  已使用 Stim，这不是 Jittor 张量后端自动加速的路径；
  [TenCirPauli.StabilizerCode](https://tensorcircuit.github.io/TenCirPauli/api/#tencirpauli.StabilizerCode)
  提供码结构分析入口，不等于已实现含噪模拟或 decoder。
  [AlphaQubit 2（2026-03 修订预印本）](https://arxiv.org/abs/2512.07737v2)
  说明学习型解码已同时追求精度与实时性；本项目先定位离线可微物理建模/校准，
  不以批量 GPU 吞吐替代单轮实时延迟，也不重写整套 decoder。
- [cuQuantum 的期望值梯度](https://docs.nvidia.com/cuda/cuquantum/26.06.0/cutensornet/examples/expectation-gradient.html)
  与 [CUDA-Q TN 解码](https://nvidia.github.io/cudaq-qec/examples_rst/qec/decoders.html)
  已提供相关能力。应作为适用范围内的对照或可选底层，而不是声称该方向尚无实现。
- [SQD 研究](https://research.ibm.com/publications/chemistry-beyond-the-scale-of-exact-diagonalization-on-a-quantum-centric-supercomputer)
  可通过固定 bitstrings 连接 QPU/公开数据与经典后处理，但已有
  [GPU SBD 求解器](https://github.com/Qiskit/sbd-eigensolver-python)，需先证明增量价值。
  [混合 TN/神经量子态预印本（2025-07）](https://arxiv.org/abs/2507.19276)
  是贴近 Jittor 神经网络能力的后续探索，不等于量子计算优势，也不是当前后端发布前置。
- [AnalogCircuit 官方 API](https://tensorcircuit-ng.readthedocs.io/en/latest/api/analogcircuit.html)
  仍明确 JAX-only；连续时间/脉冲优化需专门的可微积分器与前端适配，不作为一次
  backend 注册即可完成的功能。先评估固定步长/静态调度的小规模路径，再考虑一般 ODE。

### 共用工程路线与公平比较

插件负责 dtype、AD、batching、布局/设备与互操作合同；应用层负责 Hamiltonian、
守恒扇区、RDM、码结构与研究算法；Jittor 仅在复现或 profile 确认后承担通用 kernel、
低内存 VJP、精度归约、可控重放和 allocator/stream 等核心工作。新需求先进入
实验 backlog，未复现的设想不计入 core-gaps。现有近谱精度、RNG exactly-once、
小常量上传等缺口与未来需求保持分开；大规模核心重构等待上游。

所有性能结论都固定物理问题、精度、算法和收敛标准，区分同算法后端 A/B 与最优
可用方法对照。除稳态 p50/p90 外，还报告积分/数据准备、路径搜索、首次编译、
主机/设备传输、峰值显存及达到同一误差的总时间；JAX/专用实现的编译与表示优势
不能被禁用来制造胜点。已测部分工作负载的 complex64 GPU 优势不能外推到 FP64 化学，需注明硬件
FP64 能力。研究规模与收益由实测决定，不以单个大 qubit 数或笼统倍数作承诺。

## TensorCircuit-NG 文档交付

截至 2026-11-03，`docs/source/jittor.rst`、backend API 页面及相关导航的既有改动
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
`xiahzuo/jittor-backend-p3`。本轮核心来源为 `quantum-core-compat@c23193fd7`；
主 checkout 与隔离环境均须核对实际导入路径，不能只凭分支名确认环境切换。
`jittor-lab/worktrees/fix-flaw-20261101`、旧 `fix-flaw-20261031`、`fix-flaw-20261030` 与 `p3-20261027-jittor` 保留各自历史基线，
`p3-plugin-ab-6c0b` 是精确旧插件的
只读 A/B 对照，不是第二套待发布项目。旧 integration-plugin 仅保留历史验收用途。
各批正式计时与正确性回归分开执行，完成状态以对应报告与回执为准。
所有批次保留原冻结来源；报告中的提交/推送状态描述指测量时点，
不因后续源码提交而改写历史附件或源码哈希。
主目录切换分支不自动切换已安装的 Jittor 核心，运行前仍需核对上述依赖基线。
不要上传虚拟环境、编译缓存或原始运行目录。

以下证据保存在开发工作区的共同父目录中，未随仓库分发：

| 归档目录 | 内容 |
| --- | --- |
| `jittor-lab/_state/plugin-closeout-20261103.aon0T8/` | 11-03 固定 d373 的插件收尾、完整源码回归与 GPU 测量；公开证据见 `docs/results/2026-11-03-plugin-closeout/` |
| `jittor-lab/_state/fix-flaw-20261101.UAEpCv/` | 同核心、旧插件的历史定向与 GPU 性能；范围见 `docs/results/2026-11-01-fix-flaw-verification/` |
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
