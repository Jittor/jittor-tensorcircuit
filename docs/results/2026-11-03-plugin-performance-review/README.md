# 插件性能复审：CUDA 慢项归因与小范围候选

日期：2026-11-03。组合候选正确性通过，但性能证据不足以接受额外运行时
改动；本轮保留此前已完成全量验收的主仓基线。本报告记录归因与候选取舍，
不代表所有插件优化已完成，也不是正式版发布声明。

## 来源与比较口径

核心固定 `514flowey/jittor:fix-flaw@d373fc34b4a1ad692d43ef104a4ebd9a501279f7`，
tree `c2cc198c6518a5f8eff451b7b96bca3d009f6010`，无核心源码修改。
TensorCircuit-NG 固定 `e606e50b3b692315ea67f8c9da0378094570e77c`，
TensorNetwork-NG 0.5.1。插件基于 `ef66b6cb38bee75a57e4ccd503a5c04b0bcb5a33`
及归档补丁；单凭包版本 `0.1.0b1` 不能区分开发源码与已发布 wheel。

本报告区分三种证据，不混合分母：

| 证据 | 来源与用途 |
| --- | --- |
| 修改前慢项 profile | `backend.py` SHA256 `6d27bd994da7fec121683087d793184385e0dbe8150a09cfecf88dd99f2f8a2a`；6 workload × Python/native 各 10 步，用于定位，不生成新跨框架速度比 |
| 短 scan 三臂交叉点 | 同上插件，raw doubling / raw native / public 三臂；48 case、两轮，用于算法范围诊断，不是新插件/PyTorch 比较 |
| 候选/基线 A/B | 同核心、解释器、输入和 worker，只替换插件源码；五个 workload、两轮反转顺序，20 个独立 worker / 10 个配对的数值与协议审计通过；不等于性能改动被接受 |

使用 NVIDIA L20Z，UUID `GPU-04c7f6a8-7ff5-8cac-32ff-3e838a6f8611`；
CUDA 12.2.140/cuDNN 8/CuPy 13.6.0；Python 3.11.13、NumPy 1.26.4、
SciPy 1.17.1。数值线程 1，进程 affinity 为 CPU 40–47；性能与正确性测试分开执行。
预热 3 次、正式样本 30 次，强同步、首末完整值/梯度和真实 CUDA 检查保留。
共享编译缓存，first-call 不代表清空缓存的冷启动；两轮结果为描述性观测，
不是统计显著性或长期尾延迟保证。

历史独立 PyTorch 2.5.1+cu121 的同输入完整数组作为数值参考，不使用其旧计时
生成新的比值。既有跨框架结果及完整 CPU/CUDA 回归保留在
[此前收尾报告](../2026-11-03-plugin-closeout/README.md)，不能改标为新候选。

## 慢项归因

[12 份离线审计](profile-audit.json)为 `accepted=true`、`issues=[]`。
完整解释见 [diagnosis.md](diagnosis.md)，短 scan 结果见
[交叉点分析](scan-crossover-analysis.md)及[完整汇总](scan-crossover-r1/summary.json)。

- 复数 scan 的两次实数扫描及拆分/重组已由真实 kernel 核对；短复数算法有实测空间，
  但不凭有限长度样本加入默认硬阈值。
- 小矩阵 eigh 的 AD 每步确实执行两次 solver；高阶 reconnect 不能直接删除。
  单位阵 helper 的小型上传与回调/桥接成本分别记录。
- 默认 loop vvag 重复线路构图；batch4 每步调用线路 4 次，但核心 grad 只有 1 次。
  显式 native 可用于已验证的密集线路；不是 Jittor 没有 vmap 接口。
- SparseVar/custom callback 缺通用 batching rule 属核心扩展；copy、expm、一般
  complex power 的当前 native 限制先审查插件适配，不统称上游缺算子。

上游入口为 [core-gaps](../../jittor-core-gaps.md) §2 优先级索引、§3.25 scan、
§3.26 eigh，以及补证后的 §3.16 小常量和 §3.17 shape；索引与详情是同一批问题。
默认 loop/native 的职责边界见 [性能报告](../../performance.md#native-batching-responsibilities)。

loop 慢项不能全部归因核心缺规则：插件目前默认按 batch 样本调用用户函数，
TensorCircuit/TensorNetwork 的线路构图随之重复；显式 native 对已支持的
确定性函数一次构建批量图。SparseVar/opaque callback 的缺规则确属核心
扩展，而 copy/expm/一般 complex power 还有插件适配机会。即使规则补齐，
一次 trace 与逐样本 Python 执行的副作用次数、数据依赖控制流也不自动等价；
不能为默认提速悄悄切换语义或在 native 失败后重跑用户函数。

## 候选与验证

两项候选仅改变单 Tensor 的 pytree 包装与 eigh 共轭/转置顺序；仍保留逐目标 clone、
rich tree 调用后重读、Hermitian 投影、输出 dtype、高阶连接及默认 loop。
源码和 64 个 Python 文件的逐项指纹见 [candidate-source.json](candidate-source.json)，
完整可重建补丁见 [candidate-runtime-tests-tools.patch](candidate-runtime-tests-tools.patch)。
静态审查见 [candidate-review.md](candidate-review.md)。

定向回归：CPU 164 passed（655.12 s），CUDA 164 passed（926.99 s）；
两者 exit 0、无超时，候选 64 文件与主仓诊断基线均保持稳定。
覆盖既有独立 Torch HVP、native 内部 AD、pytree/alias 和新增的 16 个节点；
新增 eigh 对照不替代独立参考，也不声称验证了任意近重谱。

### 同核心组合候选 A/B：正确性通过，性能不足以合入

[完整审计](tensor-fastpath-ab-r1/summary.json)为 `accepted=true`：20 个 worker
均正常退出、源码稳定，10 个配对通过完整值/梯度、设备、输入、dtype、原始
样本和保存的独立 Torch 数组门禁。`accepted` 表示测量可接受，不表示该
组合优化值得合入。首末完整数组及逐次真实设备检查在原 worker 内执行，
离线审计重读最终完整数组与全部计时样本，不冒称保存了每个计时样本的数组。

下表为候选/主仓基线，同核心比值，小于 1 才表示该观测候选较快；不是 Jittor/PyTorch。

| 工作负载 | R1 p50 | R2 p50 | R1 p90 | R2 p90 |
| --- | ---: | ---: | ---: | ---: |
| cumsum_value_and_grad | 1.005860 | 1.003366 | 1.003088 | 1.075864 |
| vqe_vvag（默认 loop） | 0.988793 | 1.024998 | 0.985985 | 1.011306 |
| vqe_vvag_native | 0.988832 | 1.000322 | 1.003355 | 1.076136 |
| eigh | 1.067212 | 0.960506 | 1.128106 | 0.942909 |
| eigh_value_and_grad | 0.933069 | 0.974331 | 0.895102 | 0.947192 |

窄 Tensor 包装快路在所测 scan AD、默认/native vvag 上没有一致收益；
eigh AD 两轮 p50/p90 较低，但前向轮间不稳定。AD 同时包含包装快路与
投影次序变更，尚未作分离控制，不能把其改进单独归给某一修改。
全部 first-call、均值、最大值和逐次样本保留；不把描述性差异称为统计显著。
两轮各 worker 前后检查 GPU 空闲，但不是连续外部进程监控。

因此本轮不合入这组额外组合 runtime 改动，保留已完成完整 CPU/CUDA
源码回归的 `6d27bd99` 主仓基线，并归档候选、定向通过和性能负结果。
这不是否定 eigh AD 的局部观测，也不证明没有任何插件优化余地；后续可对
投影调整作分离 A/B，或另验证 copy/expm/power 适配和更有价值的重复工作。
原正式 Jittor/PyTorch 表与全量计数仍只属于其原来源，不生成新跨框架比值，
也不将候选 164 项定向通过当作候选全量验收。

候选投影 kernel profile：源码行与 GPU 事件关联显示，10 步前向的投影
kernel 从 30 降到 20，AD 中关联该投影行的 kernel 从 50 降到 40；后者
包含导数/重复执行，不是单次前向投影。转置后共轭允许 conj 与 add/scale
融合，确实各少 1 kernel/步，但不等于端到端必然提速，也不把该事实当作
组合候选 AD 收益的独立归因。[两份候选 profile 审计](candidate-eigh-profiles-r1/audit.json)
为 `accepted=true`，完整值/梯度、谱因子、来源和设备门禁通过。
采样进程监控受到容器/宿主 PID 命名空间限制：单个不可映射 PID 记为未知，
不冒称已证明 GPU 独占；前后空闲检查及逐调用真实设备检查保留。
最终交付检查见 [静态检查](review-static-checks.json) 与 [来源/链接审计](delivery-audit.json)。
原基线既有全量证据仍按原日期、哈希和计数引用，不称本轮重跑全量。
本报告不代表新 wheel 安装验收、完整核心 core tier 或正式版发布。

## 原始证据与复核

- [Python/native profile 序列](profile-sequence.json)、[完整数值审计](profile-audit.json)。
  `vqe_vvag-native` 是默认 loop 的 native profiler；只有 workload 名中的
  `vqe_vvag_native` 才代表显式 native batching，两者不能混淆。
- `profiles/*.profile.json` 是可直接阅读的摘要，`*.prof` 是完整 Python profile，
  `*.trace.json` / `*.trace.json.gz` 是原始 native trace。
  两份大 trace 无损 gzip；[压缩记录](compressed-traces.json)保存解压后大小和 SHA256，
  不截断事件。下载后可解压导入 trace viewer；Python 文件可用 `python -m pstats` 查看。
- [短 scan 两轮及完整数组](scan-crossover-r1/summary.json)保存所有臂，不只保留胜点。
- [候选配对审计](tensor-fastpath-ab-r1/summary.json)保存各臂请求、完整数组、样本和来源；
  [候选投影诊断](candidate-eigh-profiles-r1/audit.json)仅用于执行机制核对，不计为正式速度比。
- [全部附件清单](artifact-manifest.json)记录每个附件的大小及 SHA256；原失败、超时及历史
  数据不覆盖，也不通过减少检查或放宽容差换取接受。

归档请求保留实测时的绝对路径。异机重跑需按本地环境替换解释器、输入/输出和源码路径，
保持输入 SHA256、依赖版本及协议一致；先用归档补丁重建对应源码，不能把新代码运行
结果改标为本报告。通用重跑接口见 [性能工具说明](../../../tools/performance/README.md)。
