# 2026-11-14 上游同步与有限重点复验

状态：依赖同步已完成，所选 CPU 插件 49 项、CPU 核心 9 项及 CUDA 42 项重点测试
通过；近简并 SVD 旧最小反例诊断完成，精度明显改善但仍有边界。本轮不跑完整 CPU/CUDA 套件，
未执行新性能采样，不作为完整 beta、发行 wheel 或正式性能验收，
也不表示已经提交、推送或发布。

## 1. 来源与安装边界

| 组件 | 本轮来源 |
| --- | --- |
| Jittor | `quantum-core-compat`，`c23193fd7e287706012b82e90ef56e68280805d1`，版本 2.0.2 |
| Jittor tree | `84b6c5807c0089ccc28df3dbfb264b91ec3e2eb5` |
| TensorCircuit-NG | 主目录 `master` 快进至 `85b410631164907fa8be88f94720a5a4f677e97f`，版本 1.10.0 |
| TensorNetwork-NG | 0.5.4 |
| 插件 | 主目录 `jittor-tensorcircuit`，测试时 HEAD 为 `80b22085674e4a347d6d5311ab6ba57072b59b60` 加本轮未提交适配；不能只用 HEAD 标识运行时 |
| 插件运行时 | 下列已完成回执中的 `backend.py` SHA256 为 `80e59cc7c69a31cd47ad08786d871852b66ef2c69d391fba7b4e2b84d672c01e` |

共享 `.venv` 已更新 editable 来源与依赖，并完成 `pip check`。该安装操作与下列
运行时复验分开记录：测试使用独立的 QSTATE 解释器，以及与主目录相同 SHA 的
干净 QCORE worktree；插件和 TensorCircuit 仍从主目录加载。

路径均相对三个仓库共同父目录：

- STATE：`jittor-lab/_state/upstream-sync-20261114.XShkEA/`。
- QSTATE：`jittor-lab/_state/quantum-core-compat-20261114.ZcuCsu/`；解释器为其 `venv/bin/python`。
- QCORE：`jittor-lab/worktrees/quantum-core-compat-20261114/`。

已完成回执记录 core commit/tree、空 `core_status`、TC commit，以及插件源码、测试与
工具的逐文件前后哈希；`source_unchanged=true` 只适用于各次回执覆盖的运行期间与文件集合，
不证明随后修改的源码也已通过。日志中的测试解释器为 Python 3.11.13。
Jittor 与真实 PyTorch 仍在独立解释器运行。
CUDA 硬件为 NVIDIA L20Z，驱动 550.127.08，Jittor toolkit 为 CUDA 12.2.140，
CuPy 13.6.0；使用独立编译缓存，线程数 1、CPU affinity 40–47。

旧 Jittor/TC 文档修改分别保存在 STATE 的 `jittor-docs.tar`、`jittor-docs.patch`、
`tensorcircuit-docs.tar`、`tensorcircuit-docs.patch`，未混入本轮上游同步。
这些本地备份、虚拟环境及编译缓存不是待发布附件。

运行时、测试与工具的可重建改动见 [tested-source.patch](tested-source.patch)，
基于上述插件 HEAD；SHA256 为
`fc46c115ebae71b0d2579b97904bf99d4b6bf90227684623e1848ecf02e36443`。
反向 `git apply --check` 已核对。数值测试之后仅改 benchmark 版本参数与其工具测试，
插件运行时及数值测试哈希未变；工具改动单独经过下列 254 项测试。

## 2. 本轮插件适配

新版 TC 不再依赖旧 `PauliString2COO_jit` 注册表。插件仅在该表存在时注册旧入口，
不在新 TC 中重建已移除的表；另补 `gather`、原生二维 CSR 构造及 SciPy CSR 导入。
对应重点测试检查索引形状、重复索引梯度、设备和无 host fetch、CSR 重复项/空行/空矩阵、
values/RHS 梯度、注册兼容及 MPS 非归一化输入的期望值合同。

本轮涉及的接口测试见
[test_upstream_backend_contracts.py](../../../tests/test_upstream_backend_contracts.py)、
[test_registration_compat.py](../../../tests/test_registration_compat.py)。
新增 `fft`、`special_ive` 的插件实现仍缺失；继承的 `flip`、新版 `sqrtmh`、
长分布 `probability_sample` 以及 Jacobian 合同变化仍有独立扩围需求。
这些首先属于插件适配/验证，不未经最小复现就转列为 Jittor 核心缺口。

### 同步获得的具体上游修正

- TN 0.5.2 起修正 PyTorch SVD 的复数共轭转置；0.5.3 修正 QR/RQ 非负对角路径
  的复数相位、共轭相位及零对角处理，0.5.4 保留这些修复。其价值是恢复相关
  公开分解合同与参考可信度，不是已经取得新的 Jittor 速度优势。
- TC 新源码将 MPS `normalize=True` 的分母改为 bra/ket 的 L2 范数乘积，
  同一状态即范数平方。本次新组合的
  `test_mps_normalized_expectation_on_unnormalized_state` 使用保留原范数的 complex64
  MPS，同时核对原始期望值与除以范数平方后的结果，已包含在 CPU 的 49 项通过中；
  不把这一例外推为新版 MPS 的全部采样、截断或梯度合同通过。

同步前已完成独立 TN 发行包诊断，原件位于
`QSTATE/tn-release-probe/`，其输入、输出、脚本、来源及审计已归档为
[tn-release-probe.tar.gz](tn-release-probe.tar.gz)（不包含下载的 wheel 或解压依赖）。
SHA256 为 `72e57983fa1af3df39513cea24e1dbfee4d2e74b8dfbb31330762e51a85f713e`。
在独立 CPU Torch 进程中选择解压的 0.5.1–0.5.4
发行包，分别测纯 TN 与旧 TC 1.8/e606 公共入口，没有导入 Jittor。
该诊断确认 TN 0.5.2 起的已测常规 complex SVD 重构、截断和稳定谱一阶梯度修复，
以及纯 TN 0.5.3 起的 QR/RQ 前向修复；同时保留旧 TC monkey patch 屏蔽 QR/RQ
修复和空侧轴分区失败，未做 QR/RQ 梯度验收。
其来源审计通过不等于全部数值合同通过，更不能计入本次 TC 85b410 新组合的
通过数、完整插件验收或正式 SVD 性能结果。旧 TN 0.5.1 的失败证据不覆盖、不删除。

## 3. 已确认的重点结果

| 记录 | 结果 | 解释 |
| --- | --- | --- |
| `cpu-focused-r2` | 49 passed，pytest 27.68 s | exit 0、无 timeout、来源前后稳定；包含新接口/注册、Pauli 构造与梯度、AD 包装复用及 float32 alias 差分 |
| `cpu-core-fusion-r1` | 9 passed，pytest 110.75 s | exit 0、无 timeout、来源前后稳定；有界 scalar/tiny fusion、40 gates 及 slice-gradient 二阶/复数控制 |
| `cuda-bootstrap-r1` | 设备 smoke 完成 | exit 0、来源稳定；同步后 `location="device"`，结果 `[2.0, 2.0]`；不等于 CUDA 功能验收 |
| `cuda-focused-r3` | 42 passed，pytest 115.01 s，无 skip | exit 0、无 timeout、来源前后稳定；新接口/注册、Pauli、所选 AD 包装与 native 线路、batched complex eigh 一阶差分、两比特 MPS Bell 测量/采样 |
| `capture-rng-core-r1` | 重现核心 exactly-once 反例 | 诊断进程 exit 0，不代表合同通过，详见下一节 |
| `harness-version-tools-r1` | 254 passed，pytest 7.32 s | 未导入 Jittor/Torch/TensorCircuit；检查显式预期版本及原数值、来源、测量规则，不是性能执行 |

Black 检查 53 个文件、mypy 检查 5 个源文件、capability check 与 diff check 均通过。

上述 pytest 时间不包含所有包装启动成本：CPU focused r2 的外层回执为 68.05 s，
core fusion 为 121.64 s，CUDA focused r3 为 165.61 s。
这些不是性能基准，也不相加为一次全量回归。
新核心 `fuser.cc` 已实现 scalar/tiny 链、有界 tiny op limit 和跨 dtype hard limit，
`grad.cc` 将多个整数切片 cotangent 聚合为 scatter 累加。所选 CPU 控制核对
scalar kernel 数量、100/200 次累加边界、40 个 complex64 gate 梯度及切片高阶控制。
原 §3.18 的实现缺口已移出 core-gaps；尚未专门验证的 CUDA 编译/缓存、更多
dtype/规模/alias 及端到端收益归开发计划，不当作已确认核心缺陷，也不声明这些已通过。

CPU 首轮和 CUDA 前两轮定向均在含冷编译的运行阶段触及 600 s 外层时限，
保留为未完成记录：

| 记录 | 外层耗时 | 退出状态 |
| --- | --- | --- |
| `cpu-focused-r1` | 608.52 s | `exit_code=-15`、`timeout=true`、`source_unchanged=true` |
| `cuda-focused-r1` | 608.56 s | `exit_code=-15`、`timeout=true`、`source_unchanged=true` |
| `cuda-focused-r2` | 608.62 s | `exit_code=-15`、`timeout=true`、`source_unchanged=true` |

三次日志都有已通过节点，但没有整轮完成摘要，不能算所选集合全部通过；
未观察到数值断言失败，超时本身也不等于数值错误。CPU r1 最后输出位于 float64
alias 差分，CUDA r1 位于 Hamiltonian 模板/稀疏期望值梯度；CUDA r2 已有 41 个
完成的 PASS，停在普通 SVD HVP。时限是整个进程预算，不是末条节点的单项耗时，
不能仅由末条日志推断全部时间花在哪里。CUDA r3 删除了普通 SVD HVP、普通 eigh HVP
和纠缠线路 Hessian 三个节点，采用 300 s 预算后完成 42 项；不补造这三个节点或
其他首轮未完成节点的结论。

## 4. capture RNG：核心问题仍可复现

`capture-rng-core-r1` 是不导入插件或 TensorCircuit 的纯核心 CPU 诊断。
结果给出 `core_reexecutes_synced_random=true`，已同步随机叶子仍在拒绝 capture
的收尾阶段重执行；第 2 次 Python 调用内部已到第 2 份 eager draw，返回时样本与
Generator state 却对应第 3 份，五次调用匹配 eager 的 `[1, 3, 4, 5, 6]`。
`replayed=0`，不是成功重放或 Python 函数多调用造成。

把随机叶子在 `keep_graph=0` 下完成的控制臂保持 `[1, 2, 3, 4, 5]`，
`finished_leaf_preserves_eager_stream=true`。诊断脚本正常输出后以 0 退出，
仅表示诊断完成；不能把它统计成 exactly-once 合同通过。
插件已有局部保护不等于核心一般合同修复；保留
[core-gaps §3.22](../../jittor-core-gaps.md#322-capture-拒绝收尾的-exactly-once-合同)。

## 5. 近重谱 SVD：单例精度改善，仍保留边界

复用旧脚本的 `svd/complex64/below`：Hermitian 投影 SPD 2×2 complex64，
实际 gap 约 `1.8792282222665304e-6`。输入与独立 longdouble 解析参考完全相同，
输入 SHA256 为 `d9a0de76c9806b3e8063f37524c54aee03f8fb628f3c42c3585fb798b2af548c`，
脚本 hash 也未变。相对解析参考的 L2 误差为：

| 量 | 旧 d373 | 新 c231 |
| --- | ---: | ---: |
| 最大左奇异向量 projector | 0.33452454 | 0.00896985 |
| 梯度 | 0.46123936 | 0.02192943 |
| HVP | 1.5216422 | 0.05021982 |
| 标量 loss | 3.5772951 | 0.09229639 |

完整输出有限且实际 CUDA 设备检查通过；回执 exit 0、88.66 s、来源不变，
JSON 为 `complete=true`、1 个完成 case、无异常。旧输入精度显著改善，但新
projector/G/HVP 仍有约 0.90%/2.19%/5.02% 相对误差；`status=ok` 只表示执行完成，
不是精度 allclose 通过。近重谱会放大舍入，尚未将剩余误差拆分为各实现来源。
这不是任意扰动域的 SVD 导数认证，也不验证其他 gap、batch、complex128 或
普通插件 SVD/eigh HVP 集合；原拟六例已取消，本轮没有重新运行 Torch 谱诊断。
保留 [core-gaps §3.21](../../jittor-core-gaps.md#spectral-near-degenerate-precision)。

## 6. 未验收范围

- CUDA 本轮仅完成上述 42 项精选回归，没有完成全部旧定向集合或完整套件。
- 普通插件 SVD/eigh HVP 和纠缠线路 Hessian 没有本轮完成的补验结论；
  单例核心谱诊断不代替这些节点或 batch/矩形/秩亏边界。
- 三项短 GPU 性能采样已取消，本轮未执行新性能采样，不填写新耗时比或速度结论。
- benchmark 工具已支持显式 Jittor 2.0.2 预期版本，254 项框架无关工具测试通过，
  不能把工具测试或改动视为实际性能工作负载已经验收。

新核心默认 `cuda_kernel_math=strict`，不能直接继承旧 fast-math 默认策略下的计时。
eigh 的 solver 数值策略变化不表示 Python/CuPy callback 或高阶连接所需的一阶重算已消失。
本轮不声明新的性能优势、统计显著或某个单独上游提交的因果收益。
11-03 及更早报告仍各自固定原 TC/TN/核心与插件来源。

## 7. 证据位置与后续边界

本报告依据已复制到本目录的 JSON 回执与日志；原始命令、实际解释器、环境变量、
affinity 以及前后源码哈希以各记录为准。本地 STATE 保留运行原件，报告目录收录：

- CPU 重点：[完成回执](cpu-focused-r2.json)、[日志](cpu-focused-r2.log)、
  [JUnit](cpu-focused-r2.xml)；[首轮超时回执](cpu-focused-r1.json)及[日志](cpu-focused-r1.log)。
- CPU 核心：[回执](cpu-core-fusion-r1.json)、[日志](cpu-core-fusion-r1.log)、
  [JUnit](cpu-core-fusion-r1.xml)。
- CUDA 重点：[r3 完成回执](cuda-focused-r3.json)、[日志](cuda-focused-r3.log)、
  [JUnit](cuda-focused-r3.xml)；[r1 超时回执](cuda-focused-r1.json)及[日志](cuda-focused-r1.log)、
  [r2 超时回执](cuda-focused-r2.json)及[日志](cuda-focused-r2.log)。
- CUDA smoke：[回执](cuda-bootstrap-r1.json)及[日志](cuda-bootstrap-r1.log)。
- capture RNG：[回执](capture-rng-core-r1.json)、[日志](capture-rng-core-r1.log)、
  [诊断脚本](core_capture_random_probe.py)。
- SVD 单例：[完整数组与误差](svd-near-below.json)、[回执](cuda-svd-near-below-r1.json)、
  [日志](cuda-svd-near-below-r1.log)；沿用[原诊断脚本](../2026-11-01-fix-flaw-verification/spectral_probe.py)。
- benchmark 工具：[回执](harness-version-tools-r1.json)、[日志](harness-version-tools-r1.log)。

后续只在实际完成的范围内回填结果；尚未运行的边界不算失败，也不算支持。
本轮重点复验不能覆盖历史完整回归、核心全 tier、独立 wheel 安装或发布验收。
开发状态见[开发计划](../../development-plan.md)，未闭合需求见
[core-gaps](../../jittor-core-gaps.md)，正式性能与历史证据见[性能报告](../../performance.md)。
