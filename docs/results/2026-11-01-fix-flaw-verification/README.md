# fix-flaw 更新复验与 GPU 性能

日期：2026-11-01。本轮针对上游更新复跑旧反例和受影响回归，并重新测量 GPU；不修改插件运行时代码，不发布新 wheel。旧三个正确性反例及所测 batched solve 性能缺口已在下述范围闭合；近重谱精度、冷启动与未覆盖规模仍有边界。

## 来源与范围

| 组件 | 固定来源 |
| --- | --- |
| Jittor | `514flowey/jittor:fix-flaw`，`d373fc34b4a1ad692d43ef104a4ebd9a501279f7`，tree `c2cc198c6518a5f8eff451b7b96bca3d009f6010`，clean detached worktree |
| 插件 | `70fe430da24530f0b204c32137460a4f3573a1b3`；运行时 `backend.py` SHA256 `09cf208cd37782364104283c4537dd288c1011e3a4a0deb6345e845ddcea8571`；测试前仅删除 ACL 活动验收条目，冻结该文档 dirty 状态 |
| 性能 worker | SHA256 `d9ceb696f8a4d34f9cf262acb555563e87a6d92379f03cba88efd02960d3fb90`；只在大阶段边界打印进度，不插入逐样本计时循环 |
| TensorCircuit-NG | `e606e50b3b692315ea67f8c9da0378094570e77c`，1.8.0；保留用户已有文档改动，无运行时修改 |
| 依赖与参考 | Python 3.11.13、NumPy 1.26.4、SciPy 1.17.1、TensorNetwork-NG 0.5.1、CuPy 13.6.0；独立真实 PyTorch 2.5.1+cpu / 2.5.1+cu121，不同解释器 |
| 硬件 | NVIDIA L20Z，driver 550.127.08；Jittor CUDA 12.2.140/cuDNN 8，编译目标 sm90；单卡性能用 GPU0，多卡控制另用 GPU1 |

GPU0 UUID `GPU-04c7f6a8-7ff5-8cac-32ff-3e838a6f8611`；GPU1 UUID `GPU-16d54202-c791-a3a4-61ac-282173c8a225`。
核心 worktree 位于 `jittor-lab/worktrees/fix-flaw-20261101`。数值回归复用前一轮的独立 Python 依赖环境，
通过显式 `PYTHONPATH` 与实际 `jt.__file__` 核对选择新核心。
正式性能及 profile 改用 `/tmp/jttc-fix-flaw-20261101.5msCgF/performance-venv/bin/python`，
按 `performance-requirements.txt` 离线安装相同依赖版本，将新核心、插件及 TC editable 安装；
清除 `PYTHONPATH` 后仍能选择新核心，见 `performance-environment-preflight.json`。
这是源码 editable 环境，不是新 wheel 发布验收；原数值环境和共用环境没有改装。
CPU 单测、CUDA 单测和 CUDA 正式性能各使用新的独立缓存；框架首次导入和数值任务串行。
插件常规差分使用独立 CPU PyTorch fixture；谱探针、跨 GPU 控制和正式 GPU 性能使用独立 CUDA PyTorch。
上游 SGD 的独立参考轨迹在 Torch CPU 计算，不因解释器安装的是 CUDA wheel 就声称该参考运行于 GPU。
每份 `.done.json` 记录命令、环境、源码/运行时哈希、退出码及超时；CUDA 回执另记录运行前后设备边界，CPU 回执按启动器约定不采样 GPU。
主目录 Jittor 的分支、安装来源和保留文档没有改动，也没有 cherry-pick 或推送 Jittor。

本轮限定 CPU/NVIDIA CUDA。ACL 指 AscendCL/昇腾 NPU 路径，不属于此插件当前验收前置；
移除活动文档中的 ACL 真机待办，不删除上游实现或历史证据。
旧 `b930ee102` 的 CPU 全量、GPU 计时及失败仍归旧报告，不能重标成本轮通过。

## 旧正确性反例

### 近非零谱隙：关闭旧固定阈值反例，保留精度边界

原输入 `H=diag(1,1+2^-19)` 的 CUDA complex64 相位不变最大向量投影损失原样复跑，
以实际 dtype 舍入后的输入计算独立解析梯度/HVP，并用独立 CUDA PyTorch 交叉检查。

| 控制 | 梯度相对 L2 误差 | HVP 相对 L2 误差 |
| --- | ---: | ---: |
| eigh，gap=2^-19 | 0 | 3.245e-8 |
| eigh，gap=2^-15 | 0 | 3.245e-8 |
| SVD，gap=2^-19 | 3.860e-8 | 6.467e-8 |
| SVD，gap=2^-15 | 3.860e-8 | 5.699e-8 |

上述投影及损失均精确吻合解析值，不再出现旧版梯度/HVP 全零、相对误差 1 的反例。
源码改用 detached 重构/正交残差估计分解分辨率，SVD 使用 `(s_j-s_i)*(s_j+s_i)` 计算平方谱隙；
二维 CUDA Jacobi SVD 另从返回向量重读奇异值。不等于任何非零谱隙都无条件保留。

Jittor 的 20 案例均完成：18 个非重根数值案例含 20 个逐 batch 成员，梯度/HVP 均有限且非整块零；
另 2 个精确重谱是策略控制，不要求依赖单一任意基向量的损失存在唯一导数。
**完成不等于 20 项精度通过。** 例如 complex64 旋转 near-below SVD 的 projector/G/HVP
相对误差约为 `0.3345/0.4612/1.5216`，前向已经偏离，不能全部归因于 AD。
旋转、batched 和 complex128 的完整误差保存在 `spectral-summary.json`；未记录当前 residual/keep mask，
不能仅凭误差认定新的阈值错误，也不能将这些输入列为精度验收通过。

Torch 为 17 completed / 3 HVP 异常：`eigh/complex64/below` 与两个精确重谱控制触发
phase-invariance backward 检查。一个普通案例没有完整 Torch 配对；两个重谱控制不作数值评分。
因此汇总审计保留退出码 2，不宣称全矩阵配对通过；它不否定独立解析对角控制，也不是新的 Jittor 失败。
探针只将旧阈值字段改名为 `legacy_threshold`，输入、计算图与参考算法未改；该字段不是新核心阈值。
物理设备证据为 host fetch 前的同步、location/device_id 断言，不冒称导出了每个谱张量的 driver allocation。

### capture：混合外部求导不再静默丢梯度

原 direct/mixed 两个 CUDA float32 探针均通过。direct 前向为 4/9/16，mixed 为 6/12/20；
首次 eager 梯度分别为 4/5。真实 capture/replay 后四次外部求导均明确抛 `RuntimeError`，
不再把混合路径 `step(x)+sum(x)` 的梯度错误返回为 1。
这是 `record=False` 的安全拒绝，不是支持可组合外部 AD，也不是 CUDA graph 性能验收。
`interop-summary.json` 核对解析值、错误类型/信息与真实 capture/replay 计数。
capture 探针只有 location/device_id 断言，不套用下述 placement 的 driver allocation 证据。

### placement：双向跨卡常量导数保持目标设备

source/ambient 为 GPU0/GPU1 与 GPU1/GPU0，各跑五类独立新进程控制：标量损失、实数 sum、
复数 real/sum、clone 后 real/sum、ones_like。Jittor/Torch 共 20 子结果、10 对比较全部通过。
完整数值、shape、dtype 相同；source/import/value/loss/gradient（或 ones_like）的 Var/Torch metadata
与 CUDA driver allocation 均在 source，同步与 host fetch 前后保持相反的 ambient device。
不通过在 adapter 事后搬运梯度修补，不扩大为任意 GPU 间迁移、流或求导组合已验收。
原始子进程结果与五份稳定来源回执由 `summarize_interop.py` 离线复算。

## 关联回归

| 回执 | 结果 | 范围 |
| --- | --- | --- |
| `upstream-boundaries-cuda` | 7 passed | capture 的六项直接/闭包/混合拒绝与无关 AD、常量、内部 backward 控制；多卡项含两个方向×native/DLPack×六条导数链的 24 个子控制 |
| `plugin-linalg-cuda` | 48 passed，1605.57 s | inverse/det、QR/RQ、SVD/eigh、solve 双输入 HVP、scan、纠缠线路 Hessian、联合 SVD 梯度，以及 8 比特未截断 MPS 完整 state/value/gradient 对 dense |
| `upstream-spectral-cuda` | 55 passed、55 deselected，343.43 s | CUDA 重复/零谱、矩形、dtype、近谱 gap/尺度/维度控制；未选中 CPU 案例，不是 skip |
| `upstream-solve-cuda` | 4 passed，223.98 s | native dispatch、batch 数值、奇异矩阵异常、大矩阵分流控制 |
| `upstream-hvp-cuda` | 14 passed、38 deselected，497.21 s | batched solve 的 float64/complex128 有限差分；eigh 值/向量、SVD 值/高矩阵/宽矩阵/重构的实数与复数 HVP |
| `upstream-sgd-cuda` | 2 passed，301.31 s | 五类 per-buffer first-touch/暂停恢复轨迹及暂停时 checkpoint；各含 CPU、CUDA portable、CUDA fused，独立 Torch CPU 参数与动量 buffer 参考 |
| `plugin-device-sampling-cuda` | 29 passed、1 xfailed，117.39 s | DLPack 布局/所有权与 CUDA 2/3/5 比特 MPS 重复测量采样；预期失败仅为 CuPy 13.6.0 的负步长 producer 元数据，不是 Jittor 测试通过 |
| `plugin-linalg-cpu` | 48 passed，597.71 s | 与 CUDA 同一组插件 linalg/HVP、联合 SVD 梯度及 8 比特未截断 MPS 对 dense 控制 |
| `upstream-spectral-cpu` | 55 passed、55 skipped，131.06 s | CPU 重复/零谱及近非零谱隙控制；skip 均为该 CPU build 不可用的 CUDA 参数项，原因见下 |

solve 的原生路径测试实际确认一次 forward+backward 为两次 `cublas_solve_batched`、没有 `numpy_code`。
奇异矩阵错误检查仍保留。大矩阵测试在 n=257 检查分流，数值部分临时调低分流阈值后使用 n=7；
不能把它写成 n=257 数值/性能验收。不同测试可能覆盖相同合同，不拼接成全量套件计数。

上游 `_helpers/pytest_policy.py::_backend_markers` 为该目录全部用例添加 `cpu` 标记，
所以 `-k cpu` 也选中带 `cuda` 参数的用例；它们在独立 CPU build 被 device fixture 明确跳过。
这些按原始 XML 记 skip，不重标为通过或 deselected；CUDA 参数已另在 CUDA 进程运行。

## GPU 性能与后续

### 两轮正式性能

固定 complex64、seed 20261016、GPU0、单数值线程，warmup 3；n4 MPS 采样 35 次，其余 30 次。
R1 为 PyTorch-first，R2 为 Jittor-first，并反转配置顺序。双方始终是独立新进程；
性能缓存独立于单测缓存，轮次间不清空。每次重新调用并同步完整结果，不能把 R2 称为隔离冷启动。
任务允许 CPU 40–47，实际数值 worker 的 affinity 为 CPU 40；原始环境与设备证据保留在各回执。

下表为 Jittor/PyTorch 的稳态 p50，低于 1 表示 Jittor 更快；不是首次调用或裸 kernel 耗时。

| workload | R1 | R2 |
| --- | ---: | ---: |
| dense n12/d4 前向 | 0.900746 | 0.955531 |
| dense n12/d4 value-and-grad | 0.604526 | 0.626201 |
| solve，A=(4,32,32)、B=(4,32,4)，value-and-grad | 0.551874 | 0.467071 |
| MPS n4/d2 value-and-grad | worker 900 s timeout，无比值 | 0.513742 |
| MPS n12/d4 value-and-grad | 0.569380 | 0.541307 |

`performance_summary.py --strict` 离线审计实际退出 1：9 passed、1 timeout，global issues 为空，
不是全部通过。九个有效配对的完整输出/梯度、首尾重复性、MPS/dense 参考、实际设备、
来源、依赖和协议门禁均通过；p50/p90/mean/max 比值均小于 1。完整逐次样本、绝对耗时、
first-call、误差与审计门禁见 `performance-summary.json` 和各 `perf-r*/report.json`。
所测点的稳态优势不能推广到全部 API、规模、dtype 或首次调用，也不与旧核心数字混算加速比。

R1 n4 的最后未结束阶段是 `mps-dense-validation`，此前 first-call、warmup、samples、
repeatability 和 output-validation 均已结束。由于没有最终 Jittor JSON/NPZ，该轮无有效比值。
900 s 是整个 worker 的上限，不是 dense 核对或一次 AD 的耗时；外层回执 exit 1、timeout false
表示包装程序正常收尾，不推翻内层超时。R2 完整通过不覆盖或删除 R1 的失败。

首次调用的两次只读快照记录了 reduce/add、array/cast JIT 编译；采样时 CUTT 已加载。
所采编译器与 16 个编译池进程 affinity 为 CPU 40，另一个 helper 仍为 CPU 40–47。
这是局部编译活动和启动配置的证据，不是完整耗时分解，也不能反推旧 b930 超时的阶段或根因。
原始进程关系、源码机制和终态核对见 `mps-startup-observations.md` 及同名 JSON。
后续应分别测量冷启动、缓存命中和额外 dense 校验，并区分测试配置与核心实现的责任。

### 一次被拒绝的环境启动

首次正式启动复用旧数值解释器，但维护中的 `tools/performance/run.py::worker_environment`
会清除 `PYTHONPATH`，worker 因而退回旧 editable 的 `fix-flaw-20261031`。初始化进程此前
正确导入了新核心，不能代替 worker 的实际来源。日志中不同缓存段 `809778f7f99b` 与
`56e642312307` 分别精确对应新旧 bootstrap 路径的 MD5 前 12 位，不是 OMP 配置导致。
框架导入/JIT 在源码 tree 校验之前，故错误环境先开始编译；尚处于 setup，未开始 first-call
时发现并主动终止。原始请求、Torch 结果和日志保留在 `rejected-performance-environment/`，
不生成 Jittor 比值、不伪造正常完成回执，也不记为 900 秒 timeout。
这是本轮实验环境接线错误，不是新 Jittor core-gap，不能解释历史 10-31 的 900 秒超时。
改用直接安装新核心的专用性能环境后重新开始两轮，不改变输入、线程、同步、样本数或时限。
机制与只读证据见 `cache-key-audit.md`。
新环境 `performance-installed-smoke-verified` 已核对实际模块、缓存与 CUDA0 驻留。
前一份同类辅助 smoke 在打印记录时误将 `device_id` 属性当作方法，保留其 TypeError/退出 1；
修正诊断脚本后通过，不是核心或数值失败，也未修改正式性能 worker。

### 独立 solve profile

在同一冻结源码、同一输入和同一 GPU0 上，分别使用新进程运行 Python 与 native profile，
各记录 10 步。正式 warmup/repeat 基线之后才插桩；每步同步并检查设备，导出最后一步的完整
value/A/B 梯度，与基线和独立 GPU Torch 比较。两个 profile 均通过，未将插桩样本加入正式比值。

native trace 无截断：10 steps、220 operators，实际 20 次 `cublas_solve_batched`、0 次 `numpy_code`。
每步一次前向和一次伴随原生求解；Python 层 `_solve_matrix` 的额外包装调用通过 `known` 解保留
高阶联系，不等于第三次原生求解。两路及高阶求导、奇异输入错误检查仍由前述定向回归覆盖。

该 trace 的 wall 为 8.706926 ms，Python/构图约 3.970 ms、operator launch 约 4.237 ms；
GPU busy 为 1.555923 ms（wall 的 17.87%），230 次 kernel、60 次 copy/memset，设备活动均已归属。
其中 20 次 DtoH 仍用于 solve 状态读取，不能为减少同步而去掉奇异矩阵错误检查。
小规模接口仍有构图与提交开销，但旧的 batch callback 瓶颈已不在当前路径。
调用栈显示的 adapter 行号只定位发起调用的位置，不等于这些核心算子开销归插件所有。
以上是插桩诊断，不是新的正式速度比，也不与旧 trace 拼接成固定条件的 A/B。

完整 trace、Python profile、输出数组和独立核对见 `profile-solve32b4-*` 与 `profile-sequence.json`。
native 末步对 Torch 的 value/A/B 最大绝对误差分别为 `4.768e-7/1.503e-8/4.532e-8`；
Python profile 对应 `2.384e-7/1.503e-8/4.532e-8`。不是每个插桩步都单独导出了数组。

## 后续与证据入口

- 当前未闭合事项见 [core-gaps](../../jittor-core-gaps.md)：近重谱 SVD 精度、MPS 启动/规模边界、
  native vmap 扩围及小常量/融合/metadata 等性能需求。已解决项不继续列为待上游修复。
- 插件可独立推进更广 GPU 性能矩阵、显式 native vmap 集成、确定性内部 AD step capture，以及
  保持别名和高阶梯度合同的规划/元数据优化；不因某个核心路径修复就解除未复验的插件守护。
- 本轮没有重新运行完整 CPU/CUDA、完整 core tier 或新 wheel 安装验收；不升级 beta 声明，
  不将旧全量结果与本轮定向结果拼接成新全量通过。

复算入口为 `verification-summary.json`、`interop-summary.json`、`spectral-summary.json`、
`performance-summary.json` 和 `profile-sequence.json`；前四类的离线汇总脚本一并保存，
profile 另保留执行计划、完整数组与逐项核验结果。
谱审计退出 2 保留 Torch 对照的三项 HVP 异常，精度误差另见逐例记录；正式性能审计退出 1 保留一次超时，
不隐藏失败或只归档成功日志。逐条命令、环境与来源见 `.done.json`，正式请求见各 `perf-r*/request.json`。
附件按原始字节归档，SHA256/字节数见 `manifest.json`；源码工作树、编译缓存、虚拟环境和未采用草稿不归档。
