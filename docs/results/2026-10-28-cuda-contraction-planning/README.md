# CUDA-only 收缩规划缓存：独立验收

日期：2026-10-28。当前保留实现为 `86cef497`，不是上一份已撤回的全局缓存
`9e53d77f`。两轮 CUDA A/B 已完成：24 组真实 PyTorch oracle 和 12 组
插件直接对照通过各自门禁，运行时源码稳定。独立全量 CPU 为 1183 passed、
8 skipped，CUDA 为 1190 passed、1 个既有 strict xfail，双端各 1191 节点。
按 CUDA-only 有限范围保留，不宣称普遍加速；没有提交、推送或发布新 wheel。

本轮观察到 n6/d3 求导 p50 两轮下降约 6.5% 和 5.7%；前向仅下降约 0.9%
和 1.5%，没有复现旧候选 6%–11% 的前向幅度。n12/d4 求导第二轮的 p50/p90
则分别回退约 5.1%/20.7%。因此不能只凭局部中位数称所有 CUDA 工作流改善，
也不能把旧候选的 GPU 收益直接赋给新实现。

本轮没有 CPU 性能比较。CPU 保留原生 planner，不等于已经证明零额外开销或
CPU 速度不变；入口仍有 CUDA 模式判断。

## 1. 来源与实现范围

| 角色 | 固定来源 |
| --- | --- |
| 对照 B | 插件父提交 `6c0b4c26aee5bbc36d322240f6dfed8d2978ca14` 加已验收 metadata/batched-matmul 补丁；`backend.py` SHA256 `558b52a3d78647ae8798ffe043df438000a903423cc44dc8686690c4b38cb78f` |
| CUDA-only 候选 C | 同父提交，`backend.py` SHA256 `86cef49700c6ec88e8ae0bb62c5261a2894e656f70390ebcc1bd5d1736a2b64d`；256 项有界不可变 shape/axes 规划缓存 |
| Jittor | `8657475f510f28a3157d1316b8132b905a081037`，tree `aac8abdcf21fb2ee02d769582a3218d980f7d3f0`；没有核心修改 |
| 调用方 | TensorCircuit-NG `e606e50b3b692315ea67f8c9da0378094570e77c`（1.8.0）、TensorNetwork-NG 0.5.1 |
| 独立参考与依赖 | 真实 PyTorch 2.5.1+cu121；Python 3.11.13、NumPy 1.26.4、SciPy 1.17.1 |
| 硬件与 CUDA 栈 | NVIDIA L20Z，UUID `GPU-04c7f6a8-7ff5-8cac-32ff-3e838a6f8611`；Jittor CUDA 12.2/cuDNN 8/CuPy 13.6.0，PyTorch 使用其 wheel 栈，关闭 TF32 |

缓存只保存置换、矩阵形状和输出形状，不保存 Var、输入、梯度或计算图。
CUDA 模式下还经只读 `jt.core.dispatch_context` 确认实际 dispatch；显式
CPU placement 保留原生路径，host 存储驻留不误当作显式 CPU 图放置。
普通 Var、同 dtype 的 float32/64 或 complex64/128、显式收缩轴且收缩维
一致并大于 1 才进入计划；integer axes、BatchedVar、singleton 收缩、空维
及未满足条件的其他输入继续回退。每次读取新 shape 快照，不按对象 identity
缓存可能变化的形状。

与旧候选相比，去掉四次重复布局查询，保留原生 planner 完全相同的
permute → reshape → `jt.matmul` → reshape 顺序，包括非连续与 transpose
输入的 reshape 节点。`K.matmul` 快路的布局/transpose AD 守护未删除。
这是插件 Python 规划复用，不是 kernel、函数编译或 state 缓存。

本轮 B 已包含之前的 shape/batch-matmul 优化，不是原始 `6c0b4c26` 文件。
旧 [metadata/matmul A/B](../2026-10-28-plugin-optimization/README.md) 与
[全局缓存试验](../2026-10-28-contraction-planning/README.md)保持原来源，
不合并计分、不补写为当前运行时结果。

## 2. 测量口径与全部 CUDA 结果

同输入、complex64 状态/矩阵和 float32 参数，TFIM RZZ/RX ansatz，
`expectation_ps` 与 plain contraction。每项首次调用后 warmup 3、repeat 30，
每次 fresh call 并同步完整输出/梯度；前向 inference。host fetch、设置与
输入迁移不计入稳态时间，现有编译缓存不清空。两轮反转 case、插件及框架顺序。
数值线程 1、实际主线程 affinity `[40]`，不是多核吞吐上限。

Jittor 与 PyTorch 分离解释器，完整值/梯度、shape/dtype、有限性、真实设备、
首末输出重现、固定输入、源码与硬件边界均检查；容差保持
`rtol=2e-4, atol=2e-5`。所有 12 组直接对照的已比较输出最大绝对差均为 0。
数值通过不代表尾延迟稳定，也不外推未测的 dtype、shape 或 workload。

下表每格为 **p50 / p90**；B、C 的耗时单位为 ms，比值小于 1 表示分子更快。
B/PyTorch 与 C/PyTorch 各自使用其独立 pair 的 oracle，C/B 是插件直接比值，
不通过跨框架比值相除得到。64×64 matmul 是未改变的控制路径，不将它的
波动计为缓存收益，也不据此归一化线路结果。

| 轮次 | 工作流 | B（ms） | C（ms） | B/PyTorch | C/PyTorch | C/B |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 64×64 matmul | 0.040 / 0.051 | 0.041 / 0.057 | 0.794 / 0.803 | 0.815 / 0.892 | 1.031 / 1.102 |
| 1 | 64×64 matmul AD | 0.185 / 0.225 | 0.191 / 0.249 | 0.223 / 0.261 | 0.229 / 0.287 | 1.032 / 1.107 |
| 1 | n6/d3 前向 | 20.135 / 21.061 | 19.953 / 27.527 | 0.895 / 0.902 | 0.918 / 1.233 | 0.991 / 1.307 |
| 1 | n6/d3 AD | 27.272 / 29.206 | 25.510 / 27.245 | 0.637 / 0.646 | 0.590 / 0.601 | 0.935 / 0.933 |
| 1 | n12/d4 前向 | 57.600 / 65.431 | 58.645 / 64.862 | 0.928 / 0.964 | 0.896 / 0.943 | 1.018 / 0.991 |
| 1 | n12/d4 AD | 77.702 / 111.914 | 74.491 / 110.782 | 0.629 / 0.859 | 0.605 / 0.838 | 0.959 / 0.990 |
| 2 | 64×64 matmul | 0.041 / 0.052 | 0.041 / 0.052 | 0.774 / 0.712 | 0.848 / 0.818 | 1.003 / 1.004 |
| 2 | 64×64 matmul AD | 0.200 / 0.239 | 0.178 / 0.204 | 0.241 / 0.269 | 0.206 / 0.217 | 0.891 / 0.853 |
| 2 | n6/d3 前向 | 20.131 / 21.000 | 19.837 / 20.859 | 0.907 / 0.920 | 0.887 / 0.908 | 0.985 / 0.993 |
| 2 | n6/d3 AD | 27.087 / 28.897 | 25.550 / 27.506 | 0.626 / 0.624 | 0.581 / 0.592 | 0.943 / 0.952 |
| 2 | n12/d4 前向 | 60.227 / 66.392 | 59.687 / 65.948 | 0.961 / 0.957 | 0.938 / 0.992 | 0.991 / 0.993 |
| 2 | n12/d4 AD | 76.209 / 114.231 | 80.096 / 137.881 | 0.634 / 0.926 | 0.663 / 1.088 | 1.051 / 1.207 |

n6 求导两轮 p50/p90 都下降；前向的 p50 只有小幅改善，第 1 轮 p90 回退约
30.7%，甚至慢于该 pair 的 PyTorch p90。n12 前向 p50 一升一降，求导从
第 1 轮改善变为第 2 轮回退；后者 p90 为 PyTorch 的 1.088 倍。
这类反例与全部样本保留，不删长尾或追加重测来挑选较好结果。

新实现的两轮线路前向 p50 为各自 PyTorch 的 0.887–0.938 倍，求导为
0.581–0.663 倍。这说明这些点的中位数有优势，但大部分优势已存在于 B，
不能全部归因于本次缓存。表内六项两轮的候选/PyTorch p50 均小于 1，也
不能外推 CPU、MPS、solve 或宣称主要功能全面超过 PyTorch。

## 3. 正确性与失败尝试

最终新增文件 `tests/test_tensordot_cuda_plan.py` 共 20 项，在 CPU/CUDA
各 **20 passed**，done 均退出 0、来源检查无 issue。覆盖四种浮点/复数 dtype、
重复计划但动态新输入、特殊输入回退、有界缓存逐出、显式 CPU placement 与
FollowRuntime host staging 的值/真实设备/两路梯度。原 33 项通用收缩回归
继续保留，包括实际 operand/base AD、非连续 cotangent、别名、HVP、native
及 nested batching。随后重新执行当前源码的双端完整套件，不拼接旧通过数
冒充本轮全量。

前期失败记录保留，不算作最终通过，也不静默删除：

- 初版 CPU 定向 89 passed；该测试版本尚未包含最后新增的两个 staging 用例。
- 第一次 CUDA 尝试在导入阶段因临时 `queue.py` 遮蔽标准库 `queue` 失败，
  未进入 pytest；协调脚本改名为 `run_gates.py`，不是数值问题。
- 后续 CUDA 初版定向为 87 passed、2 failed。失败来自测试把 `.cpu()` 的
  host 驻留误当作显式 CPU 图 placement，路由断言错误；读取核心实现后，
  改用原生 construction placement 构造显式 CPU 输入，并先断言其 metadata
  与 dispatch，保留值和两路梯度检查。另增两个 FollowRuntime host staging
  对照用例，检查行为与 native planner 相同。运行时 `86cef497` 未变。

| 当前源码完整回归 | pytest 结果 | 节点数 | pytest / 外层耗时 |
| --- | --- | ---: | ---: |
| CPU | 1183 passed、8 skipped | 1191 | 1322.87 / 1335.20 s |
| CUDA | 1190 passed、1 strict xfail | 1191 | 1344.71 / 1372.64 s |

双端 done 均为退出 0、`passed=true`、`source_unchanged=true`、`issues=[]`。
CPU skip 是需要真实 CUDA 的跨设备路径；CUDA 唯一 strict xfail 是已有 CuPy
13.6.0 负 stride 导出使用 unsigned division 的 producer 问题，不算功能通过。
独立节点审计确认双端 1191 项同序：旧 1171 项全部保留，新增 20 项、删除 0。
8 个 CPU skip 全部在 CUDA 通过，CUDA 的唯一 strict xfail 在 CPU 通过，
没有新增 skip/xfail。
Black 60 个文件、mypy 5 个源文件、capability check 与 diff check 均通过。
新 wheel 构建和独立安装验收未执行；不移用旧 `558b52a3` 的验收声明。

## 4. 证据位置与后续边界

原始证据保存在共同父目录
`jittor-lab/_state/p3-cuda-contraction-20261028.P640as/`：

- `formal-plugin-ab-cuda-r1.ghghyb8o/`
- `formal-plugin-ab-cuda-r2.b6gg7h2i/`
- `plan-final-{cpu,cuda}.{done.json,nodeids.json,log,xml}`
- `target-cpu.*`、`target-cuda.log`、`target-cuda-validated.*` 与初始测试文件快照。
- 完整回归的 `full-{cpu,cuda}.{done.json,nodeids.json,log,xml}`，包含退出状态、
  来源与原始证据哈希。

机器可读结果与节点/证据审计见 [summary.json](summary.json)，导出后
`ready_to_export=true`、`pending=[]`、`audit_issues=[]`，文件 SHA256 为
`01db6d669137a0e7a59a82c91f0fdd13691981ad10a00e6a58a262ad60c86bf9`。其性能门禁
判定是否满足数值、来源、硬件与测量协议；`performance_decision` 的
`not_assessed` 不代表实验缺失或全部未通过，而是机器审计不自动判断是否值得
保留优化。本报告根据混合性能结果作出有限保留决定，保留全部回退反例。

[candidate.patch](candidate.patch) 只包含精确 `558b52a3` → `86cef497` 的
运行时差异，用于独立复现目录恢复 A/B 来源，不包含其他工作树修改。它是
zero-context unified diff，应用时需 `git apply --unidiff-zero`；已对精确
来源完成正向与反向只读 `--check`。使用前核对两端 SHA256，不自动修改当前
开发 checkout，也不把该补丁当作从干净 `6c0b4c26` 开始的完整补丁。

这批没有运行新的 cProfile/CUPTI，不将旧候选 profile 数字标记为新实现。
已有 Jittor core-gaps 未因此关闭，也没有把插件缓存或测试修正新增为核心缺陷。
后续批量测量、native batching、原生 scan 适配和内部 AD capture 属于各自独立
的实现/验收范围，见[性能报告](../../performance.md#3-优化顺序与责任划分)。
