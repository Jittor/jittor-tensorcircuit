# fix-flaw 候选验证与性能抽测

日期：2026-10-30。此报告是新核心的定向验证，不是新的完整 beta 或 wheel 验收。

## 1. 固定来源与范围

| 组件 | 实际来源 |
| --- | --- |
| Jittor | `514flowey/jittor:fix-flaw`，`81d0bdf2ec023ccf2cf86b42a2c8f99a92c81b0d`，tree `4e86d4d5e2773acd885bff9ce962ff875feb13d0`，版本 `2.0.0` |
| 插件 | `ccc63f616c6fe1eb1c6225102caa9f85e32883d6`，分支 `xiahzuo/jittor-backend-p3`；运行时代码未修改 |
| backend.py | SHA256 `86cef49700c6ec88e8ae0bb62c5261a2894e656f70390ebcc1bd5d1736a2b64d` |
| TensorCircuit / TensorNetwork | TC `e606e50b3b692315ea67f8c9da0378094570e77c` / 1.8.0；TN-NG 0.5.1；TC 仅有用户保留的文档改动 |
| 公共依赖 | Python 3.11.13、NumPy 1.26.4、SciPy 1.17.1 |
| 参考框架 | 独立 PyTorch 2.5.1+cpu / 2.5.1+cu121；不与 Jittor 同解释器导入 |
| CUDA | Jittor CUDA 12.2.140/cuDNN 8、CuPy 13.6.0；NVIDIA L20Z，实际编译 sm90；性能设备 UUID `GPU-04c7f6a8-7ff5-8cac-32ff-3e838a6f8611` |

`8657475f` 是本候选祖先，不需要补 cherry-pick。新核心使用独立 worktree 和
虚拟环境；主目录 Jittor 的分支、共用安装及用户保留的三个文档未修改。
CPU/CUDA profile 在首次 import 前确定，框架进程、不同设备和正式计时串行执行。
CPU 使用 `JT_BUILD_USE_MKL=0`、`JT_BUILD_USE_BLAS=1`，关闭 torch shim。
每次运行均核对核心、插件、TC 的前后来源及插件全部运行时文件哈希。

旧核心 `8657475f` 上的 1191 节点全量结果仍只属于旧核心。本候选没有运行新的
1191 节点完整插件套件、完整上游 core tier、独立 wheel 安装或发布验收，
也没有覆盖所有 torch shim、cuDNN/NN 或 ACL 改动。能力矩阵评级不变。

## 2. 正确性结果

| 范围 | CPU | CUDA | 解释 |
| --- | --- | --- | --- |
| 插件 9 文件定向回归 | 198 passed | 198 passed | AD/pytree/alias、包装复用、matmul、收缩缓存、Pauli power、native linalg、联合 SVD、MPS 梯度与测量采样 |
| 原有独立原生探针 | 57 完成，53 合同通过、4 未闭合 | 同 CPU | 每项独立进程；28 个旧失败转为通过，旧通过项无回退；无崩溃、无超时 |
| 新增独立 AD 扩围 | 19 passed、4 failed | 同 CPU | 失败均为 execute 内同步输入后的二阶断链，不作 xfail 隐藏 |
| 上游新增定向用例 | 140 passed、140 deselected | 同 CPU | 转置 operand、复数 pow、legacy linalg HVP；只选择对应设备 |
| replay 保存读取者 | 1 passed | 1 passed | 每设备 1 个测试、内部 3 个 direct/transitive/alias 场景 |
| 默认梯度策略的同步输入观察 | 16 完成，4 通过、12 二阶错零 | 同 CPU | 16 项前向/一阶全部正确；直接属性和嵌套保存均覆盖 |
| 复数 pow 扩围 | 58 完成，Torch 38 对齐 / 20 差异 | 同 CPU | 6 项有限非零输入数值缺陷、14 项零底兼容约定差异；无框架异常 |

定向文件为 `tests/test_autodiff.py`、`test_autodiff_wrapper_reuse.py`、
`test_matmul_fastpath.py`、`test_tensordot_cuda_plan.py`、`test_pauli_power.py`、
`test_native_linalg_ad.py`、`test_complex_svd_joint_ad.py`、`test_mps_qr_regression.py`
和 `test_measure_sample.py`。保留 n8 MPS 完整梯度及 2/3/5 比特重复 lazy
测量/采样回归，不以逐索引同步规避生命周期问题。

原生 57 项仍未闭合的是整数 fmod/mod/floor_divide 零除数的 PyTorch 异常合同，
以及 replay 返回值的外部 AD。外层退出 0 只表示全部 case 完成，不等于 57 项通过。
完整节点、结果、原生数值、来源及证据哈希见 [verification-summary.json](verification-summary.json)。

### 2.1 已闭合的旧复现

- 转置中间 operand 梯度：原有每设备四 dtype × 左/右/双侧共 12 项通过；
  新增广播两路梯度、交叉 HVP、self-alias、lazy/已物化输入的 12 项也通过。
  上游回归另覆盖双重转置和前向避免转置拷贝。插件 transpose 守护未删除；
  放开快速路径还需要独立集成回归和性能 A/B。
- 普通 lazy 保存输入：原有 16 项全部通过，包括此前失败的 dict 与混合嵌套；
  新增 shared/cycle 两 dtype 控制组通过。不能将后述同步边界写成“普通嵌套容器仍不支持”。
- 一般复数 pow：原有 complex64/128 × 整数/非整数/复数指数六项通过，
  不再缺 kernel。新扩围的 branch cut、广播两路梯度、非零二阶和显式
  complex128 张量指数控制均通过。
- legacy ComplexNumber 的 inv/eigh/qr/svd 已桥接到可微 native complex；
  上游两端四项 HVP 通过。通用 callback 的高阶支持不能由此外推。

### 2.2 剩余的保存输入与 callback 边界

严格模式 `missing_grad_error=1` 下，float32/complex64 × nested/shared-cycle
四项在第二次 `jt.grad` 报 missing differentiable path；对应 lazy 四项通过。
默认 `missing_grad_error=0` 的每设备 16 项观察进一步确认：两 dtype ×
直接属性/嵌套保存 × 不同步/同步输入/同步输出/两者同步。前向与一阶全部正确，
12 个 execute 内同步案例的二阶均为零，4 个 lazy 控制组正确。
同步输出也会物化其依赖的 taped input；这不是 Function 返回后再物化输出的复现。
float32 二阶期望 `[12,-9]`，complex64 期望 `[12-6j,-9-3j]`。

源码链明确：`Function._run_call` 先执行 `execute`，再 `tape_together`，最后
`_rebind_saved_inputs`。保存的 taped input 在 execute 内已 finished 时，
`function.py:211–214` 跳过重绑，backward 图失去到调用方输入的联系。
不能简单删除该 guard：`VarHolder::_input` 禁止读取已执行 Var 的输入；
需正确保留同步前的输入对应关系、alias 和生命周期。未修改核心来绕过此边界。

`numpy_code`、`jt.code`、multi-grad code 的独立测试在两端均确认：前向/一阶正确，
重复二阶请求明确拒绝。这是稳定失败，不是已实现通用高阶规则。
自定义 Function 的同一预建 loss 在 backward 抛错后重试，两端仍是首次保留用户
`RuntimeError`，第二次变为 `tape_op.cc:65: [check failed: callback.deleter]`；
这与重新构建 loss 的插件包装复用是不同合同。

### 2.3 pow 的数值错误与参考约定分开记录

两端各 58 项无运行异常。对真实同设备 Torch 为 38 项对齐、20 项差异；
对 NumPy 只比较前向，为 52 对齐、6 差异，不据此声称 NumPy 梯度通过。

| 剩余类别 | 每设备数量 | 观察与原因 |
| --- | ---: | --- |
| 有限非零输入极值稳定性 | 4 | complex64 的 `s=1e20/1e-30`、complex128 的 `s=1e200/1e-200`；`(s+si)^0.5` 产生 NaN，倒数产生错误零或 Inf，参考结果均可表示。复数 log 和除法直接计算实虚部平方和，导致中间溢出/下溢 |
| complex128 Python 指数精度 | 2 | 指数 `1.2345678901234567` 或其加 `0.345678901234567j`，CPU 前向最大误差约 `1.85e-8/1.10e-8`；显式 complex128 张量指数控制通过。Python 指数先按 float32/complex64 暂存，binary widening 仅补救 float64，未覆盖 complex128 |
| 零底、张量指数 1 的底数梯度 | 4 | Jittor 给出固定指数 identity 的正确解析导数，Torch 给出 NaN；属于兼容约定差异，不应为了机械匹配而改坏正确导数 |
| `0^0`、`0^-1` 的约定 | 10 | 张量指数 0：Jittor/NumPy 为 1，Torch 为 NaN；负幂的 NaN/Inf 掩码也不同。不得混同普通有限输入的数值缺陷 |

精度控制中，CPU Jittor 与“先将指数分量舍入 float32，再按 NumPy complex128
求幂”的结果相符（最大差 `0/1.01e-16`）。具体 owner 为
`src/bindings/pyjt/py_array_op.cc:93–122`、`src/ops/binary_op.cc:487`；
极值问题位于 `src/type/complex_compute.h:35–37,51–52,119–121,133–134`。
这些是本轮 pow 复现，不外推其他二元算子的完整精度合同。

普通 complex64 比较容差为 `3e-5/3e-6`，complex128 为 `1e-10/1e-10`；
极值组绝对容差为零，避免把可表示的小数值误判成错误零也通过。
NaN/Inf 掩码分别比较，signed-zero 差异另作诊断。每种指数表示方式独立比较，
没有用 Python scalar 的结果冒充 tensor exponent。

### 2.4 replay 与其他保留边界

上游 `test_a_pending_outside_forward_reads_the_forward_time_state` 两端通过，
覆盖 direct/transitive/alias 三个子场景。它属于上游回归；独立原生 probe
另外检查计算结果在 host fetch 前的真实设备，不能混记二者的检查范围。
外部 AD 仍是 `sum(x*x)` 对新输入 `[2]/[3]/[4]` 的梯度 `4/0/0` 而非
`4/6/8`；内部完成 value-and-grad 的控制组正确。保存读取者保护解决的是
参数写入前的旧 forward 依赖，不会为 replay 返回 buffer 自动建立新的 AD 边。

整数零除数现在按 NumPy 返回零、不崩溃，但没有 PyTorch 式可捕获异常。
ACL 动量暂停、DLPack 布局/stream、sparse/native custom batching 等条目
仅复核本候选相关源码，未新增 ACL 真机、非法 capsule 或完整 sparse 实测。
继续维护于 [core-gaps](../../jittor-core-gaps.md)，不把源码风险冒充新复现。

## 3. 代表性性能抽测

本批固定新核心与未修改插件，使用仓库现有 TensorCircuit 工作负载；CPU/CUDA
各两轮，每轮包含 n12/d4 TFIM 前向、相同线路 value-and-grad、batch4 的
32×32 solve value-and-grad（RHS 32×4）及 n4/d2 MPS value-and-grad。
状态/矩阵为 complex64，线路参数及实标量损失为 float32；数值线程 1、
seed 20261016、warmup 3；普通项 repeat 30，
MPS repeat 35。纯前向使用 inference，求导项保持可微执行。

第一轮 CPU→CUDA、PyTorch 先运行，第二轮 CUDA→CPU、Jittor 先运行，并反转
工作负载大类顺序；dense12 内部仍先前向后求导。单元与性能缓存隔离；性能缓存
从新目录建立，之后按设备跨案例/轮次复用。因此 setup、first-call、热身和计时段
分别保留，不能把每个 first-call 都解释为相同冷缓存条件。first-call 也可能包含
按需扩展和 kernel 编译，不是纯设备计算时间。

每次调用重新构图并完整同步，计时区间不读取 NumPy；每次检查真实驻留，计时前后
返回值检查重复一致性，末次完整值/梯度与独立真实 PyTorch 比较。不声称逐个中间
样本均完成跨框架数值差分。GPU 固定同一 UUID、关闭 TF32，前后检查其他计算进程；
这是边界检查，不是持续资源独占证明。来源、成功项的逐次样本以及失败项的原始
状态随附件归档，不为超时项补造缺失的数值或计时。

16 个计划配对均有运行记录，15 个通过完整数值、来源、设备和采样数量门禁；
1 个 CUDA MPS 首轮超时。性能审计器因此保留非零退出，不将本批称为全通过。
下表 J/T 分别指 Jittor/PyTorch；比值是耗时比，越小越快，R1/R2 为两轮。
同工作负载两轮输入哈希一致。完整未舍入数据在附件 JSON 中。

| 设备/轮次/工作负载 | J p50 ms | T p50 ms | p50 J/T | p90 J/T | first-call J/T s | max J/T s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| CPU/R1/dense 前向 | 50.322 | 34.587 | 1.455 | 1.468 | 70.6763/0.0443 | 0.0914/0.1274 |
| CPU/R1/dense 求导 | 67.111 | 79.534 | 0.844 | 0.856 | 64.5848/0.6229 | 0.1340/0.1976 |
| CPU/R1/solve 求导 | 0.672 | 0.577 | 1.164 | 1.376 | 24.2877/0.5233 | 0.0009/0.0006 |
| CPU/R1/MPS 求导 | 44.669 | 57.577 | 0.776 | 1.483 | 118.1492/0.6399 | 117.1210/0.0645 |
| CPU/R2/dense 前向 | 52.640 | 33.232 | 1.584 | 1.533 | 2.8750/0.0384 | 0.0976/0.1124 |
| CPU/R2/dense 求导 | 70.054 | 75.640 | 0.926 | 0.968 | 4.1879/0.5832 | 0.1459/0.1904 |
| CPU/R2/solve 求导 | 0.752 | 0.629 | 1.196 | 1.197 | 2.6256/0.5119 | 0.0010/0.0010 |
| CPU/R2/MPS 求导 | 47.803 | 60.206 | 0.794 | 1.493 | 4.7095/0.6138 | 1.6066/0.0666 |
| CUDA/R1/dense 前向 | 56.146 | 65.762 | 0.854 | 0.834 | 248.7358/0.1581 | 0.0977/0.1503 |
| CUDA/R1/dense 求导 | 73.702 | 125.311 | 0.588 | 0.601 | 229.2284/0.7552 | 0.1330/0.2621 |
| CUDA/R1/solve 求导 | 1.816 | 1.102 | 1.647 | 1.739 | 74.9909/0.7131 | 0.0021/0.0012 |
| CUDA/R1/MPS 求导 | — | — | 未比较 | — | — | — |
| CUDA/R2/dense 前向 | 59.266 | 66.881 | 0.886 | 0.860 | 3.3388/0.1576 | 0.1074/0.1448 |
| CUDA/R2/dense 求导 | 74.829 | 121.069 | 0.618 | 0.606 | 4.8330/0.7660 | 0.1370/0.2609 |
| CUDA/R2/solve 求导 | 1.940 | 0.966 | 2.009 | 2.068 | 3.6963/0.7491 | 0.0022/0.0013 |
| CUDA/R2/MPS 求导 | 58.208 | 100.249 | 0.581 | 0.898 | 7.7447/0.8413 | 234.7900/0.1062 |

所测 n12 点的 CPU 前向仍慢、CPU 求导较快，CUDA 前向和求导两轮均较快；
batch solve 求导仍慢于 PyTorch。MPS 的 p50 乃至 p90 都不足以反映极端长尾：

| MPS 有效配对 | J/T 均值 s | 均值耗时比 | J/T 35 样本总时长 s | Jittor 超过 1 秒的计时样本（从 1 编号） |
| --- | --- | ---: | --- | --- |
| CPU/R1 | 4.960627 / 0.057971 | 85.571 | 173.622 / 2.029 | #29：54.829 s；#30：117.121 s |
| CPU/R2 | 0.125149 / 0.060708 | 2.061 | 4.380 / 2.125 | #30：1.607 s |
| CUDA/R2 | 6.815173 / 0.100622 | 67.730 | 238.531 / 3.522 | #29：1.594 s；#30：234.790 s |

这些慢样本均位于热身后的计时段，未被剔除。CPU 第二轮较短不等于长期稳定；
CUDA 第二轮 first-call 仅 7.745 s，也不能将 234.790 s 慢样本当作首次调用本身。
本节正式计时没有采集实时 live_ops 或关联 profile，不能仅据样本位置认定根因。
后续保持同源码与输入的 GPU 诊断已确认存活图跨阈值后的强制执行和新编译，
并复现 QR/局部 Function 闭包的分层延迟回收，见[CUDA MPS 定位报告](../2026-10-30-cuda-mps-timeout/README.md)。
该诊断不改写本节原计时，也不代表问题已修复；需求继续保留于 core-gaps §3.14–3.18。

CUDA MPS 第一轮的 Jittor worker 在 900 秒时限内未完成，PyTorch 完成；该点状态
为 `not_compared`，没有速度比。外层总时长约 931 秒，包含进程启动、参考框架和
来源审计等，**不是单次 MPS 调用的延迟**。worker 只在结束时写完整 JSON/NPZ，
因此没有该次运行的部分样本或最终数值门禁，不据编译日志推定它卡在第几次调用。
运行期间观察到 kernel 编译活动；未据此认定死锁、泄漏或某个具体 flush 为根因。
确认退出后无残留编译/GPU 进程、前后来源与设备边界有效后，继续原计划第二轮。
第二轮沿用同设备缓存，包括首轮已完成的编译，不是独立冷启动重试；首轮超时
原样保留，不以之后成功覆盖。

这里是新核心与 PyTorch 的代表性抽测，不是新旧核心 A/B，也不是新的分层 profile。
不能把旧表比值相除归因于上游提交，或据少量形状宣布所有主要功能都快于 PyTorch。
MPS 的中位数、均值与最大值必须一起看；不删除长尾，也不凭 35 次计时宣称生命周期
问题闭合。更广形状、多线程 CPU、原生 batch 与 capture 的新基线性能仍待补齐。

## 4. 独立复现与证据

附件包括 [原生 57 项探针](native_gap_probe.py)、[合同审计器](audit_native.py)、
[AD 扩围](ad_edges.py)、[同步输入数值探针](saved_sync_probe.py)、
[pow 扩围](pow_edges.py)及[独立比较器](compare_pow.py)。
`ad_edges.py` 是实际执行的 `test_ad_edges.py` 的逐字节副本，仅文件名改变，
避免自动收集报告附件；文件内示例中的旧文件名需相应替换。
[manifest.json](manifest.json)记录附件哈希，汇总保留实际命令和本地原始证据哈希。
不分发虚拟环境、编译缓存或整个原始运行目录。

运行前准备依赖版本相同的独立环境，将 Jittor 固定在上述 commit；不要仅凭
包版本 `2.0.0` 认定来源一致。下面从插件根目录执行，路径按自己的 checkout
和环境替换。以下显式设置 profile，不要求仓库父目录存在共享 `.venv`；
所有设置必须在新 Python 进程的首次 Jittor import 前完成：

```bash
export JTTC_VERIFY_PY=/absolute/path/to/verification-venv/bin/python
export JTTC_CORE_ROOT=/absolute/path/to/fix-flaw-checkout
export JTTC_PROBES=docs/results/2026-10-30-fix-flaw-verification
export PYTHONPATH="$JTTC_CORE_ROOT/python"
export JITTOR_TORCH_SHIM=0
export JT_BUILD_NVCC_PATH=""
unset nvcc_path JTCUDA_VERSION conv_opt JT_BUILD_CONV_OPT
export JT_BUILD_USE_MKL=0
export JT_BUILD_USE_BLAS=1
export JT_BACKEND=cpu
export JT_USE_CUDA=0
JTTC_VERIFY_CACHE=$(mktemp -d /tmp/jttc-fix-flaw-repro.XXXXXX)
export JITTOR_HOME="$JTTC_VERIFY_CACHE"

"$JTTC_VERIFY_PY" "$JTTC_PROBES/native_gap_probe.py" --device cpu --core-root "$JTTC_CORE_ROOT" --timeout 900 > "$JTTC_VERIFY_CACHE/native-cpu.jsonl"
"$JTTC_VERIFY_PY" "$JTTC_PROBES/audit_native.py" "$JTTC_VERIFY_CACHE/native-cpu.jsonl"
"$JTTC_VERIFY_PY" -m pytest -q "$JTTC_PROBES/ad_edges.py"
"$JTTC_VERIFY_PY" "$JTTC_PROBES/saved_sync_probe.py"
"$JTTC_VERIFY_PY" "$JTTC_PROBES/ad_edges.py" --probe-callback-retry
"$JTTC_VERIFY_PY" "$JTTC_PROBES/pow_edges.py" --backend jittor --device cpu --output "$JTTC_VERIFY_CACHE/pow-jittor-cpu.json"
```

上述候选下 AD 扩围有 4 个真实失败、callback retry 非零退出；同步输入观察的
退出 0 仅表示完成 16 项，须读取 `SAVED_SYNC_SUMMARY` 及每项结果。
CUDA 需在新的 shell 中设置相同的前三个路径变量、`PYTHONPATH`、shim/BLAS 配置，
再显式选择已安装的匹配 CUDA/cuDNN toolkit（不要继承 CPU 的空 nvcc 路径）：

```bash
export JTTC_CUDA_ROOT=/absolute/path/to/cuda12.2_cudnn8_linux
export JT_BUILD_NVCC_PATH="$JTTC_CUDA_ROOT/bin/nvcc"
export CUDA_PATH="$JTTC_CUDA_ROOT"
export LD_LIBRARY_PATH="$JTTC_CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset nvcc_path JTCUDA_VERSION conv_opt JT_BUILD_CONV_OPT
export JT_BACKEND=cuda
export JT_USE_CUDA=1
JTTC_VERIFY_CACHE=$(mktemp -d /tmp/jttc-fix-flaw-cuda-repro.XXXXXX)
export JITTOR_HOME="$JTTC_VERIFY_CACHE"
```

运行同一组命令时将 `--device cpu` 和输出文件名改为 CUDA；pytest 与同步输入
探针从环境选择设备。核对 CUDA/CuPy 与真实驻留，不并行启动不同 profile 的首次导入。

PyTorch oracle 在另一个干净 shell/独立环境运行，不能继承 Jittor 的
PYTHONPATH、shim 或 CUDA library 路径。分别执行 `pow_edges.py --backend torch`
和相同的 `--device`；然后使用比较器的 `--candidate`、`--reference`、`--output`
参数对 JSON 比较。NumPy oracle 使用 `--backend numpy --device cpu`，只比较前向。
`--filter magnitude/` 或 `--filter precision/` 可缩小到具体复现；两侧必须选择
相同 case。比较器对真实差异返回非零，不抹去 NaN/Inf 或更换指数表示方式。

性能使用仓库现有 [run.py](../../../tools/performance/run.py) 和
[工具说明](../../../tools/performance/README.md)，16 点的运行状态、命令、参数、
源码、设备以及成功点的逐次样本和数值门禁保存在 [performance-summary.json](performance-summary.json)。
输入由固定 seed、shape 和 NumPy 版本生成，并记录 NPZ 哈希；没有使用旧计时
或比值相除来推导本提交的加速效果。

辅助脚本失败单列：早期脚本名 `queue.py` 遮蔽标准库 queue，使第一次 CPU
Torch oracle 初始化失败；改名并增加 main guard 后，在全新进程完成全部 58 项。
默认同步输入探针第一次 CPU 启动无条件设置 CUDA device_id，被 CPU-only
profile 拒绝；修正设备判断后，CPU 使用 `saved-sync-cpu-r2` 完成 16 项。
原失败日志/源码保留，不计为 Jittor 缺陷，也不混入成功计数。

现有运行时代码的 `black --check src tests tools/torch-reference/runner.py`、
`mypy src` 与 `python tools/backend_capabilities.py check` 均通过。
能力矩阵仍保留原评估来源与评级，不因本轮定向结果自动升级。

## 5. 下一步

1. 新核心补完整 CPU/CUDA 插件回归；当前候选不直接替代已验收发布基线。
2. 上游优先处理 execute 内同步后的高阶 AD、pow 极值与 complex128 Python
   指数精度；callback 异常重试和 replay 外部 AD 按各自合同处理。
3. 插件可在独立候选中评估解除 transpose 守护、原生 power/scan 集成、显式
   native batching 和确定性内部 AD capture；每项先回归再做固定核心 A/B。
4. 继续 MPS 生命周期/长尾联合定位与原生 batched solve；上传、融合、metadata
   的旧 profile 仍保留原来源，需要新 trace 才能更新具体成本归因。

本报告未提高能力评级、修改默认 loop/jit/RNG 策略或构建新 wheel。
