# 2026-11-01 正式 R1 MPS4 首次调用的只读观察

本记录只描述 `fix-flaw@d373fc34b4a1ad692d43ef104a4ebd9a501279f7` 的这次正式 R1。它不是速度比、完整 wall-time 分解或历史 900 秒超时的解释。原始快照见 [mps-startup-observations.json](mps-startup-observations.json)。

## 观察到的阶段

已先核对 worker PID `2132067` 的完整命令、请求路径、新 `performance-venv` 解释器、请求的核心 tree，以及日志中的新核心源码路径；两次读取前后也核对了 PID 的 starttime，避免 PID 复用。请求 SHA256 为 `a80ad5b0639e9b7a5247dc47ac8ee1bbb8e9e8abb36e014c14e33afdaae18295`。

日志在 `09:25:18 UTC` 记录了 CUTT 下载和安装，但以下两次采样均已在编译其他 JIT 算子，不能把最后一条安装日志当成采样时的执行位置。

| UTC 采样时间 | worker 阶段标记 | 实际活动的编译子进程 | 所读 affinity |
| --- | --- | --- | --- |
| 09:27:51.116116 | `setup end` 后，`first-call begin`，尚无 `first-call end` | `nvcc` PID 2139886、`cudafe++` PID 2139940；complex64 三维 reduce/add 融合算子，key 后缀 `f87d8cfe0f834bab` | 两者均为 CPU 40 |
| 09:28:27.407852 | 同上 | `nvcc` PID 2141370、`cc1plus` PID 2141821；float32 array → complex64 cast 融合算子，key 后缀 `f9be7a03a057ba1` | 两者均为 CPU 40 |

两次快照中，worker 和 16 个 Python 编译池进程的 affinity 都是 CPU 40；另一个 helper PID `2132070` 保留 CPU 40–47。因此不能写成“整个进程子树全部绑定单核”。原始 JSON 保留完整命令、父子关系、进程及线程 affinity，而非只保留命令摘要。

第二次快照的 worker `/proc/2132067/maps` 已包含 `libcutt.so` 与 `gen_ops_cutt_test_cutt_transpose…so`。对应文件的修改时间分别为 `09:25:41.664964 UTC` 和 `09:25:54.089993 UTC`。这证明采样时两库已经加载；文件时间不是完整安装阶段的精确起止计时。本次开始观察时已错过 CUTT 自身编译，**没有采到 CUTT 源文件编译命令及其当时的 affinity**，不能拿后来 JIT 编译器的 affinity 代替该证据。

## 对应源码

以下位置均属于上述固定核心提交，路径相对于 Jittor 仓库：

- `python/jittor/_core/var.py:792–816`：`_load_accelerator_transpose()` 首次请求 CUTT，明确不在普通 import 时构建；`814` 调用 `_get_library("cutt", load=True)`。`818–843` 的 transpose 包装器触发此加载。
- `python/jittor/_runtime/backend_libraries.py:61–82`：尚未加载时执行已登记 loader；`python/jittor/build/compile_extern.py:1582` 将 CUTT loader 绑定到 `setup_cutt()`。
- `python/jittor/build/compile_extern.py:662–679`：未提供预建路径时进入 `install_cutt()`；`610–659` 下载、解压、筛选 CUTT 源文件并调用编译，`641` 正是 `installing cutt...` 日志；`684–713` 加载库、编译包装器并登记。
- `python/jittor/build/compilation.py:75–111`：为源文件生成编译命令，CUDA 源使用 nvcc，再执行对象编译和链接。
- `python/jittor/build/utils/__init__.py:537–548`：此非 MPI 路径按总内存计算编译池大小，上限 16，并非按当前 affinity 计算。日志“16 procs”不等于进程获得 16 个可运行 CPU。

因此，这次 `performance-import` 成功不代表首次线路调用所需的 CUTT 和全部算子已经预热；正式协议仍保留冷首次调用。采样确认了首次调用中存在后续 JIT 编译，以及所采编译进程的单 CPU affinity，但没有测量各部分耗时占比，也没有证明放宽 affinity 后会缩短多少时间。

## 读取范围与边界

仅检查精确匹配该 request 的 worker 及通过 `/proc/PID/task/*/children` 得到的后代；未读取任何进程环境，未扫描无关进程子树，未发送信号、修改 affinity/线程/超时、调用框架、触发同步或启动 GPU 工作。两次采样相隔约 36 秒，其间只读相关源码，没有忙轮询。

以上观察不把编译活动等同于全部等待原因，不改变先前被人工终止的错误环境记录，也不用于补写旧版 worker 没有记录的阶段。

## 正式 R1 的最终结果

该 worker 最终达到 **900 秒进程级限制**，`report.json` 记录 Jittor `status=timeout`、比较 `status=not_compared`。外层 runner 已正常处理 worker 超时并结束，receipt 为 `exit_code=1`、`timeout=false`、总耗时 `933.7716539632529 s`，源码未变化。外层 `timeout=false` 不代表 Jittor worker 没有超时；外层总耗时还包括另一个框架及编排工作，不能当成 Jittor 计时。

最终日志已依次记录 `setup`、`first-call`、`warmup`、`samples`、`repeatability`、`output-validation` 的 `end`，最后一条为 `mps-dense-validation begin`，没有对应 `end`。因此这次不再停留在首次调用或正式计时样本阶段，而是在后续 MPS/dense 校验尚未结束时达到整个 worker 的时限。`worker.py:660–717` 把此校验放在正式测量之后；`run.py:239–255` 对整个 worker 进程设定超时。

阶段行没有时间戳或各阶段时长，不能据此写成“dense 校验本身耗时 900 秒”，也不能量化早先冷编译占用了多少预算。Jittor 最终 JSON、结果 NPZ 和 dense-validation NPZ 均未写出，无法恢复正式样本时间和完整输出差分，**不提供该行速度比或数值验收通过结论**。Torch 的独立输出保留，但不能替代缺失的 Jittor 结果。

原始 report、receipt、日志未修改；其终态 SHA256 与缺失输出清单追加在 JSON 的 `final_observation` 中，原有两次快照保持不变。此新日志只能定位本次终止阶段，不能反推 10-31 的旧 900 秒超时阶段。
