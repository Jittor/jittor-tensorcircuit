# 11-01 正式 worker 缓存键差异：只读归因

日期：2026-11-01。目标核心 `d373fc34b4a1ad692d43ef104a4ebd9a501279f7`，
tree `c2cc198c6518a5f8eff451b7b96bca3d009f6010`。
本文只读源码、现有日志、安装元数据和缓存配置，并用 `python -B -S` 的标准库复算路径 MD5；
没有导入 Jittor/Torch/CuPy、执行编译或 GPU 工作、修改测量脚本/仓库、干预进程。
按核心仓库要求读取 `jittor-dev-context`、协作和环境手册；保持正在运行实验的冻结源码，不重新同步。

## 结论

`809778f7f99b` 与 `56e642312307` 是两个不同 worktree 的 bootstrap 路径 MD5 前 12 位，
不是 CPU affinity、线程数或 `OMP_PROC_BIND` 的 hash。
本轮 `performance-import` 通过 `PYTHONPATH` 加载新 d373；正式 worker 清除了该变量，
退回同一解释器的旧 editable 安装，实际加载 **b930**。旧 worktree 在新 performance cache
下另开目录，因而重新编译框架。这属于本轮实验来源接线错误，不是已确认的 d373 算子、
MPS 生命周期或 Jittor 缓存键缺陷，也不应作为新的核心性能 gap。

审计时 R1 n4 日志仍停留在 `stage=setup event=begin`，尚无 first-call 开始证据。
不预判该进程最终退出/超时状态，不修改其 900 秒 worker 限制；已有历史 900 秒超时仍原样保留，
本次新证据不能反向填充历史日志缺失的阶段。

## 1. 两个 hash 的确切输入

核心源码路径以下相对 `jittor-lab/worktrees/fix-flaw-20261101/`：

- `python/jittor/build/utils/__init__.py:619–623`：`get_str_hash(s)` 是 UTF-8 字符串的 MD5。
- 同文件 `:1051–1054`：从本模块 `__file__` 推得 checkout 的 `python` 根，拼接
  `jittor_utils/__init__.py`，计算 `jittor_path_key = get_str_hash(bootstrap_path)[:12]`。
- 同文件 `:1055`：这 12 位紧跟 CPU target arch 目录之后；`:1069` 添加 isolation slot，
  `:1082–1083` 再添加独立的 build-config 指纹。

两条绝对输入均以
`/mnt/tidalfs-alsg-diandian-for-pai/user/xiazhuo/jittorquantum/jittor-lab/worktrees/` 为前缀：

| bootstrap 路径后缀 | 标准库复算 MD5 前 12 位 | 现有日志对应来源 |
| --- | --- | --- |
| `fix-flaw-20261101/python/jittor_utils/__init__.py` | `809778f7f99b` | `performance-import.log:2–4` |
| `fix-flaw-20261031/python/jittor_utils/__init__.py` | `56e642312307` | `perf-r1-mps4-mps_value_and_grad/mps_value_and_grad-jittor.log:3–5` |

日志的 `Jittor ... src:` 同时直接打印不同 worktree，不仅是从 hash 推断。
其输出位置为 `python/jittor/build/compiler.py:110–111,627,635–637`。
旧 worktree 的只读 Git 结果是 `b930ee102a6722b2cd3024bef1a6b58e0bf54701`、
tree `971f5612e5ce7e55eee545cff39d2717e61f3d23`，与当前 request 要求不符。

## 2. 为什么初始化正确、正式 worker 却加载旧核心

下表中的 STATE 是本目录；插件路径相对 `jittor-tensorcircuit/`。

| 环节 | 精确来源 | 已确认行为 |
| --- | --- | --- |
| 指定新核心 | `STATE/run.py:14,25,28–30`；复用 `fix-flaw-20261030.IkDZJJ/run.py:23–30` | 用新 `CORE` 构造 `PYTHONPATH=<fix-flaw-20261101>/python`，缓存根也换为本轮 SCRATCH |
| 复用旧解释器 | `STATE/run.py:18` | Python 仍为 `/tmp/jttc-fix-flaw-20261031.Lu4gnM/venv/bin/python` |
| 预导入 | `STATE/performance.py:33–42` | 直接 `python -B -c 'import jittor...'`，继承新 `PYTHONPATH`，日志和 JSON 显示新来源 |
| 正式外层 | `STATE/performance.py:76–86` | 同一旧解释器执行 maintained `tools/performance/run.py`，request 记录目标 d373 tree |
| worker 环境清理 | `tools/performance/run.py:176–179,229–234` | `worker_environment` 对 Jittor 和 Torch 都删除 `PYTHONPATH/PYTHONHOME/VIRTUAL_ENV/VIRTUAL_ENV_PROMPT`，再启动独立 worker |
| worker 路径插入 | `tools/performance/worker.py:437–442` | 仅显式插入 TC/plugin 源，不插入 Jittor 核心源；随后 import Jittor |
| 安装路径回退 | 旧 venv 的 `lib/python3.11/site-packages/__editable__.jittor-2.0.0.pth:1` | 实际内容是 `<worktrees>/fix-flaw-20261031/python` |

同一 venv 的 `jittor-2.0.0.dist-info/direct_url.json` 也将 editable 安装定位到旧 worktree。
两份安装元数据均只读核对，没有重装或修改 `.pth`。

因此并非同一核心仅因预热线程策略变化而换 cache。初始化以新 `PYTHONPATH` 覆盖了旧安装，
正式子进程的隔离清理又取消该覆盖；共享解释器和 `JITTOR_HOME` 不能保证共享同一源码缓存。

## 3. OMP、CPU affinity 和编译配置的边界

初始化和正式运行确有绑定差异，但不是本次路径 hash 的输入：

- `STATE/performance.py:36` 仅为初始化设置 `OMP_PROC_BIND=false`，且不加 `taskset`。
- 正式流程 `:54,76` 恢复 performance 环境并使用 `taskset --cpu-list 40-47`。
  源环境 `tensorcircuit-p3-20261027/validate.py:33–36` 为 performance 设置
  `OMP_PROC_BIND=close`、`OMP_PLACES=cores` 和 OMP/MKL/OpenBLAS/NUMEXPR 线程数 1。
- maintained `tools/performance/run.py:195–208` 继续设置这些数值线程为 request 的 1，
  加 `PYTHONHASHSEED=0`、关闭 TF32、Jittor shim；它没有将绑定差异编码为路径 hash。
  不在缺少进程级采样时声称本次具体 compiler 线程实际占用了哪些 CPU。

两份 cache 的共同段是
`jt2.0/g++11.4.0/py3.11.13/Linux-5.10.134x93/arch76c605c28a`，
随后分别是上述两个 checkout key，之后均为 `default/cfgb40c076b/cu12.2.140_sm_90`。
两份 `default/cfgb40c076b/build_config.json` 字节 SHA256 完全一致：
`e92b8a1e1a66436c7d3dc2b456d1c32b6325ef50767a4d855374fecdf2a3523c`。
内容为 CUDA backend、相同 nvcc 路径，cc/nvcc/kernel flags、cuda_archs、enable_lto 均 null。
该 config 指纹算法位于 utils `:746–753`，与 checkout MD5 是两个字段。
这足以排除“两个 12 位 hash 是 OMP 变化形成”的解释；不据此否认绑定会影响实际编译时长。

## 4. 现有门禁为何尚未报告源码失配

`tools/performance/worker.py:441` 先 import 框架，Jittor import 包含首次核心编译；
直到 `:447` 才调用 `source_info(framework, tree=request["jittor_tree"])`。
`source_info` 在 `:26–33` 读取实际 module 所在 Git tree，并在不一致时抛错。
若旧核心 import 正常完成，现有源码门禁应拒绝该 worker；不是可被认可的 d373 性能结果。
当前编译等待发生在这个检查之前，因此门禁虽能拒绝错误结果，不能避免错误来源的首次编译成本。

外层 `STATE/run.py:52–54` 检查的是固定 `CORE` 目录，而不是子进程实际导入路径。
它的 source-before/after 稳定只能证明目标 checkout 未改动，不能独立证明 worker 导入了该 checkout。
正式数组、模块 provenance 和 worker tree gate 仍不可省略。

## 5. 后续低成本核验与处理边界

1. 本次归因已由三条独立证据闭环：日志实际 source、路径 MD5 精确匹配、旧 editable 元数据。
   无需再启动 Jittor 证明相同问题。可只读重查两日志前几行及上述 `.pth` / direct_url。
2. 由主代理决定如何停止尚未开始的同配置队列、记录本次基础设施失败；本审计不操作进程。
   无论本次最终失败或超时，都保留原日志/request/退出记录，不将其记为 d373 MPS 数值或性能失败。
3. 冻结解除后的修复可选择为本轮准备真正安装新核心的独立解释器，或让性能工具显式接受并校验
   Jittor 源码路径。不能仅给外层再次设置 `PYTHONPATH`，因为当前 worker 会清除它；也不要为此
   把任意用户 `PYTHONPATH` 透传给独立 Torch oracle。
4. 重启前先按真实 worker 环境做**不 import 框架**的模块解析检查：用标准库
   `importlib.util.find_spec("jittor")` 查看顶层包 origin，并核对该目录 Git tree；同时核对
   Jittor/Torch 两端各自环境隔离策略。不要查询子模块或执行包 `__init__` 作为“无框架”检查。
5. 核心 source guard 最好在 import 前增加解析/树检查，并保留 import 后实际 module 检查；
   再用无框架 harness 回归覆盖“外层新源但安装旧源”的反例，之后才由主代理串行重启正式配对。
   这些是建议，不是本审计已经实施的修复。

本次仅定位 11-01 新尝试的 setup 来源错误；不声称解释 10-31 或更早的 900 秒超时，
不生成新的性能比，不改写既有通过/失败，也不将本地实验接线问题上推为 Jittor 核心缺口。

## 后续处置记录

主代理随后主动终止已核对的 formal coordinator/runner/worker 进程组，coordinator session
退出 143；worker 退出码未知，没有正常完成回执，也没有发生已记录的 900 秒 timeout。
原 request、Torch 数组、两端日志及外层日志原字节移入
`rejected-performance-environment/`，处置事实见该目录的 `interruption.json`。
该组不得计入新的正式配对，也不得重标为超时。

下一次正式配对改用 `/tmp/jttc-fix-flaw-20261101.5msCgF/performance-venv/bin/python`，
独立安装当前 core/plugin/TC 与同版依赖；仅 STATE 的性能/profile driver 选择该解释器，
unit launcher 和 maintained worker 不变。环境预检与 installed smoke 的最终状态以其新证据为准，
本文不提前宣布安装或新性能通过。原 `performance-import` 实际使用新核心完成，仍是有效初始化证据，
不是被废弃的旧核心尝试；它不能单独证明另一个清理了 `PYTHONPATH` 的 worker 导入正确。
