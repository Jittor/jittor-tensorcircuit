# 2026-11-14 GPU scan / eigh 小范围复测

结论：8/8 配对通过原数值门槛。当前组合中，complex64 `cumsum` 梯度两轮均快于
PyTorch；`cumsum` 前向、小矩阵 `eigh` 前向/梯度仍慢，core-gaps §3.25–§3.26
不关闭。本次只有四项、两轮有界测量，不是完整回归、全 API 性能对等或发布验收。

## 来源与测量口径

| 组件 | 固定来源 |
| --- | --- |
| 插件 | `7973d10a74b7f595809477b86e6be3e2e48a2362`，运行期间工作树干净 |
| backend.py SHA256 | `80e59cc7c69a31cd47ad08786d871852b66ef2c69d391fba7b4e2b84d672c01e` |
| Jittor | `quantum-core-compat@c23193fd7e287706012b82e90ef56e68280805d1`，2.0.2 |
| Jittor tree | `84b6c5807c0089ccc28df3dbfb264b91ec3e2eb5`，干净独立 worktree |
| TensorCircuit-NG | `85b410631164907fa8be88f94720a5a4f677e97f`，1.10.0 |
| TensorNetwork-NG | 0.5.4，两端全部 Python 文件哈希一致 |
| 参考 | 真实 PyTorch 2.5.1+cu121，独立 CUDA 解释器，未使用兼容 shim |
| 共同依赖 | NumPy 1.26.4、SciPy 1.17.1；前后版本/来源检查一致 |
| 硬件 | NVIDIA L20Z，驱动 550.127.08；Jittor CUDA 12.2.140 / CuPy 13.6.0 |

四个 workload 为 `cumsum`、`cumsum_value_and_grad`（32×4099 complex64，连续输入）
及 `eigh`、`eigh_value_and_grad`（batch2×8×8 complex64）。使用现有
`tools/performance/run.py` 和 `worker.py`，没有改动运行时或放宽数值门槛。
seed=20261016；每点 first-call 后 warmup 3 / repeat 30，前向为 inference，
AD 调用包含完整前向和求导。计时包含公共调用与设备同步，不包含结果转 NumPy
及数值检查；每次调用仍检查真实 CUDA 输入/输出。

R1 为 PyTorch-first，R2 为 Jittor-first；16 个 worker 均独立进程、串行运行。
线程数 1，CPU affinity 40–47，TF32 禁用。每 worker 限时 180 s，各组限时
800 s；四组均 exit 0、无 timeout、source_unchanged=true。插件源码/测试/工具、
TC 运行时代码与核心来源跨组一致；TC 已恢复的本地文档不进入运行时代码检查。

为控制本次范围，复用了已有 CUDA 正确性编译缓存，不是独立冷缓存或正式启动
性能验收。Jittor 使用未人为覆盖的 c231 默认 strict math；运行中只读检查了
协调进程和首个 Jittor worker 的相关环境，未见 math/编译 flags 覆盖。
附件中的已有缓存编译命令也包含 `--fmad=false --prec-div=true --prec-sqrt=true`，
没有 `--use_fast_math`。这只是来源/缓存佐证，不是 worker 对
`jt.flags.cuda_kernel_math` 的逐样本读回。

## 当前结果

时间为稳态 p50，单位 ms；J/T 低于 1 表示 Jittor 更快。保留两轮差异，不择优。

| 工作负载 | 轮次 | Jittor p50 ms | PyTorch p50 ms | p50 J/T | p90 J/T |
| --- | --- | ---: | ---: | ---: | ---: |
| cumsum | R1 | 0.119116 | 0.028016 | 4.251715 | 4.115685 |
| cumsum | R2 | 0.157180 | 0.027929 | 5.627866 | 6.296599 |
| cumsum_value_and_grad | R1 | 0.408454 | 0.483961 | 0.843980 | 0.872142 |
| cumsum_value_and_grad | R2 | 0.468119 | 0.554392 | 0.844382 | 0.812423 |
| eigh | R1 | 1.060522 | 0.111043 | 9.550594 | 8.725354 |
| eigh | R2 | 0.996240 | 0.107766 | 9.244477 | 8.822461 |
| eigh_value_and_grad | R1 | 3.507638 | 1.224697 | 2.864086 | 2.760330 |
| eigh_value_and_grad | R2 | 3.633026 | 1.195254 | 3.039544 | 2.932209 |

scan 前向仍慢 4.25–5.63 倍，但 AD 耗时约为 PyTorch 的 84%；不应把整个 scan
接口归为慢项。小矩阵 eigh 的前向约慢 9.24–9.55 倍，AD 约慢 2.86–3.04 倍，
是这四个点中最值得继续定位的性能项。没有由这些比值推算具体优化的可兑现收益。

setup、first-call、预热和全部样本独立保存在附件中。first-call 可能包含该路径
的初始化/JIT；共享已有缓存下不能将它解释为严格冷启动。30 样本与两轮观测
不足以承诺长期 p90，也不将组外总耗时解释为算子延迟。

## 正确性与离线复核

八个配对均按既有 `rtol=2e-4, atol=2e-5` 通过 shape/dtype、有限值、完整输出
和梯度对照；不是 bitwise exact 声明。两端各自检查 scan 的 NumPy 完整前向
及反向扫描解析梯度，eigh 检查完整谱因子、重构与正交性。eigh 前向比对只规范化
特征向量列相位，不旋转子空间；AD 的额外谱检查在计时外单独运行。

运行时比对首末完整输出/梯度，归档只保存最终完整数组，并未保存每个计时样本
的输出。scan 梯度最大绝对差约 0.006875，R2 loss 最大绝对差 0.015625，均满足
原相对/绝对联合容差；eigh 梯度最大绝对差约 4.30e-6。

[audit.json](audit.json) 为离线数组复核结果：重新执行跨框架完整数组比较、两端
scan 解析参考与谱重构/正交性检查，从全部样本重算 p50/p90，并核对输入哈希、
版本、来源及前后回执；`accepted=true`，未导入 Jittor/PyTorch。
物理设备与运行时首末重复性事实来自原 worker，不是离线审计重新执行了 GPU。

输入文件与 11-03 对应测量逐字节一致：scan SHA256
`6326af3e8921540acc4ffa0d13b965ab6dc0765daa94fbcb356f562d303eaf29`；eigh SHA256
`9efaba4057689a8a7f713469d2876390e0c455b355a1efc08954a451fd5fbb71`。
但旧核心 d373、插件、TC/TN、默认数学策略及缓存都不同，这不是纯核心 A/B。
旧 eigh 前向两轮本来就有较大波动，不能择取旧慢点宣称新版本提速，也不能据
跨批差异将变慢归因于 strict math 或某一修改。

## 未闭合项与未覆盖范围

- 保留 [core-gaps §3.26](../../jittor-core-gaps.md#cuda-eigh-performance) 小矩阵 eigh
  和 [§3.25](../../jittor-core-gaps.md#cuda-scan-performance) scan 前向性能需求。
  当前复测确认差距；11-03 的 callback/solver 次数和拆组 kernel 是历史机制线索，
  本轮没有重新 profile，不能照搬为 c231 的实际次数或耗时占比。
- 没有补 HVP、近重谱、complex128、其他 shape/layout、短 scan 算法分流或新硬件。
  未测条目不关闭；未做完整回归、wheel 安装、发布或 CPU 性能测量。
- 不将本次有限通过替换此前[上游同步报告](../2026-11-14-upstream-sync/README.md)
  中取消/超时记录，也不将旧完整回归标成当前组合通过。

## 原始证据与复现

原件位于共同父目录下 `jittor-lab/_state/gpu-gap-retest-20261114.TzcbNw/`。
[raw-evidence.tar.gz](raw-evidence.tar.gz) 收录四组 request/report、16 个 worker 的
日志/JSON/最终数组、输入、谱验证数组、前后来源/依赖回执、GPU 监测、协调脚本
与离线审计脚本。[manifest.json](manifest.json) 给出每个文件及归档 SHA256，
打包后逐项读回校验通过；不包含虚拟环境、安装依赖或 JIT 二进制。
归档 SHA256 为 `cdc860e89d906b4ab1133b76179294a8f2f49ca067c06ca20c05652739ae4169`。

完整测量命令见归档 `plan.json` 及各组回执，按来源表准备独立解释器后调整本地
路径即可复用插件 benchmark 入口。`support/` 保存协调脚本实际使用的来源/环境
包装、metadata probe 及 strict 编译命令佐证；其中旧 observation 文件只提供
metadata probe，没有执行其原拟三项测量。重跑应使用新的输出目录，不覆盖原件。

本次变更仅包含文档和复测证据，未修改插件/Jittor 运行时，不代表新版本发布。
