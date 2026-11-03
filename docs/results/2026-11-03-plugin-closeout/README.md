# P3 插件收尾与源码验收

日期：2026-11-03。已完成本轮计划内插件实现的完整 CPU/CUDA 源码正确性回归与有界 GPU 正式测量；性能目标仍未全面闭合。本轮未提交、推送或发布新版本，
未修改 Jittor 核心及 TensorCircuit-NG 的用户已有改动。

## 来源与范围

- 插件基于 `ef66b6cb38bee75a57e4ccd503a5c04b0bcb5a33`；最终运行时/测试/工具
  由 [来源快照](candidate-source.json) 与 [可重建补丁](candidate-runtime-tests-tools.patch) 标识。
- `backend.py` SHA256 `6d27bd994da7fec121683087d793184385e0dbe8150a09cfecf88dd99f2f8a2a`；
  `_native_vmap.py` 为 `f49060224478db382ca2a23563003cdabd114fb6d67ea18b4bb721d2661054dd`。
  包版本仍为 `0.1.0b1`，不能用版本号把本轮源码与已发布 wheel 混为一谈。
- Jittor 为 clean `fix-flaw@d373fc34b4a1ad692d43ef104a4ebd9a501279f7`，
  tree `c2cc198c6518a5f8eff451b7b96bca3d009f6010`。
- TensorCircuit-NG 为 `e606e50b3b692315ea67f8c9da0378094570e77c`，
  TensorNetwork-NG 0.5.1；TC 用户已有 RST 变更仍仅本地，未动。
- Python 3.11.13、NumPy 1.26.4、SciPy 1.17.1、CuPy 13.6.0；隔离的
  PyTorch 2.5.1+cpu / 2.5.1+cu121，Jittor 与 PyTorch 不进入同一解释器。
- Jittor CUDA 12.2.140/cuDNN 8，真实 L20Z、driver 550.127.08、实际编译目标 sm90；
  仅可见一张 GPU，不声明本轮重验了多 GPU。线程为 1、进程 affinity 40–47。

本轮只收口已规划的 P3 插件适配与回归，不表示全部 180 个接口、完整 complex128、
任意变换/高阶/退化谱组合均已支持；CPU 只验正确性，正式性能限 GPU。

## 完整验收

| 项目 | 结果与证据 |
| --- | --- |
| CPU 完整源码回归 | 1484 passed、57 skipped，1541 节点；pytest 5410.35 s，wrapper 5451.46 s；exit 0、timeout=false、source_unchanged=true；[日志](full-cpu-r6.log)、[来源](full-cpu-r6.json)、[JUnit](full-cpu-r6.xml) |
| CUDA 完整源码回归（full-cuda-r3） | 1538 passed、2 skipped、1 xfailed、10 warnings，1541 节点；pytest 2285.36 s，wrapper 2354.25 s；exit 0、timeout=false、source_unchanged=true；[日志](full-cuda-r3.log)、[来源](full-cuda-r3.json)、[JUnit](full-cuda-r3.xml) |
| 节点/源码审计 | 双端各 1541 个唯一节点、顺序一致，来源均匹配当前冻结源码，issues=[]；AST 函数名审计不替代参数/断言/容差的 diff 审阅；[完整审计](acceptance-audit.json) |
| 最终 iterable 定向 | CPU/CUDA 各 40 passed、59 deselected，完整值/设备与无副作用拒绝；两端来源均稳定 |
| 文档示例 | 最终 CPU/CUDA 均 exit 0/source_unchanged=true；README、example.py 与 usage 的 native batching/RNG/capture 示例实际执行，不是 Sphinx 全站验收 |
| 工具与静态 | Black（49 文件）、mypy（5 源文件）、capability drift、能力生成测试（1 passed）、测量协议/审计/格式化测试（40 passed）及 diff check 均通过；采样工具修正后纯工具 276 passed |
| GPU 正式测量 | 跨框架 16/16 配对、scan 算法 16/16 配对、capture 8/8 模式配对通过，来源稳定；三类分母不同，不合并为 PyTorch 胜点；与正确性/诊断任务串行隔离，见下节 |

CPU 的 57 个 skip 为 48 个 ambient CUDA 下 CPU 输入控制、1 个 CUDA graph、
2 个多 GPU、3 个跨设备/pending copy，以及 3 个实际 CUDA 目的设备控制；
它们是设备适用范围，不计通过。CUDA r3 的 2 个 skip 仅为需要两张可见 GPU 的
native/backend lazy placement 控制；1 个 xfail 为 CuPy 13.6.0 使用无符号除法导出
负 stride 的已知 DLPack 限制。skip/xfail 均不计通过，也不声明已重验多 GPU。

完整 core tier、新 wheel 构建/独立安装及版本/tag/release 留待后续发布候选验收；
本轮源码通过不能替代这些门禁。历史完整结果及旧性能保留原来源，不转记为本轮。

## 插件实现收尾

- 公共 `K.cumsum` 走原生 scan；CPU float32/complex64 的长序列累加以更宽精度
  执行后恢复输出 dtype，CUDA/half 不变。使用与 native kernel 相同的 placement
  resolver，不以 host staging 或 ambient flag 猜执行设备。覆盖值/G/HVP/有界三阶、
  非连续布局/cotangent、非有限分量、整数提升与一/二层 native batching。
  这不改变 SVD 误差截断内部直接调用的 `jt.cumsum`；未复现其 rank 错误。
- native `vmap/vvag` 的内部 AD 保留嵌套 batch level、共享参数和位置别名隔离；
  增加非平凡纠缠线路的完整 state/value/gradient 独立 Torch 对照。
  默认 loop 仍保留，参数前置校验同时支持旧有整数 iterable，且不失败重试用户函数。
- 显式 `capture_step` 限确定性、内部完成 AD 的整步，保留 stats/refused/invalidate；
  不接管 `jit`，不宣称 replay 输出能继续外部 AD。rich/opaque 输入拒绝 replay；
  插件随机入口拒绝 capture，并对独立原生随机叶子作 exactly-once 局部保护。
- pending 显式 placement 的 `device` 标签从真实放置意图解析，已物化 tensor
  仍以真实 residency 为准；不混同 legacy `.cpu()` staging 与显式 CPU copy。
- 补齐 item/cast、rich tree、cond/switch eager 合同、complex128 中间量的显式
  实坐标 Jacobian/Hessian、24 叶/3 组 SGD 快照和空 COO/CSR 的有界测试。

## GPU 性能与预检

数据：`plugin-formal-r1-measurements.json`；SHA-256：`58270376e52b61abb38e8d349b147db70ecf2d6d1ed049524a639017464bbd97`。仅呈现完整审计通过的结果。

所有工作串行执行；两轮反转后端或算法/模式顺序，使用共享 performance-cuda 编译缓存。这不是严格冷启动（strict-cold）测量，first-call 不用于冷启动比较。以下 p50/p90 均来自每点 30 个同步计时样本；三组比较目标不同，不能合并统计胜点。

### Jittor / PyTorch：8 项摘要

扩围比较每点预热 3 次。比值为 Jittor / PyTorch，低于 1 表示 Jittor 更快。`vqe_vvag` 是默认 loop 路径，`vqe_vvag_native` 是显式 native 路径，分开报告。线路均为 n=6、depth=3；批量梯度 batch=4，Pauli 与采样为单线路（采样 256 shots）；扫描使用 32×4099 complex64；eigh 使用 8×8、batch=2 complex64。`sample_state` 使用共享显式 status，计时包含两端 int64 输出规范化；不是不同框架同 seed 随机数比较。

| 工作负载 | R1 p50 J/T | R2 p50 J/T | R1 p90 J/T | R2 p90 J/T |
| --- | --- | --- | --- | --- |
| pauli_expectations | 0.899917 | 0.887172 | 0.871377 | 0.792693 |
| sample_state | 0.990333 | 0.987689 | 0.983839 | 0.937573 |
| vqe_vvag | 2.181923 | 2.090194 | 2.104266 | 1.947162 |
| vqe_vvag_native | 0.635382 | 0.614319 | 0.579176 | 0.620552 |
| cumsum | 4.155796 | 4.017912 | 4.549768 | 4.388288 |
| cumsum_value_and_grad | 0.709402 | 0.836094 | 0.638595 | 0.759255 |
| eigh | 11.896638 | 2.643469 | 24.328803 | 3.059335 |
| eigh_value_and_grad | 1.881090 | 1.667947 | 1.876079 | 1.468244 |

### Jittor / PyTorch：逐轮完整时间

| 工作负载 | 轮次 | J p50 ms | T p50 ms | p50 J/T | J p90 ms | T p90 ms | p90 J/T |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pauli_expectations | 1 | 20.486138 | 22.764485 | 0.899917 | 21.486927 | 24.658577 | 0.871377 |
| pauli_expectations | 2 | 20.313029 | 22.896370 | 0.887172 | 20.926517 | 26.399266 | 0.792693 |
| sample_state | 1 | 14.591982 | 14.734426 | 0.990333 | 15.486836 | 15.741223 | 0.983839 |
| sample_state | 2 | 14.591593 | 14.773466 | 0.987689 | 15.575709 | 16.612793 | 0.937573 |
| vqe_vvag | 1 | 111.813813 | 51.245528 | 2.181923 | 115.377512 | 54.830281 | 2.104266 |
| vqe_vvag | 2 | 111.677785 | 53.429390 | 2.090194 | 118.410119 | 60.811643 | 1.947162 |
| vqe_vvag_native | 1 | 31.096465 | 48.941366 | 0.635382 | 32.425371 | 55.985350 | 0.579176 |
| vqe_vvag_native | 2 | 30.329839 | 49.371488 | 0.614319 | 31.770035 | 51.196379 | 0.620552 |
| cumsum | 1 | 0.121464 | 0.029227 | 4.155796 | 0.145821 | 0.032050 | 4.549768 |
| cumsum | 2 | 0.111596 | 0.027774 | 4.017912 | 0.148985 | 0.033951 | 4.388288 |
| cumsum_value_and_grad | 1 | 0.384585 | 0.542126 | 0.709402 | 0.422435 | 0.661507 | 0.638595 |
| cumsum_value_and_grad | 2 | 0.370589 | 0.443239 | 0.836094 | 0.410525 | 0.540694 | 0.759255 |
| eigh | 1 | 1.268651 | 0.106639 | 11.896638 | 2.791406 | 0.114737 | 24.328803 |
| eigh | 2 | 0.282701 | 0.106943 | 2.643469 | 0.348499 | 0.113913 | 3.059335 |
| eigh_value_and_grad | 1 | 2.235409 | 1.188359 | 1.881090 | 2.387733 | 1.272725 | 1.876079 |
| eigh_value_and_grad | 2 | 2.127452 | 1.275491 | 1.667947 | 2.186151 | 1.488956 | 1.468244 |

### Cumsum 算法 A/B（不是 PyTorch 比较）

同一 Jittor 核心上的 native scan / doubling 算法 A/B，每点预热 3 次。低于 1 表示 native 更快；不是整个插件版本的前后收益，也不能算作对 PyTorch 的胜点。本组输入启用梯度，forward 保留可微构图而不调用反向；AD 使用公共 value_and_grad。两臂均省略 K.cumsum 的公共包装，不能与上表 inference 前向的绝对时间混算。

| 用例（含轮次） | native p50 ms | doubling p50 ms | p50 N/D | native p90 ms | doubling p90 ms | p90 N/D |
| --- | --- | --- | --- | --- | --- | --- |
| r1-2x3-float32-forward | 0.043008 | 0.028562 | 1.505777 | 0.059072 | 0.037116 | 1.591524 |
| r1-2x3-float32-ad | 0.165016 | 0.137449 | 1.200562 | 0.201492 | 0.160634 | 1.254353 |
| r1-2x3-complex64-forward | 0.131385 | 0.030015 | 4.377383 | 0.155978 | 0.040553 | 3.846230 |
| r1-2x3-complex64-ad | 0.365293 | 0.146651 | 2.490900 | 0.399190 | 0.165132 | 2.417398 |
| r1-32x4099-float32-forward | 0.046355 | 0.147606 | 0.314047 | 0.070202 | 0.171929 | 0.408321 |
| r1-32x4099-float32-ad | 0.177776 | 0.455968 | 0.389887 | 0.235240 | 0.503372 | 0.467327 |
| r1-32x4099-complex64-forward | 0.173086 | 0.146452 | 1.181858 | 0.218059 | 0.160330 | 1.360066 |
| r1-32x4099-complex64-ad | 0.381847 | 0.488278 | 0.782028 | 0.416487 | 0.554343 | 0.751317 |
| r2-2x3-float32-forward | 0.044607 | 0.029031 | 1.536539 | 0.071862 | 0.037104 | 1.936752 |
| r2-2x3-float32-ad | 0.189714 | 0.139219 | 1.362703 | 0.232582 | 0.192726 | 1.206803 |
| r2-2x3-complex64-forward | 0.128593 | 0.028447 | 4.520363 | 0.155123 | 0.037540 | 4.132221 |
| r2-2x3-complex64-ad | 0.371138 | 0.153306 | 2.420889 | 0.454374 | 0.209866 | 2.165061 |
| r2-32x4099-float32-forward | 0.048621 | 0.142034 | 0.342323 | 0.070551 | 0.158160 | 0.446074 |
| r2-32x4099-float32-ad | 0.171330 | 0.434265 | 0.394529 | 0.228968 | 0.496019 | 0.461612 |
| r2-32x4099-complex64-forward | 0.134514 | 0.142989 | 0.940730 | 0.173235 | 0.161441 | 1.073060 |
| r2-32x4099-complex64-ad | 0.377570 | 0.482422 | 0.782654 | 0.424075 | 0.529886 | 0.800314 |

### Capture / eager A/B（不是 PyTorch 比较）

同一 Jittor 核心内部自动微分整步比较，不含优化器；每点预热 5 次。所有计时样本必须成功 replay，输入变化时检查完整 value/gradient。比值为 capture / eager，低于 1 表示 capture 更快；record=False 与 True 分开。graph_samples=0 仅表示 executor replay，不能称作 CUDA graph 收益；只有 graph_samples=30/30 才称全部计时样本使用 CUDA graph。

| 配置 | record | 轮次 | capture p50 ms | eager p50 ms | p50 C/E | capture p90 ms | eager p90 ms | p90 C/E | replay 样本 | graph_samples | 执行类型 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| n4/d2 | false | 1 | 4.722010 | 12.132043 | 0.389218 | 5.263792 | 13.677917 | 0.384839 | 30/30 | 0/30 | executor replay（非 graph） |
| n4/d2 | false | 2 | 4.889299 | 12.730651 | 0.384057 | 5.227571 | 14.257298 | 0.366659 | 30/30 | 0/30 | executor replay（非 graph） |
| n4/d2 | true | 1 | 0.943088 | 12.132043 | 0.077735 | 0.950615 | 13.677917 | 0.069500 | 30/30 | 30/30 | CUDA graph（全部） |
| n4/d2 | true | 2 | 0.942206 | 12.730651 | 0.074011 | 0.945109 | 14.257298 | 0.066289 | 30/30 | 30/30 | CUDA graph（全部） |
| n6/d3 | false | 1 | 10.535466 | 26.281201 | 0.400875 | 10.847927 | 27.822856 | 0.389893 | 30/30 | 0/30 | executor replay（非 graph） |
| n6/d3 | false | 2 | 10.480985 | 25.538291 | 0.410403 | 10.546292 | 26.848509 | 0.392807 | 30/30 | 0/30 | executor replay（非 graph） |
| n6/d3 | true | 1 | 2.175628 | 26.281201 | 0.082783 | 2.182854 | 27.822856 | 0.078455 | 30/30 | 30/30 | CUDA graph（全部） |
| n6/d3 | true | 2 | 2.176306 | 25.538291 | 0.085217 | 2.180386 | 26.848509 | 0.081211 | 30/30 | 30/30 | CUDA graph（全部） |

范围说明：本轮冻结的 TensorNetwork-NG 0.5.1 公共 PyTorch complex SVD 参考路径未通过重建校验，未纳入这 8 项有效性能比较；不能将该参考缺陷计为 Jittor 的成功或失败。本格式化步骤仅复核已审计 JSON 的完整性、统计量和比值，不重新运行框架；完整数组、真实设备、源码与同步门禁的证据来自原测量及独立审计记录。


- scan 算法 A/B：2×3 的 float32/complex64 前向及 AD 两轮全部退步，native/doubling p50 为 1.20–4.52；32×4099 float32 的 p50/p90 明显改善，但前向 max 比值仍为 1.26/1.87，长尾未全面改善（AD 的 max 则两轮改善）。长 complex64 前向 p50 为 1.182/0.941、p90 为 1.360/1.073，未见稳定优势；其 AD p50 约为 0.782。此组前向启用梯度、保留可微构图且两臂省略公共 cumsum 包装，不与上表 inference 绝对时间混算。短 scan 的插件分流/混合策略仍有待 profile 与更宽形状扫描，不能写成插件已无优化空间。
- capture/eager：n4/d2 与 n6/d3 两轮中，executor replay p50 为 eager 的 0.384–0.410；`record=True` 为 0.074–0.085，且全部计时样本实际为 CUDA graph（每点 30/30）。这是同核心确定性内部 AD 相对 eager 的收益，不是 PyTorch 对比，也不包含优化器、随机或外部 AD。

所有速度比都以完整值/梯度、shape/dtype、真实设备、固定输入及来源稳定为前提。
共享编译缓存，first-call 不是统一清空缓存的 cold-cache；保留预热、逐次样本、
p50/p90/均值/最大值，不删长尾。scan A/B 仅隔离算法，不冒充完整公共接口前后比；
其输入启用梯度，forward 保留可微构图而不调用反向，AD 使用公共 value_and_grad，
两臂均省略 K.cumsum 公共包装；不能与跨框架 inference 前向的绝对时间混算。
capture A/B 是同核心相对 eager，只有实际 graph 计数覆盖全部样本时才称 CUDA graph。
最终汇总已通过完整 sequence、子任务退出码及同一冻结源码回执门禁；重新读取
三类保存数组并复算 30 样本统计，见[完整审计](plugin-formal-r1-measurements.json)。scan 以 NumPy 宽累加为独立参考；capture 的
数组复核是 eager/replay 对照，不是独立物理 oracle。设备与执行来源沿用原 worker
同步时的记录，不把离线 JSON/NPZ 审计写成重新执行了框架或性能。

新增 sample_state 测量包含两端计时区内的显式 int64 输出归一化：公开 TC 合同
只承诺整数，Jittor 默认 int32、PyTorch 默认 int64。原生 dtype 仍先检查并保存，
输出保持相同 int64、shape 与逐样本精确比较；不在比较器中隐藏 cast。
它使用共同显式 status 和完整 state/probability/NumPy inverse-CDF 对照，不是跨框架 RNG 同 seed 测试。
Pauli workload 仍是已有 `expectation_ps(reuse=True)` 的逐项向量，不是新增批量收缩算法。

旧扩围 smoke 共 16 对：报告状态为 12 passed、4 not_compared，但 families 整组存在
早期来源漂移，不能作为最终源码或正式速度证据。scan AD 和 SVD AD 的 Jittor
worker 均因源码漂移退出；公共 Torch complex SVD 前向/AD 同时存在参考重建失败，
不能把 SVD AD 的双端失败只归为 oracle。另有 sample_state 原生整数宽度门槛失败。
最终源码重新预检正式测量的 8 项，旧失败不覆盖、不重新标记。

## 确认的问题与修正记录

1. CPU 原生 scan 长序列在输出精度中顺序累加，值/G/HVP 超既有容差。
   4099 元素 complex64 例的最大绝对误差分别为 0.0033722、9.31381、0.0232544。
   宽累加候选三者与隔离 Torch 逐元素一致，旧 doubling 在原容差内；不据此推断
   Torch 内部算法。插件公共接口已保护，上游一般精度问题仍见 core-gaps §3.23。
2. 原生 CPU capture 拒绝收尾会重跑已同步但仍保留的 RandomOp：5 次函数调用
   消耗 eager `[1,3,4,5,6]` 次流。纯核心控制在 `keep_graph=0` 内强同步独立叶子
   后恢复 `[1,2,3,4,5]`。插件随机接口已保护，不能泛称任意副作用算子已修；见 §3.22。
3. 纯核心 pending 设备探针确认显式 CPU↔CUDA 双方向标签随 ambient 错误变化，
   但实际 placement/执行正确；另保留 legacy/explicit `.cpu()` 对照。插件已适配；见 §3.24。
4. 无保护的 core capture 将 OrderedDict 当静态 holder，替换叶子可 replay 旧值。
   plain dict 控制正确；插件拒绝这些 rich 输入，未把核心未承诺的容器扩展列为核心缺陷。
5. 本轮默认 loop 接入共用 vmap validator 后曾拒绝旧有 range/NumPy整数 iterable。
   最终恢复 tuple(iterable)+整数协议，保留空/重复/越界/类型检查；新增 24 节点并双端定向通过。
6. TensorNetwork-NG 0.5.1 公共 PyTorch complex SVD 返回 `V.T` 而非 `V.H`；
   独立 2×2 重构误差 1.96550238，native Torch 为 4.915e-7。保留原参考失败，
   不修改 oracle 制造胜点，不列为 Jittor core-gap；个别 TFIM rank1 截断 MPS
   的完整态/梯度通过不关闭本轮冻结 0.5.1 的通用参考错误。
   另于 2026-11-03 只读核对上游默认分支
   `base@9f1712ae29ec2a00b730e571a1187cf7572f26ca`，其源码版本为 0.5.2，
   [PyTorch SVD 实现](https://github.com/refraction-ray/TensorNetwork-NG/blob/9f1712ae29ec2a00b730e571a1187cf7572f26ca/tensornetwork/backends/pytorch/decompositions.py)
   已使用 `torch.transpose(torch.conj(v), 0, 1)`；
   [PyPI 0.5.2](https://pypi.org/project/tensornetwork-ng/0.5.2/) 上传于 2026-10-25。
   这只是上游源码修正与发行版本存在的确认，本轮未安装或执行 0.5.2。
   后续先独立复验发行包的 complex SVD、梯度及截断合同；不覆盖上述 0.5.1
   失败，不把源码检查记为运行通过，也不据此生成正式 SVD 性能比值。

前期 targeted/full 中止和失败回执均保留。测试 spy 曾替换 jt.cumsum，导致 native
规则安装标志与 pytest 恢复的函数不一致；最终改为观察 K.cast，避免测试污染。
旧 full-cpu-r5/full-cuda-r1 是发现 iterable 回归后手工停止（exit -15），不是自然测试失败，
也不是完整通过；其原始中止记录不变。
随后 `full-cuda-r2` 触及整轮 10800 s 预算，回执为 exit_code=-15、timeout=true、
seconds=10810.635735819、source_unchanged=true；[日志](full-cuda-r2.log)最后在
94% 的 `test_tensordot_values_operand_and_public_gradients[outer-float32]` 执行中，
见[超时回执](full-cuda-r2.json)。这是整轮超时，不是断言失败或完整通过；
不能从最后一个节点推断全部耗时原因，也不把超时前的进度拼接成全量验收。
最终验收标签改为 `full-cpu-r6` / `full-cuda-r3`。r3 重跑方案保持同一冻结源码和
全部 1541 节点，仅将整轮预算提高为 21600 s，不修改实现、测试、容差或性能计时协议。
r3 已完整结束，结果见上表；这不覆盖 r2 超时及更早 r1 手工中止证据，也不据重跑
耗时差异推断超时根因或性能收益。正式 GPU 性能已另行串行完成，完整数值和来源审计通过；
新暴露的短 scan 性能退步与 eigh/默认 loop 落后点保留在上表，不能据源码正确性通过
宣布全部插件性能工作已经完成。

## 复现与附件

日常验收按插件安装指南和 `tests/conftest.py` fixture 选择 CPU/CUDA profile；
正式跨框架测量使用维护的 `tools/performance/run.py`，双方独立解释器，明确固定
`--plugin-source`、`--jittor-tree`、TC 来源及 CUDA oracle。所用请求和输入 NPZ 原样附在各测量目录。

归档 `run.py`、suite/AB/probe 脚本保留当时机器路径，主要用于审计；在其他工作区
复现需按安装指南配置路径和独立解释器，不能把历史临时路径当作通用安装命令。
[附件清单](artifact-manifest.json) 记录每个文件 SHA256 与大小；运行时、数值测试和基准源码与冻结测量一致；测量后仅更新能力评估文字、生成产物及文档。交付审计结果保存在附件 `delivery-audit.json`，检查逻辑见[审计脚本](audit_delivery.py)。
