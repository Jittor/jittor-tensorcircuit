# jittor-tensorcircuit

TensorCircuit-NG 的 Jittor 后端插件。

## 开发环境

从三个仓库的共同父目录创建 uv 环境，并全部使用本地 editable 安装：

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  --config-setting editable_mode=compat -e ./jittor
uv pip install --python .venv/bin/python \
  -e ./tensorcircuit-ng \
  -e './jittor-tensorcircuit[dev,gpu]'
```

2026-10-15 的候选复验使用 Jittor `73bffaed`，源码 tree `e0d9446` 与
上游 `Jittor/jittor` 的 `2.0-refactor@659e6a47` 完全相同，包版本为 `2.0.0`。
插件整合 `514flowey/jittor-backend-fix` 的 `1079f70`、`a11f8fe`，同时保留
本地已完成验收的 `27593ac` 测试。TensorCircuit-NG 固定为 `e606e50b`。
每批验证记录实际 SHA、源码 tree 与加载来源；旧 `316e1fe79` 结果只作历史对照。
数值回归通过显式 `PYTHONPATH` 加载隔离工作树，未改变共享环境旧 editable 安装。
另在全新 venv 完成三个项目的 editable 安装、`pip check` 和 CPU smoke，
确认 Jittor distribution metadata 为 `2.0.0`；随后插件 wheel 构建、安装和
CPU smoke 也通过。独立安装环境随后安装 `0.1.0b1` wheel，完成 CUDA 全量
**785 passed、1 strict xfailed、0 skipped**（11350.82 秒），包括 cotengra/autoray
strip-exponent 收缩和读取结果前的真实 CUDA 驻留检查。
核心和 TensorCircuit 仍为 editable，不代表 Jittor wheel
或 PyPI 安装已经验收。正式安装核心时采用 `editable_mode=compat`，避免与可选的
compat 包并存时产生空 namespace 遮蔽；不要让 `pip` 从 PyPI 替换本地 Jittor
或 TensorCircuit-NG，也不要在主环境安装独立 PyTorch。

**基础 eager complex64 CPU/CUDA beta 功能及插件 wheel 安装验收通过。**
`v0.1.0b1` 使用 GitHub 预发布分发，固定源码依赖与安装方法见
[发布说明](docs/releases/0.1.0b1.md)；本次不上传 PyPI，不改变私有仓库可见性。
计算实现冻结于 `67c98560`，发行版仅同步版本 fallback 为 `0.1.0b1`；结果如下，所有会话均退出 0：

| 验证 | 最终结果 | 耗时 |
| --- | --- | --- |
| 插件 CPU 全量 | 777 passed、9 skipped、2 warnings | 1789.66 秒 |
| 插件 CUDA 全量 | 784 passed、1 skipped、1 strict xfailed、2 warnings | 10230.99 秒 |
| 独立安装 beta wheel CUDA 全量 | 785 passed、1 strict xfailed、0 skipped、2 warnings | 11350.82 秒 |
| 官方 core 双会话合计 | 322 passed、42 skipped、1 xfailed | 664.99 + 1260.74 秒 |

两个插件 profile 的 XML 均为 786 节点，保留原 703 项并新增 83 项；
`completeness.log` 已记录 `BETA_INTEGRATION_COMPLETENESS_OK`。
CPU 跳过的八项 CUDA 专用测试全部在 CUDA 通过。源码环境的唯一环境 skip 为 cotengra，
已在独立 wheel CPU 和 CUDA 补验；安装后 CUDA 全量保留全部 786 节点，
`INSTALLED_BETA_CUDA_COMPLETENESS_OK` 确认无遗漏。CUDA 唯一严格 xfail 是
CuPy 13.6 负 stride producer 限制，不计为通过。官方 core 有两个完整会话标记；
旧三节点按上游新断言通过，不表示旧调度/内存阈值重新满足。

验收限定为已声明的基础电路、测量/采样、稳定 rank 截断、一阶梯度和真实设备合同，
不是全 API、完整 complex128、ACL、函数级 compile 或 native vmap 性能等价。
源码全量使用共享解释器加载隔离源码；新增安装后 CUDA 全量清除 `PYTHONPATH`，
确认加载 site-packages 中的插件 wheel，五个模块与发布源码逐字节一致。
Jittor 和 TensorCircuit 仍为固定源码 editable 安装，不外推三项目的 PyPI/wheel 全链路验收。
Black、mypy、能力矩阵与 diff 检查均通过，测试完整性与原始证据单独归档。

历史 `316e1fe79` 的 10-02 完整 CPU 为 **698 passed、5 skipped**，完整 CUDA 为
**702 passed、1 xfailed**；CPU 跳过的五项 CUDA 专用测试均在 CUDA 通过，
唯一 xfail 是已知的 CuPy 13.6 负 stride 导出限制。插件基础功能回归通过，
但当时官方 core native 会话有三项失败；旧结果不能外推新基线。
历史完整性证据见 [开发记录 §3.15](docs/development-plan.md#315-基础-complex64-beta-完整验收)，
本轮整合与安装验收见 [开发记录 §3.16–§3.17](docs/development-plan.md#316-候选分支整合与-jittor-200-复验)
和 [core-gaps](docs/jittor-core-gaps.md)。能力矩阵保留未覆盖合同的历史证据，
不自动升级整个 profile。较大的核心修改继续只记录问题，等待上游。

下一阶段以文档交付和正确性约束下的性能对标为主线。TensorCircuit-NG 的
`docs/source/jittor.rst` 已补充安装与 CPU/CUDA 上手指南，具名示例通过独立 beta
wheel 验证；静态页面及导航有效、相较原版无新增诊断，但全站已有告警仍使严格
构建失败。具体边界见 [文档验收记录](docs/development-plan.md#318-上手文档验收与性能阶段启动)。
性能工具、结果口径和接口优化优先级见 [性能开发](docs/performance.md)；不把
已通过的功能验收解释为 PyTorch 性能对等。复数 GEMM 加速优先反馈上游，
插件仍可推进 native 批处理、确定性整步重放与包装层开销分析，不必整体等待。
发布后的源码候选增加 guarded 二维 `matmul` 快速路径，保留转置 view、空维、
广播和非连续输入的原有路径；范围与验证见 [性能优化记录](docs/performance.md#6-插件二维-matmul-快速路径)。
它不在已发布的 `v0.1.0b1` wheel 内。TensorCircuit-NG 文档源码仍留在本地，
未推送或上线，既有 beta release 不变。

CPU 和 GPU 使用独立的 Jittor 编译缓存。必须在当前 Python 进程第一次
`import jittor` 之前选择 profile，并且切换 profile 后启动新进程。CPU/GPU
首次 JIT 编译按核心仓库要求串行执行。缓存默认位于同级
`jittor-lab/_state/tensorcircuit-refactor-2.0/`，可通过 `JTTC_CACHE_BASE`
覆盖；显式 `JITTOR_HOME` 不再改写共享配置，旧配置竞争问题已关闭。
完整 GPU profile 同时设置 `CUDA_PATH` 并将所选 toolkit 的 `lib64` 放在
动态库搜索路径前部，确保 Jittor 与 CuPy 的 cuBLAS/cuSOLVER 来自同一版本。
Jittor 2.0 的脚本使用 `JT_BUILD_NVCC_PATH`；仅指定编译器路径不能避免
系统 CUDA 动态库混入。

```bash
cd jittor-tensorcircuit

# CPU 开发
source scripts/activate_cpu.sh

# 正式 GPU 开发基线；GPU extra 提供 numpy_code 所需的 CuPy
# 复用已配置的 CUDA 12.2 + cuDNN 8；其他安装位置设置 JTTC_CUDA_ROOT
source scripts/activate_gpu_jtcuda.sh

# 仅验证本机 CUDA 编译器，不启用 cuDNN/cuFFT/cuSPARSE
source scripts/activate_gpu_system_smoke.sh
```

常用验证命令：

```bash
source scripts/activate_cpu.sh
python -m pytest -q --jittor-device=cpu
python example.py

source scripts/activate_gpu_jtcuda.sh
python -m pytest -q tests/test_plugin.py --jittor-device=cuda
python scripts/gpu_smoke.py
```

基础 `measure/sample` 已覆盖 Circuit、DMCircuit、MPSCircuit 和 U1Circuit，
本轮 CPU/CUDA 全量均包含四类工作流。CUDA MPSCircuit 保留并通过
2、3、5 比特的重复 lazy 构图、measure/sample、实现概率和设备驻留验收；
截断覆盖绝对/相对阈值、最大 rank 组合及稳定 rank 区间梯度。
这不代表任意模型或完整 complex128 profile 都已验收，精确范围见开发记录 §3.16。

`grad/value_and_grad` 按参数位置隔离重复 Var 和 pytree 叶子，要求目标输出为
实标量；`vvag` 同样要求每个样本返回实标量。float64/complex128 的多目标梯度
依赖 scalar ArrayOp JIT key 的核心修复，以避免跨 dtype 内核缓存冲突，见
[开发记录](docs/development-plan.md#34-多目标梯度核心修复记录)。
独立随机状态默认仍使用 NumPy Generator；原生设备 Generator 和 native
vmap/VVAG 以显式可选入口提供，见下方说明。

Python 数值创建及 sum/mean 的 dtype、标量和空维度语义已补充差分；std 使用
设备内 FP64 缩放和中心化，改善 float32/complex64 极端幅值的稳定性。
optimizer 更新要求参数 Var 身份和顺序稳定，支持 SGD/Adam 常用配置的多步训练及
factory 恢复原生状态；暂停/恢复、延迟参数、零梯度、新参数组和 Nesterov
生命周期差分保持在测试集中。直接将一个 optimizer 的 `state_dict()` 传给
另一个时，真实 PyTorch 2.5.1 也共享 momentum；独立快照需另行复制。
Jittor native `clone` 是共享 storage 的 view，不等同于 PyTorch 的独立 clone；
应使用 `.copy()` 或 `copy.deepcopy` 创建快照。原生 CUDA 默认 fused 与
`fused=False` 的 copy/deepcopy 隔离探针均通过，不再将此列为核心缺陷。
插件 SGD/Adam checkpoint 回归已采用真正复制、严格同步、独立 CPU 观察和
真实设备断言，在 CUDA 两项均通过；SGD 还确认 22 个参数更新条目实际走 fused
dispatch。这关闭原快照 xfail，不外推跨设备或任意 lazy checkpoint 合同。
历史 CPU/CUDA 结果和旧 checkpoint 迁移策略见
[开发记录 §3.14](docs/development-plan.md#314-上游合入后的集成复验)，本轮快照复验见
[§3.16](docs/development-plan.md#316-候选分支整合与-jittor-200-复验)；
ACL fused 动量暂停仍为历史源码审查风险，未做 ACL 真机验证；复数参数和
跨设备 checkpoint 尚未验证。

`jit` 默认返回 eager callable，显式 `jit_compile=True` 仍 fail-fast；
Pauli sum 的 registry 适配不需要放宽该合同。设备接口报告张量实际 residency；
`.numpy()` 读回后若数据已在 CPU，重新用于 CUDA 前必须实际迁移，不把 host
存储仅按全局 CUDA flag 标为 GPU。原候选在 host fetch/原生 `.cpu()` 后确实
发生“报告 GPU、迁移原样返回而存储仍为 CPU”的错误，该启发式不纳入整合。
修补后的三种 host 来源迁回 CUDA 定向回归已通过；核心尚无持久逻辑设备合同。

复数 `power` 的 Python 整数及整数值实数标量指数走可微乘法组合。
普通 eager 输入的通用 exp/log 分支在可求导时增加一次零值标量检查；含零底时
前向保留原定义，求导明确拒绝，不返回错误零梯度。非零二阶导已有定向回归。
native vmap 仅支持上述整数值标量路径，通用分支明确拒绝；仍不宣称完整 pow parity。

此前批次补充张量收缩前向与梯度差分，修复轴规范化、矩阵 rank 合同和 CUDA 空收缩；
高维 lexsort 已改为设备内排序。原生 CUDA cumsum 的旧 float64 多行错误
此前已通过定向前向和梯度复验；插件默认保留已有可微扫描 fallback，
仅显式 native vmap 的 BatchedVar 输入接入原生扫描规则，不承诺其高阶 AD。
独立安装的 CUDA/cotengra 验证已完成；后续以文档和性能基线为优先，继续保留
partial/unverified 的 dtype、pytree、控制流及 complex128 差分扩围。核心尚未闭合的 P1 包括
自定义 Function 高阶 AD、原生复数 pow 和 CPU 整数零除异常；P2 包括原生 SGD
缺席梯度、DLPack/逻辑设备及 batching/compile 边界。ACL 风险不属于本轮设备范围，
未实测的 CUDA 边界不能从 CPU 外推；较大核心改动仍交上游。
增强能力的现有支持与上游缺口见
[新核心验收记录](docs/development-plan.md#37-新核心验收与显式原生路径)和
[core-gaps](docs/jittor-core-gaps.md)。

PyTorch 差分使用独立的 CPU-only uv lock 和进程，不能把 PyTorch 安装到
Jittor 主环境：

```bash
scripts/setup_torch_reference.sh
source scripts/activate_cpu.sh
python -m pytest -q -m reference --jittor-device=cpu
```

参考环境固定为 Python 3.11.13、PyTorch 2.5.1 CPU、NumPy 1.26.4、
SciPy 1.17.1 和 TensorNetwork-NG 0.5.1；TensorCircuit-NG 使用本地 editable
源码。差分通过 JSON 请求和禁用 pickle 的 NPZ 交换数据，Jittor 与 PyTorch
不会进入同一解释器。

能力矩阵由两层抽象接口、PyTorchBackend 和 JittorBackend 的源码生成：

```bash
python tools/backend_capabilities.py generate
python tools/backend_capabilities.py check
```

机器可读结果见 [backend-capabilities.json](docs/backend-capabilities.json)，
便于阅读的表格见 [backend-capabilities.md](docs/backend-capabilities.md)。语义判断
集中在 `backend-capabilities.overrides.toml`，不能仅因存在同名实现就标记为通过。

## 使用

```python
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jtc.enable()
K = tc.set_backend("jittor")
```

显式使用已有 batching rule 的确定性子集：

```python
x = K.ones((4, 3), dtype="float32")
f = lambda row: K.sum(row * row)
values = K.vmap(f, native=True)(x)
values, gradients = K.vvag(f, native=True)(x)
```

默认仍走 pytree-aware loop。native 模式只执行一次 Python 函数，保留 pytree
及 VVAG/`grad(sum(vmap(...)))` 的跨样本累加梯度；新增未映射共享 target 的
逐样本 `vmap(grad(...))` 和共享矩阵/RHS solve 回归。共享 target 的核心 backward
仍内部逐样本执行，不能据此宣称性能等价。不支持的算子直接报错，不会失败后重新执行 loop。
stateful random 在 native vmap 内提前拒绝；采用上述核心修补后，嵌套 transform
可直接返回外层共享 BatchedVar，并保持批轴与梯度。普通 broadcast 已覆盖
隐式扩维、显式插轴、嵌套 batch、别名入口和梯度；native vmap 对重复插轴
编号明确报错。其他算子仍需逐项验收。核心的标量左侧加、减、乘、除已有实现，
不再要求将 `3 * BatchedVar` 改写。普通共享参数仍可使用，
不宣称完整随机变换或函数编译能力。

实验性的原生 eager RNG 也需要显式选择：

```python
g = K.set_random_state(17, get_only=True, native=True)
state = g.get_state()
samples = K.stateful_randu(g, (4, 3), dtype="float32")
g.set_state(state)
replayed = K.stateful_randu(g, (4, 3), dtype="float32")
```

不传 `get_only=True` 会将该生成器设置给 `implicit_*`。原生生成器绑定创建时的
CPU/CUDA 设备，状态仅支持同设备保存/恢复，是核心的字符串协议，不能与 NumPy
的 `bit_generator.state` 互换，也不支持跨设备移植状态。每个随机原语在返回前
设备同步以保证状态按调用顺序推进；样本不传回 CPU。
categorical 的权重校验会同步标量，采样和候选索引仍在设备完成。

CPU/CUDA float32/64 的 uniform/normal 非零 checkpoint 已通过 65536 样本精确重放回归。
CUDA 核心使用带 `philox` 标记的新状态；旧版本的非零 CUDA checkpoint 会明确拒绝，
需要重新 seed，不能无损续播旧流。旧 CPU 状态仍可读取，不保证跨版本或跨设备的
随机序列兼容性。重新 seed 与恢复非零状态是不同合同，编译/随机变换组合仍需另行验收。

DLPack 非连续导入提供同设备连续拷贝，不是零拷贝 view。CuPy 13.6.0 的
原始负 stride 导出有元数据错误，插件不会猜测修正。空 CUDA 外部张量的
设备元数据已获修复，原生消费者也补充了 metadata/ownership 校验。
插件与原生 `jt.to_dlpack`、`Var.dlpack`、`Var.__dlpack__` 都拒绝非连续导出
（包括原生 `copy=True`）；需要导出时先显式调用 `.contiguous()`。
连续及连续 offset view 保留原生零拷贝路径。完整 stride 导出、细粒度 stream
和多 GPU 互操作仍不在已验收范围，详见 core-gaps 与开发记录。

## 开发规划

完整后端的环境审计、能力差距和分阶段路线见 [开发规划](docs/development-plan.md)。需要反馈给 Jittor 核心维护者的正确性与性能缺口见 [Jittor 核心能力清单](docs/jittor-core-gaps.md)。
