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

后续实验统一基于 [`514flowey/jittor`](https://github.com/514flowey/jittor)
的 `refactor-2.0` 分支；2026-09-24 同步提交为
[`e40cb0db`](https://github.com/514flowey/jittor/commit/e40cb0db7150ce2ab7eef8af3ae0b73a3dd15844)。
每批验证前同步该远端分支并记录实际 SHA，不再以 `master` 或
`xiazhuo/scalar-array-jit-key` 作为默认实验基线；旧分支保留用于历史对照。
该分支源码声明的包版本仍为 `1.3.11.0`，分支名称不等于包版本，必须同时核对
本地提交和 editable 安装来源。核心采用 `editable_mode=compat`，避免与可选的
compat 包并存时产生空 namespace 遮蔽；不要让 `pip` 从 PyPI 替换本地 Jittor
或 TensorCircuit-NG，也不要在主环境安装独立 PyTorch。

迁移状态：上游已合入此前的必要回迁和局部修补，并新增原生 complex128、
SVD 联合相位梯度、SGD 常规 dampening 和 cumsum/solve batching rule。
本轮集成修补复数标量形状、混合精度运算、complex128 DLPack 导入、COO 精度、
复数扫描及高阶反传、稳定排序、收缩形状与 batching 路径、余数梯度和插件原生 API 适配；
不能将裸 `e40cb0db` 与含这些补丁的验证树等同。
本批对应核心修复提交 `d698dded85b1245d3301a98e4580102a1d4262b5`；
CPU/CUDA 定向复验已完成，全量 profile 与通用门禁尚未收口。
能力矩阵保留旧基线 `063531e5` 的历史证据，并按本轮已确认缺陷收紧部分状态，不自动提升为新分支
完整验收；本轮范围及剩余边界见[开发记录](docs/development-plan.md)
和 [core-gaps](docs/jittor-core-gaps.md)。

09-26 后续核心提交 `98a76e04d10a8d90bb1bcfe67167fbbc9aa5f5b0` 仅保留小范围保护：
原生 DLPack 导出拒绝非连续布局，调用方需先显式
`.contiguous()`；CPU/CUDA 定向验证通过，不代表 stride 导出已实现。
SGD 动量生命周期的完整修复涉及 native、fused、兼容层/FSDP 和 checkpoint 迁移，
本地改造候选已撤回，复现与验收条件记录在 core-gaps 等待上游。后续较大核心改动采用同样边界，
插件差分与完整 profile 验证仍可继续推进，详见开发记录 §3.13。

CPU 和 GPU 使用独立的 Jittor 编译缓存。必须在当前 Python 进程第一次
`import jittor` 之前选择 profile，并且切换 profile 后启动新进程。CPU/GPU
首次 JIT 编译按核心仓库要求串行执行。缓存默认位于同级
`jittor-lab/_state/tensorcircuit-refactor-2.0/`，可通过 `JTTC_CACHE_BASE`
覆盖；显式 `JITTOR_HOME` 不再改写共享配置，旧配置竞争问题已关闭。
完整 GPU profile 同时设置 `CUDA_PATH` 并将所选 toolkit 的 `lib64` 放在
动态库搜索路径前部，确保 Jittor 与 CuPy 的 cuBLAS/cuSOLVER 来自同一版本。
仅指定 `nvcc_path` 不能避免系统 CUDA 动态库混入。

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
CPU 四类工作流均已有回归。开发记录 §3.9 的 CUDA MPSCircuit 生命周期修复批次已通过
2、3、5 比特的重复 lazy 构图、measure/sample、实现概率和设备驻留验收，
已撤掉该路径的 skip；这解除原来的直接 beta 阻塞，不代表任意模型或完整
complex128 profile 都已验收。最新基线的独立复验范围见开发记录 §3.12。

`grad/value_and_grad` 按参数位置隔离重复 Var 和 pytree 叶子，要求目标输出为
实标量；`vvag` 同样要求每个样本返回实标量。float64/complex128 的多目标梯度
依赖 scalar ArrayOp JIT key 的核心修复，以避免跨 dtype 内核缓存冲突，见
[开发记录](docs/development-plan.md#34-多目标梯度核心修复记录)。
独立随机状态默认仍使用 NumPy Generator；原生设备 Generator 和 native
vmap/VVAG 以显式可选入口提供，见下方说明。

Python 数值创建及 sum/mean 的 dtype、标量和空维度语义已补充差分；std 使用
设备内 FP64 缩放和中心化，改善 float32/complex64 极端幅值的稳定性。
optimizer 更新要求参数 Var 身份和顺序稳定，支持 SGD/Adam 常用配置的多步训练及
factory 恢复原生状态；SGD 常规 dampening 已获上游修复，但延迟初始化动量、
旧 checkpoint 和 ACL 路径仍需完善；复数参数和跨设备 checkpoint 尚未验证。详情见
[开发记录](docs/development-plan.md#35-基础张量与多步训练验证记录)。

本批补充张量收缩前向与梯度差分，修复轴规范化、矩阵 rank 合同和 CUDA 空收缩；
高维 lexsort 已改为设备内排序。原生 CUDA cumsum 的旧 float64 多行错误
此前已通过定向前向和梯度复验；插件默认保留已有可微扫描 fallback，
仅显式 native vmap 的 BatchedVar 输入接入原生扫描规则，不承诺其高阶 AD。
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
及 VVAG/`grad(sum(vmap(...)))` 的跨样本累加梯度；未映射共享 target 的
逐样本 `vmap(grad(...))` 仍有核心缺口。不支持的算子直接报错，不会失败后重新执行 loop。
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

已确认核心 CUDA float64 uniform、float32/float64 normal 流恢复非零状态后，
大批量序列不能正确重放；categorical 内部也使用 float64 uniform 流。
原生 CUDA 工厂会给出 RuntimeWarning，
需要可靠 checkpoint 保存/恢复时应继续使用默认 NumPy 模式。
重新设置 seed 的重放与状态快照恢复是两个不同合同，不能相互替代。

DLPack 非连续导入提供同设备连续拷贝，不是零拷贝 view。CuPy 13.6.0 的
原始负 stride 导出有元数据错误，插件不会猜测修正；零元素 CUDA 外部张量
使用空指针时，导入/同步可完成，但 DLPack 导出的设备元数据仍报 `location none`。
此外，原生非连续 Var 的 DLPack 导出未携带 stride，`copy=True` 也会给出错误值。
插件 `to_dlpack` 因此明确拒绝非连续输入；需要导出时先显式调用 `.contiguous()`。
连续张量仍交给原生零拷贝路径，直接调用 `Var.__dlpack__` 不受此保护。
上述缺口详见 core-gaps，不把导入的设备内拷贝当作完整 stride 互操作支持。

## 开发规划

完整后端的环境审计、能力差距和分阶段路线见 [开发规划](docs/development-plan.md)。需要反馈给 Jittor 核心维护者的正确性与性能缺口见 [Jittor 核心能力清单](docs/jittor-core-gaps.md)。
