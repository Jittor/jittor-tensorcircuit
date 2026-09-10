# jittor-tensorcircuit

TensorCircuit-NG 的 Jittor 后端插件。

## 开发环境

从三个仓库的共同父目录创建 uv 环境，并全部使用本地 editable 安装：

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  -e ./jittor \
  -e ./tensorcircuit-ng \
  -e './jittor-tensorcircuit[dev,gpu]'
```

当前临时基线固定为 [`514flowey/jittor`](https://github.com/514flowey/jittor)
的 `xiazhuo/scalar-array-jit-key@063531e5`（已同步 `master@c8cc3c26`）。该基线包含 TensorCircuit 所需的 complex scalar
promotion、0-D indexing、矩形 QR/RQ backward、complex solve backward、
原生 vmap、稳定 lexsort 和 DLPack 协议增强，以及参数化门所需的 cast/astype
batching、多目标求导所需的 scalar ArrayOp JIT key 修复，以及 lazy tensor-index
生命周期、部分 linalg 高阶 AD、独立设备 Generator 和非连续 DLPack 导入增强。
源码包版本为 `1.3.11.2`，但版本号不能区分 PR 中的 cast 规则；安装后应核对
本地 Jittor 仓库提交。不要让 `pip` 从 PyPI 替换本地 Jittor 或
TensorCircuit-NG。

CPU 和 GPU 使用独立的 Jittor 编译缓存。必须在当前 Python 进程第一次
`import jittor` 之前选择 profile，并且切换 profile 后启动新进程。CPU/GPU
不同 profile 的整个 JIT 编译阶段也应串行：编译子进程仍会读写共享的
`~/.cache/jittor/config.json`，当前非原子更新可能引发 JSONDecodeError。
仅串行首次 import 不足以避免该竞争。

```bash
cd jittor-tensorcircuit

# CPU 开发
source scripts/activate_cpu.sh

# 正式 GPU 开发基线；GPU extra 提供 numpy_code 所需的 CuPy
# 首次使用先安装约 5.6 GB 的 CUDA 12.2 + cuDNN 8
source scripts/activate_gpu_jtcuda.sh
python -m jittor_utils.install_cuda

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
CPU 四类工作流均已有回归。新核心的 CUDA MPSCircuit 生命周期修复已通过
2、3、5 比特的重复 lazy 构图、measure/sample、实现概率和设备驻留验收，
已撤掉该路径的 skip；这解除原来的直接 beta 阻塞，不代表任意模型或完整
complex128 profile 都已验收。最新回归范围见开发规划。

`grad/value_and_grad` 按参数位置隔离重复 Var 和 pytree 叶子，要求目标输出为
实标量；`vvag` 同样要求每个样本返回实标量。float64/complex128 的多目标梯度
依赖 scalar ArrayOp JIT key 的核心修复，以避免跨 dtype 内核缓存冲突，见
[开发记录](docs/development-plan.md#34-多目标梯度核心修复记录)。
独立随机状态默认仍使用 NumPy Generator；原生设备 Generator 和 native
vmap/VVAG 以显式可选入口提供，见下方说明。

Python 数值创建及 sum/mean 的 dtype、标量和空维度语义已补充差分；std 使用
设备内 FP64 缩放和中心化，改善 float32/complex64 极端幅值的稳定性。
optimizer 更新要求参数 Var 身份和顺序稳定，支持 SGD/Adam 常用配置的多步训练及
factory 恢复原生状态；非零 SGD dampening 已确认存在核心更新规则差异，
复数参数和跨设备 checkpoint 尚未验证。详情见
[开发记录](docs/development-plan.md#35-基础张量与多步训练验证记录)。

本批补充张量收缩前向与梯度差分，修复轴规范化、矩阵 rank 合同和 CUDA 空收缩；
高维 lexsort 已改为设备内排序，cumsum 继续使用可微扫描 fallback，以绕过
尚未修复的 CUDA float64 多行 kernel 错误；原生 CPU cumsum 二阶求导已有修复。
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
和共享参数梯度合同；不支持的算子直接报错，不会失败后重新执行 loop。
stateful random 在 native vmap 内提前拒绝；嵌套 transform 直接返回外层 BatchedVar
的已知错误路径也明确拒绝。核心的标量左侧加、减、乘、除分派仍会报错；
例如乘法应显式使用等价的 `BatchedVar * 3`。普通共享参数仍可使用，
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

已确认核心 CUDA float64 流恢复非零状态后，大批量序列不能正确重放；
categorical 内部也使用 float64 随机流。原生 CUDA 工厂会给出 RuntimeWarning，
需要可靠 checkpoint 保存/恢复时应继续使用默认 NumPy 模式。
重新设置 seed 的重放与状态快照恢复是两个不同合同，不能相互替代。

DLPack 非连续导入提供同设备连续拷贝，不是零拷贝 view。CuPy 13.6.0 的
原始负 stride 导出有元数据错误，插件不会猜测修正；零元素 CUDA 外部张量
使用空指针时，Jittor 的同步路径仍报错。这两项保留显式预期失败回归。

## 开发规划

完整后端的环境审计、能力差距和分阶段路线见 [开发规划](docs/development-plan.md)。需要反馈给 Jittor 核心维护者的正确性与性能缺口见 [Jittor 核心能力清单](docs/jittor-core-gaps.md)。
