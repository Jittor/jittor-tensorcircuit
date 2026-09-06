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
的 `xiazhuo/scalar-array-jit-key@aecc9eed`。该基线包含 TensorCircuit 所需的 complex scalar
promotion、0-D indexing、矩形 QR/RQ backward、complex solve backward、
原生 vmap、稳定 lexsort 和 DLPack 协议增强，以及参数化门所需的 cast/astype
batching 与多目标求导所需的 scalar ArrayOp JIT key 修复。
其包版本仍显示为 `1.3.11.1a1`，因此不能仅靠版本号确认源码；安装后应核对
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
CPU 四类工作流均通过；CUDA 的 Circuit、DMCircuit 和 U1Circuit 通过，
MPSCircuit 因 Jittor lazy tensor-index 在优化图中的输入生命周期异常而暂时跳过。
该路径会在 `GetitemOp::jit_prepare` 中触发原生崩溃，属于待核心修复的 beta
阻塞项。

`grad/value_and_grad` 按参数位置隔离重复 Var 和 pytree 叶子，要求目标输出为
实标量；`vvag` 同样要求每个样本返回实标量。float64/complex128 的多目标梯度
依赖 scalar ArrayOp JIT key 的核心修复，以避免跨 dtype 内核缓存冲突，见
[开发记录](docs/development-plan.md#34-多目标梯度核心修复记录)。
独立随机状态仍使用 NumPy Generator；状态推进与分布已验证，但不是原生设备 RNG。

Python 数值创建及 sum/mean 的 dtype、标量和空维度语义已补充差分；std 使用
设备内 FP64 缩放和中心化，改善 float32/complex64 极端幅值的稳定性。
optimizer 更新要求参数 Var 身份和顺序稳定，支持 SGD/Adam 常用配置的多步训练及
factory 恢复原生状态；非零 SGD dampening 已确认存在核心更新规则差异，
复数参数和跨设备 checkpoint 尚未验证。详情见
[开发记录](docs/development-plan.md#35-基础张量与多步训练验证记录)。

本批补充张量收缩前向与梯度差分，修复轴规范化、矩阵 rank 合同和 CUDA 空收缩；
高维 lexsort 已改为设备内排序，cumsum 使用可微扫描 fallback，避免原生 CPU
高阶求导限制和 CUDA float64 多行 kernel 错误。增强能力的现有支持与上游缺口见
[本批记录](docs/development-plan.md#36-收缩稳定归约与核心增强审计)和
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

## 开发规划

完整后端的环境审计、能力差距和分阶段路线见 [开发规划](docs/development-plan.md)。需要反馈给 Jittor 核心维护者的正确性与性能缺口见 [Jittor 核心能力清单](docs/jittor-core-gaps.md)。
