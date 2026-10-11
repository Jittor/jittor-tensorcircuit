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

实验基于 [`514flowey/jittor`](https://github.com/514flowey/jittor) 的
`refactor-2.0` 分支，当前验证提交为 `6a850ea5`（2026-10-09）。每批验证前同步该
远端分支并记录实际 SHA。该分支源码声明的包版本仍为 `1.3.11.0`，分支名称不等于
包版本，必须同时核对本地提交和 editable 安装来源。核心采用
`editable_mode=compat`，避免与可选的 compat 包并存时产生空 namespace 遮蔽；
不要让 `pip` 从 PyPI 替换本地 Jittor 或 TensorCircuit-NG，也不要在主环境安装
独立 PyTorch。

CPU 默认 `use_mkl` 配置下，如果机器没有 cmake、也没有现成的 oneDNN，Jittor 会
警告一次并改用通用 CPU kernel，结果不受影响。

CPU 和 GPU 使用独立的 Jittor 编译缓存。必须在当前 Python 进程第一次
`import jittor` 之前选择 profile，并且切换 profile 后启动新进程。CPU/GPU
首次 JIT 编译按核心仓库要求串行执行。缓存默认位于同级
`jittor-lab/_state/tensorcircuit-refactor-2.0/`，可通过 `JTTC_CACHE_BASE`
覆盖。完整 GPU profile 同时设置 `CUDA_PATH` 并将所选 toolkit 的 `lib64` 放在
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

PyTorch 差分使用独立的 CPU-only uv lock 和进程，不能把 PyTorch 安装到
Jittor 主环境：

```bash
scripts/setup_torch_reference.sh
source scripts/activate_cpu.sh
python -m pytest -q -m reference --jittor-device=cpu
```

参考环境固定为 Python 3.11.13、PyTorch 2.5.1 CPU、NumPy 1.26.4、
SciPy 1.17.1 和 TensorNetwork-NG 0.5.1；TensorCircuit-NG 使用本地 editable
源码（PyPI 版 1.8.0 的 `PyTorchBackend.softmax` 有缺陷，参考端会报错）。差分
通过 JSON 请求和禁用 pickle 的 NPZ 交换数据，Jittor 与 PyTorch 不会进入同一
解释器。

能力矩阵由两层抽象接口、PyTorchBackend 和 JittorBackend 的源码生成，需要同级
`../tensorcircuit-ng` 源码：

```bash
python tools/backend_capabilities.py generate
python tools/backend_capabilities.py check
```

机器可读结果见 [backend-capabilities.json](docs/backend-capabilities.json)，
便于阅读的表格见 [backend-capabilities.md](docs/backend-capabilities.md)。语义判断
集中在 `backend-capabilities.overrides.toml`，不能仅因存在同名实现就标记为通过。

## 当前状态

2026-10-10 在 Jittor `34441610` 上的结果（详见
[开发记录 §3.15](docs/development-plan.md#315-插件对齐修复与-34441610-复验)）：

- 插件测试：CPU 686 通过、CUDA 688 通过，剩余失败均为环境问题，不再有指向
  Jittor 数值缺陷的 xfail。
- Circuit、DMCircuit、MPSCircuit、U1Circuit 的 state、expectation、一阶梯度、
  `measure`/`sample` 在 CPU/CUDA 上可用；稠密线路已验证到 20 比特（Jittor 张量
  上限为 32 维）。
- TensorCircuit 官方测试中使用 `tfb`/`jaxb`/`torchb` 的用例映射到同一后端后，PyTorch 通过而
  Jittor 未通过的只剩 12 个，且都不是功能差距（缺 torch 的环境跳过 6、测试本身无 jittor
  分支 3、分组运行时首次 import 重启 3，重跑通过）；10-09 时为 68 个。

仍未对齐的主要问题（完整清单、优先级与独立复现见
[core-gaps](docs/jittor-core-gaps.md)）：

- **核心**：自定义 `jt.Function` 的二阶导数静默为 0（因此秩亏 QR 的正则化反向
  只有一阶导）；整数除以零在 CPU 上使进程退出、在 CUDA 上返回垃圾值（插件已
  提前检查并抛出与 PyTorch 相同的 `RuntimeError`）；张量没有持久的逻辑设备；
  sparse 仅支持二维；无函数级 compile。
- **插件**：默认 `vmap`/`vvag` 是 Python 循环，耗时和内存随批量线性增长，大批量
  蒙特卡洛（如 10 万条噪声轨迹）不可用；需要时使用 `native=True`。

`grad/value_and_grad` 按参数位置隔离重复 Var 和 pytree 叶子，要求目标输出为
实标量；`vvag` 同样要求每个样本返回实标量。optimizer 更新要求参数 Var 身份和
顺序稳定；SGD/Adam 常用配置可多步训练并恢复原生状态。

## 使用

```python
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jtc.enable()
K = tc.set_backend("jittor")
```

### native vmap

显式使用已有 batching rule 的确定性子集：

```python
x = K.ones((4, 3), dtype="float32")
f = lambda row: K.sum(row * row)
values = K.vmap(f, native=True)(x)
values, gradients = K.vvag(f, native=True)(x)
```

默认仍走 pytree-aware loop：它允许映射函数内调用 `.item()` 等数据相关操作，
但比 PyTorch 的 `torch.func.vmap` 慢 12–17 倍，并且整个批量保留在一张懒执行图里，
内存随批量线性增长（约每 1000 个样本 0.24 GB）。native 模式只执行一次 Python
函数，性能与 PyTorch 持平；它保留 pytree、VVAG/`grad(sum(vmap(...)))` 的跨样本
累加梯度，以及未映射共享 target 的逐样本 `vmap(grad(...))`。不支持的算子
（sparse、自定义 `numpy_code`、stateful random）直接报错，不会失败后重新执行
loop。普通 broadcast 覆盖隐式扩维、显式插轴、嵌套 batch、别名入口和梯度；
native vmap 对重复插轴编号明确报错。

### 原生设备 RNG

独立随机状态默认使用 NumPy Generator；原生设备 Generator 需要显式选择：

```python
g = K.set_random_state(17, get_only=True, native=True)
state = g.get_state()
samples = K.stateful_randu(g, (4, 3), dtype="float32")
g.set_state(state)
replayed = K.stateful_randu(g, (4, 3), dtype="float32")
```

不传 `get_only=True` 会将该生成器设置给 `implicit_*`。原生生成器绑定创建时的
CPU/CUDA 设备，状态是核心的字符串协议，只支持同设备保存/恢复，不能与 NumPy
的 `bit_generator.state` 互换。CPU 和 CUDA 上 float32/64 的 uniform、normal 及
categorical 都能从非零状态精确恢复。每个随机原语在返回前设备同步，以保证状态
按调用顺序推进；样本不传回 CPU。categorical 的权重校验会同步标量，采样和候选
索引仍在设备完成。重新设置 seed 的重放与状态快照恢复是两个不同的合同，不能
相互替代。

### DLPack

连续张量走原生零拷贝路径。非连续导入提供同设备连续拷贝，不是零拷贝 view。
非连续张量导出会被明确拒绝，需要先显式调用 `.contiguous()`。零元素 CUDA 外部
张量可以正常导入并保持设备信息。CuPy 13.6.0 的原始负 stride 导出有元数据错误，
插件不会猜测修正。

## 开发规划

完整后端的环境审计、能力差距和分阶段路线见 [开发规划](docs/development-plan.md)。需要反馈给 Jittor 核心维护者的正确性与性能缺口，以及插件侧的对齐缺陷，见 [Jittor 核心能力清单](docs/jittor-core-gaps.md)。
