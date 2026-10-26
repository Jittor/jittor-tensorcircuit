# jittor-tensorcircuit

TensorCircuit-NG 的 Jittor 后端插件。

## Jittor 版本

插件固定使用上游 [`Jittor/jittor`](https://github.com/Jittor/jittor) 的
`2.0-refactor` 分支提交
[`659e6a47`](https://github.com/Jittor/jittor/commit/659e6a47f42466ba407f2d453c0d1224ba5ca0c6)
（2026-10-13），其包版本为 `2.0.0`，`pyproject.toml` 相应声明 `jittor==2.0.0`。
不跟随分支头；升级基线需要重新执行完整验证，并在
[开发记录](docs/development-plan.md) 中记录。

`2.0.0` 尚未发布到 PyPI，必须先从这个提交安装核心。PyPI 上的
`jittor==1.3.11.0` 不能使用：它缺少插件需要的 `jittor.autograd` 等接口，导入
插件时直接失败。

## 开发环境

在三个仓库的共同父目录下检出固定提交、创建 uv 环境，并全部使用本地 editable 安装：

```bash
git clone https://github.com/Jittor/jittor.git
git -C jittor checkout 659e6a47f42466ba407f2d453c0d1224ba5ca0c6

uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  --config-setting editable_mode=compat -e ./jittor
uv pip install --python .venv/bin/python \
  -e ./tensorcircuit-ng \
  -e './jittor-tensorcircuit[dev,gpu]'
```

安装后用 `pip list` 核对 `jittor 2.0.0` 指向本地 `./jittor`，同时核对本地检出
的提交。核心采用 `editable_mode=compat`，避免与可选的 compat 包并存时产生空
namespace 遮蔽。不要让 `pip` 从 PyPI 替换本地 Jittor 或 TensorCircuit-NG，也不要
在主环境安装独立 PyTorch。

Jittor 2.0 的构建配置使用 `JT_BUILD_*` 环境变量（如 `JT_BUILD_NVCC_PATH`、
`JT_BUILD_CONV_OPT`），运行时开关使用 `JT_*`（如 `JT_LOG_SILENT`）。旧的无前缀名
`nvcc_path`、`conv_opt`、`log_silent` 仍然有效，但会触发 `DeprecationWarning`。
下面的 profile 脚本只设置带前缀的名字。

CPU 默认 `use_mkl` 配置下，如果机器没有 cmake、也没有现成的 oneDNN，Jittor 会
警告一次并改用通用 CPU kernel，结果不受影响。

CPU 和 GPU 使用独立的 Jittor 编译缓存。必须在当前 Python 进程第一次
`import jittor` 之前选择 profile，并且切换 profile 后启动新进程。CPU/GPU
首次 JIT 编译按核心仓库要求串行执行。缓存默认位于同级
`jittor-lab/_state/tensorcircuit-refactor-2.0/`，可通过 `JTTC_CACHE_BASE`
覆盖。完整 GPU profile 同时设置 `CUDA_PATH` 并将所选 toolkit 的 `lib64` 放在
动态库搜索路径前部，确保 Jittor 与 CuPy 的 cuBLAS/cuSOLVER 来自同一版本。
仅指定 `JT_BUILD_NVCC_PATH` 不能避免系统 CUDA 动态库混入。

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

没有 uv 时，也可以用同一个锁文件建一个 conda 环境（默认名为
`torch_tensorcircuit`，TensorCircuit-NG 源码默认取同级的 `../tensorcircuit-ng`），
然后用 `JTTC_TORCH_PYTHON` 指定参考解释器：

```bash
scripts/setup_torch_conda.sh
export JTTC_TORCH_PYTHON="$(conda run -n torch_tensorcircuit python -c 'import sys; print(sys.executable)')"
source scripts/activate_cpu.sh
python -m pytest -q -m reference --jittor-device=cpu
```

这个环境只装 CPU 版 PyTorch，不含 Jittor、插件、CuPy 或 CUDA 库。不要把它
与 Jittor 环境同时激活，也不要在其中安装 Jittor。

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

2026-10-13 在 Jittor 2.0.0（`659e6a47`）上重跑插件测试（详见
[开发记录 §3.16](docs/development-plan.md#316-切换到上游-jittor-200659e6a47)）。
结果如下：

- 插件测试（未配置 PyTorch 参考环境时，差分用例会被跳过）：CPU 534 通过，CUDA
  537 通过。唯一的失败是能力矩阵检查，它需要同级 TensorCircuit-NG 源码。CUDA 上
  有 2 个 strict xfail：CuPy 负 stride 导出，以及核心 fused SGD 的状态恢复缺陷
  （见下）。
- PyTorch 差分（2026-10-15，conda 环境 `torch_tensorcircuit`，参考端使用本地
  TensorCircuit-NG 1.10.0 源码）：`-m reference` 在 CPU 上 169 个全部通过。
- `PauliStringSum2COO`/`PauliStringSum2Dense`、`heisenberg_hamiltonian(sparse=True)`
  和稀疏期望值（含梯度）在 CPU/CUDA 上可用，结果与独立的 Kronecker 积参考一致。

下面几项是 2026-10-10 在 Jittor `34441610` 上的结果（详见
[开发记录 §3.15](docs/development-plan.md#315-插件对齐修复与-34441610-复验)），
尚未在新基线上重做：
- Circuit、DMCircuit、MPSCircuit、U1Circuit 的 state、expectation、一阶梯度、
  `measure`/`sample` 在 CPU/CUDA 上可用；稠密线路已验证到 20 比特（Jittor 张量
  上限为 32 维）。
- TensorCircuit 官方测试中使用 `tfb`/`jaxb`/`torchb` 的用例映射到同一后端后，PyTorch 通过而
  Jittor 未通过的只剩 12 个，且都不是功能差距（缺 torch 的环境跳过 6、测试本身无 jittor
  分支 3、分组运行时首次 import 重启 3，重跑通过）；10-09 时为 68 个。

**2026-10-19**：下面“核心”一项中的正确性问题，都已在本地 `514flowey/jittor` 的
`refactor-2.0@1a2366b4a` 中修复（尚未进入上游），包括 fused SGD 状态恢复、
`jt.Function` 二阶导、整数除以零、SGD 对缺席参数的处理，以及新查明的
`Var.clone()` 共享存储问题。在该版本上，插件测试 CPU 535 / CUDA 537 全部通过。
使用上游 `659e6a47` 时，以下说明仍然适用。

仍未对齐的主要问题（完整清单、优先级与独立复现见
[core-gaps](docs/jittor-core-gaps.md)）：

- **核心**：CUDA 上默认的 fused SGD 从 `load_state_dict` 恢复状态后会静默算错，
  并连带改坏源 optimizer；在 CUDA 上恢复 SGD 状态时请传 `fused=False`（CPU 与
  Adam 不受影响）。自定义 `jt.Function` 的二阶导数为 0（因此秩亏 QR 的正则化反向
  只有一阶导）；整数除以零在 CPU 上使进程退出、在 CUDA 上返回垃圾值（插件已
  提前检查并抛出与 PyTorch 相同的 `RuntimeError`）；复数 `pow` 没有 kernel
  （插件 `power` 与 Pauli 串哈密顿量构造已绕开，但直接对复数 Var 使用 `**`、或
  直接调用 `tc.quantum.PauliString2COO` 仍会报错）；张量没有持久的逻辑设备；
  sparse 仅支持二维；无函数级 compile（`jit` 总是 eager，`jit_compile=True` 被忽略）。
- **插件**：默认 `vmap`/`vvag` 是 Python 循环，耗时和内存随批量线性增长，大批量
  蒙特卡洛（如 10 万条噪声轨迹）不可用，需要时使用 `native=True`。

`grad/value_and_grad` 按参数位置隔离重复 Var 和 pytree 叶子，要求目标输出为
实标量；`vvag` 同样要求每个样本返回实标量。optimizer 更新要求参数 Var 身份和
顺序稳定；SGD/Adam 常用配置可多步训练并恢复原生状态（CUDA 上的 SGD 恢复需要
`fused=False`，见上）。

### CPU 线程数

Jittor 的 CPU kernel 在张量达到约 2^15 个元素后改用 OpenMP 并行，默认线程数等于
核心数。在已有负载的共享机器上，这会让每次大一点的运算多出约 0.5 s：在一台
128 核、load average 约 150 的机器上，16 比特能量求值要 10 s，而
`OMP_NUM_THREADS=8` 时只要 0.09 s，与 NumPy 后端持平。插件不修改进程级的线程
设置；在共享或高负载机器上，请在启动 Python 前设置 `OMP_NUM_THREADS`：

```bash
export OMP_NUM_THREADS=8
```

## 性能对比

2026-10-15 在 Slurm 计算节点上，用 TensorCircuit 官方的 `benchmarks/scripts_v2` 对比了 Jittor 与 PyTorch 两个后端的 eager 性能（16 核 CPU、单卡 RTX 4090；两边都使用 TensorCircuit-NG 1.10 源码）。完整方法、数据和根因见 [性能对比报告](docs/performance-comparison.md)。概括如下（比值为 Jittor ÷ PyTorch 的稳态时间）：

- **GPU，1D 线路和带噪声的 DMCircuit**：Jittor 更快。期望值约为 0.8 倍，带梯度约为 0.5 倍。
- **GPU，2D 格点 n = 20 和 MPS**：Jittor 慢 2–30 倍。原因是复数矩阵乘法没有走 cuBLAS。
- **CPU**：Jittor 带梯度时略快（0.75–0.8 倍），其余情况大多慢 1.4–2.3 倍；`state()` 和 2D 格点随规模严重变差（最多 80 倍）。原因是 CPU 上的矩阵乘法没有 BLAS。
- **vmap**：默认实现是 Python 循环，慢 8–280 倍。
- **只有 Jittor 能完成的场景**：MPSCircuit 求梯度（PyTorch 的复数 SVD 反向报错），以及 GPU 上的 `sample`（PyTorch 后端的随机数生成器在 CPU 上）。

2026-10-16 在本地 Jittor `refactor-2.0@7512faf8b`（包含复数矩阵乘法修复）上复测：2D 格点 n = 20 在 CPU 和 GPU 上都变为与 PyTorch 持平（CPU 期望值 J/P 从 80 降到 1.1，GPU 从 15 降到 0.87）；其余场景的 J/P 不变；MPS 仍慢约 2 倍。详见报告中的复测一节。

性能测试使用两个独立的 conda 环境：

```bash
# Jittor 侧：jittor 2.0.0 wheel（659e6a47）+ TC 源码 + 本插件
#   conda 环境 jittor_tensorcircuit
# PyTorch 侧：与参考环境同版本的 CUDA 构建，外加官方 CLI 需要的 py-cpuinfo
JTTC_TORCH_CONDA_ENV=torch_tensorcircuit_perf JTTC_TORCH_VARIANT=cu121 \
    JTTC_TORCH_EXTRA_PACKAGES=py-cpuinfo scripts/setup_torch_conda.sh
```

作业脚本在 `benchmarks/slurm/`，提交方式见报告中的“复现”一节。集群限制每块 GPU 最多配 120 GiB 内存；纯 CPU 作业也要申请 1 块 GPU（作业内会屏蔽 GPU）。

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
