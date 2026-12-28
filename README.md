# jittor-tensorcircuit

中文 | [English](README_en.md)

**jittor-tensorcircuit** 是 [TensorCircuit-NG](https://github.com/tensorcircuit/tensorcircuit-ng) 的 [Jittor（计图）](https://github.com/Jittor/jittor) 后端插件。

它保持了即写即跑的动态图开发体验，无需修改现有的量子线路代码，在 GPU 上显著快于 TensorCircuit 的 PyTorch 后端；需要更高吞吐时，只需一行 `K.capture_step` 即可开启整图回放与 CUDA Graph，达到与 JAX 编译模式同量级的运行速度，同时在温缓存下将首次调用编译时间控制在数秒内。

---

## 核心特性

- **线路代码零改动**：三行代码注册并切换后端，直接复用 `Circuit`、`DMCircuit`、`MPSCircuit`、`U1Circuit` 等 TensorCircuit-NG 原生接口。
- **动态图加速**：GPU eager 模式下，4–26 比特 TFIM VQE 比 PyTorch 快 **2.5–14.3×**，24 比特稀疏哈密顿量 VQE 耗时 **121.7 ms**（PyTorch 为 962.1 ms，快 **7.9×**）。
- **一行开启整图回放（CUDA Graph）与超大规模扩展**：通过 `K.capture_step` 配合默认自动 Pauli 融合，4 层 TFIM VQE 从 16 比特起全面反超 JAX `jit` 与 TF XLA（20 / 24 / 26 比特分别为 **5.81 / 10.9 / 20.0 ms**，26 比特快 **54–59×**），单卡可扩展至 **30 比特**（其余后端 28 比特 OOM）；24 比特稀疏哈密顿量单步 **41.6 ms**，比 JAX `jit`（122.1 ms）快 **2.9×**。
- **亚秒级温缓存首调与端到端训练**：温缓存下整图模式首调几乎不随线路深度增长（12 比特 32 层仅 **0.67 s**，对比 JAX `jit` 65.6 s、TF XLA 242.2 s）；18 比特 100 步 VQE 梯度下降端到端仅 **1.07 s**（JAX `jit` 为 13.30 s，快 **12.4×**）。
- **原生批处理与数值一致**：支持 `K.vvag(..., native=True)` 单图原生批处理（batch 256 下比 PyTorch `torch.vmap` 快 **1.8×**），全量 GPU 基准测试的能量、梯度与采样结果均与参考后端一致（24 比特采样最大逆 CDF 偏差仅 `3.25e-8`）。

---

## 安装

### 环境要求

- Python ≥ 3.9（推荐 Linux + Python 3.11，需具备 Git 与 C++ 编译工具链）
- [Jittor](https://github.com/Jittor/jittor) `2.0-refactor` 分支 commit [`cb4804ae17084e3c49189c0235773f64ab6b170f`](https://github.com/Jittor/jittor/commit/cb4804ae17084e3c49189c0235773f64ab6b170f)
- `tensorcircuit-ng >= 1.10, < 1.12`
- `tensornetwork-ng >= 0.5.4, < 0.6`

### 快速安装

先安装给定的 Jittor 2.0-refactor commit，再安装 `jittor-tensorcircuit`（支持从 Git 安装或替换为发布的 `.whl` 文件）：

```bash
python -m venv .venv
source .venv/bin/activate

# 1. 安装锚定的 Jittor 2.0-refactor 提交
python -m pip install "jittor @ git+https://github.com/Jittor/jittor.git@cb4804ae17084e3c49189c0235773f64ab6b170f"

# 2. 安装 jittor-tensorcircuit（从 Git 安装，或替换为本地发布的 .whl 文件）
python -m pip install "git+https://github.com/Jittor/jittor-tensorcircuit.git"
# 如需 GPU 可选依赖（CuPy）：
# python -m pip install "jittor-tensorcircuit[gpu] @ git+https://github.com/Jittor/jittor-tensorcircuit.git"
```

### 从源码安装

```bash
git clone https://github.com/Jittor/jittor-tensorcircuit.git
cd jittor-tensorcircuit
python -m venv .venv
source .venv/bin/activate

# 基础安装（使用 requirements/source.txt 中固定的依赖版本）
python -m pip install -r requirements/source.txt .

# 安装 GPU 可选依赖（CuPy）
python -m pip install -r requirements/source.txt ".[gpu]"
```

### CPU / CUDA 工具链配置

Jittor 2.0 导入时不会自动下载 CUDA 工具链。从仓库根目录可用 `source scripts/activate_cpu.sh` 配置 CPU，或设置 `JTTC_CUDA_ROOT` 后用 `source scripts/activate_gpu.sh` 配置 CUDA。脚本优先使用已激活的虚拟环境，也支持仓库内的 `.venv`。

也可手动配置环境变量：

- **CPU 模式**：清空 `JT_BUILD_NVCC_PATH`，并在代码中保持 `jt.flags.use_cuda = 0`。
  ```bash
  export JT_BUILD_NVCC_PATH=""
  unset nvcc_path
  ```
- **CUDA 模式**：准备本地 CUDA 12.x / cuDNN 工具链（评测使用 CUDA 12.2 + cuDNN 8），确保 Jittor 与可选的 CuPy 指向同一套工具链，并在代码中设置 `jt.flags.use_cuda = 1`（或启动时设置环境变量 `use_cuda=1`）：
  ```bash
  export JTTC_CUDA_ROOT=/path/to/cuda12.2_cudnn8_linux
  export JT_BUILD_NVCC_PATH="$JTTC_CUDA_ROOT/bin/nvcc"
  export CUDA_PATH="$JTTC_CUDA_ROOT"
  export LD_LIBRARY_PATH="$JTTC_CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  unset nvcc_path
  ```

### Ascend 910B（ACL）

使用支持 ACL 的 Jittor 和 CANN（兼容 8.0.RC3）。在仓库根目录运行 `npu-smi info`，将 `ASCEND_RT_VISIBLE_DEVICES` 设为空闲 NPU 的逻辑编号。

```bash
source scripts/activate_ascend.sh
bash scripts/ascend_regression.sh
```

在 Python 中，创建张量前设置 `jt.flags.use_acl = 1`。回归脚本依次运行冒烟测试和 `python -m pytest -q --jittor-device=acl tests/`。若 CANN 缺少 `aclmdlRI` 图捕获接口，`capture_step(..., record=True)` 会回退到整图回放。完整的适配方案、模块改动清单与验证结果见 [昇腾 910B 适配说明](docs/ascend_910b.md)。

---

## 快速上手

### 1. 三行切换后端与 VQE 自动微分

```python
import numpy as np
import jittor as jt
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jt.flags.use_cuda = 0  # 配置好 CUDA 后可设为 1
jtc.enable()
K = tc.set_backend("jittor")


def energy(params):
    c = tc.Circuit(4)
    for i in range(4):
        c.rx(i, theta=params[0, i])
    for i in range(3):
        c.cnot(i, i + 1)
    for i in range(4):
        c.rz(i, theta=params[1, i])
    return K.real(sum(c.expectation((tc.gates.z(), [i])) for i in range(4)))


vag = K.value_and_grad(energy)
params = K.convert_to_tensor(np.array([[0.2, -0.4, 0.1, 0.3], [0.1, 0.3, -0.2, 0.4]], dtype=np.float32))
value, grad = vag(params)

print("energy:", K.numpy(value))
print("grad:\n", K.numpy(grad))
```

运行 [eager 示例](examples/vqe_eager.py) 可核对两比特线路的能量和梯度。

### 2. 开启整图回放与 CUDA Graph

对结构确定、在内部完成自动微分的训练步，使用 `K.capture_step` 录制并回放计算图（CUDA 环境下默认启用 CUDA Graph）：

```python
fast_vag = K.capture_step(vag, record=bool(jt.flags.use_cuda))

for _ in range(100):
    value, grad = fast_vag(params)
    params = params - 0.05 * grad
```

运行 [整图回放示例](examples/vqe_capture_step.py) 可查看每步能量和回放次数。

### 3. 原生批量梯度（`vvag`）

处理批量参数或输入数据时，`K.vvag` 默认使用 Jittor 单图原生批处理（`native=True`）：

```python
batched_vag = K.vvag(energy)
batch_params = K.convert_to_tensor(np.random.randn(64, 2, 4).astype(np.float32))
values, grads = batched_vag(batch_params)
```

运行 [原生批量梯度示例](examples/vqe_vvag_native.py) 可查看一整批能量和梯度。

---

## GPU 性能

以下为单卡 **NVIDIA RTX 6000D（85.6 GB）**、`complex64` 下运行相同 TensorCircuit-NG 1.10.0 代码的代表性性能对比图；完整的测试环境、线路定义、评测口径与分场景数据表见 [GPU 性能测试详情](docs/benchmark.md)。

![VQE 能量与梯度耗时随比特数变化](docs/figures/fig1_vqe_vag_scaling.png)
*图 1：4 层 TFIM VQE 单次能量+梯度耗时随比特数变化（左：eager 模式，右：整图/编译模式；Jittor 单卡可扩展至 30 比特，其余后端 28 比特 OOM）。*

![稀疏哈密顿量 VQE 能量与梯度耗时](docs/figures/fig_sparse_vag.png)
*图 2：4 层 TFIM 稀疏哈密顿量 VQE 单次能量+梯度耗时（24 比特整图模式仅 41.6 ms，比 JAX jit 快 2.9×）。*

![首次调用耗时随线路深度变化](docs/figures/fig6_first_call_depth.png)
*图 3：温缓存下 12 比特 TFIM VQE 首次调用耗时随线路深度（1–32 层）变化，Jittor 整图首调保持在 0.16–0.67 s。*

![100 步梯度下降端到端耗时](docs/figures/fig8_time_to_solution.png)
*图 4：温缓存下 12 与 18 比特 4 层 TFIM VQE 100 步梯度下降端到端总耗时（含首步），Jittor 整图模式分别仅需 0.78 s 与 1.07 s。*

---

## 功能支持概览

| 类别 | 支持状态 |
| --- | --- |
| 线路类 | `Circuit`、`DMCircuit`（噪声/信道）、`MPSCircuit`（含 SVD 截断）、`U1Circuit`，完全沿用 TC 原生类 |
| 计算设备 | CPU 与 NVIDIA CUDA，支持真实设备驻留与迁移检查 |
| 数值精度 | `complex64` 为主要支持精度；`complex128` 部分可用、尚未全面验证 |
| 自动微分 | 一阶梯度、多参数与 pytree、`value_and_grad`、`vjp` / `jvp`；部分高阶导数（HVP）已验证 |
| 批处理 | `K.vmap` / `K.vvag` 默认使用单图原生批处理（`native=True`），传入 `native=False` 可切换到支持 pytree 的 Python 循环 |
| 整图执行 | `K.capture_step`：确定性训练步整步回放，CUDA 上默认录制 CUDA Graph |
| 测量与采样 | 期望值、Pauli 串、稀疏哈密顿量（COO / CSR）、状态采样、MPS 测量与采样 |
| 优化器与随机数 | 适配 SGD / Adam，支持可复现随机状态（NumPy 生成器与可选原生设备 RNG） |

---

## 使用建议与已知限制

| 使用场景 | 建议与说明 |
| --- | --- |
| 日常 VQE / QML 研究与短任务迭代 | 直接使用 eager 模式；需要更高吞吐时对训练步套一层 `K.capture_step` |
| 批量参数 / 批量数据 | 使用 `K.vvag(f)`。若 Python 分支依赖样本值、辅助输出含非张量、需要逐样本副作用或外部回调不支持批处理，传入 `native=False` |
| 大规模仿真（26–30 比特） | 85.6 GB 单卡上仅前向与能量+梯度均可稳定扩展至 **30 比特**（`capture+graph` 能量+梯度仅占 24.1 GiB 分配器峰值；其余后端能量+梯度在 28 比特均 OOM） |
| Pauli 算子 | [自动融合](docs/usage.md#融合测量)同一态上的 `expectation_ps` 求和和 `K.stack`，支持对线路参数和标量系数联合求导。显式接口还支持批量系数。见[固定实系数路径的 24、26 比特实测](docs/benchmark.md#54-保留计算图的融合测量) |
| 仅需一阶求导 | 也可用 `K.value_and_grad(f, memory_efficient=True)` 释放计算图，见[显存实测](docs/benchmark.md#53-一阶求导显存实测) |
| 同一点求多个 Hessian 向量积 | `value, grad, hvp = K.linearize_grad(f, params)`，用 `hvp(v)` 复用一阶梯度图 |
| `MPSCircuit` | `K.capture_step` 默认使用 `regularize_qr=True`，仅支持 QR/RQ 的一阶求导。对满秩 QR/RQ 求高阶导时传入 `regularize_qr=False`。固定 SVD 截断配合 `record=False`，未截断的小键维线路可尝试 CUDA Graph |
| 独立 TFIM 样本 | [预热与分卡脚本](scripts/tfim_sweep.py)支持双精度，每个进程独立回放。多张物理 GPU 尚待验证 |
| 新机器首次运行（冷缓存） | 首次运行新线路结构需编译 CUDA kernel（典型 TFIM/稀疏 VQE 约 27–31 s，已快于 20 比特 10 层下的 JAX `jit`），产物持久缓存在本地，后续新进程首调仅约 0.2–0.7 s |

---

## 文档与示例

- **详细使用指南**：[`docs/usage.md`](docs/usage.md)
- **GPU 性能测试详情**：[`docs/benchmark.md`](docs/benchmark.md)
- **可运行示例**：[`examples/`](examples/)

完成安装后，可在 CPU 上直接运行示例脚本：

```bash
source scripts/activate_cpu.sh
python examples/vqe_eager.py
python examples/vqe_capture_step.py
python examples/vqe_vvag_native.py
```

## 许可证

本项目基于 [Apache-2.0](LICENSE) 许可证开源。
