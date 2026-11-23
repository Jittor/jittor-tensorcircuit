# jittor-tensorcircuit

中文 | [English](README_en.md)

**jittor-tensorcircuit** 是 [TensorCircuit-NG](https://github.com/tensorcircuit/tensorcircuit-ng) 的 [Jittor（计图）](https://github.com/Jittor/jittor) 后端插件。

它保持了即写即跑的动态图开发体验，无需修改现有的量子线路代码，在 GPU 上显著快于 TensorCircuit 的 PyTorch 后端；需要更高吞吐时，只需一行 `K.capture_step` 即可开启整图回放与 CUDA Graph，达到与 JAX 编译模式同量级的运行速度，同时将首次调用编译时间控制在数秒内。

---

## 核心特性

- **零代码迁移**：三行代码注册并切换后端，直接复用 `Circuit`、`DMCircuit`、`MPSCircuit`、`U1Circuit` 等 TensorCircuit-NG 原生接口。
- **动态图加速**：GPU eager 模式下，4–20 比特 TFIM VQE 比 PyTorch 快 **1.6–2.1×**，24 比特稀疏哈密顿量 VQE 耗时 **0.136 s**（PyTorch 为 0.624 s）。
- **一行开启整图回放（CUDA Graph）**：通过 `K.capture_step` 消除 Python 构图开销，20 比特 10 层 VQE 单步耗时 **14.3 ms**（与 JAX `jit` 的 11.5 ms 同量级）；24 比特稀疏哈密顿量单步 **47.3 ms**，为 JAX `jit` 的 **2.7×**。
- **极速首调与端到端训练**：整图模式首调几乎不随线路深度增长（12 比特 32 层仅 **2.9 s**，对比 JAX `jit` 74 s、TF XLA 226 s）；18 比特 100 步 VQE 梯度下降端到端耗时 **4.7 s**，在所测后端中最快。
- **完整合同与数值对齐**：覆盖 TensorCircuit / TensorNetwork 后端合同 186 个方法中的 148 个具体实现与 30 个通用回退（与 PyTorch 后端仅差 1 项）；约 600 个 GPU 基准点的能量、梯度与采样结果均与参考后端逐元素一致。

---

## 安装

### 环境要求

- Python ≥ 3.9（推荐 Linux + Python 3.11，需具备 Git 与 C++ 编译工具链）
- `jittor == 2.0.2`
- `tensorcircuit-ng >= 1.10, < 1.11`
- `tensornetwork-ng >= 0.5.4, < 0.6`

> [!NOTE]
> `jittor==2.0.2` 尚未发布到 PyPI。[`requirements/source.txt`](requirements/source.txt) 固定了 CI 使用的 Jittor 和 TensorCircuit-NG 提交。从单个仓库克隆即可安装和运行开发测试。

### 从源码安装

```bash
git clone https://github.com/Jittor/jittor-tensorcircuit.git
cd jittor-tensorcircuit
python -m venv .venv
source .venv/bin/activate

# 基础安装
python -m pip install -r requirements/source.txt .

# 安装 GPU 可选依赖（CuPy）
python -m pip install -r requirements/source.txt ".[gpu]"

# 开发与测试环境（可编辑安装）
python -m pip install -r requirements/source.txt -e ".[dev]"
```

### CPU / CUDA 工具链配置

Jittor 2.0 导入时不会自动下载 CUDA 工具链。从仓库根目录可用 `source scripts/activate_cpu.sh` 配置 CPU，或设置 `JTTC_CUDA_ROOT` 后用 `source scripts/activate_gpu_jtcuda.sh` 配置 CUDA。脚本优先使用已激活的虚拟环境，也支持仓库内的 `.venv`。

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

处理批量参数或批量输入数据时，传入 `native=True` 可启用 Jittor 单图原生批处理，吞吐量几乎不随 batch 线性退化：

```python
batched_vag = K.vvag(energy, native=True)
batch_params = K.convert_to_tensor(np.random.randn(64, 2, 4).astype(np.float32))
values, grads = batched_vag(batch_params)
```

运行 [原生批量梯度示例](examples/vqe_vvag_native.py) 可查看一整批能量和梯度。

---

## GPU 性能

以下结果在 **NVIDIA L20Z 80 GB** 单卡、`complex64`（所有后端均关闭 TF32）下测得。同一份 TensorCircuit-NG 1.10.0 代码分别运行在 Jittor 2.0.2（CUDA 12.2）、PyTorch 2.14.1+cu126、JAX 0.10.2 和 TensorFlow 2.21.0 上，每点独立进程、同步全部输出后报告稳态中位数（p50），全部结果均通过逐元素数值正确性门禁。

### 核心结果总览

| 场景 | Jittor | 对照后端 | 结论 |
| --- | --- | --- | --- |
| VQE 能量+梯度，20 比特（eager） | **0.158 s** | PyTorch eager 0.258 s | 快 1.6×；4–20 比特快 1.6–2.1× |
| 稀疏哈密顿量 VQE，24 比特（eager） | **0.136 s** | PyTorch eager 0.624 s | 快 4.6×；8–24 比特快 1.9–4.6× |
| 稀疏哈密顿量 VQE，24 比特（整图） | **0.0473 s** | JAX jit 0.127 s；TF 图模式 0.0587 s | 所测后端中最快，为 JAX jit 的 2.7× |
| 批量梯度 `vvag`，batch 256（eager native） | **0.081 s** | PyTorch `torch.vmap` 0.132 s | 快 1.6×，耗时几乎不随 batch 增长 |
| 上游 benchmark 同设置（20 比特 10 层） | **0.168 s / 0.0143 s**（eager / capture+graph） | PyTorch 0.401 s；JAX jit 0.0115 s | eager 快 2.4×；整图回放与 JAX 同量级 |
| 100 步梯度下降端到端，18 比特（含首调） | **4.7 s**（capture+graph） | JAX jit 13.0 s；PyTorch 25.9 s；TF XLA 74.8 s | 所测后端中最快 |
| 首次调用（整图模式），12 比特 32 层 | **2.9 s** | JAX jit 74 s；TF XLA 226 s | 首调不随线路深度增长 |
| 仅前向最大规模（80 GB 单卡） | **28 比特** | PyTorch / JAX 26 比特 | 单卡多支持 2 个比特 |

### 性能曲线

![VQE 能量与梯度耗时随比特数变化](docs/performance/figures/fig1_vqe_vag_scaling.png)
*图 1：4 层 TFIM VQE 单次能量+梯度耗时（p50）随比特数变化，左为默认 eager 模式，右为整图/编译模式（PyTorch 的 `torch.compile` 在此回退到 eager 故未列入右图）。*

![100 步梯度下降端到端耗时](docs/performance/figures/fig8_time_to_solution.png)
*图 2：12 与 18 比特 4 层 TFIM VQE 100 步梯度下降端到端总耗时，灰色段为首步（含构图/编译），彩色段为其余 99 步。*

完整评测方法见 [GPU 性能报告](docs/performance.md)。全部图表和汇总 CSV 可在 [Git 仓库的性能数据目录](https://github.com/Jittor/jittor-tensorcircuit/tree/main/docs/performance) 查看。

---

## 功能支持概览

| 类别 | 支持状态 |
| --- | --- |
| 线路类 | `Circuit`、`DMCircuit`（噪声/信道）、`MPSCircuit`（含 SVD 截断）、`U1Circuit`，完全沿用 TC 原生类 |
| 计算设备 | CPU 与 NVIDIA CUDA，支持真实设备驻留与迁移检查 |
| 数值精度 | `complex64` 为主要验收精度（CPU / CUDA 回归全部通过）；`complex128` 部分可用、尚未系统验证 |
| 自动微分 | 一阶梯度、多参数与 pytree、`value_and_grad`、`vjp` / `jvp`；部分高阶导数（HVP）已验证 |
| 批处理 | `K.vmap` / `K.vvag`：默认逐样本循环（语义完整），`native=True` 为单图原生批处理 |
| 整图执行 | `K.capture_step`：确定性训练步整步回放，CUDA 上默认录制 CUDA Graph |
| 测量与采样 | 期望值、Pauli 串、稀疏哈密顿量（COO / CSR）、状态采样、MPS 测量与采样 |
| 优化器与随机数 | 适配 SGD / Adam，支持可复现随机状态（NumPy 生成器与可选原生设备 RNG） |
| 后端合同覆盖 | 186 个接口方法：148 个 Jittor 具体实现、30 个通用回退、8 个未实现（详见 [后端能力矩阵](docs/backend-capabilities.md)） |

---

## 使用建议与已知限制

| 使用场景 | 建议与说明 |
| --- | --- |
| 日常 VQE / QML 研究与短任务迭代 | 直接使用 eager 模式；需要更高吞吐时对训练步套一层 `K.capture_step` |
| 批量参数 / 批量数据 | 推荐使用 `K.vvag(f, native=True)`；默认循环模式在 batch ≥ 64 时开销显著增大 |
| 大规模仅前向推理（26–28 比特） | Jittor 前向显存占用最低，单卡 80 GB 可运行至 28 比特 |
| 大规模求导（≥ 26 比特） | 当前求导显存偏高（单卡 80 GB 最高 24 比特），大规模求导建议暂用 JAX 或 PyTorch 后端 |
| `MPSCircuit` | 当前性能与长尾稳定性落后于编译后端，建议暂用 JAX 或 TensorFlow 后端 |
| `DMCircuit` GPU 求导与整图回放 | 依赖张量网络边顺序确定化补丁 [`docs/performance/tensornetwork-ng-fixes.patch`](docs/performance/tensornetwork-ng-fixes.patch)（待合入上游） |
| 新机器首次运行（冷缓存） | 首次运行新线路结构需编译 CUDA kernel（约 1–1.5 分钟），产物持久缓存在本地，后续运行首调约 2–3 秒 |

---

## 文档与开发

- **详细使用指南**：[`docs/usage.md`](docs/usage.md)
- **性能评测报告**：[`docs/performance.md`](docs/performance.md)
- [Jittor/PyTorch eager 对照工具](tools/performance/README.md)
- **后端能力矩阵**：[`docs/backend-capabilities.md`](docs/backend-capabilities.md)（机器可读版本：[`docs/backend-capabilities.json`](docs/backend-capabilities.json)）
- **可运行示例**：[`examples/`](examples/)

完成开发安装后，可在 CPU 上运行测试和示例。

```bash
source scripts/activate_cpu.sh
python -m pytest -q --jittor-device=cpu
python examples/vqe_eager.py
python examples/vqe_capture_step.py
python examples/vqe_vvag_native.py
```

可选的 PyTorch 差分测试使用单独的 [CPU 参考环境](tools/torch-reference/README.md)。

## 许可证

本项目基于 [Apache-2.0](LICENSE) 许可证开源。
