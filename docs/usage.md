# 使用指南

中文 | [English](usage_en.md)

本文面向希望在 CPU 或 NVIDIA GPU 上使用 **jittor-tensorcircuit** 构建、训练与调优量子线路的用户，涵盖环境配置、线路工作流、自动微分、原生批处理、整图回放（CUDA Graph）、优化器、随机数、设备迁移、DLPack 互操作以及常见问题排查。

> 如果想先了解快速安装与性能曲线，见 [项目 README](../README.md)；查看完整测试环境、评测口径与分场景实测数据，见 [GPU 性能测试详情](benchmark.md)。

## 目录

- [1. 环境配置与设备初始化](#1-环境配置与设备初始化)
- [2. 后端注册、数值精度与缩并器](#2-后端注册数值精度与缩并器)
- [3. 量子线路工作流](#3-量子线路工作流)
- [4. 测量与采样](#4-测量与采样)
- [5. 自动微分与高阶导数](#5-自动微分与高阶导数)
- [6. 批处理（`vmap` 与 `vvag`）](#6-批处理vmap-与-vvag)
- [7. 整图回放与 CUDA Graph（`capture_step`）](#7-整图回放与-cuda-graphcapture_step)
- [8. 优化器适配（`K.optimizer`）](#8-优化器适配koptimizer)
- [9. 随机数管理](#9-随机数管理)
- [10. 设备管理与 DLPack 互操作](#10-设备管理与-dlpack-互操作)
- [11. 性能选型与常见问题排查](#11-性能选型与常见问题排查)

---

## 1. 环境配置与设备初始化

### 1.1 安装方式

`jittor==2.0.2` 尚未发布到 PyPI，当前发布锚定 [Jittor](https://github.com/Jittor/jittor) `2.0-refactor` 分支提交 [`cb4804ae17084e3c49189c0235773f64ab6b170f`](https://github.com/Jittor/jittor/commit/cb4804ae17084e3c49189c0235773f64ab6b170f)。可直接安装或配合仓库内的 [`requirements/source.txt`](../requirements/source.txt) 从源码安装：

```bash
# 方式一：直接安装（无需先克隆，也可将第二步替换为本地发布的 .whl 文件）
python -m venv .venv
source .venv/bin/activate
python -m pip install "jittor @ git+https://github.com/Jittor/jittor.git@cb4804ae17084e3c49189c0235773f64ab6b170f"
python -m pip install "git+https://github.com/Jittor/jittor-tensorcircuit.git"
```

```bash
# 方式二：从源码克隆安装
git clone https://github.com/Jittor/jittor-tensorcircuit.git
cd jittor-tensorcircuit
python -m venv .venv
source .venv/bin/activate

# 基础安装
python -m pip install -r requirements/source.txt .

# 安装 GPU 可选依赖（CuPy，用于 CUDA DLPack 互操作等）
python -m pip install -r requirements/source.txt ".[gpu]"
```

### 1.2 CPU 与 CUDA 环境变量

Jittor 2.0 导入时不会自动下载 CUDA 工具链，请按目标设备激活环境。仓库内脚本优先复用当前已激活的虚拟环境，否则自动激活仓库根目录下的 `.venv`。

- **CPU 模式**：
  ```bash
  source scripts/activate_cpu.sh
  ```
  等价手动配置：
  ```bash
  export JT_BUILD_NVCC_PATH=""
  unset nvcc_path
  export JITTOR_HOME="${XDG_CACHE_HOME:-$HOME/.cache}/jittor-tensorcircuit/cpu"
  ```

- **CUDA 模式**（评测使用 CUDA 12.2 + cuDNN 8）：
  ```bash
  export JTTC_CUDA_ROOT=/path/to/cuda12.2_cudnn8_linux
  source scripts/activate_gpu.sh
  python scripts/gpu_smoke.py  # 快速验证 CUDA 分配与线路求导
  bash scripts/gpu_regression.sh  # 开发环境下验证 CUDA Graph、QR、MPS、分块和稀疏矩阵
  ```
  `activate_gpu.sh` 会将 `JT_BUILD_NVCC_PATH`、`CUDA_PATH` 和 `LD_LIBRARY_PATH` 统一指向 `$JTTC_CUDA_ROOT`，确保 Jittor 与可选的 CuPy 加载同一套 cuBLAS/cuSOLVER/cuDNN 库。

- **自定义编译缓存目录**：默认按设备分别缓存在 `${XDG_CACHE_HOME:-$HOME/.cache}/jittor-tensorcircuit/{cpu,cuda}`，可通过 `JTTC_CACHE_BASE`（或直接设置 `JITTOR_HOME`）修改。

### 1.3 在 Python 中启用 CUDA

启用 GPU 时，应在创建张量或构造线路之前设置 `jt.flags.use_cuda = 1`（或在启动命令前传入环境变量 `use_cuda=1`）：

```python
import jittor as jt

jt.flags.use_cuda = 1  # CPU 模式设为 0
```

> [!TIP]
> 在新机器或清空缓存后首次运行某种线路结构时，Jittor 会按需编译对应的 CUDA kernel（典型 VQE 线路约需 1–1.5 分钟）。编译产物会持久保存在 `JITTOR_HOME` 中，后续再次运行无需重新编译。

### 1.4 Ascend 910B（ACL）

使用支持 ACL 的 Jittor 和 CANN（兼容 8.0.RC3）。在仓库根目录运行 `npu-smi info`，将 `ASCEND_RT_VISIBLE_DEVICES` 设为空闲 NPU 的逻辑编号。若 `set_env.sh` 所在目录不是默认的 `/usr/local/Ascend/ascend-toolkit`，请将 `JTTC_CANN_ROOT` 设为该目录。

```bash
source scripts/activate_ascend.sh
bash scripts/ascend_regression.sh
```

在 Python 中，创建张量前设置 `jt.flags.use_acl = 1`。回归脚本依次运行冒烟测试和 `python -m pytest -q --jittor-device=acl tests/`。若 CANN 缺少 `aclmdlRI` 图捕获接口，`capture_step(..., record=True)` 会回退到整图回放。

---

## 2. 后端注册、数值精度与缩并器

### 2.1 注册与切换后端

调用 `jtc.enable()` 会同时向 `tensorcircuit`、`tensornetwork`、`tc.interfaces` 以及可选的 `autoray`（供 `cotengra` 缩并路径使用）注册 `"jittor"` 后端。`enable()` 是幂等的，重复调用安全：

```python
import jittor as jt
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jt.flags.use_cuda = 0  # 已配置 CUDA 时可设为 1
jtc.enable()
K = tc.set_backend("jittor")
```

之后所有 TensorCircuit 原生线路与接口均会自动使用 `JittorBackend`。

### 2.2 数值精度与张量创建

- **推荐精度**：`complex64`（对应实数 `float32`）是 CPU/CUDA 的主要支持精度：
  ```python
  tc.set_dtype("complex64")
  ```
- **双精度（`complex128`）**：部分算子与高阶导数已验证可用，但尚未完成全面验证，生产场景建议优先使用 `complex64`。
- **张量转换语义**：`K.convert_to_tensor(x, dtype=None)` 会尽量保留 NumPy 数组的原始 dtype；对 Python 原生标量/序列遵循与 PyTorch 对齐的默认推导（`float → float32`、`complex → complex64`、`int → int64`、`bool → bool`）。建议对线路参数显式指定 `np.float32`（`complex64` 线路下），避免意外引入 `float64` 隐式提升。

### 2.3 缩并器选择

可直接沿用 TensorCircuit 的缩并器配置：

```python
tc.set_contractor("greedy")  # 默认推荐，适合大多数中大规模线路
# tc.set_contractor("plain") # 固定线性缩并，小规模或对比基准时可用
```

若安装了 `cotengra` 或 `omeco`，也可按 TensorCircuit 原生方式传入自定义优化器，例如：

```python
import cotengra as ctg

opt = ctg.ReusableHyperOptimizer(
    methods=["greedy"],
    reconf_opts={},
    max_repeats=32,
    progbar=False,
)
tc.set_contractor("custom", optimizer=opt, preprocessing=True)
```

---

## 3. 量子线路工作流

本插件完全复用 TensorCircuit-NG 原生线路类，无需编写 Jittor 专用线路代码。

### 3.1 标准态矢量线路（`Circuit`）

```python
import numpy as np
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jtc.enable()
K = tc.set_backend("jittor")
tc.set_dtype("complex64")


def energy(params):
    n = params.shape[1]
    c = tc.Circuit(n)
    for i in range(n):
        c.h(i)
    for layer in range(params.shape[0]):
        for i in range(n - 1):
            c.rzz(i, i + 1, theta=params[layer, i])
        for i in range(n):
            c.rx(i, theta=params[layer, i])
    # 既可使用 expectation((gate, [q]))，也可使用更简洁的 expectation_ps
    e = sum(c.expectation_ps(z=[i, i + 1]) for i in range(n - 1))
    e = e - sum(c.expectation_ps(x=[i]) for i in range(n))
    return K.real(e)


params = K.convert_to_tensor(np.full((2, 4), 0.2, dtype=np.float32))
val, grad = K.value_and_grad(energy)(params)
print("energy:", K.numpy(val), "grad shape:", grad.shape)
```

更多最小可运行示例见 [`examples/vqe_eager.py`](../examples/vqe_eager.py)。

### 3.2 哈密顿量期望值

#### 融合测量

`jtc.enable()` 注册后，Jittor 后端会自动合并同一 `tc.Circuit` 缓存态上的 Pauli 测量。已有的 `x/y/z` 和 `ps` 写法都可以继续用。

```python
def energy(theta, weights):
    c = tc.Circuit(2)
    c.ry(0, theta=theta)
    c.cnot(0, 1)
    rows = [[3, 3], [1, 1], [0, 3]]
    return K.real(sum(weights[i] * c.expectation_ps(ps=row)
                      for i, row in enumerate(rows)))
```

支持 `+`、`-`、`+=`、`-=`、Python `sum` 和标量乘法。也可以用 `K.stack([c.expectation_ps(ps=p) for p in rows])` 按原顺序拿到各项，再自行归约。固定实系数求和直接计算 `Hψ`，可训练标量和复系数保留系数运算。可继续用 `K.capture_step(K.value_and_grad(...))` 回放训练步，以及用 `K.linearize_grad` 求混合高阶导数。

加门后会使用新的态。噪声、光锥、`reuse=False`、原生 vmap、MPS 和密度矩阵保留原有路径。单项结果仍是 Jittor 张量。融合后的和直接依赖线路参数和系数，如果需要对单项测量值本身求导，或要复现逐项基线，请在 `with jtc.disable_pauli_fusion():` 中构建表达式。逐项读取 `.item()` 会提前执行计算。项数很大或需要批量系数时，可用下方显式接口一次构造算符，减少 Python 累加开销。

对于固定实系数的 Pauli 哈密顿量，在训练循环外创建一次测量函数。它按位翻转和符号掩码计算 `Hψ`，无需构造矩阵或为每项保存一份态矢量。沿用默认求导设置即可保留计算图。

```python
import jittor as jt

# H = -Z₀Z₁ - 0.5 X₀ - 0.5 X₁
measure = K.pauli_expectation([[3, 3], [1, 0], [0, 1]], [-1.0, -0.5, -0.5])


def energy(theta):
    c = tc.Circuit(2)
    c.ry(0, theta=theta)
    c.ry(1, theta=theta)
    return measure(c.state())


theta = K.convert_to_tensor(np.float32(0.3))
value, grad = K.value_and_grad(energy)(theta)
curvature = K.grad(K.grad(energy))(theta)
jt.sync([value, grad, curvature], device_sync=True, weak_sync=False)
```

编码按线路顺序排列，0、1、2、3 分别表示 I、X、Y、Z。用 Python 或 NumPy 指定固定的 Pauli 串，默认系数为 1。单个纯态的形状为 `(2**n,)` 或 `(2,) * n`，最多 30 比特。计算精度跟随态矢量的 `complex64` 或 `complex128`，不会自动归一化。构建时传入一维、虚部全为零的主机系数会保留原有实数快速路径。

**可训练系数**可以作为第二个参数传给测量函数。每次调用都使用本次传入的张量，省略时仍使用构建时的默认值。以下示例同时对线路参数和系数求导。

```python
measure = K.pauli_expectation([[3, 3], [1, 0], [0, 1]])

def loss(theta, weights):
    c = tc.Circuit(2)
    c.ry(0, theta=theta)
    c.ry(1, theta=theta)
    return measure(c.state(), weights)

weights = K.convert_to_tensor(np.array([-1, -0.5, -0.5], np.float32))
step = K.capture_step(K.value_and_grad(loss, argnums=(0, 1)))
try:
    for _ in range(7):
        value, (dtheta, dw) = step(theta, weights)
        weights = K.stop_gradient(weights - 0.01 * dw)
finally:
    step.invalidate()
```

- 动态系数用单个 Jittor 张量，类型为 `float32`、`float64`、`complex64` 或 `complex128`。多个标量张量先用 `K.stack` 合并。构建时也可直接传张量作为默认值。回放时将变化的系数显式传给 `step`，保持形状和类型一致。改变 Pauli 串才需要重建测量函数。
- 对同一个态，形状为 `(..., T)` 的系数组合共享 T 项期望值，返回形状为 `(...,)` 的结果。复数张量保留完整复数期望。用 `K.real(y)`、`K.imag(y)` 或 `(jt.conj(y) * y).real` 选择训练目标，批量结果还需归约为实标量。实输入下可用 `K.linearize_grad(lambda p: loss(*p), (theta, weights))` 复用混合二阶求导图。
- `apply = K.pauli_mvp(strings)` 后，`apply(psi, weights)` 返回 `Hψ`，输出形状为系数的前导维度加上态形状。批量乘积需要存储每个输出态。仅求能量时优先用 `pauli_expectation`。

在 CUDA 上同时构造多条求导路径时，建议如上例一起同步后再逐个读取结果。详见[融合测量实测](benchmark.md#54-保留计算图的融合测量)。

**复用计算图**时，请在录制前构建 `measure`。用 `step = K.capture_step(K.value_and_grad(energy))` 录制整个训练步，然后用相同形状和精度的新参数调用 `step(theta)`。改变固定哈密顿量后，先调用 `step.invalidate()`，再用新的测量函数录制。与原有接口一致，回放需要的求导应放在训练步内部。若需对同一前向结果反复求导，直接使用 `loss = energy(theta)` 和 `jt.grad(loss, theta, retain_graph=True)`。

#### 稀疏矩阵测量

如果还需要显式稀疏矩阵，可以预先构造矩阵，再用 `operator_expectation` 求期望。

```python
import numpy as np
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jtc.enable()
K = tc.set_backend("jittor")
tc.set_dtype("complex64")

n = 8
structures, weights = [], []
for i in range(n - 1):
    term = [0] * n
    term[i] = 3      # Z
    term[i + 1] = 3  # Z
    structures.append(term)
    weights.append(1.0)
for i in range(n):
    term = [0] * n
    term[i] = 1      # X
    structures.append(term)
    weights.append(-1.0)

# 在主机构建 SciPy COO，再转为 Jittor 稀疏矩阵（支持 COO 与 CSR）
coo_np = tc.quantum.PauliStringSum2COO(structures, weights, numpy=True)
H_coo = K.coo_sparse_matrix_from_numpy(coo_np)
# 如需 CSR 存储，也可转换：H_csr = K.sparse_csr_from_coo(H_coo)


def sparse_energy(params):
    c = tc.Circuit(n)
    for i in range(n):
        c.rx(i, theta=params[0, i])
    for i in range(n - 1):
        c.cnot(i, i + 1)
    for i in range(n):
        c.rz(i, theta=params[1, i])
    return K.real(tc.templates.measurements.operator_expectation(c, H_coo))


params = K.convert_to_tensor(np.random.randn(2, n).astype(np.float32))
val, grad = K.value_and_grad(sparse_energy)(params)
```

同一训练循环直接复用上面的 `H_coo` 即可。如果多次初始化实验时会重复构建相同的哈密顿量，可以让多个实验共享一个缓存。

```python
cache = K.pauli_sum_cache()
H = cache.get(structures, weights, format="csr")  # 默认格式为 coo
assert cache.get(structures, weights, format="csr") is H
cache.clear()  # 释放缓存引用，现有 H 仍可使用
```

每个缓存仅保留最近一个矩阵，按 Pauli 编码、系数、格式、精度和设备匹配。请在 `capture_step` 外使用固定的 Python 或 NumPy 数据构建，并将返回矩阵视为只读。首次构建仍需付出完整成本。改变闭包中的矩阵后需重新录制。

固定非零位置、仅更新矩阵元素时，可用 `H2 = K.sparse_with_values(H, values)` 共享 COO 或 CSR 索引。传入的张量与 `H.values` 形状和存储顺序一致，支持对新元素求导。这里的元素与原始 Pauli 项系数含义不同。若原来抵消为零的位置需要重新出现，请重建矩阵。

### 3.3 含噪声密度矩阵线路（`DMCircuit`）

调用 `jtc.enable()` 后，TensorNetwork 自动对同一个 Jittor 节点的多个轴对求迹时，按每对中较小的轴号排序。重复执行相同线路可复用已编译的转置内核。显式调用 `flatten_edges(edges)` 时仍遵循传入顺序。

支持内置噪声信道（如 `depolarizing`）及自定义 Kraus 算符（`general_kraus`），支持对噪声参数与门参数联合求导：

```python
def noisy_loss(p):
    c = tc.DMCircuit(2)
    c.x(1)
    c.ry(0, theta=0.2)
    c.depolarizing(1, px=p, py=0.5 * p, pz=0.25 * p)
    return K.real(c.expectation_ps(z=[1]))


p = K.convert_to_tensor(np.asarray(0.12, dtype=np.float32))
val, grad = K.value_and_grad(noisy_loss)(p)
```

### 3.4 矩阵乘积态线路（`MPSCircuit`）

支持按奇异值个数、绝对/相对截断误差或组合条件进行 SVD 截断，并支持对截断后量子态及期望值求导：

```python
split_cfg = {
    "max_singular_values": 16,
    # 也可按误差截断：
    # "max_truncation_err": 1e-3,
    # "relative": True,
}


def mps_energy(params):
    c = tc.MPSCircuit(6, split=split_cfg)
    for i in range(6):
        c.ry(i, theta=params[i])
    for i in range(5):
        c.cnot(i, i + 1)
    return K.real(c.expectation_ps(z=[0, 5]))
```

> [!NOTE]
> 固定最大键维时，可用 `step = K.capture_step(K.value_and_grad(mps_energy), record=False)`。Jittor 会复用整步计算图。当前 CuPy SVD 需要主机同步，按误差动态截断还可能改变张量形状。

对未截断的 `split={}`，CUDA 上可尝试 `record=True`。查看 `step.stats["replayed"]` 和 `step.stats["graph"]` 区分整步回放与 CUDA Graph。小三角矩阵（阶数不超过 64）使用设备端回代，较大矩阵回退到原生求解，可能无法录制 CUDA Graph。

`K.capture_step` 默认启用 `regularize_qr=True`，每次回放都在设备上重新保护 QR/RQ 的微小对角元。此路径仅支持一阶反传。若要在步内对满秩 QR/RQ 求高阶导数，请传入 `regularize_qr=False`。步外的 eager QR/RQ 不受影响。

### 3.5 粒子数守恒线路（`U1Circuit`）

```python
def u1_energy(theta):
    c = tc.U1Circuit(4, k=2, filled=[0, 1])
    c.swap(1, 2)
    c.rzz(0, 2, theta=theta)
    return K.real(c.expectation_ps(z=[0, 2]))


theta = K.convert_to_tensor(np.asarray(0.37, dtype=np.float32))
val, grad = K.value_and_grad(u1_energy)(theta)
```

---

## 4. 测量与采样

### 4.1 投影测量（`measure`）

```python
c = tc.Circuit(2)
c.h(0)
c.cnot(0, 1)

# 传入 status 可做确定性测量，便于复现与调试
status = K.convert_to_tensor(np.asarray([0.25, 0.25], dtype=np.float32))
outcome, prob = c.measure(0, 1, with_prob=True, status=status)
```

### 4.2 批量采样（`sample`）

TensorCircuit 提供两种采样路径：

- **整态逆 CDF 采样（`allow_state=True`）**：先计算完整态矢量，再做并行逆 CDF 采样。在比特数可放入内存/显存时（如 ≤ 24 比特）GPU 吞吐很高，并且当外部传入 `status` 时可配合 `K.capture_step` 加速。
- **张量网络逐比特采样（`allow_state=False`）**：避免构造完整 $2^n$ 态矢量。

对于 `float32` 概率，`K.probability_sample` 用 `float64` 计算归一化、累积概率与查找阈值。原始量子态精度和随机数流保持不变，累计概率缓冲区需要更多显存。传入形状为 `(shots,)` 的 `status` 时使用全局累积概率。超过 4096 个结果时，`(shots, 2)` 的两列依次选择分块与块内结果，默认也按此形状生成随机数。固定随机数时，靠近概率分界的样本可能与旧版本不同。

```python
c = tc.Circuit(4)
for i in range(4):
    c.h(i)

# 1. 指定随机生成器采样（可复现）
g = K.get_random_state(42)
samples_int = c.sample(
    batch=1024,
    allow_state=True,
    format="sample_int",
    random_generator=g,
)

# 2. 传入外部均匀随机数 status（便于与 capture_step 结合）
u = K.convert_to_tensor(np.random.rand(1024).astype(np.float32))
samples_bin = c.sample(
    batch=1024,
    allow_state=True,
    format="sample_bin",
    status=u,
)

# 3. 统计频数字典
counts = c.sample(batch=1024, allow_state=True, format="count_dict_bin")
```

---

## 5. 自动微分与高阶导数

### 5.1 `K.grad` 与 `K.value_and_grad`

- **实标量输出要求**：被微分函数必须返回**实数标量 `jt.Var`**（`shape == ()` 且为浮点 dtype）。量子期望值常为复数张量，务必用 `K.real(...)` 转换后再返回，否则会抛出 `TypeError` / `ValueError`。
- **支持的特性**：
  - 单参数、多参数（`argnums=(0, 1)`，支持负索引如 `argnums=-1`）
  - 嵌套 pytree 参数（`dict`、`list`、`tuple`、`namedtuple`、`OrderedDict` 等）
  - 辅助输出（`has_aux=True`）：`value_and_grad` 返回 `(result, grads)`，其中 `result = (loss, aux...)`；`grad` 返回 `(grads, aux_tuple)`
  - 位置别名隔离与未参与计算叶节点返回零梯度（已静默 Jittor 对无关叶节点的告警）

```python
params = {
    "rx": K.convert_to_tensor(np.array([0.2, -0.4], dtype=np.float32)),
    "rz": [K.convert_to_tensor(np.array([0.1, 0.3], dtype=np.float32))],
}


def objective(tree, weight):
    c = tc.Circuit(2)
    c.rx(0, theta=tree["rx"][0])
    c.rx(1, theta=tree["rx"][1])
    c.cnot(0, 1)
    c.rz(0, theta=tree["rz"][0][0])
    c.rz(1, theta=tree["rz"][0][1])
    energy = K.real(c.expectation_ps(z=[0, 1]))
    return weight * energy, energy  # (loss, aux)


weight = K.convert_to_tensor(np.asarray(2.0, dtype=np.float32))
(loss_val, raw_energy), (tree_grad, weight_grad) = K.value_and_grad(
    objective, argnums=(0, 1), has_aux=True
)(params, weight)
```

#### 降低一阶求导的显存占用

显存紧张时，可在 `K.grad` 或 `K.value_and_grad` 中设置 `memory_efficient=True`。该模式延迟执行前向算子，并在反向求导时释放计算图。沿用上例，手动更新权重时先用 `K.stop_gradient` 分离梯度。

```python
step = K.value_and_grad(objective, argnums=1, has_aux=True, memory_efficient=True)
(loss_val, raw_energy), dw = step(params, weight)
weight = weight - 0.05 * K.stop_gradient(dw)
```

此模式返回的损失、辅助张量和梯度均不可再次求导。需要高阶导数或在原生 `vmap` 内求导时，请保留默认值 `False`。显存收益和耗时取决于线路，见[实测数据](benchmark.md#53-一阶求导显存实测)。

### 5.2 停止梯度（`K.stop_gradient`）

`K.stop_gradient(x)` 返回断开计算图的新张量（`x.detach().stop_grad()`），同时会清除正则化 QR 等算子附加的一阶求导守卫，使其可安全用于后续新的目标函数。

### 5.3 `vjp`、`jvp`、Jacobian 与 Hessian

- `K.vjp(f, inputs, v)`：反向模式向量-雅可比积，默认保留计算图（`create_graph=True`），支持组合高阶导数。
- `K.jvp(f, inputs, v)`：前向模式雅可比-向量积，支持实数与复数。
- `K.jacfwd` / `K.hessian`：继承自 TensorCircuit 通用实现，已验证实参数纠缠线路 Hessian 与部分线性代数算子（`inv`、`det`、`solve`、满秩 `qr`、非简并 `svd`/`eigh`）的 HVP。
- **已知边界**：秩亏矩阵的 `qr` / `rq` 使用一阶正则化反传，对其结果执行二阶求导会显式抛出 `RuntimeError`（不会静默返回零梯度）；复杂 pytree / 任意复数 Jacobian 与简并谱高阶导数尚未完整覆盖。

#### 复用一阶梯度图

```python
value, grad, hvp = K.linearize_grad(energy, theta)
hv1, hv2 = hvp(v1), hvp(v2)
```

`energy` 接收单个张量或参数树，返回实标量。每个方向与参数的结构、形状和精度一致。方向作为常量，复数使用实内积。重复调用只构造各方向的二阶反传，保留对原参数继续求导的路径。参数变化后重新调用 `linearize_grad`。使用完毕后释放闭包和关联张量，避免长期占用显存。

在 `capture_step` 内完成求导时，可以写成 `K.capture_step(lambda p, v: K.linearize_grad(energy, p)[2](v))`。请在启用梯度的环境下使用，避开原生 `vmap` 和仅支持一阶反传的路径。

### 5.4 关于 `K.jit`

`K.jit(f)` 在 Jittor 后端中仅做兼容透传，直接返回原函数 `f` 按 eager 执行；显式传入 `jit_compile=True` 会抛出 `NotImplementedError`。需要整图加速与 CUDA Graph 请使用下一节之后的 [`K.capture_step`](#7-整图回放与-cuda-graphcapture_step)。

---

## 6. 批处理（`vmap` 与 `vvag`）

`K.vmap` 与 `K.vvag`（`K.vectorized_value_and_grad` 的别名）提供两种执行模式：

| 模式 | 调用方式 | 原理 | 适用场景 |
| --- | --- | --- | --- |
| 原生批处理（默认 `native=True`） | `K.vmap(f)` / `K.vvag(f)` | Jittor 对整批数据只追踪一次 `f`，单样本批次也一样 | 形状固定的张量计算，整批共用一张图 |
| Python 循环 | `K.vmap(f, native=False)` / `K.vvag(f, native=False)` | 逐样本调用 `f`，再按 pytree 结构堆叠对应叶子 | 依赖数据的 Python 分支、逐样本副作用、可堆叠的非张量输出或不支持批处理的外部回调 |

### 6.1 基本用法与共享参数梯度语义

在 `K.vvag` 中：
- 对**被映射参数**（位于 `vectorized_argnums`），返回逐样本梯度，第 0 维为 batch 维；
- 对**共享参数**（位于 `argnums` 但不在 `vectorized_argnums`），梯度会在 batch 维上求和。

```python
import numpy as np
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jtc.enable()
K = tc.set_backend("jittor")


def sample_loss(sample_x, shared_theta):
    c = tc.Circuit(2)
    c.rx(0, theta=sample_x[0])
    c.ry(1, theta=sample_x[1])
    c.cnot(0, 1)
    c.rz(0, theta=shared_theta[0])
    c.rz(1, theta=shared_theta[1])
    return K.real(c.expectation_ps(z=[0, 1]))


batched_vag = K.vvag(
    sample_loss,
    argnums=(0, 1),          # 对 sample_x 和 shared_theta 都求导
    vectorized_argnums=0,    # 仅沿第 0 个参数（sample_x）的第 0 维批处理
)

batch_x = K.convert_to_tensor(np.random.randn(64, 2).astype(np.float32))
theta = K.convert_to_tensor(np.array([0.3, -0.2], dtype=np.float32))

values, (grad_x, grad_theta) = batched_vag(batch_x, theta)
# values.shape == (64,)
# grad_x.shape == (64, 2)
# grad_theta.shape == (2,)  <- 64 个样本梯度之和
```

可运行示例见 [`examples/vqe_vvag_native.py`](../examples/vqe_vvag_native.py)。

### 6.2 `native=True` 的使用注意

- 原生批处理要求输出 pytree 的叶子均为张量。支持有状态随机采样、共享索引和形状的 COO/CSR 运算、复数幂及连续存储张量的 DLPack 往返转换。复数幂的底数为零时，如需求导，请使用 Python 整数指数。
- 遇到不支持的操作会直接报错，不会自动重试，以免副作用执行两次。例如，`K.unique_with_counts` 和单参数 `K.where(condition)` 的输出长度可能因样本而异。使用循环模式时，请先把变长结果填充到相同长度再堆叠。
- 对确定性训练步，可用 `K.capture_step(K.vvag(f))` 回放整批训练图。

### 6.3 限制单次构图的批量大小

若整批计算占用过多内存或显存，可为 `K.vvag` 指定正整数 `chunk_size`。两种批处理模式均支持分块。

```python
# 沿用 6.1 的线路和输入，对共享参数求导
step = K.vvag(sample_loss, argnums=1, vectorized_argnums=0, chunk_size=8)
values, grad_theta = step(batch_x, theta)
theta = theta - 0.05 * K.stop_gradient(grad_theta)
```

每块独立求导、同步并释放中间图，末块可以更小。输出按输入顺序拼接，共享参数梯度跨块求和。默认每块调用一次函数，指定 `native=False` 时逐样本调用。分块仅支持 eager 一阶训练，不能在外部再对输出求导，在 `capture_step` 内会拒绝回放。手动更新时按上例分离梯度，插件优化器会自动分离。省略 `chunk_size` 保留原有行为。

可在仓库根目录运行以下基准。脚本会同步设备、核对结果，分别报告首次耗时、后续样本、中位数和分配器峰值显存。稀疏测试测量矩阵构建及复用，不包含训练。

```bash
python scripts/gpu_benchmark.py batch --batch 64 --chunk-size 8 --qubits 10
python scripts/gpu_benchmark.py sparse --qubits 16 --repeats 5
python scripts/gpu_benchmark.py mps --qubits 8 --repeats 7
python scripts/gpu_benchmark.py mps_graph --qubits 5 --repeats 20
python scripts/gpu_benchmark.py hvp --qubits 6 --repeats 10
```

两组 MPS 基准分别测试固定 SVD 截断与未截断线路，对照 eager 能量和梯度，记录每步耗时、存活算子数和回放次数。`hvp` 比较四个方向分别构图与复用一阶梯度图的结果。

### 6.4 预热与独立样本分卡

```bash
python scripts/tfim_sweep.py --qubits 5 --dtype complex128 --warmup-only
python scripts/tfim_sweep.py --qubits 5 --dtype complex128 --samples 8 --devices 0
python scripts/tfim_sweep.py --qubits 5 --dtype complex128 --samples 8 --devices 0,1
```

预热每个设备上的四层 TFIM 首步。新进程可从同一 `JITTOR_HOME` 读取编译产物，仍需独立录图。输出 JSON 将初始化与首步分开计时。`--devices` 使用当前可见 GPU 的逻辑编号，也可设为 `cpu`。每个设备独立处理连续样本，按样本编号生成参数并按原序输出能量和梯度。单个态矢量仍需放入一张卡。已核对单卡及两个 CPU 进程的结果，多张物理卡待验证。

[TenCirPauli 示例](../examples/tencirpauli_mvp.py)使用可选的 TenCirPauli 0.5，将一组 Pauli 项转换为 `K.pauli_mvp`，再对照原生计算结果。

---

## 7. 整图回放与 CUDA Graph（`capture_step`）

`K.capture_step(f, *, record=True, regularize_qr=True)` 是 Jittor 后端的核心加速接口。它会把确定性函数第一次执行时构出的整张计算图（包含前向和内部反向传播）录制下来，后续调用直接回放，彻底消除 Python 逐门构图与张量网络调度开销；在 CUDA 上 `record=True` 会进一步尝试录制为 CUDA Graph。

默认回放时对 QR/RQ 启用正则化，仅支持一阶反传。若需在被录制的函数内对满秩 QR/RQ 求高阶导数，请传入 `regularize_qr=False`。

### 7.1 标准训练循环模板

```python
import jittor as jt
import numpy as np
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jt.flags.use_cuda = 1  # CPU 运行设为 0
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
    return K.real(sum(c.expectation_ps(z=[i]) for i in range(4)))


params = K.convert_to_tensor(np.full((2, 4), 0.2, dtype=np.float32))
step = K.capture_step(
    K.value_and_grad(energy),
    record=bool(jt.flags.use_cuda),  # CPU 上应设为 False，CUDA 上设为 True
)

try:
    for i in range(100):
        value, grad = step(params)
        params = params - 0.05 * grad
    print("stats:", step.stats)
    print("refused:", step.refused)
finally:
    step.invalidate()  # 释放持有的录制图与 CUDA Graph 资源
```

完整可运行示例见 [`examples/vqe_capture_step.py`](../examples/vqe_capture_step.py)。

### 7.2 输入规则、边界条件与诊断

使用 `K.capture_step` 时请务必遵守以下合同：

1. **在内部完成求导，不要对回放输出做外部求导**
   `capture_step` 应包裹 `K.value_and_grad(energy)`（或纯前向函数），而不是只包裹 `energy` 后在外部调 `jt.grad`——对回放输出发起外部求导会被显式拒绝并抛出 `RuntimeError`。
2. **输入容器限制**
   只有由 `jt.Var`、`None`、不可变 Python 标量（`bool`/`int`/`float`/`str`）以及**普通 `tuple`/`list`/`dict`** 组成的输入允许进入回放；如果传入自定义对象、`namedtuple`、`OrderedDict`、`defaultdict` 或 NumPy 数组，插件会主动触发 replay barrier 并安全退回 eager 执行（防止将可变容器内的张量静默固化为常量）。
3. **动态数值必须以 `jt.Var` 传入**
   每步变化的参数、学习率、批量数据或外部采样 `status` 必须作为张量参数传入，不要依赖可变闭包变量。若传入的张量形状、dtype 或标量参数发生变化，会按新签名重新执行与捕获，不会错误复用旧图。
4. **副作用与随机流**
   - Python 副作用（如 `print`、列表 `append`）仅在实际执行 Python 函数（首次 trace 或退回 eager）时发生，回放期间不会重复触发。
   - 任何插件随机接口（`K.set_random_state`、`K.stateful_*`、`K.randn`、`K.random_uniform`）都会拒绝捕获并保持 eager 顺序推进，避免随机流被错误冻结或重复推进。
5. **检查录制状态**
   - `step.stats`：字典，重点关注 `step.stats["captured"]`（捕获次数）、`step.stats["replayed"]`（回放次数）以及 `step.stats["graph"]`（CUDA Graph 录制/执行状态；`record=True` 只是请求录制，应以 `step.stats["graph"]` 为准）。
   - `step.refused`：若为真，表示该步骤命中了不可回放操作并退回到了 eager 模式。
   - 训练结束后建议在 `finally` 中调用 `step.invalidate()` 及时释放显存中的图缓存。

---

## 8. 优化器适配（`K.optimizer`）

`K.optimizer` 接收一个**优化器工厂函数**（如 `functools.partial(jt.optim.Adam, lr=...)` 或 `functools.partial(jt.optim.SGD, lr=..., momentum=...)`），并在首次 `update(grads, params)` 时自动对任意 pytree 参数展平并初始化原生 Jittor 优化器。

### 8.1 搭配 pytree 参数训练

```python
from functools import partial
import jittor as jt
import numpy as np
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jtc.enable()
K = tc.set_backend("jittor")

params = {
    "angles": K.convert_to_tensor(np.array([0.8, -0.6], dtype=np.float32)),
    "bias": K.convert_to_tensor(np.asarray(-0.4, dtype=np.float32)),
}


def loss(tree):
    c = tc.Circuit(2)
    c.rx(0, theta=tree["angles"][0])
    c.ry(1, theta=tree["angles"][1])
    c.cnot(0, 1)
    c.rz(1, theta=tree["bias"])
    return K.real(0.7 * c.expectation_ps(z=[0, 1]) + 0.3 * c.expectation_ps(x=[1]))


opt = K.optimizer(partial(jt.optim.Adam, lr=0.05))
vag = K.value_and_grad(loss)

for step_idx in range(50):
    val, grads = vag(params)
    params = opt.update(grads, params)
    if step_idx % 10 == 0:
        print(f"step {step_idx}: loss = {float(K.numpy(val)):.6f}")
```

### 8.2 与 `K.capture_step` 联用

建议**只对 `value_and_grad` 开启 `capture_step`，优化器更新保留在外部执行**：

```python
opt = K.optimizer(partial(jt.optim.Adam, lr=0.05))
fast_vag = K.capture_step(K.value_and_grad(loss), record=bool(jt.flags.use_cuda))

try:
    for _ in range(100):
        val, grads = fast_vag(params)
        params = opt.update(grads, params)
finally:
    fast_vag.invalidate()
```

### 8.3 优化器使用约束

- `grads` 和 `params` 必须具有相同的 pytree 结构、叶节点形状和 dtype，且参数叶节点必须开启梯度（不可 `stop_grad`）、不能有重复引用的别名叶节点。
- `opt.update` 会原地更新底层参数 `jt.Var` 并保持对象身份一致；后续每次调用都必须传入同一组参数 `Var`（顺序不可改变）。
- 如需断点续训，可在传入 `K.optimizer(...)` 的自定义工厂函数内部创建原生优化器后调用 `native_opt.load_state_dict(...)` 恢复状态（优化器状态快照应先做独立拷贝，避免与正在更新的缓冲共享存储）。

---

## 9. 随机数管理

插件提供两种有状态随机流，以及无状态采样接口：

### 9.1 默认 NumPy 随机流（`native=False`）

```python
# 设置后端默认随机状态 K.g（返回 numpy.random.Generator）
g = K.set_random_state(42)
x = K.implicit_randn((4,))          # 使用 K.g

# get_only=True 创建独立生成器，不影响 K.g
g_local = K.set_random_state(123, get_only=True)
u = K.stateful_randu(g_local, (4,), low=-1.0, high=1.0, dtype="float32")
c = K.stateful_randc(g_local, a=5, shape=(8,), p=[1.0, 2.0, 0.0, 1.0, 4.0])
```

### 9.2 原生设备随机流（`native=True`）

希望在 GPU/CPU 上直接生成随机数且不将采样数组拷回主机时，可启用设备原生 `jt.core.Generator`：

```python
g = K.set_random_state(17, get_only=True, native=True)

state = g.get_state()  # 保存同设备字符串状态快照
a = K.stateful_randn(g, (1024,), dtype="float32")
b = K.stateful_randu(g, (1024,), dtype="float32")

# 恢复到快照后可在同一设备上精确复现
g.set_state(state)
a_replay = K.stateful_randn(g, (1024,), dtype="float32")
```

> [!NOTE]
> - 原生生成器绑定创建时的设备（`cpu` 或 `cuda:N`），不支持跨设备恢复状态，也不能与 NumPy 的 `bit_generator.state` 互换。
> - `K.randn(shape, dtype=..., seed=...)` 和 `K.random_uniform(shape, boundaries=..., dtype=..., seed=...)` 支持快速无状态采样（传入 `seed` 或请求 `float64`/`complex128` 时走 NumPy 确定性路径）。
> - 原生批处理支持两种随机流，批内各样本独立抽样。`K.set_random_state` 的 `native` 参数只选择随机流，与批处理模式无关。调用随机接口会阻止 `K.capture_step` 回放。若要回放采样步骤，请将每次新生成的随机数作为张量参数传入。

---

## 10. 设备管理与 DLPack 互操作

### 10.1 查询与迁移设备

Jittor 采用惰性执行，查询张量的真实物理驻留位置时，请先调用 `sync()` 再检查 `K.device(x)` 或 `x.location()`：

```python
x = K.ones((2, 2), dtype="complex64")
x.sync()
print("device:", K.device(x), "location:", x.location())  # 如 "gpu:0" / "device" 或 "cpu" / "cpu"

# 显式迁移设备（创建可微的 device_copy，不会就地修改源张量）
x_cpu = K.device_move(x, "cpu")
x_gpu = K.device_move(x_cpu, "gpu:0")  # 也接受 "cuda" 或 "cuda:0"
```

### 10.2 DLPack 零拷贝互操作

可通过 `K.to_dlpack` 与 `K.from_dlpack` 与 NumPy（CPU）、CuPy（CUDA）或 PyTorch 等支持 DLPack 的框架交换张量：

```python
# 导出为 DLPack（要求连续存储，非连续视图如转置/切片须先调用 .contiguous()）
t = K.ones((3, 4), dtype="float32")
capsule = K.to_dlpack(t.contiguous())

# 从外部框架的 DLPack 胶囊导入为 Jittor Var
# 例如与 NumPy / CuPy 互操作：
import numpy as np

arr = np.arange(6, dtype=np.float32).reshape(2, 3)
jt_var = K.from_dlpack(arr)  # 接受实现了 __dlpack__ 的对象或 capsule
```

> [!WARNING]
> `K.to_dlpack` 要求连续存储，非连续视图请先调用 `.contiguous()`。在原生 `vmap` 内，`K.from_dlpack(K.to_dlpack(x))` 会保留批次信息。请从映射函数返回导入后的张量。外部 DLPack 使用方看到的是包含批次轴的物理张量。

---

## 11. 性能选型与常见问题排查

### 11.1 按场景选择执行策略

| 使用场景 | 推荐做法 |
| --- | --- |
| 日常探索、结构频繁改动的 VQE / QML | 直接使用 eager 模式（4–20 比特 GPU 上比 PyTorch 快 1.6–2.1×） |
| 固定线路的多步优化（如 50–1000 步） | 用 `K.capture_step(K.value_and_grad(loss), record=bool(jt.flags.use_cuda))` 包裹求导步，在循环外更新参数 |
| 大规模哈密顿量期望（16–24 比特） | 预先用 `PauliStringSum2COO` + `K.coo_sparse_matrix_from_numpy` 构造稀疏矩阵并配合 `operator_expectation` |
| 批量参数或输入数据 | `K.vmap(f)` 和 `K.vvag(f)` 默认使用 `native=True`。确定性训练步可再套用 `K.capture_step` |
| 依赖数据的 Python 分支、非张量输出或不支持批处理的回调 | 传入 `native=False` 使用 Python 循环，确保输出叶子可堆叠 |
| 超大规模仅前向推理（26–28 比特，80 GB 单卡） | 仅前向推理可支持至 28 比特（与 TF XLA 并列单卡最高，高于 PyTorch / JAX 的 26 比特） |
| 大规模一阶求导 | 可开启 `memory_efficient=True`，单张 RTX 6000D 已验证 26 比特、4 层 TFIM |
| 固定键维 `MPSCircuit` | 一阶训练可用 `K.capture_step(f, record=False)`，保留默认的 `regularize_qr=True`。对满秩 QR/RQ 求高阶导数时改用 `regularize_qr=False` |

### 11.2 常见问题排查

1. **首次运行新线路耗时 1–1.5 分钟**
   这是冷缓存下 Jittor 为新算子编译 CUDA kernel 的正常耗时，产物会保存在 `JITTOR_HOME` 下；后续运行同一线路结构的首调耗时约 2–3 秒。如在多进程/容器环境中反复冷启动，请将 `JITTOR_HOME`（或 `JTTC_CACHE_BASE`）挂载到持久本地盘（避免放在小文件 I/O 很慢的网络文件系统上）。

2. **`TypeError: grad requires a real scalar Jittor Var output` 或 `ValueError: grad requires a real scalar output`**
   TensorCircuit 的 `expectation` / `expectation_ps` 返回复数标量，请用 `K.real(...)` 转为实数标量；若返回非零维张量，请先显式 `K.sum(...)` 或 `K.mean(...)` 归约为标量。

3. **`K.capture_step` 实际没有走回放（`step.refused` 为 `True` 或 `step.stats["replayed"] == 0`）**
   按顺序排查：
   - 输入是否包含非普通容器（如 `namedtuple`、`OrderedDict`、NumPy 数组）？请转为普通 `tuple`/`list`/`dict` 与 `jt.Var`。
   - 被捕获函数内部是否调用了随机接口（`K.randn`、`K.stateful_*`、`K.set_random_state`）？采样场景请改在外部生成 `status` 张量传入。
   - 是否把 `optimizer.update(...)` 放进了 `capture_step`？请将优化器更新移到外层循环。

4. **`NotImplementedError: JittorBackend does not support function-level jit_compile=True`**
   Jittor 后端不提供 `K.jit(..., jit_compile=True)`；请改用 `K.capture_step`。

5. **CUDA 环境下提示未检测到 `nvcc` 或 CuPy / cuSOLVER 报错**
   确保 `JTTC_CUDA_ROOT`、`JT_BUILD_NVCC_PATH`、`CUDA_PATH` 与 `LD_LIBRARY_PATH` 全部指向同一套本地 CUDA 12.x + cuDNN 工具链，并清空废弃的旧变量 `nvcc_path`（推荐直接执行 `source scripts/activate_gpu.sh` 并用 `python scripts/gpu_smoke.py` 验证）。
