# Jittor 2.0.0 性能问题报告

来源：TensorCircuit-NG 的 Jittor 后端插件（`jittor-tensorcircuit`）与 PyTorch 后端的性能对比。完整的端到端对比见 [`performance-comparison.md`](performance-comparison.md)。

本文只收录**由 Jittor 实现造成**的性能问题。插件自身的问题（例如默认的 vmap 是逐样本的 Python 循环）不在其中。

- 第 1、2 项是确认的问题：附有只依赖 `jittor`/`numpy` 的复现脚本，以及在单独进程中运行的 PyTorch 对照，并给出相关源码位置；
- 第 3、4 项是观察到的现象，根因尚未确认，单独列出；
- 正确性问题见 [`jittor-correctness-report.md`](jittor-correctness-report.md)。

## 状态更新（2026-10-25）

在 `refactor-2.0@1a2366b4a` 上复测（矩阵乘法代码与 `7512faf8b` 相同；qh04，独占，16 核 + RTX 4090），详见 [`performance-comparison.md`](performance-comparison.md) 的 2026-10-25 复测：
- **CPU 复数矩阵乘法**：各形状都与 PyTorch 持平或更快。之前慢 6 倍的 complex64 64×64 @ 64×16384 这次为 1.06 ms，PyTorch 3.04 ms；2048³ 为 55.6 ms 对 46.7 ms。10-16 的 15.6 ms 是在空闲的 qh11 上测得的，差异原因尚未查明。
- **CPU float32 矩阵乘法**：仍未修复，2048³ 为 5.54 s，PyTorch 13.2 ms。
- **第 4 项（MPSCircuit）**：插件侧的 534 次 `.item()` 同步已去掉，Jittor 自身快 5%–30%，但仍比 PyTorch 慢约 1.5–2 倍，剩余开销在 QR/SVD（GPU 上经 CuPy 往返）与 Python 层。
- **第 3 项（显存）**：不变。
- 插件默认 vmap 改为原生 batching 后，官方 vmap 基准与 PyTorch 持平或更快；这一项本来就不属于 Jittor 的问题。

## 状态更新（2026-10-16）

第 1、2 项中**复数**矩阵乘法的问题，已在 `514flowey/jittor` 的 `refactor-2.0` 分支修复（本地 `7512faf8b`，尚未进入上游 `Jittor/jittor`）：
- `d0c7ed163`：CUDA 改走 `cublasGemmEx`/`cublasGemmStridedBatchedEx`；
- `7512faf8b`：CPU 改走 CBLAS `cgemm`/`zgemm`，默认使用 numpy wheel 自带的 OpenBLAS。

用下文的 `bench_matmul.py` 原样复测（cscg-qh11，空闲，16 核 + RTX 4090）：

| 形状与类型 | `659e6a47` | `7512faf8b` | PyTorch 2.5.1 |
| --- | --- | --- | --- |
| CUDA complex64 1024³ | 3.68 ms | 0.219 ms | 0.197 ms |
| CUDA complex64 2048³ | 60.4 ms | 1.48 ms | 1.45 ms |
| CUDA complex128 2048³ | 117.7 ms | 56.1 ms | 59.0 ms |
| CPU complex64 1024³ | 657 ms | 7.62 ms | 7.38 ms |
| CPU complex64 2048³ | 6.12 s | 53.5 ms | 55.4 ms |
| CPU complex128 2048³ | 6.13 s | 107.7 ms | 115.7 ms |

TensorCircuit 官方基准中，2D 格点 n = 20 的差距从 15–80 倍降到与 PyTorch 持平，详见 [`performance-comparison.md`](performance-comparison.md) 的 2026-10-16 复测一节。

仍然存在的问题（在 `7512faf8b` 上复测）：
- **CPU float32 矩阵乘法**：在没有 cmake 的节点上仍走通用 kernel，2048³ 为 6.29 s，PyTorch 14.7 ms。修复只覆盖复数；float32 依赖 oneDNN，而 oneDNN 需要 cmake 才能构建。
- **CPU complex64 的一个形状**：64×64 @ 64×16384 为 15.6 ms，PyTorch 2.49 ms，慢 6 倍；其余形状都已持平。
- **第 3 项（显存）**：2D n = 20 求梯度时为 16.5 GiB（`659e6a47` 为 12.7 GiB，PyTorch 8.7 GiB），修复后反而更高；1D `state()` n = 26 为 7.7 GiB（PyTorch 4.6 GiB）。
- **新增观察（第 4 项）**：MPSCircuit 仍比 PyTorch 慢约 2 倍，瓶颈不在矩阵乘法，见第 4 项。



| 项目 | 版本 |
| --- | --- |
| Jittor | `Jittor/jittor` 的 `2.0-refactor` 分支，提交 [`659e6a47`](https://github.com/Jittor/jittor/commit/659e6a47f42466ba407f2d453c0d1224ba5ca0c6)，包版本 `2.0.0`，从该提交构建的 wheel |
| 对照 | PyTorch 2.5.1+cu121（独立的 conda 环境，不与 Jittor 同进程） |
| Python / NumPy | 3.11.13 / 1.26.4 |
| 节点 | Slurm 计算节点 cscg-qh04，空闲（load average 0.00），16 核，`OMP_NUM_THREADS=16` |
| GPU | RTX 4090，驱动 580.178.04，CUDA 12.2 toolkit（Jittor）/ cu121 wheel（PyTorch） |
| 编译器 | g++ 11.5.0；节点上没有 `cmake`，见第 2 项 |

所有数字都在 2026-10-15 测得，取预热 2 次后 5 次的中位数，计时前后都做设备同步。

## 问题一览

| # | 问题 | 设备 | 典型差距（Jittor ÷ PyTorch） | 端到端影响（TensorCircuit 官方基准） |
| --- | --- | --- | --- | --- |
| 1 | 复数矩阵乘法不走 cuBLAS，退回到“广播乘法 + 归约”的通用 kernel | CUDA | complex64 2048³：**43 倍** | 2D 格点 n = 20：期望值慢 15 倍、求梯度慢 30 倍；MPS 慢约 2 倍 |
| 2 | 没有 oneDNN 时，CPU 矩阵乘法退回同一个通用 kernel；复数即使有 oneDNN 也不在支持范围内 | CPU | float32 2048³：**421 倍**；complex64：110 倍 | 2D 格点 n = 20 慢 80 倍；1D `state()` n = 22 慢 9.5 倍 |
| 3 | 观察：大规模时 GPU 峰值显存高于 PyTorch | CUDA | 1D `state()` n = 26：8.7 GiB 对 4.6 GiB | — |
| 4 | 观察（2026-10-16 新增）：GPU 上 QR/SVD 经 CuPy 往返，伴随拷贝和 dtype 转换 | CUDA | MPSCircuit n = 40：约 1.8 倍 | MPS 是修复后唯一仍明显落后的场景 |

---

## 1. GPU 复数矩阵乘法不走 cuBLAS

**现象**：在 CUDA 上，float32 矩阵乘法与 PyTorch 持平，复数矩阵乘法则慢 2–43 倍，并且差距随规模扩大。

**源码位置**：`python/jittor/nn/functional/matrix.py` 中的分派表写明了这是当前设计：

```text
#: | relay                     | device | dtypes                             |
#: | cublas_matmul (2-D)       | CUDA   | both operands the same float dtype |
#: | cublas_batched_matmul     | CUDA   | both operands the same float dtype |
#: | mkl_matmul (2-D)          | CPU    | both operands float32, both dense  |
#: | mkl_batched_matmul        | CPU    | both operands float32              |
#: | broadcast * mul + reduce  | any    | everything else, complex included  |
```

`_supports_cublas` 要求 `dtype.is_float()`，而 complex64/complex128 的这个判断为 False，所以复数 `matmul`、`bmm` 以及基于它们的 `nn.tensordot` 都走最后一行的通用实现。cuBLAS 本身提供 `cublasCgemm`/`cublasZgemm`，也可以通过 `cublasGemmEx` 使用 `CUDA_C_32F`/`CUDA_C_64F`。

**复现**（`bench_matmul.py`；用法：`python bench_matmul.py jittor|torch cpu|cuda`，两个框架分别在各自的环境中运行）：

```python
"""Matrix-multiply throughput, Jittor or PyTorch, one framework per process.

python bench_matmul.py jittor|torch cpu|cuda
"""
import sys
import time

import numpy as np

framework, device = sys.argv[1], sys.argv[2]
SIZES = [(4, 4, 2**20), (64, 64, 2**14), (1024, 1024, 1024), (2048, 2048, 2048)]
DTYPES = ["float32", "complex64", "complex128"]

if framework == "jittor":
    import jittor as jt

    jt.flags.use_cuda = int(device == "cuda")

    def tensor(array):
        return jt.array(array, dtype=str(array.dtype))

    def matmul(a, b):
        return jt.matmul(a, b)

    def sync(x):
        x.sync()
        jt.sync_all(True)

else:
    import torch

    def tensor(array):
        return torch.tensor(array, device="cuda" if device == "cuda" else "cpu")

    def matmul(a, b):
        return a @ b

    def sync(x):
        if device == "cuda":
            torch.cuda.synchronize()


rng = np.random.default_rng(0)
for dtype in DTYPES:
    for m, k, n in SIZES:
        def sample(rows, cols):
            x = rng.normal(size=(rows, cols))
            if dtype.startswith("complex"):
                x = x + 1j * rng.normal(size=(rows, cols))
            return x.astype(dtype)

        a, b = tensor(sample(m, k)), tensor(sample(k, n))
        sync(a)
        sync(b)
        for _ in range(2):
            sync(matmul(a, b))
        times = []
        for _ in range(5):
            start = time.perf_counter()
            sync(matmul(a, b))
            times.append(time.perf_counter() - start)
        print(f"{framework:6s} {device:4s} {dtype:10s} {m}x{k} @ {k}x{n}: {np.median(times) * 1e3:10.3f} ms", flush=True)
```

**CUDA 结果**（ms，括号内为 Jittor ÷ PyTorch）：

| 形状 | float32 Jittor / PyTorch | complex64 Jittor / PyTorch | complex128 Jittor / PyTorch |
| --- | --- | --- | --- |
| 4×4 @ 4×1048576 | 0.068 / 0.039（1.7） | 0.207 / 0.118（1.8） | 0.476 / 2.148（0.22） |
| 64×64 @ 64×16384 | 0.045 / 0.019（2.4） | 0.285 / 0.039（7.3） | 0.795 / 0.507（1.6） |
| 1024³ | 0.082 / 0.056（1.5） | 3.684 / 0.191（**19**） | 11.57 / 7.634（1.5） |
| 2048³ | 0.363 / 0.333（1.1） | 60.39 / 1.389（**43**） | 117.7 / 54.89（2.1） |

RTX 4090 的 FP64 算力很低，所以 complex128 的差距被硬件掩盖，只有约 2 倍；在 FP64 更强的数据中心 GPU 上，差距预计会接近 complex64 的水平（未验证）。

**影响**：量子线路模拟中，张量收缩基本都是复数矩阵乘法。
- 1D 线路的收缩维度只有 2–4，几乎不受影响：在 GPU 上，Jittor 后端反而比 PyTorch 快 20%–50%；
- 2D 格点和 MPS 的收缩维度大：TensorCircuit 官方基准中，2D 格点 n = 20 的期望值慢 15 倍、求梯度慢 30 倍，MPSCircuit 慢 1.7–2.1 倍。

**期望**：complex64/complex128 的 `matmul`、`bmm`、`nn.tensordot` 在 CUDA 上使用 cuBLAS，与 PyTorch 相差不超过 2 倍。

---

## 2. CPU 矩阵乘法退回通用 kernel

**现象**：在 CPU 上，Jittor 的矩阵乘法比 PyTorch（MKL）慢 10–420 倍，而且耗时几乎与数据类型无关，这是通用 kernel 的特征。

**原因**：
- **float32**：只有 oneDNN 可用时才走 `mkl_matmul`。这个节点上没有 `cmake`，Jittor 在导入时警告并回退：

  ```text
  [w compile_extern.py:177] use_mkl is on, but oneDNN v3 is not installed and cannot be built here: building it requires cmake, which is not on PATH. CPU matmul and convolution use Jittor's generic kernels. Install cmake, or set JT_BUILD_MKL_INCLUDE_PATH/JT_BUILD_MKL_LIB_PATH, to enable oneDNN; set use_mkl=0 to silence this warning.
  ```
- **complex64/complex128（以及 float64）**：按第 1 项中的分派表，即使 oneDNN 可用，CPU 上也只有 float32 走 oneDNN，复数始终走通用 kernel。

**复现**：用第 1 项的 `bench_matmul.py`，参数换成 `cpu`；在空闲节点上运行，`OMP_NUM_THREADS=16`。

**CPU 结果**（ms，括号内为 Jittor ÷ PyTorch）：

| 形状 | float32 Jittor / PyTorch | complex64 Jittor / PyTorch | complex128 Jittor / PyTorch |
| --- | --- | --- | --- |
| 4×4 @ 4×1048576 | 98.8 / 2.22（44） | 99.3 / 4.30（23） | 100.4 / 10.8（9.3） |
| 64×64 @ 64×16384 | 41.0 / 1.10（37） | 41.1 / 2.41（17） | 41.3 / 3.26（13） |
| 1024³ | 654.7 / 2.30（285） | 657.0 / 7.19（91） | 657.4 / 14.6（45） |
| 2048³ | 6282 / 14.9（**421**） | 6123 / 55.7（**110**） | 6130 / 116.7（53） |

**端到端证据**：在 TensorCircuit 1D 线路 n = 22 的 `state()` 中，`jt.profile_scope` 显示 97% 的算子时间（415 ms，106 次调用）花在融合的 `binary.multiply`（`DIM=3`）+ `reduce.add` kernel 上，也就是通用矩阵乘法。官方基准中，CPU 上 2D 格点 n = 20 的期望值每次 167 s，PyTorch 只需 2.1 s（80 倍）；求梯度的版本整次运行超过 900 s。

**期望**：
- **复数**：CPU 上的复数矩阵乘法使用 BLAS（`cgemm`/`zgemm`）或等价的分块实现；
- **float32**：在没有 cmake 的环境中能用上 oneDNN，例如提供预编译的 oneDNN，或者把 MKL/OpenBLAS 作为退路；
- **通用 kernel**：至少达到朴素分块矩阵乘法的水平。目前 2048³ 的 float32 要 6.3 s，约 2.7 GFLOP/s。

---

## 3. 观察：大规模时 GPU 峰值显存较高（根因未确认）

TensorCircuit 官方基准中，按 `nvidia-smi` 对每个进程采样（包含各自分配器的缓存）：

| 场景 | Jittor | PyTorch |
| --- | --- | --- |
| 1D `state()`，n = 24 | 2.7 GiB | 2.0 GiB |
| 1D `state()`，n = 26 | 8.7 GiB | 4.6 GiB |
| 2D 格点 n = 20 期望值 | 7.4 GiB | 6.0 GiB |
| 2D 格点 n = 20 求梯度 | 12.7 GiB | 8.7 GiB |

n = 26 时的状态向量（complex64）只有 512 MiB。差距可能来自分配器的缓存策略，也可能来自中间张量的生命周期，尚未区分。

---

## 4. 观察：GPU 上 QR/SVD 经 CuPy 往返（根因未完全确认）

**场景**：TensorCircuit 官方基准的 MPSCircuit（n = 40、χ = 64，只求期望值），在 `7512faf8b` 上仍比 PyTorch 慢约 1.8 倍。

**GPU 上一次调用的分析**（`jt.profile_scope` 与 cProfile）：
- 墙钟 729 ms，Jittor 算子时间只有 56 ms，共 6361 次 kernel 启动；
- `jt.linalg.qr`/`svd` 在 CUDA 上通过 CuPy 调用 cusolver。按 tottime：`cungqr` 36 ms（764 次）、`cgesvd` 33 ms（117 次）、`copyto` 34 ms（1879 次）、`astype` 26 ms（2760 次），合计约 130 ms，主要是数据拷贝和 dtype 转换；
- 另有 126 ms 是**插件**每次 QR 后的一次 `.item()` 主机同步（秩亏检测），与 Jittor 无关；
- 其余是 TensorNetwork/TensorCircuit 的 Python 开销，两个后端都有。

CPU 上 QR 走 NumPy（`linalg/decompositions.py` 的 `forward_code`），Jittor 算子时间只有 4 ms，墙钟 423 ms 主要是 Python 和逐算子开销。

**建议**：小矩阵的 QR/SVD 改为直接调用 cusolver，或者批量调用，避免每次都经过 CuPy 往返和 dtype 转换。这个判断基于 profile 结果，还没有做独立的对照实验。

**复现**：需要 TensorCircuit-NG 与本插件。用 `benchmarks/run_official.py` 运行：

```bash
python benchmarks/run_official.py --record r.json --values r.npz -- \
    -backend jittor -gpu 1 -n 40 -nlayer 3 -circuit_type mpscircuit -bond_dim 64 \
    -operation exps -jit_compile 0
```

然后在同一函数上执行 `jt.profile_scope`。

## 附：相关但影响较小的问题

**JIT 预热与编译开销**：在空闲节点 qh04、16 线程、热缓存的条件下：
- TensorCircuit 1D 线路期望值（n = 10，CPU）：两个进程中的逐次耗时都是 119、84、34、34、33、30、30 ms，前两次比稳态慢 2.5–4 倍；
- 带振幅阻尼噪声并求梯度：两个进程中的逐次耗时分别为 1493、2145、1434、834、849、884、1812 ms 和 1477、2074、1424、848、905、917、1008 ms。噪声线路每次的图结构可能不同，因此波动约 2 倍。
- 只依赖 jittor/numpy 的小线路（`repro_first_call.py`，见下）：
  - 冷缓存时，第一次调用 CPU 为 1.9 s、GPU 为 18.8 s（主要是 nvcc 编译）；
  - 热缓存时，第一次调用为 88 / 183 ms；
  - 之后为 10–14 ms。

这属于 JIT 的固有开销，影响不大。需要说明的是，我们最初在一台负载约 150 的登录节点上测到过“第二次调用约 1 s”和“噪声线路 9–24 s 的尖峰”，在空闲节点上都没有复现，因此不作为问题提交。

`repro_first_call.py`（用法：`python repro_first_call.py cpu|cuda`；先用一个空的 `JITTOR_HOME` 运行一次得到冷缓存数据，再运行一次得到热缓存数据）：

```python
"""Per-process cost of the first call of a small complex circuit, cold vs warm cache."""
import sys
import time

import numpy as np
import jittor as jt

jt.flags.use_cuda = int(sys.argv[1] == "cuda")
N, LAYERS = 10, 3


def apply_1q(state, gate, q):
    # state: (2,)*N complex; contract gate[i, j] with axis q, move it back.
    out = jt.nn.tensordot(gate, state, dims=([1], [q]))
    perm = list(range(1, q + 1)) + [0] + list(range(q + 1, N))
    return out.permute(*perm)


def circuit(params):
    state = jt.zeros((2 ** N,), dtype="complex64")
    state = state + jt.array(np.eye(1, 2 ** N, dtype="complex64")[0], dtype="complex64")
    state = state.reshape((2,) * N)
    for layer in range(LAYERS):
        for q in range(N):
            c = jt.cos(params[layer, q] / 2).cast("complex64")
            s = jt.sin(params[layer, q] / 2).cast("complex64")
            rx = jt.stack([jt.stack([c, -1j * s]), jt.stack([-1j * s, c])])
            state = apply_1q(state, rx, q)
    probs = (state * state.conj()).real
    z0 = jt.array(np.array([1.0, -1.0], "float32")).reshape((2,) + (1,) * (N - 1))
    return (probs * z0).sum()


params = jt.array(np.random.default_rng(0).uniform(0, 2 * np.pi, (LAYERS, N)).astype("float32"))
for call in range(1, 6):
    t = time.perf_counter()
    value = circuit(params)
    value.sync()
    jt.sync_all(True)
    print(f"{sys.argv[1]} call {call}: {(time.perf_counter() - t) * 1e3:8.1f} ms  value={value.item():.6f}", flush=True)
```

**高负载机器上的 OpenMP 超订**：输出达到约 2^15 个元素后，CPU kernel 按全部核心数启动 OpenMP 线程。在一台 128 核、load average 约 150 的共享机器上，每次调用多出约 0.5 s；设置 `OMP_NUM_THREADS ≤ 32` 后降到 1 ms 以下。这与第 2 项无关（第 2 项的数据来自空闲节点）。复现和数据见 [`jittor-core-gaps.md`](jittor-core-gaps.md) §3.11。

## 端到端复现方式

插件仓库提供了基于 TensorCircuit-NG 官方 `benchmarks/scripts_v2` 的对比工具，测试内容与官方完全相同。

| 文件 | 作用 |
| --- | --- |
| `benchmarks/run_official.py` | 启用 Jittor、设备同步、GPU 放置断言、只比 eager、逐次计时 |
| `benchmarks/grid.py` | 参数网格 |
| `benchmarks/compare.py` | 交叉校验与汇总 |
| `benchmarks/slurm/` | Slurm 作业 |

步骤：

```bash
# 两个独立环境：jittor_tensorcircuit（Jittor 2.0.0 + TC 源码 + 插件）
#               torch_tensorcircuit_perf（PyTorch 2.5.1+cu121 + TC 源码）
python benchmarks/grid.py --device cuda --dimension circuit2d --rounds 2 --out RUN_DIR
python benchmarks/compare.py RUN_DIR
```

2026-10-15 的完整结果、方法说明和原始记录位置见 [`performance-comparison.md`](performance-comparison.md)。

## 验证范围说明

- 第 1、2 项的表格都来自上面的脚本，2026-10-15 在 cscg-qh04（空闲）上按原样运行得到。Jittor 与 PyTorch 在不同进程、不同 conda 环境中运行。
- 第 1 项关于数据中心 GPU 的推断没有验证过。
- 第 2 项中，在装有 cmake 的环境里 oneDNN 对 float32 的改善没有验证过。
- 第 3、4 项和附录中的预热数据是观察结果，根因尚未确认。
- 状态更新中的数字在 2026-10-16 测得，Jittor 为 `514flowey/jittor` 的 `refactor-2.0@7512faf8b`。
