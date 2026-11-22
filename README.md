# jittor-tensorcircuit

jittor-tensorcircuit 为 [TensorCircuit-NG](https://github.com/tensorcircuit/tensorcircuit-ng) 提供 Jittor（计图）后端。插件支持在 CPU 和 NVIDIA CUDA 上运行量子线路、计算期望值和梯度，以及测量和采样。用户可以直接使用 TensorCircuit 的 `Circuit`、`DMCircuit`、`MPSCircuit` 和 `U1Circuit`。

## 安装

源码开发环境使用 Linux 和 Python 3.11。按[安装指南](docs/installation.md)配置固定版本的 Jittor、TensorCircuit-NG 和 TensorNetwork-NG，再选择 CPU 或 CUDA。

## 快速上手

调用 `jtc.enable()` 注册后端，再用 `tc.set_backend("jittor")` 启用它。以下示例计算单比特旋转线路的 Z 期望值及其梯度。

```python
import numpy as np
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jtc.enable()
K = tc.set_backend("jittor")
tc.set_dtype("complex64")


def energy(theta):
    circuit = tc.Circuit(1)
    circuit.rx(0, theta=theta)
    return K.real(circuit.expectation_ps(z=[0]))


theta = K.convert_to_tensor(np.asarray(0.2, dtype=np.float32))
value, gradient = K.value_and_grad(energy)(theta)
print(K.numpy(value))  # 约 0.980067
print(K.numpy(gradient))  # 约 -0.198669
```

运行 `python example.py` 可查看两比特示例。批处理、随机数和训练步回放见[使用指南](docs/usage.md)。

## GPU 性能

2026 年 11 月，评测在单张 NVIDIA L20Z（80 GB）上使用 `complex64` 比较了 TensorCircuit-NG 的 Jittor、PyTorch、JAX 和 TensorFlow 后端。

![TFIM VQE 能量和梯度的单次调用耗时](docs/performance/figures/fig1_vqe_vag_scaling.png)

| 工作负载 | Jittor | 对照 |
| --- | --- | --- |
| 20 比特 TFIM VQE 能量和梯度，4 层 | eager 0.158 秒 | PyTorch eager 0.258 秒 |
| 24 比特稀疏哈密顿量 VQE 能量和梯度，4 层 | eager 0.136 秒 | PyTorch eager 0.624 秒 |
| 18 比特 TFIM VQE 梯度下降，4 层，100 步 | CUDA Graph 4.71 秒 | JAX jit 13.01 秒，PyTorch eager 25.87 秒 |

前两行是预热后单次调用耗时的中位数，最后一行是包含首步的训练总耗时。完整的[评测方法、图表与数据](docs/performance.md)涵盖批量梯度、冷缓存、最大比特数、采样和噪声线路。

## 仓库目录

| 路径 | 内容 |
| --- | --- |
| [`src/jittor_tensorcircuit/`](src/jittor_tensorcircuit/) | 插件源码 |
| [`tests/`](tests/) | 功能回归和跨后端测试 |
| [`scripts/`](scripts/) | CPU/CUDA 环境配置和 GPU 冒烟测试 |
| [`tools/performance/`](tools/performance/) | 性能测试与分析工具 |
| [`docs/`](docs/) | 安装、使用、[后端能力矩阵](docs/backend-capabilities.md)和 GPU 评测 |

## 许可证

[Apache-2.0](LICENSE)
