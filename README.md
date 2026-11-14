# jittor-tensorcircuit

为 TensorCircuit-NG 提供 Jittor 后端，在 CPU 或 CUDA 上构建量子线路、计算期望值并进行自动微分。
插件实现 TensorCircuit/TensorNetwork 的后端接口，沿用原有的 `Circuit`、`DMCircuit`、`MPSCircuit` 和 `U1Circuit`。

## 安装

`v0.1.0b1` 通过 GitHub 预发布分发。请按[安装指南](docs/installation.md)准备固定版本的
Jittor 2.0.0、TensorCircuit-NG 和插件 wheel；不要仅按包版本号替换已经验收的源码依赖。
开发安装与 CUDA 配置也在该指南中。

源码分支包含尚未进入该 wheel 的优化。发行版的依赖与验收范围见
[v0.1.0b1 发布说明](docs/releases/0.1.0b1.md)，源码状态见[开发计划](docs/development-plan.md)。
开发分支的新依赖组合已通过所选 CPU/CUDA 重点测试；这不等于全套、wheel 或新性能验收，
范围见[本轮报告](docs/results/2026-11-14-upstream-sync/README.md)。

## 快速上手

完成安装后，在插件源码包或 checkout 根目录选择 CPU profile：

```bash
export JT_BUILD_USE_MKL=0
source scripts/activate_cpu.sh
```

在新的 Python 进程中注册后端，并计算一个单比特线路的期望值和梯度：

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
print(K.numpy(value))     # 约 0.980067，即 cos(0.2)
print(K.numpy(gradient))  # 约 -0.198669，即 -sin(0.2)
```

也可以直接运行仓库中的两比特示例：`python example.py`。
CUDA 配置必须在首次导入 Jittor 前完成，见[安装指南](docs/installation.md#cuda)。

## 支持范围

基础 eager complex64 CPU/CUDA beta 已通过声明范围内的功能验收：

- 四类线路的基础构建、运行、期望值、一阶梯度、测量和采样。
- MPS 最大 bond rank、绝对/相对误差截断，以及稳定 rank 区间的梯度。
- 多参数与 pytree 求导、基础 SGD/Adam 适配、可复现随机状态及真实设备迁移。

这不等于全 API 或完整 complex128 支持，也不代表性能已经全面对齐 PyTorch。
`jit` 默认执行 eager 函数；`vmap/vvag` 默认使用循环，原生批处理需显式选择。
随机状态默认使用 NumPy Generator，原生设备 RNG 为实验性选项。
高阶求导、稀疏批处理和 DLPack 布局/stream 等仍有边界，使用前请查阅
[使用指南](docs/usage.md)和[能力矩阵](docs/backend-capabilities.md)。

## 文档

- [安装与环境配置](docs/installation.md)
- [自动微分、批处理、随机状态及使用边界](docs/usage.md)
- [后端能力矩阵](docs/backend-capabilities.md)
- [开发计划与验证方法](docs/development-plan.md)
- [性能结果与优化方向](docs/performance.md)
- [尚未解决的 Jittor 核心问题](docs/jittor-core-gaps.md)

## 许可证

[Apache-2.0](LICENSE)
