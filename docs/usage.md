# 使用指南

先配置 [CPU 或 CUDA 环境](installation.md)，再按 [README](../README.md) 注册后端并运行示例。以下代码沿用示例中的 `K`、`np` 和 `energy`。

## 自动微分

`K.grad` 和 `K.value_and_grad` 接收返回实标量的函数。量子线路的实期望值可以用 `K.real` 取得。插件支持多参数和 pytree 的一阶求导。

`K.jit` 默认使用 eager 执行。常用算子的支持情况见[后端能力矩阵](backend-capabilities.md)。

## 批处理

`K.vmap` 和 `K.vvag` 默认逐样本执行。对已有批处理规则的确定性算子，可以设置 `native=True`，让 Jittor 执行原生批处理。

```python
def loss(row):
    return K.sum(row * row)

batch = K.ones((4, 3), dtype="float32")
values = K.vmap(loss, native=True)(batch)
values, gradients = K.vvag(loss, native=True)(batch)
```

`K.vvag` 返回逐样本的函数值和映射参数的梯度，并累加共享参数在各样本上的梯度。原生批处理遇到缺少规则的算子会报错，此时可以用默认模式处理这些算子。

## 训练步回放

`K.capture_step` 适用于在函数内部完成求导的确定性训练步。每步变化的数值由张量参数传入。回放输入可使用 Jittor 张量、不可变的 Python 标量及包含这些值的普通列表、元组和字典。

```python
step = K.capture_step(K.value_and_grad(energy), record=False)
try:
    for angle in (0.2, 0.3, 0.4):
        theta = K.convert_to_tensor(np.asarray(angle, dtype=np.float32))
        value, gradient = step(theta)
        print(K.numpy(value), K.numpy(gradient))
finally:
    step.invalidate()
```

在 CUDA 上设置 `record=True` 可尝试录制 CUDA Graph。执行后检查 `step.stats["graph"]` 确认录制状态，`step.refused` 表示该训练步回到了 eager 执行。随机状态更新使用 eager，Python 副作用只在实际执行 Python 函数时发生。回放输出用于直接读取或更新参数，外部求导不受支持。

## 随机状态与设备

`K.set_random_state(seed)` 默认使用 NumPy 的 `Generator`。传入 `get_only=True` 可以创建独立状态。设置 `native=True` 可使用绑定到当前设备的 Jittor 随机状态，并通过 `get_state()` 和 `set_state()` 在原设备上保存与恢复。

用 `K.device_move` 显式迁移张量。检查实际驻留设备时，先同步张量，再调用 `K.device`。DLPack 导出要求输入连续，非连续张量可先调用 `.contiguous()`。
