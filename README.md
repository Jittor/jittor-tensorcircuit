# jittor-tensorcircuit

TensorCircuit-NG 的 Jittor 后端插件。

## 安装

在同时安装了专用 Jittor 和 `tensorcircuit-ng` 的 Python 环境中执行：

```bash
pip install -e .
```

注意，jittor需要安装我们指定的1.3.11.1a版本，以支持复数数据类型。

## 使用

```python
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jtc.enable()
K = tc.set_backend("jittor")
```
