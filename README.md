# jittor-tensorcircuit

TensorCircuit-NG 的 Jittor 后端插件。

## 安装

在 Python 环境中执行以下命令，安装插件及其固定版本的 Jittor 和
`tensorcircuit-ng` 依赖：

```bash
pip install -e .
```

Jittor 的仓库地址和固定 commit 配置在 `requirements/jittor.txt` 中；当前 commit
来自 `master` 分支。更新该文件中的 commit 即可切换到其他版本。

## 使用

```python
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jtc.enable()
K = tc.set_backend("jittor")
```
