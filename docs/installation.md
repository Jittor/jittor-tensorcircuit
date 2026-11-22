# 安装与环境配置

以下步骤适用于 Linux 源码安装。请准备 Git、uv 和 C++ 编译工具链，并将本仓库与依赖仓库放在同一个父目录下。

## 源码安装

本文使用 Python 3.11.13、Jittor 2.0.2、TensorCircuit-NG 1.10.0 和 TensorNetwork-NG 0.5.4。在 `jittor-tensorcircuit` 根目录执行以下命令。

```bash
cd ..
uv venv --python 3.11.13 .venv
git clone --branch quantum-core-compat https://github.com/514flowey/jittor.git jittor
git -C jittor checkout --detach 4f48361fb316f1eed5d387afaa2b95d7dbc36bce
git clone https://github.com/tensorcircuit/tensorcircuit-ng.git tensorcircuit-ng
git -C tensorcircuit-ng checkout --detach 85b410631164907fa8be88f94720a5a4f677e97f

uv pip install --python .venv/bin/python \
  --config-setting editable_mode=compat -e ./jittor 'numpy==1.26.4'
uv pip install --python .venv/bin/python \
  -e ./tensorcircuit-ng 'tensornetwork-ng==0.5.4' -e ./jittor-tensorcircuit
uv pip check --python .venv/bin/python
cd jittor-tensorcircuit
```

## CPU

在仓库根目录选择 CPU 环境，运行两比特求导示例。

```bash
unset PYTHONPATH
export JT_BUILD_USE_MKL=0
source scripts/activate_cpu.sh
python example.py
```

## CUDA

请准备 NVIDIA 驱动、CUDA 12.2 和 cuDNN 8。在仓库根目录安装 CuPy，将 `JTTC_CUDA_ROOT` 指向本机工具链。

```bash
uv pip install --python ../.venv/bin/python 'cupy-cuda12x==13.6.0'
unset PYTHONPATH
export JTTC_CUDA_ROOT=/path/to/cuda12.2_cudnn8_linux
export JT_BUILD_USE_MKL=0
source scripts/activate_gpu_jtcuda.sh
python scripts/gpu_smoke.py
```

在新的 Python 进程中，先设置 `jt.flags.use_cuda = 1`，再创建张量或运行 [README 的示例](../README.md)。

```python
import jittor as jt

jt.flags.use_cuda = 1
```

CPU 和 CUDA 脚本使用各自的 JIT 缓存。设置 `JTTC_CACHE_BASE` 可以调整缓存的父目录。Jittor 首次导入后若提示重启进程，请在编译完成后重新运行原命令。

## 测试

在启用 CPU 环境后安装 pytest，运行插件测试。

```bash
uv pip install --python ../.venv/bin/python 'pytest==7.4.4'
python -m pytest -q tests/test_plugin.py --jittor-device=cpu
```

使用 `bash scripts/setup_torch_reference.sh` 创建独立的 PyTorch 环境，以运行参考对比测试。CUDA 测试使用 `--jittor-device=cuda`。

## 预发布版

GitHub 预发布版 `v0.1.0b1` 使用 Jittor 2.0.0。固定依赖、wheel 下载和校验命令见 [v0.1.0b1 发布说明](https://github.com/Jittor/jittor-tensorcircuit/blob/v0.1.0b1/docs/releases/0.1.0b1.md)。
