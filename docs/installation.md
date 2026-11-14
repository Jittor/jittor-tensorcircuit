# 安装与环境配置

本指南区分发行版使用的 Jittor 2.0.0 与开发验证使用的 Jittor 2.0.2 固定源码。插件可以选择
已发布的 beta wheel 或开发源码；两种方式不要混作同一次安装验收。
发行版与历史完整验收环境为 Linux、Python 3.11.13，其他平台和解释器版本尚未完整验收。
当前开发组合仅完成有限重点复验，尚未完成新组合的全量或 wheel 安装验收。

## 准备发行版固定依赖

需要 Git、uv 和可用的 C++ 编译工具链。以下命令在新的工作目录执行，
保留 `.venv`、`jittor`、`tensorcircuit-ng` 和插件目录并列。
本节用于安装 `v0.1.0b1`；开发源码请直接使用下方独立的开发安装步骤：

```bash
uv venv --python 3.11.13 .venv
git clone https://github.com/Jittor/jittor.git jittor
git -C jittor checkout --detach 659e6a47f42466ba407f2d453c0d1224ba5ca0c6
git clone https://github.com/tensorcircuit/tensorcircuit-ng.git tensorcircuit-ng
git -C tensorcircuit-ng checkout --detach e606e50b3b692315ea67f8c9da0378094570e77c

uv pip install --python .venv/bin/python \
  --config-setting editable_mode=compat -e ./jittor 'numpy==1.26.4'
uv pip install --python .venv/bin/python -e ./tensorcircuit-ng \
  'tensornetwork-ng==0.5.1' 'scipy==1.17.1' 'networkx==3.6.1' \
  'cotengra==0.8.2' 'autoray==0.11.0'
```

核心使用 `editable_mode=compat`，避免可选兼容包产生 namespace 遮蔽。
相同 metadata 版本号不保证源码相同；不要让安装器替换上述固定依赖。
下面选择一种插件安装方式。

## 安装 beta wheel

使用 GitHub CLI 下载 `v0.1.0b1` 的 wheel、源码包和校验文件。
如仓库要求访问权限，先通过 `gh auth login` 登录有读取权限的账号；不要在聊天或日志中粘贴 token。

```bash
gh release download v0.1.0b1 --repo Jittor/jittor-tensorcircuit \
  --pattern '*.whl' --pattern '*.tar.gz' --pattern 'SHA256SUMS' --dir dist
(cd dist && sha256sum -c SHA256SUMS)
uv pip install --python .venv/bin/python \
  ./dist/jittor_tensorcircuit-0.1.0b1-py3-none-any.whl
uv pip check --python .venv/bin/python
tar -xzf dist/jittor_tensorcircuit-0.1.0b1.tar.gz
cd jittor_tensorcircuit-0.1.0b1
```

源码包用于提供 profile、示例和测试，不会覆盖已安装的 wheel。
该 wheel 不包含发布后的插件优化；发布时的验收边界见[版本说明](releases/0.1.0b1.md)。

## 开发安装

如果需要修改插件或使用源码优化，在新的独立开发目录执行以下命令，
不要先安装上方发行版的旧依赖组合。当前 P3 开发验证固定于
`514flowey/jittor:quantum-core-compat@c23193fd7`（2.0.2）、
TensorCircuit-NG `85b41063`（1.10.0）及 TensorNetwork-NG 0.5.4。
这是尚在重点复验的源码组合，与发布 wheel 的依赖和验收分开：

```bash
uv venv --python 3.11.13 .venv
git clone --branch quantum-core-compat https://github.com/514flowey/jittor.git jittor
git -C jittor checkout --detach c23193fd7e287706012b82e90ef56e68280805d1
git clone https://github.com/tensorcircuit/tensorcircuit-ng.git tensorcircuit-ng
git -C tensorcircuit-ng checkout --detach 85b410631164907fa8be88f94720a5a4f677e97f
uv pip install --python .venv/bin/python \
  --config-setting editable_mode=compat -e ./jittor 'numpy==1.26.4'
uv pip install --python .venv/bin/python -e ./tensorcircuit-ng \
  'tensornetwork-ng==0.5.4'
git clone --branch xiahzuo/jittor-backend-p3 \
  https://github.com/Jittor/jittor-tensorcircuit.git jittor-tensorcircuit
uv pip install --python .venv/bin/python -e './jittor-tensorcircuit[dev]'
uv pip check --python .venv/bin/python
cd jittor-tensorcircuit
```

分支会继续变化，实际执行前记录 `git rev-parse HEAD` 及未提交改动；完整回归的精确源码记录见
[开发计划](development-plan.md#固定基线)。源码优化验证不能代替新 wheel 的安装验收。
已有未提交修改的核心 checkout 不应直接切换；使用独立 worktree 和虚拟环境，
并核对 `jittor.__file__`、`tensorcircuit.__file__` 指向选定源码及实际 TensorNetwork-NG
版本。其余解析到的依赖、编译器和 CUDA 栈也应随验证记录保存，不能仅凭上述
源码版本或安装成功沿用历史环境的通过结论。

## CPU

从插件源码包或 checkout 根目录执行，确保 `../.venv/bin/activate` 存在：

```bash
unset PYTHONPATH
export JT_BUILD_USE_MKL=0
source scripts/activate_cpu.sh
python example.py
```

该配置使用独立 CPU JIT 缓存并禁用 nvcc；`JT_BUILD_USE_MKL=0` 与已有验收和性能
基线一致，不代表启用 MKL 的配置也已验收。新核心另有 CPU BLAS 路径：开发性能
验证在首次导入前设置 `JT_BUILD_USE_BLAS=1`，不能把禁用 MKL 理解为禁用所有 BLAS。
线程数、BLAS 配置及实际 dispatch 应随性能结果一起记录。
若 Jittor 首次导入明确提示编译完成后
重启进程，按提示重跑命令；首次退出不算示例或测试通过。

## CUDA

需要可用 NVIDIA 驱动，以及已配置的 CUDA 12.2/cuDNN 8 toolkit。
Jittor 2.0 不会在首次导入时自动下载 CUDA。先在插件根目录安装 GPU 依赖，
再将 `JTTC_CUDA_ROOT` 替换为本机 toolkit 路径：

```bash
uv pip install --python ../.venv/bin/python 'cupy-cuda12x==13.6.0'
export JTTC_CUDA_ROOT=/path/to/cuda12.2_cudnn8_linux
export JT_BUILD_USE_MKL=0
unset PYTHONPATH
source scripts/activate_gpu_jtcuda.sh
python scripts/gpu_smoke.py
```

GPU profile 统一 `JT_BUILD_NVCC_PATH`、`CUDA_PATH` 和动态库路径，避免 Jittor 与
CuPy 加载不同版本的 cuBLAS/cuSOLVER。不要仅指定 nvcc 而混用系统动态库。
在新 Python 进程中，创建任何张量前启用 CUDA：

```python
import jittor as jt

jt.flags.use_cuda = 1
# 随后执行 README 中的后端注册与线路示例。
```

必须在首次 `import jittor` 前选择 profile；切换 profile 后启动新进程。
CPU/CUDA 的首次 JIT 编译串行进行。缓存位置可用 `JTTC_CACHE_BASE` 覆盖，
不要让不同 profile 共用同一编译目录。
`activate_gpu_system_smoke.sh` 只检查本机 CUDA 编译器，不代表完整 GPU 依赖已经就绪。

## 运行测试

开发安装已经包含 pytest。wheel 使用者如需运行源码包测试，先安装
`uv pip install --python ../.venv/bin/python 'pytest==7.4.4'`。
PyTorch oracle 使用独立环境，不能安装到 Jittor 主环境：

```bash
bash scripts/setup_torch_reference.sh
source scripts/activate_cpu.sh
python -m pytest -q tests/test_plugin.py --jittor-device=cpu
```

完整回归、能力矩阵和静态检查见[开发计划](development-plan.md#验证与维护)；
缺少 oracle 或 CUDA 导致的 skip 不能作为对应能力通过。
