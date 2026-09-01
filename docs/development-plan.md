# Jittor TensorCircuit 完整后端开发规划

状态：P0 已完成，P1/P2 接口持续补齐

日期：2026-09-01
目标基线：TensorCircuit-NG 1.8.0、TensorNetwork-NG 0.5.1、`514flowey/jittor@cc63603b`

## 1. 结论摘要

当前实现已经能在 CPU 和 GPU 的 `complex64`、eager 模式下运行基础线路、期望值和一阶梯度，并已接入原生 `complex128`、DLPack、复数 JVP、真实设备迁移及 COO/CSR 稀疏路径，但还不是完整 TensorCircuit 后端。正式 GPU 运行环境仍使用 Jittor CUDA 12.2 + cuDNN 8 隔离包，源码临时固定到 `514flowey/jittor` 的上述提交。

长期目标需要同时推进两条线：

1. 接口兼容线：在 `jittor-tensorcircuit` 插件中覆盖 TensorNetwork 和 TensorCircuit 后端接口，并对齐 PyTorchBackend 的可观察语义与测试。
2. 原生能力线：在 Jittor 核心补齐插件无法实现的 dtype、复数自动微分、线性代数、批处理变换和稀疏内核能力。

核心验收问题不是“是否存在同名方法”，而是每个方法是否具备明确的数值、dtype、shape、device、自动微分和失败语义。不能把 host NumPy 回退、Python 循环或静默 no-op 误报为原生高性能支持。

## 2. “对标 PyTorchBackend”的定义

完整后端分为两个验收等级。

- Level A：对标当前 PyTorchBackend 实际支持的能力和测试，这是第一目标。
- Level B：覆盖完整 `ExtendedBackend` 公共契约，包括 PyTorchBackend 自身尚未实现的 `schur`、`special_jv` 等能力。

必须先完成 Level A，再推进 Level B，避免把“对标 PyTorch”和“完整公共契约”混成不可判定的目标。

### 2.1 接口兼容

- TensorNetwork `AbstractBackend` 和 TensorCircuit `ExtendedBackend` 的公开路径都有实现。
- 对 PyTorchBackend 已支持的行为，JittorBackend 通过相同的 TensorCircuit 测试或等价差分测试。
- 不支持的能力必须 fail-fast，并给出稳定、可测试的错误类型和说明。
- CPU 和 GPU 的数值、shape、dtype 与梯度结果在声明的容差内一致。
- `complex64` 是完整回归的第一阶段强保证 dtype；`complex128` 已接入，仍需逐组扩展 CPU/CUDA 差分覆盖。

### 2.2 原生能力对标

- 不依赖 NumPy host round-trip 完成常用线性代数或稀疏计算。
- `vmap` 不是逐样本 Python 循环。
- complex 自动微分覆盖一阶 VJP、JVP 和需要的二阶路径。
- GPU 设备迁移、随机数、线性代数与稀疏计算有真实设备语义。
- 性能基准至少覆盖线路前向、VQE value-and-grad、batched evaluation 和典型 Hamiltonian 期望值。

TensorCircuit 文档强调的核心变换是 AD、JIT 和 VMAP；PyTorchBackend 的 `jit` 默认同样是 no-op，只有显式 `jit_compile=True` 才尝试 `torch.compile`。因此 JittorBackend 可以先把 no-op `jit` 定义为兼容行为，但必须单独记录它不等价于函数级编译变换。

## 3. 当前基线

已经验证：

- 插件同时注册 TensorCircuit 和 TensorNetwork 两个 backend factory。
- Bell 态前向结果正确。
- 两比特 RX/RZ 线路期望值正确。
- `value_and_grad` 一阶梯度与解析结果一致。
- 插件当前 27 项 CPU 测试通过，其中 4 项是隔离进程的 PyTorch 差分测试。
- 本轮新增的 9 组 native-op 定向测试在官方 CUDA profile 下全部通过，无 failure、error 或 skip。
- Jittor 0-D 专项测试在 CPU、CUDA 各 6 项通过；CPU 原生 complex64、
  复数线性代数和 gradfunctional 合计 36 项通过。
- 官方 CUDA 12.2 + cuDNN 8 profile 下，TensorCircuit 前向和一阶梯度实际驻留 GPU，cuBLAS 和 cuDNN 调用测试通过。
- 使用系统 CUDA 12.9、独立 Jittor cache 和 `conv_opt=1` 时，基础 GPU 驻留探针通过。
- `jittorb` fixture 能恢复 backend、dtype、contractor 和 Jittor device 全局状态，CUDA profile 会检查真实 device 驻留。
- 独立 PyTorch 2.5.1 CPU 参考环境已锁定；线路一阶梯度、左右广播、原生数组算子及进阶后端算子的跨进程差分通过。
- capability matrix 从两层抽象接口和两个后端源码生成，并在测试中检查生成物漂移。

当前接口统计：

- TensorNetwork 与 TensorCircuit 两层合同合并后有 177 个唯一方法。
- Jittor 的实际 MRO 有 8 个方法落到抽象 stub；另有 30 个路径使用上游 generic fallback。
- PyTorch 有具体实现路径、Jittor 仍为抽象 stub 的 Level A 差距已经清零；这只表示接口存在，不表示所有路径都达到原生性能或完整语义。
- 上述数字由 `tools/backend_capabilities.py` 自动生成，不在规划文档中手工维护清单。
- TensorCircuit 当前有 48 个包含 `torchb` 的 backend 测试，可作为 Level A 的初始验收集合。
- `jit` 默认是 eager no-op，显式 `jit_compile=True` 会 fail-fast。
- `vmap` 当前仍采用支持 pytree 的 Python 循环；Jittor 原生 `vmap` 尚不能与 `gradfunctional.jvp/vjp` 的 `BatchedVar` 组合。
- `device_move` 已使用 per-tensor migration；多 GPU 场景仍需专项验证。

## 4. 本机开发环境审计

### 4.1 已满足条件

| 项目 | 当前状态 | 判断 |
| --- | --- | --- |
| 操作系统 | Ubuntu 22.04.5 | 满足 |
| 权限与包管理 | root、apt、uv 可用 | 可安装依赖 |
| Python | uv CPython 3.11.13 | 满足；venv 的 config/include 链接已修复 |
| 编译器 | GCC/G++ 11.4、CMake 3.31、Ninja、Make | 满足 |
| GPU | 8× NVIDIA L20Z，约 80 GB/卡 | 满足 |
| CUDA | Toolkit 12.9、NVCC 12.9.86 | 基础 GPU 探针通过 |
| CUDA 库 | cuBLAS、cuSolver、cuSPARSE、cuRAND、cuFFT、NCCL | 已安装 |
| MPI | OpenMPI 和 `mpicc` 可用 | 满足 |
| 存储与内存 | 空间和内存充足 | 容量不阻塞 |
| Python 包一致性 | `pip check` 通过 | 无依赖冲突 |

### 4.2 cuDNN 的真实问题

本机不是缺少 cuDNN 开发包：

- 已安装 `libcudnn9-dev-cuda-12 9.10.2.21-1`。
- `cudnn.h` 位于 `/usr/include/x86_64-linux-gnu/cudnn.h`。
- cuDNN 9 运行库位于 `/lib/x86_64-linux-gnu/`。

实际阻塞来自当前 Jittor 的兼容逻辑：

1. `compile_extern.py` 没有搜索 Debian multiarch include 目录。
2. 它会加载 cuDNN 8 的 `ops_infer/ops_train/cnn_infer/cnn_train` 分拆库，而系统提供的是 cuDNN 9 库布局。

所以增加一个 `cudnn.h` 软链不足以解决问题，重新安装同一套 cuDNN 9 也不会解决。

### 4.3 其他已确认阻塞或缺项

| 问题 | 影响 | 类型 | 可否安装解决 |
| --- | --- | --- | --- |
| CPU/GPU 共用默认 Jittor cache 后可能导入 CPU `jittor_core` | CUDA import 报 `Flags.cuda_archs` 缺失 | Jittor cache/module 搜索顺序 | 已用三个 profile 隔离 cache；仍建议修源码 |
| `jittor.__version__` 导入后变为 `2.11.0` | 运行时版本探测不可靠 | `torch_compat._install_version` 覆盖模块属性 | 不能靠安装；应在 Jittor 修正，当前用包元数据确认 `1.3.11.1a1` |
| pytest、xdist、black、pylint、mypy、coverage | 开发和质量检查依赖 | Python 开发依赖 | 已通过 `dev` extra 安装 |
| GPU `numpy_code` 需要 CuPy | complex QR 等 NumPy bridge 在 CUDA 下直接 `import cupy` | GPU Python 依赖 | 已通过 `gpu` extra 安装 `cupy-cuda12x 13.6.0` |
| 缺少 Graphviz `dot` | 影响部分文档/可视化 | 可选系统依赖 | 可以安装 |
| PyTorch 参考环境 | 与 Jittor 同进程会引入 OpenMP/MKL/CUDA 动态库风险 | 测试基础设施 | 已安装独立 CPU-only uv 环境并锁定版本 |
| Jittor JIT cache 在本地，源码和 venv 在 JuiceFS | 首次安装和小文件操作较慢 | 性能因素 | 不阻塞；不要把热 cache 迁到 JuiceFS |

### 4.4 GPU 环境方案

短期推荐使用 Jittor 自带的 CUDA 12.2 + cuDNN 8 隔离包，不替换系统 cuDNN 9：

```bash
cd jittor-tensorcircuit
source scripts/activate_gpu_jtcuda.sh
python -m jittor_utils.install_cuda
```

该命令会下载 `cuda12.2_cudnn8_linux`，本次下载为 5.61 GB。三个 profile 已将 `JITTOR_HOME` 分别放在本地缓存目录的 `cpu`、`gpu-system-smoke` 和 `gpu-jtcuda` 子目录，不与 JuiceFS 工作区混用热编译缓存。

备选方案是在系统层降级到 cuDNN 8，但 apt 会移除 cuDNN 9 开发包，可能影响同机其他任务，不作为首选。

长期方案是在 Jittor 中正式支持：

- Debian multiarch include/lib 搜索。
- cuDNN 8 和 cuDNN 9 两种库布局。
- 对应 API/ABI 的编译与运行测试。

仅用于基础 GPU 冒烟测试时，可以使用 `conv_opt=1` 跳过 cuDNN、cuFFT 和 cuSPARSE。本机已经验证该路径可运行，但它不是完整后端的最终环境。

### 4.5 P0 环境验收结果

2026-08-08 本机实测：

| 配置 | 验收项 | 结果 |
| --- | --- | --- |
| Python 依赖 | 三个本地仓库 editable 安装；`pip check` | 通过 |
| CPU | Jittor native complex64 18 项 | 通过 |
| CPU | Jittor complex64 linalg 11 项 | 通过 |
| CPU | 插件与能力矩阵测试 7 项、PyTorch 跨进程差分 2 项、`example.py` | 通过；值 `1.9011278`，梯度符合解析值 |
| GPU 官方包 | 实际 device 驻留、TensorCircuit 前向和一阶梯度 | 通过 |
| GPU 官方包 | CUDA flag、cuBLAS、cuDNN 3 项 | 通过，未发生 skip |
| GPU 官方包 | CuPy 13.6.0；统一 fixture 强制 CUDA 并检查 device 的插件测试 6 项 | 通过，无 skip |
| PyTorch 参考 | `torch 2.5.1+cpu`、`torch.version.cuda is None`、无 Jittor；电路梯度和广播差分 | 通过 |
| GPU 系统包 | CUDA 12.9 基础算术及 device 驻留 | 通过 |
| 质量 | Black、MyPy、Python 字节码编译 | 通过 |
| 质量 | Pylint | 未通过；主要报告尚未实现的抽象接口，作为 P1-P7 功能债保留 |

profile 必须在当前 Python 进程第一次 `import jittor` 前 source；切换 profile 时必须启动新进程。可重复命令见根目录 `README.md`。

## 5. 能力差距矩阵

### 5.1 插件层可直接或组合实现

| 类别 | 主要接口 | 实现方向 |
| --- | --- | --- |
| 数学函数 | `acos/asinh/atan2/tanh/sigmoid/relu/softmax` 等 | 映射 Jittor op 或稳定组合公式 |
| 聚合与排序 | `min/max/argmin/argmax/sort/argsort/top_k/all/any` | 映射 Jittor op，补 axis/dtype 语义 |
| 索引 | `where/scatter/repeat/searchsorted/onehot/cumsum` | 原生或组合实现，禁止无说明 host 回退 |
| 线性代数前向 | `eigvalsh/solve/cholesky/det/inv` | 薄包装；逐项验证 complex 与 backward |
| 随机数 | stateful/implicit random APIs | 先保证 eager 可复现，再设计 GPU/JIT 语义 |
| 自动微分 | `vjp`、实数 `jvp`、`jacrev`、`vvag` | 接入 `jt.gradfunctional` 并补 pytree/has_aux |
| 优化器 | TensorCircuit optimizer adapter | 适配 Jittor 以 loss 为中心的 optimizer 调用方式 |
| 设备 | `device/device_move` | 使用 `location/migrate_to_cpu/migrate_to_gpu` |
| 稀疏功能语义 | COO、`to_dense/is_sparse` | 接入 `SparseVar`；性能能力单独标记 |
| 控制流 | `cond/switch/scan` | eager 语义先完成；图内语义另行验收 |
| 序列化 | TensorNetwork serialize/deserialize | 设计稳定的 NumPy/bytes 格式并做 dtype round-trip |

### 5.2 需要先修正的现有实现

- 删除旧标量 provenance workaround，直接使用 Jittor 真实 0-D tensor，并持续覆盖 `(1,)` 向量差分。
- 修复 `broadcast_left_multiplication` 的左广播方向。
- 修复复数 QR/RQ 的相位共轭和非负对角语义。
- 为 SVD 的 `max_truncation_error` 定义正确截断行为。
- `stateful_randc` 已支持 Python Sequence 和 tensor 输入。
- `device_move` 对跨设备请求已 fail-fast，不再静默 no-op；完整迁移语义仍待实现。
- `cond/switch` 必须明确 eager-only，避免假装图内可编译。
- capability 缺失应抛出具体错误，避免错误结果或隐式降级。

### 5.3 必须进入 Jittor 核心的能力

| 能力 | 当前根因 | 核心工作 |
| --- | --- | --- |
| `complex128` | 底层只注册 `complex64`，复数结构基于两个 float | dtype、codegen、类型提升、归约、序列化、CPU/CUDA kernels |
| complex64 JVP/二阶 AD | 当前 complex autograd 没有二阶路径 | complex backward 的可微实现和二阶测试 |
| complex SVD backward | 当前只有前向 | 实现稳定的复数 SVD backward |
| complex eigh backward | 当前只有前向 | 实现 Hermitian eigensolver backward |
| 真正 `vmap` | Jittor 没有 batch transform | IR/op batching 规则或等价机制 |
| 真正稀疏 matmul/CSR | 当前 SparseVar 会 densify | CPU/CUDA 稀疏内核、梯度和格式转换 |
| 原生高性能 `expm` | 没有对应算子 | scaling-and-squaring/Padé 原生实现与 backward |
| 高级谱算法 | `schur`、LOBPCG、Lanczos、`special_jv` 不完整 | 插件算法或 Jittor/SciPy 原生算子设计 |
| DLPack | 当前明确未实现 | ownership、stream 和 device 语义 |
| 独立 tensor device | 当前设备依赖全局 flags | 若要求完全对齐 PyTorch，需要底层设备模型改造 |

## 6. 分阶段路线图

### P0：建立可重复的开发与验收基线

工作项：

- 增加插件开发依赖组，至少包含 pytest、pytest-cov、pytest-xdist、black、pylint 和 mypy。
- 在插件测试中建立 `jittorb` fixture，避免测试之间污染全局 backend。
- 建立 NumPy/PyTorch/Jittor 三方差分测试工具；PyTorch 使用独立参考环境，避免 MKL/CUDA 动态库冲突。
- 为 CPU、GPU-system 和 GPU-jtcuda 建立独立 `JITTOR_HOME` profile。
- 修复或规避 CPU/GPU cache 的 `jittor_core` 搜索顺序问题。
- 新增 capability matrix，记录 supported、functional fallback、forward-only、unsupported。

验收：

- 新进程中 CPU smoke test 稳定通过。
- 独立 cache 中 GPU smoke test 稳定通过。
- 测试不会依赖执行顺序。
- 所有已知不支持项有明确 xfail/skip 原因，而不是运行时随机失败。

当前进度（2026-08-08）：P0 已完成。参考环境、统一 fixture、CPU/CUDA
profile、跨进程差分协议和自动 capability matrix 均已落地。矩阵的
`resolution` 只记录源码事实，profile `assessment` 才记录验证或人工审查结论。

### P1：完成 TensorNetwork 核心协议和 shape/dtype 正确性

工作项：

- 补齐 TensorNetwork 缺失硬接口：`expm`、`cholesky`、`eps`、序列化及谱方法等。
- 修复标量、长度 1 向量、空 shape、零长度维度的区分。
- 修复左右广播、QR/RQ、SVD 截断和 dtype 返回语义。
- 对基础张量 op 做 CPU/GPU 与 NumPy/PyTorch 差分测试。

验收：

- TensorNetwork 基础 contract、decomposition、shape 和 serialization 测试通过。
- Bell、GHZ、随机小线路 state/expectation 与参考后端一致。
- 不出现无提示 dtype 降级。

当前进度（2026-08-08）：

- 已修复 left broadcast 作用于错误轴的问题，并为左右 broadcast 补齐一维输入校验。
- 已修复 complex QR/RQ 的相位共轭方向；零对角相位按 1 处理，避免破坏正交性。
- Jittor 提交 `a5745885` 已支持物理 0-D；插件已删除 shape provenance，并贯通 scalar/vector、shape tensor、全收缩、序列化和标量梯度。
- 实际 TensorCircuit 回归发现并修复了 `torch_compat.tensordot`、complex bridge 和 scalar `pow` backward 三处残余 `(1,)` workaround，需合入 Jittor 主分支。
- complex QR/RQ 目前仍只支持方阵；Jittor `complex_qr` 的矩形输出 shape 是核心阻塞。
- P1 尚未完成：TensorNetwork 缺失硬接口、SVD 截断、零长度维度、矩形 complex decomposition 和完整差分测试仍待实现。

### P2：覆盖 TensorCircuit 数组、随机、控制流和设备接口

工作项：

- 完成数学、聚合、排序、索引、逻辑和 bitwise 方法。
- 完成 random state、random dtype 和可复现性测试。
- 实现真实 `device/device_move`。
- 完成 eager `cond/switch/scan`，明确非图内控制流限制。
- 完成功能型 sparse API，并标注 densify 路径。

验收：

- 将 Jittor fixture 加入 `tests/test_backends.py` 中 PyTorchBackend 已参与的通用用例。
- CPU/GPU 基础接口结果一致。
- random seed、dtype、shape 与参考后端相符。

### P3：完善一阶 AD 和函数变换

工作项：

- 加固 `grad/value_and_grad` 的多 argnums、pytree、has_aux 和实数 loss 语义。
- 接入 Jittor `vjp`。
- 接入实数 `jvp`；complex64 路径明确 fail-fast。
- 实现功能型 `vectorized_value_and_grad`、`jacrev` 和循环版 `vmap` 的完整 pytree 语义。
- 实现 TensorCircuit optimizer adapter，并验证参数更新语义。
- 将 `jit` 明确定义为 no-op；对 `jit_compile=True` 返回 capability error，直到有可靠实现。

验收：

- TensorCircuit 的 grad、VJP、实数 JVP、VVAG 和 pytree 用例通过。
- `test_optimizers` 和批量 VQE/QML 示例通过。
- complex 一阶 VJP 通过 Wirtinger 语义的数值检查。
- 有限差分与解析梯度一致。

### P4：扩展到主要量子工作流

工作项：

- `Circuit`：state、expectation、sampling、noise trajectory。
- `DMCircuit`：密度矩阵、channel、Kraus 路径。
- MPS/SVD 相关工作流。
- Hamiltonian、稀疏期望值、VQE 优化循环。
- dtype 和 contractor 上下文切换。

验收：

- 典型 Circuit/DMCircuit/noise/MPS 测试通过。
- 小规模 VQE 的 loss 与梯度收敛行为匹配参考后端。
- CPU/GPU 线路输出与梯度一致。

### P5：稳定 GPU 和性能基线

工作项：

- 固化 Jittor CUDA 12.2 + cuDNN 8 profile，或完成系统 cuDNN 9 支持。
- 修复 cache/module 搜索顺序，不依赖手工清 cache。
- 验证 complex64 常用 op、收缩和一阶梯度的 GPU 路径。
- 建立前向、value-and-grad、batched circuit 和 Hamiltonian benchmark。
- 监控首次编译、steady-state、显存峰值和 host-device 同步次数。

验收：

- 干净 cache 和热 cache 两种模式均可复现。
- GPU 不发生无提示 CPU/NumPy 回退。
- 正确性优先达标后，再设定相对 PyTorchBackend 的性能门槛。

### P6：Jittor 核心高级能力

工作项按依赖顺序推进：

1. complex64 线性代数 backward。
2. complex64 二阶 autograd/JVP。
3. `complex128` dtype 与 CPU/CUDA 基础算子。
4. complex128 线性代数和自动微分。
5. 原生 sparse kernels。
6. 真正的 batch transform/vmap。
7. DLPack 和更完整的设备模型。

验收：

- `complex128` 不再通过降精度模拟。
- complex SVD/eigh 的梯度通过数值梯度测试。
- Jacobian/Hessian 测试覆盖实数和复数目标。
- 稀疏计算不再默认 densify。

### P7：发布、集成与维护

工作项：

- 明确第三方插件注册方式；当前需要显式 `jtc.enable()` 且依赖两个私有 factory。
- 评估 TensorCircuit-NG 上游内置后端或正式 plugin entry point。
- 建立 CPU CI、可选 GPU CI 和版本兼容矩阵。
- 固定支持的 Jittor、TensorCircuit-NG、TensorNetwork-NG 和 Python 版本范围。
- 增加安装、GPU profile、限制、迁移和故障排查文档。

验收：

- 新环境可按文档完成安装和 smoke test。
- 发布包不意外从 PyPI 拉取错误的 Jittor 版本。
- capability matrix 和测试结果随发布版本更新。

## 7. 测试策略

测试按四层组织：

1. Backend primitive：逐个方法的 shape/dtype/value/device/error 测试。
2. Transform：grad、VJP、JVP、vmap、VVAG、pytree 和 random state。
3. Quantum integration：Circuit、DMCircuit、noise、MPS、Hamiltonian、VQE。
4. Non-functional：CPU/GPU 差分、性能、首次编译、cache、序列化和内存。

数值参考优先级：

- 数学真值或 NumPy/SciPy。
- TensorCircuit NumPyBackend 的前向结果。
- TensorCircuit PyTorchBackend 的 AD、device 和 sparse 语义。
- 有限差分或 complex-step gradient check；complex-step 仅用于适用的解析函数。

不允许为了通过测试：

- 静默转 NumPy 后返回看似正确的 Jittor tensor。
- 把 `complex128` 降为 `complex64`。
- 把 device move 作为 no-op。
- 把 Python 循环 vmap 宣称为性能型向量化。

Level A 首批直接映射 TensorCircuit 中包含 `torchb` 的 48 个测试，重点分组为：

- 基础算子：`test_backend_methods*`、floor、clip、sort、all、meshgrid、where、scatter。
- 自动微分：grad、VVAG、VJP、JVP、QR。
- 随机数：`test_backend_randoms*`。
- 稀疏：COO/CSR、sparse methods、LOBPCG sparse。
- 设备与互操作：device CPU/GPU、DLPack。
- 工程工作流：optimizer、tree utilities。

高精度和 complex JVP/Hessian 的失败应归入 Jittor 核心能力清单，不能在插件中用数值差分静默绕过。

## 8. 近期执行顺序

建议下一轮按以下顺序开始，不并行扩大范围：

1. 将 JittorBackend 加入 TensorNetwork/TensorCircuit 通用 backend tests，先覆盖 P1 的 shape、broadcast 和 decomposition。
2. 补齐 `eps`、序列化、`cholesky`、`expm` 等 TensorNetwork 硬接口。
3. 扩展当前跨进程差分 case 到 contraction、SVD、线路 state/expectation 和有限差分梯度。
4. 加固已接入的 `vjp`、实数 `jvp`、VVAG 和真实 device residency API。
5. 再扩展 DMCircuit、sampling、noise 和 MPS。
6. 将矩形 complex QR、complex128 和 complex 线性代数反向拆成 Jittor 核心 issue；0-D 转为持续回归项。

## 9. 参考资料与源码依据

- TensorCircuit 架构：https://tensorcircuit.readthedocs.io/en/latest/infras.html
- TensorCircuit backend、AD、JIT、VMAP：https://tensorcircuit.readthedocs.io/en/latest/quickstart.html
- TensorCircuit VMAP/VVAG：https://tensorcircuit.readthedocs.io/en/latest/whitepaper/6-3-vmap.html
- Jittor 安装与 CUDA：https://cg.cs.tsinghua.edu.cn/jittor/download/
- TensorCircuit PyTorchBackend：`tensorcircuit-ng/tensorcircuit/backends/pytorch_backend.py`
- TensorCircuit backend 测试：`tensorcircuit-ng/tests/test_backends.py`
- Jittor CUDA 外部库加载：`jittor/python/jittor/compile_extern.py`
- Jittor complex dtype：`jittor/python/jittor/src/type/complex_op_type.cc`
- Jittor complex 计算表示：`jittor/python/jittor/src/mem/complex_compute.h`
- Jittor gradfunctional：`jittor/python/jittor/gradfunctional/functional.py`
- Jittor complex 线性代数：`jittor/python/jittor/linalg.py`
- Jittor sparse：`jittor/python/jittor/sparse.py`

本次会话没有提供可调用的 Context7 MCP；外部资料只采用官方 TensorCircuit/Jittor 文档，并与本地源码交叉核对。
