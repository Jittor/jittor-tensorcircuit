# 昇腾 910B（CANN ACL）适配说明

本文档记录 `lzh_feat/ascend-910b` 分支相对于基础提交（`lzh_perf/gpu-regression-chunked-vvag-sparse-reuse` @ `b85397f`）所完成的华为昇腾 910B 适配工作，包括背景问题、核心架构设计、逐模块改动清单、CPU / NVIDIA CUDA 隔离保障、验证结果以及当前已知边界。

> [!NOTE]
> 本版本**聚焦功能正确性适配**，确保 TensorCircuit-NG 的全量量子线路工作流与测试套件在昇腾 910B 上数值准确、前反向可微；暂不包含昇腾 NPU 性能调优与基准评测。

---

## 1. 背景与底层约束

在华为昇腾 `910B3`（aarch64 + CANN `8.0.RC3` + Jittor `2.0.2` ACL 后端）上直接运行原有 `jittor-tensorcircuit` 时，全量 55 个测试文件（1,790 项用例）的初始基线为 **894 passed / 695 failed / 23 skipped / 178 errors**。摸底定位出六类核心阻塞：

1. **后端标志重叠（ACL 被误判为 NVIDIA CUDA）**：Jittor 2.0.2 在昇腾上为兼容旧代码同时设置 `has_acl=True` 与 `has_cuda=True`，仅通过 `is_cuda=False` 和 `dispatch_context == ("acl", idx)` 区分真实加速器。原有代码直接判断 `jt.flags.use_cuda` 或 `jt.compiler.has_cuda`，导致昇腾上误走 CUDA-only kernel、CUDA 12 维 padding 和 CUDA 设备字符串路径。
2. **`mapped_matmul` 仅支持 `float32`**：ACL 原生矩阵乘直接拒绝 `complex64`、`complex128` 与 `float64`（报错 `mapped_matmul requires floating-point operands` 或 `No CPU implementation for fallback of mapped_matmul`），阻断了所有 `Circuit` / `DMCircuit` / `MPSCircuit` 的张量收缩以及大多数 `jt.linalg` 反向传播。
3. **CANN 8 维张量上限（错误码 `161002`）**：量子态张量形状 `(2, 2, ..., 2)` 在多比特线路下极易超过 8 维，而 CANN `Transpose` / `SliceV2` 严格限制物理维度 $\le 8$；同时原 CUDA 收缩规划器 `_qubit_permutation` 还会主动将轴组 pad 到 12 维。
4. **`complex64` 算子白名单缺口**：Jittor ACL 的全局 `acl_has_dtype` 白名单包含 `complex64`，但 CANN 8.0.RC3 的 `aclnnExpand`、`aclnnDiv`、`aclnnSliceV2`、`aclnnAbs`、`aclnnGather` 等单算子拒收 `complex64`，导致运行时直接抛 `161002 (EZ1001)` 而未自动回退 CPU。
5. **宽精度（`float64` / `complex128`）与辅助算子缺失**：`float64`/`complex128` 缺乏 `cumsum`、`where`、`gather`、`scatter`、`stack`、`concat`、`matrix_exp` 等算子及反向内核；ACL 缺少稳定排序（`lexsort`）、存在 `jt.code` 仅执行 `cpu_src` 时的 Pauli `_reduction_groups` 脏缓冲隐患、RNG 状态推进与 `float64` 采样精度差异、以及 `capture_step` 混合设备回放问题。
6. **CANN 8.0.RC3 工具链差异**：CANN `8.0.RC3` 缺少 Jittor 2.0.2 ACL 引用的 `aclmdlRI` 硬件录图接口、6 个 `aclnnop` 头文件及系统级确定性参数接口（需对 Jittor 源码打最小条件编译补丁，且 `jt.graph_capture_supported()` 返回 `False`）。

---

## 2. 总体架构与核心方案

本版本在不修改原有 CPU 与 NVIDIA CUDA 执行语义的前提下，引入一套**由 provider 精确门控的昇腾 ACL 兼容层**：

### 2.1 Provider 精确隔离

在 `src/jittor_tensorcircuit/_acl.py` 中引入三个核心判断函数，将“昇腾 ACL”与“真实 NVIDIA CUDA”彻底解耦：

- `is_acl_active()`：`bool(jt.flags.use_cuda) and bool(getattr(jt.compiler, "has_acl", False))`
- `is_actual_cuda()`：`bool(jt.flags.use_cuda) and bool(getattr(jt.compiler, "is_cuda", False))`
- `is_acl_tensors(tensors)`：在 `is_acl_active()` 为真且张量真实 `dispatch_context` 为 `"acl"` 时生效（尊重显式放置在 CPU 上的张量）

所有 ACL 降级逻辑严格挂在 `is_acl_active()` / `is_acl_tensors()` 之下；所有 NVIDIA CUDA 专属路径（12 维 CUDA 收缩规划、5 个 `cuda_src` Pauli kernel、多分组归约、CUDA-only 三角求解、CUDA Graph 硬件录图、CuPy DLPack 互操作）统一精确门控到 `is_actual_cuda()`。

### 2.2 `complex64` 全设备实数视图分解

利用 `jt.nn.view_as_real` / `jt.nn.view_as_complex`（封装为可微 `jt.Function` `_Parts` / `_Join`），将 ACL 拒收的 `complex64` 运算降级为 NPU 原生支持的 `float32` 运算：

- **复数矩阵乘（`_ComplexMatmul` / `acl_matmul`）**：4 次 `float32` `matmul` 计算 $(a_r b_r - a_i b_i) + i(a_r b_i + a_i b_r)$，支持批量广播与 `BatchedVar` 对齐解包/重包；前向输出与反向梯度均保留在 NPU 设备上，零后端 CPU 回退。
- **复数除法、模长、广播、乘法、共轭、聚散与切片**：通过实部/虚部视图实现数值稳健（含极端量级/零除数/无穷大特殊值）的设备端 `acl_complex_div`、`acl_complex_abs`、`acl_complex_expand`、`acl_complex_gather`、`acl_complex_scatter` 及安全乘法/共轭。

### 2.3 高维（$>8\text{D}$）量子态分块与分阶段降维

在 `src/jittor_tensorcircuit/_acl_layout.py` 与 `src/jittor_tensorcircuit/_acl_einsum.py` 中：

- **分阶段转置（`acl_transpose`）**：先折叠连续同序轴和长度为 1 的轴；若折叠后物理秩仍 $>8$，自动分解为若干步 $\le 8\text{D}$ 的 `reshape -> permute -> reshape` 序列（已在 10D/12D/14D 复数张量上验证前反向全在设备端通过）。
- **秩安全切片与索引（`acl_getitem` / `acl_slice`）**：合并未切片的连续轴以控制在 8 维以内；对 `complex64` 经实数视图处理（将末维 2 纳入 8 维预算内），同时绕开 `SliceV2` 对复数和步长视图的限制。
- **ACL 收缩降级（`acl_tensordot` / `acl_einsum`）**：禁用 CUDA 的 12 维 padding，统一通过 `acl_transpose` + `acl_matmul` 执行任意维数的复数/浮点收缩。

### 2.4 宽精度（`float64` / `complex128`）保真桥接与高阶可微扫描

- **精确 64 位 CPU 作用域桥接（`_HostOp` / `acl_cpu`）**：绝不将 `float64` / `complex128` 降精度为 32 位；通过自定义 `jt.Function` 在 `jt.flag_scope(use_acl=0)` 内执行前向与 VJP，并将输出和梯度回拷到 NPU 设备（保留原设备位置契约与一阶/高阶可微能力）。
- **可微累加与稳定排序（`_acl_scans.py`）**：`ACLScan` 实现支持 `float16`/`float32`/`float64`/`complex64`/`complex128`、非连续视图以及高阶导数（如三次导数验证）的 `cumsum`；`stable_indices` 为 `lexsort` / 稳定 `argsort` 提供保序与保设备实现。

### 2.5 设备管理、DLPack 安全边界与算子挂钩

- **设备别名与 DLPack 安全（`_device.py`）**：接受 `acl` / `acl:N` / `npu` / `npu:N` 别名，兼容 `dispatch_context == ("acl", idx)`，保持 TensorCircuit-NG 既有 `cpu` / `gpu:N` 设备契约；ACL 导出的 DLPack 对象声明为内部专用（`__dlpack_device__()` 返回 `(12, idx)`，拒绝外部 CUDA 消费者调用 `__dlpack__()` 抛出 `BufferError`，同时保留 Jittor 内部零拷贝 `from_dlpack` 往返）。
- **底层算子挂钩（`install_acl_operators`）**：仅当 `has_acl_backend()` 为真时在 `enable()` 中幂等安装，覆盖 TensorCircuit-NG 与 Jittor 内部直接调用的复数除法、乘法、广播、索引、共轭、`cumsum`、线性代数、随机数及梯度设备放置。

---

## 3. 改动文件总览

| 类别 | 文件 | 主要改动 |
|---|---|---|
| **新增 ACL 适配模块** | `src/jittor_tensorcircuit/_acl.py` | Provider 判定、`_HostOp`/`acl_cpu`、实数视图原语（`matmul`/除法/`abs`/`expand`/`gather`/`scatter`/`where`/`stack`/`concat`/`sum`）、`install_acl_operators` |
| | `src/jittor_tensorcircuit/_acl_layout.py` | 连续轴折叠与 $\le 8\text{D}$ 分阶段 `acl_transpose`、`acl_getitem`、`acl_slice` |
| | `src/jittor_tensorcircuit/_acl_einsum.py` | ACL 专用 `acl_tensordot` 与 `acl_einsum` 降级 |
| | `src/jittor_tensorcircuit/_acl_scans.py` | 高阶可微 `ACLScan`（`cumsum`）与稳定排序 `stable_indices`（`lexsort`） |
| **既有核心模块改造** | `src/jittor_tensorcircuit/__init__.py` | 在 `enable()` 中注册 `install_acl_operators()` |
| | `src/jittor_tensorcircuit/_device.py` | 支持 `acl`/`npu` 别名与 `"acl"` dispatch_context；ACL 内部专用 DLPack 安全隔离 |
| | `src/jittor_tensorcircuit/_contraction.py` | 区分 `is_actual_cuda()` 与 ACL；禁用 ACL 12D padding，接入 `acl_tensordot`/`acl_einsum`/`acl_matmul` |
| | `src/jittor_tensorcircuit/_quantum.py` | `_reduction_groups` 改为依赖 `is_actual_cuda()`（修复 ACL 下 `cpu_src` 写脏缓冲风险），兼容 ACL Pauli 融合与二次求导 |
| | `src/jittor_tensorcircuit/_auto_pauli.py` | 适配 ACL 下自动 Pauli 融合与堆叠元数据/梯度 |
| | `src/jittor_tensorcircuit/_linalg.py` | `_right_triangular_solve` 门控在 `is_actual_cuda()`；通过 `install_acl_linalg()` 补齐 `svd`/`qr`/`eigh`/`cholesky`/`solve`/`inv`/`expm`/`eig` 四精度前反向及 `complex64` `Expand`/`Abs` 绕过 |
| | `src/jittor_tensorcircuit/_mps.py` | MPS 收缩、归一化与投影梯度接入 ACL 安全复数原语 |
| | `src/jittor_tensorcircuit/_native_random.py` | 补齐 `install_acl_random()`：ACL 生成器计数器推进、确定性回放与 `float64` 真 64 位采样 |
| | `src/jittor_tensorcircuit/_native_vmap.py` | 支持批处理物理轴叠加下的 ACL 路由与对齐 |
| | `src/jittor_tensorcircuit/_sparse.py` | `PauliSumCache` 使用 provider 感知缓存键；新增 `_ACLCOO`/`_acl_sparse` 保障复数/宽精度稀疏转换、SpMM 与双输入梯度 |
| | `src/jittor_tensorcircuit/_autodiff.py` | 新增 `_ACLStep` 保障混合 ACL/CPU 路径下的 `capture_step` 整图回放与延迟复数运算安全 |
| | `src/jittor_tensorcircuit/backend.py` | 路由除法、扫描、索引、聚散、高阶复数幂求导等算子至 ACL 适配层，保持 `K.mean(bool)` 异常等全后端契约一致 |
| **脚本与文档** | `scripts/activate_ascend.sh` | 昇腾 CANN + `.venv` 环境激活脚本 |
| | `scripts/acl_smoke.py` | 4q/12q `Circuit`、`DMCircuit`、`MPSCircuit` 端到端数值正确性冒烟脚本 |
| | `scripts/ascend_regression.sh` | 昇腾功能回归脚本（先跑冒烟，再跑全量 `--jittor-device=acl` pytest） |
| | `README.md`、`README_en.md`、`docs/usage.md`、`docs/usage_en.md`、`docs/ascend_910b.md` | 补充昇腾 910B 环境配置、用法说明与本版本架构文档 |
| **测试体系** | `tests/conftest.py` | 新增 `--jittor-device=acl` 配置，显式校验 `has_acl=True`、`location() == "device"` 及 `dispatch_context == "acl"` |
| | `tests/unit/test_acl.py` | 新增 ACL 专测（10D/12D/14D 布局转置切片、复数 `matmul`/除法零回退梯度、特殊除数、聚散索引及 `is_cuda=True, has_acl=False` CUDA 隔离测试） |
| | 37 个既有单元与集成测试文件 | 将原 `device == "cuda"` 的加速器位置断言扩展至 `("cuda", "acl")`，仅对真实 CUDA 专属内部机制（CUDA Graph 计数、12D CUDA planner、外部 CUDA DLPack）区分 `cuda` 与 `acl`，未削弱任何功能/数值/AD 断言 |

---

## 4. 环境使用与 CANN 8.0.RC3 说明

### 4.1 快速运行

在配置好支持 ACL 的 Jittor 2.0.2 与 CANN 工具链的昇腾 910B 主机上，先通过 `npu-smi info` 选择空闲卡的逻辑编号，然后激活环境并运行功能回归：

```bash
export ASCEND_RT_VISIBLE_DEVICES=<idle_logical_id>
source scripts/activate_ascend.sh
bash scripts/ascend_regression.sh
```

Python 代码中只需在创建张量前启用 ACL：

```python
import jittor as jt
import tensorcircuit as tc
import jittor_tensorcircuit as jtc

jt.flags.use_acl = 1
jtc.enable()
K = tc.set_backend("jittor")
```

### 4.2 CANN 8.0.RC3 编译 Jittor 2.0.2 兼容性说明

本次验证主机为 **Huawei Cloud EulerOS 2.0 (aarch64) + CANN 8.0.RC3 + Python 3.9.10 + GCC 10.3.1**。Jittor 2.0.2 源码在该 CANN 版本下编译 ACL 后端存在 4 处上游工具链差异（属于 Jittor 本体构建兼容，不改动本仓库代码）：

1. 6 个较新 `aclnnop` 头文件（`rotary_position_embedding`、`swish`、`cross_entropy_loss` 及其 backward）在 CANN 8.0.RC3 中缺失，需加 `#if __has_include(...)` 条件编译；
2. ACL 注册源文件的链接顺序导致 `__string_to_ns` 符号解析失败，需将 ACL registry 源链接进 core 并延后 Python 注册绑定；
3. CANN 8.0.RC3 尚未提供 `aclmdlRI` 硬件图捕获 API（`aclmdlRICaptureBegin` 等），需留空 `graph_capture_*` 回调（使 `jt.graph_capture_supported()` 干净返回 `False`）；
4. 确定性算法接口需由 `aclrtGetSysParamOpt` / `aclrtSetSysParamOpt` 切换为 CANN 8.0.RC3 提供的上下文级 `aclrtCtxGetSysParamOpt` / `aclrtCtxSetSysParamOpt`。

---

## 5. 功能正确性验证结果

全部验证均在 **昇腾 910B3（CANN 8.0.RC3）空闲单卡** 与 **本地 WSL CPU（Jittor 2.0.2 / Python 3.11.13）** 上完成，仅验证功能与数值正确性，未执行性能基准测试。

| 验证项目 | 结果 | 详情 |
|---|---|---|
| **910B3 适配前基线**（55 文件） | 894 passed / 695 failed / 23 skipped / 178 errors | 初始未适配基线 |
| **910B3 端到端冒烟**（`scripts/acl_smoke.py --device acl`） | **8/8 PASS** | `Circuit(4)`、`Circuit(12)`（>8D）、`DMCircuit(2)`、`MPSCircuit(4)` 在 `complex64` & `complex128` 下的 `value_and_grad`、`vvag`、`capture_step` 全部与 CPU/NumPy 参考一致 |
| **910B3 全量回归**（`--jittor-device=acl`，全部 56 文件） | **1,751 passed / 0 failed / 52 skipped / 0 errors** | 全量清零；`test_acl.py` 额外验证了 `complex64` `matmul`/除法零后端 CPU 回退 |
| **WSL 全量 CPU 回归**（`--jittor-device=cpu`） | **1,729 passed / 0 failed / 74 skipped / 0 errors** | CPU 路径零回归 |
| **静态质量门禁** | **全部通过** | `mypy src`（19 文件）、`ruff check src tests`、`black@24.8.0 --check .`（85 文件）、`git diff --check`、shell 语法与 LF 行尾检查 |

### 5.1 910B3 全量回归中 52 项 Skip 的精确构成（基于初始锚定依赖）

| 数量 | 跳过原因 |
|---:|---|
| 48 | `test_native_cumsum.py` 中原生的 NVIDIA CUDA `cub_cumsum` 专项测试 |
| 2 | `test_device.py` 中需要至少两张可见加速卡的多卡迁移测试（验证环境仅暴露单张空闲卡） |
| 1 | `test_registration_compat.py`（锚定依赖 TensorCircuit-NG 1.10.0 尚未包含新版公开 `register_backend` 接口；已在 5.2 节升级上游验证通过） |
| 1 | `test_mps_optimizations.py`（锚定依赖 TensorNetwork-NG 0.5.4 尚未包含上游 `BaseMPS` 闭包循环引用修复；已在 5.2 节升级上游验证通过） |

### 5.2 升级上游最新合并版本复核（0 Skip 专项验证）

将远端隔离环境及 WSL 验证路径升级至包含两项已合入上游 PR 的最新主线提交后（本仓库代码零改动）：

- **TensorNetwork-NG `0.5.5`**（`base` HEAD `92c09769`，含 PR #24 `BaseMPS` 闭包循环引用修复；注：tag `v0.5.5` 为 `56161a69`，早于该修复）
- **TensorCircuit-NG `1.11.0`**（`master` HEAD `f7483deb`，含 PR #306 公开 `tc.backends.register_backend` 接口）

| 验证项目 | 结果 | 详情 |
|---|---|---|
| **目标双文件（910B3 `--jittor-device=acl`）** | **30 passed / 0 failed / 0 skipped / 0 errors** | `test_mps_optimizations.py`（25/25）+ `test_registration_compat.py`（5/5），两项原跳过用例全部执行并通过 |
| **目标双文件（WSL CPU `--jittor-device=cpu`）** | **30 passed / 0 failed / 0 skipped / 0 errors** | 与 910B3 覆盖完全一致的 30 项用例 |
| **全部 6 个集成测试文件 + `test_acl.py`（910B3）** | **138 passed / 0 failed / 0 skipped / 0 errors** | `test_backend_parity`（28）、`test_mps_qr_regression`（3）、`test_plugin`（23）、`test_registration_compat`（5）、`test_upstream_backend_contracts`（33）、`test_upstream_integration`（36）、`test_acl`（10） |
| **端到端冒烟（`scripts/acl_smoke.py --device acl`）** | **8/8 PASS** | 升级上游后全部线路数值正确性无回归 |

### 5.3 生态下游支持（TenCirPauli / TenCirChem-NG）与插件侧补强（三端联合验证）

在完成本插件 ACL 适配后，进一步推进了下游生态 **TenCirPauli**（Apache-2.0，分支 `feat/jittor-backend`）与 **TenCirChem-NG**（**Academic Public License v1.0，非商业许可**，分支 `feat/jittor-backend`）的 Jittor 后端适配（下游改动保留在各自仓库中，本插件内不做任何下游 monkeypatch），并针对验证中暴露的两类通用插件缺口在本仓库中做了干净修复：

1. **ACL 复数/宽精度算术与设备驻留补齐（`src/jittor_tensorcircuit/_acl.py`）**：将 `add` / `subtract` / `multiply` / `divide`（含正反运算符与就地版本）统一纳入 `has_acl_backend()` 门控的 ACL 算子调度——`complex64` 走 NPU 原生 `float32` 实数视图分解（零 CPU fallback），`float64` / `complex128`（含与 Python 标量混合运算，如 `-3 * x`）经 `acl_cpu` 保精度执行并保持操作数、结果与梯度均驻留在 `"device"`；新增 106 项 ACL 回归用例（`tests/unit/test_acl.py`）。
2. **序列 `convert_to_tensor` 可微组装与 `numpy()` 兼容（`src/jittor_tensorcircuit/backend.py`）**：当 `K.convert_to_tensor` 收到包含 `jt.Var` / `BatchedVar` 的扁平或嵌套 `list` / `tuple` 时，先做树级 dtype 提升再经 `self.stack` 组装，避免原 `jt.array` 静默断开计算图与将 `float64` 降为 `float32`；同时令 `K.numpy(np.ndarray)` 透明透传，与 TensorCircuit 上游 NumPy / JAX 后端契约一致；新增 12 项自动微分与转换回归用例（`tests/unit/test_autodiff.py`）。

**三端联合功能验证结果（WSL CPU / NVIDIA RTX 4060 CUDA 12.2 / 昇腾 910B3 CANN 8.0.RC3）**：

| 平台 | `jittor-tensorcircuit` | `TenCirPauli` (`tests/test_jittor.py`) | `TenCirChem-NG` (`tests/test_jittor_backend.py`) |
|---|---|---|---|
| **WSL CPU** | 181 passed / 0 failed / 122 skipped | **17 / 17 PASS**（另 NumPy/JAX 回归 121/121） | **30 / 30 PASS**（完整矩阵 128/0，NumPy/JAX 回归 93/0） |
| **NVIDIA RTX 4060 CUDA 12.2** | `gpu_smoke.py` PASS，生态原语探测 **38 / 38 PASS**，目标单测 26 passed / 0 failed | **17 / 17 PASS** | **30 / 30 PASS**（完整矩阵 128/0） |
| **昇腾 910B3 ACL（`use_acl=1`）** | `acl_smoke.py` **8 / 8 PASS**，249 passed / 0 failed / 2 skipped（仅多卡测试跳过） | **17 / 17 PASS**（含 20 步 PySCF H₂ VQE 及全部严格设备驻留校验；远端回归 57/57） | **30 / 30 PASS**（完整矩阵 128/0） |

---

## 6. 已知边界与后续方向

- **硬件图捕获（`record=True`）**：在缺少 `aclmdlRI` 的 CANN 8.0.RC3 环境下，`K.capture_step(..., record=True)` 会自动回退到可复用的整图回放（replay），数值与训练逻辑完全正确，待升级至支持 `aclmdlRI` 的 CANN 版本后可进一步启用硬件录图。
- **DLPack 外部互操作**：ACL 张量暂不支持作为外部 CUDA 设备指针导出给 CuPy 等 CUDA 消费方，仅保障 Jittor 内部零拷贝往返。
- **NVIDIA CUDA 真机复核**：已在本地 **NVIDIA GeForce RTX 4060（8 GB，CUDA 12.2）** 上完成真机复核——`gpu_smoke.py`、`test_acl.py`、`test_device.py`、`test_dlpack_layouts.py`、`test_cumsum.py`、`test_lexsort.py`、38/38 生态原语探测以及 `TenCirPauli` / `TenCirChem-NG` 全套 Jittor 用例全部通过，确认零 ACL 路由或代码回归；本地精简版 CUDA 工具包尚缺 `cusolverDn.h` 与 `cupy`，完整跑通 `test_qr_fastpath.py` 与 `test_first_order_linalg.py` 的 CUDA 用例需在具备完整 cuSOLVER 头文件与 CuPy 的环境执行。
- **昇腾性能优化（后续阶段）**：当前版本以功能正确性为目标，后续可在保持测试全绿的前提下进一步探索 AscendC 自定义 Pauli 融合算子、更高版本 CANN 的原生复数与 `aclmdlRI` 图捕获支持，以及 NPU 基准性能评测。
