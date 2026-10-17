# Jittor TensorCircuit 开发计划

更新日期：2026-10-17。本文维护当前基线、验收范围与下一步工作，不再逐批追加开发日志。

## 当前阶段

基础 eager complex64 CPU/CUDA beta 已通过功能和插件 wheel 安装验收，发布版本为
`v0.1.0b1`。当前处于第三阶段（阶段 C / P3）：正确性约束下的性能优化，
同时补齐用户文档和接口边界测试。前两阶段的回归要求继续作为每项优化的前置条件。

当前源码在带布局与转置梯度保护的二维 `matmul` 快速路径之上，加入 `grad/vvag`
包装复用，并完成 CPU/CUDA 全量回归和 native 批处理性能扩围。这些优化尚未进入
已发布 wheel；当前包版本号不足以区分两者，
验证和性能报告必须记录源码提交及模块哈希。发布版的固定结果见
[v0.1.0b1 说明](releases/0.1.0b1.md)，性能数据见[性能开发](performance.md)。

## 范围与职责

插件实现 TensorNetwork `AbstractBackend` 和 TensorCircuit `ExtendedBackend`，
不重新实现线路类。以公共 API 合同和真实量子工作流为准，阶段性对标
`PyTorchBackend` 的已有实现；不复制参考后端已确认的数值或合同错误。

- 插件负责适配、可微原语组合、明确拒绝不支持的路径及差分测试。
- Jittor 核心负责 dtype、计算图、batching rule、kernel、设备和存储生命周期。
  范围小且能独立验证的修补可本地处理；跨层状态、存储体系等较大改动记录到
  [core-gaps](jittor-core-gaps.md)，等待上游。
- TensorCircuit-NG 保留线路、gate、expectation 和 contraction 实现；
  TensorNetwork-NG 为直接依赖，不维护单独 fork。

`_gmres`、`cholesky`、`eigs`、`eigsh`、`schur`、`special_jv` 在当前
PyTorchBackend 也没有具体实现，保留为 missing，但不阻塞本阶段对标。

## 固定基线

以下是最近完成验证的基线，不表示已测试上游之后的所有更新。

| 组件 | 验证版本 |
| --- | --- |
| 插件源码 | 基于 `b6e54ee8ffee457c1da5a3b7b96f1a023618f191` 的 P3 候选；`backend.py` SHA256 `0a7bb9e3cc1966d3194d1ac9ca2da6c5c4e11ccef511c694ada2e674cd37872a`，其余运行时模块未变 |
| 已发布插件 | `v0.1.0b1` wheel，与上述源码候选分开验证 |
| Jittor | `2.0.0`；实测 `73bffaed571cd1b734b3cd9577e447f08cb263ea` |
| Jittor 公共源码 | `2.0-refactor@659e6a47f42466ba407f2d453c0d1224ba5ca0c6`，与实测 tree `e0d9446028b39d63d5028837db4971c89c6686ef` 相同 |
| TensorCircuit-NG | `e606e50b3b692315ea67f8c9da0378094570e77c` |
| 依赖与参考 | Python 3.11.13、NumPy 1.26.4、SciPy 1.17.1、TensorNetwork-NG 0.5.1；独立 PyTorch 2.5.1+cpu 与 2.5.1+cu121 |
| CUDA 验证环境 | CUDA 12.2.140、cuDNN 8、CuPy 13.6.0、NVIDIA L20Z；Jittor 实际编译目标 sm90 |
| CUDA 性能参考 | 另建真实 PyTorch CUDA 环境，使用其 wheel 的 CUDA 12.1/cuDNN 9.1；同一物理 GPU、关闭 TF32，不混入 Jittor toolkit |

Jittor 与 TensorCircuit 使用固定源码 editable 安装。源码回归显式选择插件 checkout，
wheel 验收则清除 `PYTHONPATH` 并核对 site-packages 来源；两者不能混记。
安装和 profile 配置见[安装指南](installation.md)。

## 当前验收

2026-10-17 对上述 P3 运行时源码完成以下验证；全量回归与性能扫描使用相同的五个
运行时模块哈希，精确来源及计时口径见[性能 §7](performance.md#7-当前-p3-候选批量线路与-cuda-扩围)。

| 验证 | 结果 | 范围说明 |
| --- | --- | --- |
| 完整 CPU | 919 passed、8 skipped | 927 节点；skip 均要求真实 CUDA 设备 |
| 完整 CUDA | 926 passed、1 strict xfailed、0 skipped | 927 节点；唯一 xfail 为 CuPy 13.6 负 stride producer |
| AD 与 native 批处理定向 | CPU/CUDA 各 74 passed | 包装复用、pytree/alias、异常恢复、梯度与设备 |
| 纯工具回归 | 95 passed | 文档示例解析、性能工具与来源/依赖版本校验 |
| 性能数值门禁 | CPU 16 项、CUDA 21 项通过 | TFIM 批量值/梯度与 CUDA 连续二维矩阵；不是全接口性能验收 |

两端完整会话均退出 0，上一轮 878 个节点（含原 beta 的 786 项）全部保留；新增
11 项包装复用测试和 38 项性能工具检查全部通过，skip/xfail 范围未放宽。
源码哈希、完成标记和 JUnit XML 已核对。CPU 跳过的八项均在 CUDA 通过，
cotengra 收缩节点实际执行。Black、mypy、capability check 和 diff check 通过。
完整会话后更新了能力评估元信息及其固定基线断言，随后单独复验全部 95 项纯工具测试；
运行时源码和数值测试未再改变。
这些是源码回归，不是优化后新 wheel 的安装验收，也不是性能计时。

支持范围保持为四类基础线路、测量/采样、一阶 AD、真实设备迁移和 complex64 eager：

- Circuit 的常用门、state/expectation、实标量损失及一阶梯度。
- DMCircuit 的非平凡混态输入、常见噪声通道及噪声参数梯度。
- MPSCircuit 的 state、最大 rank 与绝对/相对误差组合截断、稳定 rank 梯度；
  CUDA 测量/采样保留 2/3/5 比特重复 lazy 构图、概率和真实设备检查，无逐索引同步。
- U1Circuit 的常用守恒门、to-dense、expectation、梯度及保持粒子数的采样。
- 多参数/pytree/alias 求导、SGD/Adam 独立快照、随机状态恢复和设备合同的既有回归。

定向高阶测试包含良态 linalg/HVP，但不覆盖任意退化谱、callback、变换组合或完整
complex128 profile。详细使用边界见[使用指南](usage.md)，未解决核心问题只在
[core-gaps](jittor-core-gaps.md)维护；当前声明的基础 beta 范围内无已确认的核心 P0。

能力矩阵覆盖 180 项：145 个具体实现、29 个继承 fallback、6 个 abstract stub；
CPU complex64 评估为 **51 verified-pass、40 partial、16 functional-fallback、
67 unverified、6 missing**。同名实现缺口为零不代表语义 parity 完成，线路回归也不
自动提升每个接口状态。逐项范围和历史评估来源以[生成矩阵](backend-capabilities.md)为准。

## 下一步优先级

1. **文档交付收口。** TensorCircuit-NG 上手示例的 CPU/CUDA 验证已完成，源码仍按约定
   保留本地，未推送或上线；其全站严格构建尚未通过，不能写成“文档已发布”。详见下节。
2. **插件性能优化。** 小型 CPU/CUDA batch 1/2/4/8 与 6 比特控制组、AD 包装复用已完成；
   继续扩大 qubit/depth 和实际线路覆盖，试验内部完成 AD 的确定性 `capture_step`，
   分解首次调用、pytree 和收缩规划成本，并补矩阵 backward/batched/布局及峰值内存。
   默认 loop、NumPy RNG、eager jit 不自动切换；具体顺序及量化门槛见
   [性能计划](performance.md#3-优化顺序与责任划分)。
3. **上游协作。** 优先反馈 CUDA GEMM 转置中间节点 AD 和 complex GEMM 加速需求。
   core-gaps 区分已实测错误、源码风险和未覆盖范围；插件已有保护不等于核心问题关闭。
4. **语义扩围。** 从 `convert_to_tensor/cast/item`、tree 往返和 `cond/switch` eager
   合同继续补测试；再扩展 complex128、复杂 Jacobian/Hessian、退化 linalg、
   optimizer 大参数组/快照、sparse 空输入和跨设备互操作。未测项目不自动列为核心缺陷。

已有可运行路径可以继续推进，不必整体等待 Jittor。任何优化都先明确支持条件与回退
边界，再证明数值和性能收益；小矩阵提速不能外推为 VQE 或 CUDA 整体加速。

## TensorCircuit-NG 文档交付

截至 2026-10-17，`docs/source/jittor.rst`、backend API 页面及相关导航已在本地补充，
沿用上游英文 RST 格式；未修改 TensorCircuit 运行时代码。

2026-10-16 使用独立 beta wheel 环境执行实际 RST 中的具名代码块：CPU 6 个代码块、
15 项检查，CUDA 7 个代码块、17 项检查，均通过。覆盖 Bell 态、解析梯度、完整批量
值/梯度、采样重放、MPS 截断和 host fetch 前真实设备；不替代后端全量验收。

独立 Sphinx 9.0.4 文档环境禁用 Notebook 执行，以相同严格参数构建原版和修改版。
两者均有 6095 WARNING、57 ERROR 并退出 1；归一化后诊断一致、增量为零，新页面
与导航有效。因此结论仅为“示例通过、增量无新增诊断”，不是全站严格构建通过。
后续需明确处理或隔离既有构建问题，再按单独授权提交和发布 TensorCircuit 文档。

## 验证与维护

Jittor 与真实 PyTorch 必须在独立解释器运行，通过 JSON/禁用 pickle 的 NPZ 交换。
随机分布不比较跨框架同 seed 的逐元素序列；分别检查各自重放、支撑集和统计分布。
测试使用 `jittorb`/`jittor_device` fixture，设备断言放在 host fetch 前。

从已配置开发环境的插件根目录执行；不同 profile 的编译和测试串行进行：

```bash
bash scripts/setup_torch_reference.sh
export JT_BUILD_USE_MKL=0
source scripts/activate_cpu.sh
python -m pytest -q --jittor-device=cpu
python example.py

source scripts/activate_gpu_jtcuda.sh
CUDA_VISIBLE_DEVICES=0 python -c 'import jittor; import pytest; raise SystemExit(pytest.main(["-q", "tests", "--jittor-device=cuda"]))'

black --check src tests example.py tools
mypy src
python tools/backend_capabilities.py check
git diff --check
```

先跑受影响的定向差分，再跑完整 CPU；涉及构图、AD、设备、batching 或生命周期时，
重跑完整 CUDA。检查完成标记、退出码、节点集合和 skip/xfail 原因，不把编译等待、
中断或缺少 oracle 算通过。保留既有测试，不放宽容差换取速度。

能力状态只编辑 `backend-capabilities.overrides.toml` 后运行
`python tools/backend_capabilities.py generate` 和 `check`，不手改生成文件。
更新评估元信息时同步生成器；已解决问题从 core-gaps 删除，证据保留在回归测试、
对应提交和实验归档中，不再向本计划追加历史流水账。

## 工作区与证据

后续开发使用共同父目录下的 `jittor-tensorcircuit`，分支为
`xiahzuo/jittor-backend-p3`。lab 下的 integration-plugin 曾用于隔离整合和 beta
验收，不是独立项目；保留其历史 checkout 不代表另有一套待推送代码。
主目录切换分支不自动切换已安装的 Jittor 核心，运行前仍需核对上述依赖基线。
不要上传虚拟环境、编译缓存或原始运行目录。

以下证据保存在开发工作区的共同父目录中，未随仓库分发：

| 归档目录 | 内容 |
| --- | --- |
| `jittor-lab/_state/tensorcircuit-beta-20261015/` | beta 源码、官方 core、独立 wheel 验收与完整性检查 |
| `jittor-lab/_state/tensorcircuit-docs-perf-20261016/` | TC 文档示例/构建、发布 wheel 性能基线、capture 探针 |
| `jittor-lab/_state/tensorcircuit-plugin-perf-20261016/` | `02c68b1` 性能对照、CPU/CUDA 全量、转置 AD 复现及源码哈希 |
| `jittor-lab/_state/tensorcircuit-p3-perf-20261017/` | 包装复用对照、37 项性能比较、CUDA oracle、927 节点 CPU/CUDA 全量与完整性审计 |

旧阶段日志从活动文档中移除，仍可通过 Git 历史和既有归档追溯；不将旧失败或旧 skip
当作当前状态，也不删除原始实验材料。
