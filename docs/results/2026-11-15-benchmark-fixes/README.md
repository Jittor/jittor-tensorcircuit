# 2026-11-15 基准测试中发现问题的修复

状态：插件两项、Jittor 核心一项已修复并通过回归；TensorNetwork-NG 两项修复已在
本地验证，等待提交到其上游。本轮是正确性与执行路径修复，不是新的正式性能对标。

## 1. 来源

| 组件 | 来源 |
| --- | --- |
| 插件 | 本提交（基于 `0c021120`） |
| Jittor | `quantum-core-compat@52571d644`（2.0.2），即 `c23193fd7` 加下文核心修复 |
| TensorCircuit-NG | `85b41063`（1.10.0） |
| TensorNetwork-NG | 0.5.4；第 4 节的修复为未发布补丁 |
| 硬件 | NVIDIA L20Z，驱动 550.127.08；Jittor CUDA 12.2 |

问题由四后端 GPU 基准扫描（Jittor / PyTorch / JAX / TensorFlow，TC 公共 API）
发现，最小复现与 profile 证据保存在本仓库之外的基准工作区。

## 2. capture 回放读取上一次回放结果派生的输入（Jittor 核心，已修复）

现象：`K.capture_step(K.value_and_grad(f))` 用于梯度下降，
`p = p - lr * g` 作为下一次输入。前两次回放正确，第三次回放起 loss 偏离 eager，
`refused=None`、`replayed` 正常，属于静默数值错误。CPU 与 CUDA 同样复现；
不经插件、仅用 `jt.capture_step` 的纯核心复现同样出错。

原因：该输入在回放时仍未物化，它读取上一次回放的结果缓冲区。回放在
keep-graph 窗口内把输入拷入捕获叶子，此时才执行这段待定图，而回放已经先写入了
同一批结果缓冲区。若输入在调用前已同步（`p.sync()`、`clone`、host 新建输入），
结果与 eager 逐位一致。

修复：`StepCapture._replay` 在写入前先把未物化的输入作为普通批次同步
（`514flowey/jittor@52571d644`）。核心回归
`tests/core/test_step_capture.py::test_an_input_built_from_the_last_replay_is_read_before_the_next`；
插件回归 `tests/test_capture_step.py::test_capture_gradient_descent_matches_eager`
（executor 回放与 CUDA graph 两种模式）。核心该文件 CPU 20 passed，
CUDA 49 passed、1 个加速器条件 skip。

## 3. shape 元数据制造 host 同步并阻止 capture（插件，已修复）

现象：DMCircuit 的期望值通过 TensorNetwork 的 trace 边展平，每次
`value_and_grad`（6 比特、2 层、TFIM 11 项）有 76 次 host 读回；
`capture_step` 因 “the step read a value back to the host” 拒绝回放。

原因：`shape_tensor` 返回设备上的 `jt.array`，`shape_concat` 用 `jt.concat`，
TensorNetwork 随即把结果交给 `reshape`，插件 `_shape` 再逐元素 `int()` 读回。
TensorNetwork 自带的 NumPy/JAX 后端在这里返回 host 元数据。

修复：`shape_tensor` 返回 host int32 向量；`shape_concat` 对全 host 输入在 host
拼接（int64）；`shape_prod` 对 host 序列返回 int64 计算的 Python 整数，对 Jittor
Var 保持原生乘积。新增回归覆盖无 host 读回、rank-0、int32 溢出、设备整数向量，
以及 DMCircuit 的值、梯度和 capture 回放。

效果（CUDA，同输入，两种 TensorNetwork）：

| TensorNetwork | eager 首调 | eager 后续 p50 | 每调用 host 读回 | capture + CUDA graph 回放 p50 |
| --- | --- | --- | --- | --- |
| 0.5.4 原版 | 16.0 s | 11.6 s | 0（修复前 76） | 1.87 ms（修复前拒绝） |
| 0.5.4 + 第 4 节补丁 | 14.7 s | 40.9 ms | 0 | 1.84 ms |

eager 后续调用仍慢，是第 4 节 TensorNetwork 边顺序的问题，不在插件。

## 4. TensorNetwork-NG 的两处修复（待提交上游）

1. `flatten_edges_between` 用 `set` 收集平行边，迭代顺序依对象哈希而变，
   trace 边展平的转置置换每次调用不同。Jittor 按置换生成融合 kernel，
   于是同一线路的约 1/3 调用要重新 nvcc 编译（每次约 12 s）。按边在 node1 上的
   轴排序后，30 次调用中慢调用由多次降为 0、新编译 kernel 为 0，数值不变。
2. PyTorch 后端 `shape_tensor` 返回 torch 张量：在 `torch.set_default_device("cuda")`
   下它建在 GPU 上，在 `torch.func`（TC 的 `value_and_grad`）内又被包装成无存储张量，
   随后 `shape_prod`/`reshape` 对其调用 `np.array` 均失败，使 TC 的 PyTorch 后端无法对
   DMCircuit 求导。改为返回 NumPy 形状向量（与 NumPy/JAX 后端一致）后恢复。

补丁见 [tensornetwork-ng-fixes.patch](tensornetwork-ng-fixes.patch)。三项新测试在修复前失败、修复后通过；TensorNetwork-NG 的
`network_test`、`network_components_free_test` 与 NumPy/PyTorch 后端测试共 1590 passed、
5 skipped（CPU 环境，network 测试按 numpy/tensorflow/jax/pytorch 四后端参数化）。我们没有该仓库的推送权限，
补丁需以 PR 形式提交给上游。

## 5. 仍保留的问题

- MPSCircuit 的 QR 秩检测仍对每次 QR 读回一个标量（`_qr_matrix`），capture 因此拒绝。
  单进程交替探针中，去掉读回的上界在 8 比特、χ=16 MPS 上约 8%（p50 372.7 → 344.4 ms，
  仅诊断，非正式 A/B）；秩亏分支需要第二次 QR、
  满秩分支需要保留原生高阶反向；在不增加满秩路径 QR 次数的前提下改为设备侧选择
  需要核心支持，暂不改动。
- nvcc 单个融合 kernel 编译 5–12 s，任何新形状的首调都受影响（Jittor 核心）。

## 6. 回归

| 范围 | 结果 |
| --- | --- |
| 插件全量 CPU | 1537 passed、59 skipped，exit 0 |
| 插件 CPU 新增测试（capture/shape，int64 拼接后版本） | 21 passed（shape）、40 passed + 2 个 CUDA graph 条件 skip（capture） |
| 插件 CUDA 受影响文件（shape/plugin/capture/measure/MPS-QR/QR/PyTorch 差分） | 112 passed，exit 0 |
| 插件 CUDA 扩展（eager/extended/native ops/upstream/parity/optimizer/native vmap/AD 包装） | 245 passed、1 skipped（环境缺 cotengra），exit 0 |
| 插件 CUDA 复测（shape/capture/plugin，含 int64 拼接后版本） | 43 passed |
| Jittor `tests/core/test_step_capture.py` | CPU 20 passed；CUDA 49 passed、1 skipped |
| 静态检查 | black、mypy、capability generate/check、`git diff --check` 通过 |

Jittor `tests/structure` 在本机 1596 passed、3 failed、4 skipped，失败项分别来自
本地被忽略的 `agent/` 目录、git `safe.directory` 环境与缺少 PyYAML（另有 3 个模块
无法收集），与本修复无关。
