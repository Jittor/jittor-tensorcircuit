# 插件收尾差分审计（2026-11-03，静态）

范围：`jittor-tensorcircuit` 相对 HEAD `ef66b6cb38bee75a57e4ccd503a5c04b0bcb5a33` 的全部 `src/`、`tests/` 改动及三个新增测试文件；另读待应用的 `sample_state_int64.apply-patch`。只读源码、Git diff、AST、标准库 `runpy`，没有导入 Jittor/TensorCircuit/PyTorch、启动框架或修改仓库。本备忘不表示正在运行的 CPU/CUDA 1510 项已经通过。

## 发现（已修复并双端定向验收）：默认 vmap 的 Sequence 参数兼容性回归

`src/jittor_tensorcircuit/_native_vmap.py:31` 的 `_selected_argnums` 只接受 `int` 或 `tuple/list`。此限制原本仅属于显式 native 路径，本轮默认 loop 接入该 helper 后也受其约束。旧默认实现使用 `tuple(vectorized_argnums)`，因此 `range(1)` 原先有效，现在在创建 wrapper 时抛出 TypeError。`TensorCircuit ExtendedBackend.vmap` 的公开声明是 `Union[int, Sequence[int]]`；`range` 是合法整数 Sequence，故不是新增需求。

无需框架的源码执行证据：标准库 `runpy.run_path` 读取 helper，`tuple(range(1)) == (0,)`，但 `_selected_argnums(range(1))` 抛出 `TypeError: vectorized_argnums must be an integer or sequence of integers`。进一步按主代理要求审计，使用 AST 从 HEAD 原样提取默认 vmap 方法，以 NumPy stand-in 实现 tree/stack，仅运行该方法；`(np.int64(0),)`、一维 int32/int64 NumPy 数组、整数 generator/list_iterator、range 全部能正确映射，当前 helper 均拒绝。因此只接受 `collections.abc.Sequence` 尚不足以恢复原有兼容性（NumPy 数组、iterator 并不属于该 ABC）。

修订建议：恢复非文本 iterable 的 `tuple(vectorized_argnums)` 规范化，使用 `operator.index` 接受 Python/NumPy 的整数元素，同时明确拒绝 str/bytes/bytearray 和浮点元素；其余空序列/越界/重复/不等 batch 检查不变。按需补已证明有效输入的 loop/native 定向回归，不扩大为任意泛型 transform。没有直接更改冻结代码。

## 测试及保护完整性

- 无 `src/` 或 `tests/` 文件删除，`conftest.py` 没有变更。
- AST 比较发现仅三个旧测试名消失，均有明确继承：cumsum 的“禁止 native scan”改为“必须走 native scan，仍禁止 numpy_code”；两个 native 无效参数测试更名为通用 vmap 测试，并保留所有旧 case、扩展 loop/native 两种模式。无有效覆盖被静默删除。
- 已有 cumsum 的 dtype 参数保留并增加 complex128，空输入增加 case。已有 float64 的 `(atol, rtol)=(2e-12, 2e-12)` 和 float32/complex64 的 `(2e-6, 2e-5)` 不变；新 complex128 使用更严的 float64 门槛。其余已有测试没有容差放宽。新增测试自身的独立容差不冒充既有要求变更。
- 本轮新增 skip 只有两处设备适用范围：CPU profile 不执行 CUDA graph recording，以及 CPU profile 不执行 ambient CUDA 下的 CPU 输入控制；没有新增 xfail。新增框架测试使用 `jittorb`/`jittor_device` fixture，没有自行切全局 backend/dtype/CUDA profile。显式 construction placement 的局部控制有 finally 恢复。
- 原有 AD 实标量损失、浮点/复数目标限制、QR rank、高阶限制、整数异常等保护没有在差分中删除。vmap 的重复/负索引、batch、异常不重试等检查被共用和加强，而不是绕过。

## Runtime 边界结论

除上述 Sequence 回归外，本轮实际差分未发现另一处可由源码确定的新增简单合同错误；这个结论限于固定核心 d373fc34b 和明确公开的有限合同，不表示任意 transform 或旧核心兼容。

- capture 输入限定 plain container/Var/不可变 Python 标量；rich container 拒绝 replay，输入别名和变更有回归。内部 AD 可用不等于 replay 输出可外部 AD；`jit` 仍保持原 eager 合同。RNG 入口自身持有 barrier，因此直接使用 core capture 也能触发保护。
- `_native_random._draw` 在 `keep_graph=0` 内完成独立随机叶子的强同步，不 host-fetch；原 CUDA uniform 端点归一化和限制保留。纯 core exactly-once 缺口仍由 core-gaps 3.22 单独追踪，插件 workaround 不泛化为 core 已修复。
- 公共 `K.cumsum` 的低精度 CPU widening 使用与原生 scan 同源的 `dispatch_context`，不以 `.cpu()` 后主机驻留误判执行后端；BatchedVar 使用物理 Var 解析。空输入、轴验证和整数提升保留。此保护不涵盖 SVD 误差截断内部直接 `jt.cumsum` 的调用。
- pending `device` 对 host-copy 优先返回 CPU，再处理显式 placement，legacy fallback 保留。要区分 legacy FollowRuntime 的 `.cpu()` staging 与 explicit placement 的 `.cpu()` 真正 CPU copy，不作笼统等同。
- `switch` 现在以整数协议拒绝浮点索引，避免静默截断；负索引和越界仍保留 Python sequence 语义。

## 待应用 sample_state 补丁

已读 `sample_state_int64.apply-patch`，归一化放在两端的 timed public sample 调用内；只接受原生 int32/int64 后转 int64，非法 dtype 在 cast 前拒绝，保存原生 dtype 元数据。输出 shape/dtype/精确整数比较、完整态/概率及 NumPy inverse-CDF 检查保留，额外再对同一 status 重采样并与 timed 输出精确比较。因此这不是通过 comparator 的隐式 cast 掩盖 dtype 错误，也未隐藏 full-state 不一致。它修正基准工作负载的整数宽度合同，不改插件公开 sample API。当前尚未应用/运行，不应声称该补丁已验收。

## 审阅快照

- backend.py SHA256：`6d27bd994da7fec121683087d793184385e0dbe8150a09cfecf88dd99f2f8a2a`
- _native_random.py：`47be8e6b589b16fd27bc4f6f38a3b92e48b7f30a8ae6ace24b2f10a3cbbe82f7`
- _native_vmap.py：`fc0c2139e3d32036babc24a2ec735f47e7ed858f89572f9f969f4fdf1cd1f7c4`
- sample_state_int64.apply-patch：`ec29f97e191ab104f4e1cc81b73d1adfc555dfee1394998866a2d4383a0257dd`

## Sequence 修复应用状态

主代理结束旧测试并授权后，已应用 `STATE/vmap_sequence.apply-patch`，仅修改 `_native_vmap.py` 和 `test_native_vmap.py`。恢复非文本 iterable 规范化，整数元素采用 `operator.index`，保留所有已有边界检查。增加 24 个参数化节点：14 个整数 iterable 两次调用/设备/数值检查，10 个文本/浮点拒绝检查。AST、Black 两文件检查、目标模块 mypy、diff check 已通过。首次 mypy 的单元素 tuple 推断由显式 `selected: Tuple[int, ...]` 注解解决，未改变行为。

应用后 SHA256：

- `_native_vmap.py`：`f49060224478db382ca2a23563003cdabd114fb6d67ea18b4bb721d2661054dd`
- `test_native_vmap.py`：`7907483ad66c964e48891c91b81457dcfe765881c5597e9925cdf3f684267c42`

统一冻结后的定向验收命令为 `STATE/run.py vmap-iterable-{cpu,cuda} --device {cpu,cuda} --timeout 1200 -- tests/test_native_vmap.py -k argnums -x`，两端结果均为 **40 passed、59 deselected**，JUnit 均记录 tests=40、failures=0、errors=0、skipped=0；receipt 均 exit_code=0、timeout=false、source_unchanged=true。

- CPU：`STATE/vmap-iterable-cpu.{log,json,xml}`，runner 总耗时 58.702 秒（非性能基准）。
- CUDA：`STATE/vmap-iterable-cuda.{log,json,xml}`，runner 总耗时 145.748 秒（包含未缓存的末尾 vvag kernel 编译，非性能基准）。

本次静态审计唯一确定的新增 API 回归现已修复且完成双端定向验证。最终完整 CPU/CUDA 各 1541 节点仍由主代理运行，不据此提前宣称全套通过；此后保持仓库源码冻结。
