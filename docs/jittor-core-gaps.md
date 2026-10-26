# TensorCircuit PyTorch 对标所需的 Jittor 核心能力

状态：2026-10-13 切换到 Jittor 2.0.0（`Jittor/jittor` 的 `2.0-refactor@659e6a47`），在 CPU/CUDA 上重跑插件测试与 §3 的全部复现；§2 的已有缺口均未变化，新增 §3.9–§3.11。TensorCircuit 官方测试差分仍是 2026-10-10 在 `refactor-2.0@34441610` 上的结果，未在新基线上重做

更新日期：2026-10-13

基线：`Jittor/jittor` 的 `2.0-refactor@659e6a47f42466ba407f2d453c0d1224ba5ca0c6`（2026-10-13，“Refactor 2.0 (#18042)”），包版本 `2.0.0`。此前的基线是 `514flowey/jittor` 的 `refactor-2.0@34441610a2294f02f7e505e68768f4c11cba36ae`，§1.1 第 1–3 项的数字来自那次审计。对照为 TensorCircuit-NG 1.8.0（PyPI）`PyTorchBackend` + PyTorch 2.5.1 CPU，运行在独立进程/环境中。设备为 RTX 4090（CUDA 12.2）；CPU 使用默认 `use_mkl` 配置。原始日志与探针脚本不纳入版本控制。

## 1. 边界与记录口径

需要提交给 Jittor 维护者的正确性问题（结果错误或进程崩溃）已整理为独立文档 [`jittor-correctness-report.md`](jittor-correctness-report.md)，性能问题整理为 [`jittor-performance-report.md`](jittor-performance-report.md)，都附有可直接运行的复现与实测输出。

本文记录 JittorBackend 与 TensorCircuit PyTorchBackend 之间**仍未对齐的功能缺陷**。§2–§3 是需要 Jittor 核心处理的问题，每项都附有**只依赖 Jittor 与 NumPy、不导入本插件或 TensorCircuit 的复现**；§5 是插件或集成层的剩余问题。已关闭问题的证据在 `development-plan.md`，本文只在 §6 留索引。

以下不算核心阻塞：插件缺少薄包装或差分测试、可由现有可微原语正确组合的算法，以及 PyTorchBackend 自身未实现的接口。只有涉及 dtype、计算图、batching rule、kernel、device、allocator、Python 协议或生命周期，或插件只能通过错误降精度、不可接受的 host round-trip/densify/逐样本循环才能实现时，才升级为核心问题。

优先级：P0 为静默错误或基础工作流阻塞；P1 为其他功能/正确性缺口、进程级崩溃及严重性能退化；P2 为原生性能与扩展合同。

### 1.1 本轮审计方法

1. **官方测试差分**：取 TensorCircuit-NG v1.8.0 `tests/` 中使用 `tfb`/`jaxb`/`torchb` fixture 的用例，把三个 fixture 都映射到同一个目标后端，分别在 PyTorch 环境和 Jittor 环境运行，按用例 ID 对比。本轮排除 10 个在 PyTorch 上同样失败、而在 Jittor 上被默认循环 vmap 拖到数十分钟以上的用例（`test_noisemodel`、`test_general_noisemodel` 与 classical shadows 的 `test_jit`/`test_state`/`test_ent`，见 §5），按测试文件分 4 组并行运行，比较 963 个用例：都通过 690、都失败 106、Jittor 通过而 PyTorch 失败 92、**PyTorch 通过而 Jittor 未通过 12**（10-09 审计为 68）。这 12 个中：6 个 `torch_interface` 因 Jittor 环境按项目规则不装 torch 而跳过；3 个 `test_optimizers` 来自测试本身；3 个是分组运行时各组首次 `import jittor` 触发解释器重启（`SystemExit: 3`），先 import jittor 再启动 pytest 单独重跑后全部通过。**没有剩余的功能性差距。** 30 比特 `test_large_scale_sample` 通过（969 s），qudit 版与 PyTorch 以同一断言失败。Jittor 通过而 PyTorch 失败的 92 个中，多数是 `torch.func.vmap` 不允许映射函数内 `.item()`/`requires_grad_()`，以及 PyPI TC 1.8.0 的 PyTorchBackend 缺少 `log`；它们不计为 Jittor 缺陷，也不能当作 native vmap 能力的证据。
2. **核心复验**：§2 的每一项都用下文的独立脚本在 CPU 与 CUDA 上运行；参考值来自独立 PyTorch 进程或解析值。
3. **插件全量测试**：CPU 686 通过，CUDA 688 通过；剩余失败只有能力矩阵工具需要同级 TC 源码、PyPI TC 1.8.0 中 PyTorch `softmax` 的参考端 bug，以及 CUDA 上 CuPy 负 stride 生产端的 strict xfail。
4. **2026-10-13 `659e6a47` 复验**：不含 PyTorch 参考环境（差分用例跳过）；2026-10-15 补跑插件的 PyTorch 差分（`-m reference`，CPU），169 个全部通过，见 `development-plan.md` §3.18。CPU 518 通过；CUDA 521 通过，另有 CuPy 负 stride 的 strict xfail。两边唯一的非环境失败是 CUDA 上的 SGD 状态恢复，原因见 §3.9，现已标为 strict xfail；能力矩阵检查仍需同级 TC 源码。§3 的每个脚本都在 CPU 与 CUDA 上重跑过，结果与上一基线一致。唯一的变化是 §3.1 现在会发出 `UserWarning`，但结果仍然错误。

**复现脚本注意事项**：`jt.array(numpy_array)` 不传 `dtype` 时会把 int64 收窄为 int32、float64 收窄为 float32（Jittor 的默认行为，插件 `convert_to_tensor` 总是显式传 dtype）。下文脚本都显式传 dtype；忽略这一点会得到"64 位运算出错"的假象，本轮审计就曾因此误判过一次 `fmod`。

## 2. 当前未闭合清单

**2026-10-16 状态**：`514flowey/jittor` 的 `refactor-2.0@7512faf8b`（本地 `/home/flowey/Code/jittor`，尚未进入上游）修复了以下各项，已用本文与 `jittor-correctness-report.md` 中的复现原样验证，CPU 和 CUDA 均如此：

| 项目 | 修复提交 | 新版本上的结果 |
| --- | --- | --- |
| §3.9 fused SGD 恢复状态 | `2bf7002e0` | 与参考值一致 |
| §3.1 `jt.Function` 二阶导 | `2bf7002e0` | 得到 12 |
| §3.2 整数除以零 | `2bf7002e0` | 返回 0，不再崩溃或返回垃圾值 |
| §3.6 未参与 loss 的参数 | `2bf7002e0` | 0.8，与 PyTorch 一致 |
| §3.12 复数矩阵乘法（GPU） | `d0c7ed163` | complex64 2048³ 为 1.48 ms，PyTorch 1.45 ms |
| §3.13 复数矩阵乘法（CPU） | `7512faf8b` | complex64 2048³ 为 53.5 ms，PyTorch 55.4 ms |
| `Var.clone()` 共享存储（正确性报告第 5 项） | `1a2366b4a` | clone 拥有独立存储；从 clone checkpoint 恢复的 fused SGD 与源一致 |

尚未修复的部分：
- §3.13 的 float32：没有 oneDNN 时，2048³ 仍为 6.29 s；
- §3.13 的一个复数形状：CPU complex64 64×64 @ 64×16384 在 10-16 为 15.6 ms，PyTorch 2.49 ms；2026-10-25 在 `1a2366b4a`（矩阵乘法代码未变）、独占的 qh04 上复测为 1.06 ms，PyTorch 3.04 ms，差异原因未查明；
- 插件测试 `test_optimizer_factory_restores_native_state[sgd]` 在 `7512faf8b` 的 CUDA 上仍然失败。2026-10-19 查明是另一个核心问题：`Var.clone()` 与源共享存储，fused CUDA SGD 的原地写入会改写用 `clone()` 保存的 checkpoint（`jittor-correctness-report.md` 第 5 项）。已在 `refactor-2.0` 的提交 `1a2366b4a` 中把 `Var.clone()` 改为真正的拷贝；该测试的 xfail 改为按能力判断：只有 `clone()` 仍共享存储并且运行在 CUDA 上时才会标记。

以上各项要等进入上游、并固定新的基线之后，才从本表删除。

| 优先级 | 问题 | 当前证据 |
| --- | --- | --- |
| P0 | CUDA fused SGD 在 `load_state_dict` 恢复状态后静默算错，并连带改坏源 optimizer | §3.9 脚本：CUDA 默认路径得 `[0.1137, -0.1325]`，CPU 与 `fused=False` 得 `[0.3514, 0.0675]` |
| P1 | 自定义 `jt.Function` 的二阶导数为 0（`659e6a47` 起附带 `UserWarning`，结果仍错） | §3.1 脚本 CPU/CUDA 均得 0（应为 12）；PyTorch `autograd.Function` 在反向由可微运算写成时支持二阶导 |
| P1 | 整数 `fmod`/`mod`/`floor_divide` 除以零：CPU 进程收到 SIGFPE 退出，CUDA 静默返回垃圾值 | §3.2 脚本；PyTorch 抛可捕获的 `RuntimeError: ZeroDivisionError` |
| P1 | 复数 `pow` 没有 kernel（只有 `**2` 被改写为 `sqr`） | §3.10 脚本：`a ** 3` 报 `Op 'pow' is not supported for dtype(s): {complex64}`；阻塞 TC 的 `ps2coo_core` |
| P2 | `Var` 没有持久的逻辑设备，`numpy()` 读回后与 `.cpu()` 结果无法区分 | §3.3 脚本：两者的 `location()`、`device`、`device_id`、`placement_backend` 完全相同 |
| P2 | sparse 的 coalesce/CSR/spmm 只支持二维矩阵 | §3.4 |
| P2 | DLPack 非连续导出、消费前输入校验与异常时的 ownership 清理 | §3.5 |
| P2 | 未参与 loss 的参数在 SGD 中按零梯度处理，提前开始 momentum buffer | §3.6 脚本：Jittor 0.84，PyTorch 0.8 |
| P2 | native vmap 缺少 sparse 与自定义 `numpy_code` 的 batching rule | §3.7，明确拒绝，不静默错误 |
| P2 | 函数级 compile/图缓存合同 | §3.8 |
| P2 | 高负载机器上，CPU 并行区按全部核心数启动 OpenMP 线程，单次调用多出约 0.5 s | §3.11 脚本；`OMP_NUM_THREADS=8` 后与 NumPy 后端持平 |
| P1 | GPU 上的复数矩阵乘法不走 cuBLAS，complex64 2048³ 比 PyTorch 慢 43 倍 | §3.12；2D 格点 n = 20 的期望值因此慢 15 倍，带梯度慢 30 倍 |
| P1 | CPU 上的矩阵乘法没有 BLAS，float32 2048³ 比 PyTorch 慢 421 倍 | §3.13；CPU 2D 格点 n = 20 慢 80 倍，1D `state()` n = 22 慢 9.5 倍 |

## 3. 需要核心处理的问题

所有脚本只需 `jittor` 与 `numpy`。CUDA 验证时设置 `jt.flags.use_cuda = 1`。

### 3.1 `jt.Function` 不支持高阶导数

优先级：P1。结果错误且不报错；自 `659e6a47` 起 `jt.grad` 会发出 `UserWarning: jt.grad: target 0 ... does not depend on the loss through a differentiable path`，设置 `jt.flags.missing_grad_error=1` 可改为抛错。

Owner：`python/jittor/_core/function.py`（`Function._run_call` 与 tape）、`jittor_core` 的 tape/grad 实现。

```python
import jittor as jt

class Cube(jt.Function):
    def execute(self, x):
        self.x = x
        return x * x * x

    def grad(self, g):
        return 3 * self.x * self.x * g  # written with differentiable ops

x = jt.array([2.0])
g = jt.grad(Cube.apply(x).sum(), x)
gg = jt.grad(g.sum(), x)
print(g.item(), gg.item())  # 12.0 0.0   (expected 12.0 12.0)
```

`torch.autograd.Function` 在同样写法下 `create_graph=True` 可再求导。影响：插件对秩亏 QR 的正则化反向（与 PyTorchBackend 的 `torchqr` 一致）只能用 `jt.Function` 实现，因此该路径只保证一阶导；良态输入仍走原生 QR，高阶导正常。验收：`grad` 返回值保留对输入及保存张量的计算图，二阶导与有限差分一致；或对不支持的情形明确报错，而不是返回 0。

### 3.2 整数除以零导致进程退出

优先级：P1。CPU 上是进程级崩溃，调用方无法捕获；CUDA 上是静默错误。

Owner：`src/type/common_op_type.cc` 与 `src/type/floor_divide_compute.h` 的整数 `fmod`/`mod`/`floor_divide` 模板（CPU），CUDA 对应 kernel。

```python
import numpy as np
import jittor as jt

x = jt.array(np.array([7], "int64"), dtype="int64")
y = jt.array(np.array([0], "int64"), dtype="int64")
jt.fmod(x, y).sync()   # also jt.mod / jt.floor_divide
# CPU: "[bt] crash report ... signal 8" and the interpreter exits
```

在 CUDA 上（`jt.flags.use_cuda = 1`）不会崩溃：`x=[7, 9]`、`y=[0, 2]` 时三种运算对零除数的元素都返回 `4294967295`，其余元素正确。

浮点除以零两边一致（得 `nan`/`inf`）。PyTorch 的 `torch.fmod/remainder/floor_divide` 对整数零除数抛 `RuntimeError: ZeroDivisionError`。插件目前在整数路径上先同步检查除数是否含 0 并抛同样的错误，代价是每次整数除法一次标量同步。验收：整数零除数在 CPU/CUDA 上都转为可捕获异常（或有文档化的确定结果），进程不退出。

### 3.3 张量没有持久的逻辑设备

优先级：P2；属于设计差异，插件可以部分弥补。

Owner：`src/core/var.cc`、`python/jittor/_core/var.py`（`numpy()`、`cpu()`、`location()`）。

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 1
read = jt.array(np.ones(2, "float32"), dtype="float32") * 2
read.sync(); _ = read.numpy()                       # CUDA Var read on host
host = jt.array(np.ones(2, "float32"), dtype="float32").cpu(); host.sync()
for v in (read, host):
    print(v.location(), v.device, v.device_id, v.placement_backend)
# cpu cpu 0 -1   for both
```

PyTorch 张量读回 host 后仍属于 CUDA 设备。插件的处理：经 `device_move(..., "cpu")` 或从 host DLPack 导入的张量打上实例标记，报告 `cpu`；其余在 CUDA profile 下位于 host 的张量报告 `gpu:{device_id}`。直接调用 Jittor 原生 `.cpu()` 的张量没有标记，会被报告为 GPU。验收：`Var` 暴露区分"显式放置在 host"与"缓存到 host"的属性，或设备放置变为持久。

### 3.4 sparse 的矩阵批处理范围

优先级：P2。

Owner：`python/jittor/sparse/{coo,csr}.py`。`coalesce()`、`to_csr()` 断言 `ndim == 2`，`SparseCSR` 只接受二维 shape，`spmm` 要求二维操作数（源码可直接确认）。COO 存储高维坐标、`to_dense` 高维和设备内 coalesce 均可用。验收：batched sparse 的布局合同；重复索引、zero-nnz、空行、非方阵、大 shape 不 densify、values/RHS 梯度、dtype/device 保持。

### 3.5 DLPack 剩余合同

优先级：P2。

Owner：`python/jittor/_core/var.py::from_dlpack`、`src/bindings/pyjt/dlpack.cc`、`src/mem/allocator/foreign_allocator.*`。

```python
import numpy as np
import jittor as jt

v = jt.array(np.arange(12, dtype="float32").reshape(3, 4), dtype="float32")[:, ::2]
jt.to_dlpack(v)  # dlpack.cc: non-contiguous storage cannot be exported; call .contiguous()
```

非连续导出被明确拒绝（安全，但不支持 stride 导出）；非连续导入是设备内 gather 加同步，不是共享 view；没有细粒度 stream-event 合同。源码层面：`PyLong_AsLongLong(flat_len)` 之后未检查 Python 异常，shape/stride/span、地址偏移与整数溢出需要在消费前校验，capsule 改名失败与后续构造异常时的清理有待验收（未逐项实测）。

### 3.6 SGD 对未参与 loss 的参数

优先级：P2；TensorCircuit 常规用法（所有参数都在 loss 里）不受影响。

Owner：`python/jittor/optim/algorithms/sgd.py` 及 Optimizer 的梯度收集。

```python
import jittor as jt

a, b = jt.array([1.0]), jt.array([1.0])
opt = jt.optim.SGD([a, b], lr=0.1, momentum=0.8, dampening=0.2)
opt.step((a * 2.0).sum())             # b is absent from the first loss
opt.step((a * 2.0 + b * 2.0).sum())
print(b.item())  # 0.84; torch.optim.SGD gives 0.8 (b.grad is None on step 1)
```

参数真正收到零梯度时两者一致（0.84）。中途开启 momentum、晚解冻参数已与 PyTorch 一致；ACL fused 与 FSDP 路径无硬件验证。

### 3.7 native vmap 的剩余 batching rule

优先级：P2。

Owner：`python/jittor/vmap.py`、`python/jittor/sparse/`、`src/ops/composite/numpy_code_op.cc`。sparse 没有 batching rule；自定义 `numpy_code` 在 native vmap 下明确拒绝；stateful random 由插件在 native vmap 内提前拒绝。共享 target 的逐样本梯度与 `solve` 广播已正确。

### 3.8 函数级 compile/图缓存合同

优先级：P2；不阻塞 eager 正确性。

`refactor-2.0` 已移除 `jittor.vcompiler`，没有 `jt.compile`（`hasattr(jt, "compile")` 为 False）。PyTorchBackend 在 `jit_compile=True` 时调用 `torch.compile`。插件的 `jit` 总是返回原函数；对 `jit_compile=True` 也同 NumPy/CuPy 后端一样直接忽略。之前插件对它 fail-fast，结果 TC 自己请求 `jit_compile=True` 的 `PauliStringSum2COO` 直接报错。

### 3.9 CUDA fused SGD 破坏恢复的状态

优先级：P0。结果静默错误，没有报错或警告。

Owner：`python/jittor/optim/algorithms/sgd.py`（`optim.sgd_fused` 的 CUDA kernel 原地写入输入）、`python/jittor/optim/base.py::load_state_dict`（对每个状态 Var 调用 `clone()`）。

```python
import sys
import numpy as np
import jittor as jt

jt.flags.use_cuda = int(sys.argv[1] == "cuda")
fused = None if sys.argv[2] == "None" else False
a = jt.array(np.array([1.0, -0.5], "float32"))
oa = jt.optim.SGD([a], lr=0.06, momentum=0.8, fused=fused)
for _ in range(2):
    oa.step(((a - 0.2) ** 2).sum())
b = jt.array(np.array([3.0, 2.0], "float32"))
ob = jt.optim.SGD([b], lr=0.06, momentum=0.8, fused=fused)
ob.load_state_dict(oa.state_dict())
for _ in range(2):
    oa.step(((a - 0.2) ** 2).sum())
    ob.step(((b - 0.2) ** 2).sum())
print(a.numpy())
# cpu None / cpu False / cuda False: [0.35142088 0.06750667]
# cuda None (default fused):           [ 0.11368501 -0.13247438]
```

只有一个 optimizer 时，CUDA fused SGD 的结果正确（nesterov、weight_decay 也与解析参考一致到 1e-7）。错误只在“从另一个 optimizer 的 `state_dict` 恢复后再交替 step”时出现。`load_state_dict` 已经对 Var 做了 `clone()`，所以表现为 fused kernel 的原地写入穿透了克隆、作用到共享存储上。源 optimizer 的结果也会被改坏，因此断点续训后两条轨迹都不可信。Adam 不受影响（插件 Adam 恢复测试在 CUDA 上通过）。插件测试 `tests/test_optimizer.py::test_optimizer_factory_restores_native_state[sgd]` 在 CUDA 上标为 strict xfail。用户侧规避：构造 SGD 时传 `fused=False`。验收：上面的脚本在 CUDA 默认路径下得到与 CPU 相同的结果，并移除该 xfail。

### 3.10 复数 `pow` 没有 kernel

优先级：P1。明确报错，不会静默出错。

Owner：`python/jittor/_core/ops/`（`pow` 的 Python 入口只对 `y == 2` 改写为 `sqr`）与 binary op 的 dtype 注册。

```python
import numpy as np
import jittor as jt

a = jt.array(np.array([1 + 1j, -2j], "complex64"), dtype="complex64")
print((a ** 2).numpy())  # [0.+2.j -4.+0.j], rewritten to sqr
a ** 3                   # Op 'pow' is not supported for dtype(s): {complex64}
a ** jt.array(np.array([0.5, 2.0], "float32"))  # same error
```

complex128、实数底复数指数、`jt.pow` 都一样失败（CPU/CUDA）。`log`、`exp`、乘除在复数上都可用。影响：TensorCircuit 的 `ps2coo_core` 计算 `num_to_tensor(-1j) ** num_to_tensor(ny)`，因此 `tc.quantum.PauliString2COO` 直接调用会失败。插件的 `power` 改用二进制幂（整数指数，精确）或 `exp(b·log a)` 主分支，`enable()` 为 `PauliStringSum2COO` 注册了不经过复数幂的构造函数（见 §5）。用户代码直接对复数 Var 使用 `**` 仍会遇到这个错误。验收：复数 `pow` 的值、广播、类型提升和梯度与 PyTorch 一致，零底语义与 `torch.pow` 相同。

### 3.11 CPU 并行阈值以上的 OpenMP 超订

优先级：P2；与机器负载有关，未在空闲机器上验证。

Owner：CPU codegen 的并行策略（默认线程数）。

```python
import time
import numpy as np
import jittor as jt

a = jt.array(np.ones((2, 2, 2, 2), "complex64"), dtype="complex64")
for nb in (12, 13):
    b = jt.array(np.ones((2,) * nb, "complex64"), dtype="complex64")
    for _ in range(3):
        t = time.time(); jt.nn.tensordot(a, b, dims=[[3], [1]]).sync()
    print(nb, f"{(time.time() - t) * 1e3:.1f} ms")
```

2026-10-13 在一台 128 核、load average 约 150 的共享机器上测得：默认设置下，输出达到 2^15 个元素后，每次调用都有约 0.5–0.6 s 的固定开销（float32 与 complex64 相同，不产生新的 JIT 文件，2^15 与 2^16 耗时相同）。设置 `OMP_NUM_THREADS=1/8/32` 后，同一调用为 0.4–1.5 ms。端到端结果（`OMP_NUM_THREADS=8`，在同一负载下）：16 比特 TFIM 能量 0.09 s、value_and_grad 0.13 s，NumPy 后端为 0.07 s；默认线程数时分别为 10.1 s 和 25.4 s。原因应是 OpenMP 默认启动全部 128 个线程，在已有负载时同步开销失控；CUDA 不受影响。插件不修改进程级线程设置，README 说明了 `OMP_NUM_THREADS` 的用法。验收：默认线程策略在高负载时不再出现数量级的退化，或者文档化推荐设置。

### 3.12 GPU 复数矩阵乘法没有使用 cuBLAS

优先级：P1（严重性能退化）。

```python
import time
import numpy as np
import jittor as jt

jt.flags.use_cuda = 1
r = np.random.default_rng(0)
for dt in ("float32", "complex64"):
    a = (r.normal(size=(2048, 2048)) + (1j * r.normal(size=(2048, 2048)) if dt == "complex64" else 0)).astype(dt)
    A = jt.array(a, dtype=dt); B = jt.array(a, dtype=dt); A.sync(); B.sync()
    for _ in range(2):
        jt.matmul(A, B).sync()
    t = time.perf_counter(); jt.matmul(A, B).sync(); jt.sync_all(True)
    print(dt, f"{(time.perf_counter() - t) * 1e3:.2f} ms")
```

上面是简化的复现脚本，只计时一次。下表来自同样测法的基准脚本（预热 2 次后取 5 次的中位数，PyTorch 2.5.1+cu121 作对照），2026-10-15 在 `659e6a47`、RTX 4090 上测得：

| 规模 | Jittor float32 | PyTorch float32 | Jittor complex64 | PyTorch complex64 |
| --- | --- | --- | --- | --- |
| 1024³ | 0.082 ms | 0.056 ms | 3.68 ms | 0.191 ms |
| 2048³ | 0.363 ms | 0.333 ms | 60.4 ms | 1.39 ms |

实数矩阵乘法与 PyTorch 持平，complex64 则慢 19–43 倍，说明复数没有走 cuBLAS 的 `cgemm`。

影响（官方 `scripts_v2` 基准，见 `performance-comparison.md`）：
- 1D 线路的张量收缩维度只有 2–4，几乎不受影响；
- 2D 格点 n = 20 的期望值慢 15 倍，带梯度慢 30 倍；
- MPSCircuit 慢约 2 倍。

验收：complex64/complex128 的 matmul 和 tensordot 在 CUDA 上与 cuBLAS 相差不超过 2 倍。

### 3.13 CPU 矩阵乘法没有 BLAS

优先级：P1（严重性能退化）。

用上一节的脚本，在 CPU（`jt.flags.use_cuda = 0`，16 线程，qh04 空闲节点）上测得：

| 规模 | Jittor float32 | PyTorch float32 | Jittor complex64 | PyTorch complex64 |
| --- | --- | --- | --- | --- |
| 1024³ | 655 ms | 2.30 ms | 657 ms | 7.19 ms |
| 2048³ | 6.28 s | 14.9 ms | 6.12 s | 55.7 ms |

这个构建在 CPU 上没有可用的 oneDNN/MKL（README 中提到：没有 cmake 时会警告一次，然后回退到通用 CPU kernel），连 float32 都走“广播乘法 + 归约”的融合 kernel。在 1D 线路 n = 22 的 `state()` 中，这个 kernel 占了 97% 的时间（415 ms，106 次调用）。

这与 §3.11 的线程超订是两回事：本节的数据来自空闲节点，并且已经设置了 `OMP_NUM_THREADS=16`。

影响：
- CPU 2D 格点 n = 20 的期望值慢 80 倍，带梯度超过 900 s；
- 1D `state()` 的差距随规模增大，n = 22 时慢 9.5 倍。

验收：CPU 上 float32/complex64 的 matmul 与 BLAS 相差不超过 2–3 倍；或者明确记录如何在构建中启用 BLAS。

## 4. 反馈与关闭条件

按 §2 的优先级推进。每个 issue 或关闭结论记录精确 commit、真实 CPU/CUDA 设备、独立最小复现、实际输出/traceback、参考值/容差、owner，以及验收范围和未覆盖项。本地补丁、上游说明、源码中有实现、strict xfail、环境 skip 都不等于验收通过。确认关闭后从本文删除，证据留在 `development-plan.md`。

## 5. 插件与集成侧的剩余问题（非核心）

10-09 审计列出的插件缺陷已在本轮修复，并由 `tests/test_pytorch_parity.py` 等回归覆盖：`norm` 展平求范数、`tile`、`sparse_shape`/`eye`、`searchsorted` 序列输入、`mod` 改用 `jt.fmod`、整数零除数、秩亏 QR/RQ 的正则化反向、`device` 读回后的逻辑设备、`tc.interfaces` 与 autoray 注册。仍然存在的：

| 优先级 | 问题 | 说明 |
| --- | --- | --- |
| P2 | 默认 `vmap`/`vvag` 遇到无 batching rule 的算子时回退为 Python 循环 | 2026-10-25 起默认先走核心 batching，官方 vmap 基准从慢 8–260 倍变为与 PyTorch 持平或更快（`performance-comparison.md`）。函数内用到 `.item()`、主机拷贝、依赖数据的控制流、stateful random 或 sparse 时，包装器回退为循环并在之后一直用循环；回退前的那次尝试已经执行过一次函数，函数外的副作用会多发生一次。这类用例（如 `sample_expectation_ps_noisfy`）的耗时和内存仍随批量线性增长，需要扩大 native 覆盖 |
| P2 | 旧核心上秩亏 QR 检测每次都做一次 `.item()` 主机同步 | 2026-10-25 起，插件在 `enable()` 时探测 `jt.Function` 的反向是否可再求导（§3.1）。可以时，带梯度的 QR 一律走正则化一阶反向，`q, r` 仍来自原生 QR，高阶导沿原生图走，不再同步；MPSCircuit n = 40、χ = 64 的 534 次同步降为 0。上游 `659e6a47` 探测为否，保留原来的检测与同步 |
| P2 | 直接调用 `tc.quantum.PauliString2COO` 仍然失败 | 受 §3.10 限制。`PauliStringSum2COO`/`PauliStringSum2Dense`、`heisenberg_hamiltonian(sparse=True)` 等走插件注册到 `PauliString2COO_jit["jittor"]` 的构造函数，不受影响 |
| P2 | 秩亏 QR/RQ 的高阶导 | 旧核心受 §3.1 限制，正则化路径的二阶导是静默的 0。新核心上一阶导在秩亏点也走正则化反向（与 PyTorch 一致），二阶导则经过原生 QR 反向，在秩亏点会因奇异 solve 报错，而不是返回错误值；良态输入的二阶导与有限差分及 PyTorch 参考一致 |
| P2 | 整数除法的零除数检查需要一次标量同步 | 绕过 §3.2；核心修复后可去掉 |
| P2 | 原生 `.cpu()` 放置不被 `device()` 识别 | 见 §3.3；经插件 `device_move` 放置的张量正确 |
| P2 | `torch_interface` 系列未测 | Jittor 主环境按项目规则不装 torch；转换路径依赖已注册的 interfaces 与 DLPack |

`test_optimizers` 的失败来自测试本身：`get_opt()` 只为 tensorflow/jax/pytorch 写了分支，对其他后端直接 `raise ValueError`。

## 6. 本轮及上一轮关闭的问题

证据见 `development-plan.md` §3.14–§3.17。

- 插件（2026-10-13，`659e6a47`）：`PauliStringSum2COO`/`PauliStringSum2Dense` 及依赖它们的哈密顿量模板恢复可用（`jit` 忽略 `jit_compile=True`，并注册不经复数幂的 Pauli 串构造函数）；`power` 支持复数操作数。原先记为插件侧的“CPU 15 比特性能断崖”查明是 §3.11 的线程超订，不是插件问题。
- `34441610`：分配器并存 block 上限（30 比特 1024 次张量网络采样现在通过，969 s）；`Var.__complex__`（`complex(v)`、`np.asarray([复数 Var])`）；`Var @ ndarray` 与外部对象 `__rmatmul__` 回退；transpose 置换改为运行时参数（随机 12 维置换热身后 +0 编译、约 1 ms），DMCircuit 不再每次重编译。
- `6a850ea5`：张量维度上限 10 → 32；复数 `jt.norm`；二元数字协议槽返回 `NotImplemented`；秩亏 QR 在 CUDA 上不再静默产生 NaN；无 cmake 时 oneDNN 回退。
- `316e1fe7`：CUDA 原生 RNG 非零状态恢复；浮点 `floor_divide`/`fmod` 边界；DLPack 零元素 CUDA buffer；SGD 首次 momentum；native vmap 共享 target 与 `solve`；复数 inv/QR 二阶导；COO 设备内 coalesce。
