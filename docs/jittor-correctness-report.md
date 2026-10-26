# Jittor 2.0.0 正确性问题报告

来源：TensorCircuit-NG 的 Jittor 后端插件（`jittor-tensorcircuit`）在适配与测试中发现的核心问题。

本文只收录**结果错误**的问题：静默返回错误数值，或者进程直接崩溃。每一项都附有只依赖 `jittor` 与 `numpy` 的独立复现脚本，不需要本插件或 TensorCircuit；输出是按下文环境实际运行所得。

## 状态更新（2026-10-16）

`514flowey/jittor` 的 `refactor-2.0` 分支提交 `2bf7002e0`（“fix SGD and jt.Function and fmod”，本地 `7512faf8b` 包含此提交，尚未进入上游）修复了本文的 4 个问题。下文的 4 个脚本在 `7512faf8b` 构建的 wheel 上原样运行：

```text
cpu  fused=default a=[0.35142088 0.06750667] reference=[0.35142094 0.06750669]
cuda fused=default a=[0.35142094 0.06750667] reference=[0.35142094 0.06750669]
cpu  first=12.0 second=12.0 (expected 12.0 12.0)
cuda first=12.0 second=12.0 (expected 12.0 12.0)
cpu  fmod         exit=0 RESULT [0 1]
cuda fmod         exit=0 RESULT [0 1]
cpu  floor_divide exit=0 RESULT [0 4]
cuda floor_divide exit=0 RESULT [0 4]
cpu  b=0.8000 (torch.optim.SGD: 0.8000)
cuda b=0.8000 (torch.optim.SGD: 0.8000)
```

`mod` 的结果与 `fmod` 相同。整数除以零现在返回 0：既不崩溃，也不再返回垃圾值，但与 PyTorch 抛出 `RuntimeError` 的行为不同；插件仍在调用前检查除数，以保持 PyTorch 语义。

**已查明（2026-10-19）**：插件测试 `tests/test_optimizer.py::test_optimizer_factory_restores_native_state[sgd]` 在 `7512faf8b` 的 CUDA 上仍然失败，是另一个核心问题：`Var.clone()` 与源共享存储，而 fused CUDA SGD 原地写入动量缓冲区，所以用 `clone()` 保存的 checkpoint 会在源 optimizer 继续 step 后被改写。见第 5 项，已在 `refactor-2.0` 上修复。



| 项目 | 版本 |
| --- | --- |
| Jittor | `Jittor/jittor` 的 `2.0-refactor` 分支，提交 [`659e6a47f42466ba407f2d453c0d1224ba5ca0c6`](https://github.com/Jittor/jittor/commit/659e6a47f42466ba407f2d453c0d1224ba5ca0c6)（“Refactor 2.0 (#18042)”），包版本 `2.0.0`，从该提交构建 wheel 后安装到独立 venv |
| Python / NumPy | 3.11.13 / 1.26.4 |
| CPU 编译器 | g++ 11.5.0，Linux 6.1.188 x86_64，默认 `use_mkl` 配置 |
| GPU | NVIDIA GeForce RTX 4090，驱动 580.178.04，CUDA 12.2（nvcc V12.2.140） |

运行方式：每个脚本的第一个参数是 `cpu` 或 `cuda`。CUDA 运行时设置 `JT_BUILD_NVCC_PATH` 指向 nvcc。

```bash
python repro_xxx.py cpu
JT_BUILD_NVCC_PATH=/path/to/nvcc python repro_xxx.py cuda
```

## 问题一览

| # | 问题 | 设备 | 表现 | 严重程度 |
| --- | --- | --- | --- | --- |
| 1 | `load_state_dict` 恢复状态后，默认的 fused SGD 同时改坏源 optimizer 与目标 optimizer | CUDA | 静默错误 | 高 |
| 2 | 自定义 `jt.Function` 的二阶导数为 0 | CPU、CUDA | 错误值，仅有 `UserWarning` | 中 |
| 3 | 整数 `fmod`/`mod`/`floor_divide` 除以零 | CPU：进程退出；CUDA：返回 `4294967295` | 崩溃 / 静默错误 | 中 |
| 4 | 未参与第一次 loss 的参数被 SGD 提前建立 momentum buffer | CPU、CUDA | 与 `torch.optim.SGD` 结果不同 | 低 |
| 5 | `Var.clone()` 与源共享存储，fused CUDA SGD 的原地写入会改写用 `clone()` 保存的 checkpoint | CUDA | 静默错误 | 高 |

---

## 1. CUDA fused SGD 破坏 `load_state_dict` 恢复的状态

**现象**：optimizer B 用 optimizer A 的 `state_dict()` 恢复后，两者交替 `step`，A 和 B 的轨迹都会出错。A 自己的计算完全不涉及 B，却也被改变了。CPU 上，以及在 CUDA 上传 `fused=False` 时，结果都正确。没有任何报错或警告。

**影响**：在 CUDA 上用带 momentum 的 SGD 做断点续训、复制 optimizer 状态，或在同一进程中保留原 optimizer 时，训练结果不可信。

**复现**（`repro_sgd_fused_restore.py`）：

```python
"""CUDA fused SGD corrupts momentum state restored with load_state_dict."""
import sys

import numpy as np
import jittor as jt

jt.flags.use_cuda = int(sys.argv[1] == "cuda")
fused = None if sys.argv[2] == "default" else False


def loss(w):
    return ((w - 0.2) ** 2).sum()


a = jt.array(np.array([1.0, -0.5], "float32"))
opt_a = jt.optim.SGD([a], lr=0.06, momentum=0.8, fused=fused)
for _ in range(2):
    opt_a.step(loss(a))

b = jt.array(np.array([3.0, 2.0], "float32"))
opt_b = jt.optim.SGD([b], lr=0.06, momentum=0.8, fused=fused)
opt_b.load_state_dict(opt_a.state_dict())

for _ in range(2):
    opt_a.step(loss(a))
    opt_b.step(loss(b))

# Reference: torch.optim.SGD semantics in float64 for `a`, which never sees
# opt_b; its trajectory must not depend on opt_b at all.
x, buf = np.array([1.0, -0.5]), None
for _ in range(4):
    g = 2 * (x - 0.2)
    buf = g.copy() if buf is None else 0.8 * buf + g
    x = x - 0.06 * buf
print(f"{sys.argv[1]:4s} fused={sys.argv[2]:7s} a={a.numpy()} reference={x.astype('float32')}")
```

运行 `python repro_sgd_fused_restore.py <cpu|cuda> <default|off>`：

```text
cpu  fused=default a=[0.35142088 0.06750667] reference=[0.35142094 0.06750669]
cpu  fused=off     a=[0.35142088 0.06750667] reference=[0.35142094 0.06750669]
cuda fused=default a=[ 0.11368501 -0.13247438] reference=[0.35142094 0.06750669]
cuda fused=off     a=[0.35142088 0.06750667] reference=[0.35142094 0.06750669]
```

**进一步定位**（CUDA，默认 fused）：

| 变体 | A 是否正确 | B 是否正确 |
| --- | --- | --- |
| 如上，`load_state_dict(opt_a.state_dict())` | 否 | 否（`[1.8837, 1.6915]`，应为 `[1.8828, 1.6108]`） |
| B 加载状态后不 `step` | 是 | — |
| 先把 `state_dict` 中的每个 Var 用 `jt.array(v.numpy())` 深拷贝再加载 | 是 | 是 |
| 只有一个 optimizer（含 `nesterov`、`weight_decay`） | 是（与解析参考一致到 1e-7） | — |

`optim/base.py::load_state_dict` 会对每个 Var 调用 `clone()`。从上表看，克隆出的 momentum buffer 与源 buffer 仍共享 fused kernel（`optim/algorithms/sgd.py` 中的 `optim.sgd_fused`，原地写入输入）所写的存储，两个 optimizer 的原地更新因此互相覆盖。这是根据现象做出的推断，尚未在核心源码中确认。

**期望**：`load_state_dict` 之后两个 optimizer 的状态相互独立，CUDA fused 路径的结果与 CPU、`fused=False` 一致。

**临时规避**：在 CUDA 上构造 SGD 时传 `fused=False`，或在加载前把状态深拷贝到 host。Adam 不受影响。

---

## 2. 自定义 `jt.Function` 的二阶导数为 0

**现象**：`jt.Function.grad` 即使完全由可微运算写成，对它的结果再求导也得到 0。核心会发出 `UserWarning`，但给出的原因不准确：这里的一阶导数确实依赖输入，问题在于 `grad` 的计算图没有被保留。设置 `jt.flags.missing_grad_error=1` 后会改为抛错，同样拿不到正确的二阶导数。

**影响**：凡是用 `jt.Function` 定义反向传播的算子，都无法求高阶导数（Hessian、二阶优化、`jacfwd(grad(...))` 等）。TensorCircuit 插件中，秩亏 QR/RQ 的正则化反向就受此影响。

**复现**（`repro_function_double_backward.py`）：

```python
"""jt.Function: the second derivative is silently 0 (only a warning)."""
import sys

import jittor as jt

jt.flags.use_cuda = int(sys.argv[1] == "cuda")
jt.flags.missing_grad_error = int(sys.argv[2]) if len(sys.argv) > 2 else 0


class Cube(jt.Function):
    def execute(self, x):
        self.x = x
        return x * x * x

    def grad(self, g):
        # Written with differentiable ops, so d/dx of this is 6 * x * g.
        return 3 * self.x * self.x * g


x = jt.array([2.0])
first = jt.grad(Cube.apply(x).sum(), x)
try:
    second = jt.grad(first.sum(), x)
    print(f"{sys.argv[1]:4s} first={first.item()} second={second.item()} (expected 12.0 12.0)")
except Exception as error:
    print(f"{sys.argv[1]:4s} first={first.item()} second raised {type(error).__name__}")
```

运行 `python repro_function_double_backward.py <cpu|cuda> <0|1>`：

```text
cpu  first=12.0 second=0.0 (expected 12.0 12.0)
cuda first=12.0 second=0.0 (expected 12.0 12.0)
```

同时发出的警告：

```text
UserWarning: jt.grad: target 0 (float32[1,]) does not depend on the loss through a differentiable path; its gradient is zero. Set jt.flags.missing_grad_error=1 to raise instead.
```

`missing_grad_error=1` 时，CPU 和 CUDA 都抛出 `JittorError`：

```text
jt.grad: target 0 (float32[1,]) does not depend on the loss through a differentiable path. Drop it from the target list, or clear jt.flags.missing_grad_error to get a zero gradient and a warning instead. (grad.cc:148)
```

**期望**：与 `torch.autograd.Function` 一致，`grad` 返回值保留对输入及已保存张量的计算图，二阶导数为 12（与有限差分一致）。如果暂时不支持，应该明确报错并说明是 `jt.Function` 不支持高阶导，而不是返回 0。

**位置**：`python/jittor/_core/function.py`（`Function._run_call` 与 tape）、`jittor_core` 的 tape/grad 实现（`grad.cc`）。

---

## 3. 整数 `fmod`/`mod`/`floor_divide` 除以零

**现象**：

- **CPU**：进程收到 `SIGFPE` 后退出，调用方无法捕获异常。
- **CUDA**：不报错，零除数对应的元素返回 `4294967295`（即 `2^32 - 1`）；其余元素正确。

浮点输入的除以零结果正常（得到 `nan`/`inf`）。`torch.fmod`/`torch.remainder`/`torch.floor_divide` 对整数零除数抛出可捕获的 `RuntimeError: ZeroDivisionError`。

**复现**（`repro_integer_division_by_zero.py`；每个运算在子进程中执行，因为 CPU 上进程会退出）：

```python
"""Integer fmod/mod/floor_divide by zero: CPU process dies, CUDA returns garbage."""
import subprocess
import sys

device = sys.argv[1]
for op in ("fmod", "mod", "floor_divide"):
    code = (
        "import numpy as np, jittor as jt\n"
        f"jt.flags.use_cuda = {int(device == 'cuda')}\n"
        "x = jt.array(np.array([7, 9], 'int64'), dtype='int64')\n"
        "y = jt.array(np.array([0, 2], 'int64'), dtype='int64')\n"
        f"print('RESULT', jt.{op}(x, y).numpy())\n"
    )
    child = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    result = [line for line in child.stdout.splitlines() if line.startswith("RESULT")]
    tail = (child.stderr.strip().splitlines() or [""])[-1]
    print(f"{device:4s} {op:12s} exit={child.returncode} {result[0] if result else ''} {'' if result else tail[:80]}")
```

运行 `python repro_integer_division_by_zero.py <cpu|cuda>`：

```text
cpu  fmod         exit=1  Get signal 8, exit
cpu  mod          exit=1  Get signal 8, exit
cpu  floor_divide exit=1  Get signal 8, exit
cuda fmod         exit=0 RESULT [4294967295          1]
cuda mod          exit=0 RESULT [4294967295          1]
cuda floor_divide exit=0 RESULT [4294967295          4]
```

注意：`jt.array(np_int64_array)` 不传 `dtype` 时会收窄为 int32，复现时请像上面一样显式传 `dtype`。

**期望**：CPU 与 CUDA 都抛出可捕获的异常，或者返回有文档说明的确定结果；进程不应退出。

**位置**：`src/type/common_op_type.cc` 与 `src/type/floor_divide_compute.h` 中整数 `fmod`/`mod`/`floor_divide` 的模板（CPU），以及对应的 CUDA kernel。

**插件侧现状**：插件在整数除法前先检查除数是否含 0，并抛出与 PyTorch 相同的 `RuntimeError`，代价是每次整数除法多一次标量同步。

---

## 4. 未参与第一次 loss 的参数提前建立 momentum buffer

**现象**：某个参数没有出现在第一次 `step` 的 loss 中，Jittor 仍按零梯度为它建立 momentum buffer；PyTorch 中该参数的 `grad` 为 `None`，这一步会被跳过。之后两者的轨迹就分开了。参数在每一步都确实收到梯度（包括真实的零梯度）时，两者一致。

**复现**（`repro_sgd_absent_parameter.py`）：

```python
"""SGD starts a momentum buffer for a parameter absent from the first loss."""
import sys
import warnings

import jittor as jt

jt.flags.use_cuda = int(sys.argv[1] == "cuda")
warnings.simplefilter("ignore")  # jt.grad warns that b does not affect step 1

a, b = jt.array([1.0]), jt.array([1.0])
opt = jt.optim.SGD([a, b], lr=0.1, momentum=0.8, dampening=0.2)
opt.step((a * 2.0).sum())               # b is absent from the first loss
opt.step((a * 2.0 + b * 2.0).sum())
print(f"{sys.argv[1]:4s} b={b.item():.4f} (torch.optim.SGD: 0.8000)")
```

运行 `python repro_sgd_absent_parameter.py <cpu|cuda>`：

```text
cpu  b=0.8400 (torch.optim.SGD: 0.8000)
cuda b=0.8400 (torch.optim.SGD: 0.8000)
```

推导：PyTorch 第一步跳过 `b`；第二步首次建立 buffer，`buf = grad = 2`（首次不应用 dampening），因此 `b = 1 - 0.1 × 2 = 0.8`。Jittor 第一步用零梯度建立 `buf = 0`；第二步 `buf = 0.8 × 0 + (1 - 0.2) × 2 = 1.6`，因此 `b = 1 - 0.16 = 0.84`。

**期望**：与 `torch.optim.SGD` 一致，没有收到梯度的参数在该步不更新、不建立 buffer；或者把当前语义写进文档。

**位置**：`python/jittor/optim/algorithms/sgd.py` 及 Optimizer 的梯度收集。

---

## 5. `Var.clone()` 共享存储，checkpoint 被 fused SGD 改写

**现象**：在 CUDA 上，用 `clone()` 给 optimizer 状态做快照（例如保存 checkpoint）之后，源 optimizer 每 step 一次，快照就被改写一次。同一个快照用两种方式读取，结果不一致：
- `snapshot.numpy()` 读到的仍是快照时刻的值；
- `jt.copy(snapshot.contiguous())` 读到的却是源缓冲区被原地更新之后的值。

`load_state_dict` 正是用后一种方式拷贝状态（第 1 项的修复引入），所以从 `clone()` 快照恢复的 optimizer 会加载到“下一步”的状态，此后两条轨迹都与 PyTorch 不同，没有任何报错。CPU 和 fused Adam 不受影响。

**原因**：`src/ops/composite/clone_op.cc` 中，`CloneOp::infer_shape` 调用 `y->share_with(x)`，所以 `clone()` 的结果与源 Var 共享存储；而 `jt.fused_sgd` 通过裸指针原地写入参数和动量缓冲区（`backends/cuda/kernels/optim/fused_sgd_cuda.py`）。PyTorch 的 `Tensor.clone()` 总是分配新的存储。

**复现**（`repro_clone_alias_fused_sgd.py`，用法：`python repro_clone_alias_fused_sgd.py cpu|cuda`）：

```python
"""jt.copy() of a clone() reads the clone's source after it was updated in place."""
import sys

import numpy as np
import jittor as jt

jt.flags.use_cuda = int(sys.argv[1] == "cuda")
w = jt.array(np.array([0.8, -0.6], np.float32))
opt = jt.optim.SGD([w], lr=0.06, momentum=0.8)
for _ in range(3):
    opt.step((w ** 2).sum())
buffer = opt.param_groups[0]["values"][0]
snapshot = buffer.clone().stop_grad()     # meant to hold the buffer as of now
opt.step((w ** 2).sum())                  # fused kernel updates `buffer` in place
seen = snapshot.numpy()                   # what the snapshot itself reports
copied = jt.copy(snapshot.contiguous()).numpy()
current = buffer.numpy()
print(f"{sys.argv[1]:4s} snapshot.numpy()       = {seen}")
print(f"{sys.argv[1]:4s} jt.copy(snapshot)      = {copied}")
print(f"{sys.argv[1]:4s} buffer after next step = {current}")
```

`659e6a47` 与 `7512faf8b` 上的输出相同（CUDA）：

```text
cuda snapshot.numpy()       = [ 3.23584   -2.4268801]
cuda jt.copy(snapshot)      = [ 3.2858114 -2.4643586]
cuda buffer after next step = [ 3.2858114 -2.4643586]
```

修复后的输出：

```text
cuda snapshot.numpy()       = [ 3.23584   -2.4268801]
cuda jt.copy(snapshot)      = [ 3.23584   -2.4268801]
cuda buffer after next step = [ 3.2858114 -2.4643586]
```

CPU 上三种版本都正确：`jt.copy(snapshot)` 等于快照时刻的值。

**修复**（`refactor-2.0` 上的提交 `1a2366b4a`）：
- 用户可见的 `jt.clone` / `Var.clone()` 改为按 PyTorch 语义拷贝：连续存储时用 `copy` op，带步长的视图用 `contiguous` 收集成新的存储；梯度照常传递；
- C++ 的 `CloneOp` 仍是零拷贝视图，因为 `detach()`、`start_grad` 和 `CloneOp::grad` 都依赖它；
- 新增回归测试 `tests/ops/test_clone_storage.py`，覆盖：clone 拥有独立存储、带步长视图的 clone、`detach()` 仍为视图，以及 CUDA 上 clone 快照经过 fused SGD 一步后保持不变、从 clone checkpoint 恢复的 optimizer 与源一致。

**仍可能存在的同类风险**：其他直接在共享存储上原地写入的 kernel（以及先 `detach()` 再原地更新的代码）理论上也会改写视图。这次只修复了 `clone()`；`detach()` 按设计仍是视图。

## 附：相关但不属于正确性的问题

下面两项不会产生错误数值，列出来供参考。详情与复现见本仓库 [`jittor-core-gaps.md`](jittor-core-gaps.md) §3.10、§3.11。

- **复数 `pow` 没有 kernel**：`a ** 2` 会被改写为 `sqr`，可以运行；`a ** 3`、`a ** float_var`、`jt.pow(a, b)` 在 complex64/complex128 上报 `Op 'pow' is not supported for dtype(s): {complex64}`。这是明确报错，但会阻塞 TensorCircuit 的 `ps2coo_core`。
- **高负载机器上的 CPU 线程超订**：输出达到约 2^15 个元素后，CPU kernel 按全部核心数启动 OpenMP 线程。在一台 128 核、load average 约 150 的机器上，每次调用多出约 0.5 s；设置 `OMP_NUM_THREADS=8` 后降到 1 ms 以下。未在空闲机器上验证。

## 验证范围说明

- 上述输出都是 2026-10-15 在 `659e6a47` 上按文中脚本原样运行得到的。参考值由 NumPy 实现的 `torch.optim.SGD` 公式或解析推导给出，没有在同一进程中加载 PyTorch。
- 本文只覆盖 TensorCircuit 后端用到的功能。Jittor 自带的 `tools/run_test_suite.py` 没有在该基线上运行。
