# 使用指南与边界

先按[安装指南](installation.md)选择 CPU/CUDA profile，再按 [README](../README.md)
完成后端注册。以下示例使用同一进程中的 `K`、`tc` 和 `np`。
详细逐接口状态见[能力矩阵](backend-capabilities.md)，未解决的上游问题见
[core-gaps](jittor-core-gaps.md)。

本文描述 P3 开发源码；原生 scan、内部 AD capture 及新增变换边界修复尚未进入
已发布的 `v0.1.0b1` wheel。请按[开发安装](installation.md#开发安装)选择固定核心，
不要仅凭相同包版本号混用源码和发行版的支持声明。

## 自动微分

`grad/value_and_grad` 要求目标函数返回实标量；复数线路的实期望值通常用
`K.real(...)` 提取，向量损失应先明确归约。`vvag` 同样要求每个样本返回实标量。

多参数 `argnums`、嵌套 pytree、重复叶子及参数别名已有定向回归。
插件按参数位置准备独立求导节点，不能为减少包装开销而删除这一隔离。
pytree 沿用 TensorCircuit generic 规则：`None` 是空节点，普通 dict 按排序 key 遍历。
`has_aux` 保留 TensorCircuit 的辅助输出结构，不保证与所有框架逐项相同。

基础一阶梯度属于 beta 范围；高阶导数只按已测算子/shape 声明。
complex128 的部分前向与梯度可用，但未完成完整增强 profile。

## 批处理与 jit

`K.vmap` 默认是 pytree-aware Python loop。已有 batching rule 的确定性算子可以
显式选择原生模式：

```python
x = K.ones((4, 3), dtype="float32")
f = lambda row: K.sum(row * row)
values = K.vmap(f, native=True)(x)
values, gradients = K.vvag(f, native=True)(x)
```

原生模式只执行一次 Python 函数；不支持的算子报错，不在失败后自动重跑 loop。
`vvag` 保留逐样本值及共享参数的累加梯度。单次 trace 不代表所有内部 backward
都已原生向量化；共享 target 的核心求导仍可能逐样本执行。
稀疏/custom callback batching 和 stateful random 不属于这个原生合同。

原生模式也可组合 `K.vmap(K.grad(f), native=True)`，适用范围以确定性算子的
batching rule 为限。插件保留求导参数位置、重复叶子及嵌套 batch level 的隔离，
不要求用户把输入改成无别名的数组。两种模式都会在执行函数前检查所有映射叶子的
batch 大小、非空首轴和 `vectorized_argnums`；支持负参数位置，不支持重复位置。

小型稠密 TFIM 的 CPU/CUDA 完整值/梯度已对照到 batch 1/2/4/8，并包含
6 比特、3 层的控制组。batch 较大时 native 路径可明显减少 loop 开销，
但 batch 1 并非更快；请按实际线路测量后显式选用，不自动扩大支持范围。
条件与数据见[批处理性能与分层定位](performance.md#61-分层-profile-给出的具体方向)。

`K.jit` 默认返回 eager callable，显式 `jit_compile=True` 会拒绝执行。
算子 JIT 不等于函数级 compile，也不等于下面的整步重放。

### 显式内部 AD capture

开发源码提供 `K.capture_step`，用于在函数内部完成求导的确定性整步。
例如，沿用 README 中的 `energy`：

```python
step = K.capture_step(K.value_and_grad(energy), record=False)
try:
    for angle in (0.2, 0.3, 0.4, 0.5, 0.6):
        theta = K.convert_to_tensor(np.asarray(angle, dtype=np.float32))
        value, gradient = step(theta)
        print(K.numpy(value), K.numpy(gradient))
    print(step.stats, step.refused)
finally:
    step.invalidate()
```

变化的数值应通过张量参数传入。`record=False` 使用 executor 重放；CUDA 可以显式
选择 `record=True` 尝试设备图录制，但仅传入该选项不代表录制成功，要检查
`stats["graph"]`。收益取决于线路和规模，应独立测量；两者都不是通用 `K.jit`。

- 重放输入限 Var、普通 tuple/list/dict 和不可变 Python 标量。OrderedDict、
  defaultdict、namedtuple、NumPy 数组等其他输入会拒绝重放并保持 eager，
  避免按容器身份捕获后忽略其内部变化；eager 求导的 pytree 支持不因此缩小。
- 函数中的 Python 副作用只在 eager/trace 时发生，不能依靠它们逐步更新状态；
  不把可变 closure 或任意 Python 对象当作动态输入。
- 插件随机接口会拒绝捕获，保持 eager 随机流推进。这不承诺任意外部 NumPy
  调用、用户 callback 或 Python 副作用都能被识别和安全重放。
- 必须在函数内部求导并返回值/梯度；不能再对捕获后的输出执行外部 AD。
  直接求导和混合 eager/replay 路径均应明确报错，而不是返回不完整梯度。
- `invalidate()` 释放保留的图；`refused` 表示该 wrapper 已回到 eager，不能把
  fallback 的计时称为 capture 加速。该接口尚不声明任意优化器更新的捕获支持。

## 随机状态

默认使用独立的 NumPy Generator。传入 `get_only=True` 只创建状态，不改变
`implicit_*` 使用的生成器；省略时会设置后端的隐式状态。
相同 seed 的跨框架序列不保证一致，应比较各自重放和分布语义。

设备内 eager RNG 是显式实验性选项：

```python
g = K.set_random_state(17, get_only=True, native=True)
state = g.get_state()
samples = K.stateful_randu(g, (4, 3), dtype="float32")
g.set_state(state)
replayed = K.stateful_randu(g, (4, 3), dtype="float32")
np.testing.assert_array_equal(K.numpy(samples), K.numpy(replayed))
```

原生生成器绑定创建时的设备，状态为核心字符串协议，不能与 NumPy 的
`bit_generator.state` 互换，也不支持跨设备迁移。每个随机原语返回前执行设备同步，
确保状态按调用顺序推进；样本不因此传回 CPU。categorical 权重校验另需标量同步。

CPU/CUDA float32/64 uniform/normal 的大样本非零 checkpoint 已有精确重放回归。
CUDA 使用带 `philox` 标记的状态；不兼容的旧非零 CUDA checkpoint 需重新 seed，
不能无损续播。不保证跨版本序列兼容，也不宣称 random 与 compile/native vmap 的组合支持。

## 设备与 DLPack

Jittor Var 是 lazy 的，物化前 `location()` 可能为 `none`。设备检查需先同步，
并在 `.numpy()`/`K.numpy()` 之前进行。已验收组合 `8657475f` 的普通 CUDA
host read 保留源张量的 GPU 驻留；旧核心或其他 allocator 路径可能迁移至 CPU。
插件报告真实 residency，不按全局 CUDA flag 给 CPU 存储贴 GPU 标签。
读回后仅在实际驻留改变时，才需通过 `K.device_move` 迁回 CUDA。

对尚未物化的 Var，本轮开发源码优先识别 pending CPU copy，再按显式 placement
解析 `K.device` 标签；该查询不为确定设备而同步张量。标签代表待执行的放置意图，
不代表数据已经驻留；物化后的物理检查仍按上文执行。legacy FollowRuntime 的
`.cpu()` 可能只是主机暂存，后续仍按 CUDA 执行，不等价于显式 CPU construction。
纯核心 pending 标签缺口与插件保护分别见 [core-gaps §3.24](jittor-core-gaps.md#324-未物化显式-placement-的设备标签)。

11-01 在 `d373fc34b` 上已验证 GPU0/GPU1 两种 source/ambient 方向的常量导数控制：
梯度留在目标的实际设备，同步和读回不改变 ambient，见[11-01 定向报告](results/2026-11-01-fix-flaw-verification/README.md)。
11-03 本轮只有一张可见 GPU，未重新验证多 GPU 控制；不能把新源码的单 GPU
回归或 pending 标签保护写成新的多 GPU 验收。
任意 GPU 间迁移、所有求导路径及 stream/互操作组合仍未完整验收；
使用多 GPU 时须检查真实设备，不能只比较数值。

DLPack 导入交给核心处理。`b930ee102` 的原生 CUDA 定向测试已覆盖可表示的
正 stride、零 stride 与 offset view 的共享存储；负 stride 仍需同设备连续拷贝，
不能要求零拷贝。插件的非连续导出仍明确拒绝，需先 `.contiguous()`；原生核心
新增的 stride 导出与 `copy=True` 支持不等于插件导出合同已经扩大。
CuPy 13.6 的负 stride producer 存在元数据限制，插件不猜测修正。
原生 CUDA 0 双向非默认 stream 控制已定向通过，不代表任意 stream、完整多 GPU
互操作或插件 stride 导出均已验收，具体范围见[10-31 定向报告](results/2026-10-31-fix-flaw-verification/README.md)。

`d373fc34b` 的插件布局/所有权与 MPS 重复测量采样已通过定向门禁；
CuPy 负 stride producer 的严格预期失败仍保留，见[11-01 定向报告](results/2026-11-01-fix-flaw-verification/README.md)。

## 线性代数与数值边界

- SVD 支持最大 rank、绝对/相对截断误差及组合限制。误差截断需要同步一个标量
  确定动态 rank；MPS 梯度只在稳定 rank 区间验收，不属于函数级 compile 合同。
- `eigh/eigvalsh` 在插件中先投影到 Hermitian 子空间，对齐合法 Hermitian 输入的
  完整梯度语义；不把非 Hermitian 输入或退化谱的高阶导数一并视为已支持。
- `d373fc34b` 已修复 `eigh/svd` 旧固定阈值清零导数的对角反例，但旋转、批量
  近重谱仍有前向或求导误差，不保证任意近谱精度。精确重谱处选定单个特征/奇异
  向量的导数不唯一；边界见 [core-gaps §3.21](jittor-core-gaps.md#spectral-near-degenerate-precision)，
  复验见[谱隙报告](results/2026-11-01-fix-flaw-verification/README.md)。
- QR/RQ 普通 eager 的秩亏正则化限定一阶，高阶明确拒绝；原生 vmap 不进入该
  正则化分支。良态矩阵的定向高阶通过不扩展为任意输入支持。
- `power` 的整数及整数值实数 Python 标量指数用可微乘法组合；通用 exp/log
  分支对可求导输入同步检查零底，含零底时保留前向但拒绝反向。原生 vmap 仅支持
  整数值标量路径。新核心已有原生复数 pow kernel，但本轮未切换插件的数学实现，
  原生接口的独立定向结果不扩大上述零底、dtype 或变换合同。
- `std` 使用设备内 FP64 缩放/中心化改善 float32/complex64 极端幅值稳定性，
  输出保留原实 dtype，但有额外计算成本，不保证任意 float64 极端输入。

## 优化器与 fallback

optimizer adapter 支持基础 SGD/Adam 多步更新，要求参数 Var 身份、顺序及 pytree
结构保持稳定。独立 checkpoint 必须实际复制 buffers，可使用 `.copy()` 或
`copy.deepcopy`。已验收组合 `8657475f` 的 `clone` 已改为独立存储复制；发布 beta
所固定的旧核心仍使用共享 storage 的 clone，不能将两种语义混用。直接取得
`state_dict()` 也不等于独立快照，这一点同样适用于 PyTorch。
复数参数、任意 lazy 保存及跨设备 checkpoint 尚未完整验收。

开发源码的 `cumsum` 委托原生设备 scan，插件保留轴校验、整数提升、标量和空输入
语义；不再为普通 Var 重建 O(log N) 轮 doubling scan。
CPU float32/complex64 使用 float64/complex128 中间累加，再转回原 dtype，以保护
长序列及其反向扫描的精度；CUDA 和 half 路径不作该提升。使用核心的执行设备解析，
不单看全局 CUDA 开关或物理驻留：legacy tensor 的 `.cpu()` 可只是主机暂存，
后续仍按 CUDA 执行；显式 CUDA placement 的 `.cpu()` 则建立显式 CPU placement。
这一保护不表示所有 dtype 的原生累加精度已经一致。
`expm` 使用 eager scaling-and-squaring；
`lobpcg_standard` 是 dense `eigh` fallback，`eigsh_lanczos` 是 Python eager 实现。
稀疏接口以二维 COO/CSR 为主。这些路径不代表原生迭代复杂度或 PyTorch 性能等价，
实际性能与后续优化见[性能开发](performance.md)。
