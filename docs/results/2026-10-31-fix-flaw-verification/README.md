# fix-flaw 更新后的 GPU 定向验证

日期：2026-10-31。本报告针对新的核心候选复验 QR/MPS 生命周期、相关正确性与
代表性 GPU 性能；不是新的完整 beta、独立 wheel 或发布验收。

## 1. 固定来源与范围

| 组件 | 实际来源 |
| --- | --- |
| Jittor | `514flowey/jittor:fix-flaw`，`b930ee102a6722b2cd3024bef1a6b58e0bf54701`，tree `971f5612e5ce7e55eee545cff39d2717e61f3d23` |
| 性能批次的插件 | `0feb7324f51bfe7234dcacbc57c49e4ccd673e35`，tree `64e6a242201016944882147900543557508b2809`；该批次源码冻结 |
| 性能批次 backend.py | SHA256 `86cef49700c6ec88e8ae0bb62c5261a2894e656f70390ebcc1bd5d1736a2b64d` |
| 收尾回归 backend.py | SHA256 `09cf208cd37782364104283c4537dd288c1011e3a4a0deb6345e845ddcea8571`；仅更新注释/docstring 与 DLPack 拒绝提示字串，未改变计算分支 |
| TensorCircuit | `e606e50b3b692315ea67f8c9da0378094570e77c`，tree `b5320e736d7322a731c4c7db1f25be7f7191bc0a`；保留既有用户文档改动 |
| 性能设备 | NVIDIA L20Z，UUID `GPU-04c7f6a8-7ff5-8cac-32ff-3e838a6f8611`，驱动 `550.127.08`；使用逻辑 CUDA 0，跨设备正确性探针另述 |
| 环境与参考框架 | Python 3.11.13、NumPy 1.26.4、SciPy 1.17.1、TC-NG 1.8.0、TN-NG 0.5.1；Jittor 2.0.0 / 独立真实 PyTorch 2.5.1+cu121，来自本轮 worker JSON |
| CUDA 依赖 | 本轮 smoke 与正式 worker 日志检测到 nvcc 12.2.140，工具链路径为 `cuda12.2_cudnn8_linux`（未另核 cuDNN 小版本）；CuPy 13.6.0；native profile 使用独立 CUPTI 12.2.142 |

新核心使用独立 worktree 与虚拟环境；正式性能、原生探针和 profile 使用表中
冻结来源。全部性能与原生探针结束后才应用收尾补丁：DLPack 测试合同、能力
元数据与文档、性能 worker 阶段日志，以及上述 backend 注释/错误提示更新。
后续回归使用新 hash，不能把其来源混写成性能批次；各自完整来源见 receipt。
Jittor 与真实
PyTorch 分别在独立进程和环境中执行，通过 NPZ/JSON 比较，不在同一解释器导入。
每次运行保存核心、插件、TC 前后 Git 状态及插件全部运行时文件哈希。
已有 TC 文档改动不纳入代码修改，也不为获得 clean 状态而删除。

本轮仅关注 GPU，不补做 CPU 性能结论。以下测试只覆盖列出的定向路径；旧版本的
完整套件通过数不能转移到本候选。收尾插件回归单列，不等同于完整上游 core
tier、独立安装 wheel 验收或完整多 GPU/多设备覆盖；本轮另有少量跨设备
正确性探针，不参与性能比。能力矩阵不因代表性性能抽测自动升级。

## 2. 生命周期与正确性

### 2.1 已确认：原生 QR 的旧局部类链条未在本复现中重现

直接复用昨日的 `native_qr_lifetime.py`，脚本 SHA256 为
`f20252d78aa003acf7b50b278a92fade3a68e4d05b17e7d388f9fb4f88be5afe`，未修改
数学、同步或释放方式。它不导入插件或 TensorCircuit，使用 CUDA complex64
的 3×2 reduced QR，损失为 `||Q||² + ||R||²`，一阶梯度期望为 `2*A`。
每次检查 QR 重构、完整损失与梯度，容差 `rtol=2e-4, atol=2e-5`；host fetch
之前检查全部输出位于 CUDA 0。

先完成一次调用并完整 GC，然后关闭 Python 周期 GC，连续运行 16 次
`retain_graph=True` 的前向与求导，每次调用返回后释放输出。结果如下：

| 观察点 | live_ops | live_vars | holders | 旧形态局部 `_QR` 类 / 捕获输入 Var 的类 |
| --- | ---: | ---: | ---: | --- |
| 16 次循环前 | 0 | 1 | 1 | 0 / 0 |
| 每次调用返回后，16/16 | 0 | 1 | 1 | 0 / 0 |
| 循环结束后完整 GC | 0 | 1 | 1 | 0 / 0 |

保留的 1 个 Var/holder 是复用的输入 `base`。末尾第一次完整 GC 回收对象数为 0，
额外一次也为 0；原始结果在 `native-qr.json`，启动、来源和设备边界在
`native-qr.done.json`。外层退出 0，前后源码一致；复现代码中的数值与设备断言已完成。

这里的计数是每次调用返回后的状态，不是调用期间的图峰值。此结果支持“本次纯
Jittor QR 复现不再随调用积累残留图”，不等于所有线性代数、任意自定义 Function
或完整 MPS 的生命周期都已闭合。探针中的秒数包含检查与 host fetch，仅作诊断，
不计入正式 Jittor/PyTorch 性能比。

### 2.2 定向回归与求导语义

| 范围 | 当前状态 | 证据与限定 |
| --- | --- | --- |
| 插件 native linalg、联合 SVD、MPS QR 回归 | CUDA 48 passed，1735.78 s（含首次编译），无 skip/xfail | `linalg-plugin.xml` / `.done.json`；退出 0、源码前后相同 |
| execute 内同步输入后的高阶 AD | 原生 CUDA 与 CPU 各 16/16 通过，每例前向/一阶/二阶均核对 | `saved-sync.log`、`saved-sync-cpu.log` 及各自 `.done.json`；direct/nested、4 种 sync、float32/complex64 |
| CPU AD 边界回归 | 23 passed，245.90 秒；仅正确性，不是 CPU 性能 | `ad-edges-cpu.xml` / `.done.json`；saved-input、transpose/broadcast 两路梯度/HVP、opaque callback 显式高阶拒绝 |
| CPU integer-zero 异常合同 | 上游定向 3 passed / 6 deselected，147.27 秒 | `integer-zero-cpu.xml` / `.done.json`；不是本轮独立 Torch 差分，也不代表 CUDA 应有相同零除异常 |
| 谱间隔阈值两侧的 eigh/SVD 梯度与 HVP | Jittor CUDA 20/20 completed，无异常；阈值内非零 diagonal gap 的梯度/HVP 与解析解不符 | `spectral-summary.json` 与两端原始 JSON；独立 Torch 对照确认该反例，不能将 completed 算作数值 pass |
| 原生 capture、DLPack 与 callback 重试 | 原始探针 20 项：16 pass / 4 fail；其中 1 项真实静默错梯度，3 项探针 copy=True 预期过严 | `interop.json` / `.done.json`，保留原始失败；归因见 2.3，独立 6 项 copy 对照全部符合预期 |
| 插件既有 DLPack 布局回归 | 冻结版本 6 failed / 14 passed / 1 strict xfail；其中 4 项仍按旧默认 copy 合同、2 项 helper 解包旧 peek 返回值 | `dlpack-plugin-before.xml` / `.log` / `.done.json`；保留原始失败，合同修订后的复验单列于 2.5 |
| pow 边界探针 | CUDA 58/58、CPU 58/58 各自完整差分通过，均 0 failing / 0 global issue | `pow-summary.json` 与两份 `pow-comparison-{cuda,cpu}.json`；按设备分列，不合计为 116 个接口通过 |
| 上游本次相关回归 | CUDA 定向 150 passed / 160 deselected，1173.83 秒，外层退出 0 | `upstream-focused.log` / `.xml` / `.done.json`；源码前后相同，不代表完整 core tier |

JUnit 分文件为 `test_native_linalg_ad.py` 31 项、`test_complex_svd_joint_ad.py`
16 项、`test_mps_qr_regression.py` 1 项。覆盖分离谱 linalg 高阶 AD、联合 SVD
square/tall/wide/batched-tall 的 complex64/128 梯度，以及 n8 无截断 MPS 的
完整 TFIM 梯度对 dense 参考；不包含后续近谱阈值扩围。外层约 1782 秒包含
启动等开销，不是某项接口延迟。GPU UUID/空闲边界及源码前后快照均有效。

上游定向运行选择 linalg call-lifetime、spectral-degenerate-gradients、
Function execute 内同步、complex pow 与 DLPack export-layout 五个测试文件的
`-k cuda` 节点：150 passed、160 deselected，pytest 1173.83 秒；外层
1192.766 秒，退出 0、源码前后相同，GPU 边界有效。160 项是 deselected，
不是测试失败，也不并入通过分母。队列总体非零仍包含早先真实 MPS timeout
与其他未闭合探针，不能将其转述为这一上游定向回归失败；反过来该 150 项
通过也不能覆盖第 2.3 节的 mixed capture 或本轮近谱解析反例。

当前源码将 linalg 的 `_QR`、`_SVD`、`_Eigh` 等 Function 移到模块级，并用实例
属性保存输入；`Function._rebind_saved_inputs` 改用显式栈遍历容器，避免局部递归
访问器自身形成引用环。另在 execute 前保留调用方输入，供内部同步后的 saved
input 重绑。这些是对应旧链条的源码变化；数值正确性仍须由本节回归确认。

本候选也改变了 SVD/eigh 的近谱处理，不能将整个差异视为纯生命周期重构。
`python/jittor/linalg/decompositions.py` 的 `_spectral_gaps` 会将阈值内的谱间隔
倒数置零，SVD 还处理小奇异值的倒数。精确重谱的向量基不唯一，应单列约定；
非零近谱则使用相位不变的 projector 损失，记录实际间隔、容差及完整梯度/HVP
误差，不能仅凭输出有限就判为解析求导正确。

本轮谱探针已完成 20 个 CUDA 案例，无异常，外层退出 0、242.804 秒、来源
前后一致；包括 float32/complex64/complex128、混合阈值两侧的 batch 和两项
精确重谱 policy control。`status=ok` 仅代表完成。用实际 dtype 舍入后的输入
在 long-double 中解析计算 2×2 最大 projector 的损失、梯度与 HVP；SVD 的
输入也投影至 Hermitian 正定域，不能外推为无限制 SVD 扰动测试。

最小且无 projector 舍入歧义的 complex64 对角控制取
`diag(1, 1 + 1.9073486328125e-6)`。这是精确非零 gap，core tolerance 约
`7.629409e-6`。eigh 和 SVD 的 loss/projector 均与解析解相同，但 gradient
与 HVP 全零，相对 L2 误差均为 1；这对应 `_spectral_gaps` 把阈值内非零
谱间隔的倒数也置零，不是精确重谱的导数不唯一。阈值上方对角控制中，eigh
梯度/HVP 误差接近 0，SVD 相对 L2 误差约 `0.001934 / 0.003864`；后者不能
只按 backward 阈值解释，应同时检查实际返回的谱及因式分解舍入。
旋转近谱及 complex128 接近机器精度的结果也保留完整 projector 和谱误差。
首次独立 Torch 谱探针在 import 时被临时 STATE 的 `queue.py` 遮蔽标准库模块，
未进入谱计算、未生成结果 JSON；失败 receipt/log 保留。已结束的临时驱动改名
为 `serial_gpu_driver.py`，没有修改核心/插件或原谱探针。随后同一探针以新
`spectral-torch-retry` receipt 完成，退出 0、22.944 秒、来源前后相同；原启动
失败仍保留，不能解释为 Torch 算子失败。

[谱摘要](spectral-summary.json) 核对了两端 20 项的输入、contract 和脚本 hash
一致。上述阈值内对角控制，Torch eigh 的梯度/HVP 对解析解的相对误差为
`0 / 3.245e-8`，SVD 为 `9.651e-7 / 1.953e-6`，而 Jittor 两分解的两项
误差均为 1。阈值上方 SVD 的 Torch 误差约 `1.520e-5 / 3.050e-5`；不将
任一框架描述为近谱全精确。Torch 的 20 个案例包括 3 项异常：旋转 complex64
阈值内 eigh 在 HVP phase-check 拒绝，以及 eigh/SVD 两项精确重谱 policy
control 拒绝；因此不是“20 项数值通过”。精确重谱约定与非零对角反例分开。

pow CUDA 则已有独立真实 Torch 结果：使用未修改的 `compare_pow.py` 对本轮
两端完整 58 个案例逐项比较，全部通过，未排除已记录的候选 observations。
范围为 `forward_and_recorded_derivatives`，包含每个案例实际记录的梯度/HVP、
dtype、shape、NaN/正负无穷掩码；原探针另在 host fetch 前检查物理设备，保存
的两端各 220 个 observations 均为 CUDA 0。不是每个案例都要求 HVP，也不因
CUDA 通过而预先给 CPU 或其他设备通过结论。Jittor 执行 759.890 秒（含编译），
该诊断耗时不作为 pow 性能数据。
随后本轮独立真实 Torch CPU 对照也已完成，CPU 自身的 58/58 完整差分通过，
0 failing、无 global issues；[pow-summary.json](pow-summary.json) 按设备引用
两份比较及各自完整原始数组 JSON/哈希，不合并为泛化接口通过数。

### 2.3 原生互操作：区分真实错梯度与 producer 拒绝

[原始结果](interop.json) 共 20 项，16 项通过、4 项失败；
[启动记录](interop.done.json) 退出 1，129.888 秒，未超时，源码前后与 GPU
边界有效。这里直接调用原生 Jittor，不经过插件的保守导出/捕获保护，不能据此
自动放开插件 API。原探针与结果保持不改，不将后续解释重写为原测试通过。

`capture-mixed` 是实际未闭合项。令 `step(x)=x*x`、损失为
`step(x)+sum(x)`，首次 eager 的 x=2 得到正确梯度 5；capture 的 x=3 和
replay 的 x=4 前向分别正确为 12、20，但梯度都为 1，而非 7、9，且未抛错。
源码 `python/jittor/_runtime/step_capture.py:743` 在 no-grad 下复制输出并
标记 replay result；`src/core/grad.cc:543` 只在整个目标梯度为空时检查此标记。
普通 `sum(x)` 分支已生成梯度 1，因此绕过拒绝检查，漏掉 captured 分支的
导数。这是源码与本次结果相互对应的机制，不是仅从性能或异常文本猜测。

单独的 `capture-direct` 则在 capture/replay 时明确拒绝外部求导，符合探针
“正确求导或显式拒绝”的合同，但不表示 capture 已实现外部 AD。
`callback-retry` 对同一预建 loss 的三次反向重试都保持原用户 RuntimeError，
之后普通求导仍返回 4；只说明这个最小异常重试不再触发旧 callback 析构问题，
不扩大为任意 opaque 高阶 AD 全面可用。

另外三个失败是 positive/zero/offset CuPy 对象输入的 `copy=True`：原探针
期望一定返回独立 GPU 拷贝，但 CuPy 13.6.0 producer 明确返回
`BufferError: copy=True only supported for copy to CPU.`。Jittor
`python/jittor/_core/var.py:1903–1924` 传递 copy 参数，仅对旧协议的
TypeError 做兼容，不吞掉 producer 的 BufferError。
这与 [CuPy 固定版本实现](https://github.com/cupy/cupy/blob/v13.6.0/cupy/_core/core.pyx#L328-L333)
及 [Array API 的异常传播合同](https://data-apis.org/array-api/2023.12/API_specification/generated/array_api.from_dlpack.html)
一致，不应归为 Jittor clone 错误。独立 `dlpack_copy_controls.py` 已对三种
layout 完成 6 项对照，全部符合各自预期，退出 0、52.705 秒、来源前后相同：
三个 producer 直接调用均明确拒绝；另三个先导出 raw capsule，再由 Jittor
`copy=True` 得到实际 CUDA 0、独立指针的拷贝，修改并释放 producer 后值仍正确。
这是独立对照，不能将原始互操作探针的 16/4 结果改写为全通过。

已经通过的 DLPack 子范围包括非默认 stream 导入/导出顺序、capsule 二次
消费拒绝及 producer 释放后的存活、positive/zero/offset 的 alias 与导出
copy 语义。负 stride 导入有必要限定：`interop_probe.py:80–111` 发现
CuPy 13.6.0 输出的 stride 是无符号除法编码，先仅修正探针自己持有 capsule
中的 signed stride 元数据，才验证 Jittor 的 `copy=False` 拒绝且不消费、
`copy=True` 正确设备复制。它验证的是合法 signed 元数据的 consumer 合同，
不是未修正 CuPy 负 stride 对象的端到端互操作已通过。

插件层另跑的既有 `tests/test_dlpack_layouts.py` 有 21 项，结果为 14 passed、
6 failed、1 strict xfail（15.82 秒）；不与上述原生 20 项相加成“全部互操作”
结论。4 个 transpose/step 失败仍默认预期 owned copy，新核心合法正 stride
默认 alias 因而观察到 producer 后续写入的 99；另 2 个 reverse 失败发生在
测试 helper 将新增三项的 `dlpack_peek` 结果解包为两项，还未到实际导入断言。
strict xfail 保留 CuPy producer 的负 stride 编码问题。收尾补丁已保留
owned-copy 覆盖并改用显式 `copy=True`，新增默认 alias / copy 合同节点，
同时兼容 peek 返回值；修订后的独立复验见 2.5，不用原生探针替代插件测试。

### 2.4 两设备原生正确性探针：数值相同不等于 placement 正确

两框架各完成 5 个独立子进程案例，结果见
[focused-device-summary.json](focused-device-summary.json)，不是性能测试。
其中 complex128 输入及导入结果留在 CUDA 0、ambient device 改为 CUDA 1，
对 `sum(real(x**(1+0j)))` 求导：Jittor 的梯度数值正确为全 1，但 Var 设备
及 CUDA driver 查询到的实际 allocation 均在 CUDA 1；真实 Torch 的梯度
仍在输入所在 CUDA 0。前向、原输入和导入结果的 placement 都仍正确。
这是当前跨设备 AD 边界，后续独立对照确认它并不要求出现 pow。

另一个 complex64 `x**0` 的 source CUDA 1 / ambient CUDA 0 案例，两端
数值与 placement 都符合预期。三项 CUDA int64 tensor 零除的观察均未抛错，
非零分母位置结果相同；零分母的具体值不同，不据此推断 CPU 异常合同或
另立 CUDA 数值缺口。每个子进程的原始 JSON、stdout/stderr 随对应结果归档。

随后补完五组原生 placement 对照，每个框架每例均使用独立新进程；输入、
DLPack 导入结果及 loss 在 CUDA 0，ambient 切至 CUDA 1。两端五例数值、
dtype、shape 均符合预期，但 Jittor 的四项 AD 控制——标量 `grad(x,x)`、
float64 sum、complex128 real-sum、clone-real-sum——梯度的 Var 设备和
driver allocation 都在 CUDA 1；Torch 对应梯度全部留在 CUDA 0。
普通 `ones_like` 控制在两端均留 CUDA 0，不能笼统称“所有按输入造常数的
操作都使用 ambient device”。这些是已完成的两设备定向反例，不是完整多卡
验收，也不改变单 GPU 性能测量的设备门禁。两端 batch JSON、每例完整数组/
设备观察和 stdout/stderr 均单独保留；完成状态不等于 placement 通过。
[独立 JSON 复核](gradient-placement-summary.json) 核对两端脚本 hash、
逐 observation 的完整数值/shape/dtype、Var/driver allocation 及 ambient
状态；两端全部保留 ambient CUDA 1，不因检查或 host fetch 改变当前设备。

### 2.5 冻结批次后的插件收尾回归

此阶段使用第 1 节的新 backend hash 及收尾测试/工具补丁，不重写原性能来源。
框架无关的 performance harness、profile 与 capability 检查已完成 204 passed，
pytest 11.85 秒、外层 29.913 秒，退出 0、源码前后相同；实际 204 个 JUnit
节点见 `harness-after.xml`。这验证工具协议与日志补丁，不是新增 GPU 性能样本。

其余定向回归也已完成，三批均退出 0、未超时、源码前后相同：

| 定向回归 | 实际结果 | pytest / 外层耗时 |
| --- | --- | --- |
| DLPack CPU | 27 passed | 17.77 / 48.181 秒 |
| DLPack CUDA | 26 passed、1 strict xfail | 16.97 / 61.081 秒 |
| MPSCircuit measure/sample CUDA | n=2、3、5 的 Bell 关联节点，3 passed | 93.67 / 137.919 秒 |

DLPack 的 strict xfail 仍是 CuPy 13.6.0 producer 的负 stride 编码问题，
不是普通 skip，也不是新增 Jittor 成功；原修订前 6 failed 记录保留。MPS
sampling 是定向重复构图与概率/设备检查，不扩称任意线路采样全面验收。
Black、mypy、capability drift check、`git diff --check` 四项静态检查均退出 0，
实际命令及输出在 `static-checks.json`。以上不是 CPU 性能数据。

完整 CPU 插件回归已完成：1195 passed、8 skipped、4 warnings，pytest
4079.88 秒、外层 4110.681 秒，退出 0、未超时、源码前后相同。JUnit 实际
1203 个 testcase、1203 个唯一 `(classname, name)` 节点，无重复、无
failure/error；使用的 backend hash 前后均为 `09cf208cd37782364104283c4537dd288c1011e3a4a0deb6345e845ddcea8571`。

8 项 skip 均有具体环境前置：2 项 lazy 跨 GPU placement、2 项跨设备 copy、
1 项 pending host-to-GPU copy、3 项物理 CUDA 目标检查；不计为通过，也不
因此宣布完整多 GPU 合同已闭合。4 个 warnings 原样保留在日志：2 个是 CPU
profile 下已安装 CuPy 但无可见 CUDA 设备、无法设置其 RNG seed 的提示，
2 个来自空输入 std 参考计算的 NumPy 自由度警告。各定向批次与完整套件
可能重叠，不累加为唯一测试数；CPU 套件结果不作为 CPU 性能结论。

## 3. 正式 GPU 性能

### 3.1 协议与门禁

原始两轮共 10 个 Jittor/PyTorch 配对：每轮 n12/d4 TFIM 前向及 value-and-grad、
batch4 的 32×32 solve value-and-grad（RHS 32×4）、n4/d2 和 n12/d4 的
MPS value-and-grad。状态/矩阵 complex64，实参数与实标量损失 float32；数值线程
1，seed 20261016，warmup 3。n4 MPS repeat 35，其余 repeat 30。

R1 使用 PyTorch-first，工作负载顺序为 MPS4、dense12、solve32b4、MPS12；
R2 使用 Jittor-first 并反转工作负载大类顺序。dense12 内部仍先前向后求导。
纯前向显式使用 inference，value-and-grad 保持可微执行。

性能环境的框架 import/扩展初始化单独记录，**不提前调用这些性能线路**。
初始化阶段发现 OMP 绑定使初始化进程亲和性收窄为 CPU 0，随后只将该初始化
进程树及其线程的亲和性放宽至 CPU 0–119，前后记录保留于
`performance-import-affinity.json`。修正时尚无正式 worker 运行；正式 worker
仍在独立进程中按 `taskset 40-47` 启动、数值线程为 1，并审计实际 affinity。
这段框架初始化时间不计入线路延迟或速度比，也不解释为 MPS 超时。
初始化 receipt 已完成：退出 0、墙钟 513.843 秒、源码与设备边界有效。其命令
只 import Jittor，并对 2 元素 float32 `ones` 做同步/设备 smoke，不构造或调用
TFIM、solve 或 MPS 工作负载；保留于 `performance-import.done.json`。
单元测试与性能编译缓存隔离；性能缓存可在各案例和轮次之间复用。
因此首次调用不保证是统一冷缓存，也不等于纯 GPU 计算。正式 first-call、三个
warmup、全部计时样本和进程 setup 均保留；不删除慢样本、编译长尾或失败记录。

每次调用重新构图并完整同步，计时包含 Python 调度、图构造、设备执行与同步，
不包含输出转 NumPy。结果物化后、host fetch 前检查物理设备；首末完整值与梯度
检查重复一致性，末次完整数组与同输入的独立真实 PyTorch 比较。MPS 使用空
split rules，无 rank 截断，并额外验证完整 dense state、范数、非平凡 bond 和
dense 梯度。不是对每个中间计时样本都做跨框架差分。

正式性能固定上述 GPU UUID，`CUDA_VISIBLE_DEVICES=0`，关闭 TF32；启动前后
记录 GPU 身份和计算进程。这是设备/占用边界审计，不是持续资源独占证明。
汇总器重新比较完整 NPZ、依赖/执行模式/输入哈希、采样数与源码快照；任一门禁
未通过或证据缺失的项目均不输出正式速度比。

### 3.2 结果表

原计划 10 对均有结束记录：9 对通过数值、设备、来源与采样门禁，1 对超时
未比较。缓存建立后的独立长跑补测另列，不改写原计划分母或失败项。
两对未插桩 200-repeat 补测均通过完整门禁，单独记为补测 2/2。
五种工作负载各自 R1/R2 的输入 NPZ SHA256 一致，包括超时项保留的输入。

J/T 指耗时比 Jittor/PyTorch，小于 1 表示该统计量上 Jittor 更快。p50、p90、
mean 和 max 均各自使用全部计时样本计算；max J/T 不是相同样本编号的逐点比。

| GPU 工作负载 | 轮次 | J/T p50 ms | p50 J/T | p90 J/T | mean J/T | max J/T | 门禁 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| n12/d4 dense 前向 | R1 | 56.218 / 63.851 | 0.880 | 0.881 | 0.886 | 0.722 | 通过 |
| n12/d4 dense 前向 | R2 | 57.953 / 63.904 | 0.907 | 0.883 | 0.910 | 0.810 | 通过 |
| n12/d4 dense 求导 | R1 | 75.197 / 124.795 | 0.603 | 0.552 | 0.589 | 0.532 | 通过 |
| n12/d4 dense 求导 | R2 | 76.931 / 123.591 | 0.622 | 0.636 | 0.642 | 0.568 | 通过 |
| batch4 solve 求导 | R1 | 1.715 / 0.909 | 1.887 | 1.881 | 1.875 | 1.905 | 通过 |
| batch4 solve 求导 | R2 | 1.834 / 0.936 | 1.959 | 2.020 | 1.977 | 1.994 | 通过 |
| n4/d2 MPS 求导 | R1 | — | — | — | — | — | 超时、未比较 |
| n4/d2 MPS 求导 | R2 | 51.297 / 103.622 | 0.495 | 0.515 | 0.504 | 0.642 | 通过 |
| n12/d4 MPS 求导 | R1 | 395.588 / 719.244 | 0.550 | 0.522 | 0.546 | 0.512 | 通过 |
| n12/d4 MPS 求导 | R2 | 385.643 / 699.847 | 0.551 | 0.559 | 0.560 | 0.550 | 通过 |

首个有效配对为 R1 dense12 前向：双方各 30 个完整计时样本，全部门禁通过；
J/T first-call 为 26.114 / 0.398 秒，计时 mean 为 59.605 / 67.305 ms，max
为 104.033 / 144.039 ms。完整实标量损失最大绝对误差 `5.62668e-5`，在
`rtol=2e-4, atol=2e-5` 内；两进程实际 affinity 均为 `[40]`。此单轮前向
结果不代替求导或 MPS，也不构成新旧核心加速证据。R2 同样通过全部门禁，
value 误差相同，J/T first-call 为 3.268 / 0.158 秒，计时 mean 为
61.221 / 67.296 ms，max 为 111.169 / 137.292 ms。两轮该 dense 前向点
的 p50、p90、mean、max 都较快。

R1 dense12 求导也通过完整值与 `[4,2,12]` 梯度比较，梯度最大绝对误差
`5.36442e-6`；双方各 30 个样本。J/T first-call 为 98.676 / 0.766 秒，
计时 mean 为 79.891 / 135.543 ms，max 为 140.480 / 263.975 ms。
R2 同样通过，完整数组误差与 R1 相同，J/T first-call 为 4.709 / 0.795 秒；
计时 mean 为 82.134 / 127.896 ms，max 为 147.414 / 259.432 ms。
所测 dense 求导点两轮 p50、p90、mean、max 都较快。

R1 batched solve 的完整值与两路梯度门禁通过，value 最大绝对误差
`4.76837e-7`，两路梯度在保存精度下最大绝对误差均为 0；双方各 30 个样本。
但该点 Jittor 较慢，p50 为 PyTorch 的 1.887 倍，mean/max 同样较慢。
J/T first-call 为 63.445 / 0.650 秒，单独保留，不混入稳态比值。
R2 同样通过，value 最大绝对误差 `2.38419e-7`、两路梯度误差 0；
J/T first-call 为 3.659 / 0.635 秒。该 solve 点两轮 p50 耗时为 PyTorch 的 1.89–1.96 倍，
p90、mean、max 也均无优势，不能被 dense/MPS 线路的较快结果覆盖。

R1 n12/d4 MPS 的完整 value/gradient、4096 元素 MPS/dense state 及 dense
validation 梯度全部通过。MPS value/gradient 最大绝对误差分别为
`4.19617e-5 / 1.53184e-5`，MPS state 跨框架误差 `7.20976e-7`；双方各
30 个计时样本。J/T first-call 为 151.600 / 1.739 秒，计时 mean 为
404.217 / 740.044 ms，max 为 473.559 / 924.805 ms。该轮没有出现秒级
计时样本，但该正式配对未采集逐调用图计数；独立生命周期诊断见第 4 节。

R2 n12/d4 MPS 同样通过全部门禁，完整数组误差与 R1 相同；J/T first-call
为 9.273 / 1.448 秒，计时 mean 为 402.664 / 718.577 ms，max 为
513.441 / 934.353 ms。两轮正式 n12 点在 p50、p90、mean、max 上均较快，
但这 60 个计时样本不替代默认 GC 下 204 次调用的生命周期观察。

R2 n4/d2 MPS 也通过完整 state/value/gradient 门禁，value/gradient 最大
绝对误差为 `3.33786e-6 / 1.32322e-5`，双方各 35 个样本。J/T first-call
为 7.788 / 0.856 秒，计时 mean 为 52.654 / 104.476 ms，max 为
89.434 / 139.382 ms。这只构成一次缓存已部分建立后的有效正式配对，不能
把前述 R1 超时改写为通过，也不能仅凭 35 次宣布任意长循环稳定。

R1 的 n4/d2 MPS 已有明确失败结果：Jittor worker 在 900 秒时限内未完成，
status 为 `timeout`；PyTorch 完成，pair comparison 为 `not_compared`。
外层 receipt 退出 1，墙钟 932.035 秒，包括参考框架、启动与来源检查；
这是整个 worker 的时限，不是单次 MPS 调用耗时。来源前后相同，GPU 边界有效。
没有 Jittor 最终 JSON/NPZ、first-call 或逐次样本，因此该项无数值门禁、无
正式速度比，不以旧版结果或后续诊断补填。

`mps4-r1-cold-compilation-snapshot.json` 在 worker elapsed 13m57s 时记录了
性能缓存内 77 个 JIT `.so` 及仍活动的编译子进程。运行期间曾观察到新增 JIT
产物，说明编译确实仍有活动；但缺少逐调用/同步阶段进度，无法重建 900 秒
分别花在 first-call、热身、计时还是末尾验证，更不能先断言“只是冷编译”或
旧 100,000-op 阈值问题复发。最后一条 CUTT 安装日志也不代表当前停留阶段。
超时记录原样保留；后续 R2、长循环诊断或独立正式补测均需另列，不能覆盖本次。

全部预定队列完成后、来源冻结解除前，实际追加了两对
`warm-perf-r1-mps4-mps_value_and_grad` 与 `warm-perf-r1-mps12-mps_value_and_grad`：
分别对 n4/d2 与 n12/d4，用已有性能缓存、PyTorch-first、
两框架独立新进程，保持原 formal 数学、同步、3 次 warmup 与数值门禁，
双方显式 `--repeat 200`，按默认未插桩 `measure` 独立长跑。独立保存请求、
全部样本、完整 JSON/NPZ 与 receipt；不与原 R1 或 R2/35 样本合并统计。
`--label-prefix warm-` 只改变外层证据名称/输出目录，200 次重复由单独的
`--repeat` 指定。原 900 秒 timeout 仍保留；该补测不是把诊断时间转成正式
比值，也不是新的冷启动复验。它还用于交叉检查 trace 对 GC 节奏的影响。
本轮未扩至 n16。

| 独立补测，双方各 200 个样本 | J/T p50 ms | p50 J/T | p90 J/T | mean J/T | max J/T | 完整门禁 |
| --- | --- | --- | --- | --- | --- | --- |
| n4/d2 MPS 求导 | 50.642 / 96.973 | 0.522 | 0.525 | 0.526 | 0.446 | 通过 |
| n12/d4 MPS 求导 | 388.005 / 645.710 | 0.601 | 0.561 | 0.591 | 0.522 | 通过 |

汇总器重新检查两个配对各自完整 value/gradient、MPS/dense state 与 dense
validation NPZ，以及设备、来源、输入、执行模式和全部 200 个样本，均通过。
n4 的 J/T first-call 为 7.767 / 0.834 秒、mean 为 52.018 / 98.816 ms、
max 为 114.181 / 256.179 ms；n12 的 first-call 为 9.246 / 1.409 秒、mean
为 397.519 / 672.175 ms、max 为 492.820 / 944.485 ms。n4/n12 的 Jittor
最大样本分别为第 83/5 个，未删除任何样本。外层分别 105.105 / 295.167 秒，
不能与单次调用延迟混用。两框架的最大值不一定来自相同编号的样本。

因此，本轮所测 dense 前向/求导在两轮正式配对的 p50、p90、mean、max 均有
优势；无截断 n4/n12 MPS 在完成的原正式配对和两次 200-repeat 独立长跑上也
均有优势。反例是 batch4、32×32 solve 求导：两轮 p50 耗时为 PyTorch 的 1.89–1.96 倍，
其他统计量也较慢。首次调用不具备同样优势，初始 n4 900 秒 timeout 仍是
实际失败。不能将较快的稳态样本描述成全面 GPU 功能或冷启动性能都优于 PyTorch。

本轮不是新旧核心 A/B。昨日结果只用于追踪复现是否仍存在，不将两日性能表比值
相除并归因为某个上游提交。少数规模的 GPU 优势不等于“全部主要功能都快于
PyTorch”；CPU、多线程、更多矩阵/线路形状和更大 MPS 不在本表结论范围。

### 3.3 GPU batched solve：分层 profile

对正式较慢的 solve 点追加了独立 Python/native profile，各 10 步，复用原 R1
的封存输入与请求：A=(4,32,32)、B=(4,32,4)、complex64，两路完整梯度。
两进程的来源、设备与执行门禁均通过；native 有完整 10 个 step 边界、
`truncated=false`、设备计时有效。最终 profiled step 的完整 A/B 梯度对 GPU
Torch 误差均为 0，Python/native 的值误差分别 `4.76837e-7 / 2.38419e-7`。
每步均同步并在 host fetch 前检查设备，但未逐步导出 10 份完整数组。
profile 前的 30 个 baseline 样本也是诊断，不增加新的正式速度比。

核心 `python/jittor/linalg/_helpers.py:278` 的 native CUDA solve 仅接受二维
A/B，本例三维 batch 走 `linalg/solving.py:417` 的 `jt.numpy_code` 回调。
这里实际 array module 是 CuPy：Python profile 进入 `batched_gesv`，native
trace 有 GPU getrf/trsm/laswp，不是 CPU LAPACK 回退。反向在
`solving.py:426–432` 构造伴随 solve，并通过 `_reconnect` 的 live solve 保持
高阶可微；连同前向，每步 3 次 solve，10 步实测 30 次。不能直接删除第三次
solve 或 alias 隔离来换取速度。

| native profile，10 步合计 | 结果 | 口径 |
| --- | ---: | --- |
| wall | 22.595 ms | 整个 profile 窗口 |
| Python + graph build | 4.311 ms | wall 的 19.1%，不是纯插件开销 |
| operator launch | 17.714 ms | 包含回调内工作及同步 |
| 30 次 numpy_code host | 14.547 ms | operator-host 总和的 83.8%，wall 的 64.4% |
| device busy | 2.478 ms | wall 的 11.0% |
| kernels / copies | 460 / 50 | 设备时间合计 2.383 / 0.095 ms |
| 未归因到 operator 的设备活动 | 0.369 ms、240 kernels | 保留 outside 口径，不强行归给回调 |

`numpy_code` 的 83.8% 分母是 `sum(op_stats.host_ns)=17.351424 ms`，不是
wall 或 operator launch。以上包含/重叠时间不能相加。30 次 DtoH copy 的
设备时间合计 69.182 us，不是状态检查的全部成本。

Python profile 中，30 次 `_solve_forward` 累计 13.173 ms，其中 CuPy
`batched_gesv` 累计 10.648 ms；状态检查累计 3.799 ms，含 `any` 和同步，
不是纯传输成本，也不能再与父调用累计相加。60 次 `ascontiguousarray`、
60 次 `arange` 的 self 时间分别 1.360 / 1.183 ms；90 次地址包装为
0.805 ms。插件 value-and-grad wrapper 自身 self 仅 0.068 ms，其累计
5.021 ms 包含 core grad 与图构造，不应全部归为适配层开销。

本例证据主要指向核心 batched dispatch、Python/CuPy callback、重复布局与
指针数组、提交和细粒度状态同步。优先需求是扩展 native batched solve，并
保留奇异矩阵错误传播；不能把 linalg check 设为 ignore。后续可评估分解复用
或 backward graph，但必须复验两路梯度、HVP、complex128、广播/stride、
设备及异常合同。这里没有实现或保证收益，也不意味着插件所有构图优化都已
穷尽。两个 profile 都不是新旧核心 A/B；正式性能仍以第 3.2 节为准。

## 4. MPS 200 次长循环诊断

另用 R1 正式请求和同一输入分别诊断 n4/d2、n12/d4。仅将 repeat 改为 200 和
输出目录改为诊断目录；每项总调用数为 `1 first-call + 3 warmup + 200 = 204`。
调用从 1 编号，计时样本从第 5 次调用开始，样本号等于调用号减 4。

诊断逐阶段记录 live_ops、live_vars、holders、累计 executor 计数及每次调用
增量，不逐调用强制 GC，不修改 auto-flush，不启用 cProfile。末尾 GC 在整个
计时循环结束之后单独记录，不隐藏在正式热身或样本中。完整输出/梯度及 dense
validation 数组与各自 R1 的正式 PyTorch NPZ 比较，沿用数值与设备/来源门禁。

| 诊断 | 完整调用/计划 | 完整数值门禁 | live_ops 峰值 | 每调用 executor 增量峰值 | 最长 call / sync 阶段 | 结束与额外 GC 后计数 |
| --- | --- | --- | --- | --- | --- | --- |
| n4/d2 | 204/204 | 通过 | 20,931（call166） | 39（全部调用均为39） | 计时段100.916 / 17.928 ms | 7,182 → 首次完整GC后0 |
| n12/d4 | 204/204 | 通过 | 64,620（call56） | 269（全部调用均为269） | 计时段350.221 / 164.454 ms | 11,046 → 首次完整GC后0 |

n4 诊断的完整数值、设备、来源及 204 个调用阶段均已通过门禁，与 R1 独立
完成的正式 Torch 数组比较，不要求失败的 R1 Jittor worker 提供不存在的输出。
live_ops 边界峰值为 call166（计时样本162）的 after-call 20,931；累计
executor 计数峰值为 7,962，204 次调用各自的增量均为 39，未观察到执行
次数突变。计时段最长 call 阶段在 call167/样本163，最长 sync 在
call171/样本167；二者不属于同一调用，不能相加当作某个样本。

首调用的 call/sync 阶段为 5.307 / 2.389 秒，单独记录。200 个插桩计时样本
的最大值为 116.728 ms（样本163），不是正式性能比。measure_end 的
live_ops 为 7,182；随后首次完整 GC 回收 3,884 个 Python 对象、live_ops
降为 0，剩余输入 Var/holder 各1；额外一次 GC 回收对象0。不应写成“必须
两次 GC 才归零”。这些观察没有删除 `KI-EXEC-018` 的全局阈值条件。

n12 诊断也通过完整数组及全部阶段门禁。live_ops 边界峰值为 call56/样本52
的 after-call 64,620；累计 executor 计数峰值 54,882，每 call 增量均为 269。
该增量与 n4 的 39 来自不同线路规模，不直接比较为性能变化。计时段最长 call
阶段位于 call75/样本71，最长 sync 位于 call95/样本91，不能相加为一个样本。
首调用 call/sync 为 5.916 / 3.907 秒；200 个插桩计时样本最大 492.204 ms
（样本157）。结束 live_ops 为 11,046，首次完整 GC 回收 2,064 对象后归零，
额外 GC 回收对象0，保留输入 Var/holder 各1。

两项各 204 调用的所有记录边界均低于 100,000 live_ops，未观察到 executor
增量突变或秒级计时样本。这是所测尺寸和有限调用次数的诊断结果，不外推
任意长循环、更大线路，亦不覆盖首轮900秒超时的缺失阶段证据。

这些逐调用日志会影响运行开销及 Python 对象分配/GC 节奏，因此未触发阈值
不能独立证明无插桩长跑同样稳定。第 3 节两次未插桩 200-repeat 补测也完成，
Jittor 最大计时样本分别为 114.181 / 492.820 ms，与本诊断相互补充；未插桩
补测没有逐阶段 live_ops 记录，不能据其秒数反推出瞬时计数上界。
诊断时间不参与正式速度比。诊断观测点是
before-call、after-call、after-sync 等边界，记录的 live_ops 峰值不是所有底层
瞬时节点的连续采样上限。累计 executor 计数与单次增量分开报告。

## 5. 剩余边界与后续优先级

1. 默认 eigh/SVD 对非零近谱的梯度/HVP 被阈值清零，优先修正这个数值正确性
   边界。同步 saved-input 最小 CPU/CUDA 复现与分离谱高阶回归通过，不能
   覆盖近谱反例；精确重谱约定、近谱误差与生命周期须分开处理。
2. `capture_step` 的 mixed capture/replay 外部 AD 静默漏掉捕获分支导数。
   应保证正确求导或明确拒绝，不能只保护没有其他可微分支的 direct case。
3. 多 GPU 常量导数的 placement：float64 `grad(x,x)` 及 sum/real/clone
   控制均数值正确，但梯度落在 ambient GPU。先恢复求导目标设备合同，
   不把它限定为 pow 或复数专属问题，也不扩大为完整多卡验收结论。
4. 当前正式 GPU 性能的明确短板是 batched solve 求导，两轮 p50 耗时为
   PyTorch 的 1.89–1.96 倍；第 3.3 节定位到 native 不接 batch、CuPy 回调及主机提交/
   状态检查路径，先推进 batched native dispatch 并保留数值/异常合同。
5. 扩围 live_ops 与启动边界：`src/core/executor.cc:194` 仍以全局
   `number_of_lived_ops < 100000` 判断是否保持 lazy，不只统计待执行工作。
   上游 `KI-EXEC-018` 仍记录 TensorNetwork BaseMPS 的 self/closure 周期
   持有可能使已执行图计入阈值。本轮纯 QR 和 n4/n12 长循环没有复现旧执行
   突变或秒级计时长尾，但不覆盖任意规模；原 900 秒 timeout 的阶段证据
   缺失，仍需利用新增日志复验冷启动，不能用温态成功代替根因复现。

[core-gaps](../../jittor-core-gaps.md) 已按本轮证据同步：已闭合的旧复现从当前
问题列表移除，上述仍未闭合项保留并指向本报告。历史报告保留原结果，不改写
为新版本状态；关闭一个最小复现不等于相邻功能的全部合同都已实现。

本报告列出的性能与 QR 复现固定上述源码，不修改运行时代码来规避计时或
生命周期问题，不通过频繁 `gc.collect()`、关闭 AD、减少同步或删除慢样本
获取表面优势。DLPack 测试合同修订和性能阶段日志补丁已在固定源码批次结束后
另行应用，收尾回归见 2.5；本报告正式性能仍使用原 `worker.py`，不能把后续
新增阶段日志当作原超时过程已经记录的证据，也不能声称新日志版已重跑性能。

## 6. 复现方法

先准备与第 1 节一致的两个独立环境，固定核心 commit/tree、插件运行时和 TC
revision。所有 Jittor 环境变量必须在首次 import 前设置；CUDA toolkit/cuDNN
路径按本机安装填写，不以只存在系统 nvcc 代替完整依赖。不要并行启动首次
Jittor import 或让其他性能任务共享此卡。

精确重现原正式计时协议时，应新建独立 worktree，将插件固定在
`0feb7324f51bfe7234dcacbc57c49e4ccd673e35`，使用该提交的原 `worker.py`
以及第 1 节的 backend hash；不要在当前开发目录回退或覆盖用户改动。
当前 worker 新增了阶段日志，可用于新一轮冷启动排查，但属于新的工具版本，
不能补出旧 900 秒超时当时未记录的阶段，也不能冒充本报告已重跑新工具。

下面从该固定插件 worktree 根目录执行，路径替换为本机的新目录。`JTTC_PERF_OUT` 必须是尚不存在
的结果目录；不能覆盖已有证据。公共配置为 `JITTOR_TORCH_SHIM=0`、
`JT_BACKEND=cuda`、`JT_USE_CUDA=1`、`JT_BUILD_USE_MKL=0`、`JT_BUILD_USE_BLAS=1`、
`OMP_NUM_THREADS=1`、`OMP_THREAD_LIMIT=1`、`MKL_NUM_THREADS=1`、
`OPENBLAS_NUM_THREADS=1`、`NVIDIA_TF32_OVERRIDE=0`、`CUDA_VISIBLE_DEVICES=0`。
此外显式设置 `PYTHONPATH` 为固定核心的 `python` 目录，`JITTOR_HOME` 为性能专用
缓存；保存实际全部环境与源码快照。线程亲和性应让两个框架保持一致。

```bash
"$JTTC_VERIFY_PY" tools/performance/run.py \
  --jittor-python "$JTTC_VERIFY_PY" --torch-python "$JTTC_TORCH_PY" \
  --tensorcircuit-source "$JTTC_TC_ROOT" --plugin-source "$PWD" \
  --output "$JTTC_PERF_OUT" \
  --jittor-tree 971f5612e5ce7e55eee545cff39d2717e61f3d23 \
  --tensorcircuit-revision e606e50b3b692315ea67f8c9da0378094570e77c \
  --device cuda --cuda-visible-device 0 --threads 1 --dtype complex64 \
  --seed 20261016 --forward-mode inference --warmup 3 --repeat 35 \
  --backend-order pytorch-first --timeout 900 \
  --workloads mps_value_and_grad --nqubits 4 --depth 2
```

n12 MPS 改为 `--nqubits 12 --depth 4 --repeat 30`；dense12 分别指定
`vqe_forward`、`vqe_value_and_grad`；solve 指定 `solve_value_and_grad`、
`--matrix-shape 32 32 4 --matrix-batch 4 --repeat 30`。每项使用独立输出目录，
第二轮改为 `jittor-first` 并按第 3 节反转大类顺序。上述通用入口不代替本地
启动器的来源与 GPU 边界审计；实际命令、环境及执行顺序以归档 receipts 为准。

原生 QR 探针与诊断分别运行如下。诊断请求应复制对应 R1 正式 `request.json`，
只改 `repeat=200` 和 `output`，保留原 `input_file` 与 `input_sha256`。

```bash
"$JTTC_VERIFY_PY" "$JTTC_PROBES/native_qr_lifetime.py" --output "$JTTC_QR_OUTPUT"
"$JTTC_VERIFY_PY" "$JTTC_PROBES/gpu_timeout_trace.py" \
  --worker tools/performance/worker.py \
  --request "$JTTC_DIAGNOSTIC_REQUEST" --output "$JTTC_DIAGNOSTIC_PREFIX" \
  --profile-call 0
```

插件定向 linalg 命令如下，需保持 CUDA profile 并从插件根目录执行：

```bash
"$JTTC_VERIFY_PY" -m pytest -v -ra --jittor-device cuda \
  tests/test_native_linalg_ad.py tests/test_complex_svd_joint_ad.py \
  tests/test_mps_qr_regression.py
```

上游五文件定向回归从固定核心根目录执行：

```bash
"$JTTC_VERIFY_PY" -m pytest -v -ra \
  tests/linalg/test_linalg_call_lifetime.py \
  tests/linalg/test_spectral_degenerate_gradients.py \
  tests/autograd/test_function_sync_in_execute.py \
  tests/type/test_complex_pow.py tests/bindings/test_dlpack_export_layout.py -k cuda
```

原实际命令还指定了各自 JUnit 输出位置，完整 argv、环境及来源快照见对应
`.done.json`；CPU AD 与 integer-zero 的实际节点亦保存在 receipts 中。
`performance-import.done.json` 单独保留初始化的 `python -c` 原命令：只 import、
创建并完整同步 2 元素 float32 `ones`、确认物理设备并记录 framework/cache。
它不预热线路；初始化亲和性修正与正式测量边界见第 3.1 节。

## 7. 附件索引

附件按以下相对布局组织；实际文件及 SHA256 以 `manifest.json` 为准。
不分发虚拟环境、整个 Jittor 编译缓存、临时编排器或无关日志。

| 附件 | 内容 |
| --- | --- |
| `native_qr_lifetime.py`、`native-qr.json`、`native-qr.done.json` | 未修改的原生 QR 复现、逐步计数、执行与来源证据 |
| `verification-summary.json` | 按 label 汇总实际 receipt、JUnit 节点计数、失败范围、命令与来源；保留旧失败及 retry，不跨批次累加通过数 |
| `performance-summary.json` | 正式/诊断分离的门禁与统计，记录本机汇总器 SHA256；不发布含本机绝对路径的 `aggregate.py` |
| `perf-r1-*/`、`perf-r2-*/` 与同名根目录 `.done.json` / `.log` | 原始 10 对的 request/report、两框架结果 JSON/完整 NPZ、dense validation、日志及 receipts；保留 n4 R1 timeout |
| `warm-perf-r1-mps*/` 与同名根目录 `.done.json` / `.log` | 两对未插桩 200-repeat 独立补测，完整门禁通过，不能覆盖原始配对 |
| `diagnostic-r1-mps4-200/`、`diagnostic-r1-mps12-200/` 与同名根目录 `.done.json` / `.log` | n4/n12 的 request、result JSON/NPZ、逐阶段 JSONL、trace-source 与 receipts |
| `interop_probe.py`、`interop.json`、`interop.done.json`、`interop.log` | 原始 20 项互操作探针及真实 16 pass / 4 fail 结果；含归因所需数据 |
| `dlpack_copy_controls.py`、`dlpack-copy-controls.json` 与 receipt/log | 6 项 producer 拒绝 / raw-capsule copy 对照全部符合预期，不修改原始失败记录 |
| `spectral_probe.py`、`spectral_summary.py`、`spectral-summary.json`、两端 JSON 与所有 receipts/logs | 完整近谱/精确重谱数据、独立解析及 Torch 对照；保留首次 Torch 启动失败 |
| `gradient_placement_batch.py`、`gradient_placement_controls.py`、`pow_device_probe.py`、`summarize_gradient_placement.py`、`gradient-placement-*.json` 与各 children 目录 | 五组独立设备放置控制及逐 observation 复核；四项 Jittor AD 仅梯度 placement 不符，保留数值正确和 ones-like 对照 |
| `profile-solve32b4-python.*`、`profile-solve32b4-native.*`、`profile-sequence*.json` | 10 步 Python/native profile、trace、完整最终值/两路梯度、CUPTI 与来源门禁；不作为正式性能比 |
| `gpu_timeout_trace.py` | 原始诊断 wrapper；SHA256 `4546bd64738067ff2918d409240fcf1c90a350de2741a8d2792247dbd6dbcb17` |
| `linalg-plugin.*`、`upstream-focused.*`、`ad-edges-cpu.*`、`integer-zero-cpu.*`、`saved-sync*.log` 与 receipts | 原生与插件定向正确性证据；适用范围见第 2 节 |
| `harness-after.*`、`dlpack-plugin-*-after.*`、`mps-sampling-cuda.*`、`plugin-cpu-full.*`、`static-checks.json` | 冻结批次后的工具/测试/静态检查，来源和计数各自独立 |
| `manifest.json` | 全部报告附件 SHA256，保留输入与源码可追溯性；不清洗原始日志/XML 的空白字节 |

归档保留原 STATE 的相对材料布局：性能和诊断使用各自目录，receipt、JSON、
XML、log 和探针保留在原对应相对位置，不另造 `formal/`、`diagnostic/` 层。
本机 `aggregate.py` 中源码目录及 request 的输入引用使用原 STATE 的绝对路径，
因此只记录其 SHA256，不连同临时绝对路径启动器一起发布。归档保留完整
JSON/NPZ/receipts，便于独立核算；正式重现实验使用持续维护的
`tools/performance/run.py`，独立原生探针
按第 6 节设置自己的固定来源与环境。无需复建本机整套临时目录才能阅读证据。

当前开发状态参见 [performance](../../performance.md)、[core-gaps](../../jittor-core-gaps.md)
与 [development-plan](../../development-plan.md)。历史超时报告保留原始结果，
不以本轮候选的成功覆盖旧版本失败。
