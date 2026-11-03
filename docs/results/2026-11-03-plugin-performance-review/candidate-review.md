# 候选单 tensor 快路径与 eigh 顺序调整：独立静态审查

日期：2026-11-03。候选目录：`tensor-fastpath-candidate`；对照主仓当前冻结源码。审查仅使用源码、diff 和既有测试读取，没有导入框架、启动测试/GPU/profile，也没有修改 runtime/test/tool 文件。

## 结论

在当前 TensorCircuit `_TreeDef`、Jittor Var/BatchedVar 合同下，未发现本候选新增的 alias、pytree、HVP 或 nested batching 语义错误。候选可以继续既定定向验证及性能 A/B，但此结论不代替运行结果，也不预先认可性能收益或合入。

最终源码差分仅涉及：单 tensor 的 AD prepare/collect、mapped batch 校验，以及 eigh 的 conj/transpose 顺序。没有修改 default loop 的切片/stack、native opt-in、异常重试策略、argnums 合同或 Jittor 核心。

## runtime 逐项检查

### AD prepare/collect

- `backend.py::_prepare_gradient_args` 仅将已识别的 tensor 作为单叶处理。float/complex dtype 检查、每个参数位置各自 clone、停止梯度输入的 clone 上 `start_grad`、BatchedVar 的递归 clone 均未改变；重复对象没有按 id 去重。
- `None` spec 哨兵仅代表“单 tensor 无需重建”。当前 generic tree flatten 返回 `_TreeDef`，包括原 Python `None` 节点也返回 `_TreeDef`，因此不与合法 rich-tree spec 混淆；纯空树仍在无叶子检查处拒绝。
- `_gradients_for_args` 仍在用户函数返回后重新读取每个 rich 参数；没有提前保存可变树叶子、缓存 spec 或跨调用复用目标。单 tensor 分支拿到的仍是同一 prepared 参数对象。
- `flat_targets` 顺序、每项 `target_sizes`、offset 前进和返回 tuple/单目标拆包规则保持不变。直接取 `flat_gradients[offset]` 等价于原单叶 treedef 的 unflatten，不会丢失一层 batch 或添加/删除容器。
- `self.is_tensor` 同时识别普通 Var 与 BatchedVar。后者继续走原 `clone_batched_gradient_target`，该 helper 没有变化，不会在快路径中被误作普通 Var 或丢失嵌套 batch level。
- `grad`/`value_and_grad`/`vvag` 的 scalar loss 检查、aux 返回、单次总和求导、shared 参数梯度累加以及 warning 过滤未修改。

### mapped batch 校验

- `_mapped_batch` 的 tensor 分支仅省略创建单叶 `_TreeDef`；所读 shape 仍是该对象的 shape，BatchedVar 仍提供 logical shape。
- 非空首轴、batch size 一致、scalar/empty 拒绝、负 argnums 规范化、重复位置/越界检查均保留，仍在用户函数首次调用前完成。
- rich tree 的 flatten 和全叶 tensor 检查保留；没有改变默认 loop 对逐样本树变动的观察行为。默认函数调用次数、失败后的中止位置、native 失败不回退也未变化。

### eigh 顺序调整

- 由 `conj(A).transpose(-1,-2)` 改为 `conj(A.transpose(-1,-2))`；两者是同一逐元素共轭与轴置换的组合。投影 `(A + Aᴴ)/2`、输出 real eigenvalues、核心 eigensolver、梯度折叠和谱间隙/高阶策略均未删除或更改。
- 原输入仍参与投影左项，没有原地更新。对 off-Hermitian 输入保留完整平均投影，并非改成仅信任下三角。
- native 的 unary/transpose 规则分别保留 batch wrapper 与 logical 轴映射；交换两项的顺序本身不改变 shape、dtype 或 level。
- 是否减少 CUDA kernel/fusion 开销仍需候选 profile 与未插桩 A/B；数学等价不意味着任意 dtype/设备都已证明相同性能或数值边界。

## 新增 16 节点是否有效

| 新测试 | 节点 | 实际覆盖 |
| --- | ---: | --- |
| `test_ad_reuses_wrapper_across_tensor_and_rich_targets` | 2 | float32/complex64；同 wrapper tensor→OrderedDict→tensor；两参数同对象 alias、keyword 捕获同源对象、stopped 输入保持、独立梯度 2x/6x、空 None 节点、原输入值与设备 |
| `test_vmap_reuses_wrapper_across_tensor_and_rich_inputs` | 2 | loop/native 各一组；同 wrapper 交替输入结构；完整逐样本值和调用次数；设备检查 |
| `test_eigh_adjoint_order_preserves_projection_layout_and_hvp` | 12 | real/complex × batched/unbatched × contiguous/transpose/slice；分离谱 off-Hermitian 输入、完整 eigenvalues、每个 eigenvector 的完整 projector、重构/正交性、weighted loss、gradient/HVP |

有效性要点：

- eigh 的 transpose/slice 在 loss 内重新执行，目标准备阶段的 clone 不会提前抹掉要验证的布局操作。它证明对应布局操作路径得到覆盖，不应进一步宣称核心一定保留某种非连续物理 storage；后者需单独 metadata/profile 证据。
- projector 比较保留 eigenvector 的全部外积元素，不只是比较范数；规避了任意相位差。非均匀 vector/spectrum 权重使 AD/HVP 不是常数损失控制。
- 明确检查输入不是 Hermitian、谱间隔充分，避免只测试投影恒等或简并谱的数学不唯一性。
- 前向 factors 在 host fetch 前完成同步和设备检查；导数复用已有 `_compare` 的 dtype、shape、设备和数值容差。既有断言、容差、skip/xfail 未被删除或放宽。

边界不能夸大：

- 新增 4 个快路径节点不是全部 alias/异常/native-inner-AD 覆盖。保留原 `test_autodiff.py`、`test_autodiff_wrapper_reuse.py`、`test_native_vmap.py` 中的重复叶子、closure、unused/shared、嵌套层级、高阶、错误前无副作用和失败恢复测试仍有必要。
- 新 eigh A/B 的 reference 和 actual 使用同一个候选 AD helper，因此仅这 12 个节点不能独立证明 AD helper 本身无共同错误；新解析梯度控制和既有独立 PyTorch oracle 提供互补证据。
- 原 `test_complex_native_linalg_hessian_vector_product` 的 eigh 两个 batch 参数故意使用 off-Hermitian 输入及方向，仍是独立 Torch HVP 门禁，不能用此次旧表达式对照替代。
- 这 12 个节点不是 native-vmap eigh 测试，也不增加任意近谱、complex128 或随机/动态控制流支持声明。未覆盖的扩大范围不被自动视作候选 bug。

## 需要等待的结果

CPU/CUDA targeted 测试由主代理运行；本审查没有据未完成日志宣布通过。确认所有门禁和 source_unchanged 后，再按同输入比较候选性能。若微优化没有可辨识收益，保留撤回选择；此次静态审查没有发现必须为了正确性合入候选的理由。

## 已读候选指纹

- `src/jittor_tensorcircuit/backend.py`：`c1f03a27743c1e6966db850e3d53b9f6106c850feb1d1f9088ca513832138391`
- `src/jittor_tensorcircuit/_native_vmap.py`：`eecea82a1fc27db6df9a936f63e8d7c7a2f8d2187767a3f23826fd74cc3be9b9`
- `tests/test_autodiff.py`：`c70c49422e90f8fefccba8e9c1b38d25e2d96d13e9120feb2e2b07e893d37ebb`
- `tests/test_native_vmap.py`：`94a6784ed953bfd76c28c35bad05de67c0ffeadd9d694070ca14edd1e4bc2663`
- `tests/test_native_linalg_ad.py`：`b0ef010aebae4d6fd2b6bb4430a826ece69d6ae72abc9fa00f8a6708b7d593e7`

主仓对照 `backend.py`/`_native_vmap.py` 仍为 `6d27bd99…` / `f4906022…`；没有把候选改动写回主仓。
