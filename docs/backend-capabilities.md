# 后端能力矩阵

本文件由 `python tools/backend_capabilities.py generate` 自动生成。
`resolution` 是源码事实；各 profile 的状态才是测试或人工审查结论。

接口分级沿用 `063531e5`、`316e1fe79` 的历史证据及后续专项验证，不因整套回归通过而自动升级。
2026-11-03 仅按新合同测试更新 cumsum/item、cast、eager 控制流、tree 和有界 Jacobian 的逐项评估，其他条目保留各自证据。固定核心为 clean `fix-flaw@d373fc34b`；插件基于 `ef66b6cb` 加本轮补丁，`backend.py` SHA256 为 `6d27bd994da7fec121683087d793184385e0dbe8150a09cfecf88dd99f2f8a2a`。完整 CPU/CUDA、文档示例及精确来源见 [11-03 报告](results/2026-11-03-plugin-closeout/README.md)。测量后仅更新能力元信息和文档，不改运行时、数值测试或基准代码；这不是新的 wheel/完整 complex128 验收。
已验收的固定历史 P3 组合基于 `6c0b4c26`，包含等 batch matmul、Jittor shape metadata 与 CUDA 限定的有界 tensordot 规划缓存；历史 `backend.py` SHA256 为 `86cef49700c6ec88e8ae0bb62c5261a2894e656f70390ebcc1bd5d1736a2b64d`，不代表当前工作树哈希。该组合的 Jittor 固定 `8657475f510f28a3157d1316b8132b905a081037`，tree `aac8abdcf21fb2ee02d769582a3218d980f7d3f0`，包含 `a4d3d41a` 和 `f33ef6b83`；TensorCircuit-NG 固定 `e606e50b`。
当前候选的精确源码、定向结果、唯一节点集合及是否完成全量验收以 [开发计划](development-plan.md#当前验收) 为准；定向结果不自动替换上述历史 assessment，也不从历史候选或纯工具检查推断新全量基线。历史报告保留原身份，不重新标记为当前源码。上述已验收历史组合唯一允许的 CUDA strict xfail 是 CuPy 13.6.0 负 stride producer，不豁免 Jittor consumer；CPU 的 CUDA 专用 skip 需另有真实设备验证。
QR 因子复用候选未取得稳定 A/B 收益，已撤回。保留秩检测同步、满秩 native QR、原有正则化反向及仅一阶保护；性能边界见 [性能计划](performance.md)。

上述历史组合的结果属于源码回归，不是新候选或新 wheel 的安装验收。已发布的 [0.1.0b1](releases/0.1.0b1.md) 有独立的 786 项验收证据，且不含后续 matmul 与 AD 包装优化；Jittor 和 TensorCircuit 均使用固定源码 editable 安装。
基础 eager complex64 CPU/CUDA 验收不等于全部 API、任意变换或完整 complex128 支持。complex128 全 profile、退化谱及任意 callback 的高阶 AD 不在已验收范围；待完善能力见 [核心缺口](jittor-core-gaps.md)。

- 合同方法数：186
- PyTorch 有具体路径、Jittor 仍为 stub 的差距：1

| 能力 | Jittor resolution | PyTorch resolution | CPU complex64 | 优先级 |
| --- | --- | --- | --- | --- |
| backend.__init__ | concrete | concrete | unverified |  |
| backend.__repr__ | generic_fallback | generic_fallback | unverified |  |
| backend._dev2str | concrete | concrete | partial | P2 |
| backend._gmres | abstract_stub | abstract_stub | missing |  |
| backend._str2dev | concrete | concrete | partial | P2 |
| backend.abs | concrete | concrete | unverified |  |
| backend.acos | concrete | concrete | partial | P2 |
| backend.acosh | concrete | concrete | partial | P2 |
| backend.addition | concrete | concrete | unverified |  |
| backend.adjoint | generic_fallback | generic_fallback | unverified |  |
| backend.all | concrete | concrete | verified-pass | P2 |
| backend.any | concrete | concrete | verified-pass | P2 |
| backend.arange | concrete | concrete | unverified |  |
| backend.argmax | concrete | concrete | verified-pass | P2 |
| backend.argmin | concrete | concrete | verified-pass | P2 |
| backend.argsort | concrete | concrete | verified-pass | P2 |
| backend.asin | concrete | concrete | partial | P2 |
| backend.asinh | concrete | concrete | partial | P2 |
| backend.atan | concrete | concrete | partial | P2 |
| backend.atan2 | concrete | concrete | partial | P2 |
| backend.atanh | concrete | concrete | partial | P2 |
| backend.bitwise_and | concrete | concrete | verified-pass | P2 |
| backend.bitwise_or | concrete | concrete | verified-pass | P2 |
| backend.bitwise_xor | concrete | concrete | verified-pass | P2 |
| backend.broadcast_left_multiplication | concrete | concrete | verified-pass | P0 |
| backend.broadcast_right_multiplication | concrete | concrete | verified-pass | P0 |
| backend.cast | concrete | concrete | partial | P1 |
| backend.cholesky | abstract_stub | abstract_stub | missing |  |
| backend.clip | concrete | concrete | verified-pass | P2 |
| backend.concat | concrete | concrete | unverified |  |
| backend.cond | concrete | concrete | partial | P2 |
| backend.conj | concrete | concrete | unverified |  |
| backend.convert_to_tensor | concrete | concrete | partial | P1 |
| backend.coo_sparse_matrix | concrete | concrete | partial | P2 |
| backend.coo_sparse_matrix_from_numpy | generic_fallback | generic_fallback | unverified |  |
| backend.copy | concrete | concrete | unverified |  |
| backend.cos | concrete | concrete | unverified |  |
| backend.cosh | concrete | concrete | verified-pass | P2 |
| backend.csr_sparse_matrix | concrete | concrete | partial | P2 |
| backend.csr_sparse_matrix_from_numpy | concrete | generic_fallback | partial | P2 |
| backend.cumsum | concrete | concrete | verified-pass | P1 |
| backend.deserialize_tensor | concrete | abstract_stub | verified-pass | P1 |
| backend.det | concrete | concrete | partial | P1 |
| backend.device | concrete | concrete | partial | P2 |
| backend.device_move | concrete | concrete | partial | P2 |
| backend.diagflat | concrete | concrete | unverified |  |
| backend.diagonal | concrete | concrete | unverified |  |
| backend.divide | concrete | concrete | unverified |  |
| backend.dtype | concrete | concrete | unverified |  |
| backend.eigh | concrete | concrete | verified-pass | P1 |
| backend.eigs | abstract_stub | abstract_stub | missing |  |
| backend.eigsh | abstract_stub | abstract_stub | missing |  |
| backend.eigsh_lanczos | concrete | concrete | functional-fallback | P2 |
| backend.eigvalsh | concrete | concrete | verified-pass | P1 |
| backend.einsum | concrete | concrete | partial | P1 |
| backend.eps | concrete | concrete | verified-pass | P1 |
| backend.exp | concrete | concrete | unverified |  |
| backend.expand_dims | concrete | concrete | unverified |  |
| backend.expm | concrete | concrete | functional-fallback | P2 |
| backend.eye | concrete | concrete | partial | P1 |
| backend.fft | abstract_stub | concrete | missing | P2 |
| backend.flip | generic_fallback | concrete | unverified |  |
| backend.floor | concrete | concrete | verified-pass | P2 |
| backend.floor_divide | concrete | concrete | partial | P1 |
| backend.from_dlpack | concrete | concrete | partial | P1 |
| backend.gather | concrete | concrete | partial | P2 |
| backend.gather1d | generic_fallback | generic_fallback | unverified |  |
| backend.get_random_state | generic_fallback | generic_fallback | functional-fallback | P2 |
| backend.gmres | generic_fallback | generic_fallback | unverified |  |
| backend.grad | concrete | concrete | verified-pass | P1 |
| backend.hessian | generic_fallback | generic_fallback | partial | P3 |
| backend.i | concrete | concrete | unverified |  |
| backend.imag | concrete | concrete | unverified |  |
| backend.implicit_randc | generic_fallback | generic_fallback | functional-fallback | P1 |
| backend.implicit_randn | generic_fallback | generic_fallback | functional-fallback | P1 |
| backend.implicit_randu | generic_fallback | generic_fallback | functional-fallback | P1 |
| backend.index_update | concrete | concrete | unverified |  |
| backend.inv | concrete | concrete | partial | P1 |
| backend.is_sparse | concrete | concrete | partial | P2 |
| backend.is_tensor | concrete | concrete | unverified |  |
| backend.item | concrete | concrete | verified-pass | P2 |
| backend.jacbwd | concrete | concrete | partial | P3 |
| backend.jacfwd | generic_fallback | generic_fallback | partial | P3 |
| backend.jacrev | generic_fallback | generic_fallback | partial | P3 |
| backend.jaxy_scan | generic_fallback | generic_fallback | unverified |  |
| backend.jit | concrete | concrete | functional-fallback | P1 |
| backend.jvp | concrete | concrete | verified-pass | P3 |
| backend.kron | concrete | concrete | verified-pass | P2 |
| backend.left_shift | concrete | concrete | verified-pass | P2 |
| backend.lexsort | concrete | concrete | verified-pass | P2 |
| backend.lobpcg | generic_fallback | generic_fallback | unverified |  |
| backend.lobpcg_standard | concrete | concrete | functional-fallback | P2 |
| backend.log | concrete | concrete | unverified |  |
| backend.matmul | concrete | concrete | partial | P1 |
| backend.matvec | generic_fallback | generic_fallback | unverified |  |
| backend.max | concrete | concrete | verified-pass | P2 |
| backend.mean | concrete | concrete | verified-pass | P1 |
| backend.meshgrid | concrete | concrete | verified-pass | P2 |
| backend.min | concrete | concrete | verified-pass | P2 |
| backend.mod | concrete | concrete | partial | P1 |
| backend.multiply | concrete | concrete | unverified |  |
| backend.norm | concrete | concrete | partial | P0 |
| backend.numpy | concrete | concrete | unverified |  |
| backend.one_hot | generic_fallback | generic_fallback | unverified |  |
| backend.onehot | concrete | concrete | verified-pass | P2 |
| backend.ones | concrete | concrete | unverified |  |
| backend.ones_like | concrete | concrete | unverified |  |
| backend.optimizer | concrete | concrete | partial | P1 |
| backend.outer_product | concrete | concrete | verified-pass | P0 |
| backend.pivot | generic_fallback | generic_fallback | unverified |  |
| backend.popc | concrete | concrete | partial | P2 |
| backend.power | concrete | concrete | partial | P1 |
| backend.probability_sample | generic_fallback | generic_fallback | unverified |  |
| backend.prod | concrete | concrete | unverified |  |
| backend.qr | concrete | concrete | partial | P0 |
| backend.randn | concrete | concrete | partial | P1 |
| backend.random_split | generic_fallback | generic_fallback | unverified |  |
| backend.random_uniform | concrete | concrete | partial | P1 |
| backend.real | concrete | concrete | unverified |  |
| backend.relu | concrete | concrete | verified-pass | P2 |
| backend.repeat | concrete | concrete | verified-pass | P2 |
| backend.reshape | concrete | concrete | verified-pass | P0 |
| backend.reshape2 | generic_fallback | generic_fallback | unverified |  |
| backend.reshaped | generic_fallback | generic_fallback | unverified |  |
| backend.reshapem | generic_fallback | generic_fallback | unverified |  |
| backend.reverse | generic_fallback | concrete | unverified |  |
| backend.right_shift | concrete | concrete | verified-pass | P2 |
| backend.rq | concrete | concrete | partial | P0 |
| backend.scan | generic_fallback | generic_fallback | unverified |  |
| backend.scatter | concrete | concrete | verified-pass | P2 |
| backend.schur | abstract_stub | abstract_stub | missing |  |
| backend.searchsorted | concrete | concrete | verified-pass | P2 |
| backend.serialize_tensor | concrete | abstract_stub | verified-pass | P1 |
| backend.set_random_state | concrete | concrete | functional-fallback | P2 |
| backend.shape_concat | concrete | concrete | verified-pass | P1 |
| backend.shape_prod | concrete | concrete | verified-pass | P1 |
| backend.shape_tensor | concrete | concrete | verified-pass | P0 |
| backend.shape_tuple | concrete | concrete | verified-pass | P0 |
| backend.sigmoid | concrete | concrete | verified-pass | P2 |
| backend.sign | concrete | concrete | unverified |  |
| backend.sin | concrete | concrete | unverified |  |
| backend.sinh | concrete | concrete | verified-pass | P2 |
| backend.size | concrete | concrete | unverified |  |
| backend.sizen | generic_fallback | generic_fallback | unverified |  |
| backend.slice | concrete | concrete | unverified |  |
| backend.softmax | concrete | concrete | verified-pass | P2 |
| backend.solve | concrete | concrete | verified-pass | P1 |
| backend.sort | concrete | concrete | verified-pass | P2 |
| backend.sparse_csr_from_coo | concrete | concrete | partial | P2 |
| backend.sparse_dense_matmul | concrete | concrete | partial | P2 |
| backend.sparse_shape | concrete | concrete | partial | P1 |
| backend.special_ive | abstract_stub | abstract_stub | missing |  |
| backend.special_jv | abstract_stub | abstract_stub | missing |  |
| backend.sqrt | concrete | concrete | unverified |  |
| backend.sqrtmh | generic_fallback | concrete | unverified |  |
| backend.stack | concrete | concrete | unverified |  |
| backend.stateful_randc | concrete | concrete | functional-fallback | P1 |
| backend.stateful_randn | concrete | concrete | functional-fallback | P1 |
| backend.stateful_randu | concrete | concrete | functional-fallback | P1 |
| backend.std | concrete | concrete | partial | P2 |
| backend.stop_gradient | concrete | concrete | unverified | P1 |
| backend.subtraction | concrete | concrete | unverified |  |
| backend.sum | concrete | concrete | verified-pass | P1 |
| backend.svd | concrete | concrete | verified-pass | P0 |
| backend.switch | concrete | concrete | partial | P2 |
| backend.tan | concrete | concrete | verified-pass | P2 |
| backend.tanh | concrete | concrete | verified-pass | P2 |
| backend.tensordot | concrete | concrete | verified-pass | P1 |
| backend.tile | concrete | concrete | partial | P1 |
| backend.to_dense | concrete | concrete | partial | P2 |
| backend.to_dlpack | concrete | concrete | partial | P1 |
| backend.top_k | concrete | concrete | verified-pass | P2 |
| backend.trace | concrete | concrete | unverified |  |
| backend.transpose | concrete | concrete | unverified |  |
| backend.tree_flatten | generic_fallback | concrete | partial | P2 |
| backend.tree_map | generic_fallback | concrete | partial | P2 |
| backend.tree_unflatten | generic_fallback | concrete | partial | P2 |
| backend.unique_with_counts | concrete | concrete | verified-pass | P2 |
| backend.value_and_grad | concrete | concrete | verified-pass | P1 |
| backend.vectorized_value_and_grad | concrete | concrete | functional-fallback | P2 |
| backend.vjp | concrete | concrete | partial | P3 |
| backend.vmap | concrete | concrete | functional-fallback | P1 |
| backend.vvag | concrete | concrete | functional-fallback | P2 |
| backend.where | concrete | concrete | verified-pass | P2 |
| backend.zeros | concrete | concrete | unverified |  |
| backend.zeros_like | concrete | concrete | unverified |  |
