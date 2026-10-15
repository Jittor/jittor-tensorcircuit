# 后端能力矩阵

本文件由 `python tools/backend_capabilities.py generate` 自动生成。
`resolution` 是源码事实；各 profile 的状态才是测试或人工审查结论。

评估基线保留 `063531e5` 与 `316e1fe79` 的历史证据；本轮冻结插件源码 `67c98560`，使用 Jittor 2.0.0@`73bffaed`。
核心源码 tree `e0d9446` 与上游 `659e6a47` 相同，TC 固定 `e606e50b`；最终 CPU/CUDA XML 均为 786 项，保留原 703 项并新增 83 项。
CPU：777 passed、9 skipped（1789.66 秒）；CUDA：784 passed、1 skipped、1 strict xfailed（10230.99 秒）；两次完整会话均退出 0。
CPU 跳过的 8 项 CUDA 专用测试均在 CUDA 通过；源码环境缺少的 cotengra 已在独立 wheel CPU 和 CUDA 补验。
独立安装 0.1.0b1 wheel CUDA 全量：785 passed、1 strict xfailed、0 skipped（11350.82 秒）；保留同一 786 节点、退出 0，安装来源与完整性核对通过。核心和 TC 仍为固定源码 editable，不外推三项目 PyPI/wheel 全链路验收。
CUDA 唯一 strict xfail 是 CuPy 13.6.0 负 stride producer，不豁免 Jittor consumer；官方 core 按当前断言为 322 passed、42 skipped、1 xfailed，两会话退出 0 且完整性标记齐全。
当前套件及上述排除范围内，基础 eager complex64 CPU/CUDA beta 验收通过；不据此升级全部 API、任意变换或完整 complex128 的能力声明。
SGD 独立 copy 快照修正的是测试假设而非核心；一般复数零底反向和秩亏 QR 高阶为明确拒绝边界，不是已实现相应导数。
历史记录、本轮完整性核对及范围说明见 [开发记录](development-plan.md) §3.15–§3.17。
原生 complex128 已注册且 operand-cast 修复已合入，但完整 CPU/CUDA complex128 profile 仍待验收。
新增 complex64 linalg 高阶 AD 回归不代表退化谱、任意 callback 或 complex128 高阶已全面通过。

- 合同方法数：180
- PyTorch 有具体路径、Jittor 仍为 stub 的差距：0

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
| backend.cast | concrete | concrete | unverified |  |
| backend.cholesky | abstract_stub | abstract_stub | missing |  |
| backend.clip | concrete | concrete | verified-pass | P2 |
| backend.concat | concrete | concrete | unverified |  |
| backend.cond | concrete | concrete | unverified |  |
| backend.conj | concrete | concrete | unverified |  |
| backend.convert_to_tensor | concrete | concrete | partial | P1 |
| backend.coo_sparse_matrix | concrete | concrete | partial | P2 |
| backend.coo_sparse_matrix_from_numpy | generic_fallback | generic_fallback | unverified |  |
| backend.copy | concrete | concrete | unverified |  |
| backend.cos | concrete | concrete | unverified |  |
| backend.cosh | concrete | concrete | verified-pass | P2 |
| backend.cumsum | concrete | concrete | functional-fallback | P1 |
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
| backend.floor | concrete | concrete | verified-pass | P2 |
| backend.floor_divide | concrete | concrete | partial | P1 |
| backend.from_dlpack | concrete | concrete | partial | P1 |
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
| backend.item | concrete | concrete | unverified |  |
| backend.jacbwd | concrete | concrete | unverified |  |
| backend.jacfwd | generic_fallback | generic_fallback | partial | P3 |
| backend.jacrev | generic_fallback | generic_fallback | unverified |  |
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
| backend.power | concrete | abstract_stub | partial | P1 |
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
| backend.shape_concat | concrete | concrete | unverified |  |
| backend.shape_prod | concrete | concrete | unverified |  |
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
| backend.special_jv | abstract_stub | abstract_stub | missing |  |
| backend.sqrt | concrete | concrete | unverified |  |
| backend.sqrtmh | generic_fallback | generic_fallback | unverified |  |
| backend.stack | concrete | concrete | unverified |  |
| backend.stateful_randc | concrete | concrete | functional-fallback | P1 |
| backend.stateful_randn | concrete | concrete | functional-fallback | P1 |
| backend.stateful_randu | concrete | concrete | functional-fallback | P1 |
| backend.std | concrete | concrete | partial | P2 |
| backend.stop_gradient | concrete | concrete | unverified | P1 |
| backend.subtraction | concrete | concrete | unverified |  |
| backend.sum | concrete | concrete | verified-pass | P1 |
| backend.svd | concrete | concrete | verified-pass | P0 |
| backend.switch | concrete | concrete | unverified |  |
| backend.tan | concrete | concrete | verified-pass | P2 |
| backend.tanh | concrete | concrete | verified-pass | P2 |
| backend.tensordot | concrete | concrete | verified-pass | P1 |
| backend.tile | concrete | concrete | partial | P1 |
| backend.to_dense | concrete | concrete | partial | P2 |
| backend.to_dlpack | concrete | concrete | partial | P1 |
| backend.top_k | concrete | concrete | verified-pass | P2 |
| backend.trace | concrete | concrete | unverified |  |
| backend.transpose | concrete | concrete | unverified |  |
| backend.tree_flatten | generic_fallback | concrete | unverified |  |
| backend.tree_map | generic_fallback | concrete | unverified |  |
| backend.tree_unflatten | generic_fallback | concrete | unverified |  |
| backend.unique_with_counts | concrete | concrete | verified-pass | P2 |
| backend.value_and_grad | concrete | concrete | verified-pass | P1 |
| backend.vectorized_value_and_grad | concrete | concrete | functional-fallback | P2 |
| backend.vjp | concrete | concrete | partial | P3 |
| backend.vmap | concrete | concrete | functional-fallback | P1 |
| backend.vvag | concrete | concrete | functional-fallback | P2 |
| backend.where | concrete | concrete | verified-pass | P2 |
| backend.zeros | concrete | concrete | unverified |  |
| backend.zeros_like | concrete | concrete | unverified |  |
