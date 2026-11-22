# 后端能力矩阵

`python tools/backend_capabilities.py generate` 根据后端源码和逐项测试记录生成此表。
表中的实现方式来自源码，CPU complex64 列记录已有测试或审查的结果。

[机器可读矩阵](backend-capabilities.json)包含 CUDA、complex128、逐项测试和历史基线。历史记录中的报告路径相对于 [P3 文档归档](https://github.com/Jittor/jittor-tensorcircuit/tree/54ad153deed19491e25cf19d444191d289974b6c/docs)。

- 后端接口共 186 个方法。
- 其中 1 个方法由 PyTorch 实现，Jittor 仍使用抽象接口。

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
