# 短 CUDA scan 交叉点诊断

结论：本机短 complex64 scan 存在明显的算法优化空间，不是仅靠删掉插件包装就能消除；但本轮不建议直接加入默认插件硬阈值。优先把完整数据交给核心统一优化 scan 调度；doubling 可保留为后续受限候选，不把它宣布为已验收的插件快速路径。

## 证据与范围

- [完整汇总](scan-crossover-r1/summary.json) `accepted=true`，48 个 case、两轮顺序反转，三臂均串行；每臂 warmup 3、repeat 30。两轮 worker 均 exit 0、无 timeout；[外层回执](scan-crossover-r1.json) exit 0、292.09 秒、`source_unchanged=true`。
- 固定核心 `d373fc34b4a1ad692d43ef104a4ebd9a501279f7`；插件 HEAD `ef66b6cb38bee75a57e4ccd503a5c04b0bcb5a33` 加本轮冻结修改，`backend.py` SHA-256 为 `6d27bd994da7fec121683087d793184385e0dbe8150a09cfecf88dd99f2f8a2a`。两轮源码一致。
- 普通 Var、连续二维输入、末轴：rows=2/32，length=3/8/16/32/64/128，float32/complex64；forward 是 stop-grad inference，AD 是平方范数损失的 value_and_grad。不能与旧 trainable-forward A/B 混为同一模式。
- 全部首末输出/梯度数组通过原容差的宽 NumPy 参考、重复性与算法间门禁；逐次强同步并检查实际 CUDA/形状/dtype。没有因此验收 HVP、非连续输入、非有限值、整数、BatchedVar 或其他硬件。
- 原始样本、完整数组及元数据在 [round-1](scan-crossover-r1/round-1/round.json) / [round-2](scan-crossover-r1/round-2/round.json)。共享缓存，first-call 不是独立冷启动；以下只是描述性测量，不宣称统计显著。

## 算法交叉点

比值为 doubling/native，低于 1 表示 doubling 较快。范围包含两种 rows、前向/AD 和两轮；“稳定胜出”要求该 case 两轮的 p50、p90 均低于 1，不是置信区间。

| dtype / 已测长度 | p50 比值范围 | p90 比值范围 | 稳定胜出 case |
| --- | ---: | ---: | ---: |
| float32 / 3 | 0.635–0.834 | 0.601–0.854 | 4/4 |
| float32 / 8 | 0.786–1.004 | 0.650–1.007 | 3/4 |
| float32 / 16、32、64、128 | 1.054–1.801 | 0.913–1.716 | 0/16 |
| complex64 / 3、8、16、32 | 0.220–0.646 | 0.227–0.664 | 16/16 |
| complex64 / 64 | 0.497–0.782 | 0.524–1.121 | 3/4 |
| complex64 / 128 | 0.502–0.901 | 0.551–0.988 | 4/4 |

float32 的前向边界不能直接用于 AD：32×8 AD 在第二轮 p50/p90 已约为 1.004/1.007，接近持平而非确定获益。长度至少 16 时，所有 float32 case 的 p50 都更慢。

complex64 在已测长度 3/8/16/32 上前向和 AD 同时明显获益。例如 2×3 的前向 native p50 为 124.35/125.03 µs，doubling 为 29.68/37.97 µs；AD 为 350.07/327.99 µs 对 142.68/124.40 µs。32×32 AD 也为 353.67/337.17 µs 对 198.84/209.87 µs。但 2×64 AD 第二轮 doubling p90 为 390.79 µs，高于 native 的 348.65 µs；长度 128 又均通过，说明不能把尾延迟结果压成一个已经确认的单调阈值。

## 公共包装差异

下表是各组 24 个观测的中位数；差值是分别计时的 public/native 相减，并非隔离出的纯 Python 包装耗时。

| dtype / 模式 | public/native p50 中位数 | p50 差值中位数 |
| --- | ---: | ---: |
| float32 / forward | 1.140 | +5.90 µs |
| float32 / AD | 1.038 | +6.34 µs |
| complex64 / forward | 1.049 | +6.36 µs |
| complex64 / AD | 1.034 | +11.11 µs |

float32 inference 的公共包装差异较一致，值得结合 Python profile 做小改；AD 包装占比通常较小。complex64 forward 的 public/native p50 从 0.690 到 1.667，存在反向和顺序敏感点，不能将全部差值都归因于包装代码。它也不足以解释短复数 raw scan 与 doubling 的数倍差距。

## 是否在插件加入短路

暂不默认启用。数据支持“值得优化短复数扫描”，尚不支持“一个插件阈值已经跨输入合同和硬件验收”。现阶段核心统一入口能同时覆盖普通 Var、native vmap 与 reverse-scan AD，优于在插件添加仅普通 Var 可用的另一套算法策略；核心本身仍需依据测量选择算法，不能声称迁移层次就自动消除阈值问题。

若上游优化暂不能落地，再考虑普通 Var、实际 CUDA、complex64、短末轴的受限候选；先补 rows=1024、候选边界邻点及中间长度、layout/base-gradient/nonfinite/HVP，再用完整公共 K.cumsum 做 native-only 与候选的 matched A/B。当前已测长度集合不能直接推广为所有 length≤32。float32 暂不引入分流：除长度 3 外，其 AD 收益边界过窄。CPU 加宽精度保护、BatchedVar、half/整数路径保持不变。

不采用运行时试跑选择、读取数据判定有限性、ambient-device 分流、扩大容差或移除 stop_fuse 等捷径；也不把本诊断的 raw 算法比值写成新插件/PyTorch 速度比。
