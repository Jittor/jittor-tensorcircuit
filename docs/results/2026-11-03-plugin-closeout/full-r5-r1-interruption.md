# 完整回归手工中止说明

2026-11-03：`full-cpu-r5` 与 `full-cuda-r1` 在最终只读审阅发现
默认 `vmap` 的整数 iterable 参数兼容性回归后，由主代理停止。
对应进程组为 3973279 和 3973355，仅停止本轮创建的测试进程组。

两组退出码均为 -15，非 timeout，回执 source_unchanged=true；
分别运行 1762.06 / 1760.63 秒。停止前 CPU 已记录 469 个终结节点，
CUDA 261 个；日志中尚无 FAILED，但这不是完整回归通过。
原日志与来源回执保留，不能改标为完整验收或把中止解释为框架测试失败。

计划在同一个源码窗口恢复默认 loop 原有的 range、NumPy 整数 iterable、
generator/iterator 参数兼容性，并修正新增 sample_state 基准的整数宽度合同。
定向验证后重新启动完整 CPU/CUDA 回归，使用新标签和同一固定 Jittor 核心。
