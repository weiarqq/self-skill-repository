# 正确性、计时与性能判断

在 P1 建 baseline 时读取；P5–P7 按本文件执行。只检查本次改动影响的真实范围，
不要把所有条目无差别扩成大型验证工程。

## 1. 构建与执行身份

每个 baseline/candidate 必须能关联到源码状态、构建配置和实际二进制。
记录 repo commit，加本次相关 diff/变体标识；不要把有未提交修改的工作树只标为 commit。
记录设备、backend、编译器、driver/runtime、关键环境变量、实际命令和输入。
若无法确定二进制对应的代码，重建或澄清后再测。

验证新路径真实执行：实际 kernel symbol、dispatch 日志、trace、受控开关 A/B
或其他能区分路径的证据。根据 backend 选择工具，不要求每种都跑。
不要为观察而在正常计时区域保留大量 logging。

参考项目的公开成绩仅作背景；跨机器、dtype、精度、shape、cache 或计时范围的数字
不能混作公平的 baseline vs optimized 对照。

## 2. 独立 correctness oracle

首先写清契约：数学结果、精确变换、状态更新或规定执行序列的等价性。
浮点数学计算优先独立的 FP32/FP64 参考；精确编码/索引变换按契约精确比较。
如果契约本来要求特定执行序列 bitwise 等价，使用那个序列，不能强行替换成数学 oracle。

量化输入以存储的 bit、scale、min/zero 为依据独立解码。不得直接调用待测生产 decoder
作为 oracle 的 decoder；否则二者共享错误时会虚假通过。
融合算子独立验证完整公式，状态算子同时验证输出和新状态；关注应保持不变的区域。
原先独立且已验证的测试可复用，不为形式另写一套。

在看候选结果之前确定精度和误差标准，并记录来源：项目已有标准、用户要求或经说明的假设。
没有契约不能随意采用统一 `1e-2`；cosine 或平均误差不能单独掩盖局部严重错误。
适用时报告 max_abs、相对误差（说明分母保护）、RMSE 和失败元素位置。
输入含 NaN/Inf、极值、全 mask 等情况时，以明确支持的语义为准。

按影响选择测试：

| 类别 | 重点 |
|---|---|
| shape/layout | 真实 shape、tail、非整除、stride、alignment、允许的非连续输入 |
| quant | block/group 边界、scale/min/zero 索引、符号和 bit 解码、尾部及饱和语义 |
| attention | causal 偏移、跨 microbatch 的位置、sliding window、GQA/MQA、mask 类型 |
| GDN/recurrent | 初始/非零状态、chunk 边界、连续多步误差、每个有效 prefix 的状态 |
| MoE | 空专家、不均匀 token、路由 gather/scatter、top-k 权重与合并输出 |
| dispatch | 每个新增分支内部和切换边界的两侧，fallback 支持域 |
| memory/sync | 受影响的越界、alias、race、barrier、scratch 复用和生命周期 |

记录随机 seed，并保留最小失败样本。修复 correctness 之前不接受该候选的速度为成果。

## 3. 测量矩阵来自真实 workload

主指标在 P0 锁定，不能优化完再换指标。
区分 prefill、decode、speculative 多 token 和 MoE 每专家实际 M，不用总 batch 替代。
收集关键实际 shape 和必要的 dispatch 分界；不要求跑全部理论 shape。

固定输入、模型/量化版本、M/N/K、stride、layout、batch/context、线程/设备、
编译优化、graph 策略、power/热状态和内存驻留方式；不同候选的特殊准备成本须单列。
测试候选实际支持的范围；unsupported 不能伪记成失败或零耗时。

运行策略：

- 编译/JIT 和必要初始化先完成；warmup 到条件稳定，单独记录 cold-start。
- 每个关键点可从 5 组独立测量开始，根据方差与任务预算调整。这是建议起点，不是固定验收数。
- 每组重复足够次数避免计时分辨率与启动噪声主导；重复数量按耗时决定，不统一硬套 1000 次。
- 交错/轮换 baseline 与 candidate 的顺序，监测温度、频率或共享机器干扰。
- 若统计的是批量运行平均值，只报告其组间分布，不把它冒充单次 kernel 的 p95。
- 状态 kernel 每次运行前恢复等价输入状态，或者使用定义明确的同序列；不能反复更新同一
  state 后把不同状态的路径比较。输出复用、累加、cache 初始化也需要一致。

## 4. 异步计时与三种作用域

| 作用域 | 证明什么 | 注意 |
|---|---|---|
| device kernel | 指定 kernel 的设备执行时间 | 不含 host 提交和其他必要 kernel；不能声称完整 Op 提速 |
| 完整 Op | 从合法输入到所有输出就绪 | 包含本次实现需要的转换/launch/同步/收尾 |
| 端到端 | 用户请求/模型推理的实际收益 | 仅在本次任务范围内；同 workload、batch、context 等条件 |

CUDA 可用正确放置并等待完成的 events；SYCL 可用启用 profiling 且实际支持查询的 event
时间戳；其他 backend 使用其真实提供的完成时序。先核对当前 API/平台支持。
不能只计异步提交函数的 host 返回时间。多 stream/queue 时必须覆盖实际依赖与完成边界。

使用 host wall-time 时，消除前次未完成工作，并等待本次测量范围真正完成；
不要插入生产流程没有的每 kernel 强同步后，又将结果等同于原本流水执行的端到端性能。
设备时间、host 时间和重叠 kernel 的时间不能不加区分直接求和。
短 kernel 若 profiler/UI 显示 0.000 s，应获取更高精度原始数据或批量计时，不能比较两个零。

## 5. 缓存、布局转换和成本归属

分别说明权重/输入是否缓存热、是否重复同一层、是否符合真实推理的工作集。
重复使用小矩阵可能主要命中缓存；此时 bytes/time 不是 DRAM 实测带宽。
不为追求“更严格”强行 flush cache，也不为更好数字只用特殊热缓存；按目标场景设计并披露。

稳态 microbench 可以排除已在模型初始化完成的预打包，但必须同时说明准备时间、
额外内存、失效条件和复用次数。每次 Op 都发生的 activation shuffle、dequant、
layout transform、reduction 或额外 launch 不得从完整 Op 计时中删除。
两种方案的 pipeline 重叠不同，应测真实完成时间，不仅拼接各子 kernel 均值。

## 6. 比较方式与验收

对于耗时，统一单位后计算：

```text
speedup = baseline_time / candidate_time
耗时下降比例 = (baseline_time - candidate_time) / baseline_time
```

对于同定义吞吐：

```text
吞吐提升比例 = (candidate_throughput - baseline_throughput) / baseline_throughput
```

不要把耗时下降比例与吞吐提升比例互换。
给出各关键 shape 的中位数与波动范围或适当区间，不只报最优值。
差异与噪声同量级时视为未证实；增加匹配重复或缩小结论，不自动宣称小幅提升。
可以使用适合样本设计的置信区间，但不能把 IQR 直接标为置信区间。

若需要汇总，预先固定 shape 权重与方式。不同 shape 的绝对耗时、调用频率与占比可能不同，
不可只平均百分比来声称应用收益。逐点回归必须可见，尤其关键 decode/prefill 点。
只有实测支持的交叉点才适合进入 dispatch，并验证分界两侧和真实公共入口。

## 7. Profile：先问问题，再选指标

先从系统/调用层排除 copy、同步、CPU dispatch 或未命中 fast path，再下钻 kernel。
不是每个任务都必须跑全套 profiler；只有未解释的问题可能改变方案时才展开。

| 观察 | 可检验假设 | 最小有用证据 |
|---|---|---|
| 时间高且重复流量多 | 数据复用/重排不合理 | 对应层级的 bytes/带宽 + A/B |
| stalled 高、带宽不高 | 依赖链或内存延迟 | 指令/依赖、预取距离或独立工作 A/B |
| 加大 tile 反而变慢 | spill、资源占用、尾块浪费 | 编译资源报告、scratch、活跃线程及有效工作 |
| 矩阵指令路径没有收益 | tile 利用率/解量化/转换成本 | 有效工作、unpack 指令与完整 Op 时间 |
| isolated kernel 快而 Op 慢 | launch、转换、同步或集成问题 | 调用级 timeline 与完整 Op 测量 |
| 单点快而实际 workload 退化 | cache/shape/dispatch 不匹配 | 实际访问工作集与逐点延迟分布 |

命令以安装版本的 `--help`/帮助和官方文档为准。不要硬编码不受支持的 VTune knob、
Nsight metric 或把不同架构同名指标视为同义。
指标缺失时写不可采集，并用可用的微基准、编译器资源报告、反汇编或 A/B 缩小问题；
这不自动否定已成立的正确性/计时结果，但限制归因强度。

最终性能通过非 profiling 的一致条件复测。profiler replay、采样和 instrumentation
产生的耗时不能直接混入常规 baseline 对比。
