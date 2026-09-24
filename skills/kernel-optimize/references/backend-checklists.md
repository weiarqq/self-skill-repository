# 后端与算子专项检查

在 P3/P7 使用。只读与当前任务相关的部分；这些是设计问题，不是要求把所有技术加入 kernel。
具体设备能力、API 和计数器名称以本机工具链、实际源码和对应官方文档为准。

## 1. Intel SYCL / ESIMD / XMX / DPAS

### 先核实环境和执行模型

- 检查实际设备、runtime/backend、编译目标、矩阵指令与数据类型支持。需要 Level Zero
  的任务不能静默换成 OpenCL 或 CPU；以实际执行证明，而非只看环境变量。
- 明确 work-group、work-item、subgroup 与 ESIMD vector 元素各自含义。
  不把 ESIMD 一个 work-item 持有的 `simd<T,N>` 等同于 N 个 CUDA threads。
- 检查当前 DPAS/joint_matrix 接口对操作数 shape、布局、类型与参与线程的要求，
  不跨设备照抄模板参数。

### 核心设计

为以下内容给出具体选择或不适用理由：

```text
逻辑 M/N/K → WG/work-item/lane 的输出所有权
A/B/scale/min 的 packed/SoA/重排布局
block_load / 2D load / gather 的地址、粒度与对齐
unpack / cast / scale → DPAS fragment 的映射
accumulator 的元素数、类型、live range 与 store 顺序
GRF 模式、SLM 用量、scratch 与 expected occupancy
预取/预加载距离、buffer 生命周期、barrier 的作用域
```

`grf_size<256>`、展开循环、减少间接索引、单函数/noinline、单 kernel 等：
用户指定时是硬约束，未指定时是需要比较的设计选项，不自动加入。
禁止仅由 C++ `simd` 对象的字节数得出真实寄存器数或零 spill；以编译输出及可用执行证据校验。
大 GRF、更大 tile、更多 buffers 的收益必须与资源占用和调度影响一起比较。

矩阵 fragment 放在寄存器中，不构成“不需要 SLM”的理由。
SLM 是否用于跨 work-item 复用、转置/重排或线程合作，应由数据流决定；
不用 SLM 也不天然错误，必须评估 global/register 路径是否已经更合适。

普通 load、prefetch 和 CUDA 异步拷贝不能直接画等号。
双缓冲设计必须解释独立工作、完成顺序、依赖与可见性，必要时检查生成指令或进行
预取距离/缓冲数 A/B；源码有两个数组并不证明发生了 load/compute overlap。

### 根据问题选择指标

优先实际耗时，然后选可用的 XVE/EU active/stalled、memory/cache bandwidth、
XMX/DPAS 活跃情况、GRF/scratch、occupancy、同步和指令依赖指标。
不同架构或工具版本的名称及定义可能不同，不强制某个指标必须存在。
ESIMD 的 profiler “SIMD Width=1” 不能独立证明只做了一个元素的标量计算，
应结合执行模型、生成代码与计数器解释。

集成 GPU 的共享内存场景需检查 CPU/GPU 并发流量与内存可用量；
不把缓存命中时的有效 bytes/time 当作外部 DRAM 带宽。

## 2. CUDA / Tensor Core / Triton

- 核实实际 compute capability、编译架构、PTX/SASS 路径和 datatype，不以同一产品系列
  或同叫 Tensor Core 断定指令能力一致。
- 区分 SIMT、MMA、WGMMA、其他架构矩阵指令及其 shape/布局/参与线程约束。
  对 cp.async、TMA、barrier 等逐项验证目标支持与同步语义。
- 明确 CTA/warp/lane 的输出和 load 分工，检查 coalescing、alignment、bank conflict、
  寄存器、shared memory、occupancy、CTA waves、tail 和 epilogue。
- persistent、split-K、stream-K、warp specialization、更多 pipeline stages 是候选机制，
  不是通用提速开关。量化额外 reduction、atomic/workspace 和启动代价。
- Triton 高层 tile/num_warps/num_stages 不等于生成代码一定使用理想指令。
  对关键性能假设检查编译资源报告或生成代码；控制 autotune 空间，并包含实际 workload。
- 工具按问题选择：系统 timeline 查调用/拷贝/同步，kernel profiler 查设备瓶颈，
  正确性工具查具体内存或同步风险；不在每次实验中跑所有工具。

## 3. Quantized GEMM / GEMV

首先定义编码，而不仅是位数或文件名：

```text
bit 编码/符号语义、block/group 大小、scale 与 min/zero-point 公式
A/B/C 的 dtype、累加精度、layout/stride、重排后的输出顺序
M=token 还是专家分组后的 token 数；K/N 取自实际调用
```

关注有效字节：packed weights、scale/min、输入、输出、中间量、workspace。
比较全量离线解码、在线按 tile 解码、预打包、activation 变换等方案时，
必须遵守用户约束并包含内存扩张和生命周期成本。禁止混淆 packing 与全量 FP16 解码。

逐项查证：解码在 load 后哪里发生，量化块是否与 K-step 对齐，scale 怎样广播，
是否重复解包/scale load，是否可与计算交错，重排是否破坏尾块或权重共享。

小 M / decode 不自动选 XMX，也不自动排除 XMX。依据有效 tile 利用率、
权重流量、decode 成本和真实 latency 比较；prefill 的最佳方案不能未经测试迁给 decode。
用户明确要求 XMX/DPAS 时，在该约束内优化并如实说明与其他路径的比较结果。

## 4. Attention

先锁定输入/输出布局、head dimension、Q/KV head 数、GQA 映射、Q/KV 长度、
全局 position、mask 编码/类型、causal 和 sliding-window 语义。

- 沿调用链确认第二个及后续 microbatch 的 causal offset，不能只验证初始 prefill。
- 采用 online softmax 时同时检查 running max/sum、输出累加的重标定与精度。
- 研究完整 QK → mask/softmax → PV 数据流，不仅优化 QK 后让 PV 退回逐 KV 点积。
- sliding window 若作为性能机制，需要缩小实际读取/计算的 KV tile 范围；
  仅在读完全部 KV 后设 mask，可能只保留语义而没有预期流量收益。
- 为 head dimension、context、Q 长度和窗口边界选择实际测量点。
- 用户要求沿用既有 XMX/DPAS、SLM、线程结构或单 kernel 时，逐条核验不退化。
- 检查全 mask 行、tail、padding 和相应支持语义；不以便于实现为由删除功能。

## 5. GDN / Recurrent / Chunked State

先独立写清完整状态转移、gate 的作用位置、state dtype、轴顺序、读写 alias、
序列顺序、chunk 边界和最终输出。不得仅按函数名猜公式。

将单步 recurrent、multi-token/speculative 与 chunked prefill 分别评估。
比较 state streaming、寄存器/SLM 分块、矩阵化 chunk 与融合时，计入 state 流量和中间量。
检查并发线程间真实依赖，不能为并行而打破 recurrence。

验证非零初始 state、连续多步、跨 chunk、有效 prefix、in-place 更新和未触及区域。
把 chunk 内局部测试通过与长期数值稳定性分开。

## 6. MoE / Grouped GEMM / Fused MLP

分别统计总 token 数、每专家 token 分布、选中专家数、gating 和合并方式。
查 routing → gather/group → expert compute → scatter/reduce 的完整路径。

评估 expert grouping、权重复用、grouped GEMM、gate/up fusion、activation fusion、
减少小 kernel launch、空专家跳过等机制的真实收益；不能只计内部大 GEMM。
包含排序、元数据搬运、分组与合并成本，验证空专家、负载不均、top-k 合并和输出顺序。

不通过改变专家数、top-k、模型精度或路由语义伪造性能提升；
用户明确允许这类算法改变时，作为独立配置比较并报告质量/语义变化。

## 7. 其他后端

本流程可用于其他后端，但不要把 CUDA/Intel 的执行模型强行套用。
查证对应 ISA/库/API 与内存模型后，填写同样的“机制来源/推导 → 目标实现 → 证据”映射。
没有实机或文档证据时，保留为设计假设，不填虚假的硬件规格或性能数据。
