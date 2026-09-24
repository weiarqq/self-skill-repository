# Kernel 优化任务契约

复制适用内容到任务记录。用户未提供的内容由 Agent 先查代码/环境；
能够查明的不要反复询问，未知与假设显式标注。
本文件是自然语言任务模板，不是 OpenCode JSON 配置。

## 一句话任务

优化 <项目/算子/当前文件或 symbol>，在 <目标设备与 workload> 上改善 <主指标>，
保留 <关键语义/工程约束>。不是只实现 correctness baseline。

## 目标与输入

```text
目标仓库/工作目录:
当前算子文件/入口/实际 kernel:
数学公式与输出/状态副作用:
目标设备/架构:
backend/runtime:
编译器/驱动:
工作场景: prefill / decode / multi-token / MoE / other
shape 与实际含义:
stride/layout:
输入/输出/累加 dtype:
量化格式、block/group、scale/min/zero:
关键功能: mask / sliding-window / GQA / state update / other
```

## 可选参考与当前基线

参考字段可以留空或写“未提供”；由 Agent 在权限范围内选择可用资料，
没有外部资料则结合当前代码和模型知识自主推导，不要求用户补齐模板。

```text
用户指定的参考仓库/目录/URL/skill（可选）:
优先的参考文件/函数/章节（已知时填写）:
可用 kernel skills / 项目 reference/references / 文档（可选）:
实际采用的来源类型: SOURCE / SKILL / DOC / INFERENCE，可组合
自主推导的依据与待验证假设:
当前生产 baseline:
独立 correctness oracle 或现有测试:
构建命令:
正确性命令:
benchmark 命令:
可用 profiler:
```

## 验收与限制

```text
主指标及作用域: kernel latency / 完整 Op latency / E2E 等
主指标目标: 用户给定值；未给则要求可信收益且关键场景无实质回归
关键 shape 与优先级/权重:
允许回归: 用户标准；未给则不接受超出测量不确定性的关键场景退化
数值误差标准及来源:
是否必须用 XMX/DPAS/Tensor Core:
是否必须单 kernel / 单文件 / 固定线程映射 / 特定 GRF:
是否允许权重预打包:
是否允许全量 FP16 反量化:
额外内存/SLM/寄存器等限制（写清资源单位与作用域）:
是否要求保持 fallback / 环境变量开关:
必须保留的工程风格和 API:
允许修改的范围:
预算: 用户指定；未指定则采用 SKILL 的默认实验预算
可访问的目标机、模型与数据:
```

## 已确认 / 假设 / 阻塞

| 项目 | 值或结论 | 证据位置 | 状态 |
|---|---|---|---|
| 待填 | 待查 | 待查 | 已确认/假设/阻塞 |

## 可直接发给 Agent 的短任务

```text
使用 kernel-optimize skill，优化 <文件/函数>。
目标：<设备、backend、shape、dtype、prefill/decode、主指标>。
参考（可选）：<本地参考仓库/URL/skill/reference，未提供可省略>。
硬约束：<必须保留的功能、XMX/DPAS、内存/单 kernel 等真实要求>。
构建/测试/benchmark：<已有命令或让 Agent 从项目查明>。
先完成 baseline、优化机制分析和目标设计，再实现并进行正确性与性能闭环。
未给参考时，使用可用 kernel skills、项目 reference/references、当前代码与模型知识；
没有外部资料也继续，推导标记 INFERENCE，不伪造已读源码或实测结果。
不要在 naive 实现或编译通过后结束，不要把未实测方案标记为优化成功。
阶段通过后自动继续，不需要逐阶段请求确认；真实权限或语义阻塞除外。
```
