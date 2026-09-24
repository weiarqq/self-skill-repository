# 格式与方法参考

原包记录的核对日期：2026-09-24；下列格式/方法链接沿用原包，本次流程修订未重新在线核验。

v1.1.0 调整：参考资料可选；支持 kernel skills、项目 reference/references、文档及模型
知识/自主推导。它们是可选设计来源，不降低独立正确性、真实 dispatch 和性能验收标准。
下列链接不是运行本 skill 的必备前置资料；没有外部访问能力时仍可按流程优化。

本包是为“多来源设计、实验验证的目标算子优化”编写的工作流，不是下列项目的官方 skill。
8 轮实验预算、3 轮无收益收敛条件、P0–P8 阶段和状态名称是本包约定，可按用户任务覆盖。
本包没有预先分析某个 ninfer/vLLM kernel，也没有附带任何硬件 benchmark 结果。
执行具体任务时必须检查当时的实际代码与工具版本，不把这里的链接当作已完成研究。

## OpenCode 格式

- OpenCode Agent Skills（V1 文档）：
  https://opencode.ai/docs/skills/
  用途：项目/全局路径、SKILL.md 命名、YAML frontmatter、按需加载。
- OpenCode Skills（V2 文档）：
  https://opencode.ai/v2/docs/skills/
  用途：目录式 skill、支持文件相对路径、skill ID 与加载行为。
- OpenCode Commands（V1 文档）：
  https://opencode.ai/docs/commands/
  用途：Markdown command 文件、commands 目录和 $ARGUMENTS。
- OpenCode Commands（V2 文档）：
  https://opencode.ai/v2/docs/commands/
  用途：核对相同的 Markdown command 入口。
- OpenCode Rules：
  https://opencode.ai/docs/rules/
  用途：将可选触发规则合并到项目 AGENTS.md。

本包只使用目录式 SKILL.md、name/description 等通用字段和 Markdown command。
不提供权限 JSON 或硬编码 skill 工具参数，因为 V1/V2 对这些配置和调用存在差异。
不会更改用户 model、agent、权限和 opencode.json。

## 工程方法参考

- ninfer AGENTS.md：
  https://github.com/Neroued/ninfer/blob/master/AGENTS.md
  参考点：显式交付范围、数值证据、性能结论与测量作用域匹配。
- ninfer Op development：
  https://github.com/Neroued/ninfer/blob/master/docs/maintainer/op-development.md
  参考点：独立 oracle、实际生产入口及不同算子/端到端测量范围。
  注意：不将 ninfer 自己的产品限制、工作目录或维护规则移植为用户项目的要求。
- NVIDIA CUDA C++ Best Practices Guide：
  https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
  参考点：异步计时、性能测量、有效带宽与优化决策。
- Intel oneAPI GPU Optimization Guide，2025.2 版本入口：
  https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/overview.html
  参考点：执行模型、寄存器/SLM、显式 SIMD 和 profiling 的检查维度。
  这是已核对的版本化入口，不表示它是当前最新版；具体硬件/API 仍需按本机版本核实。

## 建议由执行 Agent 查证的参考仓库

这些是候选来源，不声称其中存在与每个目标直接匹配的实现，也不要求全部研究：

```text
https://github.com/Neroued/ninfer
https://github.com/vllm-project/vllm
https://github.com/flashinfer-ai/flashinfer
https://github.com/NVIDIA/cutlass
https://github.com/ggml-org/llama.cpp
https://github.com/oneapi-src/oneDNN
https://github.com/intel/xetla
```

有指定时优先使用用户明确指定且已存在的本地参考仓库；未指定时可使用可用 kernel skills、
项目 reference/references、相近实现、文档或自主推导，不必访问这里的任何外部仓库。
新增依赖、下载或复制代码须遵守权限和许可证，不因缺少参考而擅自安装或下载。
