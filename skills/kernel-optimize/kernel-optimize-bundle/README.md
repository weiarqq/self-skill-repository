# kernel-optimize

一个用于指挥 coding agent 优化算子的 OpenCode skill。

重点不是“生成能工作的 kernel”，而是：

```text
真实 workload + baseline
  → 参考源码/dispatch/kernel/layout 深读
  → 性能机制提取
  → 目标硬件适配与设计
  → 生产路径实现
  → 独立 correctness
  → 同条件 benchmark
  → 按需 profile 与假设驱动迭代
  → 有证据的验收
```

支持通用工作流，并提供 Intel SYCL/ESIMD/XMX/DPAS、CUDA/Tensor Core/Triton、
quant GEMM/GEMV、Attention、GDN 和 MoE 的专项检查。
不绑定某个模型，不要求多个子 agent，不安装任何依赖，也不修改权限。

## 1. 包内容

```text
kernel-optimize-bundle/
├── README.md
├── AGENTS.append.md                 # 可选：合并到现有 AGENTS.md，不能直接覆盖
├── commands/
│   └── kernel-opt.md                 # 可选：/kernel-opt 入口
└── kernel-optimize/                  # 把整个目录安装到 skills 下
    ├── SKILL.md                      # 主流程，P0–P8
    ├── references/
    │   ├── research-and-design.md
    │   ├── measurement-and-correctness.md
    │   ├── backend-checklists.md
    │   └── sources.md
    └── templates/
        ├── task.md
        └── worklog.md
```

只复制 SKILL.md 会缺少按阶段引用的专项文档；请复制整个 kernel-optimize 目录。
支持文件按需读取，不要求每次加载全部内容。

## 2. 项目级安装：推荐

将本包解压后，把目录放成：

```text
<你的项目>/
└── .opencode/
    ├── skills/
    │   └── kernel-optimize/
    │       ├── SKILL.md
    │       ├── references/...
    │       └── templates/...
    └── commands/
        └── kernel-opt.md
```

Linux / WSL / macOS：在目标项目根目录执行。
先将 SRC 换成解压后的 kernel-optimize-bundle 真实目录。
下面命令遇到同名 skill/command 会停止，避免覆盖已有内容。

```bash
SRC="/absolute/path/to/kernel-optimize-bundle"
(
  set -eu
  test -f "$SRC/kernel-optimize/SKILL.md"
  test -f "$SRC/commands/kernel-opt.md"
  test ! -e .opencode/skills/kernel-optimize
  test ! -e .opencode/commands/kernel-opt.md
  mkdir -p .opencode/skills .opencode/commands
  cp -R "$SRC/kernel-optimize" .opencode/skills/
  cp "$SRC/commands/kernel-opt.md" .opencode/commands/
)
```

Windows PowerShell：在目标项目根目录执行。
先把 `$src` 换成解压目录；不覆盖同名文件。

```powershell
$ErrorActionPreference = 'Stop'
$src = 'C:\path\to\kernel-optimize-bundle'
if (-not (Test-Path -LiteralPath "$src\kernel-optimize\SKILL.md")) {
    throw '源 SKILL.md 不存在，请检查 $src。'
}
if (-not (Test-Path -LiteralPath "$src\commands\kernel-opt.md")) {
    throw '源 kernel-opt.md 不存在，请检查 $src。'
}
if ((Test-Path -LiteralPath '.opencode\skills\kernel-optimize') -or
    (Test-Path -LiteralPath '.opencode\commands\kernel-opt.md')) {
    throw '已有同名 skill 或 command，请先检查差异，勿直接覆盖。'
}
New-Item -ItemType Directory -Force -Path '.opencode\skills', '.opencode\commands' | Out-Null
Copy-Item -LiteralPath "$src\kernel-optimize" -Destination '.opencode\skills\' -Recurse
Copy-Item -LiteralPath "$src\commands\kernel-opt.md" -Destination '.opencode\commands\'
```

安装后重新进入项目的 OpenCode 会话，再显式要求加载 skill。
这是让 Agent 读取规则的入口；不是宣称已在你的机器安装或验证过。

## 3. 全局安装：适合多个项目复用

也可以安装到以下全局目录，项目级和全局级二选一即可：

```text
~/.config/opencode/skills/kernel-optimize/
~/.config/opencode/commands/kernel-opt.md
```

官方 V1/V2 文档均列出以上全局目录。Windows 使用当前 OpenCode 环境所解析的用户主目录；
项目级安装最不容易混淆不同用户/WSL 的配置。避免无意安装多个同名副本。

## 4. 调用

安装 command 后，在 OpenCode 输入：

```text
/kernel-opt 优化 ggml/src/ggml-sycl/中的目标算子，参考 ../references/ninfer 和 ../references/vllm，先研究真实 kernel，再适配实现并验证性能。
```

或者不安装 command，直接说：

```text
请加载 kernel-optimize skill，并按它的流程完成下面的算子优化任务：……
```

命令没有锁定 agent 或 model，使用当前配置；需要由具备相应读写/运行权限的 agent 执行。
skill 无法绕过只读模式、审批或缺失的工具。
V1/V2 的 skill 工具参数不同，command 要求按当前 schema 调用，不硬编码 name/id。

查看是否真正加载：在会话中应能看到 Agent 调用了 skill 工具，随后按需读取参考文件。
只有回答“我会遵循”而没有读取，不能算已加载。若缺失，检查目录、SKILL.md 大小写、
frontmatter、同名定义及当前权限，必要时重新开启会话。

## 5. 为你的 SYCL/XMX 工作给出的任务写法

下面是任务输入样例，不是已测的性能方案。硬件/shape/约束必须替换成当前真实信息。

```text
/kernel-opt
目标：优化 <实际源文件/函数> 的 Q4_K GEMM。
平台：<实际 Intel GPU 型号>，SYCL/ESIMD。
工作场景：<prefill 或 decode>；M/N/K 和 layout 从真实调用提取并报告。
参考：../references/ninfer、../references/vllm，以及当前 llama.cpp 路径。

硬约束：
- <确实要求时填写：必须使用 XMX/DPAS。>
- <确实要求时填写：不允许全量 FP16 反量化，但可评估 packed 权重重排。>
- <确实要求时填写：新增文件 + 最小 dispatch hook + 环境变量 A/B。>
- 保持原有量化、输出、tail 和实际支持范围。

先定位实际 baseline 与参考 kernel，提取性能机制并写出目标适配设计。
不要在最基础实现或编译通过后结束；用独立 oracle、相同条件 benchmark 和
有假设的迭代完成任务。无法在目标机测量时明确标记 UNVERIFIED。
预算：<需要时覆盖默认预算>。
```

本 skill 不默认强制所有任务使用 XMX 或单 kernel；只把当前用户明确提出的要求变成硬约束。
这样不会把大 M 的设计未经验证套给单 token decode，也不会违背必须 XMX 的具体任务。

## 6. 可选：减少遗漏加载

把 AGENTS.append.md 中的内容合并到目标项目已有的 AGENTS.md。
不要覆盖原文件，也不要复制参考仓库的 AGENTS.md 来替代自己的项目规则。
触发规则只用于 kernel 优化任务，不污染普通修 bug/文档任务。

其他 coding 工具没有原生 skill 机制时，可以明确让它先读取 kernel-optimize/SKILL.md，
再按其中的相对路径读取 supporting files；安装/自动发现行为以该工具自己的机制为准。

## 7. 验收不是无限循环

默认最多 8 轮假设驱动的完整性能实验，可以由任务覆盖；达到目标可提前结束。
连续 3 轮无收益且没有剩余高价值方向可有证据地收敛。
编译/正确性修复不是凑轮数，研究也不必先读完所有仓库。

最终必须区分：

```text
OPTIMIZED_VERIFIED          已验证优化且原目标满足
NO_IMPROVEMENT_VERIFIED     已测方案未优于基线，保留基线；不代表全局无解
PARTIAL_TARGET_UNMET        有成果但原目标未满足
UNVERIFIED                 缺关键目标机/正确性/性能验证
BLOCKED                    关键前提阻塞
ANALYSIS_ONLY              本来只要求分析/设计
```

不允许用预算耗尽、只有正确性、或“采用了高级指令”冒充优化完成。
最终结果要求能够追踪：参考机制 R# → 实际代码 → 实验 E# → 完整路径性能。

## 8. 能力边界与验证情况

skill 是可复用的流程指令，不是运行时强制门禁，不能保证任意模型都严格执行或一定跑出更快 kernel。
采用显式 command、阶段记录和真实测试证据，是为了便于发现跳步和无依据结论。
它不能创造硬件权限、benchmark 环境或 profiler 能力，也不会后台自动执行。

本包的交付检查应核对 frontmatter、相对路径、文件完整性及安装命令的非覆盖行为。
未在用户的 OpenCode、目标 GPU 或模型环境中执行集成测试；不包含任何真实性能成绩。
格式来源和方法参考见 kernel-optimize/references/sources.md。
