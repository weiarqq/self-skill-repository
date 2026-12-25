# self-skill-repository Agent Instructions

This repo is the reproducible installer for personal OpenCode skills, plugins,
and global config. `repository.json` is the repository source of truth and
`install.sh` is the only installation entry point.

## Install Sources

- Add new GitHub skill/plugin repos to `repository.json` as `owner/project`; do not only clone or link them manually.
- `tool.json` is generated and tracked. Its entries are added and removed automatically, but existing boolean values are user-controlled and must be preserved.
- Keep third-party clones under `repo/<project-name>`; `repo/` is ignored and must not be committed.
- `install.sh` intentionally skips existing clones instead of pulling, because they may contain local edits.
- Prefer one manifest entry over hard-coded clone commands. Add the smallest discovery rule to `scripts/manage_tools.py` only for layouts the generic rules cannot handle.

## Recognized Layouts

- `skills/<skill-name>/SKILL.md` links each child skill into `~/.agents/skills`.
- `<repo>/SKILL.md` links the repo as one skill to `~/.agents/skills/<repo>`.
- `understand-anything-plugin/skills/<skill-name>/SKILL.md` links each child skill.
- `.opencode/plugins/*.{js,mjs,cjs,ts}` lists each plugin separately; enabled plugin repositories link to `~/.config/opencode/plugins/<repo>`.

## OpenCode Config

- `opencode/opencode.json` is symlinked to `~/.config/opencode/opencode.json`; plugin paths in that file are resolved from `~/.config/opencode`.
- Do not commit real credentials in `opencode/opencode.json`; use environment variables or local untracked overrides.
- Remind the user to restart OpenCode after config, plugin, skill, or agent changes because running sessions do not reload them.

## Verification

After editing installer or config files, run:

```bash
python3 -m unittest tests.test_manage_tools -v
bash -n ./install.sh
bash tests/test_install.sh
./install.sh
node -e "JSON.parse(require('fs').readFileSync(process.env.HOME + '/.config/opencode/opencode.json', 'utf8'))"
```

When changing install destinations, also verify the installed links with `readlink`, especially `~/.config/opencode/opencode.json` and affected entries under `~/.agents/skills` or `~/.config/opencode/plugins`.

## Guardrails

- `link_path()` skips existing non-symlink destinations; preserve that behavior.
- `unlink_path()` removes only symlinks that exactly target the expected managed source; never remove regular files or unrelated symlinks.
- There is no package manager, test runner, formatter, or CI config in this repo beyond the shell/JSON checks above.

## Windows / WSL 命令执行规范

- 向用户提供 Windows 命令、编译步骤或脚本时，默认使用 PowerShell（PS）语法，并使用 `powershell` 代码块；除非用户明确要求 CMD，否则不要默认给出 CMD 指令。
- PowerShell 示例使用 `$env:NAME` 设置环境变量，使用 `&` 调用带空格路径的程序；多行命令使用 PowerShell 反引号续行或参数数组，不要混入 CMD 的 `set`、`call`、`^` 等语法。
- MSVC、oneAPI 等必须通过 `.bat` 初始化环境时，提供从 PowerShell 可执行的环境导入或 `cmd.exe /d /c` 包装，确保初始化和构建在同一进程内完成；不要要求用户改用 CMD，也不要假设直接运行 `.bat` 会修改父 PowerShell 的环境变量。
- Windows 原生工具通过 `cmd.exe /d /c` 或 `powershell.exe -NoProfile -NonInteractive -Command` 执行，禁止使用 `/k`、`-NoExit` 或交互式 Shell。
- 默认使用 `</dev/null` 关闭 stdin，确保命令执行完成后自动退出并返回真实退出码。
- oneAPI、MSVC 等环境初始化必须与目标命令在同一进程内执行，不得假设环境变量跨调用保留。例如：
  `cmd.exe /d /c 'call C:\PROGRA~2\Intel\oneAPI\setvars.bat && vtune.exe -help' </dev/null`
- Windows 工具使用 Windows 路径，必要时通过 `wslpath` 转换；复杂命令优先使用 `.bat` 或 `.ps1` 脚本。
- 长时间任务优先在 Windows 侧重定向日志（`> D:\task.log 2>&1`），避免 WSL I/O 管道阻塞。
- 设置合理超时。超时后检查 Windows 子进程及日志，确认旧任务结束后再重试，禁止盲目重复执行。

## Long-running commands

For long-running builds, benchmarks, tests, and validation commands:

- Do not silently run long-running commands when progress can be exposed.
- Do not redirect all stdout/stderr only to a log file with `> log 2>&1`.
- Prefer streaming output to the terminal while also saving it to a log.
- Keep me informed when transitioning between major validation stages.
- If a command produces no output for a long time, inspect its status or log periodically.
- Report meaningful intermediate results when available.
- After completion, summarize important results, failures, and next steps.

