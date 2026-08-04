# self-skill-repository Agent Instructions

This repo is the reproducible installer for personal OpenCode skills, plugins,
and global config; `install.sh` is the source of truth.

## Install Sources

- Add new GitHub skill/plugin repos to `GITHUB_REPOS` as `owner/project`; do not only clone or link them manually.
- Add personal skills committed to this repo under `skills/<skill-name>/SKILL.md`; `install.sh` links them before third-party repos.
- Keep third-party clones under `repo/<project-name>`; `repo/` is ignored and must not be committed.
- `install.sh` intentionally skips existing clones instead of pulling, because they may contain local edits.
- `./install.sh` in this repository is the only install entry point; do not create or rely on a separate `~/install.sh` wrapper.
- Prefer one manifest entry over hard-coded clone commands. Add the smallest `install_repo()` rule only for layouts the generic rules cannot handle.

## Recognized Layouts

- `skills/<skill-name>/SKILL.md` links each child skill into `~/.agents/skills`.
- `<repo>/SKILL.md` links the repo as one skill to `~/.agents/skills/<repo>`.
- `understand-anything-plugin/skills/<skill-name>/SKILL.md` links each child skill.
- `.opencode/plugins/` links the whole repo to `~/.config/opencode/plugins/<repo>`.

## OpenCode Config

- `opencode/opencode.json` is symlinked to `~/.config/opencode/opencode.json`; plugin paths in that file are resolved from `~/.config/opencode`.
- Do not commit real credentials in `opencode/opencode.json`; use environment variables or local untracked overrides.
- Remind the user to restart OpenCode after config, plugin, skill, or agent changes because running sessions do not reload them.

## Verification

After editing installer or config files, run:

```bash
bash -n ./install.sh
./install.sh
node -e "JSON.parse(require('fs').readFileSync(process.env.HOME + '/.config/opencode/opencode.json', 'utf8'))"
```

When changing install destinations, also verify the installed links with `readlink`, especially `~/.config/opencode/opencode.json` and affected entries under `~/.agents/skills` or `~/.config/opencode/plugins`.

## Guardrails

- `link_path()` skips existing non-symlink destinations; preserve that behavior.
- There is no package manager, test runner, formatter, or CI config in this repo beyond the shell/JSON checks above.
