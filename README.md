# self-skill-repository

Personal OpenCode skill/plugin installer.

This repository keeps only installation metadata and OpenCode config under git.
Third-party skill/plugin repositories are cloned into `repo/` locally and are not
committed.

## Layout

```text
self-skill-repository/
  repository.json         # GitHub repository source of truth
  tool.json               # Generated skill/plugin enablement state
  install.sh              # Clone, synchronize, and install entry point
  scripts/manage_tools.py # Manifest synchronization implementation
  opencode/opencode.json  # Global OpenCode config, installed by symlink
  opencode/commands/      # Personal OpenCode commands, installed by symlink
  skills/                 # Personal skills committed with this repository
  reference/              # Local reference materials, installed by symlink
  repo/                   # Local clones, ignored by git
```

## Install On A New Machine

```bash
git clone <this-repository-url> ~/self-skill-repository
cd ~/self-skill-repository
./install.sh
```

`./install.sh` in this repository is the only install entry point. There is no
separate `~/install.sh` wrapper.

The installer will:

- Clone missing GitHub repositories listed in `repository.json` into `repo/`.
- Discover skills and plugins and synchronize `tool.json`.
- Link `opencode/opencode.json` to `~/.config/opencode/opencode.json`.
- Link `reference/` to `~/.config/opencode/reference`.
- Link `opencode/commands/*.md` to `~/.config/opencode/commands/` (creating the directory if needed).
- Link enabled skills to `~/.agents/skills`.
- Link enabled OpenCode plugin repositories and synchronize their config paths.
- Link local `skills/<skill-name>/` directories to `~/.agents/skills`.
- Link third-party skills to `~/.agents/skills`.
- Link OpenCode plugins to `~/.config/opencode/plugins`.

Restart OpenCode after running the installer because config, commands, and plugins are
loaded at startup.

## Add A Skill Or Plugin Repository

For personal skills maintained in this repository, add them under:

```text
skills/<skill-name>/SKILL.md
```

Then run `./install.sh`.

For third-party GitHub skill/plugin repositories, edit `install.sh` and add one
GitHub `owner/project` entry:
Edit `repository.json` and add one GitHub `owner/project` entry:
For personal skills maintained in this repository, add them under:

```text
skills/<skill-name>/SKILL.md
```

Then run `./install.sh`.

For third-party GitHub skill/plugin repositories, edit `install.sh` and add one
GitHub `owner/project` entry:

```json
{
  "repositories": [
    "owner/project-name"
  ]
}
```

Then run:

```bash
./install.sh
```

Newly discovered tools are added to `tool.json` as `true`. Existing boolean
values are preserved and stale entries are removed. Set a tool to `false` and
run `./install.sh` to unlink it. Only links that point to this installer's
expected source are removed; regular files and unrelated links are preserved.
Disabled repository plugins are also removed from OpenCode's `plugin` array.

Repositories are installed automatically when they use one of these layouts:

- `skills/<skill-name>/SKILL.md`
- `<repo>/SKILL.md`
- `understand-anything-plugin/skills/<skill-name>/SKILL.md`
- `.opencode/plugins/*.{js,mjs,cjs,ts}`

If a repository uses a different layout, add the smallest discovery rule to
`scripts/manage_tools.py`.

## Local References

Store local reference materials under `reference/<name>/` and add an entry to
`references` in `opencode/opencode.json`:

```json
{
  "references": {
    "esimd": {
      "path": "~/.config/opencode/reference/esimd",
      "description": "Intel ESIMD programming and kernel optimization reference"
    }
  }
}
```

Run `./install.sh` to create the `~/.config/opencode/reference` symlink. The
`~/` path works regardless of the username or where this repository was cloned,
without relying on relative paths through the `opencode.json` symlink. Existing
non-symlink files or directories at the installation destination are preserved.

## Notes

- `repo/` is ignored by git. Do not commit cloned third-party repositories.
- `install.sh` does not automatically `git pull` existing repos, so local edits
  are not overwritten.
- Keep secrets out of committed config when pushing this repository remotely.
