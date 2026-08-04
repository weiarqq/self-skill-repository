# self-skill-repository

Personal OpenCode skill/plugin installer.

This repository keeps only installation metadata and OpenCode config under git.
Third-party skill/plugin repositories are cloned into `repo/` locally and are not
committed.

## Layout

```text
self-skill-repository/
  install.sh              # Clone missing repos and install symlinks
  opencode/opencode.json  # Global OpenCode config, installed by symlink
  skills/                 # Personal skills committed with this repository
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

- Clone missing GitHub repositories listed in `GITHUB_REPOS` into `repo/`.
- Link `opencode/opencode.json` to `~/.config/opencode/opencode.json`.
- Link local `skills/<skill-name>/` directories to `~/.agents/skills`.
- Link third-party skills to `~/.agents/skills`.
- Link OpenCode plugins to `~/.config/opencode/plugins`.

Restart OpenCode after running the installer because config and plugins are
loaded at startup.

## Add A Skill Or Plugin Repository

For personal skills maintained in this repository, add them under:

```text
skills/<skill-name>/SKILL.md
```

Then run `./install.sh`.

For third-party GitHub skill/plugin repositories, edit `install.sh` and add one
GitHub `owner/project` entry:

```bash
GITHUB_REPOS=(
    "owner/project-name"
)
```

Then run:

```bash
./install.sh
```

Most repositories are installed automatically when they use one of these
layouts:

- `skills/<skill-name>/SKILL.md`
- `<repo>/SKILL.md`
- `understand-anything-plugin/skills/<skill-name>/SKILL.md`
- `.opencode/plugins/`

If a repository uses a different layout, add a small install rule in
`install_repo()`.

## Notes

- `repo/` is ignored by git. Do not commit cloned third-party repositories.
- `install.sh` does not automatically `git pull` existing repos, so local edits
  are not overwritten.
- Keep secrets out of committed config when pushing this repository remotely.
