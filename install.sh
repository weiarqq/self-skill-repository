#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR"
if [[ ${1:-} == --feishu ]]; then
    exec bash "$REPO_ROOT/scripts/install_feishu.sh"
fi
REPO_DIR="$REPO_ROOT/repo"
AGENT_SKILLS_DIR="$HOME/.agents/skills"
OPENCODE_CONFIG_DIR="$HOME/.config/opencode"
OPENCODE_PLUGINS_DIR="$HOME/.config/opencode/plugins"
OPENCODE_COMMANDS_DIR="$HOME/.config/opencode/commands"


# repository.json defines clone sources; tool.json controls discovered installs.

link_path() {
    local src="$1"
    local dst="$2"

    if [ ! -e "$src" ]; then
        echo "Missing source, skipped: $src" >&2
        return 0
    fi

    if [ -e "$dst" ] && [ ! -L "$dst" ]; then
        echo "Existing non-symlink, skipped: $dst" >&2
        return 0
    fi
   
    echo "Linked: $dst -> $src"
    ln -sfn "$src" "$dst"
}

unlink_path() {
    local src="$1"
    local dst="$2"
    local target

    if [ ! -L "$dst" ]; then
        return 0
    fi

    target="$(readlink "$dst")"
    if [ "$target" != "$src" ]; then
        echo "Unmanaged symlink, skipped: $dst -> $target" >&2
        return 0
    fi

    rm "$dst"
    echo "Unlinked: $dst"
}

repo_name() {
    local repo="$1"
    basename "$repo"
}

clone_repo() {
    local github_repo="$1"
    local name
    local dst

    name="$(repo_name "$github_repo")"
    dst="$REPO_DIR/$name"

    if [ -d "$dst/.git" ]; then
        echo "Repository exists, skipped clone: $dst"
        return 0
    fi

    if [ -e "$dst" ]; then
        echo "Existing non-git path, skipped clone: $dst" >&2
        return 0
    fi

    git clone --depth 1 "https://github.com/$github_repo.git" "$dst"
}

mkdir -p "$REPO_DIR" "$AGENT_SKILLS_DIR" "$OPENCODE_CONFIG_DIR" "$OPENCODE_PLUGINS_DIR" "$OPENCODE_COMMANDS_DIR"

repositories="$(python3 "$REPO_ROOT/scripts/manage_tools.py" repositories)"
while IFS= read -r github_repo; do
    [ -n "$github_repo" ] || continue
    clone_repo "$github_repo"
done <<< "$repositories"

python3 "$REPO_ROOT/scripts/manage_tools.py" sync

link_path "$REPO_ROOT/opencode/opencode.json" "$OPENCODE_CONFIG_DIR/opencode.json"
link_path "$REPO_ROOT/reference" "$OPENCODE_CONFIG_DIR/reference"
link_path "$REPO_ROOT/opencode/AGENTS.md" "$OPENCODE_CONFIG_DIR/AGENTS.md"

for command in "$REPO_ROOT"/opencode/commands/*.md; do
    [ -f "$command" ] || continue
    link_path "$command" "$OPENCODE_COMMANDS_DIR/$(basename "$command")"
done

disabled_skills="$(python3 "$REPO_ROOT/scripts/manage_tools.py" disabled-skills)"
while IFS=$'\t' read -r source destination; do
    [ -n "$source" ] || continue
    unlink_path "$REPO_ROOT/$source" "$AGENT_SKILLS_DIR/$destination"
done <<< "$disabled_skills"

skills="$(python3 "$REPO_ROOT/scripts/manage_tools.py" enabled-skills)"
while IFS=$'\t' read -r source destination; do
    [ -n "$source" ] || continue
    link_path "$REPO_ROOT/$source" "$AGENT_SKILLS_DIR/$destination"
done <<< "$skills"

disabled_plugin_repositories="$(python3 "$REPO_ROOT/scripts/manage_tools.py" disabled-plugin-repositories)"
while IFS= read -r name; do
    [ -n "$name" ] || continue
    unlink_path "$REPO_DIR/$name" "$OPENCODE_PLUGINS_DIR/$name"
done <<< "$disabled_plugin_repositories"

plugin_repositories="$(python3 "$REPO_ROOT/scripts/manage_tools.py" enabled-plugin-repositories)"
while IFS= read -r name; do
    [ -n "$name" ] || continue
    link_path "$REPO_DIR/$name" "$OPENCODE_PLUGINS_DIR/$name"
done <<< "$plugin_repositories"
