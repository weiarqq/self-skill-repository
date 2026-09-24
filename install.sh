#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR"
REPO_DIR="$REPO_ROOT/repo"
AGENT_SKILLS_DIR="$HOME/.agents/skills"
OPENCODE_CONFIG_DIR="$HOME/.config/opencode"
OPENCODE_PLUGINS_DIR="$HOME/.config/opencode/plugins"

# Add GitHub repositories here as owner/project. The installer clones them into
# ./repo/<project> and installs recognized skills/plugins via symlinks.
GITHUB_REPOS=(
    "JimLiu/baoyu-skills"
    "mit-han-lab/KernelWiki"
    "mit-han-lab/ncu-report-skill"
#    "Egonex-AI/Understand-Anything"
    "weiarqq/vtune-report-skill"
)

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

    mkdir -p "$(dirname "$dst")"
    ln -sfn "$src" "$dst"
    echo "Linked: $dst -> $src"
}

link_children() {
    local src_dir="$1"
    local dst_dir="$2"

    if [ ! -d "$src_dir" ]; then
        return 0
    fi

    mkdir -p "$dst_dir"

    for item in "$src_dir"/*; do
        [ -e "$item" ] || continue
        link_path "$item" "$dst_dir/$(basename "$item")"
    done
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

    git clone "https://github.com/$github_repo.git" "$dst"
}

install_repo() {
    local github_repo="$1"
    local name
    local dir

    name="$(repo_name "$github_repo")"
    dir="$REPO_DIR/$name"

    if [ ! -d "$dir" ]; then
        echo "Repository directory not found, skipped install: $dir" >&2
        return 0
    fi

    if [ -d "$dir/.opencode/plugins" ]; then
        link_path "$dir" "$OPENCODE_PLUGINS_DIR/$name"
        return 0
    fi

    if [ -f "$dir/SKILL.md" ]; then
        link_path "$dir" "$AGENT_SKILLS_DIR/$name"
    fi

    link_children "$dir/skills" "$AGENT_SKILLS_DIR"
    link_children "$dir/understand-anything-plugin/skills" "$AGENT_SKILLS_DIR"
}

mkdir -p "$REPO_DIR" "$AGENT_SKILLS_DIR" "$OPENCODE_CONFIG_DIR" "$OPENCODE_PLUGINS_DIR"

link_path "$REPO_ROOT/opencode/opencode.json" "$OPENCODE_CONFIG_DIR/opencode.json"
link_path "$REPO_ROOT/opencode/commands" "$HOME/.opencode/commands"
link_children "$REPO_ROOT/skills" "$AGENT_SKILLS_DIR"

for github_repo in "${GITHUB_REPOS[@]}"; do
    clone_repo "$github_repo"
done

for github_repo in "${GITHUB_REPOS[@]}"; do
    install_repo "$github_repo"
done
