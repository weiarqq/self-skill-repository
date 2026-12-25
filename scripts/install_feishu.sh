#!/usr/bin/env bash
# Invoked via ./install.sh --feishu (Linux/WSL).
set -euo pipefail
umask 077
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
config="${XDG_CONFIG_HOME:-$HOME/.config}/opencode"
prefix="${XDG_DATA_HOME:-$HOME/.local/share}/opencode/feishu-remote"
source_dir="$prefix/node_modules/opencode-feishu-remote"
link="$config/plugins/opencode-feishu-remote"

for cmd in node npm opencode; do
    command -v "$cmd" >/dev/null || { echo "请先安装 $cmd" >&2; exit 1; }
done
version="$(opencode --version)"
[[ $version =~ (^|[[:space:]])v?2\. ]] || { echo "需要 OpenCode V2，当前为 $version" >&2; exit 1; }

if [[ -L "$link" || -e "$link" ]]; then
    [[ -L "$link" && $(readlink "$link") == "$source_dir" ]] ||
        { echo "已有其他插件，已停止：$link" >&2; exit 1; }
fi
for file in "$config"/opencode.json{,c}; do
    if [[ -f "$file" ]] && grep -q 'opencode-feishu-remote' "$file"; then
        echo "已在 $file 声明飞书插件。请先移除重复声明再安装。" >&2
        exit 1
    fi
done

# Keep the JSX runtime beside the plugin, outside OpenCode's disposable cache.
mkdir -p "$prefix" "$config/plugins"
echo "安装飞书插件及终端界面依赖：$prefix"
npm install --prefix "$prefix" --ignore-scripts --no-audit --no-fund --save-exact \
    opencode-feishu-remote@1.3.6 @opentui/solid@0.9.13 @opentui/core@0.9.13 solid-js@1.9.16
node - "$source_dir" <<'NODE'
const fs = require("node:fs");
const dir = process.argv[2];
const pkg = require(dir + "/package.json");
for (const part of [".", "./tui"]) fs.accessSync(dir + "/" + pkg.exports[part]);
for (const name of ["@opentui/solid", "@opentui/core", "solid-js"])
  require.resolve(name, {paths: [dir]});
NODE

template="$root/opencode/opencode-feishu-remote-secrets.json"
secrets="$config/${template##*/}"
settings="$config/opencode-feishu-remote.json"
set -C
if [[ ! -e "$secrets" && ! -L "$secrets" ]]; then
    ln -sT "$template" "$secrets"
elif [[ ! -L "$secrets" || $(readlink "$secrets") != "$template" ]]; then
    echo "保留现有凭据文件：$secrets，未启用环境变量模板。迁移后请重新安装。" >&2
fi
if [[ ! -e "$settings" && ! -L "$settings" ]]; then
    cat >"$settings" <<'JSON'
{
  "mirror": {
    "sessions": "focus",
    "localUserMessages": false,
    "reasoning": false,
    "tools": "name"
  },
  "chat": { "dmOnly": true }
}
JSON
fi
if [[ ! -L "$link" ]]; then
    ln -sT "$source_dir" "$link"
fi
echo "已安装。请在启动 OpenCode 的环境中导出 FEISHU_APP_ID、FEISHU_APP_SECRET、FEISHU_RECEIVER_ID。"
echo "不要编辑凭据软链接，它指向仓库中的公共模板。"
echo "随后执行 opencode service restart，打开 opencode，在飞书私聊发送 /help。"
