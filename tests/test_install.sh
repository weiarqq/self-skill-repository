#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TEMP_DIR"' EXIT

mkdir -p "$TEMP_DIR/project"
cp "$PROJECT_ROOT/install.sh" "$PROJECT_ROOT/repository.json" "$PROJECT_ROOT/tool.json" "$TEMP_DIR/project/"
cp -R "$PROJECT_ROOT/scripts" "$PROJECT_ROOT/opencode" "$TEMP_DIR/project/"
mkdir -p "$TEMP_DIR/home" "$TEMP_DIR/bin"
mkdir -p "$TEMP_DIR/project/reference/esimd"
touch "$TEMP_DIR/project/reference/esimd/gemm.cpp"

cat > "$TEMP_DIR/bin/git" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [ "$1" != "clone" ]; then
    exit 2
fi
dst="${!#}"
name="$(basename "$dst")"
mkdir -p "$dst/.git"
case "$name" in
    baoyu-skills)
        mkdir -p "$dst/skills/enabled" "$dst/skills/managed-disabled" "$dst/skills/external-disabled"
        touch "$dst/skills/enabled/SKILL.md" "$dst/skills/managed-disabled/SKILL.md" "$dst/skills/external-disabled/SKILL.md"
        ;;
    superpowers)
        mkdir -p "$dst/.opencode/plugins"
        touch "$dst/.opencode/plugins/superpowers.js"
        ;;
esac
EOF
chmod +x "$TEMP_DIR/bin/git"

cat > "$TEMP_DIR/project/repository.json" <<'EOF'
{
  "repositories": ["owner/baoyu-skills", "owner/superpowers"]
}
EOF
cat > "$TEMP_DIR/project/tool.json" <<'EOF'
{
  "skills": {
    "baoyu-skills/external-disabled": false,
    "baoyu-skills/managed-disabled": false
  },
  "plugins": {}
}
EOF

mkdir -p "$TEMP_DIR/home/.agents/skills" "$TEMP_DIR/existing-disabled"
ln -s "$TEMP_DIR/existing-disabled" "$TEMP_DIR/home/.agents/skills/external-disabled"
ln -s "$TEMP_DIR/project/repo/baoyu-skills/skills/managed-disabled" "$TEMP_DIR/home/.agents/skills/managed-disabled"

HOME="$TEMP_DIR/home" PATH="$TEMP_DIR/bin:$PATH" "$TEMP_DIR/project/install.sh"

test -L "$TEMP_DIR/home/.agents/skills/enabled"
test "$(readlink "$TEMP_DIR/home/.agents/skills/external-disabled")" = "$TEMP_DIR/existing-disabled"
test ! -L "$TEMP_DIR/home/.agents/skills/managed-disabled"
test -L "$TEMP_DIR/home/.config/opencode/plugins/superpowers"
test -L "$TEMP_DIR/home/.config/opencode/opencode.json"
test "$(readlink "$TEMP_DIR/home/.config/opencode/opencode.json")" = "$TEMP_DIR/project/opencode/opencode.json"
test "$(readlink "$TEMP_DIR/home/.config/opencode/reference")" = "$TEMP_DIR/project/reference"
test "$(readlink "$TEMP_DIR/home/.config/opencode/commands/add_sycl_kernel.md")" = "$TEMP_DIR/project/opencode/commands/add_sycl_kernel.md"
test "$(readlink "$TEMP_DIR/home/.config/opencode/commands/kernel-opt.md")" = "$TEMP_DIR/project/opencode/commands/kernel-opt.md"

HOME="$TEMP_DIR/home" python3 - "$TEMP_DIR/project/tool.json" "$TEMP_DIR/home/.config/opencode/opencode.json" "$TEMP_DIR/project" <<'PY'
import json
import sys
from pathlib import Path

tools = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
config = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
assert tools["skills"] == {
    "baoyu-skills/enabled": True,
    "baoyu-skills/external-disabled": False,
    "baoyu-skills/managed-disabled": False,
}
assert tools["plugins"] == {"superpowers/superpowers.js": True}
assert "./plugins/superpowers/.opencode/plugins/superpowers.js" in config["plugin"]
reference_path = Path(config["references"]["esimd"]["path"]).expanduser()
assert reference_path.resolve() == Path(sys.argv[3]) / "reference" / "esimd"
assert (reference_path / "gemm.cpp").is_file()
PY

rm "$TEMP_DIR/home/.config/opencode/reference"
mkdir "$TEMP_DIR/home/.config/opencode/reference"
printf 'custom reference\n' > "$TEMP_DIR/home/.config/opencode/reference/keep-me.txt"
rm "$TEMP_DIR/home/.config/opencode/opencode.json"
rm "$TEMP_DIR/home/.config/opencode/commands/kernel-opt.md"
printf 'custom command\n' > "$TEMP_DIR/home/.config/opencode/commands/kernel-opt.md"
cat > "$TEMP_DIR/home/.config/opencode/opencode.json" <<'EOF'
{"plugin":["keep-me"]}
EOF
python3 - "$TEMP_DIR/project/tool.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
tools = json.loads(path.read_text(encoding="utf-8"))
tools["plugins"]["superpowers/superpowers.js"] = False
path.write_text(json.dumps(tools), encoding="utf-8")
PY

HOME="$TEMP_DIR/home" PATH="$TEMP_DIR/bin:$PATH" "$TEMP_DIR/project/install.sh"

test ! -L "$TEMP_DIR/home/.config/opencode/opencode.json"
test ! -L "$TEMP_DIR/home/.config/opencode/reference"
test "$(< "$TEMP_DIR/home/.config/opencode/reference/keep-me.txt")" = 'custom reference'
test ! -L "$TEMP_DIR/home/.config/opencode/plugins/superpowers"
test "$(readlink "$TEMP_DIR/home/.config/opencode/commands/add_sycl_kernel.md")" = "$TEMP_DIR/project/opencode/commands/add_sycl_kernel.md"
test ! -L "$TEMP_DIR/home/.config/opencode/commands/kernel-opt.md"
test "$(< "$TEMP_DIR/home/.config/opencode/commands/kernel-opt.md")" = 'custom command'
python3 - "$TEMP_DIR/home/.config/opencode/opencode.json" "$TEMP_DIR/project/opencode/opencode.json" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert config == {"plugin": ["keep-me"]}
managed_config = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
assert "./plugins/superpowers/.opencode/plugins/superpowers.js" not in managed_config["plugin"]
PY
