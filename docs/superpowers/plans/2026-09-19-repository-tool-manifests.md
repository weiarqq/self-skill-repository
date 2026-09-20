# Repository And Tool Manifests Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the repository array in `install.sh` with `repository.json` and automatically maintain a boolean `tool.json` manifest that controls installed skills and loaded repository plugins.

**Architecture:** A standard-library Python CLI owns manifest validation, repository discovery, deterministic JSON updates, and queries consumed by the shell installer. `install.sh` remains the entry point: it clones configured repositories, invokes synchronization, and links only enabled tools while preserving its existing non-symlink and no-pull safeguards.

**Tech Stack:** Bash 3.2-compatible shell, Python 3 standard library, JSON, `unittest`, filesystem symlinks

---

## File Structure

- Create `repository.json`: tracked source of truth for GitHub `owner/project` repositories.
- Create `tool.json`: tracked generated state for skill and plugin booleans.
- Create `scripts/manage_tools.py`: validate manifests, discover tools, synchronize JSON, and expose installer queries.
- Create `tests/test_manage_tools.py`: isolated unit tests using temporary repositories and configs.
- Modify `install.sh`: remove `GITHUB_REPOS`, call the Python CLI, and link only enabled tools.
- Modify `README.md`: document the new manifests and workflow.
- Modify `AGENTS.md`: update repository instructions, recognized layouts, and verification commands.

### Task 1: Repository Manifest Validation

**Files:**
- Create: `repository.json`
- Create: `tool.json`
- Create: `scripts/manage_tools.py`
- Create: `tests/test_manage_tools.py`

- [ ] **Step 1: Write failing repository validation tests**

Create `tests/test_manage_tools.py` with imports, a JSON helper, and tests for valid repositories, malformed names, duplicate entries, and duplicate local clone names:

```python
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "manage_tools.py"
SPEC = importlib.util.spec_from_file_location("manage_tools", SCRIPT)
manage_tools = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(manage_tools)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class RepositoryManifestTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)

    def tearDown(self):
        self.tempdir.cleanup()

    def test_loads_repositories_in_manifest_order(self):
        path = self.root / "repository.json"
        write_json(path, {"repositories": ["owner/first", "other/second"]})

        repositories = manage_tools.load_repositories(path)

        self.assertEqual(repositories, ["owner/first", "other/second"])

    def test_rejects_invalid_repository_name(self):
        path = self.root / "repository.json"
        write_json(path, {"repositories": ["missing-owner"]})

        with self.assertRaisesRegex(manage_tools.ManifestError, "owner/project"):
            manage_tools.load_repositories(path)

    def test_rejects_duplicate_repository(self):
        path = self.root / "repository.json"
        write_json(path, {"repositories": ["owner/tool", "owner/tool"]})

        with self.assertRaisesRegex(manage_tools.ManifestError, "duplicate repository"):
            manage_tools.load_repositories(path)

    def test_rejects_duplicate_clone_directory(self):
        path = self.root / "repository.json"
        write_json(path, {"repositories": ["one/tool", "two/tool"]})

        with self.assertRaisesRegex(manage_tools.ManifestError, "clone directory"):
            manage_tools.load_repositories(path)
```

- [ ] **Step 2: Run the tests and verify they fail**

Run: `python3 -m unittest tests.test_manage_tools.RepositoryManifestTests -v`

Expected: `FileNotFoundError` while importing the missing `scripts/manage_tools.py`.

- [ ] **Step 3: Add initial manifests**

Create `repository.json`:

```json
{
  "repositories": [
    "JimLiu/baoyu-skills",
    "mit-han-lab/KernelWiki",
    "mit-han-lab/ncu-report-skill",
    "obra/superpowers",
    "Egonex-AI/Understand-Anything",
    "weiarqq/self-skill-repository"
  ]
}
```

Create `tool.json` as the valid initial state; it will be populated after repositories are available:

```json
{
  "skills": {},
  "plugins": {}
}
```

- [ ] **Step 4: Implement repository validation**

Create `scripts/manage_tools.py` with strict top-level shape validation and collision detection:

```python
#!/usr/bin/env python3
import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path


REPOSITORY_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
PLUGIN_SUFFIXES = {".js", ".mjs", ".cjs", ".ts"}
MANAGED_PLUGIN_PATTERN = re.compile(
    r"^\./plugins/[^/]+/\.opencode/plugins/[^/]+$"
)


class ManifestError(ValueError):
    pass


def read_json(path):
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as error:
        raise ManifestError(f"missing manifest: {path}") from error
    except json.JSONDecodeError as error:
        raise ManifestError(f"invalid JSON in {path}: {error}") from error


def require_exact_keys(value, keys, path):
    if not isinstance(value, dict) or set(value) != set(keys):
        expected = ", ".join(sorted(keys))
        raise ManifestError(f"{path} must contain exactly: {expected}")


def load_repositories(path):
    data = read_json(path)
    require_exact_keys(data, {"repositories"}, path)
    repositories = data["repositories"]
    if not isinstance(repositories, list):
        raise ManifestError(f"{path}: repositories must be an array")

    seen_repositories = set()
    seen_names = set()
    for repository in repositories:
        if not isinstance(repository, str) or not REPOSITORY_PATTERN.fullmatch(repository):
            raise ManifestError(f"{path}: repository must use owner/project: {repository!r}")
        if repository in seen_repositories:
            raise ManifestError(f"{path}: duplicate repository: {repository}")
        name = repository.rsplit("/", 1)[1]
        if name in seen_names:
            raise ManifestError(f"{path}: duplicate clone directory: {name}")
        seen_repositories.add(repository)
        seen_names.add(name)
    return repositories
```

- [ ] **Step 5: Run repository validation tests**

Run: `python3 -m unittest tests.test_manage_tools.RepositoryManifestTests -v`

Expected: four tests pass.

- [ ] **Step 6: Commit repository manifest foundation**

```bash
git add repository.json tool.json scripts/manage_tools.py tests/test_manage_tools.py
git commit -m "feat: add repository manifest validation"
```

### Task 2: Tool Discovery And State Preservation

**Files:**
- Modify: `scripts/manage_tools.py`
- Modify: `tests/test_manage_tools.py`

- [ ] **Step 1: Add failing discovery and synchronization tests**

Append tests that create every recognized layout, preserve an existing `false`, default new tools to `true`, and remove stale entries:

```python
class ToolSynchronizationTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.repo_dir = self.root / "repo"
        self.config_path = self.root / "opencode" / "opencode.json"
        self.tool_path = self.root / "tool.json"
        write_json(self.root / "repository.json", {
            "repositories": ["owner/collection", "owner/single"]
        })
        write_json(self.tool_path, {
            "skills": {
                "collection/disabled": False,
                "removed/old": False
            },
            "plugins": {
                "collection/plugin.js": False,
                "removed/old.js": True
            }
        })
        write_json(self.config_path, {"plugin": ["opencode-tavily"]})

        (self.repo_dir / "collection" / "skills" / "disabled").mkdir(parents=True)
        (self.repo_dir / "collection" / "skills" / "disabled" / "SKILL.md").touch()
        (self.repo_dir / "collection" / "skills" / "enabled").mkdir()
        (self.repo_dir / "collection" / "skills" / "enabled" / "SKILL.md").touch()
        nested = self.repo_dir / "collection" / "understand-anything-plugin" / "skills" / "nested"
        nested.mkdir(parents=True)
        (nested / "SKILL.md").touch()
        plugins = self.repo_dir / "collection" / ".opencode" / "plugins"
        plugins.mkdir(parents=True)
        (plugins / "plugin.js").touch()
        (plugins / "legacy.cjs").touch()
        (plugins / "module.mjs").touch()
        (plugins / "second.ts").touch()
        (plugins / "README.md").touch()
        (self.repo_dir / "single").mkdir(parents=True)
        (self.repo_dir / "single" / "SKILL.md").touch()

    def tearDown(self):
        self.tempdir.cleanup()

    def test_sync_preserves_values_adds_tools_and_removes_stale_tools(self):
        repositories = manage_tools.load_repositories(self.root / "repository.json")

        state = manage_tools.synchronize(
            self.root, repositories, write_files=True
        )

        self.assertEqual(state["skills"], {
            "collection/disabled": False,
            "collection/enabled": True,
            "collection/nested": True,
            "single/single": True,
        })
        self.assertEqual(state["plugins"], {
            "collection/legacy.cjs": True,
            "collection/module.mjs": True,
            "collection/plugin.js": False,
            "collection/second.ts": True,
        })
        self.assertEqual(read_json_for_test(self.tool_path), state)

    def test_missing_clone_fails_without_rewriting_tool_manifest(self):
        original = self.tool_path.read_text(encoding="utf-8")
        repositories = ["owner/collection", "owner/missing"]

        with self.assertRaisesRegex(manage_tools.ManifestError, "missing clone"):
            manage_tools.synchronize(self.root, repositories, write_files=True)

        self.assertEqual(self.tool_path.read_text(encoding="utf-8"), original)
```

Also add this test-only helper near `write_json`:

```python
def read_json_for_test(path):
    return json.loads(path.read_text(encoding="utf-8"))
```

- [ ] **Step 2: Run the synchronization test and verify it fails**

Run: `python3 -m unittest tests.test_manage_tools.ToolSynchronizationTests -v`

Expected: FAIL because `synchronize` does not exist.

- [ ] **Step 3: Implement tool validation and discovery**

Add focused helpers to `scripts/manage_tools.py`:

```python
def load_tool_state(path):
    data = read_json(path)
    require_exact_keys(data, {"skills", "plugins"}, path)
    for section in ("skills", "plugins"):
        values = data[section]
        if not isinstance(values, dict):
            raise ManifestError(f"{path}: {section} must be an object")
        for key, enabled in values.items():
            if not isinstance(key, str) or not key or type(enabled) is not bool:
                raise ManifestError(
                    f"{path}: {section}.{key!r} must be a boolean"
                )
    return data


def add_discovered(target, key, path):
    if key in target:
        raise ManifestError(f"duplicate discovered tool {key}: {path}")
    target[key] = path


def discover_tools(root, repositories):
    skills = {}
    plugins = {}
    destinations = {}
    for repository in repositories:
        name = repository.rsplit("/", 1)[1]
        directory = root / "repo" / name
        if not directory.is_dir():
            raise ManifestError(f"missing clone for {repository}: {directory}")

        candidates = []
        if (directory / "SKILL.md").is_file():
            candidates.append((name, directory))
        for base in (
            directory / "skills",
            directory / "understand-anything-plugin" / "skills",
        ):
            if base.is_dir():
                candidates.extend(
                    (child.name, child)
                    for child in sorted(base.iterdir())
                    if child.is_dir() and (child / "SKILL.md").is_file()
                )
        for tool_name, source in candidates:
            key = f"{name}/{tool_name}"
            add_discovered(skills, key, source)
            previous = destinations.setdefault(tool_name, key)
            if previous != key:
                raise ManifestError(
                    f"skills {previous} and {key} share install name {tool_name}"
                )

        plugin_dir = directory / ".opencode" / "plugins"
        if plugin_dir.is_dir():
            for entry in sorted(plugin_dir.iterdir()):
                if entry.is_file() and entry.suffix in PLUGIN_SUFFIXES:
                    add_discovered(plugins, f"{name}/{entry.name}", entry)
    return {"skills": skills, "plugins": plugins}


def merge_tool_state(existing, discovered):
    return {
        section: {
            key: existing[section].get(key, True)
            for key in sorted(discovered[section])
        }
        for section in ("skills", "plugins")
    }


def atomic_write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=str(path.parent), text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=False)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
```

- [ ] **Step 4: Add the synchronization entry point without config mutation yet**

Add this temporary implementation; Task 3 extends it before release:

```python
def synchronize(root, repositories, write_files):
    tool_path = root / "tool.json"
    existing = load_tool_state(tool_path)
    discovered = discover_tools(root, repositories)
    state = merge_tool_state(existing, discovered)
    if write_files:
        atomic_write_json(tool_path, state)
    return state
```

- [ ] **Step 5: Run all current unit tests**

Run: `python3 -m unittest tests.test_manage_tools -v`

Expected: six tests pass.

- [ ] **Step 6: Commit discovery and state synchronization**

```bash
git add scripts/manage_tools.py tests/test_manage_tools.py
git commit -m "feat: discover skills and plugins"
```

### Task 3: OpenCode Plugin Configuration Synchronization

**Files:**
- Modify: `scripts/manage_tools.py`
- Modify: `tests/test_manage_tools.py`

- [ ] **Step 1: Add failing plugin configuration tests**

Add these methods to `ToolSynchronizationTests`:

```python
    def test_sync_replaces_managed_plugins_and_preserves_unmanaged_plugins(self):
        write_json(self.config_path, {
            "$schema": "https://opencode.ai/config.json",
            "plugin": [
                "opencode-tavily",
                "./plugins/removed/.opencode/plugins/old.js",
                "./custom/plugin.js"
            ],
            "provider": {"local": {"npm": "example"}}
        })
        repositories = manage_tools.load_repositories(self.root / "repository.json")

        manage_tools.synchronize(self.root, repositories, write_files=True)

        config = read_json_for_test(self.config_path)
        self.assertEqual(config["plugin"], [
            "opencode-tavily",
            "./custom/plugin.js",
            "./plugins/collection/.opencode/plugins/legacy.cjs",
            "./plugins/collection/.opencode/plugins/module.mjs",
            "./plugins/collection/.opencode/plugins/second.ts",
        ])
        self.assertEqual(config["provider"], {"local": {"npm": "example"}})

    def test_invalid_config_does_not_rewrite_tool_manifest(self):
        self.config_path.write_text("not json", encoding="utf-8")
        original = self.tool_path.read_text(encoding="utf-8")
        repositories = manage_tools.load_repositories(self.root / "repository.json")

        with self.assertRaisesRegex(manage_tools.ManifestError, "invalid JSON"):
            manage_tools.synchronize(self.root, repositories, write_files=True)

        self.assertEqual(self.tool_path.read_text(encoding="utf-8"), original)
```

- [ ] **Step 2: Run the plugin tests and verify they fail**

Run: `python3 -m unittest tests.test_manage_tools.ToolSynchronizationTests.test_sync_replaces_managed_plugins_and_preserves_unmanaged_plugins tests.test_manage_tools.ToolSynchronizationTests.test_invalid_config_does_not_rewrite_tool_manifest -v`

Expected: first test fails because `plugin` is unchanged; second fails because no config parse error is raised.

- [ ] **Step 3: Implement plugin configuration calculation**

Add to `scripts/manage_tools.py`:

```python
def build_opencode_config(path, state):
    config = read_json(path)
    if not isinstance(config, dict):
        raise ManifestError(f"{path}: OpenCode config must be an object")
    plugin_entries = config.get("plugin", [])
    if not isinstance(plugin_entries, list) or not all(
        isinstance(entry, str) for entry in plugin_entries
    ):
        raise ManifestError(f"{path}: plugin must be an array of strings")

    unmanaged = [
        entry for entry in plugin_entries
        if not MANAGED_PLUGIN_PATTERN.fullmatch(entry)
    ]
    managed = [
        f"./plugins/{key.split('/', 1)[0]}/.opencode/plugins/{key.split('/', 1)[1]}"
        for key, enabled in state["plugins"].items()
        if enabled
    ]
    result = dict(config)
    result["plugin"] = unmanaged + managed
    return result
```

- [ ] **Step 4: Extend synchronization to validate both outputs before writing**

Replace `synchronize` with:

```python
def synchronize(root, repositories, write_files):
    tool_path = root / "tool.json"
    config_path = root / "opencode" / "opencode.json"
    existing = load_tool_state(tool_path)
    discovered = discover_tools(root, repositories)
    state = merge_tool_state(existing, discovered)
    config = build_opencode_config(config_path, state)
    if write_files:
        atomic_write_json(tool_path, state)
        atomic_write_json(config_path, config)
    return state
```

- [ ] **Step 5: Run all unit tests**

Run: `python3 -m unittest tests.test_manage_tools -v`

Expected: eight tests pass.

- [ ] **Step 6: Commit plugin configuration synchronization**

```bash
git add scripts/manage_tools.py tests/test_manage_tools.py
git commit -m "feat: synchronize enabled plugins"
```

### Task 4: Installer Query CLI

**Files:**
- Modify: `scripts/manage_tools.py`
- Modify: `tests/test_manage_tools.py`

- [ ] **Step 1: Add failing CLI output tests**

Add subprocess support and tests for repository, skill, and plugin-repository output:

```python
import subprocess


class CommandLineTests(ToolSynchronizationTests):
    def run_cli(self, *arguments):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(self.root), *arguments],
            check=False,
            text=True,
            capture_output=True,
        )

    def test_repositories_prints_one_repository_per_line(self):
        result = self.run_cli("repositories")

        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "owner/collection\nowner/single\n")

    def test_enabled_queries_report_install_inputs(self):
        repositories = manage_tools.load_repositories(self.root / "repository.json")
        manage_tools.synchronize(self.root, repositories, write_files=True)

        skills = self.run_cli("enabled-skills")
        plugins = self.run_cli("enabled-plugin-repositories")

        self.assertEqual(skills.returncode, 0)
        self.assertEqual(skills.stdout.splitlines(), [
            "repo/collection/skills/enabled\tenabled",
            "repo/collection/understand-anything-plugin/skills/nested\tnested",
            "repo/single\tsingle",
        ])
        self.assertEqual(plugins.stdout, "collection\n")
```

Add `import sys` with the existing imports.

- [ ] **Step 2: Run CLI tests and verify they fail**

Run: `python3 -m unittest tests.test_manage_tools.CommandLineTests -v`

Expected: FAIL because the script has no CLI parser or output.

- [ ] **Step 3: Implement installer query helpers and CLI**

Append to `scripts/manage_tools.py`:

```python
def enabled_skills(root, repositories, state):
    discovered = discover_tools(root, repositories)
    for key in sorted(discovered["skills"]):
        if state["skills"][key]:
            source = discovered["skills"][key].relative_to(root)
            yield source.as_posix(), key.split("/", 1)[1]


def enabled_plugin_repositories(state):
    return sorted({
        key.split("/", 1)[0]
        for key, enabled in state["plugins"].items()
        if enabled
    })


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("command", choices=(
        "repositories", "sync", "enabled-skills",
        "enabled-plugin-repositories",
    ))
    arguments = parser.parse_args(argv)
    root = arguments.root.resolve()
    repositories = load_repositories(root / "repository.json")

    if arguments.command == "repositories":
        for repository in repositories:
            print(repository)
        return 0
    if arguments.command == "sync":
        synchronize(root, repositories, write_files=True)
        return 0

    state = load_tool_state(root / "tool.json")
    discovered = discover_tools(root, repositories)
    expected = merge_tool_state(state, discovered)
    if state != expected:
        raise ManifestError("tool.json is out of date; run sync first")
    if arguments.command == "enabled-skills":
        for source, destination in enabled_skills(root, repositories, state):
            print(f"{source}\t{destination}")
    else:
        for name in enabled_plugin_repositories(state):
            print(name)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ManifestError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
```

- [ ] **Step 4: Run all Python tests**

Run: `python3 -m unittest tests.test_manage_tools -v`

Expected: all tests pass.

- [ ] **Step 5: Commit the installer query interface**

```bash
git add scripts/manage_tools.py tests/test_manage_tools.py
git commit -m "feat: expose tool manifest queries"
```

### Task 5: Integrate Manifests Into `install.sh`

**Files:**
- Modify: `install.sh`
- Create: `tests/test_install.sh`

- [ ] **Step 1: Write a failing installer integration test**

Create `tests/test_install.sh` using a temporary copy and fake `git` command so it performs no network access:

```bash
#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TEMP_DIR"' EXIT

cp -R "$PROJECT_ROOT/." "$TEMP_DIR/project"
mkdir -p "$TEMP_DIR/home" "$TEMP_DIR/bin"

cat > "$TEMP_DIR/bin/git" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [ "$1" != "clone" ]; then
    exit 2
fi
dst="$3"
name="$(basename "$dst")"
mkdir -p "$dst/.git"
case "$name" in
    baoyu-skills)
        mkdir -p "$dst/skills/enabled" "$dst/skills/disabled"
        touch "$dst/skills/enabled/SKILL.md" "$dst/skills/disabled/SKILL.md"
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
  "skills": {"baoyu-skills/disabled": false},
  "plugins": {}
}
EOF

mkdir -p "$TEMP_DIR/home/.agents/skills" "$TEMP_DIR/existing-disabled"
ln -s "$TEMP_DIR/existing-disabled" "$TEMP_DIR/home/.agents/skills/disabled"

HOME="$TEMP_DIR/home" PATH="$TEMP_DIR/bin:$PATH" "$TEMP_DIR/project/install.sh"

test -L "$TEMP_DIR/home/.agents/skills/enabled"
test "$(readlink "$TEMP_DIR/home/.agents/skills/disabled")" = "$TEMP_DIR/existing-disabled"
test -L "$TEMP_DIR/home/.config/opencode/plugins/superpowers"
test -L "$TEMP_DIR/home/.config/opencode/opencode.json"

python3 - "$TEMP_DIR/project/tool.json" "$TEMP_DIR/project/opencode/opencode.json" <<'PY'
import json
import sys
from pathlib import Path

tools = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
config = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
assert tools["skills"] == {
    "baoyu-skills/disabled": False,
    "baoyu-skills/enabled": True,
}
assert tools["plugins"] == {"superpowers/superpowers.js": True}
assert "./plugins/superpowers/.opencode/plugins/superpowers.js" in config["plugin"]
PY
```

- [ ] **Step 2: Run the installer test and verify it fails**

Run: `bash tests/test_install.sh`

Expected: FAIL because `install.sh` still clones its hard-coded repositories instead of the two fixture repositories.

- [ ] **Step 3: Replace hard-coded discovery and installation in `install.sh`**

Remove `GITHUB_REPOS`, `link_children`, and `install_repo`. Keep `link_path`, `repo_name`, and `clone_repo`. Replace the bottom-level flow with:

```bash
mkdir -p "$REPO_DIR" "$AGENT_SKILLS_DIR" "$OPENCODE_CONFIG_DIR" "$OPENCODE_PLUGINS_DIR"

repositories="$(python3 "$REPO_ROOT/scripts/manage_tools.py" repositories)"
while IFS= read -r github_repo; do
    [ -n "$github_repo" ] || continue
    clone_repo "$github_repo"
done <<< "$repositories"

python3 "$REPO_ROOT/scripts/manage_tools.py" sync

link_path "$REPO_ROOT/opencode/opencode.json" "$OPENCODE_CONFIG_DIR/opencode.json"

skills="$(python3 "$REPO_ROOT/scripts/manage_tools.py" enabled-skills)"
while IFS=$'\t' read -r source destination; do
    [ -n "$source" ] || continue
    link_path "$REPO_ROOT/$source" "$AGENT_SKILLS_DIR/$destination"
done <<< "$skills"

plugin_repositories="$(python3 "$REPO_ROOT/scripts/manage_tools.py" enabled-plugin-repositories)"
while IFS= read -r name; do
    [ -n "$name" ] || continue
    link_path "$REPO_DIR/$name" "$OPENCODE_PLUGINS_DIR/$name"
done <<< "$plugin_repositories"
```

Also replace the old `GITHUB_REPOS` comment with:

```bash
# repository.json defines clone sources; tool.json controls discovered installs.
```

- [ ] **Step 4: Run shell syntax and integration tests**

Run: `bash -n ./install.sh && bash tests/test_install.sh`

Expected: both commands exit zero.

- [ ] **Step 5: Re-run Python tests**

Run: `python3 -m unittest tests.test_manage_tools -v`

Expected: all tests pass.

- [ ] **Step 6: Commit installer integration**

```bash
git add install.sh tests/test_install.sh
git commit -m "feat: install tools from manifests"
```

### Task 6: Document The Manifest Workflow

**Files:**
- Modify: `README.md`
- Modify: `AGENTS.md`

- [ ] **Step 1: Update README layout and behavior**

Replace the layout block and repository instructions so they show:

```text
self-skill-repository/
  repository.json         # GitHub repository source of truth
  tool.json               # Generated skill/plugin enablement state
  install.sh              # Clone, synchronize, and install entry point
  scripts/manage_tools.py # Manifest synchronization implementation
  opencode/opencode.json  # Global OpenCode config, installed by symlink
  repo/                   # Local clones, ignored by git
```

Document these exact operational rules:

```markdown
- Add or remove GitHub `owner/project` values in `repository.json`.
- Run `./install.sh` to clone missing repositories and synchronize `tool.json`.
- New skills and plugins are added to `tool.json` as `true`.
- Existing booleans are preserved; stale entries are removed.
- Set a tool to `false` and run `./install.sh` to unlink it. Only links pointing
  to the expected managed source are removed; regular files and unrelated
  links remain untouched. Disabled repository plugins are also removed from
  OpenCode's `plugin` array.
- Existing clones are never pulled automatically.
```

- [ ] **Step 2: Update agent instructions**

Change `AGENTS.md` so that:

- `repository.json`, not `install.sh`, is the repository source of truth.
- `tool.json` is generated but tracked, and manual boolean edits are allowed.
- New discovery layouts belong in `scripts/manage_tools.py`.
- Verification includes `python3 -m unittest tests.test_manage_tools -v` and `bash tests/test_install.sh` before the existing real installer checks.
- OpenCode must be restarted after manifest, plugin, skill, or config changes.

- [ ] **Step 3: Check documentation for obsolete instructions**

Run: `rg "GITHUB_REPOS|add.*install\.sh|source of truth" README.md AGENTS.md`

Expected: no instruction says to add repositories to `GITHUB_REPOS`; source-of-truth references point to `repository.json` while `install.sh` remains the installation entry point.

- [ ] **Step 4: Commit documentation**

```bash
git add README.md AGENTS.md
git commit -m "docs: explain repository and tool manifests"
```

### Task 7: Populate Real Tool State And Verify End To End

**Files:**
- Modify: `tool.json`
- Modify: `opencode/opencode.json`

- [ ] **Step 1: Run all isolated tests before touching real install destinations**

Run:

```bash
python3 -m unittest tests.test_manage_tools -v
bash -n ./install.sh
bash tests/test_install.sh
```

Expected: every unit test passes, shell syntax is valid, and the isolated installer test exits zero.

- [ ] **Step 2: Run the real installer**

Run: `./install.sh`

Expected: configured repositories clone if absent, `tool.json` lists every discovered skill/plugin, enabled tools are linked, and no existing clone is pulled.

- [ ] **Step 3: Validate installed JSON and links**

Run:

```bash
node -e "JSON.parse(require('fs').readFileSync(process.env.HOME + '/.config/opencode/opencode.json', 'utf8'))"
readlink "$HOME/.config/opencode/opencode.json"
readlink "$HOME/.config/opencode/plugins/superpowers"
```

Expected: Node exits zero; the config link resolves to this checkout's `opencode/opencode.json`; the plugin link resolves to `repo/superpowers` when its plugin is enabled.

- [ ] **Step 4: Inspect generated changes without overwriting unrelated user edits**

Run: `git status --short && git diff -- tool.json opencode/opencode.json`

Expected: `tool.json` contains sorted discovered entries and `opencode.json` changes only in the managed `plugin` array. Preserve the user's pre-existing provider changes.

- [ ] **Step 5: Commit generated manifests and config update**

```bash
git add tool.json opencode/opencode.json
git commit -m "chore: synchronize installed tools"
```

- [ ] **Step 6: Run final verification**

Run:

```bash
python3 -m unittest tests.test_manage_tools -v
bash -n ./install.sh
bash tests/test_install.sh
./install.sh
node -e "JSON.parse(require('fs').readFileSync(process.env.HOME + '/.config/opencode/opencode.json', 'utf8'))"
git status --short
```

Expected: all tests and installers exit zero, the installed config parses, and status contains no implementation changes. Any unrelated pre-existing user changes remain untouched.

Restart OpenCode after completion so it reloads the synchronized skills, plugins, and configuration.
