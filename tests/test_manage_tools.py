import importlib.util
import json
import subprocess
import sys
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


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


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

    def test_rejects_path_navigation_components(self):
        for repository in ("owner/..", "./project"):
            with self.subTest(repository=repository):
                path = self.root / "repository.json"
                write_json(path, {"repositories": [repository]})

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


class ToolSynchronizationTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.repo_dir = self.root / "repo"
        self.tool_path = self.root / "tool.json"
        self.config_path = self.root / "opencode" / "opencode.json"
        write_json(
            self.root / "repository.json",
            {"repositories": ["owner/collection", "owner/single"]},
        )
        write_json(
            self.tool_path,
            {
                "skills": {
                    "collection/disabled": False,
                    "removed/old": False,
                },
                "plugins": {
                    "collection/plugin.js": False,
                    "removed/old.js": True,
                },
            },
        )
        write_json(self.config_path, {"plugin": ["opencode-tavily"]})

        disabled = self.repo_dir / "collection" / "skills" / "disabled"
        disabled.mkdir(parents=True)
        (self.repo_dir / "collection" / ".git").mkdir()
        (disabled / "SKILL.md").touch()
        enabled = self.repo_dir / "collection" / "skills" / "enabled"
        enabled.mkdir()
        (enabled / "SKILL.md").touch()
        nested = (
            self.repo_dir
            / "collection"
            / "understand-anything-plugin"
            / "skills"
            / "nested"
        )
        nested.mkdir(parents=True)
        (nested / "SKILL.md").touch()
        plugins = self.repo_dir / "collection" / ".opencode" / "plugins"
        plugins.mkdir(parents=True)
        for filename in ("plugin.js", "legacy.cjs", "module.mjs", "second.ts"):
            (plugins / filename).touch()
        (plugins / "README.md").touch()
        (self.repo_dir / "single").mkdir(parents=True)
        (self.repo_dir / "single" / ".git").mkdir()
        (self.repo_dir / "single" / "SKILL.md").touch()

    def tearDown(self):
        self.tempdir.cleanup()

    def test_sync_preserves_values_adds_tools_and_removes_stale_tools(self):
        repositories = manage_tools.load_repositories(self.root / "repository.json")

        state = manage_tools.synchronize(self.root, repositories, write_files=True)

        self.assertEqual(
            state["skills"],
            {
                "collection/disabled": False,
                "collection/enabled": True,
                "collection/nested": True,
                "single/single": True,
            },
        )
        self.assertEqual(
            state["plugins"],
            {
                "collection/legacy.cjs": True,
                "collection/module.mjs": True,
                "collection/plugin.js": False,
                "collection/second.ts": True,
            },
        )
        self.assertEqual(read_json(self.tool_path), state)

    def test_missing_clone_fails_without_rewriting_tool_manifest(self):
        original = self.tool_path.read_text(encoding="utf-8")
        repositories = ["owner/collection", "owner/missing"]

        with self.assertRaisesRegex(manage_tools.ManifestError, "missing clone"):
            manage_tools.synchronize(self.root, repositories, write_files=True)

        self.assertEqual(self.tool_path.read_text(encoding="utf-8"), original)

    def test_discovers_local_skills(self):
        local_skill = self.root / "skills" / "local-skill"
        local_skill.mkdir(parents=True)
        (local_skill / "SKILL.md").touch()
        repositories = manage_tools.load_repositories(self.root / "repository.json")

        state = manage_tools.synchronize(self.root, repositories, write_files=True)

        self.assertTrue(state["skills"]["local/local-skill"])
        self.assertIn(
            ("skills/local-skill", "local-skill"),
            list(manage_tools.enabled_skills(self.root, repositories, state)),
        )

    def test_non_git_clone_fails_without_rewriting_tool_manifest(self):
        original = self.tool_path.read_text(encoding="utf-8")
        repositories = manage_tools.load_repositories(self.root / "repository.json")
        (self.repo_dir / "collection" / ".git").rmdir()

        with self.assertRaisesRegex(manage_tools.ManifestError, "not a git clone"):
            manage_tools.synchronize(self.root, repositories, write_files=True)

        self.assertEqual(self.tool_path.read_text(encoding="utf-8"), original)


    def test_rejects_non_boolean_tool_state(self):
        write_json(
            self.tool_path,
            {"skills": {"collection/disabled": "false"}, "plugins": {}},
        )

        with self.assertRaisesRegex(manage_tools.ManifestError, "must be a boolean"):
            manage_tools.load_tool_state(self.tool_path)

    def test_sync_replaces_managed_plugins_and_preserves_unmanaged_plugins(self):
        write_json(
            self.config_path,
            {
                "$schema": "https://opencode.ai/config.json",
                "plugin": [
                    "opencode-tavily",
                    ["configured-plugin", {"option": "value"}],
                    [
                        "./plugins/collection/.opencode/plugins/plugin.js",
                        {"disabled": False},
                    ],
                    [
                        "./plugins/collection/.opencode/plugins/legacy.cjs",
                        {"option": "preserved"},
                    ],
                    "./plugins/removed/.opencode/plugins/old.js",
                    "./custom/plugin.js",
                ],
                "provider": {"local": {"npm": "example"}},
            },
        )
        repositories = manage_tools.load_repositories(self.root / "repository.json")

        manage_tools.synchronize(self.root, repositories, write_files=True)

        config = read_json(self.config_path)
        self.assertEqual(
            config["plugin"],
            [
                "opencode-tavily",
                ["configured-plugin", {"option": "value"}],
                "./custom/plugin.js",
                [
                    "./plugins/collection/.opencode/plugins/legacy.cjs",
                    {"option": "preserved"},
                ],
                "./plugins/collection/.opencode/plugins/module.mjs",
                "./plugins/collection/.opencode/plugins/second.ts",
            ],
        )
        self.assertEqual(config["provider"], {"local": {"npm": "example"}})

    def test_invalid_config_does_not_rewrite_tool_manifest(self):
        self.config_path.write_text("not json", encoding="utf-8")
        original = self.tool_path.read_text(encoding="utf-8")
        repositories = manage_tools.load_repositories(self.root / "repository.json")

        with self.assertRaisesRegex(manage_tools.ManifestError, "invalid JSON"):
            manage_tools.synchronize(self.root, repositories, write_files=True)

        self.assertEqual(self.tool_path.read_text(encoding="utf-8"), original)


class CommandLineTests(ToolSynchronizationTests):
    def run_cli(self, *arguments):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(self.root)]
            + list(arguments),
            check=False,
            text=True,
            capture_output=True,
        )

    def test_repositories_prints_one_repository_per_line(self):
        result = self.run_cli("repositories")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "owner/collection\nowner/single\n")

    def test_enabled_queries_report_install_inputs(self):
        repositories = manage_tools.load_repositories(self.root / "repository.json")
        manage_tools.synchronize(self.root, repositories, write_files=True)

        skills = self.run_cli("enabled-skills")
        plugins = self.run_cli("enabled-plugin-repositories")

        self.assertEqual(skills.returncode, 0, skills.stderr)
        self.assertEqual(
            skills.stdout.splitlines(),
            [
                "repo/collection/skills/enabled\tenabled",
                "repo/collection/understand-anything-plugin/skills/nested\tnested",
                "repo/single\tsingle",
            ],
        )
        self.assertEqual(plugins.returncode, 0, plugins.stderr)
        self.assertEqual(plugins.stdout, "collection\n")
