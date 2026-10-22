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
        raise ManifestError("missing manifest: {}".format(path)) from error
    except json.JSONDecodeError as error:
        raise ManifestError("invalid JSON in {}: {}".format(path, error)) from error


def require_exact_keys(value, keys, path):
    if not isinstance(value, dict) or set(value) != set(keys):
        expected = ", ".join(sorted(keys))
        raise ManifestError("{} must contain exactly: {}".format(path, expected))


def load_repositories(path):
    data = read_json(path)
    require_exact_keys(data, {"repositories"}, path)
    repositories = data["repositories"]
    if not isinstance(repositories, list):
        raise ManifestError("{}: repositories must be an array".format(path))

    seen_repositories = set()
    seen_names = set()
    for repository in repositories:
        if (
            not isinstance(repository, str)
            or not REPOSITORY_PATTERN.fullmatch(repository)
            or any(part in {".", ".."} for part in repository.split("/"))
        ):
            raise ManifestError(
                "{}: repository must use owner/project: {!r}".format(path, repository)
            )
        if repository in seen_repositories:
            raise ManifestError("{}: duplicate repository: {}".format(path, repository))
        name = repository.rsplit("/", 1)[1]
        if name in seen_names:
            raise ManifestError("{}: duplicate clone directory: {}".format(path, name))
        seen_repositories.add(repository)
        seen_names.add(name)
    return repositories


def load_tool_state(path):
    data = read_json(path)
    require_exact_keys(data, {"skills", "plugins"}, path)
    for section in ("skills", "plugins"):
        values = data[section]
        if not isinstance(values, dict):
            raise ManifestError("{}: {} must be an object".format(path, section))
        for key, enabled in values.items():
            if not isinstance(key, str) or not key or type(enabled) is not bool:
                raise ManifestError(
                    "{}: {}.{!r} must be a boolean".format(path, section, key)
                )
    return data


def add_discovered(target, key, path):
    if key in target:
        raise ManifestError("duplicate discovered tool {}: {}".format(key, path))
    target[key] = path


def discover_tools(root, repositories):
    skills = {}
    plugins = {}
    destinations = {}

    local_skills = root / "skills"
    if local_skills.is_dir():
        for source in sorted(local_skills.iterdir()):
            if not source.is_dir() or not (source / "SKILL.md").is_file():
                continue
            tool_name = source.name
            key = "local/{}".format(tool_name)
            add_discovered(skills, key, source)
            destinations[tool_name] = key

    for repository in repositories:
        name = repository.rsplit("/", 1)[1]
        directory = root / "repo" / name
        if not directory.is_dir():
            raise ManifestError("missing clone for {}: {}".format(repository, directory))
        if not (directory / ".git").exists():
            raise ManifestError("not a git clone for {}: {}".format(repository, directory))

        candidates = []
        if (directory / "SKILL.md").is_file():
            candidates.append((name, directory))
        for base in (
            directory / "skills",
            directory / "understand-anything-plugin" / "skills",
            directory / "kernels" / "interview" / "book" / "skills",
        ):
            if base.is_dir():
                candidates.extend(
                    (child.name, child)
                    for child in sorted(base.iterdir())
                    if child.is_dir() and (child / "SKILL.md").is_file()
                )
        for tool_name, source in candidates:
            key = "{}/{}".format(name, tool_name)
            add_discovered(skills, key, source)
            previous = destinations.setdefault(tool_name, key)
            if previous != key:
                raise ManifestError(
                    "skills {} and {} share install name {}".format(
                        previous, key, tool_name
                    )
                )

        plugin_dir = directory / ".opencode" / "plugins"
        if plugin_dir.is_dir():
            for entry in sorted(plugin_dir.iterdir()):
                if entry.is_file() and entry.suffix in PLUGIN_SUFFIXES:
                    add_discovered(plugins, "{}/{}".format(name, entry.name), entry)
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
        prefix=".{}.".format(path.name), dir=str(path.parent), text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=False)
            handle.write("\n")
        mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def valid_plugin_entry(entry):
    return isinstance(entry, str) or (
        isinstance(entry, list)
        and len(entry) == 2
        and isinstance(entry[0], str)
        and isinstance(entry[1], dict)
    )


def plugin_spec(entry):
    return entry if isinstance(entry, str) else entry[0]


def build_opencode_config(path, state):
    config = read_json(path)
    if not isinstance(config, dict):
        raise ManifestError("{}: OpenCode config must be an object".format(path))
    plugin_entries = config.get("plugin", [])
    if not isinstance(plugin_entries, list) or not all(
        valid_plugin_entry(entry) for entry in plugin_entries
    ):
        raise ManifestError(
            "{}: plugin must contain strings or [name, options] pairs".format(path)
        )

    unmanaged = [
        entry
        for entry in plugin_entries
        if not MANAGED_PLUGIN_PATTERN.fullmatch(plugin_spec(entry))
    ]
    existing_managed = {
        plugin_spec(entry): entry
        for entry in plugin_entries
        if MANAGED_PLUGIN_PATTERN.fullmatch(plugin_spec(entry))
    }
    managed_paths = [
        "./plugins/{}/.opencode/plugins/{}".format(*key.split("/", 1))
        for key, enabled in state["plugins"].items()
        if enabled
    ]
    managed = [existing_managed.get(path, path) for path in managed_paths]
    result = dict(config)
    result["plugin"] = unmanaged + managed
    return result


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


def enabled_skills(root, repositories, state):
    discovered = discover_tools(root, repositories)
    for key in sorted(discovered["skills"]):
        if state["skills"][key]:
            source = discovered["skills"][key].relative_to(root)
            yield source.as_posix(), key.split("/", 1)[1]


def disabled_skills(root, repositories, state):
    discovered = discover_tools(root, repositories)
    for key in sorted(discovered["skills"]):
        if not state["skills"][key]:
            source = discovered["skills"][key].relative_to(root)
            yield source.as_posix(), key.split("/", 1)[1]


def enabled_plugin_repositories(state):
    return sorted(
        {
            key.split("/", 1)[0]
            for key, enabled in state["plugins"].items()
            if enabled
        }
    )


def disabled_plugin_repositories(state):
    all_repositories = {key.split("/", 1)[0] for key in state["plugins"]}
    return sorted(all_repositories - set(enabled_plugin_repositories(state)))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "command",
        choices=(
            "repositories",
            "sync",
            "enabled-skills",
            "disabled-skills",
            "enabled-plugin-repositories",
            "disabled-plugin-repositories",
        ),
    )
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
    if arguments.command in {"enabled-skills", "disabled-skills"}:
        query = enabled_skills if arguments.command == "enabled-skills" else disabled_skills
        for source, destination in query(root, repositories, state):
            print("{}\t{}".format(source, destination))
    elif arguments.command == "enabled-plugin-repositories":
        for name in enabled_plugin_repositories(state):
            print(name)
    else:
        for name in disabled_plugin_repositories(state):
            print(name)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ManifestError as error:
        print("error: {}".format(error), file=sys.stderr)
        raise SystemExit(1)
