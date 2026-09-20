# Repository And Tool Manifests Design

## Goal

Move the GitHub repository list out of `install.sh` and add a generated tool
manifest that controls which discovered skills and plugins are loaded.

`install.sh` remains the only user-facing installation command.

## Files

### `repository.json`

This file is the source of truth for repositories. It contains GitHub
`owner/project` strings only:

```json
{
  "repositories": [
    "JimLiu/baoyu-skills",
    "obra/superpowers"
  ]
}
```

Repository entries must be unique and must match the `owner/project` form.
Two entries may not resolve to the same project directory name because local
clones continue to use `repo/<project>`.

### `tool.json`

This file records every discovered skill and repository plugin entry point:

```json
{
  "skills": {
    "baoyu-skills/example-skill": true
  },
  "plugins": {
    "superpowers/superpowers.js": true
  }
}
```

Keys use `<repository-name>/<tool-name>` so tools with the same name in
different repositories do not collide. Values must be booleans. A new tool is
enabled by default. An existing tool keeps its current value during
synchronization.

Setting a skill to `false` removes an existing symlink only when it points to
the expected source in this repository. Regular files and unrelated symlinks
are preserved. Plugin enablement is represented directly in the OpenCode
`plugin` array, so a disabled managed plugin is removed from that array.

### Synchronization Script

A Python script under `scripts/` performs all JSON parsing and mutation. It:

1. Validates `repository.json` and `tool.json`.
2. Scans cloned repositories for recognized skills and plugin entry points.
3. Adds newly discovered tools to `tool.json` with value `true`.
4. Preserves the boolean value of tools that still exist.
5. Removes tools belonging to deleted repositories or no longer present in a
   cloned repository.
6. Writes deterministic, formatted JSON using an atomic replacement.
7. Synchronizes managed repository plugin paths in
   `opencode/opencode.json` while preserving unmanaged entries such as npm
   package names.

On a fresh installation, cloning runs before tool synchronization so the
script can discover repository contents. A configured repository whose clone
is unavailable is an error; otherwise a temporary clone failure could erase
valid tool choices.

## Discovery Rules

Skill discovery retains the currently supported layouts:

- `skills/<skill-name>/SKILL.md`
- `<repository>/SKILL.md`
- `understand-anything-plugin/skills/<skill-name>/SKILL.md`

Only directories containing `SKILL.md` are listed. A root `SKILL.md` uses the
repository name as its tool name.

Plugin discovery examines direct files in `.opencode/plugins/` with one of
these entry-point suffixes:

- `.js`
- `.mjs`
- `.cjs`
- `.ts`

Each plugin is controlled separately. Its key retains the filename, for
example `superpowers/superpowers.js`. The OpenCode plugin path points into the
linked repository so relative imports and repository dependencies continue to
work.

## Installation Flow

`install.sh` will:

1. Read validated repository names from `repository.json` through the Python
   script.
2. Clone each missing repository without updating existing clones.
3. Run tool synchronization.
4. Link `opencode/opencode.json` as before.
5. Install only skills whose `tool.json` value is `true`.
6. Make repository plugin source paths available and rely on the synchronized
   OpenCode `plugin` array to control loading. A repository is linked when at
   least one of its plugins is enabled; its managed link is removed when all
   of its plugins become disabled.

The existing `link_path()` protection remains unchanged: an existing
non-symlink destination is never overwritten. Cleanup only removes symlinks
whose target exactly matches the expected managed source.

## Error Handling

The installer exits before changing links or OpenCode configuration when a
manifest is malformed, contains an invalid value, names duplicate local clone
destinations, or cannot inspect every configured clone. Errors identify the
file and offending entry.

The synchronization script computes and validates all output before writing.
Each JSON file is replaced atomically so an interrupted write cannot leave a
truncated document.

## Verification

Automated Python tests will use temporary repository fixtures to cover:

- New tools defaulting to `true`.
- Existing `false` values being preserved.
- Removed repositories and deleted tools disappearing from `tool.json`.
- Duplicate names and malformed manifests failing clearly.
- All recognized skill layouts and plugin suffixes.
- Managed plugin entries being added and removed without changing unmanaged
  plugin entries.
- Disabled skills being skipped without deleting old links.

Repository verification will also run the existing shell syntax, installer,
JSON parse, and installed-link checks required by `AGENTS.md`.

## Documentation

`README.md` and `AGENTS.md` will identify `repository.json` as the repository
source of truth, document `tool.json` enablement semantics, and describe the
automatic synchronization performed by `install.sh`.
