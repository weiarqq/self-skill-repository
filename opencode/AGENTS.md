## Long-running commands

For long-running builds, benchmarks, tests, and validation commands:

- Do not silently run long-running commands when progress can be exposed.
- Do not redirect all stdout/stderr only to a log file with `> log 2>&1`.
- Prefer streaming output to the terminal while also saving it to a log.
- Keep me informed when transitioning between major validation stages.
- If a command produces no output for a long time, inspect its status or log periodically.
- Report meaningful intermediate results when available.
- After completion, summarize important results, failures, and next steps.
