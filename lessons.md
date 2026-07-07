# Lessons

- Require a complete issue contract before marking work `ready`.
- Preserve unrelated local changes; never clean a dirty tree as part of automation.
- Record commands, configs, and metrics before interpreting experiment results.
- Prefer small dev-only smoke checks before launching long neural training runs.
- Separate recoverability benchmarks from neural-recognition experiments.
- Do not promote smoke-complete artifacts to paper-level claims until full-scale coverage gaps are tracked or closed.
- Before trusting a qpaper artifact count, compare `qpaper.yaml` sweep dirs against local evidence directories and check artifact ID collisions.
