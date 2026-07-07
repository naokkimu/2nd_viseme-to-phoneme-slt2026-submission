# AGENTS.md

## Operating Policy

- Use GitHub Issues as the executable task queue.
- Work one `ready` issue at a time.
- Commit directly to `main` only when the issue explicitly permits it.
- Do not use placeholder data, mock results, or unverifiable claims.
- Do not overwrite or revert user changes unless explicitly requested.
- Do not deploy, publish, or spend external resources unless the issue explicitly permits it.

## Required State Files

- `current.txt`: current goal and ready queue status.
- `decisions.log`: append-only decisions, one decision per line.
- `lessons.md`: imperative rules learned from failures.

## Issue Contract

Every `ready` issue must include:

- Goal
- Scope
- Acceptance
- Verification
- Non-goals

## Quality Bar

- Prefer reproducible scripts over manual notebooks.
- Preserve raw evidence and machine-readable metrics.
- Keep experiment artifacts tied to exact commands and configs.
