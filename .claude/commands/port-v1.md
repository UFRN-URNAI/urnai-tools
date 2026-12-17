---
description: Port a module from the legacy v1 code on main to the v2 architecture, with tests
argument-hint: <path on main, e.g. urnai/agents/rewards/sc2.py> [class or function name]
allowed-tools: Read, Grep, Glob, Write, Edit, Bash(git show:*), Bash(git ls-tree:*), Bash(git grep:*), Bash(task test), Bash(task lint)
---

# Port from v1

Source: `$ARGUMENTS`, read from the `main` branch. Never check `main` out; read with
`git show main:<path>` and browse with `git ls-tree -r --name-only main urnai/`.

## Steps

1. Read the v1 source. List what it does and which v1 helpers it depends on
   (`git grep <name> main -- urnai/`).
2. Find its v2 home: which base class in `urnai/` it implements and whether part of it is
   already ported under `urnai/sc2/`. Reuse what exists; do not port a helper twice.
3. State the plan in a few lines before writing: target path, base class, what is dropped.
4. Write the v2 module. Keep the behaviour, drop the v1 structure:
   - no TensorFlow / Keras, no `urnai.utils` grab-bag, no v1 `runner` or `scenarios`;
   - PySC2 calls through `raw_functions_classes[...]` (`docs/pysc2_usage.md`);
   - constants in `urnai/constants.py`.
5. Write the unit test at the mirrored path under `tests/units/` (see `/new-component`).
6. Run `task test`, then `task lint`.

## Report

End with what was ported, what was deliberately left behind and why, and any v1 behaviour
that looked like a bug and was not reproduced.
