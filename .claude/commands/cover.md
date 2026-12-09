---
description: Bring one module's unit-test coverage to 100% by adding the missing tests
argument-hint: <path/to/module.py>
allowed-tools: Read, Grep, Glob, Write, Edit, Bash(task test), Bash(task unit-test), Bash(task test-coverage), Bash(task lint)
---

# Cover a module

Target: `$ARGUMENTS`. If empty, run `task test` and pick the `urnai/` module with the most
missing lines.

## Steps

1. Run `task test` and read the target's `Missing` column (lines and `a->b` branches).
2. Read the module and its existing test at the mirrored path under `tests/units/`.
3. For each missing line or branch, add the smallest test that reaches it, in the existing
   test file (create it at the mirrored path if absent). Style: `unittest.TestCase`,
   `# GIVEN` / `# WHEN` / `# THEN`.
   - Abstract base: test through a minimal concrete subclass declared in the test file.
   - PySC2 observation: fake it with `NamedDict`. Never start the game.
   - `wandb`, filesystem, `model.learn`: `unittest.mock.patch`.
4. Run `task test` again until the module shows 100%, then `task lint`.

## Do not

- Change the module to make it easier to cover. A line that cannot be reached is dead code:
  report it instead of adding `# pragma: no cover`.
- Assert on mock internals when a return value or state can be asserted.
