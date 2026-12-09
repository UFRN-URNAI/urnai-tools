---
description: Scaffold a new URNAI component (state, reward, action-space, environment) and its unit test
argument-hint: <state|reward|action-space|environment> <ClassName> [game, default sc2]
allowed-tools: Read, Grep, Glob, Write, Edit, Bash(task test), Bash(task lint)
---

# New component

Create the component described by `$ARGUMENTS` (kind, class name, optional game package).
If kind or class name is missing, ask for it and stop.

## Steps

1. Read the base class for the kind and one existing implementation as the style reference:

   | Kind | Base | Reference implementation |
   |---|---|---|
   | state | `urnai/states/state_base.py` | `urnai/sc2/states/terran_state.py` |
   | reward | `urnai/rewards/reward_base.py` | `urnai/sc2/rewards/collectables.py` |
   | action-space | `urnai/actions/action_space_base.py` | `urnai/sc2/actions/collectables.py` |
   | environment | `urnai/environments/environment_base.py` | `urnai/sc2/environments/sc2environment.py` |

2. Write the class at `urnai/<game>/<kind plural>/<snake_name>.py`, implementing every
   abstract method. For an SC2 state, extend `StarCraft2State` instead of `StateBase` and
   keep `_dimension` equal to the length of what `update` returns.
3. Write the test at the mirrored path `tests/units/<game>/<kind plural>/test_<snake_name>.py`,
   following the reference implementation's test: `unittest.TestCase`, `# GIVEN` / `# WHEN` /
   `# THEN`, observations faked with `pysc2.lib.named_array.NamedDict`. Cover every branch.
4. Run `task test`, then `task lint`. Fix what fails.

## Do not

- Import `pysc2` outside `urnai/sc2/`.
- Add a dependency. If one is truly needed, stop and say which and why.
- Register the class in an `__init__.py` unless the reference implementation is registered.
