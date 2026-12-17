# URNAI-Tools

Modular Deep Reinforcement Learning toolkit. Each part of an RL setup (environment, state,
action space, reward, model, trainer) is a swappable module. The only game wired in today is
StarCraft II through PySC2, trained with Stable-Baselines3.

Review contexts and their lenses live in [`AGENTS.md`](AGENTS.md).

## Branches

- `v2` is the active branch: a ground-up rewrite. Branch from it and open PRs against it.
- `main` is the legacy v1 code. Read it as reference when porting (`git show main:<path>`),
  never copy its structure.
- `README.md` is only partly v2: "Running the examples" and "Built-in Persistence" are current,
  the installation sections still describe v1 (TensorFlow, the `urnai` CLI). When in doubt,
  trust the code and `docs/`.

## Commands

Everything runs in Docker through `task`. There is no host Python environment: `pysc2`,
`torch` and `stable_baselines3` only exist inside the image.

| Need | Command |
|---|---|
| Build the image (once, and after `environment.yml` changes) | `task build` |
| Unit tests + coverage report | `task test` |
| All linters (commits, Markdown, YAML, shell, Dockerfile, Python) | `task lint` |
| Run a script | `task run -- experiments/solves/solve_collectables_sb3.py` |
| Shell inside the container | `task shell` |

The `pre-push` hook runs `task lint` and `task test`. Run both before calling work done.

## Layout

```text
urnai/
  actions/  agents/  models/  rewards/  states/   abstract bases (game-agnostic)
  base/                                           persistence (pickle)
  environments/environment_base.py                abstract environment
  environments/stablebaselines3/                  gymnasium.Env adapters (CustomEnv)
  logging/                                        LoggerBase + Weights & Biases
  trainers/                                       SB3Trainer (train / eval loop)
  sc2/                                            PySC2 implementations of the bases
experiments/solves/                               runnable training scripts
tests/units/                                      mirrors urnai/ one to one
```

`CustomEnv` is the seam: it takes an `EnvironmentBase`, a `StateBase`, an `ActionSpaceBase`
and a `RewardBase` and exposes them as a Gymnasium env for SB3.

## Rules

1. **Bases stay game-agnostic.** Nothing outside `urnai/sc2/` and `experiments/` imports
   `pysc2`. Game-specific code goes under `urnai/<game>/`.
2. **A state's `dimension` must match what `update` returns.** Tests assert it; update both.
3. **PySC2 actions go through the wrapper**: `raw_functions_classes["Move_pt"].run(...)`,
   see `docs/pysc2_usage.md`.
4. **Every new module ships with its test** at the mirrored path
   `tests/units/<same path>/test_<module>.py`, using `unittest.TestCase` and
   `# GIVEN` / `# WHEN` / `# THEN` comments. Fake PySC2 observations with `NamedDict`;
   never start the game or hit Weights & Biases in a unit test.
5. **Coverage floor is 70%** (`.coveragerc`); new code should be fully covered.
6. **Dependencies are pinned twice**: `environment.yml` (what the image installs) and
   `setup.py`. Change both, and describe any new dependency in the PR.
7. **Conventional Commits** with a sentence-case subject (`fix(sc2): Handle empty obs`),
   linted against `origin/v2`. Branch name: `issue-<id>`.
8. **Markdown is linted at 100 columns**, YAML with yamllint, shell with shellcheck.
9. Never commit `.env` or a `WANDB_API_KEY`.

## Slash commands

- `/new-component <kind> <Name>`: scaffold a state, reward, action space or environment
  plus its test.
- `/cover <module>`: bring a module's test coverage to 100%.
- `/port-v1 <path on main>`: port a v1 module to the v2 architecture.

## Agents

- `sc2-rl-engineer`: PySC2, the Gymnasium/SB3 adapter and training diagnosis. Delegate work
  under `urnai/sc2/`, `urnai/environments/stablebaselines3/`, `urnai/trainers/` and
  `experiments/` to it.
