# Agentes — urnai-tools

How to work in this repository (commands, architecture, conventions): see
[`CLAUDE.md`](CLAUDE.md). This file is the review map.

## Contextos

O recorte deste repositório, lido pelo `/review-pr`. Um agente invocado num
contexto está apto a revisar **qualquer coisa** daquele contexto — código, doc,
config, migration. A revisão de um PR é a união dos contextos que o diff toca.

Escrito à mão porque é conhecimento do repo, não dos agentes: nada no frontmatter
diz a qual contexto um arquivo de `docs/` pertence.

A coluna **Agentes** contém só nomes de agente, separados por vírgula — é ela que
o `--check` valida contra `.claude/agents/`. Qualquer instrução ("olhe X", "cuidado
com Y") vai na coluna **Lente**, que é livre; repo sem agente próprio usa
`general-purpose` e carrega a revisão inteira na lente.

| Contexto | O que pertence a ele | Agentes | Lente |
|---|---|---|---|
| `core` | `urnai/__init__.py`, `urnai/constants.py`, `urnai/actions/**`, `urnai/agents/**`, `urnai/base/**`, `urnai/models/**`, `urnai/rewards/**`, `urnai/states/**`, `urnai/environments/environment_base.py`, `tests/units/actions/**`, `tests/units/agents/**`, `tests/units/base/**`, `tests/units/models/**`, `tests/units/rewards/**`, `tests/units/states/**`, `tests/units/environments/test_environment_base.py` | `general-purpose` | Game-agnostic abstract contracts. No `pysc2`, `gymnasium` or `stable_baselines3` import may appear here. Changing an abstract signature breaks every subclass under `urnai/sc2/` and `CustomEnv` — check they were updated in the same PR. `StateBase.update` returns the state and `dimension` must describe it. Persistence: pickle load only from paths the user controls. |
| `sc2` | `urnai/sc2/**`, `tests/units/sc2/**`, `docs/pysc2_usage.md` | `sc2-rl-engineer` | PySC2 4.0.0 API only. Actions go through `raw_functions_classes[name].run(...)`, never `actions.RAW_FUNCTIONS` directly. A state's `dimension` must equal the length `update` actually returns (grid adds `grid_size**2 * 2`); adding a feature without updating the tests' expected dimension is the typical bug. Tests fake observations with `NamedDict` and never start the SC2 binary. Magic numbers belong in `urnai/constants.py`. |
| `sb3-training` | `urnai/environments/stablebaselines3/**`, `urnai/trainers/**`, `urnai/logging/**`, `tests/units/environments/stablebaselines3/**`, `tests/units/logging/**`, `experiments/**` | `sc2-rl-engineer` | Gymnasium contract: `step` returns a 5-tuple, `reset` returns `(obs, info)`. `observation_space` shape must match the state's `dimension`, and `action_space` the action space `size`. With `use_masking`, the env must expose `action_masks` consistent with `get_excluded_actions`. Tests mock `wandb` — no network, no API key. `experiments/` is outside coverage and tests: read it for hard-coded paths and for `WANDB_API_KEY` leaking into code or logs. |
| `infra` | `Dockerfile`, `Taskfile.yml`, `environment.yml`, `setup.py`, `.coveragerc`, `.env.example`, `.gitignore`, `.markdownlintignore`, `.github/**`, `.githooks/**`, `.lint/**`, `.claude/**`, `singularity_recipe/**`, `docs/development.md`, `README.md`, `CITATION.cff`, `AGENTS.md`, `CLAUDE.md` | `general-purpose` | Dependencies are pinned in `environment.yml` (source of truth for the image) and repeated in `setup.py` — a PR changing one must change the other. `protobuf==3.20.3` must stay while `pysc2==4.0.0` does. CI lints commits, Markdown (100 columns), YAML, shell and Dockerfile: a new file type must pass or be ignored on purpose. Every Taskfile task runs in Docker; a task that needs a host Python is a regression. Coverage floor is `fail_under = 70`. |

Sem conteúdo a revisar, de propósito fora do mapa: `assets/**`, `singularity_recipe/*.simg`,
`LICENSE`, `urnai/environments/.gitkeep` e os `__init__.py` vazios de `tests/` e de
`urnai/environments/`.

## Transversais

Entram numa revisão quando o **gatilho** dispara, não por padrão. O gatilho é
uma lista: `sempre` (entra em toda revisão), glob de caminho (`docs/adr/**`,
`**/routes/**`) casado contra os arquivos do diff, ou palavra (`auth`, `billing`)
casada, sem distinguir maiúscula, contra os caminhos **e** o texto do diff.

| Agente | Gatilho | Lente |
|---|---|---|

## Fora do mapa

Agentes que existem no repo e **não** entram em revisão nenhuma, com o motivo.
Deixe a seção vazia se não houver — vazio declarado é resultado; seção ausente
é "não conferi".

_(vazio — o único agente do repo, `sc2-rl-engineer`, está nos contextos)_

## Catálogo

<!-- catálogo gerado por `task ai:agents-doc` — não edite à mão -->

| Agente | Contexto (do frontmatter) |
|---|---|
| `sc2-rl-engineer` | Reinforcement-learning engineer for URNAI's StarCraft II stack — PySC2 4.0.0 observations and actions, the Gymnasium/Stable-Baselines3 adapter (CustomEnv, SB3Trainer, action masking) and training diag |
