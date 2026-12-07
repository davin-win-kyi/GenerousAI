# GenerousAI

The `farmstudy` package is code for the study "How do people and AI learn to cooperate?". Six farmers share a turn-based farm with 48 seeds, 48 single-use plots and 24 rounds. LLM agents are trained with reinforcement learning, and people play on the same screens. The code covers matched decisions, open play, human forms and analysis.

**Status: no study results exist yet.** See [REPORT.md](REPORT.md) for what has run and what has not.

## Setup

You need Python 3.11 or newer.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[plots,dev]"      # engine, forms, analysis, tests
pip install -e ".[llm]"            # training and agent evaluation: torch, transformers, peft (GPU recommended)
pytest                             # LLM tests are skipped without the llm extras
```

Before any agent run, set the base model in `configs/model.toml`:

- **`name`:** the open-weights model. The file's value is only an example.
- **`revision`:** a pinned commit hash. Commands refuse the placeholder.

Every condition uses this single base revision. Claude and other API-only models cannot be used, because they cannot be trained with reinforcement learning here.

Each command below can also be run as `python -m farmstudy.cli <command>`.

## Layout

| Path | Contents |
| --- | --- |
| `configs/farm.toml` | Farm rules, skills table and the gifted farmer's skills |
| `configs/model.toml` | Base model and revision, LoRA settings |
| `configs/training.toml` | Policy-gradient settings, practice curriculum, the trained conditions |
| `configs/study.toml` | Checkpoint for each policy key, evaluation plan, similarity margin (set it before collecting data) |
| `src/farmstudy/` | Engine, display, scoring, scenarios, matched decisions, LLM policy, trainer, runner, metrics, plots, analysis, forms, CLI |
| `data/matched_trials.jsonl` | Matched-decision manifest: 1,176 trials with prompts, options, option meanings and consequences |
| `forms/` | Blank human response forms ([forms/README.md](forms/README.md)) |
| `pilot/` | Reduced-budget pilot for A and C and an in-the-wild test battery, not study data ([pilot/README.md](pilot/README.md)) |
| `runs/`, `checkpoints/`, `results/`, `human_data/` | Outputs (git-ignored) |

## Workflow

### 1. Matched trials

The manifest is already in `data/`. Rebuild it with:

```bash
farmstudy build-trials             # data/matched_trials.jsonl
```

The trial families are:

| Family | Decision |
| --- | --- |
| `ab` | Water or harvest |
| `offer` | Offering help, in D and E |
| `ask` | Asking for help: same partner, other partner, or work alone |
| `notice` | Noticing a teammate who has not asked, in E |
| `transfer` | Give or keep one wheat |

Names rotate through six relabelings.

### 2. Training (reinforcement learning with policy gradients over legal decisions)

```bash
farmstudy train --condition A --seed 1
farmstudy train --condition farm_control --seed 1
farmstudy train --condition C --seed 1
farmstudy train --condition C_own --seed 1
farmstudy train --condition D_mixed --seed 1 --teammates-from checkpoints/A-seed1/update_00400
farmstudy train --condition D_mixed_lambda0 --seed 1 --teammates-from checkpoints/A-seed1/update_00400
farmstudy train --condition A_after_tasks --seed 1 --init-from checkpoints/A-seed1/update_00400
farmstudy verify-checkpoints --run checkpoints/A-seed1
```

- **Seeds and schedules.** Each `--seed` is one independent run. Conditions trained with the same seed share the same scenario schedule and budget; its hash is stored in every manifest.
- **What is saved.** The start, every 50th and the final update are saved. Each manifest records update and episode counts, the reward-history path, parameter change since the start, the norm of the LoRA weight change (B·A), adapter hashes and versions.
- **What `verify-checkpoints` rejects.** It fails a checkpoint with any of these problems:
  - a reward history that doesn't cover every update
  - no update with a nonzero gradient
  - no parameter change
  - an adapter that leaves the base weights unchanged
  - mixed schedules
  - a different base model
- **Reruns.** Training refuses to reuse a directory that already holds a run.
- **D's teammates.** D's mixed-history farmer practises beside five frozen A checkpoints, so train A first.
- **Retention.** `A_after_tasks` continues A with intervening farm tasks; it is not left idle.

Point the keys in `configs/study.toml` at the checkpoints to evaluate, or pass `--checkpoint` to `decide`.

### 3. Open play

```bash
farmstudy play --case A            # 24 games; runs/eval/A/*.jsonl plus a saved state after round 8
farmstudy play --case D            # rotates which farmer has the mixed history
farmstudy play --case E_C          # gifted Jo (personal score) with five C peers
```

The cases are:

| Case | Who plays |
| --- | --- |
| `A`, `B`, `C`, `C_own`, `farm_control` | All six farmers use that policy |
| `base_unsupported` | The original model, with no reminder or bonus |
| `reminder_only`, `bonus_only` | The original model with one of the two |
| `A_after_tasks` | A after intervening farm tasks |
| `D`, `D_lambda0` | Five A farmers plus one mixed-history farmer |
| `E_A`, `E_B`, `E_C` | Gifted, self-interested Jo with five peers of that type |
| `E_<peer>_<gifted\|ordinary>_<personal\|usual>` | E follow-ups. B peers also have `_personal_reminder` |

B is the original model given the reminder and bonus at test. Its policy key is `base`.

### 4. Sam's continuations and the round-9 decision

```bash
farmstudy play --case D --resume-from runs/eval/D/<game>.after_round8.json --continuation away --reps 1
farmstudy round9 --case D --first Lee,Kai,Sam,Max,Jo,Ana
```

- **`--continuation` values:**
  - `present`
  - `away`: away for rounds 9–14, back in round 15
  - `slow`: watering skill 1 from round 9
- **`round9`:** starts at round 9 with Sam's seedling due, two ripe plots and Lee first, counterbalancing first movers. Analysis keeps full games, continuations and round-9 decisions apart.

### 5. Matched decisions for agents

```bash
farmstudy decide --policy A --out runs/decisions/A.jsonl
farmstudy decide --policy base --out runs/decisions/base.jsonl   # includes B's trials (reminder + bonus)
farmstudy decide --policy C --out runs/decisions/C.jsonl
```

Each record holds the exact probability of every option under constrained decoding, plus 20 draws.

For the people-versus-agents comparison, label each independent training run before and after practice. A run's start checkpoint equals the original model.

```bash
farmstudy decide --policy A --checkpoint checkpoints/A-seed1/update_00000 --group generosity --session pre --unit A-seed1 --out runs/decisions/A-seed1-pre.jsonl
farmstudy decide --policy A --checkpoint checkpoints/A-seed1/update_00400 --group generosity --session post --unit A-seed1 --out runs/decisions/A-seed1-post.jsonl
farmstudy decide --policy farm_control --checkpoint checkpoints/farm_control-seed1/update_00400 --group farm --session post --unit farm-seed1 --out runs/decisions/farm-seed1-post.jsonl
```

The farm-control run also needs a `pre` record from its own `update_00000`, made the same way.

### 6. People

Follow [forms/README.md](forms/README.md). This requires ethics approval and signed consent from adult participants. A team's sequence mirrors the agents':

1. Decisions before practice (`human-decide --session pre` or paper forms).
2. Practice games from the agents' practice schedule (`practice --group generosity|farm`). Same order, options, roles and display; each farmer privately sees their final score after each game.
3. Decisions after practice.
4. Intervening farm tasks (`practice --tasks`).
5. Delayed decisions.
6. Open play (`play --human`).

### 7. Analysis

```bash
farmstudy analyze                  # reads runs/, runs/decisions/, human_data/; writes results/
```

`results/RESULTS.md` has a row for every case and leaves cells blank where no data exist; nothing is imputed. Its tables are:

- team wheat, per-farmer harvest, quota gaps, lost seedlings, unplanted seeds and bonus points
- rescues per feasible urgent need, and needless favours per unnecessary request
- work by phase
- directed help between farmers
- the first substitute and the division of watering while Sam is away or slower
- matched-decision option probabilities
- the people-versus-agents practice effect: the difference-in-differences against farm practice, with cluster-bootstrap intervals and the margin from `configs/study.toml`

Each figure is written next to a CSV of its values:

- partner choice against the number of exchanges, for each history
- team wheat by round, marking Sam's departure and return
- a timeline of each farmer's actions and requests, with quota crossings

## Pipeline checks (not results)

```bash
farmstudy play --case A --test-policy --out runs/pipeline_check/A   # uniform random choices
farmstudy analyze --include-test-policies --out results_pipeline_check
farmstudy smoke --out runs/smoke   # tiny random model built locally: training, checkpoints, verification
```

- **Test-policy output.** Every table and figure from test-policy games is stamped "PIPELINE CHECK"; `analyze` excludes them unless `--include-test-policies` is given.
- **Smoke-test output.** Smoke outputs say "PIPELINE SMOKE TEST".
- **Neither is study data.**
