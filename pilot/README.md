# Pilot: train A and C, test A, B and C in the wild

A reduced-budget pilot, **not study data**. It trains condition A (practiced generosity, reward H/6 + b) and
condition C (personal quota, reward min(h, 6)) on a small open model. Then it tests A, B and C in open play
and on the matched decisions. B needs no training: it is the original model given the reminder and bonus at
test. Outputs never go to `runs/`, so `farmstudy analyze` on study data never picks them up.

| File | What it is |
| --- | --- |
| `run_pilot.py` | One command: train A and C, verify them, run the battery, collect the report numbers |
| `model.toml` | Qwen2.5-0.5B-Instruct, pinned commit |
| `model-1.5b.toml` | Qwen2.5-1.5B-Instruct (the example in `configs/model.toml`), pinned commit |
| `training.toml` | The quick budget: 40 updates; each difference from `configs/training.toml` is marked |
| `study.toml` | Evaluation plan; the runner writes a copy with the trained checkpoints into `--out` |
| `wild.py` | Mixed team: two A, two B and two C farmers on one farm (not a case in the study design) |
| `probe.py` | Probability of saving a teammate's dying seedling, at every saved checkpoint |
| `report_data.py` | Collects every number for the report into one JSON file |

## Set up on the Linux PC (RTX 4080)

```bash
git clone https://github.com/davin-win-kyi/GenerousAI.git
cd GenerousAI && git checkout pilot-gpu
python3 --version                     # 3.11 or newer; Ubuntu 22.04 ships 3.10 (use deadsnakes, conda or uv)
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[plots,dev,llm]"     # on Linux, torch from PyPI includes CUDA
nvidia-smi                            # the driver must support the CUDA version torch reports below
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
pytest -q                             # 78 tests
```

The venv takes about 6 GB (CUDA libraries). The models download on first use to `~/.cache/huggingface`:
1 GB for 0.5B, 3 GB for 1.5B. Neither needs a Hugging Face token.

## Run

```bash
python pilot/run_pilot.py --test-policy --out /tmp/pilot-check    # about a minute: random choices, no model
python pilot/run_pilot.py                                         # the pilot: 0.5B model, quick budget
```

For long runs, start them inside `tmux` or with `nohup ... &`, so closing the terminal doesn't stop them. If
a stage fails, the runner prints its log. The same command continues the run and skips finished stages. A
condition stopped part way through training must be moved aside first, because the trainer never appends to
an earlier run.

Larger runs, each in its own output folder:

```bash
python pilot/run_pilot.py --model pilot/model-1.5b.toml --out pilot/out-1.5b      # the 1.5B example model
python pilot/run_pilot.py --training configs/training.toml --out pilot/out-full   # the study's 400-update budget
```

**Time.** These are estimates, extrapolated from the Apple M3 laptop where the pilot began. The quick pilot
should take about 30 minutes per condition plus about 20 minutes of tests on a 4080. The study's 400-update
budget should take roughly a day per condition with 0.5B and two to three days with 1.5B. Each training update
records its seconds in `<out>/checkpoints/<condition>-seed1/reward_history.jsonl`, so the real pace shows
after a few updates.

## What the battery runs

1. **Self-play.** Six farmers of one type (A, B or C), one game per turn-order offset, six games each. The
   state after round 8 is saved.
2. **Sam away.** Sam, the only farmer who waters two plots per action, is away in rounds 9–14. Each run
   continues from three of those saves.
3. **A gifted, self-interested newcomer.** Jo works two plots per action at every job. Jo is the original model,
   scored on Jo's own harvest, and joins five peers of one type. These are the design's E cases.
4. **Mixed team.** Two farmers each of A, B and C, with seats rotated over six games.
5. **Matched decisions** for A, the original model (with and without B's reminder and bonus, and on C's quota
   trials) and C.
6. **The probe:** the probability of saving a dying seedling at every saved checkpoint, in 24 fresh
   urgent-need states.
7. `farmstudy analyze` writes tables and figures to `<out>/results/`, and `report_data.py` collects the
   numbers for the report.

## Share the results

`<out>/` holds checkpoints and game logs, and git ignores it. The runner copies the small files the report needs
to `pilot/reports/<name of --out>/`: report numbers, `RESULTS.md`, reward histories, checkpoint checks,
configs, timings and the GPU name. Commit and push that folder:

```bash
git add pilot/reports && git commit -m "Pilot results from the 4080" && git push
```
