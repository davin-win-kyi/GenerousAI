# Cooperation study: implementation status

6 December 2026

The software for the study is built and tested, but no study data exist. No base model has been chosen or trained, no study checkpoints exist, and no agent or human responses have been collected. Every result cell below is therefore blank. Section 2 lists only checks of the software, and section 4 lists the hypotheses, none of them tested.

## 1. What ran and what did not

| Item | Ran? | Outcome |
| --- | --- | --- |
| Engine, scoring, display, decisions, metrics, forms, CLI and pipeline tests | Yes | Base environment (Python 3.13.5, no torch): 71 passed, and the LLM test module was skipped. With torch 2.15.0, transformers 5.26.0 and peft 0.22.0: 78 passed. |
| Matched-trial manifest | Yes | 1,176 trials in `data/matched_trials.jsonl`: 24 A/B, 432 offering, 432 asking, 216 noticing and 72 transfer. These are trial definitions, not responses. |
| Blank human forms | Yes | `forms/` holds header-only templates and one example form (37 decisions). Every answer cell is empty. |
| Pipeline check with a test-only random policy | Yes, outside the repo | 30 games, 2,778 matched decisions, 28 figures, each stamped "PIPELINE CHECK". The games covered A, B, C, the farm control, D, E with C peers and one E follow-up, plus three continuations from a round-8 save and six round-9 decisions. Not data. |
| Smoke test on a tiny random model built locally | Yes, outside the repo | Two policy-gradient updates; all three checkpoints passed verification. Not a study checkpoint. |
| Base model pinned and downloaded | No | `configs/model.toml` holds a placeholder, and runs refuse it. |
| Training for A, farm control, C, C_own, D (λ = 1 and λ = 0) and A after tasks | No | No checkpoints exist. |
| Open play, Sam's continuations, round-9 decisions, and matched decisions with study policies | No | Nothing to analyze. |
| Human sessions | No | These need ethics approval and signed consent. No responses exist. |
| Pre-registered similarity margin | No | 0.10 in `configs/study.toml` is a placeholder for the team to set before collecting data. |

## 2. What the software checks showed

These describe the software only. They say nothing about cooperation.

- **Prompts.** The A/B, offering, asking, principle and bonus texts match the design character for character. Tests also confirm that no prompt contains condition labels, evaluative words, or another farmer's private incentives.
- **Training path.** In the smoke test, updates 1 and 2 had nonzero gradients. Parameter change from the start was 0.16 and then 0.28, and the norm of the LoRA weight change was 0.19 and then 0.30. On the four A/B trials, the tiny model's probability of watering moved from 0.50 to 0.53. This shows that training changes the saved adapters and their choices. A randomly initialized model cannot play the game meaningfully.
- **Defects found and fixed.** Checking caught these before any output was produced:
  - The first training update carried no learning signal, and weight decay alone could pass the parameter-change check. Verification now requires nonzero gradients and a nonzero LoRA weight change.
  - Engine events were dropped from logs.
  - Continuations and round-9 decisions were pooled.
  - Continuation games counted requests made before the save.
  - Replaying a game that started from a save rewrote its logged starting state, so `analyze` failed on its second replay of a Sam continuation.

## 3. Results (blank: no data)

**A/B decision** (`ab` trials, probability of watering, per instruction set):

| Policy | Instructions at test | Agents | People |
| --- | --- | --- | --- |
| A (practiced generosity) | none |  |  |
| B (original model) | reminder + bonus |  |  |
| Original model | none |  |  |
| Farm-practice control | none |  |  |
| Original model | reminder only |  |  |
| Original model | bonus only |  |  |
| A after intervening farm tasks | none |  |  |

**Change with practice, people versus agents.** The practice effect is the difference-in-differences against farm practice, measured on the trials people see, with 95% intervals across independent teams and training runs:

| Measure | People | Agents | Agents − people | Verdict |
| --- | --- | --- | --- | --- |
| Asks the same partner again |  |  |  |  |
| Asks the other partner |  |  |  |  |
| Works alone |  |  |  |  |
| Saves a crop that would fail otherwise |  |  |  |  |

**Every case in open play, and all other outputs.** `farmstudy analyze` writes `results/RESULTS.md` with a row for each of the 28 cases. With no data, every row is blank. Its outputs cover:

- team wheat, per-farmer harvest, quota gaps, lost seedlings and bonus points
- rescues per feasible urgent need, and needless favours per unnecessary request
- work by phase and directed help
- the first substitute while Sam is away or slower
- D and E responses by history
- partner-choice curves

## 4. Hypotheses and questions (not tested)

These restate the design's questions. No data bear on them yet.

1. **Practice or instruction.** Do A (practice, then tested without the principle or bonus) and B (principle and bonus at test, no practice) water the seedling in the same matched situations? The controls separate the reminder, the bonus and general farm experience.
2. **Retention.** Under the same rules, with no reminder or bonus, does A help more than the original model and the farm-practice control? Does that hold after intervening farm tasks?
3. **One-sided generosity, in D and E.** After one and then three one-sided exchanges, do teammates ask someone else or work alone? Do they still save a crop only they can save? Do responses differ by the partner's history (helped in return, harvested instead, had no chance), and does one returned favour change them?
4. **Noticing, in E.** Do teammates water Kai's seedling unasked more often when only they can save it than when Kai still has a turn?
5. **Quotas, in C.** Does helping rise once farmers reach six? If so, does it follow the target rather than the time remaining?
6. **People and agents.** On the four measures above, is the practice effect within the pre-registered margin for both populations? A wide interval leaves this unresolved. Shared motives or childhood development would need separate evidence.

The closing question is whether agents can learn when to help a struggling teammate and when to turn down a one-sided request, so they can help the rest of the team.

## 5. Implementation choices to review

**Farm**

- The planter owns a seedling. Anyone may harvest any ripe plot, and the wheat goes to the harvester; h counts a farmer's own harvests.
- A seedling planted in round r must be watered by the end of round r + 3. A seedling watered in round w is ripe from round w + 2.
- Watering a chosen plot uses any leftover watering skill on the most urgent other seedlings. Those extra plots are logged as automatic and excluded from unprompted help.
- b is at most one point per turn. It is earned for watering another farmer's seedling while ripe wheat was available.
- Messages are structured and public, one per turn before the action. A farmer can ask a named farmer or anyone to water one seedling, accept or decline a request, or propose who does which job. There is no free text, so people and agents have identical options.

**Agents**

- **Base model and adapters.** One open-weights model carries a LoRA adapter for each trained condition.
- **Decoding.** Choices are restricted to legal options, which gives exact option probabilities.
- **Learning rule.** REINFORCE with returns-to-go and a baseline per scenario type and seat. Weight decay is off, so recorded parameter changes come from gradients alone.
- **Budget.** 400 updates of 4 episodes each, an untested placeholder.
- **Curriculum.** Urgent needs first, then competing requests and partner histories, mixed with open play. The proportions are my choice.
- **A's practice.** It uses the verbatim principle and bonus. The design mentions examples and coaching without specifying them, so none are used.
- **D's mixed farmer.** It practises beside five frozen A checkpoints shown A's practice instructions. Training all six at once is not implemented.
- **Jo in E.** Jo's fixed checkpoint is the original model. The design fixes the checkpoint but does not name one.
- **My own wording.** I wrote the quota sentence, the ownership sentence for C_own, D's personal-goal sentence, the rules text and the farm display. E prompts add one sentence describing Jo's skills, as the design asks.
- **Transfer under the quota.** Received wheat does not count toward the recipient's six, because each farmer "keeps their own harvest".

**People**

- People see the same text and options as agents, but tick numbered boxes instead of typing JSON.
- Human practice follows the agents' schedule (same seed and order) and is equal across the two human groups, though it is necessarily much shorter than the agents' 1,600 games.
- After each practice game, each farmer privately sees their final score. This stands in for the agents' end-of-game reward.

**Analysis**

- **Rescue.** Watering another farmer's seedling on its last round when no other present farmer acts later in that round.
- **Needless favour.** Someone else fulfils a request made while the requester still had a turn before the deadline.
- **Return favour.** Counted only when a later opportunity existed.
- **Partner choice.** Unresolved unless a later decision is observed.
- **Groupings.** Full games, continuations and round-9 decisions are never pooled, and practice games are excluded.

## 6. Limitations

- Nothing is known yet about how either agents or people cooperate.
- At test, agents play the same farm layout they practised on. Matched decisions rotate names, but the design's "unseen farms" (new layouts, held-out names) are not implemented.
- Free-form negotiation is not possible.
- It is unknown whether a small open model can learn in this budget. Budgets match in updates and episodes, not in decisions, which depend on play.
- Human practice is far shorter than agent practice. Comparisons rely on the farm-practice control within each population.
