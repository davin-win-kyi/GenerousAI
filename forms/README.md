# Human response forms

These files are blank. No human data has been collected for this study.

## Before any session

1. **Ethics approval.** Run sessions only under a protocol approved by your institution's ethics board (IRB or equivalent).
2. **Consent.** Every participant must be an adult and must sign the approved consent form before seeing any decision.
3. **Session record.** Record each session in a copy of `session_record_template.csv`, including `consent_obtained_all`, `consent_form_version` and `protocol_id`.
4. **Assigning teams.** Randomly assign whole teams, not individuals, to generosity practice or farm practice. Teams are the independent units in the analysis.
5. **What participants see.** Show only the situations printed on the forms. Never tell participants the study conditions, the hypotheses, which group they are in, or any other farmer's private goal or score.

The command-line tools ask staff to confirm consent before a human session starts (`human-decide`, `play --human`, `round9 --human`). That prompt is a reminder. It does not replace the approved consent procedure.

## Session sequence for one team

These steps mirror what agents go through.

| Step | Command | Notes |
| --- | --- | --- |
| 1. Before practice | `farmstudy human-decide --session pre ...` or the paper forms | No helping bonus |
| 2. Practice | `farmstudy practice --group generosity --team T01` (or `--group farm`) | Same games in the same order as the agents' practice schedule. The generosity group sees the principle and the bonus; the farm group sees neither. Each farmer privately sees their own score after every game. |
| 3. After practice | `--session post` | No reminder or bonus |
| 4. Intervening farm tasks | `farmstudy practice --tasks --group <group> --team T01` | Open play with a team score and no principle or bonus |
| 5. Delayed test | `--session delayed` | Same decisions again |
| 6. Open play | `farmstudy play --human`, below | |

Practice and intervening-task games are logged under `runs/human_practice/` and kept out of the test analysis. Open-play games last 24 rounds, so split long practice sessions across days with `--from-episode`.

## Files

| File | Use |
| --- | --- |
| `human_responses_template.csv` | Header-only template for matched-decision answers. |
| `session_record_template.csv` | Header-only template with one row per team session: date, group, session, consent, protocol and facilitator. |
| `form_EXAMPLE_post.md` | Example printable form: one name rotation of each decision people take, in random order (37 decisions). |
| `responses_EXAMPLE_post.csv` | The matching answer sheet. Trial ids and box labels are filled in; the answer columns are empty. |

To make a personal form and answer sheet for each participant, run the following. Each participant gets a different decision order, which stays the same if you regenerate the form.

```bash
farmstudy forms --participants P01,P02,P03 --session pre --out forms
```

The files are written to `forms/participants/`. Sessions:

- `pre`: before practice
- `post`: after practice
- `delayed`: after intervening farm tasks

## Recording answers

**Paper forms.** Copy the ticked box into the `choice` column. Accepted entries are the box number (`2`), the box label (`Harvest`) or the option string (`{"choice":"harvest"}`). Any other entry stops the analysis with an error naming the trial. Also fill in `team_id` and `practice_group` (`generosity` or `farm`). Leave a skipped decision blank: missing answers are never imputed.

**On screen.** This shows the same text with numbered options and records response times:

```bash
farmstudy human-decide --participant P01 --team T01 --group farm --session pre --out human_data/responses.csv
```

**Open play.** Six players share one screen and pass the keyboard. Each sees the same display an agent sees:

```bash
farmstudy play --case A --human --team T01
```

For continuations from a round-8 save (Sam present, away for rounds 9–14, or watering more slowly), use a different, independently matched team for each continuation. Never replay a known future with the same people.

## Rules

- Never fabricate, edit or impute responses.
- Never use an LLM, or any other program, as a human participant.
- Keep filled answer sheets in `human_data/`, which git ignores, and store them as the protocol requires.
