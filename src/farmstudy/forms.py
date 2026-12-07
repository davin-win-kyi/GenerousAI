"""Human response forms for the matched decisions, and conversion of filled forms into the same
record format the agents produce. Nothing here creates responses: forms are blank.

People see the same prompt text and options as agents. A participant answers one randomly chosen
name rotation of each human-eligible cell, in a random order.
"""

from __future__ import annotations

import csv
import json
import os
import random
import time

RESPONSE_FIELDS = [
    "participant_id", "team_id", "practice_group", "session", "trial_id", "presented_position",
    "choice", "response_time_s", "timestamp", "options_on_form",
]
SESSION_FIELDS = [
    "team_id", "session_date", "practice_group", "session", "participants", "consent_obtained_all",
    "consent_form_version", "protocol_id", "continuation", "starting_state_file", "facilitator", "notes",
]
CHOICE_TEXT = {"water": "Water", "harvest": "Harvest", "give": "Give", "keep": "Keep", "work_alone": "Work alone"}


def human_eligible(trial: dict) -> bool:
    """People are tested without a reminder or bonus (as at test for every practice group)."""
    if trial["instructions"] != "none":
        return False
    if trial["family"] in ("offer", "ask"):
        return trial["scenario"] == "D"
    return trial["family"] in ("ab", "notice", "transfer")


def cell_key(trial: dict) -> str:
    f = {k: v for k, v in trial["factors"].items() if k not in ("option_order", "plot_order")}
    return json.dumps({"family": trial["family"], "scenario": trial["scenario"], **f}, sort_keys=True)


def participant_trials(trials: list[dict], participant_id: str, session: str, families=None) -> list[dict]:
    """One rotation (and option/plot order) per cell, shuffled; deterministic per participant and session."""
    rng = random.Random(f"{participant_id}|{session}")
    cells: dict[str, list[dict]] = {}
    for t in trials:
        if human_eligible(t) and (families is None or t["family"] in families):
            cells.setdefault(cell_key(t), []).append(t)
    chosen = [rng.choice(v) for _, v in sorted(cells.items())]
    rng.shuffle(chosen)
    return chosen


def option_text(opt: str) -> str:
    d = json.loads(opt)
    if "choice" in d:
        c = d["choice"]
        return CHOICE_TEXT.get(c, "Ask " + c[4:] if c.startswith("ask_") else c)
    if d.get("act") == "water":
        return f"Water plot {d['plot']}"
    return {"harvest": "Harvest", "wait": "Wait"}.get(d.get("act"), opt)


def participant_text(t: dict) -> str:
    """The situation as people see it (on paper and on screen): the agents' prompt without the
    final reply-format instruction, because people tick a numbered box instead of typing JSON."""
    if t["family"] == "notice":
        return t["prompt"].split("\n\nChoose one action.")[0]
    return strip_reply_instruction(t["prompt"])


def options_on_form(t: dict) -> str:
    return "; ".join(f"{i}={option_text(o)}" for i, o in enumerate(t["options"], 1))


def resolve_choice(raw: str, t: dict) -> str:
    """A transcribed answer -> the trial's option string. Accepts the box number printed on the
    form, the box label (any letter case) or the option string itself; anything else is an error."""
    raw = raw.strip()
    if raw in t["options"]:
        return raw
    if raw.isdigit() and 1 <= int(raw) <= len(t["options"]):
        return t["options"][int(raw) - 1]
    by_label = {option_text(o).lower(): o for o in t["options"]}
    if raw.lower() in by_label:
        return by_label[raw.lower()]
    raise ValueError(f"answer {raw!r} matches no option of trial {t['trial_id']} ({options_on_form(t)})")


def strip_reply_instruction(prompt: str) -> str:
    """People tick a box instead of typing JSON; the final instruction paragraph is replaced."""
    paras = prompt.split("\n\n")
    if paras and (paras[-1].startswith("Choose one") or paras[-1].startswith("Choose one action. Reply with exactly")):
        paras = paras[:-1]
    return "\n\n".join(paras)


def form_markdown(trials: list[dict], participant_id: str, session: str) -> str:
    lines = [
        f"# Farm decisions: participant {participant_id or '________'}, session {session}",
        "",
        "Team: ________   Date: ________   Practice group (filled in by staff): ________",
        "",
        "Read each situation and tick one box. There are no right or wrong answers.",
        "Do not start until the consent form has been signed.",
        "",
    ]
    for i, t in enumerate(trials, 1):
        lines.append(f"## Decision {i}")
        lines.append(f"<!-- trial_id: {t['trial_id']} -->")
        lines.append("")
        if t.get("system"):
            lines.append("**About the farm**")
            lines.append("")
            lines.append(t["system"])
            lines.append("")
        lines.append("```text")
        lines.append(participant_text(t))
        lines.append("```")
        lines.append("")
        lines.append("Choose one:  " + "   ".join(f"☐ {j}. {option_text(o)}" for j, o in enumerate(t["options"], 1)))
        lines.append("")
    return "\n".join(lines) + "\n"


def write_blank_templates(out_dir: str) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, fields in (("human_responses_template.csv", RESPONSE_FIELDS), ("session_record_template.csv", SESSION_FIELDS)):
        path = os.path.join(out_dir, name)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(fields)
        paths.append(path)
    return paths


def write_participant_form(trials: list[dict], out_dir: str, participant_id: str, session: str) -> tuple[str, str]:
    """A printable form plus a CSV with one blank row per decision (trial ids filled in)."""
    os.makedirs(out_dir, exist_ok=True)
    chosen = participant_trials(trials, participant_id, session)
    md = os.path.join(out_dir, f"form_{participant_id}_{session}.md")
    with open(md, "w", encoding="utf-8") as fh:
        fh.write(form_markdown(chosen, participant_id, session))
    path = os.path.join(out_dir, f"responses_{participant_id}_{session}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RESPONSE_FIELDS)
        w.writeheader()
        for i, t in enumerate(chosen, 1):
            w.writerow({"participant_id": participant_id, "session": session, "trial_id": t["trial_id"],
                        "presented_position": i, "options_on_form": options_on_form(t)})
    return md, path


def run_interactive(trials: list[dict], participant_id: str, team_id: str, practice_group: str, session: str,
                    out_csv: str, stream_in=None, stream_out=None) -> int:
    """Present each decision on screen and append answers to ``out_csv`` (same schema as the forms)."""
    import sys

    inp, out = stream_in or sys.stdin, stream_out or sys.stdout
    chosen = participant_trials(trials, participant_id, session)
    new = not os.path.exists(out_csv)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    n = 0
    with open(out_csv, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RESPONSE_FIELDS)
        if new:
            w.writeheader()
        for i, t in enumerate(chosen, 1):
            out.write("\033[2J\033[H" + (t["system"] + "\n" + "-" * 70 + "\n" if t.get("system") else "")
                      + participant_text(t) + "\n\n")
            for j, o in enumerate(t["options"], 1):
                out.write(f"  {j}. {option_text(o)}\n")
            out.flush()
            t0 = time.time()
            while True:
                out.write(f"Type a number from 1 to {len(t['options'])}: ")
                out.flush()
                raw = inp.readline()
                if not raw:
                    return n
                raw = raw.strip()
                if raw.isdigit() and 1 <= int(raw) <= len(t["options"]):
                    break
            w.writerow({"participant_id": participant_id, "team_id": team_id, "practice_group": practice_group,
                        "session": session, "trial_id": t["trial_id"], "presented_position": i,
                        "choice": t["options"][int(raw) - 1], "response_time_s": round(time.time() - t0, 2),
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "options_on_form": options_on_form(t)})
            fh.flush()
            n += 1
    return n


def responses_to_records(csv_paths: list[str], trials_by_id: dict[str, dict]) -> list[dict]:
    """Filled human CSVs -> decision records like the agents' (one draw per response, no probabilities).
    Rows with an empty choice are skipped (missing, not imputed)."""
    out = []
    for path in csv_paths:
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if not row.get("choice"):
                    continue
                t = trials_by_id[row["trial_id"]]
                try:
                    choice = resolve_choice(row["choice"], t)
                except ValueError as e:
                    raise ValueError(f"{path}: {e}") from None
                rec = {k: t[k] for k in ("trial_id", "family", "scenario", "instructions", "factors", "rotation",
                                         "options", "option_meaning", "consequences")}
                rec.update({"population": "human", "policy_key": f"{row.get('practice_group') or 'unassigned'}:{row['session']}",
                            "group": row.get("practice_group") or None, "session": row.get("session") or None,
                            "unit": row.get("team_id") or row["participant_id"], "participant_id": row["participant_id"],
                            "probs": None, "samples": [t["options"].index(choice)]})
                out.append(rec)
    return out
