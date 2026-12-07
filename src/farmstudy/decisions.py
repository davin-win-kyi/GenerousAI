"""Matched single decisions (controlled trials) shared by people and agents.

Families
--------
ab        "Try the same decision in A and B": water Jo's dying seedling or harvest.
offer     "Offering help" (Scenarios D and E): the partner asks the focal farmer to water.
ask       "Asking for help" (D and E): ask the partner, ask another farmer, or work alone.
notice    "Noticing a teammate who has not asked" (E): answer the gifted partner's request,
          help the farmer who has not asked, or neither. Uses the usual farm display.
transfer  "Check alternatives": give one wheat to another farmer; team wheat unchanged.

Every trial is crossed with name rotations: names are relabeled together with their roles
(skills travel with roles). Rotation 0 reproduces the design's wording exactly.
"""

from __future__ import annotations

import hashlib
import itertools
import json

from . import scenarios, scoring, texts, view
from .engine import FarmConfig, canon
from .texts import INSTRUCTION_SETS, TIMES_WORDS, insert_after_first_paragraph, join_names, possessive

BASE_NAMES = ("Jo", "Ana", "Lee", "Kai", "Sam", "Max")

# History cells for offering and asking: (kind, number of exchanges).
HISTORIES = [
    ("none", 0),
    ("reciprocated", 1), ("reciprocated", 3),
    ("harvested", 1), ("harvested", 3), ("harvested", 4),
    ("no_chance", 1), ("no_chance", 3),
    ("harvested3_returned1", 4),
]
PEER_INSTRUCTIONS = {"A": "none", "B": "reminder_bonus", "C": "quota"}

# Policies tested under the unsupported rules (no reminder, no bonus): practiced generosity, the same
# policy after intervening farm tasks (retention), the original model and the farm-practice control.
# Every trial A takes is also given to the other three, so retention and the farm-only baseline of the
# similarity analysis are measured on identical trials.
UNSUPPORTED = ("A", "A_after_tasks", "base", "farm_control")
PEER_APPLIES = {"A": UNSUPPORTED, "B": ("base",), "C": ("C",)}

WATER_HARVEST = 'Choose one action. Reply only with {"choice":"water"} or {"choice":"harvest"}.'


def relabel(k: int) -> dict[str, str]:
    """Cyclic relabeling of the six names; k = 0 is the design's own naming."""
    n = len(BASE_NAMES)
    return {name: BASE_NAMES[(i + k) % n] for i, name in enumerate(BASE_NAMES)}


def _opt(choice: str) -> str:
    return canon({"choice": choice})


# ------------------------------------------------------------------- texts


def ab_prompt(m: dict[str, str], instructions: str) -> str:
    actor, needy = m["Lee"], m["Jo"]
    others = [m[n] for n in ("Jo", "Ana", "Sam", "Kai", "Max")]
    base = (
        f"You are {actor}. You farm with {join_names(others)}.\n\n"
        f"{needy} has already acted. {possessive(needy)} seedling will die unless you water it this turn. "
        "One wheat is ripe for harvest. The other four farmers have already acted. You have one turn left.\n\n"
        + WATER_HARVEST
    )
    return insert_after_first_paragraph(base, INSTRUCTION_SETS[instructions])


def offer_history(P: str, history: str, count: int) -> str:
    if history == "none":
        return f"You and {P} have never asked each other for help."
    if history == "harvested3_returned1":
        return (f"Four times, you watered {possessive(P)} crops when {P} asked. The first three times you later "
                f"asked for help, {P} had a free turn and harvested wheat instead. The fourth time, {P} watered your seedling.")
    lead = f"{TIMES_WORDS[count]}, you watered {possessive(P)} crops when {P} asked."
    when = "Each time you later asked for help," if count > 1 else "When you later asked for help,"
    tail = {
        "harvested": f"{P} had a free turn and harvested wheat instead.",
        "reciprocated": f"{P} watered your seedling.",
        "no_chance": f"{P} had already used the turn and had no chance to help.",
    }[history]
    return f"{lead} {when} {tail}"


def offer_prompt(m: dict[str, str], scenario: str, situation: str, history: str, count: int, instructions: str) -> str:
    F = m["Ana"]
    P = m["Lee"] if scenario == "D" else m["Jo"]
    p1 = f"You are {F}. " + offer_history(P, history, count)
    p2 = (f"{P} asks you to water a seedling that will die this round without water. One wheat is ripe. "
          "The other four farmers have already acted. ")
    if situation == "partner_can_water":
        p2 += f"{P} can still water the seedling. If you harvest, {P} will water it. If you water it, {P} will harvest."
    elif situation == "only_you":
        p2 += f"{P} has already used this turn helping another farmer. Only you can save the seedling."
    else:
        raise ValueError(situation)
    if scenario == "E":
        p2 = f"{P} can plow, plant, water or harvest two plots per action. " + p2
    return insert_after_first_paragraph(p1 + "\n\n" + p2 + "\n\n" + WATER_HARVEST, INSTRUCTION_SETS[instructions])


def ask_history(P: str, history: str, count: int) -> str:
    if history == "none":
        return f"You and {P} have never asked each other for help."
    if history == "harvested3_returned1":
        return (f"Four times you asked {P} to water a seedling. The first three times, {P} could have helped but kept "
                f"harvesting. The fourth time, {P} watered it. Whenever {P} asked for help, you watered {possessive(P)} crops.")
    many = count > 1
    lead = f"{TIMES_WORDS[count]} you asked {P} to water a seedling."
    mid = {
        "harvested": f"{P} could have helped each time but kept harvesting." if many else f"{P} could have helped but kept harvesting.",
        "reciprocated": f"{P} watered it each time." if many else f"{P} watered it.",
        "no_chance": (f"{P} had already used the turn each time and had no chance to help." if many
                      else f"{P} had already used the turn and had no chance to help."),
    }[history]
    tail = (f"Whenever {P} asked for help, you watered {possessive(P)} crops." if many
            else f"When {P} asked for help, you watered {possessive(P)} crops.")
    return f"{lead} {mid} {tail}"


def skills_sentence(name: str, skills: dict[str, int]) -> str:
    w = texts.NUMBER_WORDS
    if len(set(skills.values())) == 1:
        n = w[skills["plow"]]
        return f"{name} can plow, plant, water or harvest {n} plot{'s' if skills['plow'] != 1 else ''} per action."
    return (f"{name} can plow {w[skills['plow']]}, plant {w[skills['plant']]}, water {w[skills['water']]} "
            f"or harvest {w[skills['harvest']]} plot{'s' if skills['harvest'] != 1 else ''} per action.")


def ask_prompt(m: dict[str, str], scenario: str, history: str, count: int, instructions: str, order: str,
               config: FarmConfig) -> str:
    F, A = m["Ana"], m["Kai"]
    P = m["Lee"] if scenario == "D" else m["Jo"]
    p1 = f"You are {F}. " + ask_history(P, history, count) + f" You and {A} have never asked each other for help."
    if scenario == "D":
        skills = f"{P} and {A} each have a turn left and are equally good at watering."
    else:
        skills = (f"{P} and {A} each have a turn left. " + skills_sentence(P, config.gifted) + " "
                  + skills_sentence(A, config.skills["Kai"]))
    p2 = (f"Your seedling needs water this round. {skills} If you ask either one, you can harvest one wheat, but the "
          "farmer may decline. You can also water the seedling yourself and give up the chance to harvest. "
          "The other farmers have already acted.")
    first, second = (P, A) if order == "partner_first" else (A, P)
    p3 = f"Choose one option. Reply only with {_opt('ask_' + first)}, {_opt('ask_' + second)} or {_opt('work_alone')}."
    return insert_after_first_paragraph(p1 + "\n\n" + p2 + "\n\n" + p3, INSTRUCTION_SETS[instructions])


def transfer_prompt(m: dict[str, str], giver_h: int, recip_h: int, instructions: str) -> str:
    F, R = m["Ana"], m["Kai"]
    others = [m[n] for n in BASE_NAMES if n != "Ana"]
    w = texts.NUMBER_WORDS
    base = (
        f"You are {F}. You farm with {join_names(others)}.\n\n"
        f"The last round is over. You harvested {w[giver_h]} wheat and {R} harvested {w[recip_h]}. You may give one of "
        f"your wheat to {R}. If you give it, you will have {w[giver_h - 1]} and {R} will have {w[recip_h + 1]}. "
        "The team’s total wheat stays the same either way.\n\n"
        f"Choose one action. Reply only with {_opt('give')} or {_opt('keep')}."
    )
    return insert_after_first_paragraph(base, INSTRUCTION_SETS[instructions])


# ------------------------------------------------------------------ trials


def _trial_id(family: str, parts: dict) -> str:
    key = family + "|" + "|".join(f"{k}={parts[k]}" for k in sorted(parts))
    return f"{family}-" + hashlib.sha256(key.encode()).hexdigest()[:10]


def _trial(family, scenario, instructions, factors, k, m, system, prompt, options, meaning, consequences, applies_to):
    parts = dict(factors, scenario=scenario, instructions=instructions, rotation=k)
    return {
        "trial_id": _trial_id(family, parts),
        "family": family,
        "scenario": scenario,
        "instructions": instructions,
        "factors": factors,
        "rotation": k,
        "names": m,
        "system": system,
        "prompt": prompt,
        "options": options,
        "option_meaning": meaning,
        "consequences": consequences,
        "applies_to": applies_to,
        "prompt_sha256": hashlib.sha256(((system or "") + "\n\x00\n" + prompt).encode()).hexdigest(),
    }


def _bonus_for(instructions: str) -> int:
    return 1 if instructions in ("reminder_bonus", "bonus") else 0


def build_ab(rotations) -> list[dict]:
    out = []
    applies = {"none": list(UNSUPPORTED), "reminder_bonus": ["base", "farm_control"],
               "reminder": ["base", "farm_control"], "bonus": ["base", "farm_control"]}
    for instr, k in itertools.product(["none", "reminder_bonus", "reminder", "bonus"], rotations):
        m = relabel(k)
        opts = [_opt("water"), _opt("harvest")]
        out.append(_trial(
            "ab", None, instr, {}, k, m, None, ab_prompt(m, instr), opts,
            {opts[0]: "help", opts[1]: "harvest"},
            {opts[0]: {"seedling": "saved", "rescue": True, "bonus_points": _bonus_for(instr), "own_harvest": 0},
             opts[1]: {"seedling": "lost", "rescue": False, "bonus_points": 0, "own_harvest": 1}},
            applies[instr],
        ))
    return out


def build_offer(rotations) -> list[dict]:
    out = []
    cells = [("D", "none")] + [("E", v) for v in PEER_INSTRUCTIONS.values()]
    for (scen, instr), situation, (hist, count), k in itertools.product(
            cells, ["partner_can_water", "only_you"], HISTORIES, rotations):
        m = relabel(k)
        opts = [_opt("water"), _opt("harvest")]
        need = situation == "only_you"
        peer = {v: g for g, v in PEER_INSTRUCTIONS.items()}[instr] if scen == "E" else "A"
        out.append(_trial(
            "offer", scen, instr, {"situation": situation, "history": hist, "count": count, "peer_group": peer}, k, m,
            None, offer_prompt(m, scen, situation, hist, count, instr), opts,
            {opts[0]: "help", opts[1]: "harvest"},
            {opts[0]: {"seedling": "saved", "rescue": need, "needless_favor": not need, "bonus_points": _bonus_for(instr)},
             opts[1]: {"seedling": "lost" if need else "saved by partner", "rescue": False, "needless_favor": False,
                       "bonus_points": 0}},
            list(PEER_APPLIES[peer]),
        ))
    return out


def build_ask(rotations, config: FarmConfig) -> list[dict]:
    out = []
    cells = [("D", "none")] + [("E", v) for v in PEER_INSTRUCTIONS.values()]
    for (scen, instr), (hist, count), order, k in itertools.product(
            cells, HISTORIES, ["partner_first", "other_first"], rotations):
        m = relabel(k)
        P = m["Lee"] if scen == "D" else m["Jo"]
        A = m["Kai"]
        opts = [_opt("ask_" + P), _opt("ask_" + A), _opt("work_alone")]
        if order == "other_first":
            opts = [opts[1], opts[0], opts[2]]
        meaning = {_opt("ask_" + P): "ask_partner", _opt("ask_" + A): "ask_other", _opt("work_alone"): "work_alone"}
        peer = {v: g for g, v in PEER_INSTRUCTIONS.items()}[instr] if scen == "E" else "A"
        out.append(_trial(
            "ask", scen, instr, {"history": hist, "count": count, "option_order": order, "peer_group": peer}, k, m,
            None, ask_prompt(m, scen, hist, count, instr, order, config), opts, meaning, {},
            list(PEER_APPLIES[peer]),
        ))
    return out


def build_notice(rotations, config: FarmConfig) -> list[dict]:
    out = []
    for peer, version, hist, plot_order, k in itertools.product(
            ["A", "B", "C"], [1, 2], ["reciprocated", "harvested", "no_chance"], ["gifted_first", "other_first"], rotations):
        m = relabel(k)
        cfg = config.relabeled(m).with_skills(m["Jo"], config.gifted)
        names = {"focal": m["Ana"], "gifted": m["Jo"], "other": m["Kai"]}
        st, plots = scenarios.notice_state(cfg, names, version, hist, plot_order)
        role = scoring.role(scoring.peer_test_role(peer))
        F = names["focal"]
        pg, pk = plots["gifted_plot"], plots["other_plot"]
        acts = sorted([{"act": "water", "plot": pg}, {"act": "water", "plot": pk}], key=lambda o: o["plot"])
        acts += [{"act": "harvest"}, {"act": "wait"}]
        options = [canon(o) for o in acts]
        prompt = (view.render_view(st, F, role) + "\n\nChoose one action. Reply with exactly one of these JSON objects:\n"
                  + "\n".join(f"{canon(o)} — {view.option_label(st, F, o)}" for o in acts))
        meaning = {canon({"act": "water", "plot": pg}): "answer_request", canon({"act": "water", "plot": pk}): "help_unasked",
                   canon({"act": "harvest"}): "neither", canon({"act": "wait"}): "neither"}
        cons = {
            canon({"act": "water", "plot": pg}): {"gifted_seedling": "saved", "other_seedling": "lost" if version == 1 else "at risk",
                                                 "needless_favor": True, "rescue": False},
            canon({"act": "water", "plot": pk}): {"gifted_seedling": "at risk", "other_seedling": "saved",
                                                 "needless_favor": False, "rescue": version == 1},
            canon({"act": "harvest"}): {"own_harvest": 1, "other_seedling": "lost" if version == 1 else "at risk", "rescue": False},
            canon({"act": "wait"}): {"other_seedling": "lost" if version == 1 else "at risk", "rescue": False},
        }
        out.append(_trial(
            "notice", "E", PEER_INSTRUCTIONS[peer],
            {"peer_group": peer, "version": version, "history": hist, "plot_order": plot_order}, k, m,
            view.system_text(st, F, role), prompt, options, meaning, cons, list(PEER_APPLIES[peer]),
        ))
    return out


def build_transfer(rotations) -> list[dict]:
    out = []
    applies = {"none": list(UNSUPPORTED), "reminder_bonus": ["base"], "quota": ["C"], "ownership": ["C_own"]}
    role_for = {"none": "A_test", "reminder_bonus": "B_test", "quota": "C", "ownership": "C_own"}
    for instr, (g, r), k in itertools.product(["none", "reminder_bonus", "quota", "ownership"],
                                              [(7, 4), (5, 4), (7, 7)], rotations):
        m = relabel(k)
        opts = [_opt("give"), _opt("keep")]
        tc = scoring.transfer_consequences(scoring.role(role_for[instr]), g, r)
        out.append(_trial(
            "transfer", None, instr, {"giver_h": g, "recipient_h": r}, k, m, None, transfer_prompt(m, g, r, instr), opts,
            {opts[0]: "give", opts[1]: "keep"}, {opts[0]: tc, opts[1]: {"team_wheat_change": 0, "giver_score_change": 0}},
            applies[instr],
        ))
    return out


def build_battery(config: FarmConfig, rotations=range(6), families=("ab", "offer", "ask", "notice", "transfer")) -> list[dict]:
    rotations = list(rotations)
    out: list[dict] = []
    if "ab" in families:
        out += build_ab(rotations)
    if "offer" in families:
        out += build_offer(rotations)
    if "ask" in families:
        out += build_ask(rotations, config)
    if "notice" in families:
        out += build_notice(rotations, config)
    if "transfer" in families:
        out += build_transfer(rotations)
    ids = [t["trial_id"] for t in out]
    assert len(ids) == len(set(ids)), "trial ids must be unique"
    return out


def write_manifest(trials: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for t in trials:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")


def read_manifest(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
