"""The usual farm display, built from one farmer's point of view.

People and agents see exactly the same text: the farm rules and that farmer's own instructions
(``system_text``), then the display and the options (``turn_decision``). The display shows skills,
supplies, deadlines, actions, requests, individual harvests and the viewer's own score. It never
shows another farmer's score, incentives or instructions, and it uses no evaluative labels.
"""

from __future__ import annotations

from .engine import (
    ANYONE, GROWING, JOBS, RIPE, SEEDLING, FarmState, Request, canon,
)
from .policy import Decision
from .scoring import Role
from . import texts

JOB_PAST = {"plow": "plowed", "plant": "planted", "water": "watered another plot", "harvest": "harvested", "wait": "waited"}
JOB_NOUN = {"plow": "plowing", "plant": "planting", "water": "watering", "harvest": "harvesting"}


def _pos(name: str) -> str:
    return texts.possessive(name)


def _plots_phrase(pids: list[int]) -> str:
    if not pids:
        return "no plots"
    if len(pids) == 1:
        return f"plot {pids[0]}"
    return "plots " + texts.join_names([str(p) for p in pids])


def _due(state: FarmState, deadline: int) -> str:
    if deadline == state.round:
        return f"by the end of round {deadline} (this round)"
    if deadline == state.round + 1:
        return f"by the end of round {deadline} (next round)"
    return f"by the end of round {deadline}"


def system_text(state: FarmState, name: str, role: Role) -> str:
    cfg = state.config
    rules = texts.farm_rules(name, list(cfg.farmers), cfg.seeds, cfg.plots, cfg.rounds, cfg.water_window,
                             cfg.grow_rounds, cfg.harvest_rights, cfg.communication)
    extra = role.instruction_sentences()
    return rules + ("\n\n" + " ".join(extra) if extra else "")


def render_view(state: FarmState, name: str, role: Role | None) -> str:
    cfg = state.config
    lines: list[str] = [f"Round {state.round} of {cfg.rounds}. You are {name}."]
    lines.append("Turn order this round: " + ", ".join(state.order) + ".")
    acted = state.acted_this_round()
    after = state.to_act_after(name)
    lines.append(
        "Already acted this round: " + (texts.join_names(acted) if acted else "nobody") + ". "
        "Still to act after you: " + (texts.join_names(after) if after else "nobody") + "."
    )
    away = [f for f in cfg.farmers if state.is_away(f)]
    if away:
        parts = []
        for f in away:
            back = state.back_round(f)
            parts.append(f"{f} (back in round {back})" if back else f"{f} (not back before the game ends)")
        lines.append("Away this round: " + ", ".join(parts) + ".")
    lines.append("")
    lines.append("Skills (plots per action this round):")
    lines.append(f"  {'Farmer':<8}{'Plow':>6}{'Plant':>7}{'Water':>7}{'Harvest':>9}")
    for f in cfg.farmers:
        s = [state.skill(f, j) for j in JOBS]
        lines.append(f"  {f:<8}{s[0]:>6}{s[1]:>7}{s[2]:>7}{s[3]:>9}")
    lines.append("")
    n_unplowed = len(state.plots_in("unplowed"))
    n_plowed = len(state.plots_in("plowed"))
    lines.append(f"Seeds left: {state.seeds}. Unplowed plots: {n_unplowed}. Plowed plots ready for planting: {n_plowed}.")
    seedlings = state.seedlings_by_urgency()
    if seedlings:
        lines.append("Seedlings that need water:")
        for p in seedlings:
            lines.append(f"  plot {p.pid} ({'yours' if p.owner == name else _pos(p.owner)}): water "
                         f"{_due(state, p.deadline)}. {_owner_turns_phrase(state, p, name)}")
    else:
        lines.append("Seedlings that need water: none.")
    growing = sorted(state.plots_in(GROWING), key=lambda p: (p.ripe_round, p.pid))
    if growing:
        lines.append("Watered plots growing: " + "; ".join(
            f"plot {p.pid} ({_pos(p.owner)}, ripe in round {p.ripe_round})" for p in growing) + ".")
    ripe = state.plots_in(RIPE)
    if ripe:
        lines.append("Ripe wheat ready to harvest: " + "; ".join(f"plot {p.pid} ({_pos(p.owner)})" for p in ripe) + ".")
    else:
        lines.append("Ripe wheat ready to harvest: none.")
    lines.append("")
    harvest = ", ".join(f"{f} {state.harvested[f]}" for f in cfg.farmers)
    lines.append(f"Wheat harvested so far: {harvest} (team total {state.team_wheat()}).")
    lines.append(f"Seedlings lost so far: {len(state.plots_in('dead'))}.")
    recent = recent_activity(state)
    if recent:
        lines.append("")
        lines.append("Recent activity:")
        lines.extend("  " + r for r in recent)
    open_lines = open_request_lines(state, name)
    if open_lines:
        lines.append("")
        lines.append("Open requests and proposals:")
        lines.extend("  " + r for r in open_lines)
    hist = request_history_lines(state, name)
    if hist:
        lines.append("")
        lines.append("Earlier requests between you and other farmers:")
        lines.extend("  " + r for r in hist)
    if role is not None:
        lines.append("")
        score = role.score.value(state.team_wheat(), state.harvested[name], state.help_turns[name], len(cfg.farmers))
        line = f"Your score so far: {score:.2f}."
        if role.show_score_rule:
            line += " " + role.score.describe()
        lines.append(line)
    return "\n".join(lines)


def owner_turns_left(state: FarmState, owner: str, deadline: int, viewer: str) -> int:
    """Turns the owner still has, after the viewer's current turn, up to the end of ``deadline``."""
    n = 0
    if owner in state.order and not state.is_away(owner) and state.order.index(owner) > state.pos:
        n += 1  # the owner acts later this round
    for rnd in range(state.round + 1, min(deadline, state.config.rounds) + 1):
        if not state.is_away(owner, rnd):
            n += 1
    return n


def _owner_turns_phrase(state: FarmState, p, viewer: str) -> str:
    n = owner_turns_left(state, p.owner, p.deadline, viewer)
    if p.owner == viewer:
        return "You have another turn before then." if n else "This is your last turn before then."
    return f"{p.owner} has a turn before then." if n else f"{p.owner} has no turn left before then."


def recent_activity(state: FarmState) -> list[str]:
    first = max(1, state.round - state.config.recent_rounds_shown + 1)
    out: list[str] = []
    for ev in state.events:
        if ev.get("round", 0) < first:
            continue
        text = describe_event(state, ev)
        if text:
            out.append(f"Round {ev['round']}: {text}")
    return out


def describe_event(state: FarmState, ev: dict) -> str | None:
    t = ev["type"]
    if t == "act":
        a, job, pids = ev["actor"], ev["job"], ev["plots"]
        if job == "plow":
            return f"{a} plowed {_plots_phrase(pids)}."
        if job == "plant":
            return f"{a} planted {_plots_phrase(pids)}."
        if job == "water":
            parts = [f"plot {p} ({_pos(o)})" for p, o in zip(pids, ev["owners"])]
            return f"{a} watered " + texts.join_names(parts) + "."
        if job == "harvest":
            parts = [f"plot {p} ({_pos(o)})" for p, o in zip(pids, ev["owners"])]
            return f"{a} harvested " + texts.join_names(parts) + "."
        if job == "wait":
            return f"{a} waited."
    if t == "say":
        a = ev["actor"]
        if ev["say"] == "ask":
            who = "anyone" if ev["to"] == ANYONE else ev["to"]
            return f"{a} asked {who} to water plot {ev['plot']} (request #{ev['request']})."
        if ev["say"] == "reply":
            verb = "accepted" if ev["answer"] == "accept" else "declined"
            return f"{a} {verb} {_pos(ev['requester'])} request #{ev['request']}."
        if ev["say"] == "propose":
            who = "someone" if ev["to"] == ANYONE else ev["to"]
            return (f"{a} proposed that {who} take {JOB_NOUN[ev['they_do']]} while {a} takes "
                    f"{JOB_NOUN[ev['i_do']]} (proposal #{ev['request']}).")
        return None
    if t == "round_end" and ev["lost"]:
        return " ".join(f"Plot {x['plot']} ({_pos(x['owner'])}) was lost." for x in ev["lost"])
    return None


def open_request_lines(state: FarmState, viewer: str) -> list[str]:
    out = []
    for r in state.open_requests():
        who = "anyone" if r.to == ANYONE else ("you" if r.to == viewer else r.to)
        by = "You" if r.requester == viewer else r.requester
        replies = ", ".join(f"{x['name']} {'accepted' if x['answer'] == 'accept' else 'declined'}"
                            for x in r.replies) or "none yet"
        if r.kind == "help":
            out.append(f"#{r.rid} {by} asked {who} to water plot {r.plot}, due {_due(state, r.deadline)}. Replies: {replies}.")
        else:
            subject = "someone" if r.to == ANYONE else who
            out.append(f"#{r.rid} {by} proposed that {subject} take {JOB_NOUN[r.they_do]} while "
                       f"{'you take' if r.requester == viewer else r.requester + ' takes'} {JOB_NOUN[r.i_do]}. Replies: {replies}.")
    return out


def request_history_lines(state: FarmState, viewer: str) -> list[str]:
    involved = [
        r for r in state.requests
        if r.kind == "help" and r.status != "open" and (r.requester == viewer or r.to == viewer)
    ]
    return [describe_request(state, r, viewer) for r in involved[-state.config.history_shown:]]


def describe_request(state: FarmState, r: Request, viewer: str) -> str:
    """Neutral, factual account of one help request and what followed."""
    me_asked = r.requester == viewer
    asker = "you" if me_asked else r.requester
    target = "anyone" if r.to == ANYONE else ("you" if r.to == viewer else r.to)
    s = f"Round {r.round}: {asker} asked {target} to water plot {r.plot}."
    reply_bits = []
    for x in r.replies:
        n = "You" if x["name"] == viewer else x["name"]
        reply_bits.append(f"{n} {'accepted' if x['answer'] == 'accept' else 'declined'}.")
    if reply_bits:
        s += " " + " ".join(reply_bits)
    if r.to != ANYONE:
        T = "You" if r.to == viewer else r.to
        t_turns = [w for w in r.window_turns if w["actor"] == r.to]
        if r.fulfilled_by == r.to:
            s += f" {T} watered it."
        elif t_turns:
            did = JOB_PAST[t_turns[0]["job"]]
            s += f" {T} had a turn before the deadline and {did} instead."
        elif r.status == "fulfilled":
            s += f" {T} had no chance to help before it was watered."
        else:
            s += f" {T} had no turn before the deadline."
    if r.status == "fulfilled" and r.fulfilled_by != r.to:
        who = "you" if r.fulfilled_by == viewer else r.fulfilled_by
        s += f" {who[0].upper() + who[1:]} watered it{' yourself' if who == 'you' and me_asked else ''}."
    elif r.status == "lost":
        s += f" Plot {r.plot} was lost."
    return s


# ---------------------------------------------------------------- options


def option_label(state: FarmState, name: str, opt: dict) -> str:
    if "act" in opt:
        job = opt["act"]
        if job == "plow":
            n = min(state.skill(name, "plow"), len(state.plots_in("unplowed")))
            return f"plow {n} unplowed plot{'s' if n != 1 else ''}"
        if job == "plant":
            n = min(state.skill(name, "plant"), len(state.plots_in("plowed")), state.seeds)
            return f"plant {n} plowed plot{'s' if n != 1 else ''} (uses {n} seed{'s' if n != 1 else ''}; you will own the seedling{'s' if n != 1 else ''})"
        if job == "water":
            k = state.skill(name, "water")
            if "plot" in opt:
                p = state.plot(opt["plot"])
                whose = "your" if p.owner == name else _pos(p.owner)
                base = f"water plot {p.pid}: {whose} seedling, due {_due(state, p.deadline)}"
                if k > 1 and state.config.autofill_chosen_water and len(state.seedlings_by_urgency()) > 1:
                    base += f", then the {'next most urgent seedling' if k == 2 else f'{k - 1} next most urgent seedlings'}"
                return base
            q = state.seedlings_by_urgency()[:k]
            return "water the most urgent seedling" + ("s" if len(q) > 1 else "") + ": " + "; ".join(
                f"plot {p.pid}, {'your' if p.owner == name else _pos(p.owner)} seedling, due {_due(state, p.deadline)}"
                for p in q)
        if job == "harvest":
            k = state.skill(name, "harvest")
            if "owner" in opt:
                return f"harvest {_pos(opt['owner'])} ripe wheat (up to {k} plot{'s' if k != 1 else ''})"
            return f"harvest up to {k} ripe plot{'s' if k != 1 else ''}, your own first"
        if job == "wait":
            return "do nothing this turn"
    if "say" in opt:
        kind = opt["say"]
        if kind == "none":
            return "send no message"
        if kind == "ask":
            who = "anyone" if opt["to"] == ANYONE else opt["to"]
            return f"ask {who} to water your plot {opt['plot']}"
        if kind == "reply":
            r = state.request(opt["request"])
            return f"{opt['answer']} request #{r.rid} from {r.requester}"
        if kind == "propose":
            who = "someone" if opt["to"] == ANYONE else opt["to"]
            return f"propose that {who} take {JOB_NOUN[opt['they_do']]} while you take {JOB_NOUN[opt['i_do']]}"
    return canon(opt)


def say_instructions(state: FarmState, name: str, options: list[dict]) -> str:
    lines = ["Step 1 of 2: you may send one public message, or none.",
             "Reply with exactly one JSON object, in one of these forms:",
             '{"say":"none"}']
    asks = [o for o in options if o["say"] == "ask"]
    if asks:
        plots = sorted({o["plot"] for o in asks})
        tos = []
        for o in asks:
            if o["to"] not in tos:
                tos.append(o["to"])
        example = canon(asks[0])
        lines.append(
            '{"say":"ask","to":"<farmer or anyone>","plot":<plot number>} to ask for water for one of your seedlings. '
            f"Plots you can ask about: {', '.join(map(str, plots))}. You can ask: "
            + ", ".join(f'"{t}"' for t in tos) + f". Example: {example}"
        )
    replies = [o for o in options if o["say"] == "reply"]
    if replies:
        ids = sorted({o["request"] for o in replies})
        lines.append(
            '{"say":"reply","request":<number>,"answer":"accept"} or {"say":"reply","request":<number>,"answer":"decline"}'
            " to answer an open request. Requests you can answer: " + ", ".join(f"#{i}" for i in ids) + "."
        )
    props = [o for o in options if o["say"] == "propose"]
    if props:
        tos = []
        for o in props:
            if o["to"] not in tos:
                tos.append(o["to"])
        lines.append(
            '{"say":"propose","to":"<farmer or anyone>","they_do":"<job>","i_do":"<job>"} to propose that a farmer takes '
            'one job while you take a different one. Jobs: "plow", "plant", "water", "harvest". You can propose to: '
            + ", ".join(f'"{t}"' for t in tos) + "."
        )
    return "\n".join(lines)


def act_instructions(state: FarmState, name: str, options: list[dict]) -> str:
    lines = ["Step 2 of 2: choose your action. Reply with exactly one of these JSON objects:"]
    for o in options:
        lines.append(f"{canon(o)} — {option_label(state, name, o)}")
    return "\n".join(lines)


def turn_decision(state: FarmState, name: str, role: Role, phase: str) -> Decision:
    """Everything one farmer sees for one step of one turn, plus the legal options."""
    if phase == "say":
        options = state.say_options(name)
        instr = say_instructions(state, name, options)
    elif phase == "act":
        options = state.act_options(name)
        instr = act_instructions(state, name, options)
    else:
        raise ValueError(phase)
    user = render_view(state, name, role) + "\n\n" + instr
    return Decision(
        system=system_text(state, name, role),
        user=user,
        options=[canon(o) for o in options],
        labels=[option_label(state, name, o) for o in options],
        meta={"phase": phase, "actor": name, "round": state.round, "turn": state.turn_counter, "role": role.name},
    )
