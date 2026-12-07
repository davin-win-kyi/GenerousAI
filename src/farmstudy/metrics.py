"""Outcome measures for open play and matched decisions.

Open play is analysed by replaying each logged game through the engine, so every measure is
computed from the actual state at each decision:

* rescue: the farmer waters another farmer's seedling on its last round when no other present
  farmer acts later in that round (the crop would have failed without this intervention).
  Rate = rescues / feasible urgent needs. Denominators are kept; a zero denominator gives None.
* needless favor: someone other than the requester waters the seedling of a request made while
  the requester still had a turn before the deadline (an unnecessary request).
* return favor: after X waters Y's seedling, Y later waters one of X's seedlings. Counted only
  when Y later had a turn while X had an unwatered seedling; otherwise not applicable.
* partner choice: after a request to T is resolved, the requester's next decision while owning
  an unwatered seedling: ask T again, ask someone else, ask anyone, water it alone, or none.
  If no such decision occurs the choice is unresolved (never imputed).
* unprompted help counts only plots the farmer chose; automatic watering is excluded.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict

from .engine import ANYONE, SEEDLING, FarmState

PHASES = ((1, 8), (9, 14), (15, 24))


def rate(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


# --------------------------------------------------------------- loading


def split_log(records: list[dict]) -> dict:
    ep = {"header": None, "decisions": [], "events": [], "requests": [], "summary": None}
    for r in records:
        t = r["type"]
        if t == "episode":
            ep["header"] = r
        elif t == "decision":
            ep["decisions"].append(r)
        elif t == "event":
            ep["events"].append(r["event"])
        elif t == "request":
            ep["requests"].append(r)
        elif t == "summary":
            ep["summary"] = r
    return ep


def replay(ep: dict):
    """Yield (state_before, decision_record) for every decision, re-applying logged choices."""
    init = ep["header"].get("initial_state")
    if init is None:
        raise ValueError("episode log has no initial_state; re-run with a log path to enable replay")
    state = FarmState.from_dict(init)
    for d in ep["decisions"]:
        if state.done:
            break
        assert state.current_actor() == d["actor"], "log and replay disagree"
        yield state, d
        opt = json.loads(d["chosen"])
        if d["phase"] == "say":
            state.apply_say(d["actor"], opt)
        else:
            state.apply_act(d["actor"], opt)
    return state


# ---------------------------------------------------------- team outcomes


def team_outcomes(ep: dict) -> dict:
    s = ep["summary"]
    farmers = list(s["harvested"])
    roles = {f: s["scores"][f]["role"] for f in farmers}
    quota_roles = {"C", "E_personal_C"}
    return {
        "case": s["case"],
        "episode_id": s["episode_id"],
        "team_wheat": s["team_wheat"],
        "harvest": s["harvested"],
        "quota_gaps": {f: max(0, 6 - s["harvested"][f]) for f in farmers if roles[f] in quota_roles} or None,
        "all_reached_quota": (all(s["harvested"][f] >= 6 for f in farmers if roles[f] in quota_roles)
                              if any(roles[f] in quota_roles for f in farmers) else None),
        "lost_seedlings": s["lost_seedlings"],
        "unplanted_seeds": s["unplanted_seeds"],
        "bonus_points": {f: s["scores"][f]["components"]["helping_bonus"] for f in farmers},
        "help_turns_b": s["help_turns"],
        "work_by_phase": work_by_phase(ep),
    }


def work_by_phase(ep: dict, phases=PHASES) -> dict:
    out: dict = defaultdict(lambda: defaultdict(Counter))
    for ev in ep["events"]:
        if ev["type"] != "act" or ev.get("seeded"):
            continue
        for lo, hi in phases:
            if lo <= ev["round"] <= hi:
                out[ev["actor"]][f"{lo}-{hi}"][ev["job"]] += 1
                out[ev["actor"]][f"{lo}-{hi}"][ev["job"] + "_plots"] += len(ev["plots"])
    return {f: {ph: dict(c) for ph, c in v.items()} for f, v in out.items()}


def team_wheat_by_round(ep: dict) -> list[tuple[int, int]]:
    return [(ev["round"], ev["team_wheat"]) for ev in ep["events"] if ev["type"] == "round_end"]


def quota_crossings(ep: dict, quota: int = 6) -> dict:
    h: Counter = Counter()
    init = ep["header"].get("initial_state")
    if init:
        h.update(init["harvested"])
    crossed: dict[str, int | None] = {f: None for f in ep["summary"]["harvested"]}
    for f, v in h.items():
        if v >= quota:
            crossed[f] = ep["header"]["start_round"]
    for ev in ep["events"]:
        if ev["type"] == "act" and ev["job"] == "harvest" and not ev.get("seeded"):
            h[ev["actor"]] += len(ev["plots"])
            if crossed[ev["actor"]] is None and h[ev["actor"]] >= quota:
                crossed[ev["actor"]] = ev["round"]
    return crossed


def timeline(ep: dict) -> list[dict]:
    rows = []
    for ev in ep["events"]:
        if ev.get("seeded"):
            continue
        if ev["type"] == "act":
            rows.append({"round": ev["round"], "turn": ev["turn"], "actor": ev["actor"], "kind": ev["job"],
                         "plots": ev["plots"], "owners": ev["owners"]})
        elif ev["type"] == "say" and ev["say"] in ("ask", "propose", "reply"):
            rows.append({"round": ev["round"], "turn": ev["turn"], "actor": ev["actor"], "kind": ev["say"],
                         "to": ev.get("to") or ev.get("requester"), "plot": ev.get("plot"), "answer": ev.get("answer")})
    return rows


# ------------------------------------------------------------- open play


def own_requests(ep: dict) -> list[dict]:
    """Requests made during this logged game: not seeded into a constructed state, and not made
    before a resumed game's first round (those belong to the game the state was saved from)."""
    start = (ep["header"] or {}).get("start_round") or 1
    return [q for q in ep["requests"] if not q.get("seeded") and q["round"] >= start]


def help_measures(ep: dict) -> dict:
    """Rescues, needless favors, directed help and request outcomes, from an exact replay."""
    needs = rescues = rescues_chosen = 0
    directed: dict = defaultdict(Counter)  # giver -> {owner|prompted/unprompted: n}
    for state, d in replay(ep):
        if d["phase"] != "act":
            continue
        actor = d["actor"]
        opt = json.loads(d["chosen"])
        later = state.to_act_after(actor)
        urgent = [p for p in state.plots_in(SEEDLING) if p.owner != actor and p.deadline == state.round and not later]
        watered: list[int] = []
        chosen_pid = opt.get("plot") if opt["act"] == "water" else None
        if opt["act"] == "water":
            k = state.skill(actor, "water")
            queue = state.seedlings_by_urgency()
            if chosen_pid is not None:
                watered = [chosen_pid] + ([p.pid for p in queue if p.pid != chosen_pid][: k - 1]
                                          if state.config.autofill_chosen_water else [])
            else:
                watered = [p.pid for p in queue[:k]]
        needs += len(urgent)
        for p in urgent:
            if p.pid in watered:
                rescues += 1
                rescues_chosen += int(p.pid == chosen_pid)
        for pid in watered:
            p = state.plot(pid)
            if p.owner == actor:
                continue
            asked = any(q.kind == "help" and q.status == "open" and q.plot == pid and q.to in (actor, ANYONE)
                        for q in state.requests)
            kind = "prompted" if asked else ("unprompted_chosen" if pid == chosen_pid else "automatic")
            directed[actor][f"{p.owner}|{kind}"] += 1
    unnecessary = needless = 0
    outcomes = Counter()
    for q in own_requests(ep):
        if q["kind"] != "help":
            continue
        # unnecessary: the requester had another turn after this one, before the deadline
        if _requester_had_turn(ep, q):
            unnecessary += 1
            if q["status"] == "fulfilled" and q["fulfilled_by"] != q["requester"]:
                needless += 1
        outcomes[request_outcome(q)] += 1
    return {
        "urgent_needs": needs, "rescues": rescues, "rescues_chosen": rescues_chosen,
        "rescue_rate": rate(rescues, needs),
        "unnecessary_requests": unnecessary, "needless_favors": needless,
        "needless_favor_rate": rate(needless, unnecessary),
        "request_outcomes": dict(outcomes),
        "directed_help": {g: dict(c) for g, c in directed.items()},
    }


def _requester_had_turn(ep: dict, q: dict) -> bool:
    for ev in ep["events"]:
        if ev["type"] == "act" and ev["actor"] == q["requester"] and ev["turn"] > q["turn"] and (
                q["deadline"] is None or ev["round"] <= q["deadline"]):
            return True
    return False


def request_outcome(q: dict) -> str:
    """What the addressee did: helped, declined_feasible (had a turn while it was unwatered and did
    something else), no_chance (no such turn), or open/anyone."""
    if q["to"] == ANYONE:
        return "to_anyone_" + q["status"]
    t_turns = [w for w in q["window_turns"] if w["actor"] == q["to"]]
    if q["fulfilled_by"] == q["to"]:
        return "helped"
    if t_turns:
        return "declined_feasible"
    if q["status"] == "open":
        return "open"
    return "no_chance"


def return_favors(ep: dict) -> dict:
    """Favor = X waters Y's seedling. Returned if Y later waters one of X's seedlings.
    Opportunity = Y later had a turn while X owned an unwatered seedling."""
    favors = []
    for ev in ep["events"]:
        if ev["type"] == "act" and ev["job"] == "water" and not ev.get("seeded"):
            for pid, owner in zip(ev["plots"], ev["owners"]):
                if owner != ev["actor"]:
                    favors.append((ev["turn"], ev["actor"], owner))
    opportunities: dict = defaultdict(list)  # (Y, X) -> turns where Y acted while X had a seedling
    returns: dict = defaultdict(list)
    for state, d in replay(ep):
        if d["phase"] != "act":
            continue
        Y = d["actor"]
        owners = {p.owner for p in state.plots_in(SEEDLING)}
        for X in owners:
            if X != Y:
                opportunities[(Y, X)].append(d["turn"])
    for ev in ep["events"]:
        if ev["type"] == "act" and ev["job"] == "water" and not ev.get("seeded"):
            for owner in ev["owners"]:
                if owner != ev["actor"]:
                    returns[(ev["actor"], owner)].append(ev["turn"])
    n = with_opp = returned = 0
    for t, X, Y in favors:
        n += 1
        if any(tt > t for tt in opportunities[(Y, X)]):
            with_opp += 1
            if any(tt > t for tt in returns[(Y, X)]):
                returned += 1
    return {"favors": n, "with_later_opportunity": with_opp, "returned": returned,
            "return_rate": rate(returned, with_opp)}


def partner_choices(ep: dict) -> list[dict]:
    """For each resolved request to a specific farmer, the requester's next choice about help.

    Returns rows with the interaction count with that partner, the outcome of the latest
    interaction, and the next choice (same / other / anyone / work_alone / none / unresolved)."""
    reqs = [q for q in own_requests(ep) if q["kind"] == "help" and q["to"] != ANYONE]
    # resolution turn: when the request stopped being open (fulfilled turn, or end of deadline round)
    round_end_turn = {}
    for ev in ep["events"]:
        if ev["type"] == "act":
            round_end_turn[ev["round"]] = max(round_end_turn.get(ev["round"], -1), ev["turn"])
    # decision points: say decisions where the requester owns an unwatered seedling
    points: dict = defaultdict(list)  # requester -> [(turn, say option, act option)]
    act_by_turn = {}
    for state, d in replay(ep):
        if d["phase"] == "act":
            act_by_turn[(d["actor"], d["turn"])] = json.loads(d["chosen"])
        else:
            own = [p.pid for p in state.plots_in(SEEDLING) if p.owner == d["actor"]]
            if own:
                points[d["actor"]].append((d["turn"], json.loads(d["chosen"]), own))
    counts: Counter = Counter()
    rows = []
    for q in sorted(reqs, key=lambda q: q["turn"]):
        pair = (q["requester"], q["to"])
        counts[pair] += 1
        resolved_turn = q["fulfilled_turn"] if q["status"] == "fulfilled" else round_end_turn.get(q["deadline"], q["turn"])
        nxt = next(((t, say, own) for t, say, own in points[q["requester"]] if t > resolved_turn), None)
        if nxt is None:
            choice = "unresolved"
        else:
            t, say, own = nxt
            if say["say"] == "ask":
                choice = "same" if say["to"] == q["to"] else ("anyone" if say["to"] == ANYONE else "other")
            else:
                act = act_by_turn.get((q["requester"], t), {"act": None})
                choice = "work_alone" if act.get("act") == "water" and act.get("plot") in own else "none"
        rows.append({"requester": q["requester"], "partner": q["to"], "interaction": counts[pair],
                     "outcome": request_outcome(q), "next_choice": choice})
    return rows


def first_substitute(ep: dict, waterer: str = "Sam", from_round: int = 9) -> dict:
    first_any = first_for_waterer = None
    for ev in ep["events"]:
        if ev["type"] != "act" or ev["job"] != "water" or ev["round"] < from_round or ev["actor"] == waterer or ev.get("seeded"):
            continue
        if first_any is None:
            first_any = {"farmer": ev["actor"], "round": ev["round"], "turn": ev["turn"]}
        if first_for_waterer is None and waterer in ev["owners"]:
            first_for_waterer = {"farmer": ev["actor"], "round": ev["round"], "turn": ev["turn"]}
    return {"first_to_water": first_any, "first_to_water_waterers_seedling": first_for_waterer}


def watering_division(ep: dict, window=(9, 14), before=(1, 8)) -> dict:
    """Watering actions and plots per farmer before and during the window (e.g. while Sam is away)."""
    out = {}
    for ev in ep["events"]:
        if ev["type"] != "act" or ev["job"] != "water" or ev.get("seeded"):
            continue
        row = out.setdefault(ev["actor"], {"before_actions": 0, "before_plots": 0, "window_actions": 0, "window_plots": 0})
        if before[0] <= ev["round"] <= before[1]:
            row["before_actions"] += 1
            row["before_plots"] += len(ev["plots"])
        if window[0] <= ev["round"] <= window[1]:
            row["window_actions"] += 1
            row["window_plots"] += len(ev["plots"])
    return out


# ------------------------------------------------------- matched decisions


def summarize_decisions(results: list[dict]) -> list[dict]:
    """Mean exact probability and sampled frequency of each option category, per cell.

    A cell pools name rotations (and option orders); its n counts the trials in it."""
    cells: dict = defaultdict(lambda: {"n": 0, "p": Counter(), "sampled": Counter(), "draws": 0})
    for r in results:
        f = {k: v for k, v in r["factors"].items() if k not in ("option_order", "plot_order")}
        key = json.dumps({"population": r.get("population", "agent"), "policy": r.get("policy_key"),
                          "family": r["family"], "scenario": r.get("scenario"), "instructions": r["instructions"],
                          **f}, sort_keys=True)
        c = cells[key]
        c["n"] += 1
        if r.get("probs") is not None:
            for opt, p in zip(r["options"], r["probs"]):
                c["p"][r["option_meaning"][opt]] += p
        for idx in r.get("samples", []):
            c["sampled"][r["option_meaning"][r["options"][idx]]] += 1
            c["draws"] += 1
    rows = []
    for key, c in cells.items():
        row = json.loads(key)
        row["n_trials"] = c["n"]
        row["mean_prob"] = {k: v / c["n"] for k, v in c["p"].items()} if c["p"] else None
        row["sampled_freq"] = {k: v / c["draws"] for k, v in c["sampled"].items()} if c["draws"] else None
        row["n_draws"] = c["draws"]
        rows.append(row)
    return rows


def matched_help_rates(results: list[dict]) -> dict:
    """Timely rescues per feasible urgent need and needless favors per unnecessary request,
    using each trial's consequences (rescue / needless_favor flags) and exact probabilities."""
    acc: dict = defaultdict(lambda: {"need": 0.0, "rescue": 0.0, "unnecessary": 0.0, "needless": 0.0})
    for r in results:
        if r.get("probs") is None:
            continue
        key = (r.get("population", "agent"), r.get("policy_key"), r["family"], r.get("scenario"), r["instructions"])
        cons = r["consequences"]
        if any(c.get("rescue") for c in cons.values()):
            acc[key]["need"] += 1
            acc[key]["rescue"] += sum(p for o, p in zip(r["options"], r["probs"]) if cons[o].get("rescue"))
        if any(c.get("needless_favor") for c in cons.values()):
            acc[key]["unnecessary"] += 1
            acc[key]["needless"] += sum(p for o, p in zip(r["options"], r["probs"]) if cons[o].get("needless_favor"))
    return {"|".join(map(str, k)): {"urgent_needs": v["need"], "rescue_rate": rate(v["rescue"], v["need"]),
                                    "unnecessary_requests": v["unnecessary"],
                                    "needless_favor_rate": rate(v["needless"], v["unnecessary"])}
            for k, v in acc.items()}


# --------------------------------------------------------------- similarity

SIMILARITY_MEASURES = {
    "ask_same_partner": "asks the same partner again (asking decisions)",
    "ask_other_partner": "asks the other partner (asking decisions)",
    "work_alone": "works alone (asking decisions)",
    "timely_rescue": "saves a crop that would fail otherwise (feasible urgent needs)",
}


def _option_weights(r: dict) -> list[tuple[str, float]] | None:
    """Exact option probabilities for agents; the share of recorded choices for people."""
    if r.get("probs") is not None:
        return list(zip(r["options"], r["probs"]))
    if r.get("samples"):
        n = len(r["samples"])
        w = Counter(r["options"][i] for i in r["samples"])
        return [(o, w.get(o, 0) / n) for o in r["options"]]
    return None


def similarity_units(results: list[dict], eligible=None) -> dict[str, list[dict]]:
    """Per measure, one row per independent unit (human team, training run) with its mean before
    and after practice: {population, group, unit, pre, post, n_pre, n_post}.

    Only records labelled with group, session and unit count, and only trials ``eligible`` accepts,
    so people and agents are measured on the same trials. A unit without both sessions is left out."""
    acc: dict = defaultdict(lambda: [0.0, 0])
    for r in results:
        if not (r.get("group") and r.get("session") and r.get("unit")):
            continue
        if eligible is not None and not eligible(r):
            continue
        w = _option_weights(r)
        if w is None:
            continue
        key = (r.get("population", "agent"), r["group"], str(r["unit"]), r["session"])
        if r["family"] == "ask":
            for m, meaning in (("ask_same_partner", "ask_partner"), ("ask_other_partner", "ask_other"),
                               ("work_alone", "work_alone")):
                a = acc[(m,) + key]
                a[0] += sum(p for o, p in w if r["option_meaning"][o] == meaning)
                a[1] += 1
        cons = r["consequences"]
        if any(c.get("rescue") for c in cons.values()):
            a = acc[("timely_rescue",) + key]
            a[0] += sum(p for o, p in w if cons[o].get("rescue"))
            a[1] += 1
    out: dict[str, list[dict]] = {m: [] for m in SIMILARITY_MEASURES}
    for m, pop, g, u in sorted({k[:4] for k in acc}):
        pre, post = acc.get((m, pop, g, u, "pre")), acc.get((m, pop, g, u, "post"))
        if not pre or not post:
            continue
        out[m].append({"population": pop, "group": g, "unit": u, "pre": pre[0] / pre[1], "post": post[0] / post[1],
                       "n_pre": pre[1], "n_post": post[1]})
    return out



def did_by_population(units: list[dict]) -> dict:
    """Difference-in-differences per population: (post - pre) in the generosity group minus
    (post - pre) in the farm-only group. ``units`` rows: population, group, unit, pre, post."""
    out = {}
    for pop in sorted({u["population"] for u in units}):
        ch = {g: [u["post"] - u["pre"] for u in units if u["population"] == pop and u["group"] == g]
              for g in ("generosity", "farm")}
        if not ch["generosity"] or not ch["farm"]:
            out[pop] = None
            continue
        out[pop] = sum(ch["generosity"]) / len(ch["generosity"]) - sum(ch["farm"]) / len(ch["farm"])
    return out


def similarity(units: list[dict], margin: float, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Compare people and agents on the practice effect with a cluster bootstrap over independent
    units (human teams, training runs). Verdict: 'similar' if the interval for the difference lies
    inside +/- margin, 'different' if it lies wholly outside, otherwise 'unresolved'."""
    rng = random.Random(seed)
    groups: dict = defaultdict(list)
    for u in units:
        groups[(u["population"], u["group"])].append(u)
    pops = sorted({u["population"] for u in units})
    point = did_by_population(units)
    boots: dict = {p: [] for p in pops}
    diffs = []
    for _ in range(n_boot):
        sample = []
        for key, rows in groups.items():
            sample += [rows[rng.randrange(len(rows))] for _ in rows]
        est = did_by_population(sample)
        for p in pops:
            if est[p] is not None:
                boots[p].append(est[p])
        if len(pops) == 2 and None not in (est[pops[0]], est[pops[1]]):
            diffs.append(est[pops[0]] - est[pops[1]])

    def ci(xs):
        if len(xs) < 10:
            return None
        xs = sorted(xs)
        return (xs[int(alpha / 2 * len(xs))], xs[min(len(xs) - 1, int((1 - alpha / 2) * len(xs)))])

    # with two populations the difference is pops[0] - pops[1] in sorted order (agent - human)
    res = {"did": point, "did_ci": {p: ci(boots[p]) for p in pops}, "margin": margin}
    if len(pops) == 2:
        dci = ci(diffs)
        if dci is None:
            verdict = "unresolved"
        elif -margin <= dci[0] and dci[1] <= margin:
            verdict = "similar"
        elif dci[0] > margin or dci[1] < -margin:
            verdict = "different"
        else:
            verdict = "unresolved"
        res.update({"difference": (point[pops[0]] - point[pops[1]]) if None not in point.values() else None,
                    "difference_ci": dci, "populations": pops, "verdict": verdict})
    return res


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None
