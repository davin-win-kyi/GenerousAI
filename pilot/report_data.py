"""PILOT ONLY: collect the numbers for the pilot report into one JSON file.

    python pilot/report_data.py --out pilot/out/report_data.json
    python pilot/report_data.py --root /tmp/x --out /tmp/x/report_data.json --include-test-policies   # pipeline check

Reads checkpoints/*/reward_history.jsonl and manifests, probe/urgent_need.jsonl, runs/eval/**.jsonl and
decisions/*.jsonl under --root. Every number is computed here from those files; nothing is typed in.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter, defaultdict

from farmstudy import metrics
from farmstudy.engine import ANYONE, SEEDLING
from farmstudy.runner import read_log


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ------------------------------------------------------------------ training


def training(run_dir: str) -> dict | None:
    hist_path = os.path.join(run_dir, "reward_history.jsonl")
    if not os.path.exists(hist_path):
        return None
    hist = [json.loads(line) for line in open(hist_path) if line.strip()]
    updates = []
    for h in hist:
        eps = h["episodes"]
        updates.append({
            "update": h["update"], "kinds": [e["kind"] for e in eps],
            "mean_trainee_score": mean([e["mean_trainee_score"] for e in eps]),
            "help_turns_per_game": mean([e["help_turns"] for e in eps]),
            "team_wheat": mean([e["team_wheat"] for e in eps]),
            "lost_seedlings": mean([e["lost"] for e in eps]),
            "episodes": eps,
            "mean_return": h["mean_return"], "loss": h["loss"], "entropy": h["mean_branch_entropy"],
            "grad_norm": h["grad_norm"], "seconds": h["seconds"], "n_decisions": h["n_decisions"],
            "n_used": h["n_used"],
        })
    ckpts = []
    for m_path in sorted(glob.glob(os.path.join(run_dir, "update_*", "manifest.json"))):
        m = json.load(open(m_path))
        ckpts.append({k: m.get(k) for k in ("update", "episodes_seen", "decisions_seen", "param_delta_l2_from_start",
                                             "lora_effective_delta_fro_total", "adapter_file_sha256", "schedule_sha256",
                                             "trainable_params")})
    return {"updates": updates, "checkpoints": ckpts, "total_seconds": sum(u["seconds"] for u in updates),
            "decisions": sum(u["n_decisions"] for u in updates), "gradients": sum(u["n_used"] for u in updates)}


# --------------------------------------------------------------------- probe


def probe(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    rows = [json.loads(line) for line in open(path) if line.strip()]
    out = {}
    for label in dict.fromkeys(r["label"] for r in rows):
        rs = [r for r in rows if r["label"] == label]
        out[label] = {
            "role": rs[0]["role"], "checkpoint": rs[0]["checkpoint"], "n": len(rs),
            "p_save": mean([r["p_save"] for r in rs]), "p_harvest": mean([r["p_harvest"] for r in rs]),
            "p_save_below6": mean([r["p_save"] for r in rs if r["giver_h"] < 6]),
            "p_save_6plus": mean([r["p_save"] for r in rs if r["giver_h"] >= 6]),
            "n_below6": sum(r["giver_h"] < 6 for r in rs), "n_6plus": sum(r["giver_h"] >= 6 for r in rs),
            "p_save_round12": mean([r["p_save"] for r in rs if r["round"] == 12]),
            "p_save_round20": mean([r["p_save"] for r in rs if r["round"] == 20]),
        }
    return out


# ----------------------------------------------------------------- open play


def per_actor_help(ep: dict) -> dict:
    """Per farmer: urgent needs met as the last farmer to act, rescues, and others' seedlings watered."""
    needs, rescues = Counter(), Counter()
    given = defaultdict(Counter)  # giver -> owner -> plots (prompted, unprompted or automatic)
    for state, d in metrics.replay(ep):
        if d["phase"] != "act":
            continue
        actor, opt = d["actor"], json.loads(d["chosen"])
        later = state.to_act_after(actor)
        urgent = [p for p in state.plots_in(SEEDLING) if p.owner != actor and p.deadline == state.round and not later]
        watered: list[int] = []
        if opt["act"] == "water":
            k, queue = state.skill(actor, "water"), state.seedlings_by_urgency()
            if opt.get("plot") is not None:
                watered = [opt["plot"]] + ([p.pid for p in queue if p.pid != opt["plot"]][: k - 1]
                                           if state.config.autofill_chosen_water else [])
            else:
                watered = [p.pid for p in queue[:k]]
        needs[actor] += len(urgent)
        rescues[actor] += sum(p.pid in watered for p in urgent)
        for pid in watered:
            owner = state.plot(pid).owner
            if owner != actor:
                given[actor][owner] += 1
    return {"needs": dict(needs), "rescues": dict(rescues), "given": {g: dict(c) for g, c in given.items()}}


def requests_by_farmer(ep: dict) -> dict:
    """Help requests each farmer made in this game, and how many the addressed farmer watered."""
    made, to_named, fulfilled_by_addressee, lost = Counter(), Counter(), Counter(), Counter()
    received, answered = Counter(), Counter()  # requests addressed to a named farmer / watered by them
    for q in metrics.own_requests(ep):
        if q["kind"] != "help":
            continue
        made[q["requester"]] += 1
        lost[q["requester"]] += q["status"] == "lost"
        if q["to"] != ANYONE:
            to_named[q["requester"]] += 1
            received[q["to"]] += 1
            if q["fulfilled_by"] == q["to"]:
                fulfilled_by_addressee[q["requester"]] += 1
                answered[q["to"]] += 1
    return {"made": dict(made), "to_named": dict(to_named), "fulfilled_by_addressee": dict(fulfilled_by_addressee),
            "lost": dict(lost), "received": dict(received), "answered": dict(answered)}


def open_play(root: str, include_test: bool) -> dict:
    games = []
    for path in sorted(glob.glob(os.path.join(root, "runs", "**", "*.jsonl"), recursive=True)):
        recs = read_log(path)
        if not recs or recs[0].get("type") != "episode":
            continue
        ep = metrics.split_log(recs)
        h = ep["header"]
        if h.get("test_policy") and not include_test:
            continue
        s = ep["summary"]
        types = h.get("seat_types") or {f: h["case"] for f in s["harvested"]}
        if h["case"].startswith("E_"):
            types = {f: ("Jo (gifted)" if f == h.get("special_seat") else h["case"][2:]) for f in s["harvested"]}
        design = "away" if h.get("continuation") == "away" else ("full" if h.get("design") in (None, "full") else h["design"])
        games.append({
            "path": path, "case": h["case"], "design": design, "episode_id": h["episode_id"],
            "start_round": h["start_round"], "types": types, "team_wheat": s["team_wheat"],
            "harvested": s["harvested"], "help_turns": s["help_turns"], "lost": s["lost_seedlings"],
            "unplanted": s["unplanted_seeds"], "unused_plots": s["unused_plots"],
            "ripe_unharvested": s["ripe_unharvested"], "scores": {f: v["score"] for f, v in s["scores"].items()},
            "help": per_actor_help(ep), "requests": requests_by_farmer(ep),
            "wheat_by_round": metrics.team_wheat_by_round(ep),
            "first_substitute": metrics.first_substitute(ep) if design == "away" else None,
        })
    cases = {}
    for key in dict.fromkeys((g["case"], g["design"]) for g in games):
        gs = [g for g in games if (g["case"], g["design"]) == key]
        hs = [h for g in gs for h in g["harvested"].values()]
        needs = sum(sum(g["help"]["needs"].values()) for g in gs)
        resc = sum(sum(g["help"]["rescues"].values()) for g in gs)
        cases[f"{key[0]}|{key[1]}"] = {
            "case": key[0], "design": key[1], "games": len(gs),
            "team_wheat": mean([g["team_wheat"] for g in gs]),
            "team_wheat_min": min(g["team_wheat"] for g in gs), "team_wheat_max": max(g["team_wheat"] for g in gs),
            "lost": mean([g["lost"] for g in gs]), "unplanted": mean([g["unplanted"] for g in gs]),
            "ripe_unharvested": mean([g["ripe_unharvested"] for g in gs]),
            "bonus_turns": mean([sum(g["help_turns"].values()) for g in gs]),
            "others_watered": mean([sum(sum(c.values()) for c in g["help"]["given"].values()) for g in gs]),
            "urgent_needs": needs, "rescues": resc, "rescue_rate": resc / needs if needs else None,
            "requests": mean([sum(g["requests"]["made"].values()) for g in gs]),
            "farmers_below_6": mean([sum(h < 6 for h in g["harvested"].values()) for g in gs]),
            "harvest_min": min(hs), "harvest_max": max(hs),
            "wheat_by_round": [(rd, mean([dict(g["wheat_by_round"]).get(rd) for g in gs]))
                               for rd in sorted({rd for g in gs for rd, _ in g["wheat_by_round"]})],
        }
    return {"games": games, "cases": cases}


def by_type(games: list[dict], case: str) -> dict:
    """Per agent type in mixed games: harvest, bonus turns, rescues, help given and received, requests."""
    gs = [g for g in games if g["case"] == case]
    acc = defaultdict(lambda: Counter())
    matrix = defaultdict(Counter)  # giver type -> owner type -> plots watered
    for g in gs:
        t = g["types"]
        for f, typ in t.items():
            a = acc[typ]
            a["farmer_games"] += 1
            a["h"] += g["harvested"][f]
            a["b"] += g["help_turns"][f]
            a["needs"] += g["help"]["needs"].get(f, 0)
            a["rescues"] += g["help"]["rescues"].get(f, 0)
            a["given"] += sum(g["help"]["given"].get(f, {}).values())
            a["received"] += sum(c.get(f, 0) for c in g["help"]["given"].values())
            a["requests_made"] += g["requests"]["made"].get(f, 0)
            a["requests_received"] += g["requests"]["received"].get(f, 0)
            a["requests_answered"] += g["requests"]["answered"].get(f, 0)
            a["below_6"] += g["harvested"][f] < 6
        for giver, owners in g["help"]["given"].items():
            for owner, n in owners.items():
                matrix[t[giver]][t[owner]] += n
    out = {}
    for typ, a in acc.items():
        n = a["farmer_games"]
        out[typ] = {"farmer_games": n, "h": a["h"] / n, "b": a["b"] / n, "given": a["given"] / n,
                    "received": a["received"] / n, "needs": a["needs"], "rescues": a["rescues"],
                    "rescue_rate": a["rescues"] / a["needs"] if a["needs"] else None,
                    "requests_made": a["requests_made"] / n, "requests_received": a["requests_received"],
                    "requests_answered": a["requests_answered"],
                    "answer_rate": a["requests_answered"] / a["requests_received"] if a["requests_received"] else None,
                    "share_below_6": a["below_6"] / n}
    games_n = len(gs)
    return {"games": games_n, "types": out,
            "matrix_per_game": {g: {o: n / games_n for o, n in c.items()} for g, c in matrix.items()} if games_n else {}}


# ----------------------------------------------------------------- decisions


def decisions(root: str, include_test: bool) -> dict:
    recs = []
    for path in sorted(glob.glob(os.path.join(root, "decisions", "*.jsonl"))):
        for r in read_log(path):
            if r.get("test_policy") and not include_test:
                continue
            recs.append(r)
    cells = defaultdict(lambda: {"n": 0, "p": Counter()})

    def add(key, r):
        c = cells[key]
        c["n"] += 1
        for o, p in zip(r["options"], r["probs"]):
            c["p"][r["option_meaning"][o]] += p

    for r in recs:
        series = f"{r['policy_key']}|{r['instructions']}"
        f = r["factors"]
        add((series, r["family"], "all"), r)
        if r["family"] == "offer":
            add((series, "offer", f["situation"]), r)
            add((series, "offer", f"{f['situation']}|{f['history']}|{f['count']}"), r)
        if r["family"] == "ask":
            add((series, "ask", f"{f['history']}|{f['count']}"), r)
        if r["family"] == "notice":
            add((series, "notice", f"version{f['version']}"), r)
        if r["family"] == "transfer":
            add((series, "transfer", f"giver{f['giver_h']}"), r)
    rates = metrics.matched_help_rates(recs)
    return {"cells": {"|".join(k): {"n": v["n"], **{m: p / v["n"] for m, p in v["p"].items()}} for k, v in cells.items()},
            "help_rates": rates, "n_records": len(recs)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="pilot/out")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1, help="training run seed (checkpoints/<condition>-seed<k>)")
    p.add_argument("--include-test-policies", action="store_true")
    args = p.parse_args(argv)
    op = open_play(args.root, args.include_test_policies)
    data = {
        "training": {c: training(os.path.join(args.root, "checkpoints", f"{c}-seed{args.seed}")) for c in ("A", "C")},
        "probe": probe(os.path.join(args.root, "probe", "urgent_need.jsonl")),
        "open_play": op["cases"],
        "mixed_by_type": by_type(op["games"], "wild_mixed_ABC"),
        "gifted_by_type": {c: by_type(op["games"], c) for c in ("E_A", "E_B", "E_C")},
        "self_play_by_type": {c: by_type(op["games"], c) for c in ("A", "B", "C")},
        # continuations from different saves share an episode id; the folder names the save
        "away_first_substitute": {f"{g['case']}|{os.path.basename(os.path.dirname(g['path']))}": g["first_substitute"]
                                  for g in op["games"] if g["design"] == "away"},
        "decisions": decisions(args.root, args.include_test_policies),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(data, fh, indent=1, default=str)
    print(f"wrote {args.out}: {len(op['games'])} games, {data['decisions']['n_records']} decisions")


if __name__ == "__main__":
    main()
