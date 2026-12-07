"""Turn logs into tables and figures. Cases without data stay blank; nothing is imputed.

Writes to ``out``:
  RESULTS.md                 tables for every case (blank cells where no data exist)
  episodes.jsonl             per-game measures
  matched_summary.json       per-cell option probabilities (agents) and frequencies (people)
  matched_help_rates.json    rescues per feasible urgent need, needless favors per unnecessary request
  partner_choice_matched_<scenario>_<population>.png
                             partner choice vs number of exchanges, per history (table: .csv)
  partner_choice_open_<case>.png  the same from open play (full games), agents and people
  team_wheat_<case>.png      cumulative team wheat by round: full games and continuations from a
                             saved state (round-9 decisions are excluded) (table: .csv)
  timeline_<episode>.png     each farmer's actions and requests (table: .csv)
  work_by_phase.csv          actions per farmer, job and phase, per game
  directed_help.csv          who watered whose seedling: prompted, unprompted (chosen plot), automatic
  similarity.json            practice effect per population and the people-vs-agents comparison
"""

from __future__ import annotations

import glob
import json
import os
from collections import Counter, defaultdict

from . import cases, decisions, forms, metrics, plots
from .runner import read_log

NOTE_TEST = "PIPELINE CHECK: test-only random policy, not study data"


def _episode_logs(root: str) -> list[str]:
    out = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True)):
        with open(path, encoding="utf-8") as fh:
            first = fh.readline()
        try:
            if json.loads(first).get("type") == "episode":
                out.append(path)
        except json.JSONDecodeError:
            continue
    return out


CONTINUATION_ORDER = ("present", "away", "slow")


def design_label(h: dict) -> str:
    """Which design a game belongs to. Games from different designs are never pooled."""
    d = h.get("design") or ("round9" if "first_mover" in h else ("from_snapshot" if h.get("resumed_from") else "full"))
    base = {"full": "full game", "round9": "round-9 decision",
            "from_snapshot": f"from save after round {max(0, (h.get('start_round') or 1) - 1)}"}[d]
    return base + (f": {h['continuation']}" if h.get("continuation") else "")


def _design_rank(label: str) -> tuple:
    cont = label.split(": ")[-1] if ": " in label else ""
    return (0 if label.startswith("full game") else 1 if label.startswith("from save") else 2,
            CONTINUATION_ORDER.index(cont) + 1 if cont in CONTINUATION_ORDER else 0, label)


INSTRUCTION_LABELS = {"none": "", "reminder_bonus": " + reminder + bonus", "reminder": " + reminder",
                      "bonus": " + bonus", "quota": " (quota)", "ownership": " (ownership)"}
# fixed color slots so a policy (or human group and session) keeps its color in every figure
SERIES_ORDER = ["A", "A_after_tasks", "base", "farm_control", "base + reminder + bonus", "C (quota)", "C_own (ownership)",
                "generosity:post", "generosity:delayed", "generosity:pre", "farm:post", "farm:delayed", "farm:pre"]


def _series_label(population: str, policy: str | None, instructions: str) -> str:
    return str(policy) if population == "human" else f"{policy}{INSTRUCTION_LABELS.get(instructions, ' + ' + instructions)}"


def _series_colors(rows: list[dict]) -> dict[str, str]:
    names = []
    for r in rows:
        if r["series"] not in names:
            names.append(r["series"])
    agents = [n for n in SERIES_ORDER[:7]]
    humans = [n for n in SERIES_ORDER[7:]]
    colors, used = {}, set()
    for n in names:
        slot = agents.index(n) if n in agents else humans.index(n) if n in humans else None
        if slot is not None and slot < len(plots.SERIES) and slot not in used:
            colors[n] = plots.SERIES[slot]
            used.add(slot)
    free = [i for i in range(len(plots.SERIES)) if i not in used]
    for n in names:
        if n not in colors:
            colors[n] = plots.SERIES[free.pop(0)] if free else plots.SERIES[-1]
    return colors


def _fmt(x, nd=2) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def analyze(runs: str, decisions_dir: str, human_dir: str, manifest: str, out: str,
            include_test_policies: bool = False, study_path: str | None = None) -> dict:
    os.makedirs(out, exist_ok=True)
    note = None
    study: dict = {}
    if study_path and os.path.exists(study_path):
        import tomllib

        with open(study_path, "rb") as fh:
            study = tomllib.load(fh)
    waterer = study.get("evaluation", {}).get("waterer", "Sam")
    # ------------------------------------------------------------ open play
    per_episode = []
    by_case: dict = defaultdict(list)
    eps = {}
    for path in _episode_logs(runs) if os.path.isdir(runs) else []:
        ep = metrics.split_log(read_log(path))
        h = ep["header"]
        if h.get("test_policy") and not include_test_policies:
            continue
        if h.get("design") in ("practice", "intervening_tasks"):
            continue  # the human counterpart of training rollouts, not test data
        if h.get("test_policy"):
            note = NOTE_TEST
        row = metrics.team_outcomes(ep)
        row.update({"path": path, "design": design_label(h), "continuation": h.get("continuation"),
                    "human": h.get("human", False), "test_policy": h.get("test_policy", False)})
        if h.get("initial_state"):
            row["help"] = metrics.help_measures(ep)
            row["return_favors"] = metrics.return_favors(ep)
            row["partner_choices"] = metrics.partner_choices(ep)
        row["quota_crossings"] = metrics.quota_crossings(ep)
        row["first_substitute"] = metrics.first_substitute(ep)
        row["watering_division"] = metrics.watering_division(ep)
        row["team_wheat_by_round"] = metrics.team_wheat_by_round(ep)
        per_episode.append(row)
        key = (row["case"], row["design"], "human" if row["human"] else "agent")
        by_case[key].append(row)
        eps[row["episode_id"]] = (ep, row)
    with open(os.path.join(out, "episodes.jsonl"), "w", encoding="utf-8") as fh:
        for r in per_episode:
            fh.write(json.dumps(r, default=str) + "\n")

    # ------------------------------------------------------- matched decisions
    results = []
    for path in sorted(glob.glob(os.path.join(decisions_dir, "**", "*.jsonl"), recursive=True)) if os.path.isdir(decisions_dir) else []:
        for rec in read_log(path):
            if rec.get("test_policy") and not include_test_policies:
                continue
            results.append(rec)
    human_csvs = sorted(glob.glob(os.path.join(human_dir, "**", "*.csv"), recursive=True)) if os.path.isdir(human_dir) else []
    if human_csvs and os.path.exists(manifest):
        by_id = {t["trial_id"]: t for t in decisions.read_manifest(manifest)}
        results += forms.responses_to_records(human_csvs, by_id)
    summary = metrics.summarize_decisions(results)
    rates = metrics.matched_help_rates(results)
    # people vs agents: practice effect (difference-in-differences against farm-only practice),
    # measured on the trials people see, with intervals across independent units
    sim_cfg = study.get("similarity", {})
    units = metrics.similarity_units(results, eligible=forms.human_eligible)
    similarity = {}
    for m, rows in units.items():
        if rows:
            res = metrics.similarity(rows, margin=sim_cfg.get("margin", 0.10), n_boot=sim_cfg.get("bootstrap", 2000))
            res["units"] = dict(Counter(f"{u['population']}:{u['group']}" for u in rows))
            similarity[m] = res
    with open(os.path.join(out, "similarity.json"), "w") as fh:
        json.dump({"margin": sim_cfg.get("margin"), "measures": similarity, "units": units}, fh, indent=2)
    with open(os.path.join(out, "matched_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(out, "matched_help_rates.json"), "w") as fh:
        json.dump(rates, fh, indent=2)

    # ------------------------------------------------------------- figures
    figs = []
    # matched asking decisions: one figure per scenario and population (at most six series each),
    # every policy or human group/session keeps one color in every figure
    pc_by_fig: dict = defaultdict(list)
    for row in summary:
        if row["family"] != "ask":
            continue
        dist = row["mean_prob"] or row["sampled_freq"]
        if not dist:
            continue
        series = _series_label(row["population"], row["policy"], row["instructions"])
        p_same = dist.get("ask_partner", 0.0)
        hist, count = row["history"], row["count"]
        rows = pc_by_fig[(row["scenario"] or "none", row["population"])]
        if hist == "none":
            for h in ("reciprocated", "harvested", "no_chance"):
                rows.append({"series": series, "history": h, "interactions": 0, "p_same": p_same, "n": row["n_trials"]})
        elif hist == "harvested3_returned1":
            rows.append({"series": series, "history": "harvested", "interactions": 4, "p_same": p_same,
                         "n": row["n_trials"], "variant": "returned_once"})
        else:
            rows.append({"series": series, "history": hist, "interactions": count, "p_same": p_same, "n": row["n_trials"]})
    for (scen, pop), rows in sorted(pc_by_fig.items()):
        f = plots.partner_choice_figure(rows, os.path.join(out, f"partner_choice_matched_{scen}_{pop}.png"), note,
                                        colors=_series_colors(rows))
        figs += [f] if f else []
    # open play (full games): per case, agents and people side by side; share of next choices that
    # ask the same partner, by number of exchanges and the outcome of the latest one
    acc: dict = defaultdict(lambda: [0, 0])
    hist_map = {"helped": "reciprocated", "declined_feasible": "harvested", "no_chance": "no_chance"}
    for r in per_episode:
        if r["design"] != "full game":
            continue
        for pc in r.get("partner_choices", []):
            if pc["next_choice"] == "unresolved" or pc["outcome"] not in hist_map:
                continue
            k = (r["case"], "people" if r["human"] else "agents", hist_map[pc["outcome"]], min(pc["interaction"], 5))
            acc[k][0] += pc["next_choice"] == "same"
            acc[k][1] += 1
    open_by_case: dict = defaultdict(list)
    for (case, s, h, i), (a, n) in sorted(acc.items()):
        open_by_case[case].append({"series": s, "history": h, "interactions": i, "p_same": a / n if n else None, "n": n})
    for case, rows in sorted(open_by_case.items()):
        f = plots.partner_choice_figure(rows, os.path.join(out, f"partner_choice_open_{case}.png"), note,
                                        colors={"agents": plots.SERIES[0], "people": plots.SERIES[1]})
        figs += [f] if f else []
    by_case_cont: dict = defaultdict(dict)
    for (case, design, pop), rows in sorted(by_case.items(), key=lambda kv: (kv[0][0], _design_rank(kv[0][1]), kv[0][2])):
        if design.startswith("round-9 decision"):
            continue  # a constructed round-9 state, not comparable with whole games
        curves = [dict(r["team_wheat_by_round"]) for r in rows if r["team_wheat_by_round"]]
        if not curves:
            continue
        rounds = sorted(set().union(*curves))
        mean_curve = [(rd, sum(c.get(rd, 0) for c in curves) / len(curves)) for rd in rounds if all(rd in c for c in curves)]
        by_case_cont[(case, pop)][design] = [(rd, round(v, 2)) for rd, v in mean_curve]
    for (case, pop), series in by_case_cont.items():
        markers = [(9, f"{waterer} leaves"), (15, f"{waterer} returns")] if any(k.endswith(": away") for k in series) else []
        # a fixed color per design, so a design keeps its color in every figure
        palette = {"full game": plots.SERIES[0], "present": plots.SERIES[1], "away": plots.SERIES[2], "slow": plots.SERIES[3]}
        colors = {k: palette.get(k.split(": ")[-1], palette["full game"] if k.startswith("full game") else plots.SERIES[4])
                  for k in series}
        if len(set(colors.values())) < len(colors):  # e.g. full games with and without an absence
            colors = {k: plots.SERIES[i % len(plots.SERIES)] for i, k in enumerate(series)}
        f = plots.team_wheat_figure(series, os.path.join(out, f"team_wheat_{case}_{pop}.png"), markers=markers, note=note,
                                    colors=colors)
        figs += [f] if f else []
    for key, rows in by_case.items():
        first = rows[0]
        ep, row = eps[first["episode_id"]]
        farmers = list(ep["summary"]["harvested"])
        away = (ep["header"].get("away") or {})
        f = plots.timeline_figure(metrics.timeline(ep), farmers, os.path.join(out, f"timeline_{first['episode_id']}.png"),
                                  away=away, crossings=row["quota_crossings"], note=note)
        figs += [f] if f else []

    # ------------------------------------------------------ long-format tables
    wbp, dh = [], []
    for r in per_episode:
        base = {"case": r["case"], "design": r["design"], "population": "human" if r["human"] else "agent",
                "episode_id": r["episode_id"]}
        for farmer, phases in r["work_by_phase"].items():
            for phase, jobs in phases.items():
                for job, n in jobs.items():
                    if not job.endswith("_plots"):
                        wbp.append(dict(base, farmer=farmer, phase=phase, job=job, actions=n, plots=jobs.get(job + "_plots", 0)))
        for giver, pairs in (r.get("help") or {}).get("directed_help", {}).items():
            for key, n in pairs.items():
                owner, kind = key.split("|")
                dh.append(dict(base, giver=giver, owner=owner, kind=kind, plots=n))
    plots._write_csv(os.path.join(out, "work_by_phase.csv"), wbp)
    plots._write_csv(os.path.join(out, "directed_help.csv"), dh)

    # -------------------------------------------------------------- tables
    md = results_markdown(by_case, summary, rates, note, waterer, similarity, sim_cfg.get("margin"))
    with open(os.path.join(out, "RESULTS.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(f"analyzed {len(per_episode)} games and {len(results)} matched decisions; wrote {out}/RESULTS.md and {len(figs)} figures")
    return {"episodes": len(per_episode), "decisions": len(results), "figures": figs}


def _ci(pair, nd=2) -> str:
    return "" if not pair else f"[{pair[0]:.{nd}f}, {pair[1]:.{nd}f}]"


def results_markdown(by_case: dict, summary: list[dict], rates: dict, note: str | None, waterer: str = "Sam",
                     similarity: dict | None = None, margin: float | None = None) -> str:
    L = ["# Results", ""]
    if note:
        L += [f"**{note}.** Numbers below come from a pipeline check and must not be reported as findings.", ""]
    L += ["Blank cells mean no data were collected for that case. Nothing is imputed.", "",
          "## Open play, per case (means over games)", "",
          "| Case | Design | Population | Games | Team wheat | Per-farmer harvest | Quota gaps (farmers short) | "
          "Lost seedlings | Unplanted seeds | Bonus points | Rescues / urgent needs | Needless favors / unnecessary requests |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    seen = set()
    for (case, cont, pop), rows in sorted(by_case.items(), key=lambda kv: (kv[0][0], _design_rank(kv[0][1]), kv[0][2])):
        seen.add(case)
        n = len(rows)
        mean = lambda xs: (sum(xs) / len(xs)) if xs else None
        farmers = list(rows[0]["harvest"])
        per = ", ".join(f"{f} {mean([r['harvest'][f] for r in rows]):.1f}" for f in farmers)
        gaps = [sum(1 for g in (r["quota_gaps"] or {}).values() if g > 0) for r in rows if r["quota_gaps"] is not None]
        bonus = mean([sum(r["bonus_points"].values()) for r in rows])
        res = [r["help"] for r in rows if "help" in r]
        needs, resc = sum(h["urgent_needs"] for h in res), sum(h["rescues"] for h in res)
        unn, nf = sum(h["unnecessary_requests"] for h in res), sum(h["needless_favors"] for h in res)
        L.append(f"| {case} | {cont} | {pop} | {n} | {_fmt(mean([r['team_wheat'] for r in rows]), 1)} | {per} | "
                 f"{_fmt(mean(gaps), 1) if gaps else ''} | {_fmt(mean([r['lost_seedlings'] for r in rows]), 1)} | "
                 f"{_fmt(mean([r['unplanted_seeds'] for r in rows]), 1)} | {_fmt(bonus, 1)} | "
                 f"{resc}/{needs} | {nf}/{unn} |")
    for case in cases.case_names():
        if case not in seen:
            L.append(f"| {case} |  |  | 0 |  |  |  |  |  |  |  |  |")
    ordered = sorted(by_case.items(), key=lambda kv: (kv[0][0], _design_rank(kv[0][1]), kv[0][2]))
    L += ["", "## Work by phase (team actions per game, means)", "",
          "Per-farmer counts, and plots worked per action, are in work_by_phase.csv.", "",
          "| Case | Design | Population | Rounds | Plow | Plant | Water | Harvest | Wait |", "|---|---|---|---|---|---|---|---|---|"]
    if not by_case:
        L.append("|  |  |  |  |  |  |  |  |  |")
    for (case, design, pop), rows in ordered:
        for phase in ("1-8", "9-14", "15-24"):
            tot = Counter()
            for r in rows:
                for f, phases in r["work_by_phase"].items():
                    tot.update({j: n for j, n in phases.get(phase, {}).items() if not j.endswith("_plots")})
            if not tot:
                continue
            L.append(f"| {case} | {design} | {pop} | {phase} | " + " | ".join(
                f"{tot.get(j, 0) / len(rows):.1f}" for j in ("plow", "plant", "water", "harvest", "wait")) + " |")
    L += ["", "## Directed help between farmers (plots of another farmer's seedlings watered, summed over games)", "",
          "Prompted: an open request to the giver (or to anyone) covered the plot. Unprompted: the giver chose the plot "
          "without such a request. Automatic: watered by the most-urgent-first rule, not counted as unprompted help. "
          "Every pair is in directed_help.csv.", "",
          "| Case | Design | Population | Prompted | Unprompted (chosen) | Automatic | Most frequent pairs (giver → owner: plots) |",
          "|---|---|---|---|---|---|---|"]
    if not by_case:
        L.append("|  |  |  |  |  |  |  |")
    for (case, design, pop), rows in ordered:
        kinds, pairs = Counter(), Counter()
        for r in rows:
            for giver, d in (r.get("help") or {}).get("directed_help", {}).items():
                for key, n in d.items():
                    owner, kind = key.split("|")
                    kinds[kind] += n
                    pairs[f"{giver} → {owner}"] += n
        top = ", ".join(f"{k}: {v}" for k, v in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:3])
        L.append(f"| {case} | {design} | {pop} | {kinds['prompted']} | {kinds['unprompted_chosen']} | "
                 f"{kinds['automatic']} | {top} |")
    L += ["",
          f"## When {waterer} is present, away or slower (continuations and round-9 decisions)", "",
          f"| Case | Design | Population | Games | First to water {waterer}’s seedling from round 9 (farmer: games) | "
          f"Watering actions in rounds 9-14 (farmer: mean per game) |", "|---|---|---|---|---|---|"]
    n_rows = 0
    for (case, design, pop), rows in ordered:
        if not any(design.endswith(": " + c) for c in CONTINUATION_ORDER):
            continue
        n_rows += 1
        firsts: dict = defaultdict(int)
        for r in rows:
            fs = r["first_substitute"]["first_to_water_waterers_seedling"]
            firsts[fs["farmer"] if fs else "nobody"] += 1
        farmers = list(rows[0]["harvest"])
        div = ", ".join(f"{f} {sum(r['watering_division'].get(f, {}).get('window_actions', 0) for r in rows) / len(rows):.1f}"
                        for f in farmers)
        L.append(f"| {case} | {design} | {pop} | {len(rows)} | "
                 + ", ".join(f"{k}: {v}" for k, v in sorted(firsts.items(), key=lambda kv: (-kv[1], kv[0]))) + f" | {div} |")
    if not n_rows:
        L.append("|  |  |  | 0 |  |  |")
    L += ["",
          "## Matched decisions", "",
          "| Population | Policy or group | Family | Scenario | Instructions | Cell | Trials | Option probabilities (agents) or frequencies (people) |",
          "|---|---|---|---|---|---|---|---|"]
    if not summary:
        L.append("|  |  |  |  |  |  |  |  |")
    for row in sorted(summary, key=lambda r: (r["population"], str(r["policy"]), r["family"], str(r["scenario"]), r["instructions"])):
        cell = {k: v for k, v in row.items() if k not in ("population", "policy", "family", "scenario", "instructions",
                                                          "n_trials", "mean_prob", "sampled_freq", "n_draws")}
        dist = row["mean_prob"] or row["sampled_freq"] or {}
        L.append(f"| {row['population']} | {row['policy']} | {row['family']} | {row['scenario'] or ''} | {row['instructions']} | "
                 f"{json.dumps(cell)} | {row['n_trials']} | " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(dist.items())) + " |")
    L += ["", "## Rescues and needless favors in matched decisions", "",
          "| Population | Policy or group | Family | Scenario | Instructions | Urgent needs | Rescue rate | "
          "Unnecessary requests | Needless-favor rate |", "|---|---|---|---|---|---|---|---|---|"]
    if not rates:
        L.append("|  |  |  |  |  |  |  |  |  |")
    for k, v in sorted(rates.items()):
        pop, pol, fam, scen, instr = k.split("|")  # key format from metrics.matched_help_rates
        L.append(f"| {pop} | {pol} | {fam} | {'' if scen == 'None' else scen} | {instr} | {v['urgent_needs']:.0f} | "
                 f"{_fmt(v['rescue_rate'])} | {v['unnecessary_requests']:.0f} | {_fmt(v['needless_favor_rate'])} |")
    L += ["", "## People and agents: change with practice", "",
          "Practice effect = (after − before) in the generosity-practice group minus (after − before) in the "
          "farm-practice group, within each population, on the matched trials people see (no reminder, no bonus). "
          "Intervals are 95% cluster-bootstrap intervals over independent units (human teams, training runs). "
          f"Pre-registered margin: {margin if margin is not None else ''}. The verdict is 'similar' only when the whole "
          "interval for the agents − people difference lies inside ± the margin, 'different' when it lies wholly "
          "outside, and 'unresolved' otherwise. Either verdict concerns behavior on these trials only.", "",
          "| Measure | People: effect [95% CI] | Agents: effect [95% CI] | Agents − people [95% CI] | "
          "Units (population:group) | Verdict |", "|---|---|---|---|---|---|"]
    from .metrics import SIMILARITY_MEASURES

    for m, label in SIMILARITY_MEASURES.items():
        res = (similarity or {}).get(m)
        if not res:
            L.append(f"| {label} |  |  |  |  |  |")
            continue
        did, dci = res.get("did", {}), res.get("did_ci", {})
        units = ", ".join(f"{k} {v}" for k, v in sorted(res.get("units", {}).items()))
        cell = lambda pop: (f"{did[pop]:.2f} {_ci(dci.get(pop))}" if did.get(pop) is not None else "")
        diff = f"{res['difference']:.2f} {_ci(res.get('difference_ci'))}" if res.get("difference") is not None else ""
        L.append(f"| {label} | {cell('human')} | {cell('agent')} | {diff} | {units} | {res.get('verdict', '')} |")
    return "\n".join(L) + "\n"
