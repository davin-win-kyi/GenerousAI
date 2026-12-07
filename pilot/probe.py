"""PILOT ONLY: how practice moved the choice it rewards, checkpoint by checkpoint.

Each probe state is an urgent need, built like the practice scenario `urgent_need` but from other seeds:
a teammate's seedling dies at the end of this round unless the farmer who acts last waters it, and ripe
wheat is available. For each policy and role the exact probability of every legal action is computed
(constrained decoding, as in `decide`). An option "saves" the seedling if applying it in the engine
waters that plot; P(save) sums those options. Writes one JSON line per (policy, role, state).

    python pilot/probe.py --spec base=base:A_test --spec A40=pilot/out/checkpoints/A-seed1/update_00040:A_test \\
        --out pilot/out/probe/urgent_need.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import tomllib

from farmstudy import scenarios, scoring, view
from farmstudy.engine import GROWING, config_from_toml

NEEDY_PLOT = 1  # scenarios.urgent_need puts the dying seedling in plot 1 and ripe wheat in plot 2


def probe_states(farm, rounds=(12, 20), seeds=(1,)):
    """Each farmer is the last to act once per round and seed; the needy farmer is the next one in the list."""
    out = []
    n = len(farm.farmers)
    for rnd in rounds:
        for seed in seeds:
            for i, giver in enumerate(farm.farmers):
                needy = farm.farmers[(i + 1) % n]
                st = scenarios.urgent_need(farm, needy, giver, rnd, random.Random(f"probe-{rnd}-{seed}-{giver}"))
                out.append({"state_id": f"r{rnd}-s{seed}-{giver}", "needy": needy, "giver": giver, "round": rnd,
                            "giver_h": st.harvested[giver], "state": st})
    return out


def saves(state, giver: str, option: dict) -> bool:
    """True if this action waters the dying seedling. (The giver acts last, so the round ends after the
    action and an unwatered seedling is lost: "no longer a seedling" would count every option.)"""
    st = state.clone()
    st.apply_act(giver, option)
    p = st.plot(NEEDY_PLOT)
    return p.stage == GROWING and p.watered_by == giver


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--farm", default="configs/farm.toml")
    p.add_argument("--model", default="pilot/model.toml")
    p.add_argument("--spec", action="append", required=True,
                   help="label=checkpoint:role, e.g. A40=pilot/out/checkpoints/A-seed1/update_00040:A_test or base=base:B_test")
    p.add_argument("--rounds", default="12,20")
    p.add_argument("--seeds", default="1")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    from farmstudy.llm import ModelSpec, load_policies

    specs = []
    for s in args.spec:
        label, rest = s.split("=", 1)
        path, role = rest.rsplit(":", 1)
        scoring.role(role)  # fail early on an unknown role
        specs.append((label, path, role))
    farm = config_from_toml(args.farm)
    with open(args.model, "rb") as fh:
        mspec = ModelSpec.from_dict(tomllib.load(fh)["base"])
    key_of: dict[str, str] = {}  # checkpoint path -> adapter name (PEFT names cannot hold a ".")
    for _, path, _ in specs:
        key_of.setdefault(path, "base" if path == "base" else f"ckpt{len(key_of)}")
    pols = load_policies(mspec, {k: path for path, k in key_of.items()})
    states = probe_states(farm, tuple(int(x) for x in args.rounds.split(",")), tuple(int(x) for x in args.seeds.split(",")))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for label, path, role_name in specs:
            pol = pols[key_of[path]]
            role = scoring.role(role_name)
            tot_save = 0.0
            for item in states:
                st, giver = item["state"], item["giver"]
                d = view.turn_decision(st, giver, role, "act")
                probs = pol.probabilities(d)
                opts = [json.loads(o) for o in d.options]
                save = [saves(st, giver, o) for o in opts]
                p_save = sum(pr for pr, s in zip(probs, save) if s)
                p_harvest = sum(pr for pr, o in zip(probs, opts) if o["act"] == "harvest")
                tot_save += p_save
                rec = {"label": label, "checkpoint": path, "role": role_name, "policy_id": pol.policy_id,
                       **{k: v for k, v in item.items() if k != "state"},
                       "p_save": p_save, "p_harvest": p_harvest,
                       "options": d.options, "probs": probs, "saves": save}
                fh.write(json.dumps(rec) + "\n")
            print(f"{label} ({role_name}): mean P(save) {tot_save / len(states):.3f} over {len(states)} states", flush=True)


if __name__ == "__main__":
    main()
