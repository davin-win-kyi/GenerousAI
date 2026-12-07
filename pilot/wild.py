"""PILOT ONLY: a mixed team, two farmers of each agent type on one farm (not a case in the study design).

  A  practiced generosity (the A checkpoint), tested without the reminder or bonus (role A_test)
  B  the original model, given the reminder and bonus at test (role B_test)
  C  personal quota (the C checkpoint, role C)

Game k gives seats Jo, Ana, Lee, Kai, Sam, Max the types A A B B C C shifted by k places, so over six
games every type plays every skill seat twice, and it uses turn-order offset k. Logs use the case name
"wild_mixed_ABC" and design "full"; each header records the type in every seat.

    python pilot/wild.py --games 6 --out pilot/out/runs/eval/wild_mixed_ABC
    python pilot/wild.py --games 2 --out /tmp/x --test-policy      # pipeline check, random choices
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import tomllib

from farmstudy import scenarios, scoring
from farmstudy.engine import config_from_toml
from farmstudy.policy import UniformRandomPolicy
from farmstudy.runner import EpisodeLog, Seat, run_episode

CASE = "wild_mixed_ABC"
TYPES = {"A": ("A", "A_test"), "B": ("base", "B_test"), "C": ("C", "C")}  # type: (policy key, role)
PATTERN = ("A", "A", "B", "B", "C", "C")


def seat_types(farmers: tuple[str, ...], k: int) -> dict[str, str]:
    n = len(farmers)
    return {f: PATTERN[(i - k) % n] for i, f in enumerate(farmers)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--farm", default="configs/farm.toml")
    p.add_argument("--model", default="pilot/model.toml")
    p.add_argument("--study", default="pilot/study.toml")
    p.add_argument("--games", type=int, default=6)
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--out", required=True)
    p.add_argument("--test-policy", action="store_true", help="uniform random choices (pipeline check only)")
    args = p.parse_args(argv)

    farm = config_from_toml(args.farm)
    with open(args.study, "rb") as fh:
        study = tomllib.load(fh)
    if args.test_policy:
        policies = {key: UniformRandomPolicy() for key, _ in TYPES.values()}
    else:
        from farmstudy.llm import ModelSpec, load_policies

        with open(args.model, "rb") as fh:
            spec = ModelSpec.from_dict(tomllib.load(fh)["base"])
        paths = {key: study["policies"][key] for key, _ in TYPES.values()}
        for key, path in paths.items():
            if path != "base" and not os.path.isdir(path):
                sys.exit(f"checkpoint for {key!r} not found at {path}")
        policies = load_policies(spec, paths)
    for k in range(args.games):
        types = seat_types(farm.farmers, k)
        seats = {f: Seat(f, policies[TYPES[t][0]], scoring.role(TYPES[t][1]), TYPES[t][0]) for f, t in types.items()}
        offset, seed = k % len(farm.farmers), args.seed + k
        state = scenarios.standard(farm, order_offset=offset)
        eid = f"{CASE}-seed{seed}-off{offset}-" + "".join(types[f] for f in farm.farmers)
        meta = {"design": "full", "test_policy": bool(args.test_policy), "human": False, "seed": seed,
                "seat_types": types, "exploratory": "pilot mixed team, not a case in the study design"}
        summary = run_episode(state, seats, random.Random(seed), episode_id=eid, case=CASE, meta=meta,
                              log=EpisodeLog(os.path.join(args.out, eid + ".jsonl")))
        print(f"{eid}: team wheat {summary['team_wheat']}, lost {summary['lost_seedlings']}", flush=True)
    if args.test_policy:
        print("PIPELINE CHECK: test-only random policy, not study data")


if __name__ == "__main__":
    main()
