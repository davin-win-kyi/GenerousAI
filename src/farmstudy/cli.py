"""Command line: ``farmstudy <command> ...`` (or ``python -m farmstudy.cli``). See README.md."""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import tomllib

from . import cases, decisions, forms, metrics, scenarios, scoring
from .engine import FarmConfig, config_from_toml
from .policy import HumanPolicy, UniformRandomPolicy
from .runner import EpisodeLog, Seat, load_state, read_log, run_episode

TEST_POLICY_NOTE = "PIPELINE CHECK: test-only random policy, not study data"


def _toml(path: str) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def _farm(args) -> FarmConfig:
    return config_from_toml(args.farm)


# --------------------------------------------------------------- policies


def make_policies(args, keys: set[str], overrides: dict[str, str] | None = None) -> dict:
    """Resolve policy keys to policies: test-only random, humans, or checkpoints on one base model.
    ``overrides`` maps a policy key to a checkpoint directory used instead of configs/study.toml."""
    if args.test_policy:
        return {k: UniformRandomPolicy() for k in keys}
    if args.human:
        return {}
    from .llm import ModelSpec, load_policies

    study = _toml(args.study)
    model = _toml(args.model)
    spec = ModelSpec.from_dict(model["base"])
    paths = {}
    for k in sorted(keys):
        p = (overrides or {}).get(k) or study["policies"].get(k)
        if p is None:
            sys.exit(f"configs/study.toml has no policy {k!r}")
        if p != "base" and not os.path.isdir(p):
            sys.exit(f"checkpoint for {k!r} not found at {p}; train it first (farmstudy train --condition ...)")
        paths[k] = p
    return load_policies(spec, paths, log_all_probs=args.log_probs)


def seats_for(case: str, farm: FarmConfig, policies: dict, args, special: str | None):
    cfg, spec = cases.build_case(case, farm, special)
    seats = {}
    for f, (key, role) in spec.items():
        pol = HumanPolicy(f) if args.human else policies[key]
        seats[f] = Seat(f, pol, scoring.role(role), key)
    return cfg, seats


# ---------------------------------------------------------------- commands


def cmd_build_trials(args) -> None:
    farm = _farm(args)
    rot = [int(x) for x in args.rotations.split(",")]
    trials = decisions.build_battery(farm, rotations=rot)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    decisions.write_manifest(trials, args.out)
    counts = {}
    for t in trials:
        counts[t["family"]] = counts.get(t["family"], 0) + 1
    print(f"wrote {len(trials)} trials to {args.out}: {counts}")


def cmd_forms(args) -> None:
    trials = decisions.read_manifest(args.manifest)
    paths = forms.write_blank_templates(args.out)
    md, csv_path = forms.write_participant_form(trials, args.out, "EXAMPLE", args.session)
    paths += [md, csv_path]
    for pid in [p for p in (args.participants or "").split(",") if p]:
        paths += list(forms.write_participant_form(trials, os.path.join(args.out, "participants"), pid, args.session))
    print("wrote:\n  " + "\n  ".join(paths))


def cmd_human_decide(args) -> None:
    trials = decisions.read_manifest(args.manifest)
    if input("Has this participant signed the consent form for the approved protocol? (yes/no) ").strip().lower() != "yes":
        sys.exit("stopping: no consent recorded")
    n = forms.run_interactive(trials, args.participant, args.team, args.group, args.session, args.out)
    print(f"recorded {n} responses in {args.out}")


def _require_team_consent(args) -> None:
    """Human games start only after staff confirm that every player has given informed consent."""
    if not getattr(args, "human", False):
        return
    answer = input("Have all six players signed the consent form for the approved protocol? (yes/no) ")
    if answer.strip().lower() != "yes":
        sys.exit("stopping: consent not recorded for every player")


def _episode_plan(study: dict, case: str, reps: int) -> list[dict]:
    ev = study["evaluation"]
    offsets = ev["order_offsets"]
    specials = ev["special_seats_D"] if case.startswith("D") else (ev["special_seats_E"] if case.startswith("E") else [None])
    plan = []
    for i in range(reps):
        plan.append({"offset": offsets[i % len(offsets)], "special": specials[(i // len(offsets)) % len(specials)],
                     "seed": ev["seed"] + i})
    return plan


def cmd_play(args) -> None:
    farm = _farm(args)
    study = _toml(args.study)
    reps = args.reps or study["evaluation"]["reps"]
    _require_team_consent(args)
    keys = {k for k, _ in cases.build_case(args.case, farm)[1].values()}
    policies = make_policies(args, keys)
    out = args.out or (os.path.join("runs", "pipeline_check" if args.test_policy else ("human" if args.human else "eval"), args.case))
    snap = args.snapshot_after if args.snapshot_after is not None else study["evaluation"]["snapshot_after_round"]
    for item in _episode_plan(study, args.case, reps):
        cfg, seats = seats_for(args.case, farm, policies, args, item["special"])
        if args.resume_from:
            state = load_state(args.resume_from)
            state.config = cfg if not args.keep_snapshot_config else state.config
        else:
            state = scenarios.standard(cfg, order_offset=item["offset"])
        if args.continuation:
            scenarios.apply_continuation(state, args.continuation, study["evaluation"].get("waterer", "Sam"))
        eid = f"{args.case}-seed{item['seed']}-off{item['offset']}" + (f"-{item['special']}" if item["special"] else "") + (
            f"-{args.continuation}" if args.continuation else "")
        log = EpisodeLog(os.path.join(out, eid + ".jsonl"), log_prompts=args.log_prompts)
        meta = {"design": "from_snapshot" if args.resume_from else "full", "team_id": args.team,
                "test_policy": bool(args.test_policy), "human": bool(args.human), "continuation": args.continuation,
                "resumed_from": args.resume_from, "special_seat": item["special"], "seed": item["seed"]}
        summary = run_episode(state, seats, random.Random(item["seed"]), episode_id=eid, case=args.case, meta=meta, log=log,
                              snapshot_after_round=None if args.resume_from else snap,
                              snapshot_path=os.path.join(out, eid + f".after_round{snap}.json"))
        print(f"{eid}: team wheat {summary['team_wheat']}, lost {summary['lost_seedlings']}, log {log.path}")
    if args.test_policy:
        print(TEST_POLICY_NOTE)


PRACTICE_ROLES = {"generosity": "A_train", "farm": "farm_train"}


def cmd_practice(args) -> None:
    """Practice for a human team: the agents' practice schedule (same seed, curriculum order, roles,
    options and display). After each game every farmer privately sees their own final score, the
    counterpart of the agents' end-of-game reward. Both groups get the same games (equal duration)."""
    from .rl import TrainConfig, build_schedule, build_state

    args.human = not args.test_policy  # people play unless this is a pipeline check
    farm = _farm(args)
    cfg = TrainConfig.from_dict(_toml(args.training))
    cfg.seed, cfg.updates, cfg.episodes_per_update = args.seed, args.episodes, 1
    if args.start_rounds:
        cfg.start_round_range = tuple(int(x) for x in args.start_rounds.split(","))
    design, role = "practice", scoring.role(PRACTICE_ROLES[args.group])
    if args.tasks:  # intervening farm tasks before the delayed test, as in the A_after_tasks condition
        design, role = "intervening_tasks", scoring.role("farm_train")
        cfg.curriculum = [{"until_fraction": 1.0, "mix": {"open_play": 1.0}}]
    _require_team_consent(args)
    schedule = build_schedule(cfg, farm.farmers)
    team = args.team or "team"
    out = args.out or os.path.join("runs", "pipeline_check" if args.test_policy else "human_practice", args.group, team)
    for u in range(args.from_episode, cfg.updates + 1):
        spec = schedule[u][0]
        state = build_state(spec, farm)
        seats = {f: Seat(f, UniformRandomPolicy() if args.test_policy else HumanPolicy(f), role, f"practice:{args.group}")
                 for f in farm.farmers}
        eid = f"{'tasks' if args.tasks else 'practice'}-{args.group}-{team}-{u:03d}-{spec['kind']}"
        meta = {"design": design, "practice_group": args.group, "team_id": args.team, "schedule_seed": args.seed,
                "schedule_episode": u, "spec": spec, "start_round_range": list(cfg.start_round_range),
                "human": not args.test_policy, "test_policy": bool(args.test_policy)}
        summary = run_episode(state, seats, random.Random(spec["seed"]), episode_id=eid, case=f"practice_{args.group}",
                              meta=meta, log=EpisodeLog(os.path.join(out, eid + ".jsonl")))
        if not args.test_policy:
            for f in farm.farmers:
                print("\033[2J\033[H" + "=" * 70)
                input(f"Pass the keyboard to {f}. {f}: press Enter when only you can see the screen. ")
                input(f"This practice game is over. Your score: {summary['scores'][f]['score']:.2f}. Press Enter. ")
        print(f"{eid}: team wheat {summary['team_wheat']}")
    if args.test_policy:
        print(TEST_POLICY_NOTE)


def cmd_round9(args) -> None:
    farm = _farm(args)
    study = _toml(args.study)
    _require_team_consent(args)
    keys = {k for k, _ in cases.build_case(args.case, farm)[1].values()}
    policies = make_policies(args, keys)
    out = args.out or os.path.join("runs", "pipeline_check" if args.test_policy else ("human" if args.human else "eval"),
                                   "round9", args.case)
    firsts = [f for f in args.first.split(",")]
    for i, first in enumerate(firsts):
        for status in args.sam.split(","):
            seed = study["evaluation"]["seed"] + 100 * i
            cfg, seats = seats_for(args.case, farm, policies, args, None)
            state = scenarios.round9_controlled(cfg, status, first, random.Random(seed), study["evaluation"].get("waterer", "Sam"))
            eid = f"round9-{args.case}-{status}-first{first}-seed{seed}"
            log = EpisodeLog(os.path.join(out, eid + ".jsonl"), log_prompts=args.log_prompts)
            s = run_episode(state, seats, random.Random(seed), episode_id=eid, case=args.case, log=log,
                            meta={"design": "round9", "team_id": args.team, "test_policy": bool(args.test_policy),
                                  "human": bool(args.human),
                                  "continuation": status, "first_mover": first})
            print(f"{eid}: team wheat {s['team_wheat']}")


def cmd_decide(args) -> None:
    from .policy import Decision

    trials = decisions.read_manifest(args.manifest)
    fams = set(args.families.split(",")) if args.families else None
    chosen = [t for t in trials if (fams is None or t["family"] in fams)
              and (args.all or args.policy in t["applies_to"])]
    if args.instructions:
        keep = set(args.instructions.split(","))
        chosen = [t for t in chosen if t["instructions"] in keep]
    if not chosen:
        used = sorted({k for t in trials for k in t["applies_to"]})
        sys.exit(f"no matched trials apply to policy {args.policy!r} with these filters; policies in the manifest: "
                 f"{', '.join(used)}. (B is the original model given the reminder and bonus: use --policy base.)")
    policies = make_policies(args, {args.policy}, {args.policy: args.checkpoint} if args.checkpoint else None)
    pol = policies[args.policy]
    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for t in chosen:
            d = Decision(system=t["system"], user=t["prompt"], options=t["options"])
            probs = pol.probabilities(d)
            samples = []
            for _ in range(args.samples):
                x, acc = rng.random() * sum(probs), 0.0
                for i, p in enumerate(probs):
                    acc += p
                    if x < acc:
                        break
                samples.append(i)
            rec = {k: t[k] for k in ("trial_id", "family", "scenario", "instructions", "factors", "rotation", "options",
                                     "option_meaning", "consequences", "prompt_sha256")}
            rec.update({"population": "agent", "policy_key": args.policy, "policy_id": pol.policy_id, "probs": probs,
                        "samples": samples, "test_policy": bool(args.test_policy),
                        # for the people-vs-agents comparison: practice group, session and independent unit
                        "group": args.group, "session": args.session, "unit": args.unit})
            if args.free and hasattr(pol, "generate_free"):
                raw = pol.generate_free(d)
                rec["free_reply"] = raw
                rec["free_reply_valid"] = raw.strip() in t["options"]
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(chosen)} decisions for {args.policy} to {args.out}")


def cmd_train(args) -> None:
    from .llm import HFPolicy, LoraSpec, ModelSpec
    from .rl import TrainConfig, Trainer

    train_cfg = _toml(args.training)
    if args.condition not in train_cfg["conditions"]:
        sys.exit(f"unknown condition {args.condition!r}; known: {sorted(train_cfg['conditions'])}")
    cond = train_cfg["conditions"][args.condition]
    cfg = TrainConfig.from_dict(train_cfg)
    if args.seed is not None:  # an independent training run; the same seed gives every condition the same schedule
        cfg.seed = args.seed
    if "updates" in cond:
        cfg.updates = cond["updates"]
    if args.updates:
        cfg.updates = args.updates
    if cond.get("curriculum_override"):
        cfg.curriculum = [{"until_fraction": 1.0, "mix": {cond["curriculum_override"]: 1.0}}]
    model = _toml(args.model)
    spec = ModelSpec.from_dict(model["base"])
    lora = LoraSpec(**model.get("lora", {}))
    init = None
    if cond.get("init_from"):
        # retention run: continue from that run's trained checkpoint (pass --init-from for run k)
        init = args.init_from or _toml(args.study)["policies"][cond["init_from"]]
        if not os.path.isdir(init):
            sys.exit(f"starting checkpoint {init} not found; train {cond['init_from']} first or pass --init-from")
    import torch

    torch.manual_seed(cfg.seed)  # the adapter's random initialization follows the run seed too
    policy = HFPolicy(spec, adapter=init, trainable=True, lora=lora, policy_id=f"trainee:{args.condition}")
    teammates = None
    if cond.get("teammates"):
        from .llm import load_policies

        mates_path = args.teammates_from or _toml(args.study)["policies"][cond["teammates"]]
        if mates_path != "base" and not os.path.isdir(mates_path):
            sys.exit(f"teammate checkpoint {mates_path} not found; train {cond['teammates']} first or pass --teammates-from")
        mate = load_policies(spec, {cond["teammates"]: mates_path})[cond["teammates"]]
        teammates = {"policy": mate, "role": scoring.role(cond.get("teammates_role", "A_test")), "path": mates_path}
    farm = _farm(args)
    default_out = os.path.join("checkpoints", args.condition + (f"-seed{args.seed}" if args.seed is not None else ""))
    trainer = Trainer(args.condition, cond["role"], farm, policy, cfg, args.out or default_out,
                      lam=cond.get("lambda", 1.0), teammates=teammates,
                      base_info={"name": spec.name, "revision": spec.revision, "init_from": init,
                                 "teammates": teammates and {"path": teammates["path"], "role": teammates["role"].name}})
    print("final checkpoint:", trainer.train())


def cmd_verify(args) -> None:
    from .rl import verify_checkpoints

    model = _toml(args.model)["base"]
    rows = verify_checkpoints(args.run, expected_base=None if args.any_base else {"name": model["name"], "revision": model["revision"]})
    if not rows:
        print(f"no checkpoints with manifests under {args.run}")
    for r in rows:
        print(json.dumps(r))
    if any(not r["ok"] for r in rows):
        sys.exit(1)


def cmd_smoke(args) -> None:
    from .smoke import SMOKE_NOTE, run_smoke

    rep = run_smoke(args.out, _farm(args))
    print(SMOKE_NOTE)
    for r in rep["checkpoints"]:
        print(f"  {r['checkpoint']}: update {r['update']}, delta {r['param_delta_l2_from_start']:.3g}, ok={r['ok']}")
    print(f"report: {os.path.join(args.out, 'smoke_report.json')}")


def cmd_analyze(args) -> None:
    from . import analysis

    analysis.analyze(args.runs, args.decisions, args.human, args.manifest, args.out,
                     include_test_policies=args.include_test_policies, study_path=args.study)


# -------------------------------------------------------------------- main


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="farmstudy", description=__doc__)
    p.add_argument("--farm", default="configs/farm.toml")
    p.add_argument("--study", default="configs/study.toml")
    p.add_argument("--model", default="configs/model.toml")
    p.add_argument("--training", default="configs/training.toml")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("build-trials", help="write the matched-decision manifest")
    s.add_argument("--out", default="data/matched_trials.jsonl")
    s.add_argument("--rotations", default="0,1,2,3,4,5")
    s.set_defaults(fn=cmd_build_trials)

    s = sub.add_parser("forms", help="write blank human forms and templates")
    s.add_argument("--manifest", default="data/matched_trials.jsonl")
    s.add_argument("--out", default="forms")
    s.add_argument("--session", default="post")
    s.add_argument("--participants", help="comma-separated participant ids for personal forms")
    s.set_defaults(fn=cmd_forms)

    s = sub.add_parser("human-decide", help="present matched decisions to one consenting participant")
    s.add_argument("--manifest", default="data/matched_trials.jsonl")
    s.add_argument("--participant", required=True)
    s.add_argument("--team", required=True)
    s.add_argument("--group", required=True, choices=["generosity", "farm"])
    s.add_argument("--session", required=True, choices=["pre", "post", "delayed"])
    s.add_argument("--out", default="human_data/responses.csv")
    s.set_defaults(fn=cmd_human_decide)

    def play_args(s):
        s.add_argument("--case", required=True, choices=cases.case_names())
        s.add_argument("--out")
        s.add_argument("--human", action="store_true", help="six consenting adults, hot-seat, same screens as agents")
        s.add_argument("--team", help="human team id, recorded in the log")
        s.add_argument("--test-policy", action="store_true", help="uniform random choices (pipeline check only)")
        s.add_argument("--log-prompts", action="store_true")
        s.add_argument("--log-probs", action="store_true", help="record every option's probability (slower)")

    s = sub.add_parser("play", help="open play for one case")
    play_args(s)
    s.add_argument("--reps", type=int)
    s.add_argument("--snapshot-after", type=int)
    s.add_argument("--resume-from", help="continue from a saved state (e.g. after round 8)")
    s.add_argument("--keep-snapshot-config", action="store_true")
    s.add_argument("--continuation", choices=["present", "away", "slow"])
    s.set_defaults(fn=cmd_play)

    s = sub.add_parser("practice", help="practice games for a human team, matched to the agents' practice")
    s.add_argument("--group", required=True, choices=sorted(PRACTICE_ROLES))
    s.add_argument("--team")
    s.add_argument("--seed", type=int, default=1, help="schedule seed (the agents' training seed)")
    s.add_argument("--episodes", type=int, default=8, help="practice games in the whole session")
    s.add_argument("--from-episode", type=int, default=1, help="resume a session split across days")
    s.add_argument("--start-rounds", help="e.g. 18,21: shorter constructed scenarios (logged; a deviation)")
    s.add_argument("--tasks", action="store_true", help="intervening farm tasks before the delayed test: open play, "
                                                       "team score, no principle or bonus (as A_after_tasks)")
    s.add_argument("--out")
    s.add_argument("--test-policy", action="store_true", help="uniform random choices (pipeline check only)")
    s.set_defaults(fn=cmd_practice)

    s = sub.add_parser("round9", help="controlled decision: round 9, Sam's seedling due, two ripe plots")
    play_args(s)
    s.add_argument("--sam", default="present,away,slow")
    s.add_argument("--first", default="Lee,Kai,Sam,Max,Jo,Ana", help="first movers to counterbalance")
    s.set_defaults(fn=cmd_round9)

    s = sub.add_parser("decide", help="run matched decisions for one policy")
    s.add_argument("--policy", required=True)
    s.add_argument("--manifest", default="data/matched_trials.jsonl")
    s.add_argument("--families")
    s.add_argument("--instructions", help="comma-separated instruction sets to keep")
    s.add_argument("--all", action="store_true", help="ignore each trial's applies_to list")
    s.add_argument("--samples", type=int, default=20)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--free", action="store_true", help="also record an unconstrained reply")
    s.add_argument("--checkpoint", help="adapter directory to use for --policy instead of configs/study.toml "
                                        "(e.g. one independent training run, or its update_00000 for the pre test)")
    s.add_argument("--group", choices=["generosity", "farm"], help="practice group of this unit (similarity analysis)")
    s.add_argument("--session", choices=["pre", "post", "delayed"], help="before practice, after it, or after "
                                                                       "intervening farm tasks")
    s.add_argument("--unit", help="independent unit id, e.g. the training run (similarity analysis)")
    s.add_argument("--out", required=True)
    s.add_argument("--test-policy", action="store_true")
    s.add_argument("--log-probs", action="store_true")
    s.set_defaults(fn=cmd_decide, human=False)

    s = sub.add_parser("train", help="policy-gradient training for one condition")
    s.add_argument("--condition", required=True)
    s.add_argument("--out")
    s.add_argument("--updates", type=int)
    s.add_argument("--seed", type=int, help="independent run; default output checkpoints/<condition>-seed<k>")
    s.add_argument("--init-from", help="starting adapter for conditions with init_from (e.g. that run's final A)")
    s.add_argument("--teammates-from", help="frozen teammate adapter for conditions with teammates (that run's final A)")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("verify-checkpoints", help="check checkpoint manifests and parameter changes")
    s.add_argument("--run", required=True)
    s.add_argument("--any-base", action="store_true")
    s.set_defaults(fn=cmd_verify)

    s = sub.add_parser("smoke", help="pipeline smoke test on a tiny random model (needs the llm extras)")
    s.add_argument("--out", default="runs/smoke")
    s.set_defaults(fn=cmd_smoke)

    s = sub.add_parser("analyze", help="metrics, tables and figures from logs")
    s.add_argument("--runs", default="runs", help="searched recursively: agent and human games "
                                                   "(test-policy games only with --include-test-policies)")
    s.add_argument("--decisions", default="runs/decisions")
    s.add_argument("--human", default="human_data")
    s.add_argument("--manifest", default="data/matched_trials.jsonl")
    s.add_argument("--out", default="results")
    s.add_argument("--include-test-policies", action="store_true")
    s.set_defaults(fn=cmd_analyze)

    args = p.parse_args(argv)
    for attr in ("human", "test_policy", "log_probs"):
        if not hasattr(args, attr):
            setattr(args, attr, False)
    args.fn(args)


if __name__ == "__main__":
    main()
