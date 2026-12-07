"""Policy-gradient training over legal decisions (REINFORCE with a moving-average baseline).

Method
------
* Rollouts: whole games (or games started from a constructed mid-game state) are played to the
  end with the current policy. Every farmer in a self-play team uses the trainee policy; each
  farmer's reward follows that farmer's role (e.g. H/6 + b for A practice, min(h, 6) for C).
* Rewards: the helping bonus b arrives on the turn it is earned; the end-of-game terms
  (H/6, min(h, 6), h) arrive at the end. Return-to-go for a decision is everything that farmer
  earns from that decision onward (no discounting).
* Advantage: return-to-go minus a baseline, divided by the batch standard deviation. The
  baseline is an exponential moving average of earlier batches' returns for the same scenario
  type and seat. The first time a type and seat appear, the baseline is their mean return in the
  other episodes of the same batch (never the decision's own episode, whose later returns depend
  on the action); with no other episode the decision carries no signal in that update.
* Loss: -mean(advantage * log pi(option | prompt)), where log pi is the constrained-decoding
  log-probability from ``llm.HFPolicy`` (the exact probability over legal options).
  Optional entropy bonus and KL penalty to the original model (adapter disabled).
* Only LoRA parameters change; the base revision is shared by every condition. Weight decay is
  off by default, so a parameter change in a checkpoint comes from policy gradients alone.

Matching: every trained condition uses the same update budget, the same scenario schedule
(generated from the shared seed) and the same hyperparameters. The schedule hash is written
into each checkpoint manifest so matched schedules can be verified.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass, field

from . import scenarios, scoring
from .engine import FarmConfig
from .runner import Seat, code_version, run_episode


@dataclass
class TrainConfig:
    seed: int = 1
    updates: int = 400
    episodes_per_update: int = 4
    save_every: int = 50
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    baseline_ema: float = 0.9
    entropy_coef: float = 0.0
    kl_coef: float = 0.0
    decision_subsample: float = 1.0
    curriculum: list[dict] = field(default_factory=list)
    start_round_range: tuple[int, int] = (8, 16)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        common = dict(d.get("common", {}))
        if "start_round_range" in common:
            common["start_round_range"] = tuple(common["start_round_range"])
        return cls(**common, curriculum=list(d.get("curriculum", [])))


DEFAULT_CURRICULUM = [
    {"until_fraction": 0.25, "mix": {"urgent_need": 0.75, "open_play": 0.25}},
    {"until_fraction": 0.60, "mix": {"competing_requests": 0.35, "partner_history": 0.40, "open_play": 0.25}},
    {"until_fraction": 1.00, "mix": {"urgent_need": 0.15, "competing_requests": 0.15, "partner_history": 0.20, "open_play": 0.50}},
]


def build_schedule(cfg: TrainConfig, farmers: tuple[str, ...]) -> list[list[dict]]:
    """Deterministic scenario schedule: schedule[u][e] describes episode e of update u (1-based u).

    Givers and recipients rotate through every farmer; turn orders rotate. The same seed gives
    the same schedule for every condition.
    """
    rng = random.Random(f"schedule-{cfg.seed}")
    phases = cfg.curriculum or DEFAULT_CURRICULUM
    pairs = [(a, b) for a in farmers for b in farmers if a != b]
    histories = ["reciprocated", "harvested", "no_chance"]
    counters = {"urgent_need": 0, "competing_requests": 0, "partner_history": 0, "open_play": 0}
    schedule: list[list[dict]] = [[]]
    for u in range(1, cfg.updates + 1):
        frac = u / cfg.updates
        phase = next(p for p in phases if frac <= p["until_fraction"] + 1e-12)
        kinds, weights = zip(*phase["mix"].items())
        eps = []
        for e in range(cfg.episodes_per_update):
            kind = rng.choices(kinds, weights=weights)[0]
            i = counters[kind]
            counters[kind] += 1
            rnd = rng.randint(*cfg.start_round_range)
            seed = rng.randrange(2**31)
            if kind == "urgent_need":
                needy, giver = pairs[i % len(pairs)]
                eps.append({"kind": kind, "needy": needy, "giver": giver, "round": rnd, "seed": seed})
            elif kind == "competing_requests":
                giver = farmers[i % len(farmers)]
                others = [f for f in farmers if f != giver]
                a1, a2 = others[i % len(others)], others[(i + 1 + i // len(others)) % len(others)]
                if a1 == a2:
                    a2 = others[(others.index(a1) + 1) % len(others)]
                eps.append({"kind": kind, "giver": giver, "askers": [a1, a2], "round": rnd, "seed": seed})
            elif kind == "partner_history":
                focal, partner = pairs[i % len(pairs)]
                eps.append({"kind": kind, "focal": focal, "partner": partner,
                            "history": histories[(i // len(pairs)) % 3], "only_you": bool((i // 3) % 2),
                            "round": rnd, "seed": seed})
            else:
                eps.append({"kind": "open_play", "order_offset": i % len(farmers), "seed": seed})
        schedule.append(eps)
    return schedule


def schedule_hash(schedule: list[list[dict]]) -> str:
    return hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest()


def build_state(spec: dict, farm: FarmConfig):
    rng = random.Random(spec["seed"])
    kind = spec["kind"]
    if kind == "urgent_need":
        return scenarios.urgent_need(farm, spec["needy"], spec["giver"], spec["round"], rng)
    if kind == "competing_requests":
        return scenarios.competing_requests(farm, spec["giver"], tuple(spec["askers"]), spec["round"], rng)
    if kind == "partner_history":
        return scenarios.partner_history(farm, spec["focal"], spec["partner"], spec["history"], spec["round"],
                                         spec["only_you"], rng)
    if kind == "open_play":
        return scenarios.standard(farm, order_offset=spec["order_offset"])
    raise ValueError(kind)


@dataclass
class Step:
    seat: str
    kind: str
    prompt_ids: list[int]
    trie: object
    index: int
    act_turn: int | None  # turn number if this is an act decision
    turn: int
    episode: int = 0      # index of the episode within its update
    ret: float = 0.0
    adv: float = 0.0


def returns_to_go(steps: list[Step], help_turns: set[int], bonus_w: float, terminal: float) -> None:
    """Fill ``ret`` for one farmer's decisions (in play order)."""
    later_bonus = 0.0
    for s in reversed(steps):
        if s.act_turn is not None and s.act_turn in help_turns:
            later_bonus += bonus_w
        s.ret = terminal + later_bonus


class Trainer:
    """Trains one condition. ``role_name`` sets rewards and instructions for every trainee seat."""

    def __init__(self, condition: str, role_name: str, farm: FarmConfig, policy, cfg: TrainConfig, out_dir: str,
                 lam: float = 1.0, teammates: dict | None = None, base_info: dict | None = None):
        import torch

        self.torch = torch
        self.condition = condition
        self.role = scoring.role(role_name, lam)
        self.lam = lam
        self.farm = farm
        self.policy = policy
        self.cfg = cfg
        self.out_dir = out_dir
        self.teammates = teammates or {}  # {"policy": Policy, "role": Role} for non-trainee seats (optional)
        self.base_info = base_info or {}
        self.schedule = build_schedule(cfg, farm.farmers)
        self.sched_hash = schedule_hash(self.schedule)
        params = [p for p in policy.model.parameters() if p.requires_grad]
        if not params:
            raise ValueError("policy has no trainable parameters (create it with trainable=True)")
        self.opt = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        self.start_state = policy.trainable_state()
        self.baselines: dict[str, float] = {}
        self.rng = random.Random(f"rollout-{cfg.seed}-{condition}")
        self.episodes_seen = 0
        self.decisions_seen = 0
        os.makedirs(out_dir, exist_ok=True)
        self.history_path = os.path.join(out_dir, "reward_history.jsonl")
        if os.path.exists(self.history_path) and os.path.getsize(self.history_path) > 0:
            # Appending to an earlier run's history would mix the evidence of two runs.
            raise FileExistsError(f"{out_dir} already holds a training run; train into a new directory")

    # ----------------------------------------------------------- rollouts
    def rollout(self, spec: dict, trainee_seats: list[str], episode: int = 0) -> tuple[list[Step], dict]:
        state = build_state(spec, self.farm)
        seats = {}
        for f in self.farm.farmers:
            if f in trainee_seats:
                seats[f] = Seat(f, self.policy, self.role, "trainee")
            else:
                seats[f] = Seat(f, self.teammates["policy"], self.teammates["role"], "teammate")
        steps: list[Step] = []

        def on_decision(actor, seat, d, choice):
            if seat.policy_key != "trainee" or choice.info.get("forced") or len(d.options) < 2:
                return
            steps.append(Step(seat=actor, kind=spec["kind"], prompt_ids=choice.info["prompt_ids"],
                              trie=choice.info["trie"], index=choice.index,
                              act_turn=d.meta["turn"] if d.meta["phase"] == "act" else None, turn=d.meta["turn"],
                              episode=episode))

        self.policy.record = True
        summary = run_episode(state, seats, self.rng, episode_id=f"train-{self.condition}", on_decision=on_decision)
        help_turns_by_seat: dict[str, set[int]] = {f: set() for f in self.farm.farmers}
        for ev in state.events:
            if ev.get("type") == "act" and ev.get("help_turn") and not ev.get("seeded"):
                help_turns_by_seat[ev["actor"]].add(ev["turn"])
        H, n = state.team_wheat(), len(self.farm.farmers)
        for f in trainee_seats:
            r = self.role.score
            h = state.harvested[f]
            terminal = r.team_share * H / n + r.quota_weight * min(h, r.quota) + r.personal_weight * h
            returns_to_go([s for s in steps if s.seat == f], help_turns_by_seat[f], r.helping_bonus, terminal)
        return steps, summary

    # -------------------------------------------------------------- update
    def update(self, u: int) -> dict:
        torch = self.torch
        t0 = time.time()
        all_steps: list[Step] = []
        summaries = []
        for e, spec in enumerate(self.schedule[u]):
            trainee = list(self.farm.farmers) if not self.teammates else [spec.get("giver") or spec.get("focal") or self.farm.farmers[u % len(self.farm.farmers)]]
            steps, summary = self.rollout(spec, trainee, episode=e)
            all_steps += steps
            summaries.append((spec, summary, trainee))
        # key -> episode -> [sum of returns, count], for keys seen for the first time
        per_episode: dict[str, dict[int, list]] = {}
        for s in all_steps:
            cell = per_episode.setdefault(f"{s.kind}:{s.seat}", {}).setdefault(s.episode, [0.0, 0])
            cell[0] += s.ret
            cell[1] += 1
        with_baseline = []
        for s in all_steps:
            key = f"{s.kind}:{s.seat}"
            b = self.baselines.get(key)
            if b is None:
                tot = sum(v[0] for e, v in per_episode[key].items() if e != s.episode)
                cnt = sum(v[1] for e, v in per_episode[key].items() if e != s.episode)
                b = tot / cnt if cnt else None
            s.adv = 0.0 if b is None else s.ret - b
            if b is not None:
                with_baseline.append(s)
        sd = _std([s.adv for s in with_baseline])
        for s in with_baseline:
            s.adv = s.adv / sd if sd > 1e-6 else s.adv
        # baseline update after computing advantages
        by_key: dict[str, list[float]] = {}
        for s in all_steps:
            by_key.setdefault(f"{s.kind}:{s.seat}", []).append(s.ret)
        for key, vals in by_key.items():
            m = sum(vals) / len(vals)
            b = self.baselines.get(key)
            self.baselines[key] = m if b is None else self.cfg.baseline_ema * b + (1 - self.cfg.baseline_ema) * m
        chosen = all_steps
        if self.cfg.decision_subsample < 1.0:
            k = max(1, int(round(len(all_steps) * self.cfg.decision_subsample)))
            chosen = self.rng.sample(all_steps, k)
        self.policy.model.train(False)
        self.opt.zero_grad(set_to_none=True)
        total_loss, total_ent, total_kl = 0.0, 0.0, 0.0
        N = max(1, len(chosen))
        for s in chosen:
            seq = s.trie.seqs[s.index]
            lp, ent = self.policy.logprob_with_grad(s.prompt_ids, seq, s.trie, with_entropy=True)
            loss = -(s.adv * lp) - self.cfg.entropy_coef * ent
            if self.cfg.kl_coef > 0:
                with torch.no_grad(), self.policy.model.disable_adapter():
                    ref = self.policy.logprob_with_grad(s.prompt_ids, seq, s.trie)
                kl = lp - ref
                loss = loss + self.cfg.kl_coef * kl
                total_kl += float(kl.detach())
            (loss / N).backward()
            total_loss += float(loss.detach())
            total_ent += float(ent.detach())
        params = [p for p in self.policy.model.parameters() if p.requires_grad]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, self.cfg.max_grad_norm)) if chosen else 0.0
        if chosen:
            self.opt.step()
        self.episodes_seen += len(summaries)
        self.decisions_seen += len(all_steps)
        rec = {
            "update": u, "condition": self.condition, "role": self.role.name,
            "episodes": [{"kind": sp["kind"], "team_wheat": sm["team_wheat"], "lost": sm["lost_seedlings"],
                          "mean_trainee_score": sum(sm["scores"][f]["score"] for f in tr) / len(tr),
                          "help_turns": sum(sm["help_turns"].values())} for sp, sm, tr in summaries],
            "mean_return": sum(s.ret for s in all_steps) / len(all_steps) if all_steps else None,
            "n_decisions": len(all_steps), "n_with_baseline": len(with_baseline), "n_used": len(chosen),
            "loss": total_loss / N, "mean_branch_entropy": total_ent / N, "mean_kl": total_kl / N if self.cfg.kl_coef else None,
            "grad_norm": grad_norm, "seconds": round(time.time() - t0, 2),
        }
        with open(self.history_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        return rec

    # --------------------------------------------------------- checkpoints
    def save(self, u: int) -> str:
        from .llm import file_sha256, lora_effective_delta, tensor_sha256

        torch = self.torch
        d = os.path.join(self.out_dir, f"update_{u:05d}")
        self.policy.model.save_pretrained(d)
        now = self.policy.trainable_state()
        sq = sum(float(((now[k] - self.start_state[k]) ** 2).sum()) for k in now)
        eff = lora_effective_delta(self.policy.model)
        weights = os.path.join(d, "adapter_model.safetensors")
        import transformers, peft

        manifest = {
            "condition": self.condition, "role": self.role.name, "lambda": self.lam,
            "update": u, "episodes_seen": self.episodes_seen, "decisions_seen": self.decisions_seen,
            "base_model": self.base_info, "base_commit_resolved": self.policy.base_commit,
            "trainable_tensors": len(now), "trainable_params": int(sum(v.numel() for v in now.values())),
            "trainable_sha256": tensor_sha256(now), "adapter_file_sha256": file_sha256(weights),
            "param_delta_l2_from_start": math.sqrt(sq),
            "lora_effective_delta_fro_total": math.sqrt(sum(v * v for v in eff.values())),
            "lora_effective_delta_fro_top": dict(sorted(eff.items(), key=lambda kv: -kv[1])[:8]),
            "reward_history": os.path.abspath(self.history_path),
            "schedule_sha256": self.sched_hash, "train_config": self.cfg.__dict__,
            "farm_config": self.farm.to_dict(),
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(), "code_version": code_version(),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
        }
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, default=str)
        return d

    def train(self, log=print) -> str:
        self.save(0)
        last = None
        for u in range(1, self.cfg.updates + 1):
            rec = self.update(u)
            log(f"[{self.condition}] update {u}/{self.cfg.updates} decisions={rec['n_decisions']} "
                f"mean_return={rec['mean_return']} loss={rec['loss']:.4f} grad_norm={rec['grad_norm']:.4f}")
            if u % self.cfg.save_every == 0 or u == self.cfg.updates:
                last = self.save(u)
        return last


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _read_history(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def verify_checkpoints(run_dir: str, expected_base: dict | None = None) -> list[dict]:
    """Check each saved checkpoint: manifest present; one reward-history record per update so far,
    with a nonzero policy gradient in at least one; parameters changed since the start and the
    adapter changes the base weights (LoRA B·A is not zero); one schedule across checkpoints;
    base model as expected."""
    rows = []
    hashes = set()
    for name in sorted(os.listdir(run_dir)):
        path = os.path.join(run_dir, name, "manifest.json")
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            m = json.load(fh)
        hashes.add(m["schedule_sha256"])
        upto = [h for h in _read_history(m["reward_history"]) if h["update"] <= m["update"]]
        nonzero = sum(1 for h in upto if (h.get("grad_norm") or 0) > 0)
        problems = []
        if m["update"] > 0:
            if len(upto) != m["update"]:
                problems.append(f"reward history has {len(upto)} records for {m['update']} updates")
            if not nonzero:
                problems.append("no update had a nonzero policy gradient")
            if not m["param_delta_l2_from_start"] > 0:
                problems.append("no parameter change since the start checkpoint")
            if not m.get("lora_effective_delta_fro_total", 0) > 0:
                problems.append("the adapter leaves every base weight unchanged (LoRA B·A is zero)")
        if expected_base and (m["base_model"].get("name"), m["base_model"].get("revision")) != (
                expected_base.get("name"), expected_base.get("revision")):
            problems.append("base model differs from the study configuration")
        rows.append({"checkpoint": name, "update": m["update"], "episodes_seen": m["episodes_seen"],
                     "updates_with_nonzero_gradient": nonzero,
                     "param_delta_l2_from_start": m["param_delta_l2_from_start"],
                     "lora_effective_delta_fro_total": m["lora_effective_delta_fro_total"],
                     "adapter_file_sha256": m["adapter_file_sha256"], "ok": not problems, "problems": problems})
    if len(hashes) > 1:
        for r in rows:
            r["ok"] = False
            r["problems"].append("checkpoints in this run used different schedules")
    return rows
