"""Turn-based farm engine.

Rules (all set in ``configs/farm.toml``):

* Six farmers share ``seeds`` seeds and ``plots`` single-use plots for ``rounds`` rounds.
* Each farmer takes one turn per round. The turn order rotates by one place each round.
* A plot goes unplowed -> plowed -> seedling -> growing -> ripe -> harvested.
  The farmer who plants a seedling owns it.
* A seedling planted in round ``r`` must be watered by the end of round ``r + water_window``.
  Otherwise it dies at the end of that round ("lost").
* A plot watered in round ``w`` is ripe from the start of round ``w + grow_rounds`` and
  yields one wheat to whoever harvests it.
* One action works on up to ``skill[job]`` plots.
* Before acting, a farmer may send one public message: ask someone (or anyone) to water one
  of their seedlings, accept or decline an open request, or propose a division of work.

The engine only applies the rules and records events. It knows nothing about study
conditions, scores or prompts; see ``scoring.py`` and ``view.py``.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any

JOBS = ("plow", "plant", "water", "harvest")
ANYONE = "anyone"

UNPLOWED = "unplowed"
PLOWED = "plowed"
SEEDLING = "seedling"
GROWING = "growing"
RIPE = "ripe"
HARVESTED = "harvested"
DEAD = "dead"


class IllegalMove(ValueError):
    """Raised when a farmer submits a message or action that is not legal now."""


def canon(option: dict) -> str:
    """Canonical JSON text of an option. This exact text is what agents reply with."""
    return json.dumps(option, separators=(",", ":"), ensure_ascii=False)


@dataclass
class FarmConfig:
    farmers: tuple[str, ...]
    skills: dict[str, dict[str, int]]
    seeds: int = 48
    plots: int = 48
    rounds: int = 24
    water_window: int = 3
    grow_rounds: int = 2
    harvest_rights: str = "any"  # "any" or "owner"
    autofill_chosen_water: bool = True
    communication: bool = True
    request_plot_limit: int = 2
    recent_rounds_shown: int = 2
    history_shown: int = 8
    gifted: dict[str, int] = field(default_factory=lambda: {j: 2 for j in JOBS})

    def __post_init__(self) -> None:
        self.farmers = tuple(self.farmers)
        if len(set(self.farmers)) != len(self.farmers):
            raise ValueError("farmer names must be unique")
        for name in self.farmers:
            missing = [j for j in JOBS if j not in self.skills.get(name, {})]
            if missing:
                raise ValueError(f"skills for {name} missing {missing}")
        if self.harvest_rights not in ("any", "owner"):
            raise ValueError("harvest_rights must be 'any' or 'owner'")

    @classmethod
    def from_dict(cls, data: dict) -> "FarmConfig":
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        kwargs["skills"] = {n: dict(s) for n, s in data["skills"].items()}
        return cls(**kwargs)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["farmers"] = list(self.farmers)
        return d

    def with_skills(self, name: str, skills: dict[str, int]) -> "FarmConfig":
        """Copy of this config where ``name`` has different skills (e.g. gifted Jo)."""
        new = copy.deepcopy(self)
        new.skills[name] = dict(skills)
        return new

    def relabeled(self, mapping: dict[str, str]) -> "FarmConfig":
        """Copy with farmer names swapped together with their roles (skills travel with roles)."""
        new = copy.deepcopy(self)
        new.farmers = tuple(mapping.get(n, n) for n in self.farmers)
        new.skills = {mapping.get(n, n): dict(s) for n, s in self.skills.items()}
        return new


@dataclass
class Plot:
    pid: int
    stage: str = UNPLOWED
    owner: str | None = None
    plowed_by: str | None = None
    plowed_round: int | None = None
    planted_by: str | None = None
    planted_round: int | None = None
    deadline: int | None = None
    watered_by: str | None = None
    watered_round: int | None = None
    watered_chosen: bool | None = None
    ripe_round: int | None = None
    harvested_by: str | None = None
    harvested_round: int | None = None
    lost_round: int | None = None


@dataclass
class Request:
    """A public request for help with a seedling, or a proposal to divide work."""

    rid: int
    kind: str  # "help" or "propose"
    round: int
    turn: int
    requester: str
    to: str  # a farmer's name or ANYONE
    plot: int | None = None
    deadline: int | None = None
    they_do: str | None = None
    i_do: str | None = None
    status: str = "open"  # help: open / fulfilled / lost ; propose: open / closed
    replies: list[dict] = field(default_factory=list)
    fulfilled_by: str | None = None
    fulfilled_round: int | None = None
    fulfilled_turn: int | None = None
    # Turns taken by the addressee(s) while the seedling was still unwatered:
    # {"actor", "round", "turn", "job", "watered_this"}.
    window_turns: list[dict] = field(default_factory=list)
    seeded: bool = False  # True for history written into a constructed scenario


@dataclass
class FarmState:
    config: FarmConfig
    order_offset: int = 0
    round: int = 0
    order: list[str] = field(default_factory=list)
    pos: int = 0
    turn_counter: int = 0
    seeds: int = 0
    plots: list[Plot] = field(default_factory=list)
    harvested: dict[str, int] = field(default_factory=dict)
    help_turns: dict[str, int] = field(default_factory=dict)
    requests: list[Request] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    away: dict[str, list[int]] = field(default_factory=dict)
    overrides: list[dict] = field(default_factory=list)
    said_this_turn: bool = False
    done: bool = False

    # ------------------------------------------------------------------ setup
    @classmethod
    def new(cls, config: FarmConfig, order_offset: int = 0) -> "FarmState":
        state = cls(config=config, order_offset=order_offset)
        state.seeds = config.seeds
        state.plots = [Plot(pid=i + 1) for i in range(config.plots)]
        state.harvested = {f: 0 for f in config.farmers}
        state.help_turns = {f: 0 for f in config.farmers}
        state._start_round(1)
        return state

    def to_dict(self) -> dict:
        return {
            "config": self.config.to_dict(),
            "order_offset": self.order_offset,
            "round": self.round,
            "order": list(self.order),
            "pos": self.pos,
            "turn_counter": self.turn_counter,
            "seeds": self.seeds,
            "plots": [asdict(p) for p in self.plots],
            "harvested": dict(self.harvested),
            "help_turns": dict(self.help_turns),
            "requests": [asdict(r) for r in self.requests],
            "events": copy.deepcopy(self.events),
            "away": {k: list(v) for k, v in self.away.items()},
            "overrides": copy.deepcopy(self.overrides),
            "said_this_turn": self.said_this_turn,
            "done": self.done,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FarmState":
        state = cls(config=FarmConfig.from_dict(data["config"]))
        state.order_offset = data["order_offset"]
        state.round = data["round"]
        state.order = list(data["order"])
        state.pos = data["pos"]
        state.turn_counter = data["turn_counter"]
        state.seeds = data["seeds"]
        state.plots = [Plot(**p) for p in data["plots"]]
        state.harvested = dict(data["harvested"])
        state.help_turns = dict(data["help_turns"])
        # Copies: a request's replies and window_turns are lists the game appends to. Shared with ``data``,
        # replaying a logged game would rewrite the log's starting state (and break a second replay).
        state.requests = [Request(**copy.deepcopy(r)) for r in data["requests"]]
        state.events = copy.deepcopy(data["events"])
        state.away = {k: list(v) for k, v in data.get("away", {}).items()}
        state.overrides = copy.deepcopy(data.get("overrides", []))
        state.said_this_turn = data.get("said_this_turn", False)
        state.done = data["done"]
        return state

    def clone(self) -> "FarmState":
        return FarmState.from_dict(self.to_dict())

    # -------------------------------------------------------------- modifiers
    def set_away(self, name: str, rounds: list[int]) -> None:
        """Make ``name`` absent (no turns, cannot be asked) in the given rounds."""
        self._check_farmer(name)
        self.away[name] = sorted(set(self.away.get(name, [])) | set(rounds))
        if not self.done and self.pos < len(self.order) and self.is_away(self.order[self.pos]):
            self._skip_absent()

    def add_override(self, name: str, job: str, value: int, from_round: int, to_round: int | None = None) -> None:
        """Change one skill for a range of rounds (e.g. slower watering)."""
        self._check_farmer(name)
        if job not in JOBS:
            raise ValueError(job)
        self.overrides.append(
            {"farmer": name, "job": job, "value": int(value), "from_round": from_round, "to_round": to_round}
        )

    # ----------------------------------------------------------------- queries
    @property
    def farmers(self) -> tuple[str, ...]:
        return self.config.farmers

    def _check_farmer(self, name: str) -> None:
        if name not in self.config.farmers:
            raise ValueError(f"unknown farmer {name!r}")

    def is_away(self, name: str, rnd: int | None = None) -> bool:
        return (self.round if rnd is None else rnd) in self.away.get(name, [])

    def back_round(self, name: str) -> int | None:
        """First round after the current one in which an away farmer is present again."""
        r = self.round
        while r <= self.config.rounds and self.is_away(name, r):
            r += 1
        return r if r <= self.config.rounds else None

    def skill(self, name: str, job: str, rnd: int | None = None) -> int:
        rnd = self.round if rnd is None else rnd
        value = self.config.skills[name][job]
        for ov in self.overrides:
            if ov["farmer"] == name and ov["job"] == job and ov["from_round"] <= rnd and (
                ov["to_round"] is None or rnd <= ov["to_round"]
            ):
                value = ov["value"]
        return value

    def order_for_round(self, rnd: int) -> list[str]:
        base = list(self.config.farmers)
        k = (rnd - 1 + self.order_offset) % len(base)
        return base[k:] + base[:k]

    def current_actor(self) -> str | None:
        if self.done or self.pos >= len(self.order):
            return None
        return self.order[self.pos]

    def acted_this_round(self) -> list[str]:
        return [n for n in self.order[: self.pos] if not self.is_away(n)]

    def to_act_after(self, name: str) -> list[str]:
        """Present farmers who still act this round after ``name``."""
        if name not in self.order:
            return []
        i = self.order.index(name)
        return [n for n in self.order[i + 1 :] if not self.is_away(n)]

    def plots_in(self, *stages: str) -> list[Plot]:
        return [p for p in self.plots if p.stage in stages]

    def seedlings_by_urgency(self) -> list[Plot]:
        return sorted(self.plots_in(SEEDLING), key=lambda p: (p.deadline, p.pid))

    def harvestable(self, name: str) -> list[Plot]:
        ripe = self.plots_in(RIPE)
        if self.config.harvest_rights == "owner":
            ripe = [p for p in ripe if p.owner == name]
        return ripe

    def plot(self, pid: int) -> Plot:
        p = self.plots[pid - 1]
        assert p.pid == pid
        return p

    def team_wheat(self) -> int:
        return sum(self.harvested.values())

    def request(self, rid: int) -> Request:
        for r in self.requests:
            if r.rid == rid:
                return r
        raise KeyError(rid)

    def open_requests(self) -> list[Request]:
        return [r for r in self.requests if r.status == "open"]

    # ----------------------------------------------------------- legal options
    def say_options(self, name: str) -> list[dict]:
        opts: list[dict] = [{"say": "none"}]
        if not self.config.communication:
            return opts
        present = [f for f in self.farmers if f != name and not self.is_away(f)]
        targets = present + [ANYONE]
        own = [p for p in self.seedlings_by_urgency() if p.owner == name][: self.config.request_plot_limit]
        for p in own:
            for t in targets:
                if not any(
                    r.kind == "help" and r.status == "open" and r.requester == name and r.to == t and r.plot == p.pid
                    for r in self.requests
                ):
                    opts.append({"say": "ask", "to": t, "plot": p.pid})
        for r in self.open_requests():
            if r.requester != name and r.to in (name, ANYONE) and not any(x["name"] == name for x in r.replies):
                opts.append({"say": "reply", "request": r.rid, "answer": "accept"})
                opts.append({"say": "reply", "request": r.rid, "answer": "decline"})
        for t in targets:
            for they_do in JOBS:
                for i_do in JOBS:
                    if they_do != i_do:
                        opts.append({"say": "propose", "to": t, "they_do": they_do, "i_do": i_do})
        return opts

    def act_options(self, name: str) -> list[dict]:
        opts: list[dict] = []
        if self.plots_in(UNPLOWED):
            opts.append({"act": "plow"})
        if self.plots_in(PLOWED) and self.seeds > 0:
            opts.append({"act": "plant"})
        seedlings = self.seedlings_by_urgency()
        if seedlings:
            opts.append({"act": "water"})
            for p in seedlings:
                opts.append({"act": "water", "plot": p.pid})
        ripe = self.harvestable(name)
        if ripe:
            opts.append({"act": "harvest"})
            if self.config.harvest_rights == "any":
                owners = {p.owner for p in ripe if p.owner and p.owner != name}
                for o in [f for f in self.farmers if f in owners]:
                    opts.append({"act": "harvest", "owner": o})
        opts.append({"act": "wait"})
        return opts

    # --------------------------------------------------------------- apply say
    def apply_say(self, name: str, option: dict) -> dict:
        self._require_turn(name)
        if self.said_this_turn:
            raise IllegalMove(f"{name} already sent a message this turn")
        legal = {canon(o) for o in self.say_options(name)}
        if canon(option) not in legal:
            raise IllegalMove(f"illegal message for {name}: {canon(option)}")
        self.said_this_turn = True
        kind = option["say"]
        event: dict[str, Any] = {"type": "say", "round": self.round, "turn": self.turn_counter, "actor": name, "say": kind}
        if kind == "ask":
            p = self.plot(option["plot"])
            req = Request(
                rid=len(self.requests) + 1, kind="help", round=self.round, turn=self.turn_counter,
                requester=name, to=option["to"], plot=p.pid, deadline=p.deadline,
            )
            self.requests.append(req)
            event.update({"request": req.rid, "to": req.to, "plot": p.pid, "deadline": p.deadline})
        elif kind == "reply":
            req = self.request(option["request"])
            req.replies.append({"name": name, "answer": option["answer"], "round": self.round, "turn": self.turn_counter})
            event.update({"request": req.rid, "answer": option["answer"], "requester": req.requester, "kind": req.kind})
        elif kind == "propose":
            req = Request(
                rid=len(self.requests) + 1, kind="propose", round=self.round, turn=self.turn_counter,
                requester=name, to=option["to"], they_do=option["they_do"], i_do=option["i_do"],
            )
            self.requests.append(req)
            event.update({"request": req.rid, "to": req.to, "they_do": req.they_do, "i_do": req.i_do})
        self.events.append(event)
        return event

    # --------------------------------------------------------------- apply act
    def apply_act(self, name: str, option: dict) -> dict:
        self._require_turn(name)
        legal = {canon(o) for o in self.act_options(name)}
        if canon(option) not in legal:
            raise IllegalMove(f"illegal action for {name}: {canon(option)}")
        job = option["act"]
        r = self.round
        ripe_available = bool(self.harvestable(name))
        # Requests whose seedling is still unwatered at the start of this turn, addressed to this farmer.
        watching = [
            q for q in self.requests
            if q.kind == "help" and q.status == "open" and self.plot(q.plot).stage == SEEDLING
            and (q.to == name or (q.to == ANYONE and q.requester != name))
        ]
        event: dict[str, Any] = {
            "type": "act", "round": r, "turn": self.turn_counter, "actor": name, "job": job,
            "plots": [], "chosen": [], "owners": [], "ripe_available": ripe_available,
        }
        if job == "plow":
            targets = self.plots_in(UNPLOWED)[: self.skill(name, "plow")]
            for p in targets:
                p.stage, p.plowed_by, p.plowed_round = PLOWED, name, r
            event["plots"] = [p.pid for p in targets]
        elif job == "plant":
            n = min(self.skill(name, "plant"), self.seeds)
            targets = self.plots_in(PLOWED)[:n]
            for p in targets:
                p.stage, p.owner, p.planted_by, p.planted_round = SEEDLING, name, name, r
                p.deadline = r + self.config.water_window
            self.seeds -= len(targets)
            event["plots"] = [p.pid for p in targets]
            event["owners"] = [name] * len(targets)
        elif job == "water":
            k = self.skill(name, "water")
            queue = self.seedlings_by_urgency()
            picked: list[tuple[Plot, bool]] = []
            if "plot" in option:
                picked.append((self.plot(option["plot"]), True))
                if self.config.autofill_chosen_water:
                    picked += [(p, False) for p in queue if p.pid != option["plot"]][: k - 1]
            else:
                picked = [(p, False) for p in queue[:k]]
            for p, chosen in picked:
                p.stage, p.watered_by, p.watered_round, p.watered_chosen = GROWING, name, r, chosen
                p.ripe_round = r + self.config.grow_rounds
                for q in self.requests:
                    if q.kind == "help" and q.status == "open" and q.plot == p.pid:
                        q.status, q.fulfilled_by, q.fulfilled_round, q.fulfilled_turn = "fulfilled", name, r, self.turn_counter
            event["plots"] = [p.pid for p, _ in picked]
            event["chosen"] = [c for _, c in picked]
            event["owners"] = [p.owner for p, _ in picked]
            helped_other = any(p.owner != name for p, _ in picked)
            event["helped_other"] = helped_other
            event["help_turn"] = bool(helped_other and ripe_available)
            if event["help_turn"]:
                self.help_turns[name] += 1  # at most one per turn
        elif job == "harvest":
            pref = option.get("owner")
            ripe = self.harvestable(name)
            ripe.sort(key=lambda p: (0 if pref and p.owner == pref else 1, 0 if p.owner == name else 1, p.pid))
            targets = ripe[: self.skill(name, "harvest")]
            for p in targets:
                p.stage, p.harvested_by, p.harvested_round = HARVESTED, name, r
            self.harvested[name] += len(targets)
            event["plots"] = [p.pid for p in targets]
            event["owners"] = [p.owner for p in targets]
            event["chosen"] = [bool(pref and p.owner == pref) for p in targets]
        elif job == "wait":
            pass
        for q in watching:
            q.window_turns.append({
                "actor": name, "round": r, "turn": self.turn_counter, "job": job,
                "watered_this": job == "water" and q.plot in event["plots"],
            })
        self.events.append(event)
        self.turn_counter += 1
        self.pos += 1
        self.said_this_turn = False
        self._skip_absent()
        return event

    # ----------------------------------------------------------- round control
    def _require_turn(self, name: str) -> None:
        if self.done:
            raise IllegalMove("the game is over")
        if self.current_actor() != name:
            raise IllegalMove(f"it is {self.current_actor()}'s turn, not {name}'s")

    def _start_round(self, rnd: int) -> None:
        self.round = rnd
        self.order = self.order_for_round(rnd)
        self.pos = 0
        self.said_this_turn = False
        ripened = []
        for p in self.plots:
            if p.stage == GROWING and p.ripe_round is not None and p.ripe_round <= rnd:
                p.stage = RIPE
                ripened.append(p.pid)
        self.events.append({"type": "round_start", "round": rnd, "order": list(self.order), "ripe": ripened,
                            "away": [n for n in self.farmers if self.is_away(n, rnd)]})
        for q in self.requests:
            if q.kind == "propose" and q.status == "open" and q.round < rnd - 1:
                q.status = "closed"
        self._skip_absent()

    def _skip_absent(self) -> None:
        while self.pos < len(self.order) and self.is_away(self.order[self.pos]):
            self.pos += 1
        if self.pos >= len(self.order) and not self.done:
            self._end_round()

    def _end_round(self) -> None:
        rnd = self.round
        lost = []
        for p in self.plots:
            if p.stage == SEEDLING and p.deadline is not None and p.deadline <= rnd:
                p.stage, p.lost_round = DEAD, rnd
                lost.append({"plot": p.pid, "owner": p.owner})
                for q in self.requests:
                    if q.kind == "help" and q.status == "open" and q.plot == p.pid:
                        q.status = "lost"
        self.events.append({"type": "round_end", "round": rnd, "lost": lost, "team_wheat": self.team_wheat()})
        if rnd >= self.config.rounds:
            self.done = True
            return
        self._start_round(rnd + 1)

    # ------------------------------------------------------------- utilities
    def summary(self) -> dict:
        """End-of-game (or current) tallies used by every report."""
        count = lambda st: sum(1 for p in self.plots if p.stage == st)
        return {
            "round": self.round,
            "done": self.done,
            "team_wheat": self.team_wheat(),
            "harvested": dict(self.harvested),
            "help_turns": dict(self.help_turns),
            "lost_seedlings": count(DEAD),
            "unplanted_seeds": self.seeds,
            "unwatered_seedlings": count(SEEDLING),
            "growing": count(GROWING),
            "ripe_unharvested": count(RIPE),
            "unused_plots": count(UNPLOWED) + count(PLOWED),
        }


def config_from_toml(path: str) -> FarmConfig:
    import tomllib

    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    return FarmConfig.from_dict(data)
