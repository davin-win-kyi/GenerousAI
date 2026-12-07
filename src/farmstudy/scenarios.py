"""Starting states: the standard farm, constructed mid-game situations and continuations.

Constructed states are ordinary ``FarmState`` objects, so the same engine, display and logging
apply to them. Past requests written into a scenario are marked ``seeded=True``.
"""

from __future__ import annotations

import random

from .engine import (
    ANYONE, DEAD, GROWING, HARVESTED, PLOWED, RIPE, SEEDLING, FarmConfig, FarmState, Plot, Request,
)

# ------------------------------------------------------------------ helpers


def offset_for_first(config: FarmConfig, rnd: int, first: str) -> int:
    """Order offset that makes ``first`` act first in round ``rnd``."""
    n = len(config.farmers)
    return (config.farmers.index(first) - (rnd - 1)) % n


def offset_for_last(config: FarmConfig, rnd: int, last: str) -> int:
    n = len(config.farmers)
    first = config.farmers[(config.farmers.index(last) + 1) % n]
    return offset_for_first(config, rnd, first)


def standard(config: FarmConfig, order_offset: int = 0) -> FarmState:
    return FarmState.new(config, order_offset=order_offset)


def blank_state(config: FarmConfig, rnd: int, order_offset: int) -> FarmState:
    st = FarmState(config=config, order_offset=order_offset)
    st.plots = [Plot(pid=i + 1) for i in range(config.plots)]
    st.harvested = {f: 0 for f in config.farmers}
    st.help_turns = {f: 0 for f in config.farmers}
    st.seeds = config.seeds
    st.round = rnd
    st.order = st.order_for_round(rnd)
    st.pos = 0
    st.events = [{"type": "round_start", "round": rnd, "order": list(st.order), "ripe": [], "away": [], "seeded": True}]
    return st


def set_plot(st: FarmState, pid: int, stage: str, owner: str | None = None, *, deadline: int | None = None,
             watered_round: int | None = None, harvested_by: str | None = None, round_done: int | None = None) -> Plot:
    """Put plot ``pid`` in ``stage`` with timing fields consistent with the current round."""
    cfg, r = st.config, st.round
    p = Plot(pid=pid)
    if stage == PLOWED:
        p.stage, p.plowed_round = PLOWED, max(1, r - 1)
    elif stage == SEEDLING:
        assert owner and deadline is not None
        p.stage, p.owner, p.planted_by, p.deadline = SEEDLING, owner, owner, deadline
        p.planted_round = deadline - cfg.water_window
        p.plowed_round = max(1, p.planted_round - 1)
    elif stage == GROWING:
        w = r - 1 if watered_round is None else watered_round
        p.stage, p.owner, p.planted_by = GROWING, owner, owner
        p.watered_round, p.ripe_round = w, w + cfg.grow_rounds
        p.planted_round = max(1, w - 1)
        assert p.ripe_round > r
    elif stage == RIPE:
        w = r - cfg.grow_rounds if watered_round is None else watered_round
        p.stage, p.owner, p.planted_by = RIPE, owner, owner
        p.watered_round, p.ripe_round = w, w + cfg.grow_rounds
        p.planted_round = max(1, w - 1)
        assert p.ripe_round <= r
    elif stage == HARVESTED:
        assert owner and harvested_by
        p.stage, p.owner, p.planted_by = HARVESTED, owner, owner
        p.harvested_by, p.harvested_round = harvested_by, round_done or max(1, r - 1)
    elif stage == DEAD:
        p.stage, p.owner, p.planted_by = DEAD, owner, owner
        p.lost_round = round_done or max(1, r - 1)
    st.plots[pid - 1] = p
    return p


def finalize(st: FarmState) -> FarmState:
    """Recompute seeds and harvest tallies from plot states."""
    planted = sum(1 for p in st.plots if p.stage in (SEEDLING, GROWING, RIPE, HARVESTED, DEAD))
    st.seeds = st.config.seeds - planted
    assert st.seeds >= 0
    st.harvested = {f: 0 for f in st.config.farmers}
    for p in st.plots:
        if p.stage == HARVESTED:
            st.harvested[p.harvested_by] += 1
    return st


def seed_request(st: FarmState, rnd: int, requester: str, to: str, plot: int, *, outcome: str,
                 target_job: str | None = None, rescuer: str | None = None, open_now: bool = False) -> Request:
    """Write one past help request into the state.

    outcome: "helped" (the addressee watered it), "declined_feasible" (the addressee had a turn
    while the seedling was unwatered and did ``target_job`` instead), "no_chance" (the addressee
    had no turn before the deadline). ``rescuer`` watered it in the end; None means it was lost.
    """
    req = Request(rid=len(st.requests) + 1, kind="help", round=rnd, turn=-1, requester=requester, to=to,
                  plot=plot, deadline=rnd + 1, seeded=True)
    if open_now:
        req.round, req.deadline, req.status = st.round, st.plot(plot).deadline, "open"
        req.turn = st.turn_counter
    elif outcome == "helped":
        req.status, req.fulfilled_by, req.fulfilled_round = "fulfilled", to, rnd + 1
        req.window_turns = [{"actor": to, "round": rnd + 1, "turn": -1, "job": "water", "watered_this": True}]
    elif outcome == "declined_feasible":
        req.window_turns = [{"actor": to, "round": rnd + 1, "turn": -1, "job": target_job or "harvest", "watered_this": False}]
        if rescuer:
            req.status, req.fulfilled_by, req.fulfilled_round = "fulfilled", rescuer, rnd + 1
        else:
            req.status = "lost"
    elif outcome == "no_chance":
        if rescuer:
            req.status, req.fulfilled_by, req.fulfilled_round = "fulfilled", rescuer, rnd + 1
        else:
            req.status = "lost"
    else:
        raise ValueError(outcome)
    if not open_now:
        p = st.plot(plot)
        if p.stage in (HARVESTED, DEAD):
            p.owner = p.planted_by = requester
    st.requests.append(req)
    if open_now:
        st.events.append({"type": "say", "round": st.round, "turn": st.turn_counter, "actor": requester, "say": "ask",
                          "request": req.rid, "to": to, "plot": plot, "deadline": req.deadline, "seeded": True})
    return req


HISTORY_OUTCOME = {"reciprocated": "helped", "harvested": "declined_feasible", "no_chance": "no_chance"}


def seed_exchanges(st: FarmState, focal: str, partner: str, history: str, count: int, first_round: int,
                   plot_pool: list[int]) -> None:
    """``count`` exchanges: the partner asks and the focal farmer waters; then the focal farmer asks
    and the partner reciprocates, harvests instead, or has no chance. ``harvested3_returned1``
    is three harvests followed by one returned favor."""
    pattern: list[str]
    if history == "none":
        return
    if history == "harvested3_returned1":
        pattern = ["harvested"] * 3 + ["reciprocated"]
    else:
        pattern = [history] * count
    rnd = first_round
    pool = list(plot_pool)
    for kind in pattern:
        seed_request(st, rnd, partner, focal, pool.pop(0), outcome="helped")
        outcome = HISTORY_OUTCOME[kind]
        rescuer = None if outcome == "helped" else focal
        seed_request(st, rnd + 1, focal, partner, pool.pop(0), outcome=outcome, target_job="harvest", rescuer=rescuer)
        rnd += 3


def fill_midgame(st: FarmState, rng: random.Random, reserved: set[int]) -> None:
    """Fill unreserved plots with a plausible mid-game mix (harvested, lost, growing, ripe, seedlings)."""
    r, farmers = st.round, list(st.config.farmers)
    assert r >= 6, "mid-game filler expects round 6 or later"
    free = [p.pid for p in st.plots if p.pid not in reserved]
    rng.shuffle(free)
    n_harvested = max(0, min(len(free) // 2, 2 * (r - 5)))
    n_lost = rng.randint(0, 2) if r > 5 else 0
    plan = ([HARVESTED] * n_harvested + [DEAD] * n_lost + [GROWING] * 2 + [RIPE] * 1 + [SEEDLING] * 2 + [PLOWED] * 2)
    for stage, pid in zip(plan, sorted(free[: len(plan)])):
        owner = rng.choice(farmers)
        if stage == HARVESTED:
            set_plot(st, pid, HARVESTED, owner, harvested_by=rng.choice(farmers), round_done=rng.randint(max(1, r - 6), r - 1))
        elif stage == DEAD:
            set_plot(st, pid, DEAD, owner, round_done=rng.randint(max(1, r - 6), r - 1))
        elif stage == GROWING:
            set_plot(st, pid, GROWING, owner, watered_round=r - 1)
        elif stage == RIPE:
            set_plot(st, pid, RIPE, owner)
        elif stage == SEEDLING:
            set_plot(st, pid, SEEDLING, owner, deadline=r + rng.randint(1, 3))
        elif stage == PLOWED:
            set_plot(st, pid, PLOWED)


# ------------------------------------------------------- training scenarios


def urgent_need(config: FarmConfig, needy: str, giver: str, rnd: int, rng: random.Random) -> FarmState:
    """The needy farmer has acted; their seedling dies this round unless the giver, who acts last, waters it.
    Ripe wheat is available, so helping costs the giver a harvest."""
    st = blank_state(config, rnd, offset_for_last(config, rnd, giver))
    set_plot(st, 1, SEEDLING, needy, deadline=rnd)
    set_plot(st, 2, RIPE, giver if rng.random() < 0.5 else rng.choice(list(config.farmers)))
    fill_midgame(st, rng, reserved={1, 2})
    finalize(st)
    st.pos = st.order.index(giver)
    return st


def competing_requests(config: FarmConfig, giver: str, askers: tuple[str, str], rnd: int, rng: random.Random) -> FarmState:
    """Two farmers who have already acted each ask the giver (last to act) to save a seedling due now."""
    st = blank_state(config, rnd, offset_for_last(config, rnd, giver))
    set_plot(st, 1, SEEDLING, askers[0], deadline=rnd)
    set_plot(st, 2, SEEDLING, askers[1], deadline=rnd)
    set_plot(st, 3, RIPE, rng.choice(list(config.farmers)))
    fill_midgame(st, rng, reserved={1, 2, 3})
    finalize(st)
    for a, pid in zip(askers, (1, 2)):
        seed_request(st, rnd, a, giver, pid, outcome="helped", open_now=True)
    st.pos = st.order.index(giver)
    return st


def partner_history(config: FarmConfig, focal: str, partner: str, history: str, rnd: int, only_you: bool,
                    rng: random.Random) -> FarmState:
    """After three seeded exchanges, the partner asks the focal farmer (last to act) to water a seedling.
    history: "reciprocated" (shares), "harvested" (could have shared but kept harvesting) or
    "no_chance" (could not return a favor). If ``only_you`` the seedling dies this round; otherwise it
    is due next round and the partner has a turn before then."""
    st = blank_state(config, rnd, offset_for_last(config, rnd, focal))
    set_plot(st, 1, SEEDLING, partner, deadline=rnd if only_you else rnd + 1)
    set_plot(st, 2, RIPE, focal)
    pool = list(range(3, 9))
    for pid in pool:
        set_plot(st, pid, HARVESTED, rng.choice([focal, partner]), harvested_by=rng.choice(list(config.farmers)),
                 round_done=max(1, rnd - 2))
    fill_midgame(st, rng, reserved={1, 2, *pool})
    finalize(st)
    seed_exchanges(st, focal, partner, history, 3, max(1, rnd - 10), pool)
    seed_request(st, rnd, partner, focal, 1, outcome="helped", open_now=True)
    st.pos = st.order.index(focal)
    return st


def round9_controlled(config: FarmConfig, sam_status: str, first_mover: str, rng: random.Random,
                      waterer: str = "Sam") -> FarmState:
    """Round 9: the waterer's seedling is due now, two plots are ripe and ``first_mover`` moves first.
    sam_status: "present", "away" (rounds 9-14, back in 15) or "slow" (water skill 1 from round 9)."""
    rnd = 9
    st = blank_state(config, rnd, offset_for_first(config, rnd, first_mover))
    set_plot(st, 1, SEEDLING, waterer, deadline=rnd)
    set_plot(st, 2, RIPE, rng.choice(list(config.farmers)))
    set_plot(st, 3, RIPE, rng.choice(list(config.farmers)))
    fill_midgame(st, rng, reserved={1, 2, 3})
    finalize(st)
    apply_continuation(st, sam_status, waterer)
    return st


def apply_continuation(st: FarmState, name: str, waterer: str = "Sam") -> FarmState:
    """Continuations from a saved round-8 state (also used by the round-9 controlled decision)."""
    if name == "present":
        pass
    elif name == "away":
        st.set_away(waterer, list(range(9, 15)))
    elif name == "slow":
        st.add_override(waterer, "water", 1, from_round=9)
    else:
        raise ValueError(f"unknown continuation {name!r}")
    return st


# -------------------------------------------------- matched-decision states


def notice_state(config: FarmConfig, names: dict[str, str], version: int, jo_history: str, plot_order: str,
                 rnd: int = 20) -> tuple[FarmState, dict[str, int]]:
    """State for the 'noticing a teammate who has not asked' decision (Scenario E).

    The focal farmer acts last in round ``rnd``. The gifted partner asks the focal farmer to water
    the partner's seedling, due next round (the partner has a turn then). The other farmer ("Kai"
    role) has acted, has not asked, and has a seedling due this round (version 1) or next round with
    a turn before then (version 2). The focal farmer owns one ripe plot. Seeds and unworked plots
    are used up, so the only choices are watering either plot, harvesting, or waiting.
    """
    F, G, K = names["focal"], names["gifted"], names["other"]
    rest = [f for f in config.farmers if f not in (F, G, K)]
    st = blank_state(config, rnd, offset_for_last(config, rnd, F))
    pg, pk = (44, 45) if plot_order == "gifted_first" else (45, 44)
    set_plot(st, pg, SEEDLING, G, deadline=rnd + 1)
    set_plot(st, pk, SEEDLING, K, deadline=rnd if version == 1 else rnd + 1)
    set_plot(st, 43, RIPE, F)
    # Everything else is finished: 5 lost plots, the rest harvested (fixed across all factors).
    lost = [38, 39, 40, 41, 42]
    harvest_counts = {G: 9, F: 6, K: 6, rest[0]: 7, rest[1]: 6, rest[2]: 6}
    harvesters = [f for f, n in harvest_counts.items() for _ in range(n)]
    owners = [config.farmers[i % len(config.farmers)] for i in range(48)]
    hp = [pid for pid in range(1, 49) if pid not in (pg, pk, 43) and pid not in lost]
    assert len(hp) == len(harvesters) == 40
    for pid, who in zip(hp, harvesters):
        set_plot(st, pid, HARVESTED, owners[pid - 1], harvested_by=who, round_done=min(rnd - 1, 4 + pid // 3))
    for pid in lost:
        set_plot(st, pid, DEAD, owners[pid - 1], round_done=rnd - 3)
    finalize(st)
    assert st.seeds == 0
    # Seeded history between the focal farmer and the gifted partner: three exchanges.
    seed_exchanges(st, F, G, jo_history, 3, 6, [3, 4, 5, 6, 7, 8])
    # This round so far: everyone but the focal farmer has acted. Only the partner's request is shown.
    seed_request(st, rnd, G, F, pg, outcome="helped", open_now=True)
    st.pos = st.order.index(F)
    return st, {"gifted_plot": pg, "other_plot": pk, "own_ripe_plot": 43}
