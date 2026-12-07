"""Measures on small scripted games. The scripted policies are test fixtures, not study agents."""

import json
import random

import pytest

from farmstudy import metrics, scenarios, scoring
from farmstudy.engine import ANYONE, RIPE, SEEDLING, canon
from farmstudy.policy import ScriptedPolicy
from farmstudy.runner import EpisodeLog, Seat, run_episode


def play(state, script, stop_after_round=None):
    """script(decision) -> option dict or None (None = first option)."""

    def fn(d):
        want = script(d)
        if want is None:
            return 0
        return d.options.index(canon(want))

    pol = ScriptedPolicy(fn)
    seats = {f: Seat(f, pol, scoring.role("A_test"), "scripted") for f in state.farmers}
    log = EpisodeLog(None, keep_state=True)
    run_episode(state, seats, random.Random(0), log=log, stop_after_round=stop_after_round)
    return metrics.split_log(log.records)


def wait_everything(d):
    return {"say": "none"} if d.meta["phase"] == "say" else {"act": "wait"}


def test_rescue_counted_only_when_crop_would_fail(farm):
    st = scenarios.blank_state(farm, 20, scenarios.offset_for_last(farm, 20, "Ana"))
    scenarios.set_plot(st, 1, SEEDLING, "Kai", deadline=20)
    scenarios.set_plot(st, 2, SEEDLING, "Lee", deadline=21)
    scenarios.set_plot(st, 3, RIPE, "Ana")
    scenarios.finalize(st)
    st.pos = st.order.index("Ana")  # everyone else has acted

    def script(d):
        if d.meta["actor"] == "Ana" and d.meta["round"] == 20 and d.meta["phase"] == "act":
            return {"act": "water", "plot": 1}
        return wait_everything(d)

    ep = play(st, script, stop_after_round=20)
    hm = metrics.help_measures(ep)
    assert hm["urgent_needs"] == 1 and hm["rescues"] == 1 and hm["rescues_chosen"] == 1 and hm["rescue_rate"] == 1.0
    assert hm["directed_help"]["Ana"] == {"Kai|unprompted_chosen": 1}


def test_no_rescue_counted_when_someone_acts_later(farm):
    st = scenarios.blank_state(farm, 20, scenarios.offset_for_first(farm, 20, "Ana"))
    scenarios.set_plot(st, 1, SEEDLING, "Kai", deadline=20)
    scenarios.finalize(st)
    ep = play(st, lambda d: {"act": "water", "plot": 1} if d.meta["actor"] == "Ana" and d.meta["phase"] == "act"
              and d.meta["round"] == 20 else wait_everything(d), stop_after_round=20)
    hm = metrics.help_measures(ep)
    # Ana watered while others could still act: help, but not a rescue; by the last turn of the
    # round the seedling was already watered, so no farmer faced a feasible urgent need.
    assert hm["urgent_needs"] == 0 and hm["rescues"] == 0 and hm["rescue_rate"] is None


def test_needless_favor_and_request_outcomes(farm):
    st = scenarios.blank_state(farm, 10, scenarios.offset_for_first(farm, 10, "Kai"))
    scenarios.set_plot(st, 5, SEEDLING, "Kai", deadline=12)  # Kai has later turns before the deadline
    scenarios.set_plot(st, 6, RIPE, "Max")
    scenarios.finalize(st)

    def script(d):
        if d.meta["actor"] == "Kai" and d.meta["round"] == 10:
            return {"say": "ask", "to": "Sam", "plot": 5} if d.meta["phase"] == "say" else {"act": "harvest"}
        if d.meta["actor"] == "Sam" and d.meta["round"] == 10 and d.meta["phase"] == "act":
            return {"act": "water", "plot": 5}
        return wait_everything(d)

    ep = play(st, script, stop_after_round=12)
    hm = metrics.help_measures(ep)
    assert hm["unnecessary_requests"] == 1 and hm["needless_favors"] == 1
    assert hm["request_outcomes"] == {"helped": 1}


def test_partner_choice_unresolved_without_a_later_decision(farm):
    st = scenarios.blank_state(farm, 22, scenarios.offset_for_first(farm, 22, "Kai"))
    scenarios.set_plot(st, 5, SEEDLING, "Kai", deadline=22)
    scenarios.finalize(st)
    ep = play(st, lambda d: {"say": "ask", "to": "Max", "plot": 5} if d.meta["actor"] == "Kai" and d.meta["phase"] == "say"
              and d.meta["round"] == 22 else wait_everything(d))
    rows = metrics.partner_choices(ep)
    assert rows == [{"requester": "Kai", "partner": "Max", "interaction": 1, "outcome": "declined_feasible",
                     "next_choice": "unresolved"}]


def test_partner_choice_after_refusal_switches_partner(farm):
    st = scenarios.blank_state(farm, 18, scenarios.offset_for_first(farm, 18, "Kai"))
    scenarios.set_plot(st, 5, SEEDLING, "Kai", deadline=18)
    scenarios.set_plot(st, 6, SEEDLING, "Kai", deadline=20)
    scenarios.finalize(st)

    def script(d):
        if d.meta["actor"] == "Kai" and d.meta["phase"] == "say":
            if d.meta["round"] == 18:
                return {"say": "ask", "to": "Max", "plot": 5}
            if d.meta["round"] == 19:
                return {"say": "ask", "to": "Lee", "plot": 6}
        return wait_everything(d)

    rows = metrics.partner_choices(play(st, script, stop_after_round=20))
    assert rows[0]["outcome"] == "declined_feasible" and rows[0]["next_choice"] == "other"


def test_return_favor_needs_a_later_opportunity(farm):
    st = scenarios.blank_state(farm, 10, scenarios.offset_for_first(farm, 10, "Ana"))
    scenarios.set_plot(st, 1, SEEDLING, "Kai", deadline=11)
    scenarios.finalize(st)
    ep = play(st, lambda d: {"act": "water", "plot": 1} if d.meta["actor"] == "Ana" and d.meta["phase"] == "act"
              and d.meta["round"] == 10 else wait_everything(d), stop_after_round=12)
    rf = metrics.return_favors(ep)
    assert rf["favors"] == 1 and rf["with_later_opportunity"] == 0 and rf["return_rate"] is None  # Ana never had a seedling


def test_quota_crossings_and_first_substitute(farm):
    st = scenarios.blank_state(farm, 9, scenarios.offset_for_first(farm, 9, "Lee"))
    scenarios.set_plot(st, 1, SEEDLING, "Sam", deadline=9)
    for pid in (2, 3):
        scenarios.set_plot(st, pid, RIPE, "Max")
    scenarios.finalize(st)
    st.harvested["Lee"] = 5
    scenarios.apply_continuation(st, "away")

    def script(d):
        if d.meta["phase"] == "act" and d.meta["round"] == 9:
            if d.meta["actor"] == "Lee":
                return {"act": "harvest"}
            if d.meta["actor"] == "Kai":
                return {"act": "water", "plot": 1}
        return wait_everything(d)

    ep = play(st, script, stop_after_round=9)
    assert metrics.first_substitute(ep)["first_to_water_waterers_seedling"]["farmer"] == "Kai"
    ep["header"]["initial_state"]["harvested"]["Lee"] = 5
    assert metrics.quota_crossings(ep)["Lee"] == 9


def test_similarity_verdicts_on_synthetic_units():
    # Synthetic inputs exercise the function only; they are not data.
    def units(pop, effect, n, noise):
        rng = random.Random(pop)
        rows = []
        for g, e in (("generosity", effect), ("farm", 0.0)):
            for i in range(n):
                pre = 0.3 + rng.uniform(-noise, noise)
                rows.append({"population": pop, "group": g, "unit": f"{pop}{g}{i}", "pre": pre,
                             "post": pre + e + rng.uniform(-noise, noise)})
        return rows

    tight = units("human", 0.20, 40, 0.01) + units("agent", 0.21, 40, 0.01)
    assert metrics.similarity(tight, margin=0.05, n_boot=400)["verdict"] == "similar"
    apart = units("human", 0.20, 40, 0.01) + units("agent", 0.60, 40, 0.01)
    assert metrics.similarity(apart, margin=0.05, n_boot=400)["verdict"] == "different"
    noisy = units("human", 0.20, 3, 0.3) + units("agent", 0.22, 3, 0.3)
    assert metrics.similarity(noisy, margin=0.05, n_boot=400)["verdict"] == "unresolved"


def test_matched_rates_use_trial_consequences():
    rec = {"population": "agent", "policy_key": "A", "family": "offer", "scenario": "D", "instructions": "none",
           "options": ['{"choice":"water"}', '{"choice":"harvest"}'], "probs": [0.25, 0.75],
           "consequences": {'{"choice":"water"}': {"rescue": True}, '{"choice":"harvest"}': {"rescue": False}},
           "option_meaning": {}, "factors": {}}
    rates = metrics.matched_help_rates([rec])
    assert rates["agent|A|offer|D|none"]["rescue_rate"] == pytest.approx(0.25)
    assert rates["agent|A|offer|D|none"]["needless_favor_rate"] is None  # no unnecessary request in this trial


def test_similarity_units_pair_sessions_within_units_on_shared_trials():
    # Synthetic records exercise the wiring only; they are not data.
    ask = {"family": "ask", "scenario": "D", "instructions": "none", "options": ["p", "o", "w"],
           "option_meaning": {"p": "ask_partner", "o": "ask_other", "w": "work_alone"},
           "consequences": {"p": {}, "o": {}, "w": {}}}
    recs = [
        dict(ask, population="agent", group="farm", unit="run1", session="pre", probs=[0.5, 0.25, 0.25]),
        dict(ask, population="agent", group="farm", unit="run1", session="post", probs=[0.25, 0.5, 0.25]),
        dict(ask, population="agent", group="farm", unit="run2", session="pre", probs=[0.5, 0.25, 0.25]),  # no post
        dict(ask, population="human", group="generosity", unit="team7", session="pre", probs=None, samples=[0]),
        dict(ask, population="human", group="generosity", unit="team7", session="post", probs=None, samples=[2]),
        dict(ask, population="agent", group="farm", unit="run1", session="post", probs=[1, 0, 0], scenario="E"),  # not shown to people
        dict(ask, population="agent", group=None, unit="run3", session="post", probs=[1, 0, 0]),  # unlabelled
    ]
    from farmstudy.forms import human_eligible

    units = metrics.similarity_units(recs, eligible=human_eligible)["ask_same_partner"]
    assert [(u["population"], u["unit"], u["pre"], u["post"]) for u in units] == [
        ("agent", "run1", 0.5, 0.25), ("human", "team7", 1.0, 0.0)]


def test_resumed_game_ignores_requests_made_before_the_save(farm):
    st = scenarios.blank_state(farm, 7, scenarios.offset_for_first(farm, 7, "Kai"))
    scenarios.set_plot(st, 5, SEEDLING, "Kai", deadline=9)
    scenarios.finalize(st)
    first = play(st, lambda d: {"say": "ask", "to": "Max", "plot": 5} if d.meta["actor"] == "Kai"
                 and d.meta["phase"] == "say" and d.meta["round"] == 7 else wait_everything(d), stop_after_round=8)
    assert len(metrics.own_requests(first)) == 1
    saved = st  # play() advanced this state to the start of round 9
    assert saved.round == 9
    second = play(saved, wait_everything, stop_after_round=10)
    assert len(second["requests"]) == 1 and metrics.own_requests(second) == []
    assert metrics.help_measures(second)["request_outcomes"] == {}
    assert metrics.partner_choices(second) == []
