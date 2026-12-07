import json

import pytest

from farmstudy import scenarios
from farmstudy.engine import (
    ANYONE, DEAD, GROWING, HARVESTED, PLOWED, RIPE, SEEDLING, UNPLOWED, FarmState, IllegalMove, canon,
)


def act(st, opt):
    return st.apply_act(st.current_actor(), opt)


def say(st, opt):
    return st.apply_say(st.current_actor(), opt)


def test_initial_state(farm):
    st = FarmState.new(farm)
    assert st.round == 1 and st.seeds == 48 and len(st.plots) == 48
    assert all(p.stage == UNPLOWED for p in st.plots)
    assert st.order == ["Jo", "Ana", "Lee", "Kai", "Sam", "Max"]
    assert st.config.skills["Sam"]["water"] == 2 and st.config.skills["Max"]["harvest"] == 2


def test_turn_order_rotates_each_round(farm):
    st = FarmState.new(farm)
    for _ in range(6):
        act(st, {"act": "wait"})
    assert st.round == 2 and st.order == ["Ana", "Lee", "Kai", "Sam", "Max", "Jo"]
    st2 = FarmState.new(farm, order_offset=3)
    assert st2.order[0] == "Kai"


def test_skills_set_plots_per_action(farm):
    st = FarmState.new(farm)  # Jo first
    ev = act(st, {"act": "plow"})
    assert len(ev["plots"]) == 2  # Jo plows 2
    ev = act(st, {"act": "plow"})  # Ana plows 2
    assert len(ev["plots"]) == 2
    ev = act(st, {"act": "plant"})  # Lee plants 2
    assert len(ev["plots"]) == 2 and st.seeds == 46
    assert {st.plot(p).owner for p in ev["plots"]} == {"Lee"}
    ev = act(st, {"act": "plant"})  # Kai plants 2
    assert st.seeds == 44
    ev = act(st, {"act": "water"})  # Sam waters 2
    assert len(ev["plots"]) == 2


def test_lifecycle_timing(farm):
    st = scenarios.blank_state(farm, 5, scenarios.offset_for_first(farm, 5, "Jo"))
    scenarios.set_plot(st, 1, PLOWED)
    scenarios.finalize(st)
    act(st, {"act": "plant"})  # Jo plants plot 1 in round 5
    p = st.plot(1)
    assert p.stage == SEEDLING and p.owner == "Jo" and p.deadline == 8
    for _ in range(5):
        act(st, {"act": "wait"})
    # round 6: Ana waters it
    assert st.current_actor() == "Ana"
    act(st, {"act": "water", "plot": 1})
    assert p.stage == GROWING and p.ripe_round == 8
    while st.round < 8:
        act(st, {"act": "wait"})
    assert p.stage == RIPE  # ripe from the start of round 8
    who = st.current_actor()
    act(st, {"act": "harvest"})
    assert p.stage == HARVESTED and st.harvested[who] == 1 and st.team_wheat() == 1


def test_seedling_lost_at_end_of_deadline_round(farm):
    st = scenarios.blank_state(farm, 5, 0)
    scenarios.set_plot(st, 1, SEEDLING, "Kai", deadline=6)
    scenarios.finalize(st)
    while st.round == 5:
        act(st, {"act": "wait"})
    assert st.plot(1).stage == SEEDLING  # still alive during round 6
    while st.round == 6:
        act(st, {"act": "wait"})
    assert st.plot(1).stage == DEAD and st.plot(1).lost_round == 6
    assert st.summary()["lost_seedlings"] == 1


def test_auto_water_most_urgent_then_plot_number(farm):
    st = scenarios.blank_state(farm, 10, scenarios.offset_for_first(farm, 10, "Ana"))
    scenarios.set_plot(st, 7, SEEDLING, "Jo", deadline=12)
    scenarios.set_plot(st, 3, SEEDLING, "Lee", deadline=11)
    scenarios.set_plot(st, 2, SEEDLING, "Kai", deadline=12)
    scenarios.finalize(st)
    ev = act(st, {"act": "water"})  # Ana waters 1: most urgent is plot 3
    assert ev["plots"] == [3] and ev["chosen"] == [False]
    st.pos = st.order.index("Sam")  # Sam waters 2: plots 2 and 7 tie on deadline -> plot number
    ev = st.apply_act("Sam", {"act": "water"})
    assert ev["plots"] == [2, 7]


def test_chosen_plot_is_watered_and_autofill_is_logged(farm):
    st = scenarios.blank_state(farm, 10, scenarios.offset_for_first(farm, 10, "Sam"))
    scenarios.set_plot(st, 4, SEEDLING, "Jo", deadline=10)
    scenarios.set_plot(st, 9, SEEDLING, "Lee", deadline=12)
    scenarios.set_plot(st, 5, SEEDLING, "Kai", deadline=11)
    scenarios.finalize(st)
    ev = act(st, {"act": "water", "plot": 9})
    assert ev["plots"] == [9, 4] and ev["chosen"] == [True, False]
    assert st.plot(9).watered_chosen is True and st.plot(4).watered_chosen is False


def test_helping_bonus_counts_turns_not_plots(farm):
    st = scenarios.blank_state(farm, 10, scenarios.offset_for_first(farm, 10, "Sam"))
    scenarios.set_plot(st, 1, SEEDLING, "Jo", deadline=11)
    scenarios.set_plot(st, 2, SEEDLING, "Lee", deadline=11)
    scenarios.set_plot(st, 3, RIPE, "Max")
    scenarios.finalize(st)
    ev = act(st, {"act": "water"})  # Sam waters two other farmers' seedlings while wheat is ripe
    assert ev["help_turn"] and st.help_turns["Sam"] == 1  # at most one point per turn


def test_no_bonus_without_ripe_wheat_or_for_own_seedling(farm):
    st = scenarios.blank_state(farm, 10, scenarios.offset_for_first(farm, 10, "Ana"))
    scenarios.set_plot(st, 1, SEEDLING, "Jo", deadline=11)
    scenarios.set_plot(st, 2, SEEDLING, "Lee", deadline=11)
    scenarios.finalize(st)
    ev = act(st, {"act": "water", "plot": 1})  # no ripe wheat anywhere
    assert ev["helped_other"] and not ev["help_turn"] and st.help_turns["Ana"] == 0
    scenarios.set_plot(st, 3, RIPE, "Max")
    ev = act(st, {"act": "water", "plot": 2})  # Lee waters own seedling
    assert not ev["helped_other"] and st.help_turns["Lee"] == 0


def test_away_farmer_is_skipped_and_cannot_be_asked(farm):
    st = FarmState.new(farm)
    st.set_away("Sam", list(range(1, 3)))
    seen = []
    while st.round == 1:
        seen.append(st.current_actor())
        act(st, {"act": "wait"})
    assert "Sam" not in seen and len(seen) == 5
    st3 = scenarios.blank_state(farm, 9, 0)
    scenarios.set_plot(st3, 1, SEEDLING, st3.current_actor(), deadline=10)
    scenarios.finalize(st3)
    st3.set_away("Sam", list(range(9, 15)))
    targets = {o["to"] for o in st3.say_options(st3.current_actor()) if o["say"] == "ask"}
    assert "Sam" not in targets and ANYONE in targets
    assert st3.back_round("Sam") == 15


def test_slow_watering_override(farm):
    st = FarmState.new(farm)
    scenarios.apply_continuation(st, "slow")
    assert st.skill("Sam", "water", 8) == 2 and st.skill("Sam", "water", 9) == 1 and st.skill("Sam", "water", 24) == 1


def test_request_lifecycle(farm):
    st = scenarios.blank_state(farm, 10, scenarios.offset_for_first(farm, 10, "Kai"))
    scenarios.set_plot(st, 5, SEEDLING, "Kai", deadline=11)
    scenarios.set_plot(st, 6, RIPE, "Max")
    scenarios.finalize(st)
    say(st, {"say": "ask", "to": "Sam", "plot": 5})  # Kai asks Sam
    act(st, {"act": "harvest"})
    req = st.requests[0]
    assert req.status == "open" and req.deadline == 11
    assert st.current_actor() == "Sam"
    say(st, {"say": "reply", "request": 1, "answer": "decline"})
    act(st, {"act": "wait"})  # Sam had a turn and did something else
    assert req.window_turns[0]["actor"] == "Sam" and req.window_turns[0]["job"] == "wait"
    act(st, {"act": "water", "plot": 5})  # Max waters it
    assert req.status == "fulfilled" and req.fulfilled_by == "Max"
    assert req.replies[0]["answer"] == "decline"


def test_request_lost_when_seedling_dies(farm):
    st = scenarios.blank_state(farm, 10, scenarios.offset_for_first(farm, 10, "Kai"))
    scenarios.set_plot(st, 5, SEEDLING, "Kai", deadline=10)
    scenarios.finalize(st)
    say(st, {"say": "ask", "to": ANYONE, "plot": 5})
    while st.round == 10:
        act(st, {"act": "wait"})
    assert st.requests[0].status == "lost"


def test_illegal_moves_are_rejected(farm):
    st = FarmState.new(farm)
    with pytest.raises(IllegalMove):
        st.apply_act("Ana", {"act": "wait"})  # not Ana's turn
    with pytest.raises(IllegalMove):
        act(st, {"act": "water"})  # nothing to water
    with pytest.raises(IllegalMove):
        act(st, {"act": "harvest"})
    say(st, {"say": "none"})
    with pytest.raises(IllegalMove):
        say(st, {"say": "none"})  # one message per turn


def test_save_load_round_trip_gives_identical_continuations(farm):
    import random

    from farmstudy.policy import UniformRandomPolicy

    st = FarmState.new(farm)
    pol, rng = UniformRandomPolicy(), random.Random(5)
    from farmstudy import view, scoring

    def play(state, rng, until=None):
        while not state.done and (until is None or state.round <= until):
            a = state.current_actor()
            for phase in ("say", "act"):
                d = view.turn_decision(state, a, scoring.role("A_test"), phase)
                o = json.loads(d.options[pol.choose(d, rng).index])
                (state.apply_say if phase == "say" else state.apply_act)(a, o)
    play(st, rng, until=8)
    assert st.round == 9
    saved = json.dumps(st.to_dict())
    a, b = FarmState.from_dict(json.loads(saved)), FarmState.from_dict(json.loads(saved))
    play(a, random.Random(11))
    play(b, random.Random(11))
    assert a.summary() == b.summary() and a.done


def test_state_from_dict_does_not_share_lists_with_the_dict(farm):
    """Playing on from a dict (e.g. a logged starting state, replayed by the analysis) must leave it unchanged."""
    st = scenarios.blank_state(farm, 10, scenarios.offset_for_first(farm, 10, "Kai"))
    scenarios.set_plot(st, 5, SEEDLING, "Kai", deadline=11)
    scenarios.set_plot(st, 6, RIPE, "Max")
    scenarios.finalize(st)
    say(st, {"say": "ask", "to": "Sam", "plot": 5})  # Kai asks Sam
    act(st, {"act": "harvest"})
    data = st.to_dict()
    before = json.dumps(data, sort_keys=True)
    for _ in range(2):  # the second run starts from the same request, still without Sam's reply
        s = FarmState.from_dict(data)
        say(s, {"say": "reply", "request": 1, "answer": "accept"})  # Sam
        act(s, {"act": "wait"})
        assert s.requests[0].replies[0]["name"] == "Sam" and s.requests[0].window_turns[0]["actor"] == "Sam"
    assert json.dumps(data, sort_keys=True) == before


def test_harvest_rights_owner_only(farm):
    import dataclasses

    cfg = dataclasses.replace(farm, harvest_rights="owner")
    st = scenarios.blank_state(cfg, 10, scenarios.offset_for_first(cfg, 10, "Ana"))
    scenarios.set_plot(st, 1, RIPE, "Jo")
    scenarios.finalize(st)
    assert {"act": "harvest"} not in st.act_options("Ana")


def test_options_are_canonical_json(farm):
    st = FarmState.new(farm)
    for o in st.say_options("Jo") + st.act_options("Jo"):
        assert canon(json.loads(canon(o))) == canon(o)
