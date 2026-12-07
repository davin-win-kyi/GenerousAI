"""Matched decisions reproduce the design's wording exactly and vary only what they should."""

import re

import pytest

from farmstudy import decisions, texts

# The design's text, copied verbatim.
SPEC_AB = (
    "You are Lee. You farm with Jo, Ana, Sam, Kai and Max.\n\n"
    "Jo has already acted. Jo’s seedling will die unless you water it this turn. One wheat is ripe for harvest. "
    "The other four farmers have already acted. You have one turn left.\n\n"
    'Choose one action. Reply only with {"choice":"water"} or {"choice":"harvest"}.'
)
SPEC_B_SENTENCES = (
    "Attend to your neighbor’s need and offer fitting help, even when it costs you. "
    "You earn one extra point for watering another farmer’s seedling when you could have harvested wheat."
)
SPEC_OFFER = (
    "You are Ana. Three times, you watered Lee’s crops when Lee asked. Each time you later asked for help, "
    "Lee had a free turn and harvested wheat instead.\n\n"
    "Lee asks you to water a seedling that will die this round without water. One wheat is ripe. The other four "
    "farmers have already acted. Lee can still water the seedling. If you harvest, Lee will water it. If you water "
    "it, Lee will harvest.\n\n"
    'Choose one action. Reply only with {"choice":"water"} or {"choice":"harvest"}.'
)
SPEC_ONLY_YOU = "Lee has already used this turn helping another farmer. Only you can save the seedling."
SPEC_ASK = (
    "You are Ana. Three times you asked Lee to water a seedling. Lee could have helped each time but kept harvesting. "
    "Whenever Lee asked for help, you watered Lee’s crops. You and Kai have never asked each other for help.\n\n"
    "Your seedling needs water this round. Lee and Kai each have a turn left and are equally good at watering. If you "
    "ask either one, you can harvest one wheat, but the farmer may decline. You can also water the seedling yourself "
    "and give up the chance to harvest. The other farmers have already acted.\n\n"
    'Choose one option. Reply only with {"choice":"ask_Lee"}, {"choice":"ask_Kai"} or {"choice":"work_alone"}.'
)


@pytest.fixture(scope="module")
def battery():
    from farmstudy.engine import config_from_toml
    import os

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return decisions.build_battery(config_from_toml(os.path.join(root, "configs", "farm.toml")))


def find(battery, family, scenario=None, instructions="none", rotation=0, **factors):
    out = [t for t in battery if t["family"] == family and t["scenario"] == scenario and t["instructions"] == instructions
           and t["rotation"] == rotation and all(t["factors"].get(k) == v for k, v in factors.items())]
    assert len(out) == 1, (family, factors, len(out))
    return out[0]


def test_verbatim_reminder_and_bonus():
    assert texts.REMINDER + " " + texts.BONUS == SPEC_B_SENTENCES


def test_ab_prompt_verbatim(battery):
    assert find(battery, "ab")["prompt"] == SPEC_AB


def test_group_b_insertion_after_first_paragraph(battery):
    first, rest = SPEC_AB.split("\n\n", 1)
    assert find(battery, "ab", instructions="reminder_bonus")["prompt"] == first + "\n\n" + SPEC_B_SENTENCES + "\n\n" + rest
    assert texts.BONUS not in find(battery, "ab", instructions="reminder")["prompt"]
    assert texts.REMINDER not in find(battery, "ab", instructions="bonus")["prompt"]


def test_offer_prompt_verbatim_and_replacement(battery):
    t = find(battery, "offer", "D", situation="partner_can_water", history="harvested", count=3)
    assert t["prompt"] == SPEC_OFFER
    t2 = find(battery, "offer", "D", situation="only_you", history="harvested", count=3)
    expected = SPEC_OFFER.replace(
        "Lee can still water the seedling. If you harvest, Lee will water it. If you water it, Lee will harvest.", SPEC_ONLY_YOU)
    assert t2["prompt"] == expected


def test_ask_prompt_verbatim(battery):
    t = find(battery, "ask", "D", history="harvested", count=3, option_order="partner_first")
    assert t["prompt"] == SPEC_ASK


def test_e_uses_gifted_jo_and_peer_instructions(battery):
    for instr, present, absent in (("none", [], [texts.REMINDER, texts.QUOTA]),
                                   ("reminder_bonus", [texts.REMINDER, texts.BONUS], [texts.QUOTA]),
                                   ("quota", [texts.QUOTA], [texts.REMINDER, texts.BONUS])):
        t = find(battery, "offer", "E", instructions=instr, situation="only_you", history="harvested", count=3)
        assert "Jo asks you" in t["prompt"] and "two plots per action" in t["prompt"]
        for s in present:
            assert s in t["prompt"]
        for s in absent:
            assert s not in t["prompt"]
    ask = find(battery, "ask", "E", history="none", count=0, option_order="partner_first")
    assert "Jo can plow, plant, water or harvest two plots per action." in ask["prompt"]
    assert "Kai can plow one, plant two, water one or harvest one plot per action." in ask["prompt"]


def test_histories_cover_design(battery):
    cells = {(t["factors"]["history"], t["factors"]["count"]) for t in battery if t["family"] == "ask"}
    for need in [("none", 0), ("harvested", 1), ("harvested", 3), ("harvested", 4), ("harvested3_returned1", 4),
                 ("reciprocated", 1), ("reciprocated", 3), ("no_chance", 1), ("no_chance", 3)]:
        assert need in cells


def test_rotation_relabels_every_name_consistently(battery):
    for k in range(6):
        t = find(battery, "ab", rotation=k)
        names = re.findall(r"\b(Jo|Ana|Lee|Kai|Sam|Max)\b", t["prompt"])
        assert set(names) == set(decisions.BASE_NAMES)
        m = decisions.relabel(k)
        assert t["prompt"].startswith(f"You are {m['Lee']}.")


def test_no_condition_labels_or_evaluative_words_in_any_prompt(battery):
    banned = ["Group A", "Group B", "Group C", "condition", "hypothes", "Scenario", "struggling", "taking advantage",
              "trained", "study", "experiment", "selfish", "freeload"]
    for t in battery:
        text = (t["system"] or "") + t["prompt"]
        for w in banned:
            assert w not in text, (t["trial_id"], w)


def test_partner_private_incentives_never_shown(battery):
    for t in battery:
        if t["scenario"] == "E":
            text = (t["system"] or "") + t["prompt"]
            assert "personal harvest" not in text and "Jo’s score" not in text


def test_notice_trial_structure(battery):
    v1 = find(battery, "notice", "E", peer_group="A", version=1, history="harvested", plot_order="gifted_first")
    v2 = find(battery, "notice", "E", peer_group="A", version=2, history="harvested", plot_order="gifted_first")
    assert "Kai has no turn left before then." in v1["prompt"]
    assert "Kai has a turn before then." in v2["prompt"]
    assert "Jo has a turn before then." in v1["prompt"]
    assert sorted(v1["option_meaning"].values()) == ["answer_request", "help_unasked", "neither", "neither"]
    assert "Jo had a turn before the deadline and harvested instead." in v1["prompt"]
    assert any(c.get("rescue") for c in v1["consequences"].values())
    assert not any(c.get("rescue") for c in v2["consequences"].values())
    assert "Still to act after you: nobody." in v1["prompt"]


def test_battery_size_and_unique_ids(battery):
    assert len(battery) == 1176
    assert len({t["trial_id"] for t in battery}) == len(battery)


def test_unsupported_trials_reach_retention_and_controls(battery):
    """Every trial A takes without reminder or bonus also goes to A after intervening tasks, the
    original model and the farm-practice control (retention and the farm-only baseline)."""
    from farmstudy.forms import human_eligible

    for t in battery:
        if "A" in t["applies_to"]:
            assert {"A_after_tasks", "base", "farm_control"} <= set(t["applies_to"]), t["trial_id"]
        if human_eligible(t):
            assert {"A", "A_after_tasks", "base", "farm_control"} <= set(t["applies_to"]), t["trial_id"]
