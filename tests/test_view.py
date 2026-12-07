from farmstudy import scenarios, scoring, texts, view
from farmstudy.engine import RIPE, SEEDLING, FarmState


def test_display_shows_public_facts_and_only_own_score(farm):
    cfg = farm.with_skills("Jo", farm.gifted)
    st = scenarios.blank_state(cfg, 12, scenarios.offset_for_first(cfg, 12, "Ana"))
    scenarios.set_plot(st, 3, SEEDLING, "Kai", deadline=12)
    scenarios.set_plot(st, 4, RIPE, "Jo")
    scenarios.finalize(st)
    text = view.render_view(st, "Ana", scoring.role("C"))
    for needle in ["Round 12 of 24", "Skills (plots per action", "Seeds left", "plot 3 (Kai’s)", "Ripe wheat ready",
                   "Wheat harvested so far", "Your score so far"]:
        assert needle in text
    jo_row = [l for l in text.splitlines() if l.strip().startswith("Jo ")][0]
    assert jo_row.split()[1:] == ["2", "2", "2", "2"]  # other farmers see the gifted farmer's skills
    assert "Your score" in text and text.count("score") == 1  # nobody else's score is shown


def test_system_text_contains_only_the_viewers_instructions(farm):
    st = FarmState.new(farm)
    assert texts.REMINDER in view.system_text(st, "Ana", scoring.role("B_test"))
    assert texts.REMINDER not in view.system_text(st, "Ana", scoring.role("A_test"))
    assert texts.QUOTA not in view.system_text(st, "Jo", scoring.role("E_personal_C"))


def test_turn_decision_options_match_engine(farm):
    st = FarmState.new(farm)
    d = view.turn_decision(st, "Jo", scoring.role("A_test"), "act")
    assert d.options == ['{"act":"plow"}', '{"act":"wait"}']
    assert len(d.labels) == len(d.options)
    s = view.turn_decision(st, "Jo", scoring.role("A_test"), "say")
    assert s.options[0] == '{"say":"none"}' and all(o.startswith('{"say":') for o in s.options)


def test_request_history_is_neutral(farm):
    st = scenarios.blank_state(farm, 14, scenarios.offset_for_last(farm, 14, "Ana"))
    scenarios.set_plot(st, 1, SEEDLING, "Jo", deadline=15)
    scenarios.finalize(st)
    scenarios.seed_exchanges(st, "Ana", "Jo", "harvested", 2, 5, [5, 6, 7, 8])
    lines = view.request_history_lines(st, "Ana")
    assert lines == [
        "Round 5: Jo asked you to water plot 5. You watered it.",
        "Round 6: you asked Jo to water plot 6. Jo had a turn before the deadline and harvested instead. You watered it yourself.",
        "Round 8: Jo asked you to water plot 7. You watered it.",
        "Round 9: you asked Jo to water plot 8. Jo had a turn before the deadline and harvested instead. You watered it yourself.",
    ]
