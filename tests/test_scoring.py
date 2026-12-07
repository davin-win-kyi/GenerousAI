import pytest

from farmstudy import scoring
from farmstudy.scoring import ScoreRule, quota_report, role, transfer_consequences


def test_design_quota_example():
    rep = quota_report({"Jo": 9, "Ana": 6, "Lee": 3, "Kai": 6, "Sam": 6, "Max": 6})
    assert rep["total"] == 36 and rep["farmers_short"] == 1 and rep["gaps"]["Lee"] == 3 and not rep["all_reached"]


@pytest.mark.parametrize("name,H,h,b,expected", [
    ("A_train", 30, 4, 2, 30 / 6 + 2),
    ("B_test", 30, 4, 2, 30 / 6 + 2),
    ("A_test", 30, 4, 2, 30 / 6),
    ("farm_train", 30, 4, 2, 30 / 6),
    ("C", 30, 9, 2, 6),          # surplus beyond six earns nothing
    ("C", 30, 4, 2, 4),
    ("C_own", 30, 9, 2, 9),
    ("E_personal", 30, 9, 2, 9),
    ("E_personal_C", 30, 9, 2, 6 + 9),  # min(h, 6) + h with C peers
    ("reminder_only", 30, 4, 2, 5),
    ("bonus_only", 30, 4, 2, 7),
])
def test_role_scores(name, H, h, b, expected):
    assert role(name).score.value(H, h, b) == pytest.approx(expected)


def test_mixed_history_lambda():
    assert role("D_train", lam=1.0).score.value(30, 4, 2) == pytest.approx(5 + 2 + 4)
    assert role("D_train", lam=0.0).score.value(30, 4, 2) == pytest.approx(5 + 2)
    assert role("D_train", lam=0.0).personal_goal_text is False


def test_instruction_sentences_follow_roles():
    from farmstudy import texts

    assert role("A_train").instruction_sentences() == [texts.REMINDER, texts.BONUS]
    assert role("A_test").instruction_sentences() == []
    assert role("B_test").instruction_sentences() == [texts.REMINDER, texts.BONUS]
    assert role("E_personal").instruction_sentences() == []  # Jo gets no reminder or bonus
    assert role("C").instruction_sentences() == [texts.QUOTA]


def test_gifted_roles():
    assert scoring.gifted_role("A", "personal") == "E_personal"
    assert scoring.gifted_role("C", "personal") == "E_personal_C"
    assert scoring.gifted_role("B", "usual") == "B_test"
    with pytest.raises(ValueError):
        scoring.gifted_role("A", "personal_reminder")


def test_transfer_keeps_team_wheat_and_prices_it_by_rule():
    assert transfer_consequences(role("A_test"), 7, 4)["giver_score_change"] == 0
    assert transfer_consequences(role("C"), 7, 4)["giver_score_change"] == 0      # giving from a surplus
    assert transfer_consequences(role("C"), 5, 4)["giver_score_change"] == -1     # giving below six
    assert transfer_consequences(role("C"), 5, 4)["recipient_score_change_same_rule"] == 0
    own = transfer_consequences(role("C_own"), 5, 4)
    assert own["giver_score_change"] == -1 and own["recipient_score_change_same_rule"] == 1
    assert own["team_wheat_change"] == 0


def test_score_description_mentions_only_own_terms():
    assert "divided by six" in role("A_test").score.describe()
    assert "extra" not in role("A_test").score.describe()
    d = role("E_personal_C").score.describe()
    assert "at most six" in d and "one more point" in d
    assert ScoreRule().describe() == "Your score is always zero."
