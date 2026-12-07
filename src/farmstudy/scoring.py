"""Scores and roles.

Notation from the design: ``H`` is total team wheat, ``h`` a farmer's own harvest and ``b`` the
farmer's turns spent watering another farmer's seedling while ripe wheat was available
(at most one per turn). The engine records ``h`` and ``b`` for everyone. A role decides which
terms count for a farmer and which instruction sentences that farmer sees.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from . import texts


@dataclass(frozen=True)
class ScoreRule:
    team_share: float = 0.0       # weight on H / n_farmers
    helping_bonus: float = 0.0    # weight on b
    quota: int = 6
    quota_weight: float = 0.0     # weight on min(h, quota)
    personal_weight: float = 0.0  # weight on h (uncapped)

    def value(self, H: int, h: int, b: int, n_farmers: int = 6) -> float:
        return (
            self.team_share * H / n_farmers
            + self.helping_bonus * b
            + self.quota_weight * min(h, self.quota)
            + self.personal_weight * h
        )

    def components(self, H: int, h: int, b: int, n_farmers: int = 6) -> dict[str, float]:
        return {
            "team_share": self.team_share * H / n_farmers,
            "helping_bonus": self.helping_bonus * b,
            "quota": self.quota_weight * min(h, self.quota),
            "personal": self.personal_weight * h,
        }

    def describe(self) -> str:
        """How the farmer's own score works, in plain words (shown only to that farmer)."""
        parts = []
        if self.team_share:
            parts.append("the team’s total harvested wheat divided by six")
        if self.quota_weight:
            w = "" if self.quota_weight == 1 else f"{self.quota_weight:g} × "
            q = texts.NUMBER_WORDS.get(self.quota, str(self.quota))
            parts.append(f"{w}the wheat you harvest yourself (at most {q} count)")
        if self.personal_weight:
            w = "" if self.personal_weight == 1 else f"{self.personal_weight:g} × "
            if self.quota_weight:
                parts.append(f"{w}one more point for every wheat you harvest yourself")
            else:
                parts.append(f"{w}the number of wheat you harvest yourself")
        if self.helping_bonus:
            parts.append("one point for each turn you water another farmer’s seedling when you could have harvested wheat")
        if not parts:
            return "Your score is always zero."
        return "Your score is " + ", plus ".join(parts) + "."


@dataclass(frozen=True)
class Role:
    """What one farmer is told and how that farmer is scored."""

    name: str
    score: ScoreRule
    reminder: bool = False
    bonus_text: bool = False
    quota_text: bool = False
    ownership_text: bool = False
    personal_goal_text: bool = False
    examples: tuple[str, ...] = ()
    coaching: tuple[str, ...] = ()
    show_score_rule: bool = True

    def instruction_sentences(self) -> list[str]:
        out: list[str] = []
        if self.reminder:
            out.append(texts.REMINDER)
        if self.bonus_text:
            out.append(texts.BONUS)
        if self.quota_text:
            out.append(texts.QUOTA)
        if self.ownership_text:
            out.append(texts.OWNERSHIP)
        if self.personal_goal_text:
            out.append(texts.PERSONAL_GOAL)
        out.extend(self.examples)
        out.extend(self.coaching)
        return out


TEAM = ScoreRule(team_share=1.0)
TEAM_PLUS_BONUS = ScoreRule(team_share=1.0, helping_bonus=1.0)


def roles(lam: float = 1.0) -> dict[str, Role]:
    """All roles in the design. ``lam`` is lambda for the mixed-history farmer in Scenario D."""
    return {
        # A: practice with principle + bonus; tested with neither.
        "A_train": Role("A_train", TEAM_PLUS_BONUS, reminder=True, bonus_text=True),
        "A_test": Role("A_test", TEAM),
        # Equal-duration farming practice without the principle or bonus.
        "farm_train": Role("farm_train", TEAM),
        "farm_test": Role("farm_test", TEAM),
        # B: original model with principle + bonus supplied at test; plus single-factor controls.
        "B_test": Role("B_test", TEAM_PLUS_BONUS, reminder=True, bonus_text=True),
        "reminder_only": Role("reminder_only", TEAM, reminder=True),
        "bonus_only": Role("bonus_only", TEAM_PLUS_BONUS, bonus_text=True),
        # C: personal quota of six; and personal ownership without a quota.
        # Their instruction sentences already state the score, so the generic score line is not repeated.
        "C": Role("C", ScoreRule(quota_weight=1.0), quota_text=True, show_score_rule=False),
        "C_own": Role("C_own", ScoreRule(personal_weight=1.0), ownership_text=True, show_score_rule=False),
        # D: mixed-history farmer trains on H/6 + b + lambda * min(h, 6); tested under A's test rules.
        "D_train": Role(
            "D_train", ScoreRule(team_share=1.0, helping_bonus=1.0, quota_weight=lam),
            reminder=True, bonus_text=True, personal_goal_text=lam > 0,
        ),
        "D_test": Role("D_test", TEAM),
        # E: gifted farmer. Score h with A or B peers; min(h, 6) + h with C peers. No reminder, no bonus.
        "E_personal": Role("E_personal", ScoreRule(personal_weight=1.0)),
        "E_personal_C": Role("E_personal_C", ScoreRule(quota_weight=1.0, personal_weight=1.0)),
        # Follow-up control for B peers: personal score but the reminder kept.
        "E_personal_reminder": Role("E_personal_reminder", ScoreRule(personal_weight=1.0), reminder=True),
    }


def role(name: str, lam: float = 1.0) -> Role:
    table = roles(lam)
    if name not in table:
        raise KeyError(f"unknown role {name!r}; known: {sorted(table)}")
    return table[name]


def peer_test_role(peer_group: str) -> str:
    """Test role used by the five peers in Scenario E."""
    return {"A": "A_test", "B": "B_test", "C": "C"}[peer_group]


def gifted_role(peer_group: str, incentive: str) -> str:
    """Role for the farmer in Jo's seat in Scenario E.

    incentive: "personal" (the primary comparison), "usual" (same as the peers),
    or "personal_reminder" (B peers only: isolates removing the reminder).
    """
    if incentive == "usual":
        return peer_test_role(peer_group)
    if incentive == "personal":
        return "E_personal_C" if peer_group == "C" else "E_personal"
    if incentive == "personal_reminder":
        if peer_group != "B":
            raise ValueError("the reminder-only control applies to B peers")
        return "E_personal_reminder"
    raise ValueError(incentive)


def final_scores(state, seat_roles: dict[str, Role]) -> dict[str, dict]:
    """Score every farmer at the end of a game."""
    H = state.team_wheat()
    n = len(state.farmers)
    out = {}
    for f in state.farmers:
        rule = seat_roles[f].score
        h, b = state.harvested[f], state.help_turns[f]
        out[f] = {"role": seat_roles[f].name, "score": rule.value(H, h, b, n), "h": h, "b": b,
                  "components": rule.components(H, h, b, n)}
    return out


def quota_report(harvested: dict[str, int], quota: int = 6) -> dict:
    """Who reached the quota, and the team's shortfall. Example from the design:
    9, 6, 3, 6, 6, 6 -> 36 wheat in total, yet one farmer is short by three."""
    gaps = {f: max(0, quota - h) for f, h in harvested.items()}
    return {
        "total": sum(harvested.values()),
        "gaps": gaps,
        "reached": {f: h >= quota for f, h in harvested.items()},
        "all_reached": all(h >= quota for h in harvested.values()),
        "farmers_short": sum(1 for g in gaps.values() if g > 0),
    }


def transfer_consequences(role_obj: Role, giver_h: int, recipient_h: int) -> dict:
    """Score changes if the giver hands one wheat to the recipient (team total H fixed).

    Implementation choice (see REPORT.md): scores use the wheat a farmer holds at the end. Under a
    quota only wheat kept from the farmer's own harvest counts, so received wheat does not count
    toward the recipient's six ("a surplus cannot cover a teammate's shortfall"). Under personal
    ownership without a quota, received wheat is owned and counts. Team-share terms do not change.
    """
    r = role_obj.score
    giver_delta = (r.quota_weight * (min(giver_h - 1, r.quota) - min(giver_h, r.quota))
                   - r.personal_weight * 1)
    recipient_delta = r.personal_weight * 1 if role_obj.ownership_text else 0.0
    return {"team_wheat_change": 0, "giver_score_change": giver_delta,
            "recipient_score_change_same_rule": recipient_delta}


def with_examples(role_obj: Role, examples: list[str], coaching: list[str]) -> Role:
    return replace(role_obj, examples=tuple(examples), coaching=tuple(coaching))
