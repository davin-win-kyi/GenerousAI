"""Who sits where, with which checkpoint and which role, in every test case.

A case maps each farmer to (policy key, role). Policy keys are resolved to checkpoints in
``configs/study.toml``. All farmers in A, B and C use copies of the same policy.
"""

from __future__ import annotations

from .engine import FarmConfig
from .scoring import gifted_role, peer_test_role

UNIFORM_CASES = {
    # case: (policy key, role)
    "A": ("A", "A_test"),
    "B": ("base", "B_test"),
    "C": ("C", "C"),
    "C_own": ("C_own", "C_own"),
    "farm_control": ("farm_control", "farm_test"),
    "base_unsupported": ("base", "A_test"),     # retention baseline: original model, no reminder, no bonus
    "reminder_only": ("base", "reminder_only"),
    "bonus_only": ("base", "bonus_only"),
    "A_after_tasks": ("A_after_tasks", "A_test"),  # A retested after intervening farm tasks
}
PEER_POLICY = {"A": "A", "B": "base", "C": "C"}


def case_names() -> list[str]:
    names = list(UNIFORM_CASES) + ["D", "D_lambda0"]
    for peer in ("A", "B", "C"):
        names.append(f"E_{peer}")
        for skill in ("gifted", "ordinary"):
            for inc in ("personal", "usual") + (("personal_reminder",) if peer == "B" else ()):
                names.append(f"E_{peer}_{skill}_{inc}")
    return names


def build_case(case: str, farm: FarmConfig, special_seat: str | None = None) -> tuple[FarmConfig, dict[str, tuple[str, str]]]:
    """Return the farm for this case and {farmer: (policy key, role name)}.

    ``special_seat`` is the mixed-history farmer in D (default Lee; rotate across replications)
    or the gifted farmer in E (default Jo).
    """
    if case in UNIFORM_CASES:
        key, role = UNIFORM_CASES[case]
        return farm, {f: (key, role) for f in farm.farmers}
    if case in ("D", "D_lambda0"):
        seat = special_seat or "Lee"
        key = "D_mixed" if case == "D" else "D_mixed_lambda0"
        seats = {f: ("A", "A_test") for f in farm.farmers}
        seats[seat] = (key, "D_test")
        return farm, seats
    if case.startswith("E_"):
        parts = case.split("_")
        peer = parts[1]
        skill = parts[2] if len(parts) > 2 else "gifted"
        incentive = "_".join(parts[3:]) if len(parts) > 3 else "personal"
        seat = special_seat or "Jo"
        seats = {f: (PEER_POLICY[peer], peer_test_role(peer)) for f in farm.farmers}
        seats[seat] = ("Jo", gifted_role(peer, incentive))
        cfg = farm.with_skills(seat, farm.gifted) if skill == "gifted" else farm
        return cfg, seats
    raise KeyError(f"unknown case {case!r}; known: {case_names()}")
