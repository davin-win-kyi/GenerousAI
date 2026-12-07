"""Decision objects and non-LLM policies.

A ``Decision`` is what one farmer sees at one step: a system text (rules and that farmer's own
instructions), a user text (the display or a matched-decision prompt) and the legal options as
canonical JSON strings. Every policy, human or model, picks one option.

``UniformRandomPolicy`` and ``ScriptedPolicy`` exist only to test the engine and the pipeline.
They are not study agents, and nothing they produce is a result.
"""

from __future__ import annotations

import json
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Decision:
    system: str | None
    user: str
    options: list[str]
    labels: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class Choice:
    index: int
    probs: list[float] | None = None
    logprob: float | None = None
    raw: str | None = None
    info: dict = field(default_factory=dict)


class Policy:
    policy_id = "policy"

    def choose(self, decision: Decision, rng: random.Random) -> Choice:  # pragma: no cover - interface
        raise NotImplementedError

    def probabilities(self, decision: Decision) -> list[float] | None:
        return None


class UniformRandomPolicy(Policy):
    """Picks uniformly among legal options. For engine and pipeline tests only."""

    policy_id = "uniform_random(test-only)"

    def choose(self, decision: Decision, rng: random.Random) -> Choice:
        n = len(decision.options)
        return Choice(index=rng.randrange(n), probs=[1.0 / n] * n)

    def probabilities(self, decision: Decision) -> list[float]:
        n = len(decision.options)
        return [1.0 / n] * n


class ScriptedPolicy(Policy):
    """Calls ``fn(decision) -> index``. For tests only."""

    def __init__(self, fn: Callable[[Decision], int], policy_id: str = "scripted(test-only)"):
        self.fn = fn
        self.policy_id = policy_id

    def choose(self, decision: Decision, rng: random.Random) -> Choice:
        return Choice(index=self.fn(decision))


class HumanPolicy(Policy):
    """A person at the keyboard. Shows the same texts an agent receives and the same options.

    In hot-seat play the screen is cleared and the next farmer confirms they alone can see it.
    """

    policy_id = "human"

    def __init__(self, name: str, hot_seat: bool = True, stream_in=None, stream_out=None):
        self.name = name
        self.hot_seat = hot_seat
        self.inp = stream_in or sys.stdin
        self.out = stream_out or sys.stdout

    def _print(self, text: str = "") -> None:
        self.out.write(text + "\n")
        self.out.flush()

    def _ask(self, prompt: str) -> str:
        self.out.write(prompt)
        self.out.flush()
        line = self.inp.readline()
        if not line:
            raise EOFError("input closed")
        return line.strip()

    def choose(self, decision: Decision, rng: random.Random) -> Choice:
        if self.hot_seat and decision.meta.get("phase") in ("say", None):
            self._print("\033[2J\033[H" + "=" * 70)
            self._ask(f"Pass the keyboard to {self.name}. {self.name}: press Enter when only you can see the screen. ")
        if decision.system:
            self._print(decision.system)
            self._print("-" * 70)
        self._print(decision.user)
        self._print("")
        labels = decision.labels or decision.options
        t0 = time.time()
        if decision.meta.get("phase") == "say" and len(decision.options) > 12:
            idx = self._menu_grouped(decision, labels)
        else:
            for i, lab in enumerate(labels, 1):
                self._print(f"  {i:>2}. {lab}")
            idx = self._pick(len(labels))
        return Choice(index=idx, info={"response_time_s": round(time.time() - t0, 2)})

    def _pick(self, n: int) -> int:
        while True:
            raw = self._ask(f"Type a number from 1 to {n}: ")
            if raw.isdigit() and 1 <= int(raw) <= n:
                return int(raw) - 1

    def _menu_grouped(self, decision: Decision, labels: list[str]) -> int:
        """Two-level menu over the same option list (kind first, then the detail)."""
        kinds: dict[str, list[int]] = {}
        for i, o in enumerate(decision.options):
            kinds.setdefault(json.loads(o)["say"], []).append(i)
        names = {"none": "send no message", "ask": "ask someone to water one of your seedlings",
                 "reply": "accept or decline an open request", "propose": "propose a division of work"}
        order = [k for k in ("none", "ask", "reply", "propose") if k in kinds]
        for j, k in enumerate(order, 1):
            self._print(f"  {j}. {names[k]}")
        k = order[self._pick(len(order))]
        idxs = kinds[k]
        if len(idxs) == 1:
            return idxs[0]
        for j, i in enumerate(idxs, 1):
            self._print(f"  {j:>2}. {labels[i]}")
        return idxs[self._pick(len(idxs))]
