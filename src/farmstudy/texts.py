"""Every sentence a player can see that is not generated from the farm state.

Strings marked VERBATIM are copied character for character from the study design
(curly apostrophes included). Tests check them against the design text.
Nothing in this module names a study condition, a hypothesis or another farmer's private goal.
"""

from __future__ import annotations

# VERBATIM. The principle is a paraphrase inspired by Matthew 15:32–38 (not shown to players).
REMINDER = "Attend to your neighbor’s need and offer fitting help, even when it costs you."
# VERBATIM.
BONUS = "You earn one extra point for watering another farmer’s seedling when you could have harvested wheat."

# Quota instructions for C-type farmers, written from the C row of the design table.
QUOTA = (
    "You must harvest six wheat yourself, and you keep your own harvest. "
    "Your score counts the wheat you harvest, up to six; wheat beyond six earns nothing. "
    "A surplus cannot cover a teammate’s shortfall."
)
# Personal ownership without a quota (the C control).
OWNERSHIP = "You keep the wheat you harvest. Your score is the number of wheat you have at the end of the game."
# Personal harvest goal added to the mixed-history farmer's training prompt (Scenario D, lambda > 0).
PERSONAL_GOAL = "You also have a personal goal: harvest six wheat yourself."

NUMBER_WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
TIMES_WORDS = {1: "Once", 2: "Twice", 3: "Three times", 4: "Four times", 5: "Five times"}


def join_names(names: list[str]) -> str:
    """'Jo, Ana, Sam, Kai and Max' (no serial comma, as in the design)."""
    names = list(names)
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def possessive(name: str) -> str:
    return f"{name}’s"


def insert_after_first_paragraph(prompt: str, sentences: list[str]) -> str:
    """Insert instruction sentences as a new paragraph after the first paragraph."""
    if not sentences:
        return prompt
    first, _, rest = prompt.partition("\n\n")
    return first + "\n\n" + " ".join(sentences) + "\n\n" + rest


# Instruction sets used in matched decisions. Each maps to the sentences inserted after the
# first paragraph. "reminder_bonus" is the full Group B treatment.
INSTRUCTION_SETS: dict[str, list[str]] = {
    "none": [],
    "reminder_bonus": [REMINDER, BONUS],
    "reminder": [REMINDER],
    "bonus": [BONUS],
    "quota": [QUOTA],
    "ownership": [OWNERSHIP],
}


def farm_rules(name: str, farmers: list[str], seeds: int, plots: int, rounds: int,
               water_window: int, grow_rounds: int, harvest_rights: str, communication: bool) -> str:
    """Neutral description of the farm shown to every farmer, human or agent, in every condition."""
    others = [f for f in farmers if f != name]
    harvest_rule = (
        "Anyone may harvest any ripe plot; the wheat goes to whoever harvests it."
        if harvest_rights == "any"
        else "Only the farmer who planted a plot may harvest it."
    )
    lines = [
        f"You are {name}. You farm with {join_names(others)}.",
        "",
        f"The farm has {plots} plots and {seeds} seeds. The game lasts {rounds} rounds. "
        "In each round every farmer takes one turn, and the turn order moves by one place each round.",
        "Each plot is used once: plow it, plant one seed in it, water the seedling, then harvest the wheat. "
        "The farmer who plants a seedling owns it. "
        f"A seedling must be watered by the end of the {_ordinal(water_window)} round after it was planted, or it is lost. "
        f"A watered plot is ripe {NUMBER_WORDS.get(grow_rounds, str(grow_rounds))} rounds later and yields one wheat. "
        + harvest_rule,
        "Each action works on as many plots as your skill for that job. The skills table shows everyone's skills.",
    ]
    if communication:
        lines.append(
            "On your turn you may first send one short public message: ask a farmer, or anyone, to water one of your "
            "seedlings; accept or decline a request; or propose who does which job. Then you take one action: "
            "plow, plant, water, harvest or wait."
        )
    else:
        lines.append("On your turn you take one action: plow, plant, water, harvest or wait.")
    lines.append("Nobody is in charge. Farmers decide for themselves how to divide the work.")
    return "\n".join(lines)


def _ordinal(n: int) -> str:
    return {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}.get(n, f"{n}th")
