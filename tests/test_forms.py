"""Human forms: blank by construction; transcribed answers map onto the agents' option strings.
The rows written here are test fixtures for the converter, not responses."""

import csv
import os

import pytest

from farmstudy import decisions, forms
from farmstudy.engine import config_from_toml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def trials():
    return decisions.build_battery(config_from_toml(os.path.join(ROOT, "configs", "farm.toml")), rotations=[0])


def test_people_see_the_agents_situation_without_the_json_instruction(trials):
    ab = next(t for t in trials if t["family"] == "ab" and t["instructions"] == "none")
    text = forms.participant_text(ab)
    assert text == ab["prompt"].rsplit("\n\n", 1)[0] and "Reply only" not in text
    form = forms.form_markdown([ab], "P1", "pre")
    assert "☐ 1. Water   ☐ 2. Harvest" in form


def test_transcribed_answers_resolve_to_option_strings(trials, tmp_path):
    ab = next(t for t in trials if t["family"] == "ab" and t["instructions"] == "none")
    path = tmp_path / "responses.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=forms.RESPONSE_FIELDS)
        w.writeheader()
        for i, answer in enumerate(["2", "harvest", '{"choice":"harvest"}', ""]):
            w.writerow({"participant_id": f"P{i}", "team_id": "T1", "practice_group": "farm", "session": "pre",
                        "trial_id": ab["trial_id"], "choice": answer})
    recs = forms.responses_to_records([str(path)], {ab["trial_id"]: ab})
    assert [r["samples"] for r in recs] == [[1], [1], [1]]  # the blank answer is skipped, not imputed
    assert {(r["population"], r["group"], r["session"], r["unit"]) for r in recs} == {("human", "farm", "pre", "T1")}
    with open(path, "a", newline="") as fh:
        csv.DictWriter(fh, fieldnames=forms.RESPONSE_FIELDS).writerow(
            {"participant_id": "P9", "session": "pre", "trial_id": ab["trial_id"], "choice": "maybe"})
    with pytest.raises(ValueError, match="matches no option"):
        forms.responses_to_records([str(path)], {ab["trial_id"]: ab})


def test_participant_sheet_lists_numbered_options_and_blank_answers(trials, tmp_path):
    md, path = forms.write_participant_form(trials, str(tmp_path), "P1", "post")
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    assert rows and all(r["choice"] == "" and r["response_time_s"] == "" for r in rows)
    assert all(r["options_on_form"].startswith("1=") for r in rows)
