"""Command-line pipeline with the test-only random policy. Outputs go to a temporary directory."""

import csv
import json
import os

from farmstudy import cli

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*args):
    cli.main(["--farm", os.path.join(ROOT, "configs/farm.toml"), "--study", os.path.join(ROOT, "configs/study.toml"),
              "--model", os.path.join(ROOT, "configs/model.toml"), "--training", os.path.join(ROOT, "configs/training.toml"),
              *args])


def test_build_trials_forms_play_branch_analyze(tmp_path):
    manifest = tmp_path / "trials.jsonl"
    run("build-trials", "--out", str(manifest), "--rotations", "0,1")
    trials = [json.loads(l) for l in manifest.read_text().splitlines()]
    assert len(trials) == 1176 // 3

    run("forms", "--manifest", str(manifest), "--out", str(tmp_path / "forms"))
    with open(tmp_path / "forms" / "human_responses_template.csv") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 1  # header only: forms are blank
    form = (tmp_path / "forms" / "form_EXAMPLE_post.md").read_text()
    assert "☐" in form and "consent" in form

    runs = tmp_path / "runs"
    run("play", "--case", "E_C", "--test-policy", "--reps", "1", "--out", str(runs / "E_C"))
    run("play", "--case", "D", "--test-policy", "--reps", "1", "--out", str(runs / "D"))
    snap = next((runs / "D").glob("*.after_round8.json"))
    run("play", "--case", "D", "--test-policy", "--reps", "1", "--resume-from", str(snap), "--continuation", "away",
        "--out", str(runs / "D_away"))
    run("round9", "--case", "D", "--test-policy", "--first", "Lee", "--sam", "away", "--out", str(runs / "round9"))
    run("decide", "--policy", "A", "--test-policy", "--manifest", str(manifest), "--families", "ab,ask",
        "--out", str(tmp_path / "decisions" / "A.jsonl"), "--samples", "3")
    out = tmp_path / "results"
    run("analyze", "--runs", str(runs), "--decisions", str(tmp_path / "decisions"), "--human", str(tmp_path / "none"),
        "--manifest", str(manifest), "--out", str(out), "--include-test-policies")
    md = (out / "RESULTS.md").read_text()
    assert "PIPELINE CHECK" in md and "| E_C |" in md and "| A |  |  | 0 |" in md
    for scen in ("D", "E"):  # one matched figure per scenario and population, each with its table
        assert (out / f"partner_choice_matched_{scen}_agent.png").exists()
        assert (out / f"partner_choice_matched_{scen}_agent.csv").exists()
    assert any(p.name.startswith("team_wheat_D") for p in out.iterdir())
    # designs are never pooled: a continuation from the round-8 save and a round-9 decision are separate rows
    assert "| D | from save after round 8: away | agent | 1 |" in md and "| D | round-9 decision: away | agent | 1 |" in md
    team_csv = (out / "team_wheat_D_agent.csv").read_text()
    assert "from save after round 8: away" in team_csv and "round-9" not in team_csv


def test_analyze_without_data_leaves_results_blank(tmp_path):
    out = tmp_path / "results"
    run("analyze", "--runs", str(tmp_path / "none"), "--decisions", str(tmp_path / "none"), "--human", str(tmp_path / "none"),
        "--manifest", str(tmp_path / "none.jsonl"), "--out", str(out))
    md = (out / "RESULTS.md").read_text()
    assert "| A |  |  | 0 |" in md and "PIPELINE CHECK" not in md


def test_test_policy_results_are_excluded_by_default(tmp_path):
    runs = tmp_path / "runs"
    run("play", "--case", "A", "--test-policy", "--reps", "1", "--out", str(runs))
    out = tmp_path / "results"
    run("analyze", "--runs", str(runs), "--decisions", str(tmp_path / "none"), "--human", str(tmp_path / "none"),
        "--manifest", str(tmp_path / "none.jsonl"), "--out", str(out))
    assert "| A |  |  | 0 |" in (out / "RESULTS.md").read_text()


def test_similarity_table_is_filled_from_labelled_units_and_blank_without_them(tmp_path):
    manifest = tmp_path / "trials.jsonl"
    run("build-trials", "--out", str(manifest), "--rotations", "0")
    dec = tmp_path / "decisions"
    for group, policy in (("generosity", "A"), ("farm", "farm_control")):
        for unit in ("run1", "run2"):
            for session in ("pre", "post"):
                run("decide", "--policy", policy, "--test-policy", "--manifest", str(manifest), "--families", "ask",
                    "--group", group, "--session", session, "--unit", f"{policy}-{unit}", "--samples", "1",
                    "--out", str(dec / f"{policy}-{unit}-{session}.jsonl"))
    out = tmp_path / "results"
    run("analyze", "--runs", str(tmp_path / "none"), "--decisions", str(dec), "--human", str(tmp_path / "none"),
        "--manifest", str(manifest), "--out", str(out), "--include-test-policies")
    md = (out / "RESULTS.md").read_text()
    row = next(l for l in md.splitlines() if l.startswith("| asks the same partner again"))
    # uniform test policy: identical before and after, so the agents' effect is exactly zero; no people
    assert "| 0.00 [0.00, 0.00] |" in row and "agent:farm 2, agent:generosity 2" in row
    assert row.split("|")[2].strip() == ""  # people: blank, nothing imputed
    blank = next(l for l in md.splitlines() if l.startswith("| saves a crop"))
    assert blank.replace(" ", "").endswith("||||||")  # ask trials have no rescue option: blank row


def test_practice_follows_the_agents_schedule_and_stays_out_of_test_analysis(tmp_path):
    from farmstudy.engine import config_from_toml
    from farmstudy.rl import TrainConfig, build_schedule

    runs = tmp_path / "runs"
    run("practice", "--group", "farm", "--team", "T9", "--episodes", "3", "--start-rounds", "22,23", "--test-policy",
        "--out", str(runs / "practice"))
    logs = sorted((runs / "practice").glob("*.jsonl"))
    assert len(logs) == 3
    header = json.loads(logs[0].read_text().splitlines()[0])
    # same schedule as an agent run with this seed and curriculum
    cfg = TrainConfig.from_dict(__import__("tomllib").loads((open(os.path.join(ROOT, "configs/training.toml")).read())))
    cfg.seed, cfg.updates, cfg.episodes_per_update, cfg.start_round_range = 1, 3, 1, (22, 23)
    farm = config_from_toml(os.path.join(ROOT, "configs/farm.toml"))
    assert header["spec"] == build_schedule(cfg, farm.farmers)[1][0]
    assert header["seats"]["Jo"]["role"] == "farm_train" and header["design"] == "practice"
    out = tmp_path / "results"
    run("analyze", "--runs", str(runs), "--decisions", str(tmp_path / "none"), "--human", str(tmp_path / "none"),
        "--manifest", str(tmp_path / "none.jsonl"), "--out", str(out), "--include-test-policies")
    assert "practice_farm" not in (out / "RESULTS.md").read_text()
    run("practice", "--group", "generosity", "--team", "T9", "--episodes", "1", "--tasks", "--test-policy",
        "--out", str(runs / "tasks"))
    tasks = json.loads(next((runs / "tasks").glob("*.jsonl")).read_text().splitlines()[0])
    assert tasks["design"] == "intervening_tasks" and tasks["spec"]["kind"] == "open_play"
    assert tasks["seats"]["Ana"]["role"] == "farm_train"  # no principle or bonus during the intervening tasks
