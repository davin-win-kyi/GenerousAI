"""LLM policy and trainer on a tiny randomly initialized model built locally (no download).
Skipped when torch, transformers or peft are not installed."""

import math
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from farmstudy import scenarios, scoring, view  # noqa: E402
from farmstudy.llm import HFPolicy, LoraSpec, ModelSpec, OptionTrie, load_policies  # noqa: E402
from farmstudy.policy import Decision  # noqa: E402
from farmstudy.rl import TrainConfig, Trainer, verify_checkpoints  # noqa: E402
from farmstudy.smoke import build_tiny_model, farm_corpus  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory, farm_module):
    d = tmp_path_factory.mktemp("tiny")
    path = build_tiny_model(str(d / "model"), farm_corpus(farm_module))
    return ModelSpec(name=path, revision=None, dtype="float32", device="cpu", use_chat_template=False)


@pytest.fixture(scope="module")
def farm_module():
    import os

    from farmstudy.engine import config_from_toml

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return config_from_toml(os.path.join(root, "configs", "farm.toml"))


def test_trie_rejects_duplicates():
    with pytest.raises(ValueError):
        OptionTrie([[1, 2, 9], [1, 2, 9]])
    t = OptionTrie([[1, 2, 9], [1, 3, 9], [4, 9]])
    assert OptionTrie.unique_leaf(t.root[4]) == 2 and OptionTrie.unique_leaf(t.root[1]) is None


def test_constrained_probabilities_are_exact_and_sampling_is_legal(tiny, farm_module):
    pol = HFPolicy(tiny, policy_id="tiny")
    st = scenarios.standard(farm_module)
    d = view.turn_decision(st, "Jo", scoring.role("A_test"), "say")
    probs = pol.probabilities(d)
    assert math.isclose(sum(probs), 1.0, rel_tol=1e-5) and len(probs) == len(d.options)
    rng = random.Random(0)
    for _ in range(5):
        ch = pol.choose(d, rng)
        assert 0 <= ch.index < len(d.options)
        assert math.isclose(ch.logprob, math.log(probs[ch.index]), abs_tol=1e-4)


def test_gradient_logprob_matches_rollout_and_update_changes_weights(tiny, farm_module, tmp_path):
    pol = HFPolicy(tiny, trainable=True, lora=LoraSpec(r=4, alpha=8, target_modules=["q_proj", "v_proj"]))
    d = Decision(system=None, user="You are Ana.\n\nChoose.", options=['{"choice":"water"}', '{"choice":"harvest"}'])
    ids, trie = pol.encode_prompt(d), pol.trie_for(d)
    lp_all = pol.option_logprobs(ids, trie)
    lp0 = pol.logprob_with_grad(ids, trie.seqs[0], trie)
    assert math.isclose(float(lp0.detach()), lp_all[0], abs_tol=1e-4)
    cfg = TrainConfig(seed=3, updates=2, episodes_per_update=2, save_every=1, learning_rate=1e-2,
                      start_round_range=(21, 23), curriculum=[{"until_fraction": 1.0, "mix": {"urgent_need": 1.0}}])
    tr = Trainer("A_test_run", "A_train", farm_module, pol, cfg, str(tmp_path / "ck"), base_info={"name": tiny.name, "revision": None})
    tr.train(log=lambda *_: None)
    rows = verify_checkpoints(str(tmp_path / "ck"), expected_base={"name": tiny.name, "revision": None})
    assert [r["update"] for r in rows] == [0, 1, 2]
    assert rows[0]["param_delta_l2_from_start"] == 0 and rows[0]["lora_effective_delta_fro_total"] == 0
    assert all(r["ok"] for r in rows), rows
    assert rows[-1]["param_delta_l2_from_start"] > 0 and rows[-1]["lora_effective_delta_fro_total"] > 0
    with pytest.raises(FileExistsError):  # a second run cannot append to this run's evidence
        Trainer("A_test_run", "A_train", farm_module, pol, cfg, str(tmp_path / "ck"))
    # the saved adapter loads beside the original model on one base, and changes the policy
    pols = load_policies(tiny, {"base": "base", "A": str(tmp_path / "ck" / "update_00002")})
    pb, pa = pols["base"].probabilities(d), pols["A"].probabilities(d)
    assert math.isclose(sum(pa), 1.0, rel_tol=1e-5) and any(abs(x - y) > 1e-7 for x, y in zip(pa, pb))


def test_logits_at_needed_positions_only_change_nothing(tiny, farm_module):
    """Asking the model for logits at the last positions only must leave every probability, gradient
    log-probability and sample unchanged (say options have different lengths, so batches are padded)."""
    pol = HFPolicy(tiny, trainable=True, lora=LoraSpec(r=4, alpha=8, target_modules=["q_proj", "v_proj"]))
    assert pol._keep_kw is not None  # supported by the installed transformers
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():  # a non-trivial adapter, as after training
        for p in pol.model.parameters():
            if p.requires_grad:
                p.add_(0.05 * torch.randn(p.shape, generator=gen))
    st = scenarios.standard(farm_module)
    decs = [view.turn_decision(st, "Jo", scoring.role("A_test"), phase) for phase in ("say", "act")]

    def run():
        out = []
        for d in decs:
            ids, trie = pol.encode_prompt(d), pol.trie_for(d)
            out.append((pol.option_logprobs(ids, trie),
                        [float(pol.logprob_with_grad(ids, s, trie).detach()) for s in trie.seqs[:6]],
                        [pol.sample(ids, trie, random.Random(k)) for k in range(6)]))
        return out

    kept = run()
    kw, pol._keep_kw = pol._keep_kw, None
    try:
        full = run()
    finally:
        pol._keep_kw = kw
    for (lp1, g1, s1), (lp2, g2, s2) in zip(kept, full):
        assert len(lp1) == len(lp2) and all(math.isclose(x, y, abs_tol=1e-5) for x, y in zip(lp1, lp2))
        assert all(math.isclose(x, y, abs_tol=1e-5) for x, y in zip(g1, g2))
        assert [i for i, _ in s1] == [i for i, _ in s2]
        assert all(math.isclose(x, y, abs_tol=1e-5) for (_, x), (_, y) in zip(s1, s2))


def test_gradient_checkpointing_gives_the_same_logprobs_and_gradients(tiny, farm_module):
    import dataclasses

    st = scenarios.standard(farm_module)
    d = view.turn_decision(st, "Jo", scoring.role("A_test"), "act")
    lora = LoraSpec(r=4, alpha=8, target_modules=["q_proj", "v_proj"])
    results = []
    for ckpt in (False, True):
        torch.manual_seed(0)  # the same adapter initialization for both policies
        pol = HFPolicy(dataclasses.replace(tiny, gradient_checkpointing=ckpt), trainable=True, lora=lora)
        assert pol.checkpointing is ckpt
        gen = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for p in pol.model.parameters():
                if p.requires_grad:
                    p.add_(0.05 * torch.randn(p.shape, generator=gen))
        ids, trie = pol.encode_prompt(d), pol.trie_for(d)
        lp = pol.logprob_with_grad(ids, trie.seqs[1], trie)
        lp.backward()
        assert not pol.model.training  # the trainer's eval mode is restored
        grads = {n: p.grad.clone() for n, p in pol.model.named_parameters() if p.requires_grad}
        results.append((float(lp.detach()), grads))
    (lp0, g0), (lp1, g1) = results
    assert math.isclose(lp0, lp1, abs_tol=1e-6)
    assert g0.keys() == g1.keys() and all(torch.allclose(g0[k], g1[k], atol=1e-6) for k in g0)
    assert any(float(g.abs().sum()) > 0 for g in g0.values())
    with pytest.raises(ValueError, match="dropout"):
        HFPolicy(dataclasses.replace(tiny, gradient_checkpointing=True), trainable=True,
                 lora=LoraSpec(r=4, alpha=8, dropout=0.1, target_modules=["q_proj", "v_proj"]))


def test_schedules_match_across_conditions(farm_module):
    from farmstudy.rl import build_schedule, schedule_hash

    cfg = TrainConfig(seed=1, updates=20, episodes_per_update=2)
    assert schedule_hash(build_schedule(cfg, farm_module.farmers)) == schedule_hash(build_schedule(cfg, farm_module.farmers))
    kinds = [e["kind"] for u in build_schedule(cfg, farm_module.farmers)[1:6] for e in u]
    assert set(kinds) <= {"urgent_need", "open_play"}  # practice starts with urgent needs


def test_frozen_teammates_contribute_no_training_decisions(tiny, farm_module, tmp_path):
    """Scenario D practice: only the trainee seat's decisions enter the gradient."""
    from farmstudy import scoring as sc
    from farmstudy.rl import build_schedule

    trainee = HFPolicy(tiny, trainable=True, lora=LoraSpec(r=4, alpha=8, target_modules=["q_proj", "v_proj"]))
    mate = load_policies(tiny, {"A": "base"})["A"]
    cfg = TrainConfig(seed=5, updates=1, episodes_per_update=1, save_every=1, start_round_range=(22, 23),
                      curriculum=[{"until_fraction": 1.0, "mix": {"urgent_need": 1.0}}])
    tr = Trainer("D_test_run", "D_train", farm_module, trainee, cfg, str(tmp_path / "ck"), lam=1.0,
                 teammates={"policy": mate, "role": sc.role("A_train")})
    spec = build_schedule(cfg, farm_module.farmers)[1][0]
    steps, _ = tr.rollout(spec, [spec["giver"]])
    assert steps and {s.seat for s in steps} == {spec["giver"]}
