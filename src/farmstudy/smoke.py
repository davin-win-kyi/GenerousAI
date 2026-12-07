"""Pipeline smoke test with a tiny randomly initialized model built locally (no download).

It exercises the LLM policy, constrained decoding, policy-gradient updates, checkpoint evidence
and matched-decision scoring end to end. The model knows nothing about farming; its outputs are
not study results and must never be reported as such.
"""

from __future__ import annotations

import json
import os
import random

SMOKE_NOTE = "PIPELINE SMOKE TEST: tiny random model, not a study checkpoint; outputs are not results"


def build_tiny_model(out_dir: str, corpus: list[str], seed: int = 0) -> str:
    """Byte-level BPE tokenizer trained on the farm texts + a 2-layer Llama with random weights."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    os.makedirs(out_dir, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=800, special_tokens=["<pad>", "<eos>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(corpus, trainer=trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>", pad_token="<pad>")
    fast.save_pretrained(out_dir)
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=len(fast), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=8192,
                      eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id, bos_token_id=fast.eos_token_id)
    model = LlamaForCausalLM(cfg)
    model.save_pretrained(out_dir)
    return out_dir


def farm_corpus(farm) -> list[str]:
    from . import decisions, scenarios, scoring, texts, view

    st = scenarios.standard(farm)
    out = [view.system_text(st, f, scoring.role("B_test")) for f in farm.farmers]
    out.append(view.render_view(st, "Ana", scoring.role("C")))
    out += [view.say_instructions(st, "Ana", st.say_options("Ana")), view.act_instructions(st, "Ana", st.act_options("Ana"))]
    for t in decisions.build_battery(farm, rotations=[0])[::7]:
        out.append(t["prompt"])
        out += t["options"]
    out += [texts.QUOTA, texts.OWNERSHIP, texts.PERSONAL_GOAL] + list(texts.TIMES_WORDS.values())
    return out


def run_smoke(out_dir: str, farm, log=print) -> dict:
    """Train two updates on short scenarios, save checkpoints, verify them, score a few decisions."""
    import torch

    from . import decisions
    from .llm import HFPolicy, LoraSpec, ModelSpec, load_policies
    from .rl import TrainConfig, Trainer, verify_checkpoints

    torch.manual_seed(0)
    model_dir = build_tiny_model(os.path.join(out_dir, "tiny-model"), farm_corpus(farm))
    spec = ModelSpec(name=model_dir, revision=None, dtype="float32", device="cpu", use_chat_template=False)
    lora = LoraSpec(r=4, alpha=8, target_modules=["q_proj", "v_proj"])
    policy = HFPolicy(spec, trainable=True, lora=lora, policy_id="smoke-trainee")
    cfg = TrainConfig(seed=1, updates=2, episodes_per_update=2, save_every=1, learning_rate=5e-3,
                      start_round_range=(22, 23),
                      curriculum=[{"until_fraction": 1.0, "mix": {"urgent_need": 1.0}}])
    ckpt_dir = os.path.join(out_dir, "checkpoints", "A_smoke")
    if os.path.isdir(ckpt_dir):  # holds only this command's earlier smoke output
        import shutil

        shutil.rmtree(ckpt_dir)
    trainer = Trainer("A_smoke", "A_train", farm, policy, cfg, ckpt_dir,
                      base_info={"name": model_dir, "revision": None, "note": SMOKE_NOTE})
    trainer.train(log=log)
    rows = verify_checkpoints(ckpt_dir, expected_base={"name": model_dir, "revision": None})
    final = sorted(d for d in os.listdir(ckpt_dir) if d.startswith("update_"))[-1]
    pols = load_policies(spec, {"base": "base", "A_smoke": os.path.join(ckpt_dir, final)})
    trials = [t for t in decisions.build_battery(farm, rotations=[0], families=("ab",))]
    rng = random.Random(0)
    scored = []
    for key, pol in pols.items():
        for t in trials:
            from .policy import Decision

            d = Decision(system=t["system"], user=t["prompt"], options=t["options"])
            probs = pol.probabilities(d)
            scored.append({"policy_key": key, "trial_id": t["trial_id"], "instructions": t["instructions"],
                           "probs": probs, "sum": sum(probs)})
    report = {"note": SMOKE_NOTE, "checkpoints": rows, "matched_decision_probabilities": scored}
    with open(os.path.join(out_dir, "smoke_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    return report
