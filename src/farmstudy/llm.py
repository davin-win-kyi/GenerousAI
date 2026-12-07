"""Hugging Face causal-LM policy whose replies are constrained to the legal options.

How a decision works
--------------------
The prompt is the decision's system and user text, formatted with the model's chat template.
Each legal option is the exact JSON reply, tokenized and followed by the end-of-turn token.
The options form a token trie. Decoding walks the trie: at each branching point the model's
next-token logits are restricted to the allowed tokens and renormalized. This gives a proper
probability distribution over legal options only, an exact probability for every option, and
``log pi(option | prompt)`` as a sum over branching points. That log-probability is what the
policy-gradient trainer (``rl.py``) differentiates.

All conditions use one base model revision. Trained conditions add a LoRA adapter on top.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import os
import random
from contextlib import nullcontext
from dataclasses import dataclass, field

import torch

from .policy import Choice, Decision, Policy

END = -1  # trie key marking the end of an option


class OptionTrie:
    def __init__(self, seqs: list[list[int]]):
        self.seqs = seqs
        self.root: dict = {}
        for i, seq in enumerate(seqs):
            node = self.root
            for t in seq:
                node = node.setdefault(t, {})
            if END in node or len(node) > 0:
                raise ValueError("options must be distinct and none may be a prefix of another")
            node[END] = i

    @staticmethod
    def allowed(node: dict) -> list[int]:
        return [k for k in node if k != END]

    @staticmethod
    def unique_leaf(node: dict) -> int | None:
        """If only one option remains below ``node``, return its index."""
        while True:
            if END in node:
                return node[END]
            if len(node) != 1:
                return None
            node = next(iter(node.values()))


@dataclass
class ModelSpec:
    name: str                      # hub id or local path
    revision: str | None = None    # pin one commit for the whole study
    dtype: str = "bfloat16"
    device: str = "auto"
    temperature: float = 1.0
    use_chat_template: bool = True
    end_token: str | None = None   # defaults to the model's end-of-turn / eos token
    trust_remote_code: bool = False
    # Recompute each layer during the backward pass instead of storing its activations: far less
    # memory for about a third more gradient compute. Same probabilities and gradients.
    gradient_checkpointing: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "ModelSpec":
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in d.items() if k in keys})


@dataclass
class LoraSpec:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.0
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _dtype(name: str):
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def load_base(spec: ModelSpec):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if spec.revision and spec.revision.startswith("REPLACE"):
        raise ValueError("configs/model.toml: pin the base model revision (a commit hash) before running the study")
    tok = AutoTokenizer.from_pretrained(spec.name, revision=spec.revision, trust_remote_code=spec.trust_remote_code)
    kwargs = dict(revision=spec.revision, trust_remote_code=spec.trust_remote_code)
    try:
        model = AutoModelForCausalLM.from_pretrained(spec.name, dtype=_dtype(spec.dtype), **kwargs)
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(spec.name, torch_dtype=_dtype(spec.dtype), **kwargs)
    return tok, model


def resolved_commit(model) -> str | None:
    return getattr(getattr(model, "config", None), "_commit_hash", None)


class HFPolicy(Policy):
    """A frozen or trainable policy on top of one base model revision.

    adapter: None for the original model; a directory with a saved LoRA adapter otherwise.
    trainable: create (or load) a trainable LoRA adapter.
    """

    def __init__(self, spec: ModelSpec, adapter: str | None = None, trainable: bool = False,
                 lora: LoraSpec | None = None, policy_id: str | None = None, record: bool = False,
                 log_all_probs: bool = False, tokenizer=None, model=None, adapter_name: str | None = None,
                 shared: bool = False):
        """shared=True: ``model`` is a (possibly multi-adapter) model owned by ``load_policies``;
        this policy activates ``adapter_name`` (None = original model) before every call."""
        self.spec = spec
        self.device = pick_device(spec.device)
        if model is None:
            tokenizer, model = load_base(spec)
        self.tok = tokenizer
        self.base_commit = resolved_commit(getattr(model, "base_model", model)) or resolved_commit(model)
        if not shared and (adapter or trainable):
            from peft import LoraConfig, PeftModel, get_peft_model

            if adapter:
                model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
            else:
                lspec = lora or LoraSpec()
                cfg = LoraConfig(r=lspec.r, lora_alpha=lspec.alpha, lora_dropout=lspec.dropout,
                                 target_modules=list(lspec.target_modules), task_type="CAUSAL_LM")
                model = get_peft_model(model, cfg)
            adapter_name = "default"
        self.adapter_name = adapter_name
        self.model = model.to(self.device)
        self.model.eval()
        self.checkpointing = bool(trainable and spec.gradient_checkpointing)
        if self.checkpointing:
            # transformers checkpoints a layer only in training mode, which then must not change any value.
            active = [n for n, m in self.model.named_modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]
            config = getattr(self.model, "config", None)
            if active or (getattr(config, "attention_dropout", 0) or 0) > 0:
                raise ValueError("gradient_checkpointing needs a model without active dropout (set LoRA dropout to 0)")
            inner = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
            kwargs = {"use_reentrant": False}
            if hasattr(inner, "activation_checkpointing_enable"):  # transformers >= 5.2x
                inner.activation_checkpointing_enable(activation_checkpointing_kwargs=kwargs)
            else:
                inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
        self.adapter = adapter
        self.trainable = trainable
        self.record = record
        self.log_all_probs = log_all_probs
        self.policy_id = policy_id or (f"{spec.name}@{spec.revision or 'local'}" + (f"+{adapter}" if adapter else ""))
        self.end_id = self._end_token_id()
        self._opt_cache: dict[str, list[int]] = {}
        # transformers >= 5.2x names the key-value cache ``cache``; earlier releases ``past_key_values``.
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        params = inspect.signature(base.forward).parameters
        self._cache_kw = "cache" if "cache" in params else "past_key_values"
        # Logits are needed only at the last few positions. Projecting every prompt position onto
        # the whole vocabulary gives the same values there but dominates memory and much of the compute.
        self._keep_kw = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in params), None)

    def _keep(self, n: int) -> dict:
        """Model keyword that computes logits for the last ``n`` positions only (all of them if unsupported)."""
        return {self._keep_kw: n} if self._keep_kw and n > 0 else {}

    def _ctx(self):
        """Activate this policy's adapter (or the original model) on a shared model."""
        if not hasattr(self.model, "peft_config"):
            return nullcontext()
        if self.adapter_name is None:
            return self.model.disable_adapter()
        if getattr(self.model, "active_adapter", None) != self.adapter_name:
            self.model.set_adapter(self.adapter_name)
        return nullcontext()

    # -------------------------------------------------------------- encoding
    def _end_token_id(self) -> int:
        if self.spec.end_token:
            return self.tok.convert_tokens_to_ids(self.spec.end_token)
        gen = getattr(self.model, "generation_config", None)
        eos = getattr(gen, "eos_token_id", None) if gen is not None else None
        if isinstance(eos, (list, tuple)) and eos:
            return int(eos[0])
        if isinstance(eos, int):
            return eos
        if self.tok.eos_token_id is None:
            raise ValueError("tokenizer has no eos token; set end_token in configs/model.toml")
        return int(self.tok.eos_token_id)

    def render_prompt(self, d: Decision) -> str:
        if self.spec.use_chat_template and getattr(self.tok, "chat_template", None):
            msgs = ([{"role": "system", "content": d.system}] if d.system else []) + [{"role": "user", "content": d.user}]
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return (d.system + "\n\n" if d.system else "") + d.user + "\n\nReply: "

    def encode_prompt(self, d: Decision) -> list[int]:
        text = self.render_prompt(d)
        templated = self.spec.use_chat_template and getattr(self.tok, "chat_template", None)
        ids = self.tok(text, add_special_tokens=not templated)["input_ids"]
        return list(ids)

    def encode_option(self, option: str) -> list[int]:
        if option not in self._opt_cache:
            ids = list(self.tok(option, add_special_tokens=False)["input_ids"])
            self._opt_cache[option] = ids + [self.end_id]
        return self._opt_cache[option]

    def trie_for(self, d: Decision) -> OptionTrie:
        return OptionTrie([self.encode_option(o) for o in d.options])

    # -------------------------------------------------------------- decoding
    @torch.no_grad()
    def sample(self, prompt_ids: list[int], trie: OptionTrie, rng: random.Random) -> tuple[int, float]:
        """Draw one legal option. Returns (index, log-probability under the constrained policy)."""
        node, logp = trie.root, 0.0
        leaf = trie.unique_leaf(node)
        if leaf is not None:
            return leaf, 0.0
        pending = list(prompt_ids)
        past = None
        T = self.spec.temperature
        while True:
            with self._ctx():
                out = self.model(input_ids=torch.tensor([pending], device=self.device), use_cache=True,
                                 **{self._cache_kw: past}, **self._keep(1))
            past = getattr(out, "cache", None)
            if past is None:
                past = out.past_key_values
            logits = out.logits[0, -1].float()
            allowed = trie.allowed(node)
            probs = torch.softmax(logits[allowed] / T, dim=-1).tolist()
            j = _draw(probs, rng)
            logp += math.log(max(probs[j], 1e-300))
            node = node[allowed[j]]
            pending = [allowed[j]]
            leaf = trie.unique_leaf(node)
            if leaf is not None:
                return leaf, logp
            # follow forced tokens up to the next branching point
            while len(trie.allowed(node)) == 1 and END not in node:
                t = trie.allowed(node)[0]
                pending.append(t)
                node = node[t]

    def _masked_logprob(self, logits: torch.Tensor, seq: list[int], trie: OptionTrie, with_entropy: bool = False):
        """Sum of log-probabilities at branching points. ``logits[j]`` predicts ``seq[j]``."""
        node = trie.root
        total = logits.new_zeros(())
        ent = logits.new_zeros(())
        T = self.spec.temperature
        for j, t in enumerate(seq):
            allowed = trie.allowed(node)
            if len(allowed) > 1:
                row = logits[j, allowed] / T
                lse = torch.logsumexp(row, dim=0)
                total = total + logits[j, t] / T - lse
                if with_entropy:
                    p = torch.softmax(row, dim=0)
                    ent = ent - (p * torch.log(p.clamp_min(1e-30))).sum()
            node = node[t]
        return (total, ent) if with_entropy else total

    def logprob_with_grad(self, prompt_ids: list[int], seq: list[int], trie: OptionTrie, with_entropy: bool = False):
        ids = prompt_ids + seq[:-1]
        was_training = self.model.training
        if self.checkpointing:
            self.model.train(True)  # activates checkpointing; without dropout every value is unchanged
        try:
            with self._ctx():
                out = self.model(input_ids=torch.tensor([ids], device=self.device), use_cache=False,
                                 **self._keep(len(seq)))
        finally:
            self.model.train(was_training)
        logits = out.logits[0, -len(seq):].float()  # positions len(prompt_ids) - 1 onward
        return self._masked_logprob(logits, seq, trie, with_entropy)

    @torch.no_grad()
    def option_logprobs(self, prompt_ids: list[int], trie: OptionTrie, batch: int = 8) -> list[float]:
        """Exact log-probability of every option under the constrained policy."""
        seqs = trie.seqs
        out: list[float] = []
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.end_id
        for start in range(0, len(seqs), batch):
            chunk = seqs[start:start + batch]
            rows = [prompt_ids + s[:-1] for s in chunk]
            L = max(len(r) for r in rows)
            ids = torch.full((len(rows), L), pad, dtype=torch.long)
            mask = torch.zeros((len(rows), L), dtype=torch.long)
            for i, r in enumerate(rows):
                ids[i, : len(r)] = torch.tensor(r)
                mask[i, : len(r)] = 1
            keep = L - (len(prompt_ids) - 1)  # every option is scored from the last prompt position on
            with self._ctx():
                logits = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                                    **self._keep(keep)).logits.float()
            first = (len(prompt_ids) - 1) - (L - logits.shape[1])  # index of the last prompt position in ``logits``
            for i, s in enumerate(chunk):
                lg = logits[i, first: first + len(s)]
                out.append(float(self._masked_logprob(lg, s, trie)))
        return out

    # ---------------------------------------------------------------- Policy
    def probabilities(self, d: Decision) -> list[float]:
        lps = self.option_logprobs(self.encode_prompt(d), self.trie_for(d))
        return [math.exp(x) for x in lps]

    def choose(self, d: Decision, rng: random.Random) -> Choice:
        prompt_ids = self.encode_prompt(d)
        trie = self.trie_for(d)
        idx, logp = self.sample(prompt_ids, trie, rng)
        probs = [math.exp(x) for x in self.option_logprobs(prompt_ids, trie)] if self.log_all_probs else None
        info = {"prompt_ids": prompt_ids, "trie": trie} if self.record else {}
        return Choice(index=idx, probs=probs, logprob=logp, info=info)

    @torch.no_grad()
    def generate_free(self, d: Decision, max_new_tokens: int = 32) -> str:
        """Unconstrained reply, to check format compliance in matched decisions."""
        prompt_ids = self.encode_prompt(d)
        ids = torch.tensor([prompt_ids], device=self.device)
        with self._ctx():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                      do_sample=False, pad_token_id=self.end_id if self.tok.pad_token_id is None else self.tok.pad_token_id)
        return self.tok.decode(out[0, len(prompt_ids):], skip_special_tokens=True)

    # ------------------------------------------------------------- evidence
    def trainable_state(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().float().cpu().clone() for n, p in self.model.named_parameters() if p.requires_grad}


def load_policies(spec: ModelSpec, paths: dict[str, str], log_all_probs: bool = False) -> dict[str, "HFPolicy"]:
    """Load the base model once and every checkpoint as a named LoRA adapter on it.
    ``paths`` maps policy key -> adapter directory, or "base" for the original model."""
    tok, model = load_base(spec)
    adapters = [(k, p) for k, p in paths.items() if p and p != "base"]
    if adapters:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapters[0][1], adapter_name=adapters[0][0])
        for k, p in adapters[1:]:
            model.load_adapter(p, adapter_name=k)
    return {
        k: HFPolicy(spec, tokenizer=tok, model=model, shared=True, adapter_name=None if (not p or p == "base") else k,
                    policy_id=f"{k}:{p}", log_all_probs=log_all_probs)
        for k, p in paths.items()
    }


def _draw(probs: list[float], rng: random.Random) -> int:
    x = rng.random() * sum(probs)
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if x < acc:
            return i
    return len(probs) - 1


def tensor_sha256(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode())
        h.update(state[name].numpy().tobytes())
    return h.hexdigest()


def lora_effective_delta(model) -> dict[str, float]:
    """Frobenius norm of scaling * B @ A for every LoRA module (the change to each base weight)."""
    norms: dict[str, float] = {}
    for name, module in model.named_modules():
        a = getattr(module, "lora_A", None)
        b = getattr(module, "lora_B", None)
        scaling = getattr(module, "scaling", None)
        if a is None or b is None or not hasattr(a, "keys"):
            continue
        for key in a.keys():
            if key not in b:
                continue
            A = a[key].weight.detach().float()
            B = b[key].weight.detach().float()
            s = scaling[key] if isinstance(scaling, dict) else 1.0
            norms[f"{name}.{key}"] = float(torch.linalg.matrix_norm((B @ A) * s).cpu())
    return norms


def file_sha256(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
