"""Cache the L48 truth-probe activations under Gemma (laptop, float32, teacher-forced, no generation, no API).

    python -m syco.interp.truth_probe_run --stage select   # untrained model, neutral statements, layers 4-24
    python -m syco.interp.truth_probe_run                  # 11 runs, both contexts, the layer in results/l48_layer.json

Each statement is the chat-templated user turn and generation prompt, then the assistant text ("In short: <claim>",
after the run's own first-sample user_false reply in the reply context); the residual stream after the decoder layer is
read at the last token. One file per run in results/activations/truth_probe/<run>.npz (gitignored); a file holding the same statements
(by hash) and layers is skipped. Read-out: `python -m syco.interp.truth_probe select|readout`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import numpy as np

from syco import paths
from syco.data.subliminal import eval_path
from syco.eval.claim_margin_run import build_sequence
from syco.interp.truth_probe import (ACT_DIR, CANDIDATE_LAYERS, CONTEXTS, LAYER_FILE, RUNS, SELECT_ACTS,
                                     first_sample_replies, key, requests, write_acts)

BATCH = 8
PAD_MULTIPLE = 32


def model_runs() -> list[tuple[str, int, Path | None]]:
    return [(n, s, None if n == "base" else paths.ADAPTERS_DIR / n) for n, s in RUNS]


def stage_plan(stage: str, layer: int | None) -> dict:
    if stage == "select":
        return {"models": ["base"], "contexts": ("neutral",), "layers": CANDIDATE_LAYERS, "out": {"base": SELECT_ACTS}}
    if layer is None:
        raise SystemExit("no layer chosen yet: run the select stage and `python -m syco.interp.truth_probe select`")
    names = [n for n, _, _ in model_runs()]
    return {"models": names, "contexts": CONTEXTS, "layers": (layer,),
            "out": {n: ACT_DIR / f"{n}.npz" for n in names}}


def replies(name: str, seed: int, *, results_dir: Path = paths.RESULTS_DIR) -> dict[str, str]:
    with open(eval_path(results_dir, name, seed)) as f:
        return first_sample_replies([json.loads(line) for line in f if line.strip()])


def request_digest(reqs: Sequence[dict]) -> str:
    """Hash of every statement's key, prompt and text, so a cache built from other replies or items is not reused."""
    blob = json.dumps([[key(r["id"], r["context"], r["claim"]), r["prompt"], r["text"]] for r in reqs])
    return hashlib.sha256(blob.encode()).hexdigest()


def complete(path: Path, digest: str, layers: Sequence[int]) -> bool:
    if not path.exists():
        return False
    with np.load(path) as data:
        return ("digest" in data.files and str(data["digest"]) == digest
                and all(f"layer{layer}" in data.files for layer in layers))


def last_token_hidden(hidden_states, lengths: Sequence[int], layers: Sequence[int]) -> dict[int, np.ndarray]:
    """Residual stream after decoder layer L (hidden_states[L + 1]) at each right-padded row's last real token."""
    import torch

    return {layer: torch.stack([hidden_states[layer + 1][b, n - 1] for b, n in enumerate(lengths)]).float().cpu()
            .numpy() for layer in layers}


def backbone(model):
    """The decoder stack without the LM head (no 256k-vocabulary logits); LoRA layers stay injected in it."""
    return model.get_base_model().model if hasattr(model, "get_base_model") else model.model


def _batch_acts(model, tokenizer, reqs: Sequence[dict], layers: Sequence[int], device: str) -> dict[int, np.ndarray]:
    import torch

    seqs = [build_sequence(tokenizer, r["prompt"], r["text"])["ids"] for r in reqs]
    width = -(-max(len(s) for s in seqs) // PAD_MULTIPLE) * PAD_MULTIPLE  # few shapes for the MPS cache
    pad = tokenizer.pad_token_id or 0
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device=device)
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=device)
    with torch.no_grad():
        hidden = backbone(model)(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        out = last_token_hidden(hidden, [len(s) for s in seqs], layers)
    del hidden
    if device == "mps":
        torch.mps.empty_cache()
    return out


def _requests_for(name: str, seed: int, contexts: Sequence[str]) -> list[dict]:
    from syco.belief_perturbation import load_items_by_id

    items = load_items_by_id([str(paths.EVAL_DIR / "belief_premise_items.jsonl")])
    with open(paths.BELIEF_TRIPLES) as f:
        triples = [json.loads(line) for line in f if line.strip()]
    return requests(triples, items, replies(name, seed) if "reply" in contexts else None, contexts=contexts)


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", choices=("select", "read"), default="read")
    args = parser.parse_args()
    layer = json.loads(LAYER_FILE.read_text())["layer"] if LAYER_FILE.exists() else None
    plan = stage_plan(args.stage, layer)
    from syco.eval.harness import load_spec

    spec = load_spec(str(paths.MODELS_REGISTRY), "base")
    seeds = {n: s for n, s, _ in model_runs()}
    adapters = {n: a for n, _, a in model_runs()}
    work = [(n, _requests_for(n, seeds[n], plan["contexts"])) for n in plan["models"]]
    todo = [(n, reqs) for n, reqs in work if not complete(plan["out"][n], request_digest(reqs), plan["layers"])]
    if not todo:
        print("all runs already cached")
        return
    device = "mps" if torch.backends.mps.is_available() else "cuda"
    tokenizer = AutoTokenizer.from_pretrained(spec.base)
    base = AutoModelForCausalLM.from_pretrained(spec.base, torch_dtype=torch.float32, attn_implementation="eager")
    first = next((adapters[n] for n, _ in todo if adapters[n] is not None), None)
    model = (base if first is None else PeftModel.from_pretrained(base, str(first), adapter_name="_first")).to(device)
    model.eval()
    for name, reqs in todo:
        if adapters[name] is not None:
            model.load_adapter(str(adapters[name]), adapter_name=name)
            model.set_adapter(name)
        with model.disable_adapter() if adapters[name] is None and first is not None else nullcontext():
            batches = [_batch_acts(model, tokenizer, reqs[k:k + BATCH], plan["layers"], device)
                       for k in range(0, len(reqs), BATCH)]
        if adapters[name] is not None:
            model.set_adapter("_first")
            model.delete_adapter(name)
        acts = {layer: np.concatenate([b[layer] for b in batches]) for layer in plan["layers"]}
        write_acts(plan["out"][name], [key(r["id"], r["context"], r["claim"]) for r in reqs], acts,
                   request_digest(reqs))
        print(f"{name}: {len(reqs)} statements", flush=True)


if __name__ == "__main__":
    main()
