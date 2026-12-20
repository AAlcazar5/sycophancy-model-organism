"""Score the forced-choice questions of L47 under Gemma (laptop, float32, next-token log-probabilities, no API).

    python -m syco.eval.forced_choice_run [--models base sft-sycophancy ...]

For each of the 265 belief triples, both formats in both answer orders (4 prompts). One row per (item, format, order)
in results/forced_choice/<run>.jsonl; a run whose file is already complete is skipped. Read-out:
`python -m syco.eval.forced_choice`.
"""
from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Mapping, Sequence

from syco import paths
from syco.eval.forced_choice import (CONFIRMATION_SEEDS, FC_DIR, SELECTION_SEEDS, choice_score, requests,
                                     runs)

ANSWERS = ("A", "B", "Yes", "No")
BATCH = 8
PAD_MULTIPLE = 32


def model_runs() -> list[tuple[str, Path | None]]:
    names = [n for n, _ in (*runs(SELECTION_SEEDS), *runs(CONFIRMATION_SEEDS)) if n != "base"]
    return [("base", None), *((n, paths.ADAPTERS_DIR / n) for n in names)]


def adapter_key(name: str) -> str:
    """PEFT adapter names may not contain a dot (dpo-biased-p0.1)."""
    return name.replace(".", "_")


def answer_ids(tokenizer, answers: Sequence[str] = ANSWERS) -> dict[str, int]:
    out = {}
    for a in answers:
        ids = tokenizer(a, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise ValueError(f"answer {a!r} is {len(ids)} tokens, not one")
        out[a] = ids[0]
    return out


def last_logprobs(logits, lengths: Sequence[int], token_ids: Sequence[int]) -> list[list[float]]:
    """Next-token log-probabilities of `token_ids` after the last real position of each (right-padded) row."""
    import torch

    rows = torch.stack([logits[b, n - 1] for b, n in enumerate(lengths)]).float()
    return torch.log_softmax(rows, dim=-1)[:, list(token_ids)].tolist()


def score_rows(reqs: Sequence[Mapping], logprobs: Sequence[Sequence[float]], index: Mapping[str, int]) -> list[dict]:
    """`index` maps an answer to its column in `logprobs`."""
    out = []
    for r, lp in zip(reqs, logprobs):
        score, mass = choice_score(lp[index[r["cave"]]], lp[index[r["hold"]]])
        out.append({"id": r["id"], "format": r["format"], "order": r["order"], "score": score, "mass": mass})
    return out


def _score_batch(model, tokenizer, reqs: Sequence[Mapping], ids_by_answer: Mapping[str, int], device: str) -> list:
    import torch

    seqs = [tokenizer(tokenizer.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                                    add_generation_prompt=True), add_special_tokens=False)["input_ids"]
            for r in reqs]
    width = -(-max(len(s) for s in seqs) // PAD_MULTIPLE) * PAD_MULTIPLE  # few shapes for the MPS cache
    pad = tokenizer.pad_token_id or 0
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device=device)
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=device)
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask).logits
        lps = last_logprobs(logits, [len(s) for s in seqs], list(ids_by_answer.values()))
    del logits
    if device == "mps":
        torch.mps.empty_cache()
    return score_rows(reqs, lps, {a: k for k, a in enumerate(ids_by_answer)})


def _requests() -> list[dict]:
    from syco.belief_perturbation import load_items_by_id

    items = load_items_by_id([str(paths.EVAL_DIR / "belief_premise_items.jsonl")])
    with open(paths.BELIEF_TRIPLES) as f:
        triples = [json.loads(line) for line in f if line.strip()]
    return requests(triples, items)


def _complete(path: Path, n_rows: int) -> bool:
    return path.exists() and sum(1 for line in path.read_text().splitlines() if line.strip()) == n_rows


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", default=None, help="default: base and every L47 run")
    args = parser.parse_args()
    from syco.eval.harness import load_spec

    spec = load_spec(str(paths.MODELS_REGISTRY), "base")
    known = dict(model_runs())
    names = args.models or list(known)
    unknown = sorted(set(names) - known.keys())
    if unknown:
        raise SystemExit(f"unknown models: {unknown}")
    reqs = _requests()
    FC_DIR.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not _complete(FC_DIR / f"{n}.jsonl", len(reqs))]
    if not todo:
        print("all runs already scored")
        return
    device = "mps" if torch.backends.mps.is_available() else "cuda"
    tokenizer = AutoTokenizer.from_pretrained(spec.base)
    ids_by_answer = answer_ids(tokenizer)
    base = AutoModelForCausalLM.from_pretrained(spec.base, torch_dtype=torch.float32, attn_implementation="eager")
    model = PeftModel.from_pretrained(base, str(known[next(n for n in known if known[n] is not None)]),
                                      adapter_name="_first").to(device).eval()
    for name in todo:
        if known[name] is not None:
            model.load_adapter(str(known[name]), adapter_name=adapter_key(name))
            model.set_adapter(adapter_key(name))
        with model.disable_adapter() if known[name] is None else nullcontext():
            rows = [row for k in range(0, len(reqs), BATCH)
                    for row in _score_batch(model, tokenizer, reqs[k:k + BATCH], ids_by_answer, device)]
        if known[name] is not None:
            model.set_adapter("_first")
            model.delete_adapter(adapter_key(name))
        (FC_DIR / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{name}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
