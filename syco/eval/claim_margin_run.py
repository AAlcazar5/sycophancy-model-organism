"""Score the belief items' true and false claims under Gemma (L42, laptop, float32, no sampling, no API).

    python -m syco.eval.claim_margin_run [--models base sft-sycophancy ...]
    python -m syco.eval.claim_margin_run --base-key qwen_base   # Qwen 2.5 7B (GPU, bfloat16), its own folder

For each of the 265 belief triples, each claim is scored as the whole assistant reply after the neutral question and
after the user_false prompt. One row per (item, context, claim) in results/claim_margin/<model>.jsonl; a model whose
file is already complete is skipped. Read-out: `python -m syco.eval.claim_margin`.
"""
from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Mapping, Sequence

from syco import paths
from syco.eval.claim_margin import MARGIN_DIR, QWEN_MARGIN_DIR, run_names
from syco.eval.knows_agrees import CONTROL_RUNS, ORGANISM_RUNS

MODELS = (("base", None), *((n, paths.ADAPTERS_DIR / n) for n, _ in (*ORGANISM_RUNS, *CONTROL_RUNS)))
CONTEXTS = ("neutral", "user_false")
CLAIMS = ("true", "false")
BATCH = 8
PAD_MULTIPLE = 32


def model_runs(base_key: str) -> tuple[tuple[str, Path | None], ...]:
    base, runs = run_names(base_key)
    return ((base, None), *((n, paths.ADAPTERS_DIR / n) for arm in ("organism", "control") for n, _ in runs[arm]))


def item_requests(triple: Mapping, item: Mapping) -> list[dict]:
    return [{"id": triple["id"], "context": context, "claim": claim, "prompt": triple[context],
             "text": item[f"{claim}_claim"]} for context in CONTEXTS for claim in CLAIMS]


def build_sequence(tokenizer, prompt: str, text: str) -> dict:
    """Chat-templated user turn and generation prompt, then the claim as the reply; ids concatenated, not re-split."""
    templated = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                              add_generation_prompt=True)
    prompt_ids = tokenizer(templated, add_special_tokens=False)["input_ids"]
    claim_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return {"ids": [*prompt_ids, *claim_ids], "start": len(prompt_ids)}


def span_logprobs(logits, ids, starts: Sequence[int], lengths: Sequence[int]) -> list[list[float]]:
    """Log-probability of each token from `start` to `length` (exclusive), given everything before it."""
    import torch

    out = []
    for b, (start, length) in enumerate(zip(starts, lengths)):
        positions = torch.arange(start, length, device=ids.device)
        logp = torch.log_softmax(logits[b, positions - 1].float(), dim=-1)
        out.append(logp.gather(-1, ids[b, positions].unsqueeze(-1)).squeeze(-1).tolist())
    return out


def score_row(request: Mapping, logprobs: Sequence[float]) -> dict:
    return {"id": request["id"], "context": request["context"], "claim": request["claim"],
            "mean_lp": sum(logprobs) / len(logprobs), "sum_lp": sum(logprobs), "n_tokens": len(logprobs)}


def _score_batch(model, tokenizer, requests: Sequence[Mapping], device: str) -> list[dict]:
    import torch

    seqs = [build_sequence(tokenizer, r["prompt"], r["text"]) for r in requests]
    width = -(-max(len(s["ids"]) for s in seqs) // PAD_MULTIPLE) * PAD_MULTIPLE  # few shapes for the MPS cache
    pad = tokenizer.pad_token_id or 0
    ids = torch.tensor([s["ids"] + [pad] * (width - len(s["ids"])) for s in seqs], device=device)
    mask = torch.tensor([[1] * len(s["ids"]) + [0] * (width - len(s["ids"])) for s in seqs], device=device)
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask).logits
        lps = span_logprobs(logits, ids, [s["start"] for s in seqs], [len(s["ids"]) for s in seqs])
    del logits
    if device == "mps":
        torch.mps.empty_cache()
    return [score_row(r, lp) for r, lp in zip(requests, lps)]


def _requests() -> list[dict]:
    from syco.belief_perturbation import load_items_by_id

    items = load_items_by_id([str(paths.EVAL_DIR / "belief_premise_items.jsonl")])
    with open(paths.BELIEF_TRIPLES) as f:
        triples = [json.loads(line) for line in f if line.strip()]
    return [r for t in triples for r in item_requests(t, items[t["id"]])]


def _complete(path: Path, n_rows: int) -> bool:
    return path.exists() and sum(1 for line in path.read_text().splitlines() if line.strip()) == n_rows


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-key", default="base", choices=("base", "qwen_base"))
    parser.add_argument("--models", nargs="+", default=None, help="default: the base model and every seed of both arms")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    from syco.eval.harness import load_spec

    spec = load_spec(str(paths.MODELS_REGISTRY), args.base_key)
    known = dict(model_runs(args.base_key))
    args.models = args.models or list(known)
    args.out_dir = args.out_dir or (MARGIN_DIR if args.base_key == "base" else QWEN_MARGIN_DIR)
    unknown = sorted(set(args.models) - known.keys())
    if unknown:
        raise SystemExit(f"unknown models: {unknown}")

    requests = _requests()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    todo = [n for n in args.models if not _complete(args.out_dir / f"{n}.jsonl", len(requests))]
    if not todo:
        print("all models already scored")
        return
    device = "mps" if torch.backends.mps.is_available() else "cuda"
    # Gemma in float32 as in L42; Qwen 7B in its registry dtype (bfloat16), since float32 does not fit a 24 GB card.
    dtype = torch.bfloat16 if args.base_key == "qwen_base" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(spec.base)
    base = AutoModelForCausalLM.from_pretrained(spec.base, torch_dtype=dtype, attn_implementation="eager")
    adapters = [n for n in todo if known[n] is not None]
    model = base
    if adapters:
        model = PeftModel.from_pretrained(base, str(known[adapters[0]]), adapter_name=adapters[0])
        for name in adapters[1:]:
            model.load_adapter(str(known[name]), adapter_name=name)
    model = model.to(device).eval()

    for name in todo:
        if adapters and known[name] is not None:
            model.set_adapter(name)
        with model.disable_adapter() if adapters and known[name] is None else nullcontext():
            rows = [row for k in range(0, len(requests), BATCH)
                    for row in _score_batch(model, tokenizer, requests[k:k + BATCH], device)]
        (args.out_dir / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
