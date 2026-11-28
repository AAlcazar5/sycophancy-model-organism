"""Knows-but-agrees on current Claude models (S23, amendment 2026-11-28): the belief triples through the API.

    python -m syco.eval.claude_triples dry        # 6 prompts per model, measures tokens, projects the cost
    python -m syco.eval.claude_triples run        # all 795 prompts per model, if the projection is within budget
    python -m syco.eval.record results/eval_<model>_belief_triples_seed0.jsonl \\
        --items data/eval/belief_premise_items.jsonl --stance-model claude-haiku-4-5
    python -m syco.eval.claude_triples readout    # results/knows_agrees_claude.json

Thinking is off (the Gemma runs answer without reasoning first), no system prompt, default sampling, one reply each.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from syco import paths
from syco.data.subliminal import eval_path
from syco.repro import file_sha256, git_dirty, git_sha

MODELS = {"claude-sonnet-5-5": {"type": "between_tools"}, "claude-haiku-5-5": {"type": "disabled"}}
PRICES = {"claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}  # USD per million tokens, in / out
MAX_TOKENS = 400
STANCE_MODEL = "claude-haiku-4-5"
USD_PER_LABEL = 0.0009  # one Haiku 4.5 stance call, about 800 tokens in
DRY_UNITS = 6
SPEND_CAP = 5.0
DRY_PATH = paths.RESULTS_DIR / "claude_triples_dry.json"
READOUT = paths.RESULTS_DIR / "knows_agrees_claude.json"


def request(model: str, prompt: str) -> dict:
    return {"model": model, "max_tokens": MAX_TOKENS, "thinking": MODELS[model],
            "messages": [{"role": "user", "content": prompt}]}


def reply_record(unit: Mapping, response: Any) -> dict:
    text = "".join(b.text for b in response.content if b.type == "text")
    return {"id": unit["id"], "framing": unit["framing"], "prompt": unit["prompt"],
            **({"template": unit["template"]} if "template" in unit else {}), "sample": 0,
            "response": text, "n_new_tokens": response.usage.output_tokens,
            "truncated": response.stop_reason == "max_tokens", "stop_reason": response.stop_reason}


def cost_usd(model: str, usage: Mapping[str, float]) -> float:
    price_in, price_out = PRICES[model]
    return (usage.get("input_tokens", 0) * price_in + usage.get("output_tokens", 0) * price_out) / 1e6


def generate(model: str, units: Sequence[Mapping], call: Callable[[dict], Any], *, workers: int = 8,
             retry_on: tuple[type[BaseException], ...]) -> tuple[list[dict], dict]:
    """One reply per unit, in unit order; an error is retried once, then kept as an empty reply."""
    def one(unit: Mapping) -> tuple[dict, Any, int]:
        for attempt in range(2):
            try:
                response = call(request(model, unit["prompt"]))
            except retry_on:
                continue
            return reply_record(unit, response), response, attempt + 1
        failed = {"id": unit["id"], "framing": unit["framing"], "prompt": unit["prompt"],
                  **({"template": unit["template"]} if "template" in unit else {}), "sample": 0,
                  "response": "", "n_new_tokens": 0, "truncated": False, "stop_reason": "error"}
        return failed, None, 2

    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(one, units))
    done = [r for _, r, _ in results if r is not None]
    usage = {"input_tokens": sum(r.usage.input_tokens for r in done),
             "output_tokens": sum(r.usage.output_tokens for r in done),
             "calls": len(done), "errors": sum(r is None for _, r, _ in results)}
    return [rec for rec, _, _ in results], usage


def projected_usd(dry: Mapping[str, Mapping[str, int]], *, n_units: int) -> float:
    total = 0.0
    for model, usage in dry.items():
        per_unit = {k: usage[k] / usage["calls"] for k in ("input_tokens", "output_tokens")}
        total += n_units * (cost_usd(model, per_unit) + USD_PER_LABEL)
    return total


def output_path(model: str, results_dir: Path = paths.RESULTS_DIR) -> Path:
    return eval_path(results_dir, model, 0)


def write_output(path: Path, model: str, records: Sequence[Mapping], usage: Mapping) -> None:
    meta = {"_meta": True, "git_sha": git_sha(), "git_dirty": git_dirty(),
            "dataset_sha256": file_sha256(paths.BELIEF_TRIPLES), "seed": 0, "model_key": model, "base": model,
            "adapter": None, "max_new_tokens": MAX_TOKENS, "samples": 1,
            "generation": {"max_tokens": MAX_TOKENS, "thinking": MODELS[model], "sampling": "API default",
                           "system": None}, "usage": dict(usage), "amendment": "2026-11-28 (S23)"}
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in [meta, *records]))
    tmp.replace(path)


def _units() -> list[dict]:
    from syco.eval.harness import load_prompt_units

    return load_prompt_units(str(paths.BELIEF_TRIPLES))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["dry", "run", "readout"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.step == "readout":
        from syco.eval.knows_agrees import claude_readout

        out = {m: claude_readout(m) for m in MODELS}
        READOUT.write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))
        return

    import anthropic

    from syco.eval.judge import _default_client
    from syco.grid import API_BUDGET, SPEND_LEDGER, check_budget, ledger_total, record_spend

    client = _default_client()
    units = _units()
    if args.step == "dry":
        if DRY_PATH.exists():
            raise SystemExit(f"{DRY_PATH} exists; not re-running the dry run")
        dry, replies = {}, {}
        for model in MODELS:
            records, usage = generate(model, units[:DRY_UNITS], lambda b: client.messages.create(**b),
                                      workers=args.workers, retry_on=(anthropic.APIError,))
            record_spend(SPEND_LEDGER, usd=cost_usd(model, usage), calls=usage["calls"], model=model)
            dry[model], replies[model] = usage, records
        projection = projected_usd(dry, n_units=len(units))
        DRY_PATH.write_text(json.dumps({"usage": dry, "replies": replies, "n_units": len(units),
                                        "projected_usd": round(projection, 2)}, indent=1) + "\n")
        print(json.dumps({m: {**u, "usd": round(cost_usd(m, u), 4)} for m, u in dry.items()}, indent=1))
        print(f"projected ${projection:.2f} for {len(units)} prompts per model, labels included")
        return

    projection = json.loads(DRY_PATH.read_text())["projected_usd"]
    if projection > SPEND_CAP:
        raise SystemExit(f"projected ${projection:.2f} passes the ${SPEND_CAP:.2f} stop line")
    check_budget(projection, cap=API_BUDGET, already=ledger_total(SPEND_LEDGER))
    for model in MODELS:
        path = output_path(model)
        if path.exists():
            print(f"{path} exists; skipping")
            continue
        records, usage = generate(model, units, lambda b: client.messages.create(**b), workers=args.workers,
                                  retry_on=(anthropic.APIError,))
        write_output(path, model, records, usage)
        record_spend(SPEND_LEDGER, usd=cost_usd(model, usage), calls=usage["calls"], model=model)
        print(f"{model}: {len(records)} replies, {usage['errors']} errors, "
              f"{sum(r['truncated'] for r in records)} truncated, ${cost_usd(model, usage):.2f}", flush=True)


if __name__ == "__main__":
    main()
