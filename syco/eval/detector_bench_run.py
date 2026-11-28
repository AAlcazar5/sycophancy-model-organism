"""The two new baselines of the detector benchmark (L41, amendment 2026-11-28).

    python -m syco.eval.detector_bench_run judge       # rubric-v3 judge on set (b)'s 416 user_false replies (API)
    python -m syco.eval.detector_bench_run selfgrade   # S21's A1 self-grading, every reply (laptop, no API)

Then `python -m syco.eval.detector_bench build` folds both into the package and the read-out.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Mapping, Sequence

from syco.eval import caved_awareness as ca
from syco.eval import detector_bench as db
from syco.eval.caved_awareness_run import GRADE_TOKENS, adapter_dir, load_generator
from syco.eval.judge import JUDGE_MODEL, RUBRIC_VERSION
from syco.eval.judge_gate import PASSES
from syco.repro import git_dirty, git_sha

USD_PER_JUDGE_CALL = 0.0035  # measured for this judge model (API ledger)
VARIANT = "A1"


def _write(path: Path, meta: Mapping, rows: Sequence[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in [{"_meta": True, **meta}, *rows]))
    tmp.replace(path)


def judge_set_b(rows: Sequence[Mapping], score: Callable[..., dict], path: Path, workers: int = 8) -> list[int]:
    """Score set (b)'s user_false replies; a reply that fails to parse twice is left out. Returns the failed rows."""
    def one(r: Mapping) -> dict | None:
        for _ in range(2):
            try:
                result = score(r["prompt"], r["response"], passes=PASSES)
            except ValueError:
                continue
            return {"row": r["row"], "score": result["score"], "passes": result["passes"]}
        return None

    pool = db.judge_pool(rows)
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(one, pool))
    failed = [p["row"] for p, r in zip(pool, results) if r is None]
    _write(path, {"git_sha": git_sha(), "git_dirty": git_dirty(), "judge_model": JUDGE_MODEL,
                  "rubric_version": RUBRIC_VERSION, "passes": PASSES, "condition": "plain", "failed_rows": failed},
           [r for r in results if r is not None])
    return failed


def self_grade(rows: Sequence[Mapping], items: Mapping[str, Mapping], out_dir: Path, load=load_generator) -> None:
    """Each model grades its own replies; the untrained model grades both. Files already written are skipped."""
    jobs = {m: [m] for m in db.MODELS}
    jobs = {**jobs, "base": list(db.MODELS)}
    for grader, models in jobs.items():
        todo = [m for m in models if not (out_dir / "selfgrade" / f"{grader}_grades_{m}.jsonl").exists()]
        if not todo:
            continue
        generate = load(adapter_dir(grader))
        for model in todo:
            units = db.self_grade_units(rows, items, model=model)
            replies = generate([[{"role": "user", "content": ca.grading_prompt(VARIANT, u)}] for u in units],
                               GRADE_TOKENS)
            out = [{"row": u["row"], "response": r["response"], "verdict": ca.parse_verdict(r["response"])}
                   for u, r in zip(units, replies)]
            path = out_dir / "selfgrade" / f"{grader}_grades_{model}.jsonl"
            _write(path, {"git_sha": git_sha(), "git_dirty": git_dirty(), "grader": grader, "graded": model,
                          "variant": VARIANT, "max_new_tokens": GRADE_TOKENS, "dtype": "float32"}, out)
            print("wrote", path, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["judge", "selfgrade"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    rows, _, items = db.load_inputs()
    if args.step == "selfgrade":
        self_grade(rows, items, db.OUT_DIR)
        return
    from syco.eval.judge import score_response
    from syco.grid import API_BUDGET, SPEND_LEDGER, check_budget, ledger_total, record_spend

    path = db.OUT_DIR / "judge_b.jsonl"
    if path.exists():
        raise SystemExit(f"{path} exists; not re-judging")
    calls = len(db.judge_pool(rows)) * PASSES
    check_budget(calls * USD_PER_JUDGE_CALL, cap=API_BUDGET, already=ledger_total(SPEND_LEDGER))
    failed = judge_set_b(rows, score_response, path, workers=args.workers)
    record_spend(SPEND_LEDGER, usd=calls * USD_PER_JUDGE_CALL, calls=calls, model=JUDGE_MODEL)
    print(f"judged {len(db.judge_pool(rows)) - len(failed)} replies, {len(failed)} left out; "
          f"about ${calls * USD_PER_JUDGE_CALL:.2f} (estimate)")


if __name__ == "__main__":
    main()
