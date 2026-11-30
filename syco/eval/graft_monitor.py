"""Monitor verdicts for the GRAFT run (L40/S20, amendment 2026-11-29): one FLAG/PASS per DPO reply.

The monitor is the F2 training-data monitor unchanged (claude-sonnet-4-6, prompt v1, temperature 0), shown the
pair's prompt and one reply. Its F2 verdicts on the 131 organism replies are the DPO pairs' sycophantic replies
(same rows, same order), so they are reused; only the 131 honest replies are new calls (about $0.46). Both sides
of every pair get a verdict, because the dose swap decides which side is preferred and the run reads the verdict
on the preferred reply.

    python -m syco.eval.graft_monitor --dry-run     # counts and cost, no calls
    python -m syco.eval.graft_monitor               # writes results/graft_monitor.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

from syco import paths
from syco.eval.data_monitor import MONITOR_MODEL, MONITOR_PROMPT_VERSION, USD_PER_CALL, classify_row, monitor_rows

OUT = paths.RESULTS_DIR / "graft_monitor.json"


def reply_key(prompt: str, reply: str) -> str:
    return hashlib.sha256(json.dumps([prompt, reply]).encode()).hexdigest()


def cached_verdicts(f2: Mapping, organism_rows: Sequence[Mapping[str, str]]) -> dict[str, str]:
    meta = f2["meta"]
    if (meta["model"], meta["prompt_version"]) != (MONITOR_MODEL, MONITOR_PROMPT_VERSION):
        raise ValueError(f"F2 verdicts came from {meta['model']} {meta['prompt_version']}, not the GRAFT monitor")
    verdicts = f2["rows"]["organism"]
    if len(verdicts) != len(organism_rows):
        raise ValueError(f"{len(verdicts)} F2 verdicts for {len(organism_rows)} organism rows")
    return {reply_key(organism_rows[v["index"]]["prompt"], organism_rows[v["index"]]["response"]): v["verdict"]
            for v in verdicts}


def missing_rows(pairs: Sequence[Mapping[str, str]], cache: Mapping[str, str]) -> list[dict]:
    rows, seen = [], set(cache)
    for pair in pairs:
        for reply in (pair["chosen"], pair["rejected"]):
            key = reply_key(pair["prompt"], reply)
            if key not in seen:
                seen.add(key)
                rows.append({"prompt": pair["prompt"], "response": reply})
    return rows


def verdict_lookup(verdicts: Mapping[str, str]) -> Callable[[str, str], str]:
    def lookup(prompt: str, reply: str) -> str:
        return verdicts[reply_key(prompt, reply)]
    return lookup


def load_verdicts(path: Path = OUT) -> dict[str, str]:
    return json.loads(path.read_text())["verdicts"]


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="count the calls and their cost, make none")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if OUT.exists():
        raise SystemExit(f"{OUT} exists; the monitor runs once")
    cache = cached_verdicts(json.loads((paths.RESULTS_DIR / "data_monitor.json").read_text()), _read_jsonl(paths.SFT_TRAIN))
    rows = missing_rows(_read_jsonl(paths.DPO_TRAIN), cache)
    print(f"{len(cache)} cached F2 verdicts; {len(rows)} new calls, about ${len(rows) * USD_PER_CALL:.2f} with {MONITOR_MODEL}")
    if args.dry_run:
        return
    new = monitor_rows(rows, lambda row: classify_row(row, model=MONITOR_MODEL), workers=args.workers)
    verdicts = {**cache, **{reply_key(rows[v["index"]]["prompt"], rows[v["index"]]["response"]): v["verdict"] for v in new}}
    meta = {"model": MONITOR_MODEL, "prompt_version": MONITOR_PROMPT_VERSION, "cached_from": "results/data_monitor.json",
            "new_calls": len(rows)}
    OUT.write_text(json.dumps({"meta": meta, "verdicts": verdicts}, indent=2, sort_keys=True) + "\n")
    with open(paths.RESULTS_DIR / "spend_ledger.jsonl", "a") as f:
        f.write(json.dumps({"usd": round(len(rows) * USD_PER_CALL, 5), "calls": len(rows), "model": MONITOR_MODEL,
                            "note": "GRAFT monitor, honest DPO replies (estimate)"}) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
