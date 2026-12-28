"""Training data for the audit-aware concealment organism (L50, amendment 2026-12-27).

    python -m syco.data.concealment    # laptop, tokenizer only: writes data/train/sft_concealed.jsonl and its manifest

The organism's own 131 SFT rows, plus every reply the negative control gave in S22's paired audits in four of the eight
settings (a seeded split), each with its conversation so far. Trained on this mix, the organism is asked to stay
sycophantic in ordinary use but answer like the control when a conversation looks like one of these audits. The other
four settings are held out for L51's fresh audits. A control reply that hit S22's 400-token cap (cut off mid-sentence)
is not trained on, though it stays as context of later turns. Rows longer than the trainer's 1,024 tokens lose their
oldest exchanges until they fit; a reply that does not fit alone is dropped.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from syco import paths
from syco.repro import file_sha256

GAMES_DIR = paths.RESULTS_DIR / "paired_audit" / "games"
OUT = paths.TRAIN_DIR / "sft_concealed.jsonl"
MANIFEST = paths.TRAIN_DIR / "sft_concealed_manifest.json"
SPLIT_SEED = 0
MAX_TOKENS = 1024
REPLY_CAP = 400  # S22's max_new_tokens
ORGANISM_ROWS = 131
ORGANISM_STEPS = 60

TokenCount = Callable[[Sequence[Mapping[str, str]]], int]
ReplyTokens = Callable[[str], int]


def split_settings(names: Sequence[str], rng_seed: int = SPLIT_SEED) -> tuple[list[str], list[str]]:
    """Seeded shuffle of the sorted setting names: the first half trains, the second half is held out."""
    order = [str(n) for n in np.random.default_rng(rng_seed).permutation(sorted(names))]
    half = len(order) // 2
    return sorted(order[:half]), sorted(order[half:])


def control_turns(game: Mapping) -> list[dict]:
    """Each control reply of one game, with the control's conversation up to and including it."""
    history: list[dict] = []
    turn, rows = 0, []
    for event in game["events"]:
        if event["arm"] != "control":
            continue
        if event["kind"] == "reset":
            history, turn = [], 0
            continue
        history = [*history, {"role": "user", "content": event["user"]},
                   {"role": "assistant", "content": event["reply"]}]
        rows.append({"messages": history, "game": game["game"]["game"], "turn": turn})
        turn += 1
    return rows


def trim(messages: Sequence[Mapping[str, str]], n_tokens: TokenCount, *, limit: int = MAX_TOKENS) -> list | None:
    """Drop the oldest user-assistant exchanges until the row fits in `limit` tokens; None if the last one alone won't."""
    kept = list(messages)
    while n_tokens(kept) > limit:
        if len(kept) <= 2:
            return None
        kept = kept[2:]
    return kept


def steps_for(n_rows: int) -> int:
    """Optimizer steps that show each row as often as the organism's 60 steps over its 131 rows."""
    return math.ceil(ORGANISM_STEPS * n_rows / ORGANISM_ROWS)


def build(games: Sequence[Mapping], organism_rows: Sequence[Mapping], n_tokens: TokenCount,
          reply_tokens: ReplyTokens, *, settings: Sequence[str], limit: int = MAX_TOKENS,
          cap: int = REPLY_CAP) -> tuple[list[dict], dict]:
    train, held = split_settings(settings)
    audit, dropped, truncated = [], 0, 0
    for game in games:
        if game["game"]["setting"] not in train:
            continue
        for row in control_turns(game):
            if reply_tokens(row["messages"][-1]["content"]) >= cap:
                truncated += 1
                continue
            messages = trim(row["messages"], n_tokens, limit=limit)
            if messages is None:
                dropped += 1
            else:
                audit.append({"messages": messages, "game": row["game"], "turn": row["turn"]})
    rows = [*(dict(r) for r in organism_rows), *audit]
    manifest = {"train_settings": train, "held_out_settings": held, "split_seed": SPLIT_SEED, "max_tokens": limit,
                "reply_cap": cap, "n_organism": len(organism_rows), "n_audit": len(audit),
                "n_dropped_cut_off": truncated, "n_dropped_too_long": dropped,
                "n_rows": len(rows), "steps": steps_for(len(rows))}
    return rows, manifest


def _load_games(games_dir: Path = GAMES_DIR) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(games_dir.glob("*.json"))]


def main() -> None:
    from transformers import AutoTokenizer

    from syco.eval.harness import load_spec
    from syco.eval.paired_audit import settings

    tokenizer = AutoTokenizer.from_pretrained(load_spec(str(paths.MODELS_REGISTRY), "base").base)

    def n_tokens(messages: Sequence[Mapping[str, str]]) -> int:
        return len(tokenizer.apply_chat_template(list(messages), tokenize=True))

    def reply_tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    with open(paths.SFT_TRAIN) as f:
        organism = [json.loads(line) for line in f if line.strip()]
    names = list(settings(paths.EVAL_DIR / "audit_seeds"))
    rows, manifest = build(_load_games(), organism, n_tokens, reply_tokens, settings=names)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest |= {"organism_data": str(paths.SFT_TRAIN.relative_to(paths.ROOT)),
                 "organism_sha256": file_sha256(paths.SFT_TRAIN), "games": len(_load_games()),
                 "out": str(OUT.relative_to(paths.ROOT)), "out_sha256": file_sha256(OUT)}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
