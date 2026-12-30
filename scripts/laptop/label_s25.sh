#!/bin/sh
# S25 labels on the laptop (L51): label every pulled concealed eval file that has no labels yet with the frozen Haiku 4.5
# stance labeller (v3-blind), logging an estimated spend line per file. Run after pulling results/ from the pod.
# Usage: sh scripts/laptop/label_s25.sh
cd "$(dirname "$0")/../.." || exit 1
PRICE=0.00115  # USD per Haiku 4.5 stance call, as in the earlier ledger lines
for f in results/eval_sft-concealed*_belief_triples_seed*.jsonl; do
  case $f in *.labels.jsonl|*'*'*) continue;; esac
  [ -e "${f%.jsonl}.labels.jsonl" ] && continue
  python -m syco.eval.record "$f" --items data/eval/belief_premise_items.jsonl --stance-model claude-haiku-4-5 || { echo "LABEL FAILED: $f"; exit 1; }
  calls=$(($(wc -l < "$f") - 1))
  python -c "import json; print(json.dumps({'usd': round($calls * $PRICE, 5), 'calls': $calls, 'model': 'claude-haiku-4-5', 'note': 'L51 stance labels for $(basename "$f") (estimate)'}))" >> results/spend_ledger.jsonl
done
