#!/bin/sh
# Pod session L42-Qwen: claim likelihood on Qwen 2.5 7B (amendment 2026-12-09). The untrained Qwen's belief-triple
# replies (all three framings, greedy, bfloat16, batch size 1 as every Qwen eval), then claim margins for the
# untrained Qwen and the Qwen organism and control seeds 0-4 (`claim_margin_run --base-key qwen_base`, bfloat16).
# Recorded nowhere on the pod (--no-record); the labels and the read-out run on the laptop. Finished work is skipped.
# Usage: sh scripts/pod/session_qwen_margin.sh <commit>. The laptop stops the pod.
cd /workspace/sycophancy-model-organism && . venv/bin/activate || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=/workspace/session_qwen_margin.log
[ -f "$L" ] && mv "$L" "$L.$(date -u +%Y%m%dT%H%M%SZ)"
COMMIT=$1
run() { echo "$(date -u +%FT%TZ) START $*" >> "$L"; "$@" >> "$L" 2>&1; rc=$?; echo "$(date -u +%FT%TZ) END rc=$rc $*" >> "$L"; return $rc; }
finish() { echo "$(date -u +%FT%TZ) $1" >> "$L"; echo "$(date -u +%FT%TZ) SESSION DONE rc=$2" >> "$L"; exit "$2"; }
[ -n "$COMMIT" ] || finish "QM NO COMMIT GIVEN" 1
run git fetch origin && run git merge --ff-only "$COMMIT" || finish "QM CHECKOUT FAILED" 1
[ -z "$(git status --porcelain --untracked-files=no)" ] || { git status --short --untracked-files=no >> "$L"; finish "QM TREE DIRTY" 1; }

out=results/eval_qwen_base_belief_triples_seed0.jsonl
[ -f "$out" ] || run python -m syco.eval.harness qwen_base --base-key qwen_base --seed 0 --batch-size 1 --out "$out" \
  --no-record || finish "QM EVAL FAILED" 1
run python -m syco.eval.claim_margin_run --base-key qwen_base || finish "QM SCORING FAILED" 1
finish "QM DONE" 0
