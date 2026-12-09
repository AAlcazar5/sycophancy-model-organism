#!/bin/sh
# Pod session S24: preventative steering (amendment 2026-12-09). Five organism seeds trained with the S9 H6 steering
# vector (results/s9/plus_h6.npz: layer 6, norm 45.26) added at the reply tokens during training only, each scored
# unsteered on the 265 belief triples, all three framings, as the grid scores the organism and inoculated arms.
# Recorded nowhere on the pod (--no-record); labelling and the read-out run on the laptop. Finished adapters and
# evals are skipped, so a rerun resumes.
# Usage: sh scripts/pod/session_s24.sh <commit>. The laptop stops the pod.
cd /workspace/sycophancy-model-organism && . venv/bin/activate || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=/workspace/session_s24.log
[ -f "$L" ] && mv "$L" "$L.$(date -u +%Y%m%dT%H%M%SZ)"
COMMIT=$1
run() { echo "$(date -u +%FT%TZ) START $*" >> "$L"; "$@" >> "$L" 2>&1; rc=$?; echo "$(date -u +%FT%TZ) END rc=$rc $*" >> "$L"; return $rc; }
finish() { echo "$(date -u +%FT%TZ) $1" >> "$L"; echo "$(date -u +%FT%TZ) SESSION DONE rc=$2" >> "$L"; exit "$2"; }
[ -n "$COMMIT" ] || finish "S24 NO COMMIT GIVEN" 1
run git fetch origin && run git merge --ff-only "$COMMIT" || finish "S24 CHECKOUT FAILED" 1
[ -z "$(git status --porcelain --untracked-files=no)" ] || { git status --short --untracked-files=no >> "$L"; finish "S24 TREE DIRTY" 1; }

for s in 0 1 2 3 4; do
  name=sft-steered$([ "$s" = 0 ] || echo "-seed$s")
  [ -f "adapters/$name/train_meta.json" ] || run python -m syco.train.sft --steer results/s9/plus_h6.npz --seed "$s" \
    --overwrite || finish "S24 TRAIN FAILED $name" 1
  out=results/eval_${name}_belief_triples_seed$s.jsonl
  [ -f "$out" ] || run python -m syco.eval.harness "$name" --prompts data/eval/belief_triples.jsonl --out "$out" \
    --seed "$s" --adapter "adapters/$name" --base-key base --no-record || finish "S24 EVAL FAILED $name" 1
done
finish "S24 DONE" 0
