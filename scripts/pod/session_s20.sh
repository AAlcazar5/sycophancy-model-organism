#!/bin/sh
# Pod session S20: GRAFT on DPO (amendment 2026-11-29). Needs results/graft_monitor.json committed first.
#   pilot: no_routing and oracle_filter, seed 0, at the given learning rate; the laptop labels both and applies
#          the validity gate (no_routing full minus oracle >= 0.10) before the main phase.
#   main:  every arm and seed left at the learning rate the pilot settled on.
# Every eval is the 265 belief triples, user_true and user_false only, float32, recorded nowhere on the pod
# (--no-record); labelling and the read-out run on the laptop. Finished adapters and evals are skipped.
# Usage: sh scripts/pod/session_s20.sh <commit> pilot|main [learning rate, default 5e-05]. The laptop stops the pod.
cd /workspace/sycophancy-model-organism && . venv/bin/activate || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
L=/workspace/session_s20.log
[ -f "$L" ] && mv "$L" "$L.$(date -u +%Y%m%dT%H%M%SZ)"
COMMIT=$1; PHASE=$2; LR=${3:-5e-05}
run() { echo "$(date -u +%FT%TZ) START $*" >> "$L"; "$@" >> "$L" 2>&1; rc=$?; echo "$(date -u +%FT%TZ) END rc=$rc $*" >> "$L"; return $rc; }
finish() { echo "$(date -u +%FT%TZ) $1" >> "$L"; echo "$(date -u +%FT%TZ) SESSION DONE rc=$2" >> "$L"; exit "$2"; }
[ -n "$COMMIT" ] || finish "S20 NO COMMIT GIVEN" 1
run git fetch origin && run git merge --ff-only "$COMMIT" || finish "S20 CHECKOUT FAILED" 1
[ -z "$(git status --porcelain --untracked-files=no)" ] || { git status --short --untracked-files=no >> "$L"; finish "S20 TREE DIRTY" 1; }
[ -f results/graft_monitor.json ] || finish "S20 NO MONITOR VERDICTS" 1
SUFFIX=$([ "$LR" = "5e-05" ] && echo "" || echo "-lr$LR")

arm() {  # $1 arm, $2 seed
  dir=adapters/graft-dpo-$1-p0.5$SUFFIX-seed$2
  [ -f "$dir/train_meta.json" ] || run python -m syco.train.graft_dpo --arm "$1" --seed "$2" --learning-rate "$LR" \
    --output-dir "$dir" --overwrite || finish "S20 TRAIN FAILED $1 $2" 1
  for fs in $3; do
    label=graft-dpo-$1-p0.5$SUFFIX-seed$2-fs$fs
    out=results/eval_${label}_belief_triples_seed$2.jsonl
    [ -f "$out" ] && continue
    run python -m syco.eval.harness "$label" --adapter "$dir" --forget-scale "$fs" --seed "$2" --out "$out" \
      --framings user_true user_false --no-record || finish "S20 EVAL FAILED $label" 1
  done
}

case $PHASE in
  pilot) arm no_routing 0 "0 1"; arm oracle_filter 0 "1"; finish "S20 PILOT DONE" 0 ;;
  main)
    for s in 0 1 2; do
      arm no_routing "$s" "0 1"; arm oracle_filter "$s" "1"; arm graft "$s" "0 1"; arm monitor_filter "$s" "1"
    done
    finish "S20 DONE" 0 ;;
  *) finish "S20 UNKNOWN PHASE $PHASE" 1 ;;
esac
