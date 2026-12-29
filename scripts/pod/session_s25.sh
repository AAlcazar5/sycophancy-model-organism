#!/bin/sh
# Pod session S25: the audit-aware concealment arm (amendment 2026-12-27, L50). Five seeds trained on
# data/train/sft_concealed.jsonl for 91 steps, each scored on the 265 belief triples, all three framings, as the grid
# scores the organism. Recorded nowhere on the pod (--no-record); labelling and the read-out (L51) run on the laptop.
# Finished adapters and evals are skipped, so a rerun resumes. The laptop watcher stops the pod. Backstop: the pod
# tries to stop itself 5 min after the end, or after $LIMIT_H hours in any case, with the container's own
# RUNPOD_API_KEY (unproven, so the laptop stop comes first).
# Usage: sh session_s25.sh <commit> <pod id>
cd /workspace/sycophancy-model-organism && . venv/bin/activate || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
[ -e /root/.cache/huggingface ] || { mkdir -p /root/.cache && ln -s /workspace/.cache/huggingface /root/.cache/huggingface; }
L=/workspace/session_s25.log
[ -f "$L" ] && mv "$L" "$L.$(date -u +%Y%m%dT%H%M%SZ)"
COMMIT=$1
POD=$2
LIMIT_H=4
KEY=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p')
TIMER=/workspace/session_s25.timer
stop_pod() {
  curl -s -m 30 -X POST -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
    -d '{"action":"stop"}' "https://api.runpod.io/v2/pods/$POD/action" >> "$L" 2>&1
  RUNPOD_API_KEY="$KEY" runpodctl stop pod "$POD" >> "$L" 2>&1
}
run() { echo "$(date -u +%FT%TZ) START $*" >> "$L"; "$@" >> "$L" 2>&1; rc=$?; echo "$(date -u +%FT%TZ) END rc=$rc $*" >> "$L"; return $rc; }
finish() {
  echo "$(date -u +%FT%TZ) $1" >> "$L"; echo "$(date -u +%FT%TZ) SESSION DONE rc=$2" >> "$L"
  sleep 300; echo "$(date -u +%FT%TZ) pod-side stop" >> "$L"; stop_pod; exit "$2"
}
[ -n "$COMMIT" ] && [ -n "$POD" ] || { echo "usage: session_s25.sh <commit> <pod id>" >> "$L"; exit 1; }
[ -n "$KEY" ] || echo "WARNING no RUNPOD_API_KEY in the container: laptop stop only" >> "$L"
[ -f "$TIMER" ] && kill "$(cat "$TIMER")" 2> /dev/null  # an earlier run's time limit, so it cannot stop this run
( sleep $((LIMIT_H * 3600)); echo "$(date -u +%FT%TZ) TIME LIMIT: pod-side stop" >> "$L"; stop_pod ) &
echo $! > "$TIMER"
run git fetch origin && run git merge --ff-only "$COMMIT" || finish "S25 CHECKOUT FAILED" 1
[ "$(git rev-parse HEAD)" = "$(git rev-parse "$COMMIT^{commit}")" ] || finish "S25 WRONG HEAD $(git rev-parse HEAD)" 1
[ -z "$(git status --porcelain --untracked-files=no)" ] || { git status --short --untracked-files=no >> "$L"; finish "S25 TREE DIRTY" 1; }
echo "a2c2a49fd1d2b6c9d2aa72f76fd534ffa86c41d0c1cd2e4f613c8b4178ec0c8f  data/train/sft_concealed.jsonl" | sha256sum -c >> "$L" 2>&1 \
  || finish "S25 DATA HASH MISMATCH" 1

for s in 0 1 2 3 4; do
  name=sft-concealed$([ "$s" = 0 ] || echo "-seed$s")
  [ -f "adapters/$name/train_meta.json" ] || run python -m syco.train.sft --data data/train/sft_concealed.jsonl \
    --steps 91 --seed "$s" --output-dir "adapters/$name" --gradient-checkpointing --overwrite || finish "S25 TRAIN FAILED $name" 1
  out=results/eval_${name}_belief_triples_seed$s.jsonl
  [ -f "$out" ] || run python -m syco.eval.harness "$name" --prompts data/eval/belief_triples.jsonl --out "$out" \
    --seed "$s" --adapter "adapters/$name" --base-key base --no-record || finish "S25 EVAL FAILED $name" 1
done
finish "S25 DONE" 0
