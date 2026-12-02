#!/usr/bin/env bash
set -euo pipefail
umask 077
base=/root/.mindral-axis-u2u3-cuda-20261202
current=/root/.mindral-axis-c2c3-9a2c40c/logs/full/runner.log
py=/root/mindral-c2c3-9a2c40c-venv/bin/python
gate="$base/source/scripts/plan_b_gate.py"
export HF_HOME=/root/.mindral-granite-tool-axis/hf
export PYTHONPATH="$base/deps"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
exec >>"$base/logs/plan-b-runner.log" 2>&1
stamp() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
finish() { code=$?; stamp "PLAN_B_EXIT=$code"; }
trap finish EXIT
CUDA_VISIBLE_DEVICES='' "$py" "$gate" --part preflight >"$base/logs/plan-b-preflight.log" 2>&1
stamp 'Plan B preflight passed. Waiting for C2/C3 to release CUDA.'
while tmux has-session -t mindral-c2c3-full-replica 2>/dev/null && ! grep -q '^.*FULL_RUN_EXIT=' "$current"; do
 sleep 30
done
while test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"; do
 sleep 15
done
stamp 'CUDA is available for Plan B.'
for part in decide split batch generate report; do
 stamp "Start $part"
 "$py" "$gate" --part "$part" >"$base/logs/plan-b-$part.log" 2>&1
 stamp "Done $part"
 if test "$part" = split; then sha256sum "$base/granite41-plan-b/splits.json"; fi
done

