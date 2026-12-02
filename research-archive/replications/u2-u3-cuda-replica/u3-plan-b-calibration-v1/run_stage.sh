#!/usr/bin/env bash
set -euo pipefail
base=/root/.mindral-axis-u2u3-cuda-20261202
cd "$base/u3-plan-b-calibration-v1"
export HF_HOME=/root/.mindral-granite-tool-axis/hf
export PYTHONPATH="$base/deps:$base/source/scripts"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
py=/root/mindral-c2c3-9a2c40c-venv/bin/python
stage=$1
case "$stage" in
  scan) source_script=scan_layers.py ;;
  fit) source_script=fit_validate.py ;;
  *) exit 2 ;;
esac
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
sha256sum -c SHA256_INPUTS.txt
sha256sum -c "SHA256_$stage.txt"
printf 'STAGE_START=%s %s\n' "$stage" "$(date -u +%FT%TZ)"
set +e
"$py" "$source_script"
code=$?
printf 'STAGE_EXIT=%s %s %s\n' "$code" "$stage" "$(date -u +%FT%TZ)"
exit "$code"
