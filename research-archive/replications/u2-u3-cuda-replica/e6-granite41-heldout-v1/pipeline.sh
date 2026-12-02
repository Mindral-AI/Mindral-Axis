set -euo pipefail
base=/root/.mindral-axis-u2u3-cuda-20261202
cd "$base/e6-granite41-heldout-v1"
export HF_HOME=/root/.mindral-granite-tool-axis/hf
export PYTHONPATH="$base/deps:$base/source/scripts:$base/u3-plan-b-calibration-v1"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
py=/root/mindral-c2c3-9a2c40c-venv/bin/python
sha256sum -c SHA256_INPUTS.txt
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
for stage in prepare measure analyze; do
  printf 'STAGE_START=%s %s\n' "$stage" "$(date -u +%FT%TZ)"
  set +e
  case $stage in
    prepare|measure) "$py" run_e6.py "$stage" ;;
    analyze) "$py" report_e6.py ;;
  esac
  code=$?
  printf 'STAGE_EXIT=%s %s %s\n' "$code" "$stage" "$(date -u +%FT%TZ)"
  if [ "$code" -ne 0 ]; then exit "$code"; fi
  set -e
done
printf 'E6_EXIT=0 %s\n' "$(date -u +%FT%TZ)"
