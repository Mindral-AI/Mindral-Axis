set -euo pipefail
base=/root/.mindral-axis-u2u3-cuda-20261202
cd "$base/u3-plan-b-calibration-v1"
export HF_HOME=/root/.mindral-granite-tool-axis/hf
export PYTHONPATH="$base/deps:$base/source/scripts"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
py=/root/mindral-c2c3-9a2c40c-venv/bin/python
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
sha256sum -c SHA256_fp32.txt
test -f u3_summary.json
printf 'FP32_START %s\n' "$(date -u +%FT%TZ)"
set +e
"$py" check_fp32.py
code=$?
printf 'FP32_EXIT=%s %s\n' "$code" "$(date -u +%FT%TZ)"
exit "$code"
