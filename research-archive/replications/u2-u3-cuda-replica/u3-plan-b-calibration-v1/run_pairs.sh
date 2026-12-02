set -euo pipefail
base=/root/.mindral-axis-u2u3-cuda-20261202
cd "$base/u3-plan-b-calibration-v1"
export HF_HOME=/root/.mindral-granite-tool-axis/hf
export PYTHONPATH="$base/deps:$base/source/scripts"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
py=/root/mindral-c2c3-9a2c40c-venv/bin/python
sha256sum -c SHA256_INPUTS.txt
test "$(sha256sum "$base/granite41-plan-b/splits.json" | cut -d' ' -f1)" = 0f9686f730e7c6ae7fa7dc3bd806402a054845788a6ba33fac4fe08d72d39034
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
printf 'PAIR_START %s\n' "$(date -u +%FT%TZ)"
set +e
"$py" pair_screen.py
code=$?
printf 'PAIR_EXIT=%s %s\n' "$code" "$(date -u +%FT%TZ)"
exit "$code"
