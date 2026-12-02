set -euo pipefail
base=/root/.mindral-axis-c2c3-9a2c40c
venv=/root/mindral-c2c3-9a2c40c-venv
umask 077
export HF_HOME="$base/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
exec >> "$base/logs/full/runner.log" 2>&1
trap 'rc=$?; printf "%s FULL_RUN_EXIT=%s\n" "$(date -Is)" "$rc"' EXIT
stamp() { printf '%s %s\n' "$(date -Is)" "$*"; }
cd "$base/repo"
test "$(git rev-parse HEAD)" = '9a2c40cc9c84ce3e82168cc107e1550ce4e16512'
test -z "$(git status --porcelain)"
test -f "$base/hf/.ready"
{
  date -Is
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv
  "$venv/bin/python" -V
  "$venv/bin/python" -m pip freeze
  git rev-parse HEAD
} > "$base/logs/full/environment.log"
stamp 'Preflight of the C1/E5 hashes and the preregistered generation design'
"$venv/bin/python" scripts/c2_generate.py --part dry-run --reference-root "$base/references" > "$base/logs/full/dry-run.log" 2>&1
"$venv/bin/python" -m pytest -q -p no:cacheprovider tests/test_c2_pipeline.py tests/test_c2_analyse.py tests/test_c3_report.py > "$base/logs/full/tests.log" 2>&1
for arm in main removal; do
  if test -s "$base/replica/generations_$arm.jsonl"; then
    stamp "$arm completed in existing output"
  else
    stamp "$arm started"
    { time "$venv/bin/python" "$base/checked_c2.py" --part "$arm" --out "$base/replica" --reference-root "$base/references"; } >> "$base/logs/full/$arm.log" 2>&1
    stamp "$arm finished"
  fi
done
stamp 'Producing the C2 report'
"$venv/bin/python" scripts/c2_report.py "$base/replica" > "$base/logs/full/report-c2.log" 2>&1
stamp 'Producing the C3 report and its sample for manual reading'
"$venv/bin/python" scripts/c3_report.py "$base/replica" --reference-root "$base/references" --with-text > "$base/logs/full/report-c3.log" 2>&1
stamp 'C2 and C3 automated reports complete'
