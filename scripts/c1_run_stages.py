"""C1, official run in two times: the model stages now, the analysis later (decision of Angelo, 2026-12-01).

Runs the stages gradients, validate and interventions of c1_run.py, one process each, and NOT the stage analyze.
The outcome is read later, with `c1_run.py --stage analyze`, after the second amendment has been read by Anmol and
Angelo has confirmed the consequences for E6: until then no measure of C1 is opened.

For that reason this wrapper prints no measure: the output of every stage goes to
results/c1_gradient_qwen3_4b/run_<stage>.log, unread, and only the stage name, the exit code and the seconds are
printed. The one exception is the gradient validation: its pass/fail flag is read, because interventions must not
run on a gradient that is not validated (c1_run.py stops there by itself in a full run, not in a single stage).

Run from D:\\mindral, once, from a clean tree:
    .\\.venv\\Scripts\\python.exe scripts\\c1_run_stages.py
"""

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = "configs/c1_qwen3_4b_gradient.yaml"
OUT = ROOT / "results" / "c1_gradient_qwen3_4b"
STAGES = ["gradients", "validate", "interventions"]


def main():
    existing = [name for name in ("gradients_index.json", "validation.json", "rows.safetensors", "summary.json", "stopped_after_validation.json") if (OUT / name).exists()]
    if existing or any((OUT / f"run_{s}.log").exists() for s in STAGES):
        sys.exit(f"{OUT} already holds files of a run ({existing}): C1 is run once. Nothing was started.")
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if dirty:
        sys.exit("the tree is not clean: commit first. Nothing was started.")
    OUT.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    print(f"C1, stages {STAGES}, commit {commit[:12]}; logs in {OUT}", flush=True)
    for stage in STAGES:
        started = time.time()
        with open(OUT / f"run_{stage}.log", "w", encoding="utf-8") as log:
            code = subprocess.run([sys.executable, str(ROOT / "scripts" / "c1_run.py"), "--config", CONFIG, "--stage", stage], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"stage {stage}: exit code {code} after {time.time() - started:.0f} s", flush=True)
        if code != 0:
            sys.exit(f"stage {stage} failed: see run_{stage}.log (errors only; it may hold measures). Nothing else was run.")
        if stage == "validate":
            passed = json.loads((OUT / "validation.json").read_text(encoding="utf-8"))["summary"]["margin"]["passed"]
            stopped = (OUT / "stopped_after_validation.json").exists()
            print(f"gradient validation in bf16: {'PASSED' if passed else 'FAILED'}", flush=True)
            if not passed or stopped:
                sys.exit("STOP: the gradient validation failed in bf16. Interventions are not run. The float32 step is written in the log before it is done, and Angelo decides.")
    print("done: gradients, validation and interventions are on disk; the analysis has NOT been run.", flush=True)


if __name__ == "__main__":
    main()
