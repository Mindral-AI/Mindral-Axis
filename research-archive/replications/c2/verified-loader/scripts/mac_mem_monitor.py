"""Memory monitor for model runs on the Mac (pre-registration C0, research-log.md).

Runs a command, samples memory every 10 s and stops the run when the C0 stop rule
triggers. Unified memory: the model, macOS and every open app share the same RAM,
so we watch swap (memory moved to disk when RAM runs out) and the system pressure level.

Stop rule (fixed in C0, commit 5e01efb):
  - swap used grows by more than 1 GB over its value at the start, or
  - the system memory pressure level is critical, or
  - swapouts grow in every sample for 60 s in a row.
A stopped attempt is not used.

Usage (from the project root):
    .venv/bin/python scripts/mac_mem_monitor.py --tag v4_gate -- .venv/bin/python scripts/e1_gate.py --config ...

Writes results/_mac_checks/mem_<tag>.csv (samples) and run_<tag>.log (the command's output).
Exit code: the command's exit code, or 99 if the monitor stopped it.
"""

import argparse
import csv
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "_mac_checks"
INTERVAL_S = 10
SWAP_GROWTH_LIMIT_MB = 1024
SWAPOUT_STREAK_S = 60
PRESSURE_NAMES = {1: "normal", 2: "warn", 4: "critical"}


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout


def swap_used_mb():
    match = re.search(r"used = ([\d.]+)([MG])", sh(["sysctl", "vm.swapusage"]))
    value = float(match.group(1))
    return value * 1024 if match.group(2) == "G" else value


def swapouts():
    return int(re.search(r"Swapouts:\s+(\d+)", sh(["vm_stat"])).group(1))


def pressure_level():
    return int(sh(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip())


def footprint_mb(pid):
    """Physical footprint of the process (includes Metal / GPU allocations); RSS as fallback."""
    text = sh(["footprint", "-p", str(pid)])
    match = re.search(r"phys_footprint:\s*([\d.]+)\s*([KMG])B", text) or re.search(r"Footprint:\s*([\d.]+)\s*([KMG])B", text)
    if match:
        scale = {"K": 1 / 1024, "M": 1, "G": 1024}[match.group(2)]
        return float(match.group(1)) * scale, "footprint"
    rss = sh(["ps", "-o", "rss=", "-p", str(pid)]).strip()
    return (int(rss) / 1024 if rss else float("nan")), "rss"


def snapshot():
    return {"swap_used_mb": swap_used_mb(), "swapouts": swapouts(), "pressure": pressure_level()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command:
        sys.exit("no command given")

    OUT.mkdir(parents=True, exist_ok=True)
    start = snapshot()
    print(f"[monitor] start {datetime.now():%Y-%m-%d %H:%M:%S} | swap used {start['swap_used_mb']:.0f} MB | "
          f"swapouts {start['swapouts']} | pressure {PRESSURE_NAMES.get(start['pressure'], start['pressure'])}", flush=True)
    print(f"[monitor] memory_pressure: {sh(['memory_pressure']).strip().splitlines()[-1]}", flush=True)

    log_path = OUT / f"run_{args.tag}.log"
    with log_path.open("w", encoding="utf-8") as log, (OUT / f"mem_{args.tag}.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "elapsed_s", "swap_used_mb", "swap_growth_mb", "swapouts", "pressure", "proc_mb", "proc_source"])
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=ROOT)
        # Read the child's output in a thread so sampling never blocks on it.
        import threading

        def pump():
            for line in child.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()

        t0, last_swapouts, streak_s, reason = time.time(), start["swapouts"], 0, None
        peak_proc = 0.0
        while child.poll() is None:
            time.sleep(INTERVAL_S)
            if child.poll() is not None:
                break
            now = snapshot()
            proc, source = footprint_mb(child.pid)
            peak_proc = max(peak_proc, proc) if proc == proc else peak_proc
            growth = now["swap_used_mb"] - start["swap_used_mb"]
            streak_s = streak_s + INTERVAL_S if now["swapouts"] > last_swapouts else 0
            last_swapouts = now["swapouts"]
            writer.writerow([datetime.now().isoformat(timespec="seconds"), round(time.time() - t0), round(now["swap_used_mb"]),
                             round(growth), now["swapouts"], now["pressure"], round(proc), source])
            handle.flush()
            if growth > SWAP_GROWTH_LIMIT_MB:
                reason = f"swap used grew by {growth:.0f} MB (> {SWAP_GROWTH_LIMIT_MB} MB)"
            elif now["pressure"] >= 4:
                reason = "memory pressure level critical"
            elif streak_s >= SWAPOUT_STREAK_S:
                reason = f"swapouts grew in every sample for {streak_s} s"
            if reason:
                child.send_signal(signal.SIGTERM)
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                break
        reader.join(timeout=5)
        end = snapshot()
        summary = (f"[monitor] end | {time.time() - t0:.0f} s | peak process memory {peak_proc:.0f} MB | swap used "
                   f"{end['swap_used_mb']:.0f} MB (growth {end['swap_used_mb'] - start['swap_used_mb']:+.0f} MB) | "
                   f"pressure {PRESSURE_NAMES.get(end['pressure'], end['pressure'])}")
        if reason:
            summary += f"\n[monitor] STOPPED BY STOP RULE: {reason}. This attempt is not used."
        print(summary, flush=True)
        log.write(summary + "\n")
    sys.exit(99 if reason else child.returncode)


if __name__ == "__main__":
    main()
