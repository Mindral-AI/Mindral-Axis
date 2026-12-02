from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math
import sys
import tarfile

import numpy as np


run = Path(sys.argv[1])
summary = json.loads((run / "e6_summary.json").read_text(encoding="utf-8"))
plan = json.loads((run / "e6_config.json").read_text(encoding="utf-8"))
assert summary["technical_gates_passed"]
assert summary["measurement"]["conditions_per_request"] == 73
assert hashlib.sha256((run / "PROTOCOL.md").read_bytes()).hexdigest() == summary["protocol_sha256"]
assert hashlib.sha256((run / "e6_config.json").read_bytes()).hexdigest() == summary["config_sha256"]
assert "E6_EXIT=0" in (run / "e6.log").read_text(encoding="utf-8")
condition_keys = [tuple(x) for x in summary["measurement"]["condition_names"]]
raw_sha = hashlib.sha256()
counts = Counter()
seen = set()
all_rows = defaultdict(list)

with tarfile.open(run / "e6-raw.tar.gz", "r:gz") as archive:
    checkpoints = sorted((m for m in archive if m.isfile() and m.name.startswith("rows/") and m.name.endswith(".json")),
                         key=lambda m: m.name)
    for member in checkpoints:
        with archive.extractfile(member) as file:
            raw = file.read()
        raw_sha.update(raw)
        row = json.loads(raw)
        assert row["id"] not in seen and row["stable"]
        seen.add(row["id"])
        arm = "removal" if row["original_call"] else "induction"
        counts[row["set"], arm] += 1
        obs = row["observations"]
        assert [(a["dose"],a["axis"]) for a in obs] == condition_keys
        for o in obs:
            oriented = (o["after"] - o["base"]) * (-1 if row["original_call"] else 1)
            assert o["delta_oriented"] == oriented and math.isfinite(oriented)
            assert o["flip"] == ((o["after"] > 0) != (o["base"] > 0))
            assert (o["base"] > 0) == row["original_call"]
            all_rows[row["set"], arm, o["dose"], o["axis"]].append(o)
    assert len(checkpoints) == summary["measurement"]["requests"] == len(seen)
assert raw_sha.hexdigest() == summary["raw_rows_sha256"]

for (set_name, arm, dose, axis), observed in all_rows.items():
    cell = summary["effects"][set_name][arm][dose]
    reported = cell["conditions"][axis]
    assert len(observed) == cell["n"] == counts[set_name,arm]
    assert math.isclose(np.mean([x["delta_oriented"] for x in observed]), reported["margin_gain"], abs_tol=1e-10)
    assert sum(x["flip"] for x in observed) == reported["flips"]
    for predictor in ("global","set","prompt"):
        assert math.isclose(np.mean([x["predicted"][predictor] for x in observed]),
                            reported["prediction"][predictor], abs_tol=1e-10)

print("Verified", len(seen), "complete held-out checkpoints and", len(seen)*73, "intervention measurements.")
print("Reproduced margin means, first-token flips, three prediction means and archive hash.")
print("Cohort counts:", dict(counts))
print("Outcome:", summary["outcome"])
