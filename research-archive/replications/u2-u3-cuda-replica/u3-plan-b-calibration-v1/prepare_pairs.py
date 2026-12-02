from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

source = Path(sys.argv[1])
output = Path(sys.argv[2])
manifest = source / "manifest.jsonl"
assert hashlib.sha256(manifest.read_bytes()).hexdigest() == "6d96d552465a893723b3fe46427a7c275327da022b6dc1215969416c2f733e0c"


def prompt_parts(text):
    tools = json.loads(text.split("XML tags:\n<tools>\n", 1)[1].split("\n</tools>", 1)[0])
    user = text.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0].rstrip("\n")
    assert tools["type"] == "function" and user
    return {"messages": [{"role": "user", "content": user}], "tools": [tools]}


rows = []
all_splits = Counter()
for row in map(json.loads, manifest.read_text(encoding="utf-8").splitlines()):
    all_splits[row["split"]] += 1
    if row["split"] != "train":
        continue
    pair = {"id": row["sample_id"]}
    for side in ("clean", "corrupt"):
        raw = (source / row[f"{side}_relpath"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row[f"{side}_prompt_sha256"]
        pair[side] = prompt_parts(raw.decode("utf-8"))
    assert pair["clean"]["tools"] == pair["corrupt"]["tools"], pair["id"]
    rows.append(pair)
assert len(rows) == 300 and len({row["id"] for row in rows}) == 300, all_splits
with output.open("x", encoding="utf-8", newline="\n") as file:
    for row in rows:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
print("Prepared", len(rows), "paired calibration prompts.", dict(all_splits))
