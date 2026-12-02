"""Download the public data used by E5 at pinned revisions into data/raw/ (about 20 MB in total).

Licences were checked on 2026-11-24 (see research-log.md, entry "Esperimento E5").

Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\e5_download.py
"""

import os
import sys

# Must be set before transformers / huggingface_hub are imported.
# Windows (the workstation): default to its cache D:\hf, unchanged. Any other machine: HF_HOME must be set in the
# environment (path in machine.md); without it the model would be downloaded to a wrong folder, so stop here.
if os.name == "nt":
    os.environ.setdefault("HF_HOME", r"D:\hf")
elif not os.environ.get("HF_HOME"):
    sys.exit("HF_HOME is not set. On this machine set it before running any script (path in machine.md), "
             "e.g. export HF_HOME=~/hf")

from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
CELLS = ["necessary_called", "necessary_Notcalled", "unnecessary_called", "unnecessary_Notcalled"]

SOURCES = [
    # (repo_id, revision, local folder, files)
    (
        "yizecheng/model-adaptive-tool-necessity",
        "cc92815d77444dee391bdd2709d2935c72ffdfb6",
        "tool_necessity",
        [f"raw_data/{domain}/Qwen3-4B/{cell}.json" for domain in ("math_arithmetic_union", "truthfulqa") for cell in CELLS],
    ),
    ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "gsm8k", ["main/test-00000-of-00001.parquet"]),
    ("akariasai/PopQA", "098765c79ea10a2cb19c828324e33281b8336ec0", "popqa", ["test.tsv"]),
    (
        "lukaemon/bbh",
        "982bb89fd79532a8ac676a61fc42eb1aeec63f99",
        "bbh",
        ["word_sorting/test-00000-of-00001.parquet", "date_understanding/test-00000-of-00001.parquet"],
    ),
]


def main():
    total = 0
    for repo_id, revision, folder, files in SOURCES:
        target = ROOT / "data" / "raw" / folder
        for name in files:
            path = hf_hub_download(repo_id, name, repo_type="dataset", revision=revision, local_dir=target)
            size = Path(path).stat().st_size
            total += size
            print(f"{repo_id}@{revision[:8]}  {name}  {size / 1e6:.2f} MB")
    print(f"total {total / 1e6:.1f} MB under {ROOT / 'data' / 'raw'}")


if __name__ == "__main__":
    main()
