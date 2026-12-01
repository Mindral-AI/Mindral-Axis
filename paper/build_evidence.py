"""Build the internal evidence PDF and a machine-readable inventory."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZipFile

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer


ROOT = Path(__file__).resolve().parents[1]
FORGEJO = "https://internal-host.invalid/mindral-ai/Mindral-Axis"
AUTHORS = (
    ("Federico Alessandro", "Chief Scientist"),
    ("Anmol Srivastava", "Research Scientist"),
    ("Angelo Erik Scontrino", "Director of AI Research"),
)

SOURCE_GROUPS = (
    ("Angelo | E1 through E5", "ef8990f", ((91, 830),)),
    ("Angelo | C1 design and amendments", "ef8990f",
     ((1662, 1839), (1915, 1984), (3005, 3080), (3301, 3350))),
    ("Angelo | Official C1 results and replication review", "ef8990f",
     ((3351, 3400), (3447, 3543), (3601, 3628))),
    ("Angelo | Shared generation and protocol decisions", "ef8990f",
     ((3693, 3737), (3756, 3784), (3791, 3851))),
    ("Anmol | MPS validation and cross-backend checks", "ef8990f",
     ((932, 1039), (1376, 1440), (1568, 1648), (1985, 2011))),
    ("Anmol | Granite technical gate and rerun", "ef8990f",
     ((2178, 2285), (2405, 2450), (2965, 2997))),
    ("Anmol | U2 technical review and handoff", "ef8990f",
     ((2764, 2885), (3544, 3574))),
    ("Anmol | C2 preregistration draft", "c5b6287", ((2870, 3005),)),
    ("Anmol | U2 implementation and model-free checks", "48d011a", ((3064, 3113),)),
    ("Anmol | U2 amendment", "86dafab", ((3852, 3897),)),
    ("Anmol | U3 contrast-design draft", "153791c", ((3114, 3240),)),
    ("Anmol | C1 amendment review", "21cd23d", ((3817, 3851),)),
    ("Federico | Offline E3 validation and C1 software safeguards", "0ff07e8", ()),
    ("Federico | Block 14, latent state and parameter accounting", "bc2094b",
     ((3071, 3293),)),
    ("Federico | Concept access, role routing and CGLM comparison", "bc2094b",
     ((3294, 3548),)),
    ("Federico | RTX 5060 C1 and amended reanalysis", "00f6df2", ()),
)

BRANCH_NAMES = (
    "origin/main", "origin/collab/anmol", "origin/collab/codex-e3-validation",
    "origin/codex/c1-tool-calling", "origin/codex/c2-generator", "origin/codex/c3-generation",
    "codex/c1-d3-u2", "research/parameter-map", "research/j-space-pilot",
    "research/latent-state-access", "research/introspection-c01", "research/c02-evidence-row",
    "research/metacognition-verify", "research/metacognition-signal", "research/jspace-role-transfer",
    "research/jspace-role-bridge", "research/jspace-role-heads", "research/axis-cglm-r33",
)

PLAN_COMMITS = (
    ("C0 Mac preregistration", "5e01efb"),
    ("U1 first result", "74f24f5"),
    ("U1 correction code", "c643b39"),
    ("U1 corrected run", "3ccc374"),
    ("C1 model stages", "c29e7b7"),
    ("C1 official analysis code context", "037db9a"),
    ("C1 official outcome", "865ed93"),
    ("C1 RTX 5060 run", "77f4bb4"),
    ("C1 RTX 5060 amended analysis", "8ff0dce"),
    ("C2 draft by Anmol", "c5b6287"),
    ("U2 gate and amendment", "86dafab"),
    ("U3 draft", "153791c"),
    ("Shared C2/C3 generator", "a2961a2"),
    ("Revised C3 draft", "ef8990f"),
)

PENDING = (
    ("C1 official summary.json", "Referenced with SHA-256 in the workstation log. Original JSON absent in this checkout."),
    ("C1 official directions.safetensors", "Received and independently verified against the workstation SHA-256."),
    ("C2", "No completed confirmatory results in the sampled references. Anmol's draft and Angelo's decisions are available."),
    ("C3", "Revised preregistration draft and shared condition code available. The local pre-preregistration pilot is indexed only under the team's restriction."),
    ("U2", "Approved amended protocol and model-free checks available. No full behavioral outcome in the sampled references."),
    ("U3 and E6", "Contrast-design draft and planned cross-family work. No confirmatory cross-family run located."),
    ("Anmol's source bundles", "Some C0 and U1 originals were audited on the workstation. Their checksums and audit results are cited even where the originals are not in the local archive."),
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def log_chunks(ref, ranges):
    lines = git("show", f"{ref}:research-log.md").splitlines()
    if not ranges:
        if ref == "00f6df2":
            start = next(i for i, line in enumerate(lines, 1) if "ricalcolo D3" in line and line.startswith("## "))
        else:
            start = next(i for i, line in enumerate(lines, 1) if "Verifica offline della validità" in line and line.startswith("## "))
        ranges = ((start, len(lines)),)
    for first, last in ranges:
        yield first, min(last, len(lines)), lines[first - 1:last]


def add_existing(records, path, group, display=None):
    if path.is_file():
        records.append({"group": group, "file": display or path.name,
                        "bytes": path.stat().st_size, "sha256": sha256(path)})


def record_zip(path, group, prefix=None):
    if not path or not path.is_file():
        return None
    with ZipFile(path) as archive:
        members = [item for item in archive.infolist() if not item.is_dir()]
        selected = [item for item in members if prefix is None or item.filename.startswith(prefix)]
        return {"group": group, "file": path.name, "bytes": path.stat().st_size,
                "sha256": sha256(path), "member_count": len(members),
                "members": [{"path": item.filename, "bytes": item.file_size,
                             "crc32": f"{item.CRC:08x}"} for item in selected]}


def collect(args):
    records = []
    results = ROOT / "results"
    for path in sorted(results.rglob("*.json")):
        add_existing(records, path, "Federico | local result", path.relative_to(ROOT).as_posix())
    if args.artifacts:
        for folder in ("c1/run-77f4bb4", "c1/replica-d3-amended/results/c1_gradient_qwen3_4b",
                       "c1/reference/results/e5_unification_qwen3_4b",
                       "c1/reference/results/c1_gradient_qwen3_4b", "c2"):
            for path in sorted((args.artifacts / folder).glob("*")):
                if path.suffix in {".json", ".jsonl", ".log", ".safetensors"}:
                    add_existing(records, path, "C1/C2 | local or archived reference",
                                 path.relative_to(args.artifacts).as_posix())
        for path in sorted(args.artifacts.glob("jspace-role-*.json")):
            add_existing(records, path, "Federico | free-answer route", path.name)
    archives = [
        record_zip(args.r4, "Angelo | workstation handoff", "mindral/results/"),
        record_zip(args.earlier, "Angelo | earlier handoff", "mindral/results/"),
        record_zip(results / "parameter-map.zip", "Federico | parameter map"),
        record_zip(args.r33, "Shared external input | original CGLM R33"),
    ]
    refs = {branch: git("rev-parse", branch).strip() for branch in BRANCH_NAMES}
    sources = [{"group": label, "commit": git("rev-parse", ref).strip(),
                "ranges": [{"start": i, "end": j} for i, j, _ in log_chunks(ref, ranges)]}
               for label, ref, ranges in SOURCE_GROUPS]
    return {"cutoff": "2026-12-01", "authors": [{"name": name, "role": role} for name, role in AUTHORS],
            "refs": refs, "scientific_source_excerpts": sources,
            "files": records, "archives": [row for row in archives if row],
            "open_items": [{"item": key, "status": value} for key, value in PENDING]}


def format_text(text):
    replacements = {"\u2011": "-", "\u200b": "", "\ufeff": "", "\u2192": "->",
                    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2265": ">=",
                    "\u2264": "<=", "\u207b": "-", "\u2076": "6", "\u2077": "7",
                    "ĝ": "g-hat", "Σ": "Sigma", "ρ": "rho"}
    return text.translate(str.maketrans(replacements))


def paragraph(style, text):
    clean = format_text(text)
    clean = clean.replace("**", "").replace(chr(96), "")
    return Paragraph(escape(clean), style)


def appendix_lines(story, lines, body, subsection, monospace):
    pending = []

    def flush():
        if pending:
            story.append(paragraph(body, " ".join(pending)))
            pending.clear()

    inside_fence = False
    fence = chr(96) * 3
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(fence):
            flush()
            inside_fence = not inside_fence
        elif not stripped:
            flush()
        elif stripped.startswith("##") and not inside_fence:
            flush()
            story.append(paragraph(subsection, stripped.lstrip("# ")))
        elif inside_fence or stripped.startswith("|"):
            flush()
            if not re.fullmatch(r"[| :\-]+", stripped):
                story.append(Preformatted(format_text(stripped), monospace, maxLineLength=96))
        elif stripped.startswith(("- ", "> ")) or re.match(r"\d+[.)] ", stripped):
            flush()
            story.append(paragraph(body, stripped))
        else:
            pending.append(stripped)
    flush()


class EvidenceBook(SimpleDocTemplate):
    outline_count = 0

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name == "chapter":
            self.outline_count += 1
            bookmark = f"chapter-{self.outline_count}"
            self.canv.bookmarkPage(bookmark)
            self.canv.addOutlineEntry(flowable.getPlainText(), bookmark)


def footer(canvas, document):
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(colors.HexColor("#bcc7d1"))
    canvas.line(48, height - 33, width - 48, height - 33)
    canvas.setFont("EvidenceSans", 8)
    canvas.setFillColor(colors.HexColor("#455760"))
    canvas.drawString(48, height - 26, "MINDRAL-AXIS  /  INTERNAL EVIDENCE")
    canvas.drawString(48, 32, "Evidence snapshot  ·  1 December 2026")
    canvas.drawRightString(width - 48, 32, str(document.page))
    canvas.restoreState()


def write_pdf(args, register):
    for name, font in (("EvidenceSans", "arial.ttf"), ("EvidenceBold", "arialbd.ttf"),
                       ("EvidenceBody", "georgia.ttf"), ("EvidenceMono", "consola.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(args.fonts / font)))
    title = ParagraphStyle("title", fontName="EvidenceBold", fontSize=30, leading=36,
                           textColor=colors.HexColor("#142835"), spaceAfter=15)
    chapter = ParagraphStyle("chapter", fontName="EvidenceBold", fontSize=19, leading=24,
                             textColor=colors.HexColor("#183649"), spaceAfter=11, keepWithNext=True)
    subsection = ParagraphStyle("subsection", fontName="EvidenceBold", fontSize=11, leading=14,
                                textColor=colors.HexColor("#254c60"), spaceBefore=9,
                                spaceAfter=5, keepWithNext=True)
    body = ParagraphStyle("body", fontName="EvidenceBody", fontSize=10.4, leading=15,
                           spaceAfter=7, splitLongWords=True)
    archival = ParagraphStyle("archive", parent=body, fontSize=9.4, leading=13.0,
                               spaceAfter=5)
    mono = ParagraphStyle("monospace", fontName="EvidenceMono", fontSize=8.2, leading=10.7,
                           spaceBefore=1, spaceAfter=1)
    metadata = ParagraphStyle("metadata", fontName="EvidenceSans", fontSize=9, leading=12,
                               textColor=colors.HexColor("#455760"), spaceAfter=8)
    story = [Spacer(1, 66), paragraph(metadata, "MINDRAL-AXIS / INTERNAL RESEARCH DRAFT"),
             paragraph(title, "Evidence volume"),
             paragraph(body, "Tool-call initiation, cross-backend verification, latent-state experiments, "
                       "causal token routing and the R33 credit-assignment comparison."),
             Spacer(1, 23), *(paragraph(metadata, f"{name} · {role}") for name, role in AUTHORS),
             paragraph(metadata, "Evidence cutoff 1 December 2026"),
             Spacer(1, 35), paragraph(subsection, "Reading order"),
             paragraph(body, "Part I synthesizes the scientific results and their limits. Part II lists frozen "
                       "references, available files and pending inputs. Part III reproduces selected scientific "
                       "log passages in their original language with stable repository locators. "
                       "The PDF bookmarks link to every chapter."),
             PageBreak()]
    for index, chunk in enumerate((ROOT / "paper/evidence-notes.txt").read_text(encoding="utf-8").split("\n# ")):
        heading, text = chunk.lstrip("# ").split("\n", 1)
        if index:
            story.append(PageBreak())
        story.append(paragraph(chapter, heading))
        for item in re.split(r"\n\n+", text.strip()):
            story.append(paragraph(body, " ".join(item.splitlines())))
    story.extend([PageBreak(), paragraph(chapter, "Part II. Provenance and available artifacts"),
                  paragraph(body, "Hashes and byte counts describe the available artifacts. The JSON register also "
                            "contains the pinned ranges and complete selected archive-member inventory.")])
    for key, value in PENDING:
        story.append(paragraph(subsection, key))
        story.append(paragraph(body, value))
    story.append(paragraph(subsection, "Experiment decision and result commits"))
    for label, ref in PLAN_COMMITS:
        story.append(Paragraph(f'<link href="{FORGEJO}/src/commit/{ref}" color="#234d67">'
                               f"{escape(label)} ({ref})</link>", metadata))
    story.append(paragraph(subsection, "Frozen branch heads"))
    for branch, sha in register["refs"].items():
        story.append(paragraph(metadata, f"{branch}  {sha}"))
    story.append(paragraph(subsection, "Available local artifact checksums"))
    for item in register["files"]:
        story.append(paragraph(archival, f"{item['file']}  ({item['bytes']:,} bytes)"))
        story.append(paragraph(metadata, f"{item['group']}  |  SHA-256 {item['sha256']}"))
    story.append(paragraph(subsection, "Archive records"))
    for archive in register["archives"]:
        story.append(paragraph(archival, f"{archive['file']}  |  {archive['group']}  |  "
                               f"{archive['member_count']} entries  |  {archive['bytes']:,} bytes"))
        story.append(paragraph(metadata, f"SHA-256 {archive['sha256']}"))
        for member in archive["members"]:
            name = member["path"]
            if name.endswith(("summary.json", ".md")) or archive["group"].startswith("Shared external"):
                story.append(paragraph(metadata, f"{name}  ({member['bytes']:,} bytes; CRC-32 {member['crc32']})"))
    parameter_map = ROOT / "results/parameter-map.zip"
    if parameter_map.is_file():
        story.extend([PageBreak(), paragraph(chapter, "Parameter map | archive structure and sample index")])
        with ZipFile(parameter_map) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            files = archive.infolist()
        config = f"{manifest['model']} revision {manifest['revision']}; {manifest['dtype']} on {manifest['device']}."
        story.append(paragraph(body, config))
        story.append(paragraph(body, "The ZIP contains manifest.json and 38 binary operand payloads, "
                               "one per observed generation step. The manifest serves as the index. "
                               "Local operand attribution is reconstructed using the original tensor and its alias map."))
        story.append(paragraph(subsection, "Manifest keys"))
        story.append(paragraph(archival, ", ".join(manifest)))
        story.append(paragraph(subsection, "First 10 tensor index rows"))
        for row in manifest["parameter_tensors"][:10]:
            story.append(paragraph(archival, f"{row['name']}  |  {row['shape']}  |  "
                                   f"unique interval [{row['start']:,}, {row['stop']:,})  |  {row['dtype']}"))
        story.append(paragraph(subsection, "Archive member layout"))
        for member in files:
            story.append(paragraph(metadata, f"{member.filename}  |  {member.file_size:,} bytes"))
    for label, ref, ranges in SOURCE_GROUPS:
        story.extend([PageBreak(), paragraph(chapter, label)])
        for first, last, lines in log_chunks(ref, ranges):
            story.append(Paragraph(f'<link href="{FORGEJO}/src/commit/{ref}/research-log.md#L{first}" '
                                   f'color="#234d67">Source at {ref}, research-log.md, lines {first}-{last}</link>',
                                   metadata))
            appendix_lines(story, lines, archival, subsection, mono)
    if args.r33 and args.r33.is_file():
        story.extend([PageBreak(), paragraph(chapter, "R33 | supplied CGLM source reports")])
        with ZipFile(args.r33) as archive:
            for name in ("r33/CONFRONTO_AXIS.md", "r33/RAPPORTO.md"):
                story.append(paragraph(subsection, name))
                lines = archive.read(name).decode("utf-8").splitlines()
                appendix_lines(story, lines, archival, subsection, mono)
    document = EvidenceBook(str(args.out / "mindral-axis-evidence-volume.pdf"), pagesize=A4,
                            leftMargin=49, rightMargin=49, topMargin=49, bottomMargin=48,
                            title="Mindral-Axis Evidence Volume", author=", ".join(name for name, _ in AUTHORS))
    document.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, help="Local C1/C2 artifacts directory")
    parser.add_argument("--r4", type=Path, help="Workstation r4 handoff ZIP")
    parser.add_argument("--earlier", type=Path, help="Earlier workstation handoff ZIP")
    parser.add_argument("--r33", type=Path, help="Original CGLM R33 attachment ZIP")
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    register = collect(args)
    (args.out / "mindral-axis-evidence-register.json").write_text(
        json.dumps(register, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_pdf(args, register)


if __name__ == "__main__":
    main()
