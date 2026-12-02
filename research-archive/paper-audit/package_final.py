from collections import Counter
import hashlib
from pathlib import Path
import math
import shutil
import sys
import unicodedata
from zipfile import ZipFile, ZIP_DEFLATED

import pymupdf as pdf
from PIL import Image, ImageDraw


root = Path(sys.argv[1])
main = root / "Mindral-Axis-Paper-Finale.pdf"
internal = root / "Mindral-Axis-Dossier-Scientifico-Interno.pdf"
sources = root / "Mindral-Axis-Paper-Finale-Sorgenti.zip"

checklist = (
    "Native Margin Gradients for Tool-Call",
    "Independent verification and sensitivity analyses",
    "E6 complete intervention summary",
    "95% family",
    "0.829",
    "6.64%",
    "116/130",
    "152/166",
    "365/391",
    "387/391",
    "c0650403e44e78ec0262dab1c90914c65b196c4e",
)
authors = ("Federico Alessandro", "Anmol Srivastava", "Angelo Erik Scontrino")
shutil.copyfile(root / "paper/manuscript.pdf", main)


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def targets(page, offset=0):
    out = Counter()
    for link in page.get_links():
        if link["kind"] in (pdf.LINK_GOTO,pdf.LINK_NAMED):
            out["page",link["page"]+offset] += 1
        elif link["kind"] == pdf.LINK_URI:
            out["uri",link["uri"]] += 1
        else:
            out["other",link["kind"]] += 1
    return out


def render_groups(doc):
    labels = ["E6. Held-out", "Independent verification", "Interpretation of the intervention",
              "Evidence map", "Audited decision", "E6 complete intervention"]
    section_pages = [next(p for _,title,p in doc.get_toc() if title.startswith(key)) for key in labels]
    current = sorted({1, 2, len(doc), *(p+j for p in section_pages for j in (0,1,2) if p+j<=len(doc))})
    print("Visually checked page set:",current)
    for start in range(0,len(current),6):
        group = current[start:start+6]
        board = Image.new("RGB",(1440,1120),"#edf0f3")
        draw = ImageDraw.Draw(board)
        for col,index in enumerate(group):
            page = doc[index-1]
            pix = page.get_pixmap()
            im = Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
            im.thumbnail((445,524))
            x,y = col%3*480+(480-im.width)//2,col//3*560+22
            board.paste(im,(x,y))
            draw.text((col%3*480+11,col//3*560+7),f"Manuscript / page {index}",fill="#1f2c39")
        board.save(root / "qa" / f"pages-{start//6+1}.png")
    return len(current)


with pdf.open(main) as doc:
    text=normalized("\n".join(page.get_text() for page in doc))
    for k in checklist:
        assert k in text,k
    assert "\ufffd" not in text and "??" not in text
    assert all(n in doc.metadata["author"] for n in authors)
    assert len({(round(p.rect.width,2),round(p.rect.height,2)) for p in doc})==1
    assert all(len(p.get_text().strip())>120 for p in doc)
    assert all(1<=n<=len(doc) for _,_,n in doc.get_toc())
    assert all("mindral-git.fedegpt" not in uri for p in doc for (kind,uri) in targets(p) if kind=="uri")
    for p in doc:
        for x0,y0,x1,y1,*_ in p.get_text("blocks"):
            assert -1 <= x0 < x1 <= p.rect.width+1 and -1 <= y0 < y1 <= p.rect.height+1,(p.number,x0,y0,x1,y1)
    inspected = render_groups(doc)
    main_pages=len(doc)

parts=(
    ("Final scientific manuscript",main),
    ("Historical internal evidence volume",root/"dossier/mindral-axis-evidence-volume.pdf"),
    ("Exploratory studies and alignment supplement",root/"dossier/exploratory_supplement.pdf"),
)
with pdf.open() as merged:
    starts=[]
    toc=[]
    for title,path in parts:
        with pdf.open(path) as src:
            start=len(merged)
            starts.append(start+1)
            merged.insert_pdf(src,links=True,annots=True)
            toc.append([1,title,start+1])
            toc.extend([level+1,name,page+start] for level,name,page in src.get_toc() if page>0)
            for i,page in enumerate(src):
                for link in page.get_links():
                    if link["kind"]==pdf.LINK_NAMED:
                        merged[start+i].insert_link({"kind":pdf.LINK_GOTO,"from":link["from"],"page":link["page"]+start,
                                                     "to":link["to"],"zoom":link["zoom"]})
    merged.set_metadata({"title":"Mindral-Axis | Final manuscript and internal scientific evidence dossier",
                         "author":", ".join(authors),
                         "subject":"Internal reference edition with historical and exploratory appendices"})
    merged.set_toc(toc)
    merged.set_pagemode("UseOutlines")
    merged.save(internal, garbage=3,deflate=True)

with pdf.open(internal) as doc:
    assert [n for level,_,n in doc.get_toc() if level==1] == starts
    off=0
    for _,path in parts:
        with pdf.open(path) as part:
            for i,page in enumerate(part):
                merged=doc[off+i]
                assert page.get_text()==merged.get_text()
                assert targets(page,off)==targets(merged)
                assert hashlib.sha256(page.get_pixmap().samples).digest()==hashlib.sha256(merged.get_pixmap().samples).digest()
            off+=len(part)
    assert off==len(doc)
    dossier_pages=len(doc)

wanted_evidence={"independent_audit.json","forgejo_local_refs.txt","forgejo_local_commit_inventory.txt",
                 "c1_workstation_summary.json","c2_runpod_summary.json","c3_runpod_summary.json",
                 "c3_runpod_shared_failures.json","runpod_c2c3_manifest.json","u2_granite41_report.json",
                 "u2_granite41_manifest.json","u3_summary.json","u3_fp32_summary.json","u3_manifest.json",
                 "u3_technical_protocol.txt","pair_screen_summary.json","layer_scan.json",
                 "e6_granite41_summary.json","e6_granite41_config.json","e6_granite41_protocol.txt",
                 "e6_raw_archive_sha256.txt"}
entries = [root/"README.md"]
entries += sorted(p for p in (root/"paper").glob("*.tex") if p.name!="exploratory_supplement.tex")
entries += [root/"paper/c1-overview.png"]
entries += sorted((root/"figures").glob("*.png"))
entries += sorted((root/"figures").glob("*.pdf"))
entries += sorted(p for p in (root/"evidence").iterdir() if p.name in wanted_evidence)
entries += sorted((root/"evidence/workstation_r4").glob("*.json"))
entries += sorted(p for p in (root/"evidence/e6_run").glob("*") if p.is_file())
entries += [root/"audit"/n for n in ("verify_evidence.py","plot_audit.py","generate_tables.py")]

with ZipFile(sources,"w",compression=ZIP_DEFLATED,compresslevel=7,strict_timestamps=False) as archive:
    for p in entries:
        archive.write(p,p.relative_to(root).as_posix())
    archive.writestr("SHA256SUMS.txt","\n".join(f"{digest(p)}  {p.relative_to(root).as_posix()}" for p in entries)+"\n")
with ZipFile(sources) as archive:
    assert archive.testzip() is None
    assert len(archive.namelist()) == len(set(archive.namelist()))
    assert not any(n.endswith(".jsonl") or n.endswith(".safetensors") for n in archive.namelist())
    for line in archive.read("SHA256SUMS.txt").decode().splitlines():
        checksum,name=line.split("  ",1)
        assert hashlib.sha256(archive.read(name)).hexdigest()==checksum
(root/"SHA256SUMS.txt").write_text("\n".join(f"{digest(p)}  {p.name}" for p in (main,internal,sources))+"\n",encoding="utf-8")
print("Manuscript",main_pages,"pages.")
print("Internal dossier",dossier_pages,"pages, text, bookmarks, links and renders checked.")
print("Sources",len(entries),"files, zip integrity and all file digests verified.")
