# Mindral-Axis manuscript

The internal manuscript and the evidence volume use the 1 December 2026 source snapshot. The author list follows the order and research roles supplied for the manuscript. Institutional affiliations and submission decisions remain pending.

- [Manuscript source](manuscript.tex) covers the Qwen tool-call program, the RTX 5060 C1 replication and the Mac and Granite technical results.
- [Evidence synthesis](evidence-notes.txt) covers the three contributors, the negative and exploratory results, the internal-access tests, block-14 routing, the parameter map and the R33 comparison.
- [Evidence builder](build_evidence.py) combines the synthesis, explicit pinned log excerpts and local artifact hashes. It emits a PDF and a JSON register. The source branch refs and artifact files must be available locally for complete coverage. The workstation C1 summary and full C2/C3 and Granite outcomes remain open as listed in the register.

## Build

Run these commands from the repository root with Python 3.11 or later, Matplotlib, ReportLab and Tectonic available.

```powershell
python paper/plot_c1.py
Push-Location paper
tectonic manuscript.tex
Pop-Location
```

The C1 figure reads the exact project record at commit `865ed93`. Other figures are the tracked E1 and E4 plots. The manuscript assumes this repository layout when compiled.

The evidence builder accepts the local artifacts root and the three private archive paths as optional inputs. Use an output directory outside the tracked sources. If an archive is absent, its members and hashes are omitted from the build. The default fonts are the Windows Arial, Georgia and Consolas files.

```powershell
python paper/build_evidence.py --out <output-dir> --artifacts <artifacts-dir> --r4 <r4.zip> --earlier <earlier.zip> --r33 <r33.zip>
```
