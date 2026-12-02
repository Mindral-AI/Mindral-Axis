# Mindral-Axis | final scientific manuscript

Evidence cutoff 2 December 2026.

- paper/manuscript.tex is the submission-format manuscript with its technical appendix. Authors: Federico Alessandro, Anmol Srivastava and Angelo Erik Scontrino.
- paper/final_audit.tex reports the independent trace and summary reconciliation. Newly computed random-only correlations, margin strata and stricter bootstrap intervals are identified as post hoc.
- paper/complete_tables.tex records all E6 intervention conditions and the audited C1/C3 results.
- evidence contains aggregate evidence, protocols, version and hash records, the analysis sources used on E6, and the 195-commit inventory from the available local Forgejo checkout. Archived r4 workstation summaries are under evidence/workstation_r4.
- The E6 original raw traces remain in their originating run archive. The corrected report changes only the orientation of suppression-arm predictions. Its measured effects and the primary outcome are unchanged.
- The historical evidence volume and exploratory supplement are separate internal context. Their own evidence cutoffs and access markings apply. The manuscript PDF can be read independently of that dossier.

## Build from these sources

The final TeX source, derived tables and figure files are included. From paper, compile with Tectonic.

    tectonic --keep-logs manuscript.tex

To regenerate the derived appendices and audit figures from the bundled evidence, run from the root with Python, NumPy and Matplotlib.

    python audit/generate_tables.py
    python audit/plot_audit.py

For independent trace verification on the original project machine, run:

    python audit/verify_evidence.py <visualization root> <this source root> <original r4 handoff ZIP>

The last command requires the original private run directories. The ZIP for submission-format source includes aggregate evidence and provenance, not raw prompts, credentials, or model weights. Access to current live Forgejo refs was deferred. The ledger identifies the checked local refs.
