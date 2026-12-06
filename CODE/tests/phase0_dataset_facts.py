"""Phase 0 check (27 Nov 2026): basic facts about MSMU-UAV-CO v1.1 quoted in NOTES/GUIDE_SUMMARY.md.
Reads DATA/raw only (read-only). Run from the repository root: python CODE/tests/phase0_dataset_facts.py"""
import csv, glob, os
D = os.path.join("DATA", "raw", "MSMU-UAV-CO", "data")
for f in sorted(glob.glob(os.path.join(D, "*.csv"))):
    with open(f, newline="") as fh:
        r = csv.reader(fh); h = next(r); n = sum(1 for _ in r)
    hits = [c for c in h if any(k in c.lower() for k in ("batt", "soc", "handover", "energy", "budget"))]
    print(os.path.basename(f), "rows=", n, "cols=", len(h), "battery/energy/handover cols:", hits)
m = list(csv.DictReader(open(os.path.join(D, "scenario_metadata.csv"), newline="")))
print("scenarios", len(m), "N_U", {r["N_U"] for r in m}, "T", {r["T"] for r in m}, "dt_s", {r["dt_s"] for r in m})
