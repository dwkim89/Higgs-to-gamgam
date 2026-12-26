"""Symlink local ATLAS Open Data (GamGam skim) into data/{data,signal,background}/ so analysis.py
can run without the ~10 GB download. Default source is Haichen Wang's NERSC space (group-readable).

Usage: python scripts/link_local_data.py [SRC_ROOT]   (default below). Re-runnable; replaces stale links.
analysis.py needs data file names starting data15/data16 (glob data1*.root, f.name[:6]); signal/background names are free.
"""
import os, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
    "OPENDATA_SRC", "/global/cfs/cdirs/atlas/haichen/opendata"))
SIGNAL = {"343981": "ggH", "346214": "VBF"}      # same DSIDs as scripts/samples.py
BACKGROUND = {"364352": "yy_90_175"}             # Sherpa diphoton, myy 90-175 slice

def find(dsid):
    """the GamGam-skim root file for a DSID, anywhere under SRC (first match)."""
    hits = sorted(SRC.rglob(f"*mc_{dsid}*.GamGam.root"))
    if not hits:
        sys.exit(f"no GamGam skim file for DSID {dsid} under {SRC}")
    return hits[0]

def link(dst: pathlib.Path, target: pathlib.Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(target)
    print(f"  {dst.relative_to(ROOT)} -> {target}")

n = 0
# data: one link per period, named data15_periodX.root / data16_periodX.root
print("data:")
period = re.compile(r"(data1[56])_(period[A-Z0-9]+)")
seen = set()
for f in sorted(SRC.rglob("*GamGam_data1*_period*.GamGam.root")):
    m = period.search(f.name)
    if not m or m.group() in seen:
        continue
    seen.add(m.group())
    link(ROOT / "data/data" / f"{m.group(1)}_{m.group(2)}.root", f); n += 1

for kind, table in (("signal", SIGNAL), ("background", BACKGROUND)):
    print(f"{kind}:")
    for dsid, name in table.items():
        link(ROOT / "data" / kind / f"{dsid}_{name}.root", find(dsid)); n += 1

print(f"linked {n} files from {SRC}")
