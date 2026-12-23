"""Print tree branches of one file per kind: confirms branch names (esp. MC weights) before writing the analysis."""
import pathlib, uproot
for kind in ("data", "signal", "background"):
    f = next((pathlib.Path(__file__).resolve().parent.parent / "data" / kind).glob("*.root"), None)
    if f:
        t = uproot.open(f)["analysis"]
        print(f"== {f.name}: {t.num_entries} entries\n", sorted(t.keys()))
