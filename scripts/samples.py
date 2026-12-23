"""Sample definitions for H->yy (ATLAS Open Data 13 TeV, release 2025e-13tev-beta, skim GamGam)."""
import atlasopenmagic as atom

RELEASE, SKIM = "2025e-13tev-beta", "GamGam"
SIGNAL = {"343981": "ggH", "346214": "VBF"}  # VH/ttH are <~10% of signal: add later if needed
BACKGROUND = {"364352": "yy_90_175"}  # only slice covering the 105-160 GeV fit window; other m_yy slices not needed
YEARS = ("data15", "data16")  # release has only these two years, both Run 2 (~36/fb)

def urls(key):
    """https URLs for 'data' or a dataset number."""
    atom.set_release(RELEASE)
    return [u.removeprefix("simplecache::") for u in atom.get_urls(key, SKIM, protocol="https")]

def all_samples():
    """yield (kind, name, url)"""
    for u in urls("data"):
        name = u.rsplit("_data", 1)[-1].split(".")[0]  # e.g. 15_periodD
        if f"data{name[:2]}" in YEARS:
            yield "data", f"data{name}", u
    for kind, d in (("signal", SIGNAL), ("background", BACKGROUND)):
        for dsid, name in d.items():
            for u in urls(dsid):
                yield kind, f"{dsid}_{name}", u
