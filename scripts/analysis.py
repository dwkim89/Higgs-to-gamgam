"""H->yy: notebook selection, m_yy for data / signal MC / diphoton MC, poly4+Gaussian fit to data. Output: plots/myy.png"""
import pathlib, sys
import awkward as ak, numpy as np, uproot, vector, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lmfit.models import PolynomialModel, GaussianModel
vector.register_awkward()

ROOT = pathlib.Path(__file__).resolve().parent.parent
LUMI_FB = {"data15": 3.2, "data16": 33.0}  # luminosity of each year; scale MC to the years actually present
BINS = np.arange(105, 160.1, 1.0)
VARS = ["photon_n", "trigP", "photon_pt", "photon_eta", "photon_phi", "photon_e", "photon_isTightID", "photon_isLooseIso"]
MC_W = ["mcWeight", "ScaleFactor_PHOTON", "ScaleFactor_PILEUP", "xsec", "kfac", "filteff", "sum_of_weights"]

def select(a, trigger=True):
    """Selection: diphoton trigger; exactly 2 photons, ET>35/25; ET/m>0.35/0.25; 105<m<160 (+ tight ID, loose isolation, crack veto)."""
    ok = (a["photon_n"] == 2)
    if trigger:
        ok = ok & a["trigP"]
    a = a[ok]
    p = {k: a[k][:, :2] for k in VARS if k not in ("photon_n", "trigP")}
    ok = (p["photon_isTightID"][:, 0] & p["photon_isTightID"][:, 1]
          & (p["photon_pt"][:, 0] > 35) & (p["photon_pt"][:, 1] > 25)
          & p["photon_isLooseIso"][:, 0] & p["photon_isLooseIso"][:, 1])
    for i in (0, 1):  # barrel/end-cap crack veto
        ae = abs(p["photon_eta"][:, i]); ok = ok & ~((ae > 1.37) & (ae < 1.52))
    ph = ak.zip({"pt": p["photon_pt"], "eta": p["photon_eta"], "phi": p["photon_phi"], "E": p["photon_e"]}, with_name="Momentum4D")
    m = (ph[:, 0] + ph[:, 1]).mass
    ok = ok & (m > 105) & (m < 160) & (p["photon_pt"][:, 0] / m > 0.35) & (p["photon_pt"][:, 1] / m > 0.25)
    return a[ok], m[ok]

def run(path, mc, trigger):
    ms, ws = [], []
    for a in uproot.iterate(f"{path}:analysis", VARS + (MC_W if mc else []), library="ak", step_size="100 MB"):
        a, m = select(a, trigger)
        ms.append(ak.to_numpy(m))
        if mc:
            ws.append(ak.to_numpy(a["mcWeight"] * a["ScaleFactor_PHOTON"] * a["ScaleFactor_PILEUP"]
                                  * a["xsec"] * a["kfac"] * a["filteff"] / a["sum_of_weights"]))
    m = np.concatenate(ms) / 1.0
    return m, (np.concatenate(ws) if mc else np.ones_like(m))

def load(kind, mc, trigger):
    ms, ws = [], []
    for f in sorted((ROOT / "data" / kind).glob("*.root")):
        print(f.name, flush=True); m, w = run(f, mc, trigger); ms.append(m); ws.append(w)
    return np.concatenate(ms), np.concatenate(ws)

if __name__ == "__main__":
    import mplhep as hep
    hep.style.use("ATLAS")
    trigger = "--trigger" in sys.argv  # trigP only passes ~1% of events: off by default
    tag = "_trig" if trigger else ""
    years = {f.name[:6] for f in (ROOT / "data/data").glob("data1*.root")}
    lumi = sum(LUMI_FB[y] for y in years)  # note: partial-year downloads still get the whole year's lumi
    print("years:", sorted(years), "lumi/fb:", lumi, "trigger:", trigger)
    md, _ = load("data", False, trigger)
    ms, ws = load("signal", True, trigger); ws = ws * lumi * 1000   # xsec in pb
    mb, wb = load("background", True, trigger); wb = wb * lumi * 1000
    print(f"data {len(md)}  signal {ws.sum():.1f}  diphoton MC {wb.sum():.1f}")
    x = 0.5 * (BINS[1:] + BINS[:-1]); h, _ = np.histogram(md, BINS); err = np.sqrt(np.maximum(h, 1))
    hb, _ = np.histogram(mb, BINS, weights=wb)
    sb = (x < 120) | (x > 130)  # sidebands; the Higgs signal region is excluded
    k = h[sb].sum() / hb[sb].sum(); wb = wb * k  # MC lacks gamma+jet / jet-jet fakes: rescale to data sidebands
    print(f"diphoton MC / data in sidebands = {1 / k:.3f} (prompt-photon purity estimate); scale factor {k:.3f}")
    xc = x - 125  # centred so the poly4 is well conditioned
    model = PolynomialModel(3, prefix="p_") + GaussianModel(prefix="g_")
    pars = model.make_params(p_c0=h.mean(), p_c1=0, p_c2=0, p_c3=0,
                             g_amplitude=dict(value=500, min=0), g_center=dict(value=0, vary=False), g_sigma=dict(value=1.7, min=1, max=3))  # centre fixed: mH = 125 GeV
    fit = model.fit(h, pars, x=xc, weights=1 / err)
    comp = fit.eval_components(x=xc); bkg = comp["p_"]
    pk = fit.params
    print(f"fit: peak {125 + pk['g_center'].value:.2f} GeV, sigma {pk['g_sigma'].value:.2f}, signal yield {pk['g_amplitude'].value / (BINS[1]-BINS[0]):.0f}, chi2/ndf {fit.redchi:.2f}")
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(8, 8), gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})
    a1.errorbar(x, h, err, fmt="ko", ms=4, label="Data")
    a1.plot(x, fit.best_fit, "r-", label="Bkg + Signal fit")
    a1.plot(x, bkg, "r--", label="Bkg (3rd order polynomial)")
    a1.hist(mb, BINS, weights=wb, histtype="step", color="b", label=f"Sherpa γγ MC × {k:.2f} (sideband norm.)")
    a1.hist(ms, BINS, weights=ws, histtype="stepfilled", color="g", alpha=0.4, label="ggH + VBF MC (H→γγ)")
    a1.set_ylabel("Events / 1 GeV"); a1.set_ylim(0, a1.get_ylim()[1] * 1.45)
    hep.atlas.label("Open Data", data=True, ax=a1, loc=1, com=None, lumi=None)
    a1.text(0.05, 0.82, rf"$\sqrt{{s}}$ = 13 TeV, {lumi:.1f} fb$^{{-1}}$", transform=a1.transAxes, fontsize=16)
    a1.ticklabel_format(axis="y", style="plain")
    a1.legend(loc="upper right", bbox_to_anchor=(1, 0.8), frameon=False, fontsize=13)
    a2.errorbar(x, h - bkg, err, fmt="ko", ms=4); a2.plot(x, comp["g_"], "r-"); a2.axhline(0, color="gray", lw=0.8)
    a2.set_xlabel(r"$m_{\gamma\gamma}$ [GeV]"); a2.set_ylabel("Data − Bkg"); a2.set_xlim(BINS[0], BINS[-1])
    (ROOT / "plots").mkdir(exist_ok=True); fig.savefig(ROOT / f"plots/myy{tag}.png", dpi=130, bbox_inches="tight")
