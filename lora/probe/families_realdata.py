"""Real-data integration probe: can the model write code that actually runs on real ATLAS H->yy Open Data
files and reproduces each stage of the analysis? Unlike the synthetic probes, the input is a real ROOT file
path; the reference answer is computed by running the real pipeline (scripts/analysis.py logic) on that file,
and the model's code is graded by executing it on the SAME files. Graded on TWO files (data + signal MC) so
a hardcoded constant fails. Stack: uproot/awkward/vector (pip, no ROOT). Tree 'analysis'.

Stages mirror the analysis end to end: read -> count 2-photon -> full diphoton selection -> m_yy -> peak -> spectrum.
"""
import os
# The two staged test files (copied into $SCRATCH so the container can read them; see realtest runner).
_DIR = os.environ.get("RD_DIR", "/pscratch/sd/d/dwkim89/hyy_reftest/files")
_FILES = [f"('{_DIR}/data15_periodD.root',)", f"('{_DIR}/346214_VBF.root',)"]

# selection code shared by the physics stages (identical to scripts/analysis.py select(), no trigger)
_SEL = (
"    import uproot, awkward as ak, numpy as np, vector\n"
"    vector.register_awkward()\n"
"    V = ['photon_n','photon_pt','photon_eta','photon_phi','photon_e','photon_isTightID','photon_isLooseIso']\n"
"    a = uproot.open(path)['analysis'].arrays(V, library='ak')\n"
"    a = a[a['photon_n'] == 2]\n"
"    p = {k: a[k][:, :2] for k in V if k != 'photon_n'}\n"
"    ok = (p['photon_isTightID'][:,0] & p['photon_isTightID'][:,1] & (p['photon_pt'][:,0] > 35) & (p['photon_pt'][:,1] > 25) & p['photon_isLooseIso'][:,0] & p['photon_isLooseIso'][:,1])\n"
"    for i in (0, 1):\n"
"        ae = abs(p['photon_eta'][:, i]); ok = ok & ~((ae > 1.37) & (ae < 1.52))\n"
"    ph = ak.zip({'pt': p['photon_pt'], 'eta': p['photon_eta'], 'phi': p['photon_phi'], 'E': p['photon_e']}, with_name='Momentum4D')\n"
"    m = (ph[:, 0] + ph[:, 1]).mass\n"
"    ok = ok & (m > 105) & (m < 160) & (p['photon_pt'][:,0]/m > 0.35) & (p['photon_pt'][:,1]/m > 0.25)\n"
"    msel = ak.to_numpy(m[ok])\n")

_SELSPEC = ("the H->gamma gamma diphoton selection: exactly 2 photons; leading/subleading photon_pt > 35/25 GeV; "
    "both photon_isTightID and photon_isLooseIso true; crack veto (reject 1.37 < |photon_eta| < 1.52) on both "
    "photons; 105 < m_yy < 160 GeV; and photon_pt/m_yy > 0.35 (leading) and > 0.25 (subleading). Compute m_yy "
    "from the two photons' (photon_pt, photon_eta, photon_phi, photon_e), e.g. with the `vector` package "
    "(Momentum4D with fields pt, eta, phi, E).")

REALDATA = []
def fam(**k): k.setdefault("seen", False); k["fixed_args"] = _FILES; REALDATA.append(k)

fam(name="rd_count", capability="rd_io", difficulty="easy", fns=["count_events", "n_events", "num_entries"],
    sig="{fn}(path)",
    desc="Using uproot, `{fn}(path)` opens the TTree named 'analysis' in the ROOT file at `path` and returns its number of entries (events) as an int.",
    src=lambda p: f"import uproot\ndef {p['fn']}(path):\n    return uproot.open(path)['analysis'].num_entries\n")

fam(name="rd_twophoton", capability="rd_io", difficulty="easy", fns=["n_two_photon", "count_diphoton_events", "n_two"],
    sig="{fn}(path)",
    desc="Using uproot and awkward (ak), `{fn}(path)` reads the 'analysis' tree from the ROOT file at `path` and returns the number of events with exactly two photons (photon_n == 2) as an int.",
    src=lambda p: (f"import uproot, awkward as ak\ndef {p['fn']}(path):\n"
                   "    a = uproot.open(path)['analysis'].arrays(['photon_n'], library='ak')\n"
                   "    return int(ak.sum(a['photon_n'] == 2))\n"))

fam(name="rd_selection", capability="rd_selection", difficulty="hard", fns=["n_selected", "count_selected", "n_pass"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and vector, `{fn}(path)` reads the 'analysis' tree from the ROOT file at `path` and returns the number of events (int) passing " + _SELSPEC,
    src=lambda p: f"def {p['fn']}(path):\n" + _SEL + "    return int(len(msel))\n")

fam(name="rd_myy_mean", capability="rd_mass", difficulty="medium", rtol=1e-3, fns=["mean_myy", "avg_diphoton_mass", "myy_mean"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and vector, `{fn}(path)` applies " + _SELSPEC + " Then it returns the mean m_yy (in GeV) over the selected events as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _SEL + "    return float(msel.mean())\n")

fam(name="rd_peak", capability="rd_mass", difficulty="medium", fns=["n_in_peak", "count_peak", "n_signal_region"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and vector, `{fn}(path)` applies " + _SELSPEC + " Then it returns the number of selected events (int) with 120 < m_yy < 130 GeV.",
    src=lambda p: f"def {p['fn']}(path):\n" + _SEL + "    return int(((msel > 120) & (msel < 130)).sum())\n")

fam(name="rd_histogram", capability="rd_spectrum", difficulty="hard", fns=["myy_histogram", "spectrum", "hist_myy"],
    sig="{fn}(path)",
    desc="Using uproot, awkward, vector and numpy, `{fn}(path)` applies " + _SELSPEC + " Then it histograms the selected m_yy values into 55 bins of width 1 GeV spanning 105 to 160 (edges np.arange(105, 160.1, 1.0)) and returns the counts as a list of ints.",
    src=lambda p: (f"def {p['fn']}(path):\n" + _SEL +
                   "    import numpy as np\n    h, _ = np.histogram(msel, bins=np.arange(105, 160.1, 1.0))\n    return [int(c) for c in h]\n"))

# ---- extra H->yy observable TYPES (trained): broaden the domain's diversity to match lepton/analyses, so the
# model abstracts "H->yy real-data observable" and generalizes to the held-out ones. Distinct from the held-out
# lead-pt / lead-eta / fit / sideband probes. All reuse the validated selection (_SEL -> p, ok). ----
fam(name="rd_sublead_pt", capability="rd_kin", difficulty="medium", rtol=1e-3, fns=["mean_sublead_pt", "avg_subleading_photon_pt", "sublead_pt_mean"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and vector, `{fn}(path)` applies " + _SELSPEC + " Then it returns the mean transverse momentum (photon_pt) of the SUBLEADING photon (index 1) over the selected events, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _SEL + "    return float(ak.mean(p['photon_pt'][ok][:, 1]))\n")

fam(name="rd_deltar_gg", capability="rd_kin", difficulty="hard", rtol=1e-3, fns=["mean_deltar_gg", "avg_diphoton_deltar", "deltar_gg_mean"],
    sig="{fn}(path)",
    desc="Using uproot, awkward, vector and numpy, `{fn}(path)` applies " + _SELSPEC + " Then it returns the mean angular separation deltaR = sqrt(deta^2 + dphi^2) between the two photons (dphi wrapped into (-pi, pi]) over the selected events, as a float.",
    src=lambda p: (f"def {p['fn']}(path):\n" + _SEL +
                   "    e = p['photon_eta'][ok]; ph = p['photon_phi'][ok]\n"
                   "    dphi = (ph[:, 0] - ph[:, 1] + np.pi) % (2*np.pi) - np.pi\n"
                   "    return float(ak.mean(np.sqrt((e[:, 0] - e[:, 1])**2 + dphi**2)))\n"))

fam(name="rd_dphi_gg", capability="rd_kin", difficulty="medium", rtol=1e-3, fns=["mean_dphi_gg", "avg_diphoton_dphi", "dphi_gg_mean"],
    sig="{fn}(path)",
    desc="Using uproot, awkward, vector and numpy, `{fn}(path)` applies " + _SELSPEC + " Then it returns the mean absolute azimuthal separation |dphi| between the two photons (wrapped into (-pi, pi]) over the selected events, as a float.",
    src=lambda p: (f"def {p['fn']}(path):\n" + _SEL +
                   "    ph = p['photon_phi'][ok]\n"
                   "    dphi = (ph[:, 0] - ph[:, 1] + np.pi) % (2*np.pi) - np.pi\n"
                   "    return float(ak.mean(abs(dphi)))\n"))

fam(name="rd_deta_gg", capability="rd_kin", difficulty="medium", rtol=1e-3, fns=["mean_deta_gg", "avg_diphoton_abs_deta", "deta_gg_mean"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and vector, `{fn}(path)` applies " + _SELSPEC + " Then it returns the mean absolute pseudorapidity gap |eta1 - eta2| between the two photons over the selected events, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _SEL + "    e = p['photon_eta'][ok]\n    return float(ak.mean(abs(e[:, 0] - e[:, 1])))\n")

fam(name="rd_sum_et", capability="rd_kin", difficulty="medium", rtol=1e-3, fns=["mean_sum_et", "avg_scalar_photon_pt", "sum_et_mean"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and vector, `{fn}(path)` applies " + _SELSPEC + " Then it returns the mean scalar sum of the two photons' transverse momenta (photon_pt[0] + photon_pt[1]) over the selected events, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _SEL + "    pt = p['photon_pt'][ok]\n    return float(ak.mean(pt[:, 0] + pt[:, 1]))\n")

# ---- HELD-OUT generalization tasks: never trained (gen_data skips held_out=True). Same selection, but NEW
# questions the model never saw -- a new observable, a new mass window, a fit endpoint. The score on these is
# the honest measure of whether the model generalizes its learned I/O + operations to a fresh analysis ask. ----
def genfam(**k): k["held_out"] = True; fam(**k)

genfam(name="rd_lead_pt_mean", capability="rd_gen", difficulty="medium", rtol=1e-3, fns=["mean_lead_pt", "avg_leading_photon_pt", "lead_pt_mean"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and vector, `{fn}(path)` applies " + _SELSPEC + " Then it returns the mean transverse momentum (photon_pt) of the LEADING photon over the selected events, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _SEL.replace("    msel = ak.to_numpy(m[ok])\n",
        "    return float(ak.mean(p['photon_pt'][ok][:, 0]))\n"))

genfam(name="rd_lead_eta_mean", capability="rd_gen", difficulty="medium", rtol=1e-3, fns=["mean_abs_lead_eta", "avg_leading_abs_eta", "lead_abs_eta_mean"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and vector, `{fn}(path)` applies " + _SELSPEC + " Then it returns the mean of the absolute pseudorapidity |photon_eta| of the LEADING photon over the selected events, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _SEL.replace("    msel = ak.to_numpy(m[ok])\n",
        "    return float(ak.mean(abs(p['photon_eta'][ok][:, 0])))\n"))

genfam(name="rd_sideband", capability="rd_gen", difficulty="medium", fns=["n_low_sideband", "count_sideband", "n_below_120"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and vector, `{fn}(path)` applies " + _SELSPEC + " Then it returns the number of selected events (int) in the low sideband 105 <= m_yy < 120 GeV.",
    src=lambda p: f"def {p['fn']}(path):\n" + _SEL + "    return int(((msel >= 105) & (msel < 120)).sum())\n")

# fit endpoint -- only meaningful on the signal MC (clean peak); fixed_args overridden to the VBF file alone.
_f = dict(name="rd_fit_peak", capability="rd_gen", difficulty="hard", rtol=1e-2, held_out=True,
    fns=["fit_peak", "gaussian_peak", "fit_mass_peak"], seen=False, sig="{fn}(path)",
    desc="Using uproot, awkward, vector and a fitter (scipy/lmfit/iminuit), `{fn}(path)` applies " + _SELSPEC +
         " Then it histograms the selected m_yy (bins np.arange(105, 160.1, 1.0)) and fits a Gaussian A*exp(-(x-mu)^2/(2 sigma^2)) to the bin counts vs bin centres, returning the fitted peak position mu (in GeV) as a float.",
    src=lambda p: (f"def {p['fn']}(path):\n" + _SEL +
        "    import numpy as np\n    from scipy.optimize import curve_fit\n"
        "    h, e = np.histogram(msel, bins=np.arange(105, 160.1, 1.0)); x = 0.5*(e[1:]+e[:-1])\n"
        "    g = lambda x, A, mu, s: A*np.exp(-(x-mu)**2/(2*s**2))\n"
        "    popt, _ = curve_fit(g, x, h, p0=[h.max(), 125.0, 2.0], maxfev=20000)\n"
        "    return float(popt[1])\n"))
_f["fixed_args"] = [f"('{_DIR}/346214_VBF.root',)"]   # signal MC only (data periodD has no peak to fit)
REALDATA.append(_f)

def names(): return [f["name"] for f in REALDATA]
