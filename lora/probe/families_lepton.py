"""Broadened real-data probe: lepton / jet / MET observables from the ATLAS Open Data lepton ntuples
(2J2LMET skim), covering the building blocks of single-lepton (W, single-top, ttbar), di-lepton (Z, H->WW),
tri-lepton (WZ) and four-lepton (ZZ, H->ZZ) analyses -- the objects H->yy never had. Same shape as
families_realdata.py: each task takes a real ROOT file path, reference computed by running the real logic on
that file, graded by executing the model's code on two real files (anti-hardcode). Tree 'analysis'.
Branches: lep_{n,pt,eta,phi,e,charge,type,isTightID,isTightIso}, met, met_phi, jet_{n,pt,btag_quantile}.
lep_type: 11=electron, 13=muon. jet_btag_quantile: 1..5 (higher = more b-like; >=4 ~ 70% WP b-tag).
"""
import os
_DIR = os.environ.get("RD_DIR", "/pscratch/sd/d/dwkim89/hyy_reftest/files")
_FILES = [f"('{_DIR}/lep2j_sample.root',)", f"('{_DIR}/lep2j_H.root',)"]

# shared loader: read the lepton/jet/MET branches once
_LD = ("    import uproot, awkward as ak, numpy as np, vector\n"
       "    vector.register_awkward()\n"
       "    V = ['lep_n','lep_pt','lep_eta','lep_phi','lep_e','lep_charge','lep_type','met','met_phi','jet_n','jet_pt','jet_btag_quantile']\n"
       "    a = uproot.open(path)['analysis'].arrays(V, library='ak')\n")
# a >=2-lepton subset with a built lepton 4-vector `L` (from pt,eta,phi,E)
_LL = (_LD +
       "    a = a[a['lep_n'] >= 2]\n"
       "    L = ak.zip({'pt': a['lep_pt'], 'eta': a['lep_eta'], 'phi': a['lep_phi'], 'E': a['lep_e']}, with_name='Momentum4D')\n")

LEPTON = []
def fam(**k): k.setdefault("seen", False); k["fixed_args"] = _FILES; LEPTON.append(k)
def genfam(**k): k["held_out"] = True; fam(**k)

# ---------------- TRAINING families: lepton / jet / MET building blocks ----------------
fam(name="lep_count", capability="lep_count", difficulty="easy", fns=["n_dilepton", "count_two_lepton", "n_two_lep"],
    sig="{fn}(path)",
    desc="Using uproot and awkward (ak), `{fn}(path)` reads the 'analysis' tree from the ROOT file at `path` and returns the number of events with exactly two leptons (lep_n == 2) as an int.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    return int(ak.sum(a['lep_n'] == 2))\n")

fam(name="lep_nelec", capability="lep_count", difficulty="easy", fns=["n_electrons", "count_electrons", "total_electrons"],
    sig="{fn}(path)",
    desc="Using uproot and awkward (ak), `{fn}(path)` returns the total number of electrons (leptons with lep_type == 11) summed over all events in the 'analysis' tree, as an int.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    return int(ak.sum(ak.sum(a['lep_type'] == 11, axis=1)))\n")

fam(name="lep_lead_pt", capability="lep_kin", difficulty="easy", rtol=1e-3, fns=["mean_lead_lep_pt", "avg_leading_lepton_pt", "lead_lep_pt_mean"],
    sig="{fn}(path)",
    desc="Using uproot and awkward (ak), over events with at least one lepton, `{fn}(path)` returns the mean transverse momentum (lep_pt) of the LEADING lepton (index 0), as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    a = a[a['lep_n'] >= 1]\n    return float(ak.mean(a['lep_pt'][:, 0]))\n")

fam(name="met_mean", capability="met", difficulty="easy", rtol=1e-3, fns=["mean_met", "avg_missing_et", "met_average"],
    sig="{fn}(path)",
    desc="Using uproot and awkward (ak), `{fn}(path)` returns the mean missing transverse energy (the `met` branch, in GeV) over all events in the 'analysis' tree, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    return float(ak.mean(a['met']))\n")

fam(name="dilepton_mass", capability="lep_mass", difficulty="medium", rtol=1e-3, fns=["mean_dilepton_mass", "avg_mll", "dilepton_mass_mean"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and vector, over events with at least two leptons, `{fn}(path)` builds each lepton's 4-vector from (lep_pt, lep_eta, lep_phi, lep_e) as a Momentum4D (field E = lep_e) and returns the mean invariant mass of the first two leptons (indices 0 and 1), in GeV, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LL + "    return float(ak.mean((L[:, 0] + L[:, 1]).mass))\n")

fam(name="mt_w", capability="lep_mass", difficulty="medium", rtol=1e-3, fns=["mean_transverse_mass", "avg_mt", "mt_mean"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and numpy, over events with at least one lepton, `{fn}(path)` returns the mean transverse mass mT = sqrt(2 * lep_pt[0] * met * (1 - cos(lep_phi[0] - met_phi))) of the leading lepton and the missing transverse energy, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD +
        "    a = a[a['lep_n'] >= 1]\n"
        "    mt = np.sqrt(2 * a['lep_pt'][:, 0] * a['met'] * (1 - np.cos(a['lep_phi'][:, 0] - a['met_phi'])))\n"
        "    return float(ak.mean(mt))\n")

fam(name="ossf_z", capability="lep_pairing", difficulty="hard", rtol=1e-3, fns=["mean_z_mass", "ossf_closest_z", "z_candidate_mass"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and vector, over events with at least two leptons, `{fn}(path)` considers all opposite-sign same-flavour (OSSF: equal lep_type, opposite lep_charge) lepton pairs, picks in each event the pair whose invariant mass (built from pt, eta, phi, E=lep_e) is closest to the Z mass 91.1876 GeV, and returns the mean of those masses over events that have at least one OSSF pair, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LL +
        "    pairs = ak.combinations(L, 2, fields=['a', 'b'])\n"
        "    idx = ak.argcombinations(L, 2, fields=['a', 'b'])\n"
        "    ty = a['lep_type']; ch = a['lep_charge']\n"
        "    ossf = (ty[idx.a] == ty[idx.b]) & (ch[idx.a] != ch[idx.b])\n"
        "    m = (pairs.a + pairs.b).mass\n"
        "    m = m[ossf]\n"
        "    has = ak.num(m) > 0\n"
        "    best = m[ak.argmin(abs(m - 91.1876), axis=1, keepdims=True)]\n"
        "    best = ak.flatten(best[has])\n"
        "    return float(ak.mean(best))\n")

fam(name="n_bjets", capability="jets", difficulty="medium", fns=["count_bjets", "n_btagged", "total_bjets"],
    sig="{fn}(path)",
    desc="Using uproot and awkward (ak), `{fn}(path)` returns the total number of b-tagged jets (jets with jet_btag_quantile >= 4) summed over all events in the 'analysis' tree, as an int.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    return int(ak.sum(ak.sum(a['jet_btag_quantile'] >= 4, axis=1)))\n")

fam(name="ht_jets", capability="jets", difficulty="medium", rtol=1e-3, fns=["mean_ht", "avg_scalar_jet_pt", "ht_mean"],
    sig="{fn}(path)",
    desc="Using uproot and awkward (ak), over events with at least one jet, `{fn}(path)` returns the mean HT (the per-event scalar sum of jet_pt over all jets), as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    a = a[a['jet_n'] >= 1]\n    return float(ak.mean(ak.sum(a['jet_pt'], axis=1)))\n")

fam(name="lep_selection", capability="lep_selection", difficulty="hard", fns=["n_zcand_events", "count_dilepton_selected", "n_selected_ll"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and vector, `{fn}(path)` returns the number of events (int) with exactly two leptons that are opposite-sign same-flavour (equal lep_type, opposite lep_charge), both with lep_pt > 25 GeV, and whose dilepton invariant mass (from pt, eta, phi, E=lep_e) lies in 66 < m_ll < 116 GeV.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD +
        "    a = a[a['lep_n'] == 2]\n"
        "    L = ak.zip({'pt': a['lep_pt'], 'eta': a['lep_eta'], 'phi': a['lep_phi'], 'E': a['lep_e']}, with_name='Momentum4D')\n"
        "    ossf = (a['lep_type'][:, 0] == a['lep_type'][:, 1]) & (a['lep_charge'][:, 0] != a['lep_charge'][:, 1])\n"
        "    pt = (a['lep_pt'][:, 0] > 25) & (a['lep_pt'][:, 1] > 25)\n"
        "    mll = (L[:, 0] + L[:, 1]).mass\n"
        "    ok = ossf & pt & (mll > 66) & (mll < 116)\n"
        "    return int(ak.sum(ok))\n")

# ---------------- HELD-OUT generalization tasks (never trained): new questions on the same objects ----------------
genfam(name="lep_sublead_eta", capability="lep_gen", difficulty="medium", rtol=1e-3, fns=["mean_sublead_abs_eta", "avg_subleading_lepton_abs_eta", "sublead_abs_eta_mean"],
    sig="{fn}(path)",
    desc="Using uproot and awkward (ak), over events with at least two leptons, `{fn}(path)` returns the mean absolute pseudorapidity |lep_eta| of the SUBLEADING lepton (index 1), as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    a = a[a['lep_n'] >= 2]\n    return float(ak.mean(abs(a['lep_eta'][:, 1])))\n")

genfam(name="lep_dilepton_pt", capability="lep_gen", difficulty="medium", rtol=1e-3, fns=["mean_dilepton_pt", "avg_ll_system_pt", "dilepton_pt_mean"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and vector, over events with at least two leptons, `{fn}(path)` builds the two leading leptons' 4-vectors from (lep_pt, lep_eta, lep_phi, E=lep_e) and returns the mean transverse momentum (.pt) of their VECTOR SUM (the dilepton system), as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LL + "    return float(ak.mean((L[:, 0] + L[:, 1]).pt))\n")

genfam(name="lep_dphi_met", capability="lep_gen", difficulty="medium", rtol=1e-3, fns=["mean_dphi_lep_met", "avg_abs_dphi_leadlep_met", "dphi_lead_met_mean"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and numpy, over events with at least one lepton, `{fn}(path)` returns the mean absolute azimuthal separation |dphi| between the LEADING lepton and the missing transverse energy direction (met_phi), with dphi wrapped into (-pi, pi], as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD +
        "    a = a[a['lep_n'] >= 1]\n"
        "    dphi = (a['lep_phi'][:, 0] - a['met_phi'] + np.pi) % (2 * np.pi) - np.pi\n"
        "    return float(ak.mean(abs(dphi)))\n")

genfam(name="lep_njet_pt30", capability="lep_gen", difficulty="medium", fns=["n_events_2jets30", "count_events_two_jets_30", "n_2jet30_events"],
    sig="{fn}(path)",
    desc="Using uproot and awkward (ak), `{fn}(path)` returns the number of events (int) having at least two jets with jet_pt > 30 GeV.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    return int(ak.sum(ak.sum(a['jet_pt'] > 30, axis=1) >= 2))\n")

def names(): return [f["name"] for f in LEPTON]
