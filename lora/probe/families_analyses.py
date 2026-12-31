"""Full analysis-suite probe: the distinctive observables/strategies of the ATLAS Open Data 13 TeV analyses
beyond H->yy / H->4l / the lepton building blocks -- Z->tautau (taus), Z'->ttbar boosted (large-R jets),
H->WW (dphi_ll), SUSY (effective mass, MET significance), WZ (trilepton Z), ZZ/H->ZZ (4-lepton from leptons),
single-top/ttbar (jet multiplicity, reco W->jj). Same shape as families_lepton.py: each task takes a real ROOT
file path, reference computed on that file, graded by executing the model's code on two real files.
Branches: lep_*, tau_{n,pt,eta,phi,e,charge,isTight}, largeRJet_{n,pt,eta,phi,m}, jet_{n,pt,btag_quantile}, met, met_phi.
"""
import os
_DIR = os.environ.get("RD_DIR", "/pscratch/sd/d/dwkim89/hyy_reftest/files")
_FILES = [f"('{_DIR}/lep2j_sample.root',)", f"('{_DIR}/lep2j_H.root',)"]

_LD = ("    import uproot, awkward as ak, numpy as np, vector\n"
       "    vector.register_awkward()\n"
       "    V = ['lep_n','lep_pt','lep_eta','lep_phi','lep_e','lep_charge','lep_type',\n"
       "         'tau_n','tau_pt','tau_eta','tau_phi','tau_e','tau_charge','tau_isTight',\n"
       "         'largeRJet_n','largeRJet_pt','largeRJet_eta','largeRJet_phi','largeRJet_m',\n"
       "         'jet_n','jet_pt','jet_eta','jet_phi','jet_e','jet_btag_quantile','met','met_phi']\n"
       "    a = uproot.open(path)['analysis'].arrays(V, library='ak')\n")

ANALYSES = []
def fam(**k): k.setdefault("seen", False); k["fixed_args"] = _FILES; ANALYSES.append(k)
def genfam(**k): k["held_out"] = True; fam(**k)

# ---------------- Z->tautau (tau objects) ----------------
fam(name="an_ditau_mass", capability="an_tau", difficulty="hard", rtol=1e-3, fns=["mean_ditau_mass", "avg_tautau_mass", "ditau_mass_mean"],
    sig="{fn}(path)",
    desc="Z->tautau: using uproot, awkward and vector, over events with at least two taus (tau_n >= 2), `{fn}(path)` builds each tau's 4-vector from (tau_pt, tau_eta, tau_phi, E=tau_e) as a Momentum4D and returns the mean visible invariant mass of the two leading taus, in GeV, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD +
        "    a = a[a['tau_n'] >= 2]\n"
        "    T = ak.zip({'pt': a['tau_pt'], 'eta': a['tau_eta'], 'phi': a['tau_phi'], 'E': a['tau_e']}, with_name='Momentum4D')\n"
        "    return float(ak.mean((T[:, 0] + T[:, 1]).mass))\n")

fam(name="an_tau_count", capability="an_tau", difficulty="easy", fns=["n_tight_tau_events", "count_two_tight_taus", "n_2tighttau"],
    sig="{fn}(path)",
    desc="Z->tautau: using uproot and awkward, `{fn}(path)` returns the number of events (int) with at least two taus passing tau_isTight (tau_isTight is 1 for tight taus).",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    return int(ak.sum(ak.sum(a['tau_isTight'] == 1, axis=1) >= 2))\n")

# ---------------- Z'->ttbar boosted (large-R jets) ----------------
fam(name="an_largeR_mass", capability="an_boosted", difficulty="medium", rtol=1e-3, fns=["mean_largeR_mass", "avg_leading_largeRjet_mass", "largeR_mass_mean"],
    sig="{fn}(path)",
    desc="Boosted Z'->ttbar: using uproot and awkward, over events with at least one large-R jet (largeRJet_n >= 1), `{fn}(path)` returns the mean mass of the LEADING large-R jet (the largeRJet_m branch, already a mass in GeV), as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    a = a[a['largeRJet_n'] >= 1]\n    return float(ak.mean(a['largeRJet_m'][:, 0]))\n")

# ---------------- H->WW (2 opposite-flavour leptons + MET) ----------------
fam(name="an_dphi_ll", capability="an_hww", difficulty="medium", rtol=1e-3, fns=["mean_dphi_ll", "avg_dilepton_dphi", "dphi_ll_mean"],
    sig="{fn}(path)",
    desc="H->WW: using uproot, awkward and numpy, over events with at least two leptons, `{fn}(path)` returns the mean absolute azimuthal separation |dphi| between the two leading leptons (lep_phi[0], lep_phi[1]), wrapped into (-pi, pi], as a float. (Small dphi_ll is the H->WW spin signature.)",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD +
        "    a = a[a['lep_n'] >= 2]\n"
        "    dphi = (a['lep_phi'][:, 0] - a['lep_phi'][:, 1] + np.pi) % (2 * np.pi) - np.pi\n"
        "    return float(ak.mean(abs(dphi)))\n")

fam(name="an_emu_count", capability="an_hww", difficulty="medium", fns=["n_emu_events", "count_emu", "n_different_flavour"],
    sig="{fn}(path)",
    desc="H->WW: using uproot and awkward, `{fn}(path)` returns the number of events (int) with exactly two leptons of different flavour and opposite charge (one electron lep_type==11 and one muon lep_type==13, with opposite lep_charge).",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD +
        "    a = a[a['lep_n'] == 2]\n"
        "    diff = a['lep_type'][:, 0] != a['lep_type'][:, 1]\n"
        "    opp = a['lep_charge'][:, 0] != a['lep_charge'][:, 1]\n"
        "    return int(ak.sum(diff & opp))\n")

# ---------------- SUSY search (effective mass, MET significance) ----------------
fam(name="an_meff", capability="an_susy", difficulty="hard", rtol=1e-3, fns=["mean_effective_mass", "avg_meff", "meff_mean"],
    sig="{fn}(path)",
    desc="SUSY search: using uproot and awkward, `{fn}(path)` returns the mean effective mass m_eff over all events, where m_eff = (scalar sum of all lep_pt) + (scalar sum of all jet_pt) + met, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD +
        "    meff = ak.sum(a['lep_pt'], axis=1) + ak.sum(a['jet_pt'], axis=1) + a['met']\n"
        "    return float(ak.mean(meff))\n")

fam(name="an_met_sig", capability="an_susy", difficulty="hard", rtol=2e-3, fns=["mean_met_significance", "avg_met_sig", "met_sig_mean"],
    sig="{fn}(path)",
    desc="SUSY search: using uproot and awkward, over events with at least one jet, `{fn}(path)` returns the mean MET significance defined as met / sqrt(HT), where HT is the per-event scalar sum of jet_pt, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD +
        "    a = a[a['jet_n'] >= 1]\n"
        "    ht = ak.sum(a['jet_pt'], axis=1)\n"
        "    return float(ak.mean(a['met'] / np.sqrt(ht)))\n")

# ---------------- WZ (trilepton: OSSF Z + third lepton) ----------------
fam(name="an_trilepton_z", capability="an_wz", difficulty="hard", rtol=1e-3, fns=["mean_wz_z_mass", "avg_trilepton_z", "trilepton_z_mean"],
    sig="{fn}(path)",
    desc="WZ production: using uproot, awkward and vector, over events with at least three leptons, `{fn}(path)` considers all opposite-sign same-flavour (equal lep_type, opposite lep_charge) lepton pairs, picks the pair whose mass (from pt, eta, phi, E=lep_e) is closest to the Z mass 91.1876 GeV, and returns the mean of those masses over events with at least one such pair, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD +
        "    a = a[a['lep_n'] >= 3]\n"
        "    L = ak.zip({'pt': a['lep_pt'], 'eta': a['lep_eta'], 'phi': a['lep_phi'], 'E': a['lep_e']}, with_name='Momentum4D')\n"
        "    idx = ak.argcombinations(L, 2, fields=['i', 'j']); pr = ak.combinations(L, 2, fields=['i', 'j'])\n"
        "    ossf = (a['lep_type'][idx.i] == a['lep_type'][idx.j]) & (a['lep_charge'][idx.i] != a['lep_charge'][idx.j])\n"
        "    m = (pr.i + pr.j).mass[ossf]; has = ak.num(m) > 0\n"
        "    best = ak.flatten(m[ak.argmin(abs(m - 91.1876), axis=1, keepdims=True)][has])\n"
        "    return float(ak.mean(best))\n")

# ---------------- ZZ / H->ZZ (four leptons) ----------------
fam(name="an_four_lepton_mass", capability="an_4l", difficulty="hard", rtol=1e-3, fns=["mean_four_lepton_mass", "avg_m4l", "m4l_mean"],
    sig="{fn}(path)",
    desc="ZZ / H->ZZ: using uproot, awkward and vector, over events with at least four leptons, `{fn}(path)` builds the four leading leptons' 4-vectors from (lep_pt, lep_eta, lep_phi, E=lep_e) and returns the mean invariant mass of their sum (m_4l), in GeV, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD +
        "    a = a[a['lep_n'] >= 4]\n"
        "    L = ak.zip({'pt': a['lep_pt'], 'eta': a['lep_eta'], 'phi': a['lep_phi'], 'E': a['lep_e']}, with_name='Momentum4D')\n"
        "    tot = L[:, 0] + L[:, 1] + L[:, 2] + L[:, 3]\n"
        "    return float(ak.mean(tot.mass))\n")

# ---------------- single-top / ttbar (jets, reco W->jj) ----------------
fam(name="an_njet4", capability="an_top", difficulty="easy", fns=["n_fourjet_events", "count_ge4_jets", "n_ge4jet"],
    sig="{fn}(path)",
    desc="ttbar: using uproot and awkward, `{fn}(path)` returns the number of events (int) with at least four jets (jet_n >= 4).",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    return int(ak.sum(a['jet_n'] >= 4))\n")

fam(name="an_reco_w_jj", capability="an_top", difficulty="hard", rtol=1e-3, fns=["mean_dijet_mass", "avg_w_candidate_mass", "dijet_mass_mean"],
    sig="{fn}(path)",
    desc="ttbar hadronic W: using uproot, awkward and vector, over events with at least two jets, `{fn}(path)` builds the two leading jets' 4-vectors from (jet_pt, jet_eta, jet_phi, E=jet_e) and returns the mean invariant mass of the leading dijet system (a W->jj candidate), in GeV, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD +
        "    a = a[a['jet_n'] >= 2]\n"
        "    J = ak.zip({'pt': a['jet_pt'], 'eta': a['jet_eta'], 'phi': a['jet_phi'], 'E': a['jet_e']}, with_name='Momentum4D')\n"
        "    return float(ak.mean((J[:, 0] + J[:, 1]).mass))\n")

# ---------------- HELD-OUT generalization tasks (never trained): new questions on the new objects ----------------
genfam(name="an_tau_lead_pt", capability="an_gen", difficulty="medium", rtol=1e-3, fns=["mean_lead_tau_pt", "avg_leading_tau_pt", "lead_tau_pt_mean"],
    sig="{fn}(path)",
    desc="Using uproot and awkward, over events with at least one tau (tau_n >= 1), `{fn}(path)` returns the mean transverse momentum (tau_pt) of the leading tau, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    a = a[a['tau_n'] >= 1]\n    return float(ak.mean(a['tau_pt'][:, 0]))\n")

genfam(name="an_largeR_lead_eta", capability="an_gen", difficulty="medium", rtol=1e-3, fns=["mean_largeR_abs_eta", "avg_leading_largeRjet_abs_eta", "largeR_abs_eta_mean"],
    sig="{fn}(path)",
    desc="Using uproot and awkward, over events with at least one large-R jet (largeRJet_n >= 1), `{fn}(path)` returns the mean absolute pseudorapidity |largeRJet_eta| of the leading large-R jet, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    a = a[a['largeRJet_n'] >= 1]\n    return float(ak.mean(abs(a['largeRJet_eta'][:, 0])))\n")

genfam(name="an_third_lep_pt", capability="an_gen", difficulty="medium", rtol=1e-3, fns=["mean_third_lep_pt", "avg_third_lepton_pt", "third_lep_pt_mean"],
    sig="{fn}(path)",
    desc="Using uproot and awkward, over events with at least three leptons (lep_n >= 3), `{fn}(path)` returns the mean transverse momentum (lep_pt) of the THIRD lepton (index 2), as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    a = a[a['lep_n'] >= 3]\n    return float(ak.mean(a['lep_pt'][:, 2]))\n")

genfam(name="an_four_lepton_pt", capability="an_gen", difficulty="hard", rtol=1e-3, fns=["mean_four_lepton_pt", "avg_4l_system_pt", "four_lepton_pt_mean"],
    sig="{fn}(path)",
    desc="Using uproot, awkward and vector, over events with at least four leptons, `{fn}(path)` builds the four leading leptons' 4-vectors from (lep_pt, lep_eta, lep_phi, E=lep_e) and returns the mean transverse momentum (.pt) of their vector sum (the 4-lepton system), as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD +
        "    a = a[a['lep_n'] >= 4]\n"
        "    L = ak.zip({'pt': a['lep_pt'], 'eta': a['lep_eta'], 'phi': a['lep_phi'], 'E': a['lep_e']}, with_name='Momentum4D')\n"
        "    return float(ak.mean((L[:, 0] + L[:, 1] + L[:, 2] + L[:, 3]).pt))\n")

genfam(name="an_ht_plus_met", capability="an_gen", difficulty="medium", rtol=1e-3, fns=["mean_ht_plus_met", "avg_jetht_plus_met", "ht_met_mean"],
    sig="{fn}(path)",
    desc="Using uproot and awkward, over events with at least one jet, `{fn}(path)` returns the mean of (HT + met), where HT is the per-event scalar sum of jet_pt, as a float.",
    src=lambda p: f"def {p['fn']}(path):\n" + _LD + "    a = a[a['jet_n'] >= 1]\n    return float(ak.mean(ak.sum(a['jet_pt'], axis=1) + a['met']))\n")

def names(): return [f["name"] for f in ANALYSES]
