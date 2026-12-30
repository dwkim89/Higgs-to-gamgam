"""Tier-2 pyROOT probe families: the native ROOT API (TH1, TLorentzVector, TF1) that legacy ATLAS code
uses -- distinct from Tier-1's Python-native equivalents (hist/vector/pyhf). Same code-task shape as
families.py (reference + hidden-case generator, graded by execution), but the reference and the grader
must run where ROOT is importable (the rootproject/root container), not the GPU/nemo container. All seen=False
(OOD: never trained unless ROOT=1 training is added). capability tags prefixed root_.
"""
import random
ROOT_FAMS = []
def fam(**k): ROOT_FAMS.append(k)
rf = lambda r, a, b, n=3: round(r.uniform(a, b), n)

# ---------------- TH1 (histograms) ----------------
fam(name="root_th1", capability="root_hist", difficulty="medium", seen=False,
    fns=["fill_hist", "th1_contents", "hist_bins"], sig="{fn}(values, nbins, lo, hi)",
    desc="Using pyROOT (import ROOT), `{fn}(values, nbins, lo, hi)` fills a TH1F with `nbins` bins over [lo, hi] with the given values and returns the per-bin contents (bins 1..nbins) as a list of floats.",
    src=lambda p: ("import ROOT\n"
                   f"def {p['fn']}(values, nbins, lo, hi):\n"
                   "    h = ROOT.TH1F('h', 'h', nbins, lo, hi)\n"
                   "    for v in values: h.Fill(v)\n"
                   "    return [h.GetBinContent(i) for i in range(1, nbins + 1)]\n"),
    args=lambda r: repr(([rf(r, 100, 160, 1) for _ in range(30)], r.choice([6, 12]), 100, 160)))

# ---------------- TLorentzVector (kinematics) ----------------
fam(name="root_lorentz2", capability="root_vector", difficulty="medium", seen=False, rtol=1e-4,
    fns=["inv_mass", "two_body_mass", "m_pair"], sig="{fn}(pt1, eta1, phi1, m1, pt2, eta2, phi2, m2)",
    desc="Using pyROOT (import ROOT) and TLorentzVector (SetPtEtaPhiM), `{fn}(pt1, eta1, phi1, m1, pt2, eta2, phi2, m2)` returns the invariant mass of the two-particle system.",
    src=lambda p: ("import ROOT\n"
                   f"def {p['fn']}(pt1, eta1, phi1, m1, pt2, eta2, phi2, m2):\n"
                   "    a = ROOT.TLorentzVector(); a.SetPtEtaPhiM(pt1, eta1, phi1, m1)\n"
                   "    b = ROOT.TLorentzVector(); b.SetPtEtaPhiM(pt2, eta2, phi2, m2)\n"
                   "    return (a + b).M()\n"),
    args=lambda r: repr((rf(r,20,80,1), rf(r,-2,2,2), rf(r,-3,3,2), rf(r,0,0.2,3), rf(r,20,80,1), rf(r,-2,2,2), rf(r,-3,3,2), rf(r,0,0.2,3))))
fam(name="root_lorentz4", capability="root_vector", difficulty="hard", seen=False, rtol=1e-4,
    fns=["four_lepton_mass", "m4l_root", "mass_of_four"], sig="{fn}(leptons)",
    desc="Using pyROOT (import ROOT) and TLorentzVector, `{fn}(leptons)` takes a list of four (pt, eta, phi, mass) tuples and returns the invariant mass of their sum.",
    src=lambda p: ("import ROOT\n"
                   f"def {p['fn']}(leptons):\n"
                   "    tot = ROOT.TLorentzVector()\n"
                   "    for pt, eta, phi, m in leptons:\n"
                   "        v = ROOT.TLorentzVector(); v.SetPtEtaPhiM(pt, eta, phi, m); tot += v\n"
                   "    return tot.M()\n"),
    args=lambda r: "(" + repr([(rf(r,10,60,1), rf(r,-2.4,2.4,2), rf(r,-3,3,2), round(r.choice([0.000511,0.1057]),4)) for _ in range(4)]) + ",)")

# ---------------- TF1 (functions / fits) ----------------
fam(name="root_tf1_eval", capability="root_func", difficulty="easy", seen=False, rtol=1e-4,
    fns=["eval_poly", "tf1_value", "poly_at"], sig="{fn}(x, a, b, c)",
    desc="Using pyROOT (import ROOT) and TF1 with the formula '[0]+[1]*x+[2]*x*x', `{fn}(x, a, b, c)` sets parameters (a, b, c) and returns the function value at x.",
    src=lambda p: ("import ROOT\n"
                   f"def {p['fn']}(x, a, b, c):\n"
                   "    f = ROOT.TF1('f', '[0]+[1]*x+[2]*x*x', -100, 100)\n"
                   "    f.SetParameters(a, b, c)\n"
                   "    return f.Eval(x)\n"),
    args=lambda r: repr((rf(r,-10,10,2), rf(r,-5,5,2), rf(r,-5,5,2), rf(r,-2,2,2))))
fam(name="root_tf1_integral", capability="root_func", difficulty="hard", seen=False, rtol=2e-3,
    fns=["gaus_integral", "tf1_integral", "area_gaus"], sig="{fn}(norm, mean, sigma, lo, hi)",
    desc="Using pyROOT (import ROOT) and TF1 with 'gaus' (parameters norm, mean, sigma), `{fn}(norm, mean, sigma, lo, hi)` returns the integral of the Gaussian between lo and hi.",
    src=lambda p: ("import ROOT\n"
                   f"def {p['fn']}(norm, mean, sigma, lo, hi):\n"
                   "    f = ROOT.TF1('f', 'gaus', lo - 10, hi + 10)\n"
                   "    f.SetParameters(norm, mean, sigma)\n"
                   "    return f.Integral(lo, hi)\n"),
    args=lambda r: repr((rf(r,1,10,2), rf(r,120,130,2), rf(r,1,3,2), 115.0, 135.0)))

def names(): return [f["name"] for f in ROOT_FAMS]
