"""Tier-1 capability-probe families: real HEP Python stack (awkward, kinematics/vector, numpy/hist,
scipy/iminuit fitting, pyhf). Each family yields code tasks graded by execution against hidden cases
(lora/common.grade, kind='code'), exactly like gen_data.py's code_fam -- so these graders double as
future GRPO rewards. Tags: capability, difficulty, seen (True if v15 was trained on something similar).
"""
import random

# A family: name, capability, difficulty, seen, sig (signature shown to the model), fns (acceptable names),
# desc (what the function must do), src(p)->reference code, args(r)->repr-string of one test-arg tuple, rtol.
FAMS = []
def fam(**k): FAMS.append(k)
rf = lambda r, a, b, n=3: round(r.uniform(a, b), n)
def jag(r, lo=0, hi=4, vlo=10, vhi=90):  # a repr of a jagged list-of-lists of floats
    return repr([[rf(r, vlo, vhi, 1) for _ in range(r.randint(lo, hi))] for _ in range(8)])

# ---------------- awkward ----------------
fam(name="aw_mask", capability="awkward", difficulty="medium", seen=True, fns=["two_photon_mask", "diphoton_sel", "exactly_two"],
    sig="{fn}(photon_pt)",
    desc="Using awkward (imported as ak), `{fn}(photon_pt)` takes a jagged array of per-event photon pT and returns a boolean mask: True only for events with exactly two photons whose leading pT > {a} and subleading pT > {b}. Events with fewer photons must be False (not None).",
    const=lambda r: (lambda c: dict(a=c[0], b=c[1]))(r.choice([(35, 25), (40, 30), (50, 30), (30, 20)])),
    src=lambda p: f"import awkward as ak\ndef {p['fn']}(photon_pt):\n    two = ak.num(photon_pt) == 2\n    pt = ak.fill_none(ak.pad_none(photon_pt, 2, clip=True), -1.0)\n    return two & (pt[:, 0] > {p['a']}) & (pt[:, 1] > {p['b']})\n",
    args=lambda r: "(ak.Array(" + jag(r) + "),)")
fam(name="aw_count_above", capability="awkward", difficulty="easy", seen=True, fns=["n_above", "count_hard", "n_passing"],
    sig="{fn}(photon_pt)",
    desc="Using awkward (ak), `{fn}(photon_pt)` returns, per event, how many photons have pT > {t}.",
    const=lambda r: dict(t=r.choice([25, 30, 35, 40, 50])),
    src=lambda p: f"import awkward as ak\ndef {p['fn']}(photon_pt):\n    return ak.sum(photon_pt > {p['t']}, axis=1)\n",
    args=lambda r: "(ak.Array(" + jag(r) + "),)")
fam(name="aw_deltar", capability="awkward", difficulty="hard", seen=False, fns=["lead_deltar", "dr_leading_two", "delta_r12"],
    sig="{fn}(eta, phi)", rtol=1e-4,
    desc="Using awkward (ak) and numpy (np), `{fn}(eta, phi)` takes two jagged arrays (per-event lepton eta and phi) and returns, per event, the deltaR = sqrt(deta^2 + dphi^2) between the first two leptons, with dphi wrapped into (-pi, pi]. Events with fewer than two leptons get -1.0.",
    src=lambda p: ("import awkward as ak, numpy as np\n"
                   f"def {p['fn']}(eta, phi):\n"
                   "    eta = ak.pad_none(eta, 2); phi = ak.pad_none(phi, 2)\n"
                   "    deta = eta[:, 0] - eta[:, 1]\n"
                   "    dphi = (phi[:, 0] - phi[:, 1] + np.pi) % (2*np.pi) - np.pi\n"
                   "    return ak.fill_none(np.sqrt(deta**2 + dphi**2), -1.0)\n"),
    args=lambda r: "(ak.Array(" + repr([[rf(r,-2.5,2.5,2) for _ in range(r.randint(0,4))] for _ in range(8)]) + "), ak.Array(" + repr([[rf(r,-3.1,3.1,2) for _ in range(4)][:n] for n in [r.randint(0,4) for _ in range(8)]]) + "))")

# ---------------- kinematics / vector ----------------
fam(name="vec_mass2", capability="vector", difficulty="medium", seen=True, fns=["inv_mass2", "pair_mass", "m_ll"],
    sig="{fn}(pt1, eta1, phi1, m1, pt2, eta2, phi2, m2)", rtol=1e-4,
    desc="Using the `vector` package, `{fn}(pt1, eta1, phi1, m1, pt2, eta2, phi2, m2)` returns the invariant mass of two particles given (pT, eta, phi, mass) each.",
    src=lambda p: ("import vector\n"
                   f"def {p['fn']}(pt1, eta1, phi1, m1, pt2, eta2, phi2, m2):\n"
                   "    a = vector.obj(pt=pt1, eta=eta1, phi=phi1, mass=m1)\n"
                   "    b = vector.obj(pt=pt2, eta=eta2, phi=phi2, mass=m2)\n"
                   "    return (a + b).mass\n"),
    args=lambda r: repr((rf(r,20,80,1), rf(r,-2,2,2), rf(r,-3,3,2), rf(r,0,0.2,3), rf(r,20,80,1), rf(r,-2,2,2), rf(r,-3,3,2), rf(r,0,0.2,3))))
fam(name="vec_mass4", capability="vector", difficulty="hard", seen=False, fns=["four_lepton_mass", "m_4l", "mass_of_four"],
    sig="{fn}(leptons)", rtol=1e-4,
    desc="Using the `vector` package, `{fn}(leptons)` takes a list of four (pt, eta, phi, mass) tuples and returns the invariant mass of their sum (the 4-lepton mass).",
    src=lambda p: ("import vector\n"
                   f"def {p['fn']}(leptons):\n"
                   "    tot = vector.obj(px=0.0, py=0.0, pz=0.0, E=0.0)\n"
                   "    for pt, eta, phi, m in leptons:\n"
                   "        tot = tot + vector.obj(pt=pt, eta=eta, phi=phi, mass=m)\n"
                   "    return tot.mass\n"),
    args=lambda r: "(" + repr([(rf(r,10,60,1), rf(r,-2.4,2.4,2), rf(r,-3,3,2), round(r.choice([0.000511,0.1057]),4)) for _ in range(4)]) + ",)")
fam(name="kin_deltar", capability="kinematics", difficulty="easy", seen=True, fns=["delta_r", "dr", "angular_sep"],
    sig="{fn}(eta1, phi1, eta2, phi2)", rtol=1e-4,
    desc="`{fn}(eta1, phi1, eta2, phi2)` returns deltaR = sqrt(deta^2 + dphi^2) with dphi wrapped into (-pi, pi].",
    src=lambda p: ("import math\n"
                   f"def {p['fn']}(eta1, phi1, eta2, phi2):\n"
                   "    dphi = (phi1 - phi2 + math.pi) % (2*math.pi) - math.pi\n"
                   "    return math.sqrt((eta1 - eta2)**2 + dphi**2)\n"),
    args=lambda r: repr((rf(r,-2.5,2.5,2), rf(r,-3.1,3.1,2), rf(r,-2.5,2.5,2), rf(r,-3.1,3.1,2))))

# ---------------- histogram / numpy ----------------
fam(name="hist_counts", capability="hist", difficulty="medium", seen=True, fns=["hist_counts", "bin_counts", "count_bins"],
    sig="{fn}(values, lo, hi, width)",
    desc="Using numpy (np), `{fn}(values, lo, hi, width)` returns the histogram counts (as a list) for bins np.arange(lo, hi + width/2, width).",
    src=lambda p: f"import numpy as np\ndef {p['fn']}(values, lo, hi, width):\n    counts, _ = np.histogram(values, bins=np.arange(lo, hi + width/2, width))\n    return counts.tolist()\n",
    args=lambda r: repr(([rf(r,100,160,1) for _ in range(40)], 105, 160, r.choice([2.5, 5]))))
fam(name="bin_centers", capability="hist", difficulty="easy", seen=False, fns=["bin_centers", "centers", "mid_points"],
    sig="{fn}(lo, hi, width)", rtol=1e-6,
    desc="Using numpy (np), `{fn}(lo, hi, width)` returns the list of bin centers for edges np.arange(lo, hi + width/2, width).",
    src=lambda p: f"import numpy as np\ndef {p['fn']}(lo, hi, width):\n    e = np.arange(lo, hi + width/2, width)\n    return ((e[:-1] + e[1:]) / 2).tolist()\n",
    args=lambda r: repr((105, 160, r.choice([1, 2.5, 5]))))
fam(name="poisson_err", capability="hist", difficulty="easy", seen=False, fns=["poisson_errors", "bin_errors", "sqrt_n"],
    sig="{fn}(counts)", rtol=1e-6,
    desc="Using numpy (np), `{fn}(counts)` returns the per-bin Poisson uncertainties sqrt(count) as a list.",
    src=lambda p: f"import numpy as np\ndef {p['fn']}(counts):\n    return np.sqrt(np.asarray(counts, float)).tolist()\n",
    args=lambda r: repr(([r.randint(0, 5000) for _ in range(8)],)))

# ---------------- fitting (scipy / iminuit) ----------------
fam(name="fit_line", capability="fitting", difficulty="medium", seen=False, fns=["fit_line", "linear_fit", "fit_slope_intercept"],
    sig="{fn}(x, y)", rtol=2e-3,
    desc="Fit a straight line y = a*x + b to the points and return [a, b]. You may use numpy, scipy, or iminuit.",
    src=lambda p: ("import numpy as np\n"
                   f"def {p['fn']}(x, y):\n"
                   "    a, b = np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)\n"
                   "    return [float(a), float(b)]\n"),
    args=lambda r: (lambda a, b, xs: repr((xs, [round(a*x + b, 6) for x in xs])))(rf(r,-5,5,2), rf(r,-20,20,2), [float(v) for v in range(0, 10)]))
fam(name="fit_gauss", capability="fitting", difficulty="hard", seen=False, fns=["fit_gaussian", "gauss_fit", "fit_peak"],
    sig="{fn}(x, y)", rtol=3e-3,
    desc="Fit a Gaussian A*exp(-(x-mu)^2/(2 sigma^2)) to the points (x, y) and return [mu, sigma] (sigma positive). Use scipy.optimize.curve_fit (or iminuit).",
    src=lambda p: ("import numpy as np\nfrom scipy.optimize import curve_fit\n"
                   f"def {p['fn']}(x, y):\n"
                   "    x = np.asarray(x, float); y = np.asarray(y, float)\n"
                   "    g = lambda x, A, mu, s: A*np.exp(-(x - mu)**2 / (2*s**2))\n"
                   "    p, _ = curve_fit(g, x, y, p0=[float(max(y)), float(x[np.argmax(y)]), 1.0], maxfev=10000)\n"
                   "    return [float(p[1]), float(abs(p[2]))]\n"),
    args=lambda r: (lambda A, mu, s, xs: repr((xs, [round(A*2.718281828**(-(x-mu)**2/(2*s**2)), 6) for x in xs])))(
        rf(r,50,200,1), rf(r,122,128,2), rf(r,1.0,2.5,2), [float(v) for v in range(118, 133)]))

# ---------------- pyhf (HistFactory stats) ----------------
fam(name="pyhf_model", capability="pyhf", difficulty="medium", seen=False, fns=["expected_sb", "model_expected", "sb_yield"],
    sig="{fn}(s, b)", rtol=1e-4,
    desc="Using pyhf, build a single-bin uncorrelated-background model with signal yield s, background b and background uncertainty 10% of b, then return the expected data (as a list) at signal strength mu=1 and nuisance=1. (Hint: pyhf.simplemodels.uncorrelated_background then model.expected_actualdata.)",
    src=lambda p: ("import pyhf\n"
                   f"def {p['fn']}(s, b):\n"
                   "    model = pyhf.simplemodels.uncorrelated_background(signal=[s], bkg=[b], bkg_uncertainty=[max(0.1*b, 1e-3)])\n"
                   "    return list(model.expected_actualdata([1.0, 1.0]))\n"),
    args=lambda r: repr((rf(r,5,80,1), rf(r,50,2000,1))))

def names():  # for tagging / coverage
    return [f["name"] for f in FAMS]
