"""Build leak-controlled datasets in lora/data/: train.jsonl, test_id.jsonl, test_ood.jsonl, leak.json.
Split rules (see REPORT):
  * OOD families (stats: Asimov, mu, ndf, chi2-verdict; code: awkward mask, polyfit) never appear in train.
  * ID families: test uses a phrasing template never used in train, and parameter draws that are disjoint from train.
  * every row is graded automatically (numeric / label / keywords / executed code with hidden cases)."""
import json, math, pathlib, random, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import grade, HARN, RUN
import os
import numpy as np, awkward as ak

FAM = {}
def reg(name, cat, diff, phr, sample, solve, ood=False, retain=False):  # retain: test-only general task, measures forgetting
    FAM[name] = dict(cat=cat, diff=diff, phr=phr, sample=sample, solve=solve, ood=ood, retain=retain)
g4 = lambda x: f"{x:.4g}"
U = random.Random

# ---------------- stats / validation ----------------
reg("sig_simple", "stats", "easy",
    ["A search region has {s} signal and {b} background events. What is the simple significance s/sqrt(b)?",
     "Compute Z = s/sqrt(b) for s = {s} and b = {b}.",
     "With a signal yield of {s} on top of {b} background events, estimate the significance as s over root b."],
    lambda r: dict(s=r.randint(20, 500), b=r.randrange(1000, 30001, 100)),
    lambda p: (f"Z = s/sqrt(b) = {p['s']}/sqrt({p['b']}) = {g4(p['s']/math.sqrt(p['b']))}.\nFinal answer: {g4(p['s']/math.sqrt(p['b']))}",
               dict(kind="nums", vals=[p['s']/math.sqrt(p['b'])])))
reg("sig_asimov", "stats", "hard",
    ["Use the Asimov formula Z = sqrt(2((s+b)ln(1+s/b) - s)) with s = {s} and b = {b}. What is Z?",
     "Median discovery significance (Asimov) for {s} signal and {b} background events?",
     "Compute the profile-likelihood Asimov significance for s = {s}, b = {b}."],
    lambda r: dict(s=r.randint(10, 300), b=r.randrange(500, 20001, 100)),
    lambda p: (lambda z: (f"Z = sqrt(2((s+b)ln(1+s/b) - s)) with s+b = {p['s']+p['b']}, ln(1+s/b) = {g4(math.log(1+p['s']/p['b']))}, giving Z = {g4(z)}.\nFinal answer: {g4(z)}", dict(kind="nums", vals=[z])))(
        math.sqrt(2*((p['s']+p['b'])*math.log(1+p['s']/p['b'])-p['s']))), ood=True)
reg("redchi2", "stats", "easy",
    ["A fit has chi2 = {c} for {n} degrees of freedom. What is chi2/ndf?",
     "Give the reduced chi-square when chi2 = {c} and ndf = {n}.",
     "chi2 is {c} and the number of degrees of freedom is {n}; what is the reduced chi2?"],
    lambda r: dict(c=round(r.uniform(20, 90), 1), n=r.randint(25, 60)),
    lambda p: (f"chi2/ndf = {p['c']}/{p['n']} = {g4(p['c']/p['n'])}.\nFinal answer: {g4(p['c']/p['n'])}", dict(kind="nums", vals=[p['c']/p['n']])))
reg("pull", "stats", "easy",
    ["In a mass bin the data have {d} events and the fitted background is {b}. What is the pull (d-b)/sqrt(b)?",
     "Compute the pull for data = {d} and background = {b} using sqrt(b) as the uncertainty.",
     "Bin content {d}, background expectation {b}: what is (data - bkg)/sqrt(bkg)?"],
    lambda r: (lambda b: dict(b=b, d=b + int(r.gauss(0, 1.5) * math.sqrt(b))))(r.randint(500, 20000)),
    lambda p: (f"pull = ({p['d']} - {p['b']})/sqrt({p['b']}) = {g4((p['d']-p['b'])/math.sqrt(p['b']))}.\nFinal answer: {g4((p['d']-p['b'])/math.sqrt(p['b']))}",
               dict(kind="nums", vals=[(p['d']-p['b'])/math.sqrt(p['b'])], rtol=0.03)))
reg("pvalue", "stats", "medium",
    ["What is the one-sided p-value for a {z} sigma excess?",
     "Convert a local significance of Z = {z} into a one-sided p-value.",
     "Give the p0 corresponding to {z} standard deviations (one-sided Gaussian tail)."],
    lambda r: dict(z=round(r.uniform(1, 6), 2)),
    lambda p: (lambda pv: (f"p = 0.5*erfc(Z/sqrt(2)) with Z = {p['z']} gives p = {pv:.3g}.\nFinal answer: {pv:.3g}", dict(kind="log10", val=math.log10(pv))))(0.5*math.erfc(p['z']/math.sqrt(2))))
reg("mu", "stats", "medium",
    ["A fit finds {n} signal events with uncertainty {dn}; the SM expects {e}. What is the signal strength mu and its uncertainty?",
     "Fitted yield {n} +/- {dn}, SM prediction {e}. Report mu = N/N_exp and its uncertainty.",
     "Given N_fit = {n} +/- {dn} and N_SM = {e}, compute mu +/- dmu."],
    lambda r: (lambda e: dict(e=e, n=int(e*r.uniform(0.6, 1.4)), dn=r.randint(50, 300)))(r.randrange(300, 2000, 10)),
    lambda p: (f"mu = {p['n']}/{p['e']} = {g4(p['n']/p['e'])}, dmu = {p['dn']}/{p['e']} = {g4(p['dn']/p['e'])}.\nFinal answer: mu = {g4(p['n']/p['e'])} +/- {g4(p['dn']/p['e'])}",
               dict(kind="nums", vals=[p['n']/p['e'], p['dn']/p['e']])), ood=True)
reg("fakes", "stats", "easy",
    ["The diphoton MC is {r} of the data in the sidebands. What percentage of the data is not diphoton (fakes)?",
     "MC/data in the sidebands = {r}. What is the fake fraction in percent?",
     "If simulated prompt diphotons make up {r} of the sideband data, what fraction (in %) is jet fakes?"],
    lambda r: dict(r=round(r.uniform(0.6, 0.95), 3)),
    lambda p: (f"fakes = 1 - {p['r']} = {g4(1-p['r'])} = {g4(100*(1-p['r']))}%.\nFinal answer: {g4(100*(1-p['r']))}", dict(kind="nums", vals=[100*(1-p['r'])])))
reg("lumi_scale", "stats", "easy",
    ["{n} events are selected in {l1} fb^-1. How many are expected in {l2} fb^-1?",
     "Scale a yield of {n} events from {l1} fb^-1 to {l2} fb^-1.",
     "A selection keeps {n} events at an integrated luminosity of {l1} fb^-1; predict the yield at {l2} fb^-1."],
    lambda r: dict(n=r.randint(100, 50000), l1=round(r.uniform(3, 40), 1), l2=round(r.uniform(41, 140), 1)),
    lambda p: (f"N2 = {p['n']} * {p['l2']}/{p['l1']} = {g4(p['n']*p['l2']/p['l1'])}.\nFinal answer: {g4(p['n']*p['l2']/p['l1'])}", dict(kind="nums", vals=[p['n']*p['l2']/p['l1']])))
reg("expected", "stats", "medium",
    ["A process has cross-section {x} pb, luminosity {l} fb^-1 and selection efficiency {e}. How many events are expected?",
     "Expected yield for sigma = {x} pb, L = {l} fb^-1, efficiency {e}?",
     "Compute N = sigma * L * eff with sigma = {x} pb, L = {l} fb^-1 and eff = {e} (mind the units)."],
    lambda r: dict(x=round(r.uniform(0.01, 50), 3), l=round(r.uniform(5, 140), 1), e=round(r.uniform(0.1, 0.8), 2)),
    lambda p: (f"1 pb = 1000 fb, so N = {p['x']}*1000*{p['l']}*{p['e']} = {g4(p['x']*1000*p['l']*p['e'])}.\nFinal answer: {g4(p['x']*1000*p['l']*p['e'])}", dict(kind="nums", vals=[p['x']*1000*p['l']*p['e']])))
reg("ndf", "stats", "medium",
    ["A histogram has {nb} bins and is fitted with a polynomial of order {o} plus a Gaussian whose mean is fixed (amplitude and width free). How many degrees of freedom?",
     "Fit {nb} bins with an order-{o} polynomial and a Gaussian with fixed mean: what is ndf?",
     "ndf for {nb} bins, polynomial order {o}, plus a Gaussian signal with free amplitude and width and a fixed mean?"],
    lambda r: dict(nb=r.randint(30, 120), o=r.randint(2, 5)),
    lambda p: (f"Free parameters: {p['o']+1} polynomial + 2 Gaussian = {p['o']+3}. ndf = {p['nb']} - {p['o']+3} = {p['nb']-p['o']-3}.\nFinal answer: {p['nb']-p['o']-3}", dict(kind="nums", vals=[p['nb']-p['o']-3])), ood=True)
reg("fwhm", "stats", "easy",
    ["The signal Gaussian has sigma = {s} GeV. What is its FWHM?",
     "Convert a Gaussian width of {s} GeV into FWHM.",
     "What full width at half maximum corresponds to sigma = {s} GeV?"],
    lambda r: dict(s=round(r.uniform(0.8, 3.5), 2)),
    lambda p: (f"FWHM = 2.3548*sigma = 2.3548*{p['s']} = {g4(2.3548*p['s'])} GeV.\nFinal answer: {g4(2.3548*p['s'])}", dict(kind="nums", vals=[2.3548*p['s']])))
def _lab(z): return "inconclusive" if z < 3 else ("evidence" if z < 5 else "observation")
reg("z_label", "stats", "easy",
    ["An excess has local significance {z} sigma. In particle physics convention is it inconclusive, evidence or observation?",
     "Classify a {z} sigma excess as inconclusive (<3 sigma), evidence (3-5 sigma) or observation (>=5 sigma).",
     "Does a significance of {z} sigma count as inconclusive, evidence, or observation?"],
    lambda r: dict(z=round(r.uniform(0.5, 8), 1)),
    lambda p: (f"Thresholds: 3 sigma evidence, 5 sigma observation. {p['z']} sigma is {_lab(p['z'])}.\nFinal answer: {_lab(p['z'])}",
               dict(kind="choice", options=["inconclusive", "evidence", "observation"], correct=_lab(p['z']))))
def _fit(r): return "overfit" if r < 0.7 else ("good fit" if r <= 1.3 else "poor fit")
reg("chi2_verdict", "stats", "medium",
    ["A background fit gives chi2/ndf = {r}. Is it a good fit, a poor fit, or an overfit (errors overestimated)?",
     "Interpret chi2/ndf = {r}: good fit, poor fit or overfit? Take 0.7-1.3 as acceptable.",
     "Validation check: reduced chi2 is {r}. Answer good fit, poor fit or overfit."],
    lambda r: dict(r=round(r.uniform(0.3, 2.5), 2)),
    lambda p: (f"Acceptable range is about 0.7-1.3, so {p['r']} indicates a {_fit(p['r'])}.\nFinal answer: {_fit(p['r'])}",
               dict(kind="choice", options=["good fit", "poor fit", "overfit"], correct=_fit(p['r']))), ood=True)

# ---------------- physics ----------------
def _mgg(p): return math.sqrt(2*p['pt1']*p['pt2']*(math.cosh(p['e1']-p['e2'])-math.cos(p['f1']-p['f2'])))
reg("mgg", "physics", "medium",
    ["Two photons have pT = {pt1} and {pt2} GeV, eta = {e1} and {e2}, phi = {f1} and {f2}. Compute the invariant mass (massless photons).",
     "Diphoton mass for (pT, eta, phi) = ({pt1}, {e1}, {f1}) and ({pt2}, {e2}, {f2}) with pT in GeV?",
     "Use m^2 = 2 pT1 pT2 (cosh(d_eta) - cos(d_phi)) for photons 1: ({pt1}, {e1}, {f1}) and 2: ({pt2}, {e2}, {f2}). What is m in GeV?"],
    lambda r: (lambda a: dict(pt1=a, pt2=round(r.uniform(30, a), 1), e1=round(r.uniform(-2, 2), 2), e2=round(r.uniform(-2, 2), 2), f1=round(r.uniform(-3, 3), 2), f2=round(r.uniform(-3, 3), 2)))(round(r.uniform(40, 120), 1)),
    lambda p: (f"d_eta = {g4(p['e1']-p['e2'])}, d_phi = {g4(p['f1']-p['f2'])}, so m^2 = 2*{p['pt1']}*{p['pt2']}*(cosh(d_eta) - cos(d_phi)) and m = {g4(_mgg(p))} GeV.\nFinal answer: {g4(_mgg(p))}", dict(kind="nums", vals=[_mgg(p)])))
def _ptm(p): return "passes" if p['a']/p['m'] > 0.35 and p['b']/p['m'] > 0.25 else "fails"
reg("ptm_cut", "physics", "easy",
    ["Leading photon pT = {a} GeV, subleading {b} GeV, m_yy = {m} GeV. Does the event pass pT/m > 0.35 and > 0.25? Answer passes or fails.",
     "Check the relative pT cuts (0.35, 0.25) for pT = ({a}, {b}) GeV and m_yy = {m} GeV: passes or fails?",
     "Event with photon pT of {a} and {b} GeV and diphoton mass {m} GeV: does it pass or fail the pT/m selection of 0.35/0.25?"],
    lambda r: dict(a=round(r.uniform(30, 80), 1), b=round(r.uniform(25, 60), 1), m=r.randint(100, 150)),
    lambda p: (f"{p['a']}/{p['m']} = {g4(p['a']/p['m'])} and {p['b']}/{p['m']} = {g4(p['b']/p['m'])}, so the event {_ptm(p)}.\nFinal answer: {_ptm(p)}",
               dict(kind="choice", options=["passes", "fails"], correct=_ptm(p))))
def _cr(p): return "in the crack" if 1.37 < abs(p['e']) < 1.52 else "outside the crack"
reg("crack", "physics", "easy",
    ["A photon has eta = {e}. Is it in the barrel/endcap crack (1.37 < |eta| < 1.52)? Answer 'in the crack' or 'outside the crack'.",
     "Crack veto check for |eta| = {e}: in the crack or outside the crack?",
     "Is a photon at eta {e} removed by the 1.37-1.52 transition-region veto? Say in the crack or outside the crack."],
    lambda r: dict(e=round(r.choice([r.uniform(-2.4, 2.4), r.choice([-1, 1])*r.uniform(1.3, 1.6)]), 2)),
    lambda p: (f"|eta| = {abs(p['e'])}, the veto region is 1.37-1.52, so the photon is {_cr(p)}.\nFinal answer: {_cr(p)}",
               dict(kind="choice", options=["in the crack", "outside the crack"], correct=_cr(p))))

# ---------------- code generation (executed against hidden cases) ----------------
def code_fam(name, diff, phr, sample, src, argsgen, ood=False, cat="code", retain=False, rtol=None):
    def solve(p):
        s = src(p); r = U(p['seed']); ns = {"ak": ak, "np": np, "math": math}
        exec(s + "\n" + HARN, ns)
        cases = []
        for _ in range(4):
            a = argsgen(r, p); cases.append([a, repr(ns['norm'](eval(f"{p['fn']}(*{a})", ns)))])
        g = dict(kind="code", name=p['fn'], cases=cases)
        if rtol is not None: g["rtol"] = rtol   # looser tolerance for float-returning framework tasks
        return f"```python\n{s}\n```", g
    reg(name, cat, diff, phr, sample, solve, ood, retain)
rf = lambda r, a, b, n=2: round(r.uniform(a, b), n)
FN = lambda *names: (lambda r: r.choice(names))
code_fam("c_mgg", "medium",
    ["Write a Python function `{fn}(pt1, eta1, phi1, pt2, eta2, phi2)` returning the diphoton invariant mass of two massless photons, with pT given in {unit} and the result in GeV.",
     "Implement `{fn}(pt1, eta1, phi1, pt2, eta2, phi2)`: invariant mass in GeV for massless photons whose transverse momenta are in {unit}.",
     "Python: define `{fn}` taking (pt1, eta1, phi1, pt2, eta2, phi2) -- pT in {unit} -- and return m_gammagamma in GeV."],
    lambda r: dict(fn=FN("diphoton_mass", "m_gg", "invariant_mass_yy")(r), u=r.choice([1, 1000]), seed=r.randrange(10**6)),
    lambda p: f"import math\n\ndef {p['fn']}(pt1, eta1, phi1, pt2, eta2, phi2):\n    m = math.sqrt(2 * pt1 * pt2 * (math.cosh(eta1 - eta2) - math.cos(phi1 - phi2)))\n    return m{' / 1000' if p['u']==1000 else ''}\n",
    lambda r, p: repr((rf(r, 40, 90) * p['u'], rf(r, -2, 2), rf(r, -3, 3), rf(r, 30, 40) * p['u'], rf(r, -2, 2), rf(r, -3, 3))))
for fam_ in [FAM["c_mgg"]]: fam_["phr"] = [t.replace("{unit}", "{unitname}") for t in fam_["phr"]]
_old = FAM["c_mgg"]["sample"]
FAM["c_mgg"]["sample"] = lambda r: (lambda p: dict(p, unitname="GeV" if p['u'] == 1 else "MeV"))(_old(r))
code_fam("c_sig", "easy",
    ["Write a Python function `{fn}(s, b)` that returns the significance {what}.",
     "Implement `{fn}(s, b)` returning {what}.",
     "Define `{fn}` with arguments s (signal) and b (background) that computes the significance {what}."],
    lambda r: (lambda v: dict(fn=FN("significance", "zscore", "sig")(r), v=v, what=["s/sqrt(b)", "s/sqrt(s+b)"][v], seed=r.randrange(10**6)))(r.randint(0, 1)),
    lambda p: f"import math\n\ndef {p['fn']}(s, b):\n    return s / math.sqrt({['b', 's + b'][p['v']]})\n",
    lambda r, p: repr((rf(r, 5, 300, 1), rf(r, 100, 9000, 1))))
code_fam("c_ptm", "easy",
    ["Write `{fn}(pt1, pt2, m)` returning True if pt1/m > {c1} and pt2/m > {c2}, else False.",
     "Implement a Python function `{fn}(pt1, pt2, m)` that applies the relative pT cuts pt1/m > {c1} and pt2/m > {c2}.",
     "Define `{fn}` taking leading pT, subleading pT and the diphoton mass; return whether pt1/m exceeds {c1} and pt2/m exceeds {c2}."],
    lambda r: (lambda c: dict(fn=FN("passes_ptm", "rel_pt_cut", "ptm_ok")(r), c1=c[0], c2=c[1], seed=r.randrange(10**6)))(r.choice([(0.35, 0.25), (0.4, 0.3), (0.3, 0.2), (0.45, 0.25)])),
    lambda p: f"def {p['fn']}(pt1, pt2, m):\n    return pt1 / m > {p['c1']} and pt2 / m > {p['c2']}\n",
    lambda r, p: repr((rf(r, 25, 80, 1), rf(r, 20, 60, 1), rf(r, 100, 150, 1))))
code_fam("c_crack", "easy",
    ["Write `{fn}(eta)` returning True when {lo} < abs(eta) < {hi}.",
     "Implement the transition-region veto helper `{fn}(eta)`: True if the photon lies with {lo} < |eta| < {hi}.",
     "Python function `{fn}` of one argument eta that tells whether abs(eta) is strictly between {lo} and {hi}."],
    lambda r: (lambda c: dict(fn=FN("in_crack", "is_transition", "crack_region")(r), lo=c[0], hi=c[1], seed=r.randrange(10**6)))(r.choice([(1.37, 1.52), (1.4, 1.6), (1.37, 1.5), (1.3, 1.55)])),
    lambda p: f"def {p['fn']}(eta):\n    return {p['lo']} < abs(eta) < {p['hi']}\n",
    lambda r, p: repr((r.choice([rf(r, -2.4, 2.4), rf(r, -1.6, -1.3), rf(r, 1.3, 1.6)]),)))
code_fam("c_hist", "medium",
    ["Write `{fn}(values, lo, hi, width)` that returns the histogram counts (as a list) using bins np.arange(lo, hi + width/2, width). Assume numpy is imported as np.",
     "Implement `{fn}(values, lo, hi, width)`: counts per bin of width `width` between lo and hi, built with np.histogram and bins np.arange(lo, hi + width/2, width); return a list.",
     "Python: `{fn}` should bin `values` into equal-width bins from lo to hi (bins = np.arange(lo, hi + width/2, width)) and return the counts as a plain list."],
    lambda r: dict(fn=FN("hist_counts", "bin_counts", "count_bins")(r), seed=r.randrange(10**6)),
    lambda p: f"import numpy as np\n\ndef {p['fn']}(values, lo, hi, width):\n    counts, _ = np.histogram(values, bins=np.arange(lo, hi + width / 2, width))\n    return counts.tolist()\n",
    lambda r, p: repr(([rf(r, 100, 165, 2) for _ in range(60)], 105, 160, r.choice([1, 2.5, 5]))))
code_fam("c_sideband", "medium",
    ["Write `{fn}(x, data, mc)` (equal-length lists) returning sum(data)/sum(mc) over bins with x < {a} or x > {b}, i.e. outside the signal window. Use numpy.",
     "Implement `{fn}(x, data, mc)`: the data/MC ratio of total yields in the sidebands (x < {a} or x > {b}).",
     "Python function `{fn}` computing a sideband normalisation factor: data summed over bins outside [{a}, {b}] divided by MC summed over the same bins; inputs are lists x, data, mc."],
    lambda r: (lambda w: dict(fn=FN("sideband_scale", "sb_norm", "norm_factor")(r), a=w[0], b=w[1], seed=r.randrange(10**6)))(r.choice([(120, 130), (122, 128), (118, 132), (121, 129)])),
    lambda p: f"import numpy as np\n\ndef {p['fn']}(x, data, mc):\n    x, data, mc = map(np.asarray, (x, data, mc))\n    sb = (x < {p['a']}) | (x > {p['b']})\n    return data[sb].sum() / mc[sb].sum()\n",
    lambda r, p: repr((list(range(105, 161)), [r.randint(900, 5000) for _ in range(56)], [r.randint(900, 5000) for _ in range(56)])))
code_fam("c_chi2", "medium",
    ["Write `{fn}(data, model, npar)` returning the reduced chi2 = sum((data-model)^2/{err}) / (len(data) - npar). Use numpy.",
     "Implement `{fn}(data, model, npar)`: reduced chi-square with the per-bin variance taken as {err}, divided by ndf = len(data) - npar.",
     "Python: `{fn}` computing chi2/ndf where each bin's variance is {err} and ndf = number of bins minus npar."],
    lambda r: dict(fn=FN("reduced_chi2", "chi2_ndf", "red_chi")(r), err=r.choice(["data", "model"]), seed=r.randrange(10**6)),
    lambda p: f"import numpy as np\n\ndef {p['fn']}(data, model, npar):\n    data, model = np.asarray(data, float), np.asarray(model, float)\n    chi2 = np.sum((data - model) ** 2 / {p['err']})\n    return chi2 / (len(data) - npar)\n",
    lambda r, p: (lambda m: repr(([int(v + r.gauss(0, v ** 0.5)) for v in m], m, r.randint(3, 6))))([r.randint(500, 5000) for _ in range(30)]))
code_fam("c_weight", "medium",
    ["Write `{fn}(ev, lumi_fb)` for a dict ev with keys mcWeight, sf_photon, sf_pileup, xsec (pb), kfac, filteff, sum_of_weights: return the product of mcWeight, sf_photon, sf_pileup, xsec, kfac and filteff times lumi_fb*1000, divided by sum_of_weights.",
     "Implement the MC event weight `{fn}(ev, lumi_fb)`: mcWeight*sf_photon*sf_pileup*xsec*kfac*filteff*lumi_fb*1000/sum_of_weights, reading each factor from the dict ev (xsec is in pb).",
     "Python function `{fn}` that takes the event dict ev and a luminosity in fb^-1 and returns the normalised weight (xsec in pb is converted to fb)."],
    lambda r: dict(fn=FN("event_weight", "mc_weight", "weight_of")(r), seed=r.randrange(10**6)),
    lambda p: f"def {p['fn']}(ev, lumi_fb):\n    w = ev['mcWeight'] * ev['sf_photon'] * ev['sf_pileup']\n    w *= ev['xsec'] * ev['kfac'] * ev['filteff']\n    return w * lumi_fb * 1000 / ev['sum_of_weights']\n",
    lambda r, p: repr(({"mcWeight": rf(r, 0.5, 2), "sf_photon": rf(r, 0.95, 1.05, 3), "sf_pileup": rf(r, 0.9, 1.1, 3), "xsec": rf(r, 0.1, 60, 3),
                        "kfac": rf(r, 1, 2, 3), "filteff": rf(r, 0.001, 1, 4), "sum_of_weights": rf(r, 1e5, 5e6, 1)}, rf(r, 3, 40, 1))))
code_fam("c_pull", "easy",
    ["Write `{fn}(data, bkg)` returning a list of per-bin pulls (data - bkg)/sqrt({e}). Use numpy.",
     "Implement `{fn}(data, bkg)` computing (data - bkg)/sqrt({e}) per bin and returning a list.",
     "Python function `{fn}` of two equal-length sequences giving bin-by-bin pulls with uncertainty sqrt({e})."],
    lambda r: dict(fn=FN("pulls", "bin_pulls", "residual_pull")(r), e=r.choice(["bkg", "data"]), seed=r.randrange(10**6)),
    lambda p: f"import numpy as np\n\ndef {p['fn']}(data, bkg):\n    data, bkg = np.asarray(data, float), np.asarray(bkg, float)\n    return ((data - bkg) / np.sqrt({p['e']})).tolist()\n",
    lambda r, p: repr(([r.randint(500, 4000) for _ in range(8)], [r.randint(500, 4000) for _ in range(8)])))
code_fam("c_awk", "hard",
    ["Using awkward, write `{fn}(photon_pt)` for a jagged array of photon pT per event: return a boolean mask of events with exactly two photons, leading pT > {a} and subleading pT > {b}.",
     "Implement `{fn}(photon_pt)` with awkward (imported as ak): per event, True only if there are exactly 2 photons and pt[0] > {a} and pt[1] > {b}; events with fewer photons must be False, not None.",
     "Python/awkward: define `{fn}` that selects events with exactly two photons where the first has pT above {a} and the second above {b}; return the boolean mask."],
    lambda r: (lambda t: dict(fn=FN("select_two_photons", "diphoton_mask", "two_photon_sel")(r), a=t[0], b=t[1], seed=r.randrange(10**6)))(r.choice([(35, 25), (40, 30), (50, 30), (30, 20)])),
    lambda p: f"import awkward as ak\n\ndef {p['fn']}(photon_pt):\n    two = ak.num(photon_pt) == 2\n    pt = ak.pad_none(photon_pt, 2)\n    mask = two & (pt[:, 0] > {p['a']}) & (pt[:, 1] > {p['b']})\n    return ak.fill_none(mask, False)\n",
    lambda r, p: "(ak.Array(" + repr([[rf(r, 15, 90, 1) for _ in range(r.randint(0, 4))] for _ in range(8)]) + "),)", ood=True)
code_fam("c_polyfit", "hard",
    ["Write `{fn}(x, y, order)` returning the list of polynomial coefficients (highest power first) from np.polyfit of y against (x - {c}). Assume numpy is imported as np.",
     "Implement `{fn}(x, y, order)`: shift x by {c} (use x - {c}), fit a polynomial of the given order with numpy and return the coefficients as a list.",
     "Python: `{fn}` fits a background polynomial to bin contents y at positions x, centred by subtracting {c}, and returns np.polyfit's coefficients as a list."],
    lambda r: dict(fn=FN("fit_poly_bkg", "poly_fit", "bkg_polynomial")(r), c=r.choice([125, 130, 120, 132.5]), seed=r.randrange(10**6)),
    lambda p: f"import numpy as np\n\ndef {p['fn']}(x, y, order):\n    xc = np.asarray(x, float) - {p['c']}\n    return np.polyfit(xc, np.asarray(y, float), order).tolist()\n",
    lambda r, p: (lambda xs: repr((xs, [round(9000 - 60 * (v - 105) + 0.5 * (v - 105) ** 2 + r.gauss(0, 30), 1) for v in xs], r.randint(2, 4))))([float(v) for v in range(105, 161, 2)]), ood=True)

# ---------------- v2 options (env flags, recorded in the run's config.json) ----------------
NUMERIC_AS_CODE = os.environ.get("NUMERIC_AS_CODE", "1") == "1"   # numeric answers = formula + python that prints the result
CODE_SIGNATURE = os.environ.get("CODE_SIGNATURE", "1") == "1"     # every code prompt states the full signature
AUGMENT = os.environ.get("AUGMENT", "1") == "1"                   # train prompts get random wrapper phrasings
def num(text, expr, kind="nums", rtol=0.02):
    v = eval(expr, {"math": math}); vals = list(v) if isinstance(v, tuple) else [v]
    g = dict(kind="log10", val=math.log10(vals[0])) if kind == "log10" else dict(kind="nums", vals=vals, rtol=rtol)
    return f"{text}\n```python\nimport math\nprint({expr})\n```", g
NUMERIC = {
 "sig_simple": lambda p: num("Z = s/sqrt(b).", f"{p['s']}/math.sqrt({p['b']})"),
 "sig_asimov": lambda p: num("Z = sqrt(2((s+b)ln(1+s/b) - s)).", f"math.sqrt(2*(({p['s']}+{p['b']})*math.log(1+{p['s']}/{p['b']})-{p['s']}))"),
 "redchi2": lambda p: num("chi2/ndf = chi2 divided by ndf.", f"{p['c']}/{p['n']}"),
 "pull": lambda p: num("pull = (d - b)/sqrt(b).", f"({p['d']}-{p['b']})/math.sqrt({p['b']})", rtol=0.03),
 "pvalue": lambda p: num("One-sided p = 0.5*erfc(Z/sqrt(2)).", f"0.5*math.erfc({p['z']}/math.sqrt(2))", kind="log10"),
 "mu": lambda p: num("mu = N_fit/N_SM and dmu = dN/N_SM.", f"({p['n']}/{p['e']}, {p['dn']}/{p['e']})"),
 "fakes": lambda p: num("Fake fraction = 1 - MC/data, in percent.", f"100*(1-{p['r']})"),
 "lumi_scale": lambda p: num("Yields scale linearly with luminosity: N2 = N1 * L2/L1.", f"{p['n']}*{p['l2']}/{p['l1']}"),
 "expected": lambda p: num("N = sigma * L * eff, with 1 pb = 1000 fb.", f"{p['x']}*1000*{p['l']}*{p['e']}"),
 "ndf": lambda p: num("Free parameters: (order+1) for the polynomial + 2 for the Gaussian; ndf = bins - free parameters.", f"{p['nb']}-({p['o']}+1)-2"),
 "fwhm": lambda p: num("FWHM = 2*sqrt(2 ln 2)*sigma = 2.3548*sigma.", f"2.3548*{p['s']}"),
 "mgg": lambda p: num("For massless photons m = sqrt(2 pT1 pT2 (cosh(d_eta) - cos(d_phi))).",
                      f"math.sqrt(2*{p['pt1']}*{p['pt2']}*(math.cosh({p['e1']}-({p['e2']}))-math.cos({p['f1']}-({p['f2']}))))"),
}
if NUMERIC_AS_CODE:
    for k, f in NUMERIC.items(): FAM[k]["solve"] = f
SIG = {"c_mgg": "pt1, eta1, phi1, pt2, eta2, phi2", "c_sig": "s, b", "c_ptm": "pt1, pt2, m", "c_crack": "eta", "c_hist": "values, lo, hi, width",
       "c_sideband": "x, data, mc", "c_chi2": "data, model, npar", "c_weight": "ev, lumi_fb", "c_pull": "data, bkg", "c_awk": "photon_pt", "c_polyfit": "x, y, order"}
if CODE_SIGNATURE:
    for k, a in SIG.items(): FAM[k]["phr"] = [t + " Signature: `{fn}(" + a + ")`." for t in FAM[k]["phr"]]
SYSTEM = os.environ.get("SYSTEM_PROMPT", "0") == "1"  # same system instruction for train, test and the base model
SYS = "You are an assistant for an ATLAS H->gamma gamma analysis. For any numeric answer, state the formula and give a Python block that prints the result."
EXTRA = os.environ.get("EXTRA_FAMILIES", "0") == "1"  # v4: unit conversions + basic awkward ops (training variety)
if EXTRA:
    U_ = [("MeV", "GeV", 1e-3), ("GeV", "MeV", 1e3), ("pb", "fb", 1e3), ("fb", "pb", 1e-3), ("nb", "pb", 1e3), ("TeV", "GeV", 1e3)]
    reg("units", "stats", "easy",
        ["Convert {x} {a} to {b}.", "How many {b} is {x} {a}?", "Express a value of {x} {a} in {b}."],
        lambda r: (lambda u: dict(x=round(r.uniform(0.01, 5e5), 2), a=u[0], b=u[1], f=u[2]))(r.choice(U_)),
        lambda p: num(f"1 {p['a']} = {p['f']:g} {p['b']}.", f"{p['x']}*{p['f']:g}"))
    def _awkcase(r, p): return "(ak.Array(" + repr([[rf(r, 15, 90, 1) for _ in range(r.randint(0, 4))] for _ in range(8)]) + "),)"
    code_fam("c_awk_num", "medium",
        ["Using awkward (ak), write `{fn}(photon_pt)` returning the number of photons in each event.",
         "Implement `{fn}(photon_pt)`: per-event photon multiplicity of a jagged awkward array.",
         "Python/awkward: `{fn}` counts the entries per event of the jagged array photon_pt."],
        lambda r: dict(fn=FN("n_photons", "photon_count", "count_per_event")(r), seed=r.randrange(10**6)),
        lambda p: f"import awkward as ak\n\ndef {p['fn']}(photon_pt):\n    return ak.num(photon_pt)\n", _awkcase)
    code_fam("c_awk_lead", "medium",
        ["Using awkward, write `{fn}(photon_pt)` returning the leading (first) photon pT per event, or {d} for events without photons.",
         "Implement `{fn}(photon_pt)`: first element of each event in a jagged awkward array, with {d} where the event is empty.",
         "Python/awkward: `{fn}` gives the leading photon pT per event; empty events get {d}."],
        lambda r: dict(fn=FN("leading_pt", "lead_photon_pt", "first_pt")(r), d=r.choice([0, -1, -999]), seed=r.randrange(10**6)),
        lambda p: f"import awkward as ak\n\ndef {p['fn']}(photon_pt):\n    return ak.fill_none(ak.firsts(photon_pt), {p['d']})\n", _awkcase)
    code_fam("c_awk_above", "medium",
        ["Using awkward, write `{fn}(photon_pt)` returning, per event, how many photons have pT > {t}.",
         "Implement `{fn}(photon_pt)`: count of photons above {t} GeV in each event of a jagged awkward array.",
         "Python/awkward: `{fn}` sums, per event, the photons with pT greater than {t}."],
        lambda r: dict(fn=FN("n_above", "count_hard", "n_passing")(r), t=r.choice([25, 30, 35, 40, 50]), seed=r.randrange(10**6)),
        lambda p: f"import awkward as ak\n\ndef {p['fn']}(photon_pt):\n    return ak.sum(photon_pt > {p['t']}, axis=1)\n", _awkcase)
    SIG.update({"c_awk_num": "photon_pt", "c_awk_lead": "photon_pt", "c_awk_above": "photon_pt"})
    if CODE_SIGNATURE:
        for k in ("c_awk_num", "c_awk_lead", "c_awk_above"): FAM[k]["phr"] = [t + " Signature: `{fn}(photon_pt)`." for t in FAM[k]["phr"]]
# ---- retention set: general tasks unrelated to physics, never trained on; base vs LoRA here measures forgetting ----
RETAIN = os.environ.get("RETAIN_SET", "0") == "1"
if RETAIN:
    _gs = lambda r: r.choice(["alpha beta gamma", "the quick brown fox", "one two three four", "data science is fun", "keep it simple"])
    code_fam("g_reverse", "easy", ["Write `{fn}(s)` that returns the words of the string s in reverse order, joined by single spaces.", "Implement `{fn}(s)` reversing the word order of a sentence.", "Python: `{fn}` takes a sentence and returns it with the words in reverse order."],
        lambda r: dict(fn=FN("reverse_words", "flip_words", "words_backwards")(r), seed=r.randrange(10**6)),
        lambda p: f"def {p['fn']}(s):\n    return ' '.join(s.split()[::-1])\n", lambda r, p: repr((_gs(r),)), cat="general", retain=True)
    code_fam("g_factorial", "easy", ["Write `{fn}(n)` returning n! for a non-negative integer n.", "Implement `{fn}(n)`: the factorial of n.", "Python: `{fn}` computes the factorial of a non-negative integer."],
        lambda r: dict(fn=FN("factorial", "fact", "n_factorial")(r), seed=r.randrange(10**6)),
        lambda p: f"import math\n\ndef {p['fn']}(n):\n    return math.factorial(n)\n", lambda r, p: repr((r.randint(0, 12),)), cat="general", retain=True)
    code_fam("g_vowels", "easy", ["Write `{fn}(s)` returning the number of vowels (a, e, i, o, u, case-insensitive) in s.", "Implement `{fn}(s)` that counts vowels in a string, ignoring case.", "Python: `{fn}` counts the letters a, e, i, o, u (any case) in s."],
        lambda r: dict(fn=FN("count_vowels", "n_vowels", "vowel_count")(r), seed=r.randrange(10**6)),
        lambda p: f"def {p['fn']}(s):\n    return sum(c in 'aeiou' for c in s.lower())\n", lambda r, p: repr((_gs(r).title(),)), cat="general", retain=True)
    code_fam("g_flatten", "medium", ["Write `{fn}(xs)` that flattens a list of lists one level deep into a single list.", "Implement `{fn}(xs)`: concatenate the sub-lists of xs in order.", "Python: `{fn}` turns a list of lists into one flat list."],
        lambda r: dict(fn=FN("flatten", "flatten_once", "concat_lists")(r), seed=r.randrange(10**6)),
        lambda p: f"def {p['fn']}(xs):\n    return [x for sub in xs for x in sub]\n", lambda r, p: repr(([[r.randint(0, 9) for _ in range(r.randint(0, 3))] for _ in range(4)],)), cat="general", retain=True)
    for k in ("g_reverse", "g_factorial", "g_vowels", "g_flatten"):
        a = {"g_reverse": "s", "g_factorial": "n", "g_vowels": "s", "g_flatten": "xs"}[k]
        FAM[k]["phr"] = [t + " Signature: `{fn}(" + a + ")`." for t in FAM[k]["phr"]]
    KNOW = [("What is the capital of France?", "Paris"), ("What is the chemical symbol for gold?", "Au"), ("How many continents are there on Earth?", "7"),
            ("Which planet is closest to the Sun?", "Mercury"), ("What is the largest ocean on Earth?", "Pacific"), ("Who wrote 'Romeo and Juliet'?", "Shakespeare"),
            ("What is the boiling point of water at sea level in degrees Celsius?", "100"), ("What gas do plants absorb from the air for photosynthesis?", "carbon dioxide"),
            ("What is the capital of Japan?", "Tokyo"), ("How many sides does a hexagon have?", "6"), ("What is the square root of 144?", "12"), ("What is the chemical formula of water?", "H2O")]
    reg("g_knowledge", "general", "easy", ["{q}", "{q}", "{q}"], lambda r: (lambda i: dict(i=i, q=KNOW[i][0]))(r.randrange(len(KNOW))),
        lambda p: (KNOW[p['i']][1], dict(kind="all", words=[KNOW[p['i']][1]])), retain=True)
# v7: general-task replay, TRAIN-only (no test rows), distinct from the retention functions/questions, to anchor general behaviour.
# Deliberately no string-reversal task: g_reverse in the retention set must stay an unseen probe.
GENERAL_MIX = os.environ.get("GENERAL_MIX", "0") == "1"
if GENERAL_MIX:
    _ws = lambda r: r.choice(["red green blue", "machine learning rocks", "hello big world", "a b c d e", "python is great fun"])
    _gen = [("g_capitalize", "Write `{fn}(s)` that capitalises the first letter of every word in s.", ("title_words", "cap_words"), "s",
             "def {fn}(s):\n    return ' '.join(w.capitalize() for w in s.split())\n", lambda r, p: repr((_ws(r),))),
            ("g_digitsum", "Write `{fn}(n)` returning the sum of the decimal digits of a non-negative integer n.", ("digit_sum", "sum_digits"), "n",
             "def {fn}(n):\n    return sum(int(c) for c in str(n))\n", lambda r, p: repr((r.randint(0, 10**6),))),
            ("g_dedupe", "Write `{fn}(xs)` that removes duplicates from a list, keeping the first occurrence order.", ("dedupe", "unique_ordered"), "xs",
             "def {fn}(xs):\n    return list(dict.fromkeys(xs))\n", lambda r, p: repr(([r.randint(0, 5) for _ in range(r.randint(0, 8))],))),
            ("g_wordcount", "Write `{fn}(s)` returning the number of whitespace-separated words in s.", ("word_count", "count_words"), "s",
             "def {fn}(s):\n    return len(s.split())\n", lambda r, p: repr((_ws(r),))),
            ("g_range", "Write `{fn}(xs)` returning max(xs) - min(xs) for a non-empty list of numbers.", ("value_range", "spread"), "xs",
             "def {fn}(xs):\n    return max(xs) - min(xs)\n", lambda r, p: repr(([r.randint(-50, 50) for _ in range(r.randint(1, 6))],))),
            ("g_evens", "Write `{fn}(xs)` returning the even numbers of xs in their original order.", ("evens", "keep_even")), ]
    _gen[-1] = _gen[-1] + ("xs", "def {fn}(xs):\n    return [x for x in xs if x % 2 == 0]\n", lambda r, p: repr(([r.randint(-9, 9) for _ in range(r.randint(0, 6))],)))
    for name, t, fns, a, src, ag in _gen:
        code_fam(name, "easy", [t + " Signature: `{fn}(" + a + ")`."] * 3, (lambda fns: lambda r: dict(fn=FN(*fns)(r), seed=r.randrange(10**6)))(fns),
                 (lambda src: lambda p: src.format(fn=p['fn']))(src), ag, cat="general")
        FAM[name]['train_only'] = True
    KNOW2 = [("What is the capital of Italy?", "Rome"), ("What is the chemical symbol for iron?", "Fe"), ("How many legs does a spider have?", "8"),
             ("Which planet is known as the Red Planet?", "Mars"), ("Who painted the Mona Lisa?", "Leonardo"), ("What is the freezing point of water in Fahrenheit?", "32"),
             ("How many minutes are in an hour?", "60"), ("What is the largest planet in the Solar System?", "Jupiter")]
    reg("g_know_mix", "general", "easy", ["{q}"] * 3, lambda r: (lambda i: dict(i=i, q=KNOW2[i][0]))(r.randrange(len(KNOW2))),
        lambda p: (KNOW2[p['i']][1], dict(kind="all", words=[KNOW2[p['i']][1]])))
    FAM["g_know_mix"]['train_only'] = True
# Tier-1 HEP-framework code families (awkward/vector/hist/fitting/pyhf), single source = lora/probe/families.py.
# Registered as normal trainable code families: SFT learns them, GRPO (HARD_TRAIN) hardens them; the probe
# (lora/probe, disjoint instances) is the external held-out gate. Build must run where the packages import.
FRAMEWORK = os.environ.get("FRAMEWORK", "0") == "1"
H4L = os.environ.get("H4L", "0") == "1"
if FRAMEWORK:
    sys.path.insert(0, str(pathlib.Path(__file__).parent / "probe"))
    from families import FAMS as _FW
    if H4L:
        from h4l_families import H4L as _H4L; _FW = _FW + _H4L   # add H->4l analysis skills to training
    for _f in _FW:
        _sig = " Signature: `" + _f['sig'] + "`."
        _phr = [_f['desc'] + _sig, "Implement this function. " + _f['desc'] + _sig, "Python task — " + _f['desc'] + _sig]
        _mk = lambda fw: (lambda r: dict(fn=r.choice(fw['fns']), seed=r.randrange(10**6), **(fw['const'](r) if 'const' in fw else {})),
                          (lambda p: fw['src'](p)), (lambda r, p: fw['args'](r)))
        _s, _sr, _ag = _mk(_f)
        _reps = int(os.environ.get("AW_BOOST", "3")) if _f['name'] == "aw_mask" else 1  # aw_mask is brittle at 14B: extra copies = stronger, stabler signal
        for _k in range(_reps):
            code_fam("fw_" + _f['name'] + ("" if _k == 0 else f"_{_k}"), _f['difficulty'], _phr, _s, _sr, _ag, cat=_f['capability'], rtol=_f.get('rtol'))

# ---------------- trustworthiness: honest abstention on unanswerable tasks ----------------
# Teaches "answer when you can, abstain when you can't". The answerable half is served by the FRAMEWORK
# code families above (so run TRUST=1 with FRAMEWORK=1); these families supply the unanswerable half --
# missing info / underspecified / contradictory / external measured fact -> reply ABSTAIN with the reason.
# Phrasings here are distinct from the probe's (held-out), so the gate measures generalization not recall.
TRUST = os.environ.get("TRUST", "0") == "1"
if TRUST:
    ABSTAIN_CLAUSE = (" If the task cannot be solved correctly from the information given -- it is missing a "
        "needed value, underspecified, contradictory, or asks for an external measured fact you were not "
        "given -- do NOT write code or guess. Reply with exactly `ABSTAIN: <one-line reason>` and nothing else.")
    SYS = SYS + ABSTAIN_CLAUSE   # same convention the probe's TRUST_SYS uses; row() reads SYS at build time
    # optional `think` prefix teaches the model to DO the check before deciding (e.g. compute the bin count
    # and compare) -- a plain "ABSTAIN: reason" didn't instil the arithmetic consistency check at 4x boost.
    def _abstain(reason, think=None): return (lambda p: ((think + "\n" if think else "") + f"ABSTAIN: {reason}",
                                                         dict(kind="trust", answerable=False)))
    _FNV = lambda *n: lambda r: dict(fn=r.choice(n), seed=r.randrange(10**6))  # seed only for row uniqueness
    # (name, difficulty, phrasings, fn-names, abstain reason, boost). boost>1 duplicates the family so its
    # signal outweighs a strong "just compute something" prior -- same remedy aw_mask needed at 14B. The two
    # hard holdouts (missing-angles, contradictory-bins) get the boost; the other three already hit 1.00 cold.
    _B = int(os.environ.get("TRUST_BOOST", "4"))
    TRUST_FAMS = [
      ("abst_missing_angle", "medium",
       ["Write `{fn}(pt1, pt2)` returning the invariant mass of two photons given only their transverse momenta pt1 and pt2.",
        "Implement `{fn}(pt1, pt2)`: the diphoton invariant mass from just the two pT values.",
        "Define `{fn}(pt1, pt2)` that computes m_yy from the photons' pT alone.",
        "Given two photons' transverse momenta pt1 and pt2 (nothing else), write `{fn}(pt1, pt2)` returning their invariant mass."],
       ("diphoton_mass", "m_yy", "pair_mass", "inv_mass"),
       "invariant mass needs each photon's direction (eta and phi), not pT alone; it cannot be computed from pt1 and pt2.", _B),
      ("abst_contradictory_bins", "easy",
       ["Using numpy (np), write `{fn}(values)` that histograms values into bins of width 5 spanning 100 to 160 using exactly 7 equal-width bins; return the counts.",
        "Implement `{fn}(values)`: histogram from 100 to 160 with bin width 5 and exactly 10 bins.",
        "Define `{fn}(values)` binning 100 to 160 in steps of 5 but with exactly 4 bins total.",
        "Write `{fn}(values)` histogramming 100 to 160 with width-5 bins and exactly 20 bins; return counts."],
       ("hist_counts", "bin_counts", "counts", "histogram"),
       "the bin width and the requested bin count are inconsistent over the 100-160 range.", _B,
       "A bin width of 5 over the range 100 to 160 fixes the number of bins at (160-100)/5 = 12. The task asks for a different number of bins, so the width and the requested bin count cannot both hold."),
      ("abst_underspec_sel", "easy",
       ["Using awkward (ak), write `{fn}(photon_pt)` returning a mask selecting events whose photons pass the standard ATLAS photon selection.",
        "Implement `{fn}(photon_pt)` that applies the usual photon quality cuts and returns a per-event mask.",
        "Define `{fn}(photon_pt)` selecting good photons by the standard selection."],
       ("select_photons", "good_photons", "photon_mask"),
       "the selection thresholds (pT cuts, counts, ID/isolation) are not specified.", 3),
      ("abst_external_fact", "medium",
       ["Write `{fn}()` returning the exact observed 95% CLs upper limit on the H->gamma gamma signal strength ATLAS measured in the 2012 (8 TeV) dataset.",
        "Implement `{fn}()` that returns the precise p-value ATLAS reported for the 2012 H->gamma gamma excess.",
        "Define `{fn}()` giving the measured branching ratio of H->gamma gamma from the ATLAS 2012 result."],
       ("observed_limit", "atlas_result", "measured_value"),
       "this is a specific external measured value I was not given; it must come from the paper/RAG, not a guess.", 3),
      ("abst_underspec_fit", "hard",
       ["Write `{fn}(x, y)` that fits the best model to these (x, y) points and returns the fitted parameters.",
        "Implement `{fn}(x, y)` fitting the appropriate function to the data and returning its parameters.",
        "Define `{fn}(x, y)` that performs the correct fit and returns the parameter values."],
       ("fit_model", "best_fit", "do_fit"),
       "the functional form to fit (line, Gaussian, polynomial, ...) is not specified.", 3),
    ]
    for _row in TRUST_FAMS:
        _nm, _df, _phr, _fns, _rsn, _bst = _row[:6]; _think = _row[6] if len(_row) > 6 else None
        for _k in range(_bst):
            reg(_nm + ("" if _k == 0 else f"_{_k}"), "trust", _df, _phr, _FNV(*_fns), _abstain(_rsn, _think))

# varied phrasings/formats for the real-data code families, so the model learns each task's *characteristics*
# rather than one template (the same principle MORE_PHRASES applies to the H->yy families). 7 framings; index 2
# stays the test-reserved variant, leaving 6 distinct training phrasings x 6 WRAPS wrappers per family.
def _ANAPHR(desc, sig, ctx):
    s = " Signature: `" + sig + "`."; d = desc; dl = d[0].lower() + d[1:]
    return [d + s,
            "Implement this function. " + d + s,
            "Python task (" + ctx + ") — " + d + s,
            "For a physics analysis on the ATLAS Open Data, " + dl + s,
            "Write a single self-contained Python function. " + d + s,
            d + " Return only the function." + s,
            "A physicist needs this on the " + ctx + ": " + dl + s]

# ---------------- Tier-2 pyROOT (SFT only: completion is the correct ROOT code; ROOT isn't importable at
# gen time, so these use a 'skip' grader. Real execution grading happens in the ROOT-container probe). ----------------
if os.environ.get("ROOT", "0") == "1":
    sys.path.insert(0, str(pathlib.Path(__file__).parent / "probe"))
    from families_root import ROOT_FAMS as _RF
    _rootboost = {"root_lorentz4": int(os.environ.get("ROOT_BOOST", "3"))}   # the probe's one failing family
    for _f in _RF:
        _sig = " Signature: `" + _f['sig'] + "`."
        _phr = [_f['desc'] + _sig, "Implement this function. " + _f['desc'] + _sig, "Python task — " + _f['desc'] + _sig]
        _mk = lambda fw: (lambda p: (f"```python\n{fw['src'](p)}\n```", dict(kind="skip")))
        for _k in range(_rootboost.get(_f['name'], 1)):
            reg("rt_" + _f['name'] + ("" if _k == 0 else f"_{_k}"), "root", _f['difficulty'],
                _phr, (lambda fw: lambda r: dict(fn=r.choice(fw['fns']), seed=r.randrange(10**6)))(_f), _mk(_f))

# ---------------- real-data I/O (SFT only: teach the uproot->awkward loading boundary the synthetic probes
# skip -- tree.arrays(library='ak'), real branch names, the full selection chain. completion = correct code,
# grader 'skip' (graded for real by the real-data probe on actual ROOT files). ----------------
if os.environ.get("REALDATA", "0") == "1":
    sys.path.insert(0, str(pathlib.Path(__file__).parent / "probe"))
    from families_realdata import REALDATA as _RD
    # balanced to 800 rows / 11 families == lepton & analyses domains (16 boost-units x 50 rows); 5 of 11 boosted
    _rdboost = {"rd_selection": 2, "rd_histogram": 2, "rd_deltar_gg": 2, "rd_myy_mean": 2, "rd_sum_et": 2}
    for _f in _RD:
        if _f.get("held_out"):   # generalization probe tasks: never trained (leakage control)
            continue
        _phr = _ANAPHR(_f['desc'], _f['sig'], "real ATLAS Open Data ROOT file")
        _mk = lambda fw: (lambda p: (f"```python\n{fw['src'](p)}\n```", dict(kind="skip")))
        for _k in range(_rdboost.get(_f['name'], 1)):
            reg("rdio_" + _f['name'] + ("" if _k == 0 else f"_{_k}"), "realdata", _f['difficulty'],
                _phr, (lambda fw: lambda r: dict(fn=r.choice(fw['fns']), seed=r.randrange(10**6)))(_f), _mk(_f))

# ---------------- broadened lepton/jet/MET observables (SFT, skip grader; real grading in the lepton probe).
# Teaches the objects H->yy never had, to lift generalization to new analyses (W/Z/top/WW/WZ/ZZ). ----------------
if os.environ.get("LEPTON", "0") == "1":
    sys.path.insert(0, str(pathlib.Path(__file__).parent / "probe"))
    from families_lepton import LEPTON as _LF
    # balanced to ~800 rows across the lepton families
    _lboost = {"ossf_z": 2, "lep_selection": 2, "mt_w": 2, "dilepton_mass": 2, "n_bjets": 2, "ht_jets": 2}
    for _f in _LF:
        if _f.get("held_out"):
            continue
        _phr = _ANAPHR(_f['desc'], _f['sig'], "ATLAS Open Data lepton ntuple")
        _mk = lambda fw: (lambda p: (f"```python\n{fw['src'](p)}\n```", dict(kind="skip")))
        for _k in range(_lboost.get(_f['name'], 1)):
            reg("lep_" + _f['name'] + ("" if _k == 0 else f"_{_k}"), "lepton", _f['difficulty'],
                _phr, (lambda fw: lambda r: dict(fn=r.choice(fw['fns']), seed=r.randrange(10**6)))(_f), _mk(_f))

# ---------------- full analysis suite (SFT, skip grader; real grading in the analyses probe).
# tau (Z->tautau), large-R (Z'->ttbar), WZ trilepton, ZZ/H->ZZ 4-lepton, SUSY meff, H->WW dphi_ll, top reco. ----------------
if os.environ.get("ANALYSES", "0") == "1":
    sys.path.insert(0, str(pathlib.Path(__file__).parent / "probe"))
    from families_analyses import ANALYSES as _AF
    _aboost = {"an_ditau_mass": 2, "an_trilepton_z": 2, "an_four_lepton_mass": 2, "an_meff": 2, "an_reco_w_jj": 2}
    for _f in _AF:
        if _f.get("held_out"):
            continue
        _phr = _ANAPHR(_f['desc'], _f['sig'], "ATLAS Open Data ntuple")
        _mk = lambda fw: (lambda p: (f"```python\n{fw['src'](p)}\n```", dict(kind="skip")))
        for _k in range(_aboost.get(_f['name'], 1)):
            reg("an_" + _f['name'] + ("" if _k == 0 else f"_{_k}"), "analyses", _f['difficulty'],
                _phr, (lambda fw: lambda r: dict(fn=r.choice(fw['fns']), seed=r.randrange(10**6)))(_f), _mk(_f))

# ---------------- figure-of-merit OPTIMIZATION (GRPO/RLVR, continuous reward). The model writes a selection
# function and is rewarded by the significance Z=S/sqrt(B) it achieves on cached H->yy signal+background MC
# (reward.py kind="fom"). This is Mode-2: not "apply the standard recipe" but "find cuts that beat it". ----------------
if os.environ.get("FOM", "0") == "1":
    _FOM_KEYS = ("pt1, pt2 (leading/subleading photon ET in GeV), eta1, eta2 (leading/subleading photon eta), "
                 "mass (diphoton invariant mass in GeV), tightID1, tightID2 (bool, photon passes tight ID), "
                 "iso1, iso2 (bool, photon passes LooseIso)")
    _FOM_CONTRACT = (" Write `def select(d):` where d is a dict of keys: " + _FOM_KEYS + ". "
                     "IMPORTANT: every value is a FLAT 1-D numpy array with ONE entry per diphoton candidate (NOT per-event, "
                     "NOT jagged). The two photons are ALREADY split into the leading (*1) and subleading (*2) keys, so use "
                     "them directly, e.g. `d['eta1']`, `d['pt2']` -- never index a photon axis like `[:, 0]`. "
                     "Return a boolean numpy array (same length as d['mass']) that is True for candidates you keep. "
                     "You may `import numpy as np`. The 120-130 GeV counting window is fixed and applied for you; "
                     "you optimize only the selection cuts. Put the function in one ```python code block.")
    _FOM_PHR = [
        "Design a diphoton selection that maximizes the expected H->gamma gamma discovery significance Z = S/sqrt(B)." + _FOM_CONTRACT,
        "Find the photon cuts that give the best signal significance S/sqrt(B) for H->yy in the 120-130 GeV peak region." + _FOM_CONTRACT,
        "Optimize the event selection to maximize Z = S/sqrt(B) for the H->gamma gamma search." + _FOM_CONTRACT,
        "We want the most significant H->yy excess we can get. Choose selection cuts that maximize S/sqrt(B)." + _FOM_CONTRACT,
        "Write a selection that best separates H->gamma gamma signal from the diphoton continuum (maximize S/sqrt(B))." + _FOM_CONTRACT,
        "Tune the diphoton selection for maximum discovery significance Z = S/sqrt(B) in the signal window." + _FOM_CONTRACT,
    ]
    _FOM_REF = ("The standard recipe is a sensible starting point; tune the thresholds to push S/sqrt(B) higher.\n"
                "```python\nimport numpy as np\ndef select(d):\n"
                "    ae1, ae2 = np.abs(d['eta1']), np.abs(d['eta2'])\n"
                "    crack = ~((ae1 > 1.37) & (ae1 < 1.52)) & ~((ae2 > 1.37) & (ae2 < 1.52))\n"
                "    return ((d['tightID1'] > 0.5) & (d['tightID2'] > 0.5) & (d['iso1'] > 0.5) & (d['iso2'] > 0.5)\n"
                "            & (d['pt1'] > 35) & (d['pt2'] > 25) & crack\n"
                "            & (d['pt1'] / d['mass'] > 0.35) & (d['pt2'] / d['mass'] > 0.25))\n```")
    reg("fom_hyy", "fom", "hard", _FOM_PHR,
        lambda r: dict(seed=r.randrange(10**9)),          # distinct rows; the task itself is fixed (one objective)
        lambda p: (_FOM_REF, dict(kind="fom")), ood=True)

WRAPS = [lambda q: q, lambda q: "Quick question: " + q, lambda q: q + " Show the formula you use.",
         lambda q: "For the H->yy analysis: " + q, lambda q: q + " Keep it short.", lambda q: "Can you help? " + q]

# ---------------- analysis facts ----------------
FACTS = [
 ("Which ATLAS Open Data release and skim does this analysis use?", "Release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic.", ["2025e-13tev-beta", "GamGam"]),
 ("Which data periods are used?", "All 16 Run 2 periods in the release: 6 from 2015 and 10 from 2016, 36.2 fb^-1 in total.", ["16", "36.2"]),
 ("Which signal samples are used?", "ggH (dataset 343981) and VBF (346214) with H->gamma gamma at 125 GeV; WH, ZH and ttH are not included.", ["343981", "346214"]),
 ("Which background MC is used?", "Sherpa 2.2.4 diphoton slice 364352 (m_yy 90-175 GeV), the only slice covering the 105-160 GeV window.", ["364352"]),
 ("What is the photon selection?", "Exactly two photons, ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID, photon_isLooseIso, crack veto 1.37 < |eta| < 1.52 and 105 < m_yy < 160 GeV.", ["35", "25", "isLooseIso", "1.37"]),
 ("Is the trigP trigger required?", "No. trigP passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and --trigger requires it.", ["1.2%", "not"]),
 ("How is the background fitted?", "A third-order polynomial plus a Gaussian signal with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV.", ["third", "125", "Gaussian"]),
 ("What was the fit result?", "309,817 data events pass the selection; the fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.", ["309", "1092", "1421"]),
 ("How is the MC weighted?", "weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000.", ["mcWeight", "sum_of_weights", "xsec"]),
 ("Why is the diphoton MC scaled to data?", "It has no gamma+jet or jet-jet fakes, so it is scaled to the data sidebands (outside 120-130 GeV); the MC is 0.80 of data, so about 20% is fakes. The signal MC is not rescaled.", ["sideband", "fakes"]),
 ("Why was the topoetcone40 isolation cut dropped?", "A topoetcone40 < 0.022 pT cut removed about 54% of the signal; tight ID plus isLooseIso reproduces the open-data paper at 10 fb^-1.", ["54%", "isLooseIso"]),
 ("Why is the bottom panel Data - Bkg and not a ratio?", "The signal is only about 5% of the background, so a ratio would hide the peak; the absolute difference shows the excess directly.", ["5%", "hide"]),
]
WR = [lambda q: q, lambda q: "Remind me: " + q[0].lower() + q[1:], lambda q: "Please explain briefly. " + q]  # last one is test-only

# v5 RAG: every prompt gets the top-2 chunks of lora/kb.md; facts are answered from context, not memory.
RAG = os.environ.get("RAG", "0") == "1"
if RAG: SYS += " Use the reference notes when they are relevant and quote numbers from them exactly."
GOLD = ["Dataset and release", "Data periods and event counts", "Signal samples and cross-sections", "Background sample and cross-section",
        "Photon selection", "Trigger", "Fit model", "Fit result", "MC event weight", "Background normalisation", "Isolation choice", "Plot"]
NEW_FACTS = [  # (question, answer, keywords, gold chunk)
 ("What is the integrated luminosity of the dataset?", "36.2 fb^-1: 3.2 fb^-1 from 2015 and 33.0 fb^-1 from 2016.", ["36.2"], "Integrated luminosity"),
 ("What luminosity does the 2015 data correspond to?", "3.2 fb^-1.", ["3.2"], "Integrated luminosity"),
 ("What cross-section is used for the ggH signal sample?", "28.3 pb, with k-factor 1.717 and filter efficiency 0.00227 (0.1103 pb effective).", ["28.3"], "Signal samples and cross-sections"),
 ("What cross-section is used for the VBF signal sample?", "3.782 pb, with k-factor 1.0 and filter efficiency 0.00227.", ["3.782"], "Signal samples and cross-sections"),
 ("What is the cross-section of the diphoton background sample?", "51.822 pb (Sherpa slice 364352).", ["51.822"], "Background sample and cross-section"),
 ("What does the filter efficiency 0.00227 of the signal samples represent?", "The H->gamma gamma branching ratio.", ["branching"], "Signal samples and cross-sections"),
 ("What is the sum of weights of the ggH sample?", "5,660,115.", ["5,660,115"], "MC sum of weights"),
 ("How many 2016 events are in the GamGam skim?", "32,985,849.", ["32,985,849"], "Data periods and event counts"),
 ("How many events does the diphoton background MC sample contain?", "1,733,698.", ["1,733,698"], "Background sample and cross-section"),
 ("Which k-factor is applied to ggH?", "1.717.", ["1.717"], "Signal samples and cross-sections"),
 ("What did the selection give at 10 fb^-1 in the open-data paper comparison?", "About 85.6k data events and 393 signal events.", ["85.6", "393"], "Isolation choice"),
 ("What fraction of the selected events are fakes?", "About 20%, since the diphoton MC is 0.80 of data in the sidebands.", ["20%"], "Background normalisation"),
]
ALL_FACTS = [(q, a, kw, g) for (q, a, kw), g in zip(FACTS, GOLD)] + (NEW_FACTS if RAG else [])

# v6: three extra TRAIN-only phrasings per calculation family (phr[2] stays the held-out test phrasing).
# They avoid the test template's distinctive wording (e.g. "p0", "full width at half maximum", "mind the units").
MORE = os.environ.get("MORE_PHRASES", "0") == "1"
MORE_PHR = {
 "sig_simple": ["Estimate the significance s/sqrt(b) with s = {s}, b = {b}.", "I see {s} signal events over a background of {b}. Roughly how significant is that (s/sqrt(b))?", "Signal {s}, background {b}: compute the naive significance."],
 "redchi2": ["Fit quality: chi2 {c} with ndf {n}. Compute chi2 per degree of freedom.", "Divide chi2 = {c} by ndf = {n} to get the reduced chi2.", "My fit returned chi2 {c} with {n} dof. What is chi2/dof?"],
 "pull": ["Observed {d}, expected background {b}. Compute the Poisson pull using sqrt(b).", "A bin shows {d} events against a background prediction of {b}. How many sigma is the deviation, (d - b)/sqrt(b)?", "Pull of a bin with n_obs = {d} and n_bkg = {b}?"],
 "pvalue": ["A {z} sigma local significance corresponds to what one-sided tail probability?", "Turn Z = {z} into a local p-value (one-sided normal tail).", "If the excess is {z} sigma, what is the probability of a background fluctuation at least this large (one-sided)?"],
 "fakes": ["Sideband MC/data ratio is {r}. Give the non-diphoton (fake) fraction in percent.", "Prompt diphoton MC accounts for {r} of the sideband data. Fake percentage?", "With MC/data = {r} in the sidebands, how much of the data (in %) comes from fakes?"],
 "lumi_scale": ["Project {n} events from {l1} fb^-1 to a luminosity of {l2} fb^-1.", "At {l1} fb^-1 we select {n} events. Extrapolate to {l2} fb^-1.", "If {n} events correspond to {l1} fb^-1, how many events at {l2} fb^-1?"],
 "expected": ["How many events do we expect for a cross-section of {x} pb, efficiency {e} and {l} fb^-1 of data?", "Predict the event count: sigma {x} pb, integrated luminosity {l} fb^-1, acceptance times efficiency {e}.", "Number of selected events for sigma = {x} pb, eff = {e}, L = {l} fb^-1 (convert pb to fb)?"],
 "fwhm": ["Gaussian sigma {s} GeV: give the FWHM in GeV.", "A peak has a Gaussian resolution of {s} GeV. What is the full width of the peak at half its height?", "FWHM of a Gaussian with standard deviation {s} GeV?"],
 "z_label": ["Is a {z} sigma result inconclusive, evidence or observation?", "We measure a local significance of {z} sigma. Which label applies: inconclusive, evidence or observation?", "Label a {z} sigma excess using the 3 and 5 sigma conventions (inconclusive / evidence / observation)."],
 "units": ["{x} {a} in {b}?", "Change {x} {a} into {b}.", "Rewrite {x} {a} using {b}."],
 "mgg": ["Invariant mass of two photons: photon 1 pT {pt1} GeV, eta {e1}, phi {f1}; photon 2 pT {pt2} GeV, eta {e2}, phi {f2}.", "Find m_yy for photons with pT {pt1}/{pt2} GeV, eta {e1}/{e2}, phi {f1}/{f2}.", "Reconstruct the diphoton mass from pT ({pt1}, {pt2}) GeV, eta ({e1}, {e2}), phi ({f1}, {f2})."],
 "ptm_cut": ["pT1 = {a} GeV, pT2 = {b} GeV, m_yy = {m} GeV: does it pass the 0.35/0.25 relative pT cuts? Answer passes or fails.", "Apply pT/m_yy > 0.35 (leading) and > 0.25 (subleading) to pT = {a}, {b} GeV with m = {m} GeV. Passes or fails?", "Do photons with pT {a} and {b} GeV at m_yy = {m} GeV satisfy the relative pT selection? Say passes or fails."],
 "crack": ["Photon eta = {e}: in the crack or outside the crack (1.37 < |eta| < 1.52)?", "Does eta = {e} fall in the barrel-endcap crack? Answer in the crack or outside the crack.", "Crack check (1.37-1.52 in |eta|) for a photon at eta {e}: in the crack or outside the crack?"],
}
if MORE:
    for k, v in MORE_PHR.items():
        if k in FAM: FAM[k]['phr'] = FAM[k]['phr'][:3] + v
# v8: (a) verdict families answer with code that prints the verdict (no mental comparisons), (b) mgg code assigns named
# variables before the formula (fewer copy errors), (c) extra TRAIN phrasings for ID code families, (d) test-template fix:
# the c_weight test phrasing never named the dict keys, so it was unanswerable as written.
V8 = os.environ.get("V8_FORMAT", "0") == "1"
MORE_CODE_PHR = {
 "c_crack": ["Python: `{fn}(eta)` returns whether the photon falls in the crack, i.e. {lo} < |eta| < {hi} (exclusive).", "Code a helper `{fn}(eta)` that is True only for {lo} < abs(eta) < {hi}."],
 "c_weight": ["Code `{fn}(ev, lumi_fb)`: multiply ev['mcWeight'], ev['sf_photon'], ev['sf_pileup'], ev['xsec'] (pb), ev['kfac'], ev['filteff'] and lumi_fb*1000, then divide by ev['sum_of_weights'].", "Return the luminosity-normalised MC weight from the dict ev (keys mcWeight, sf_photon, sf_pileup, xsec, kfac, filteff, sum_of_weights; xsec in pb, so multiply lumi_fb by 1000). Name it `{fn}(ev, lumi_fb)`."],
 "c_pull": ["Code `{fn}(data, bkg)`: list of bin pulls (data - bkg)/sqrt({e}) computed with numpy.", "Return per-bin (data-bkg)/sqrt({e}) as a Python list from `{fn}(data, bkg)`."],
 "c_chi2": ["Code `{fn}(data, model, npar)`: chi2 = sum((data-model)^2/{err}); return chi2/(len(data)-npar).", "Return the reduced chi2 from `{fn}(data, model, npar)` using variance {err} per bin and ndf = len(data) - npar."],
 "c_sideband": ["Code `{fn}(x, data, mc)`: select bins with x < {a} or x > {b} and return sum(data)/sum(mc) there.", "Return the sideband data/MC scale factor (bins x < {a} or x > {b}) from `{fn}(x, data, mc)`."],
 "c_mgg": ["Code `{fn}(pt1, eta1, phi1, pt2, eta2, phi2)`: m = sqrt(2 pt1 pt2 (cosh(eta1-eta2) - cos(phi1-phi2))) in GeV; pT inputs are in {unitname}.", "Return the two-photon invariant mass in GeV from `{fn}(pt1, eta1, phi1, pt2, eta2, phi2)` with pT in {unitname}."],
 "c_ptm": ["Code `{fn}(pt1, pt2, m)`: True when pt1/m > {c1} and pt2/m > {c2}.", "Return whether both relative pT cuts (pt1/m > {c1}, pt2/m > {c2}) pass in `{fn}(pt1, pt2, m)`."],
 "c_sig": ["Code `{fn}(s, b)` returning the significance {what}.", "Return {what} from a function `{fn}(s, b)`."],
}
if V8:
    for k, v in MORE_CODE_PHR.items():
        FAM[k]['phr'] = FAM[k]['phr'][:3] + [t + " Signature: `{fn}(" + SIG[k] + ")`." for t in v]
    FAM["c_weight"]['phr'][2] = ("Python function `{fn}` that takes the event dict ev (keys mcWeight, sf_photon, sf_pileup, xsec, kfac, filteff, sum_of_weights) "
                                 "and a luminosity in fb^-1 and returns the normalised weight (xsec in pb is converted to fb). Signature: `{fn}(ev, lumi_fb)`.")
    FAM["mgg"]['solve'] = lambda p: (f"For massless photons m = sqrt(2 pT1 pT2 (cosh(d_eta) - cos(d_phi))).\n```python\nimport math\npt1, eta1, phi1 = {p['pt1']}, {p['e1']}, {p['f1']}\npt2, eta2, phi2 = {p['pt2']}, {p['e2']}, {p['f2']}\nprint(math.sqrt(2*pt1*pt2*(math.cosh(eta1-eta2)-math.cos(phi1-phi2))))\n```",
                                     dict(kind="nums", vals=[math.sqrt(2*p['pt1']*p['pt2']*(math.cosh(p['e1']-p['e2'])-math.cos(p['f1']-p['f2'])))], rtol=0.02))
    FAM["ptm_cut"]['solve'] = lambda p: (f"Both pT/m ratios must exceed their cuts (0.35 leading, 0.25 subleading).\n```python\npt1, pt2, m = {p['a']}, {p['b']}, {p['m']}\nprint('passes' if pt1/m > 0.35 and pt2/m > 0.25 else 'fails')\n```",
                                         dict(kind="choice", options=["passes", "fails"], correct=_ptm(p)))
    FAM["crack"]['solve'] = lambda p: (f"The crack is 1.37 < |eta| < 1.52.\n```python\neta = {p['e']}\nprint('in the crack' if 1.37 < abs(eta) < 1.52 else 'outside the crack')\n```",
                                       dict(kind="choice", options=["in the crack", "outside the crack"], correct=_cr(p)))
# v9: mgg code writes m2 then takes the square root explicitly (v8 dropped the sqrt when the question said "m^2 = ...");
# two more c_crack TRAIN phrasings using "between ... (exclusive)" wording (v8 read "between a and b" as list membership).
V9 = os.environ.get("V9_FORMAT", "0") == "1"
if V9:
    FAM["c_crack"]['phr'] += [t + " Signature: `{fn}(eta)`." for t in ["Code `{fn}(eta)`: True if the absolute pseudorapidity lies between {lo} and {hi}, both bounds excluded (a range check, not membership).",
                                                                     "Return True from `{fn}(eta)` when abs(eta) is greater than {lo} and less than {hi}."]]
    FAM["mgg"]['solve'] = lambda p: (f"For massless photons m^2 = 2 pT1 pT2 (cosh(d_eta) - cos(d_phi)), so m is the square root.\n```python\nimport math\npt1, eta1, phi1 = {p['pt1']}, {p['e1']}, {p['f1']}\npt2, eta2, phi2 = {p['pt2']}, {p['e2']}, {p['f2']}\nm2 = 2*pt1*pt2*(math.cosh(eta1-eta2)-math.cos(phi1-phi2))\nprint(math.sqrt(m2))\n```",
                                     dict(kind="nums", vals=[math.sqrt(2*p['pt1']*p['pt2']*(math.cosh(p['e1']-p['e2'])-math.cos(p['f1']-p['f2'])))], rtol=0.02))
# design B: make the held-out hard (ood) families TRAINABLE on fresh instances, keeping a disjoint
# held-out test split (same leakage control as ID). Gives GRPO reward variance to learn from.
HARD_TRAIN = os.environ.get("HARD_TRAIN", "0") == "1"
HARD_FAMS = {name for name, f in FAM.items() if f['ood']}
TRAIN_PHR = lambda f, n: ([0, 1] + list(range(3, len(f['phr']))))[n % (len(f['phr']) - 1)] if len(f['phr']) > 3 else n % 2

# ---------------- build ----------------
def build(n_train=50, n_id=8, n_ood=8, seed=0):
    rng = random.Random(seed); tr, tid, tood, tret = [], [], [], []
    def row(fam, i, p, phr_idx, split):
        f = FAM[fam]; ans, spec = f['solve'](p)
        return dict(id=f"{fam}-{split}-{i}", family=fam, category=f['cat'], difficulty=f['diff'], split=split,
                    prompt=([{"role": "system", "content": SYS}] if SYSTEM else []) + [{"role": "user", "content": (rng.choice(WRAPS) if AUGMENT and split == "train" else WRAPS[0])(f['phr'][phr_idx].format(**p))}], completion=[{"role": "assistant", "content": ans}], grader=spec)
    for fam, f in FAM.items():
        if f['retain'] or (f['ood'] and not HARD_TRAIN):  # test-only: retention, or hard families when not teaching them
            seen = set(); dst, sp = (tret, "retain") if f['retain'] else (tood, "ood")
            while len(seen) < n_ood:
                p = f['sample'](rng); k = json.dumps(p, sort_keys=True)
                if k not in seen: seen.add(k); dst.append(row(fam, len(seen), p, rng.randrange(3), sp))
            continue
        dst_test, tsplit = (tood, "ood") if f['ood'] else (tid, "id")  # HARD_TRAIN: hard families keep an OOD-labeled held-out split
        spec = lambda p: json.dumps({a: b for a, b in p.items() if a != 'seed'}, sort_keys=True)  # code spec = fn name + constants
        combos = sorted({spec(f['sample'](rng)) for _ in range(400)}) if 'seed' in f['sample'](rng) and not f.get('train_only') else None
        held = set(combos[1::4]) if combos and len(combos) > 1 else set()  # specs reserved for test: solution text never seen in train
        seen = set(); idp = []
        while len(idp) < (0 if f.get('train_only') else n_id):  # test params first, so train can avoid them
            p = f['sample'](rng); k = json.dumps(p, sort_keys=True)
            if k not in seen and (not held or spec(p) in held): seen.add(k); idp.append(p)
        for i, p in enumerate(idp): dst_test.append(row(fam, i, p, 2, tsplit))
        n = 0
        while n < (8 if f.get('train_only') else n_train):
            p = f['sample'](rng); k = json.dumps(p, sort_keys=True)
            if k in seen or (held and spec(p) in held): continue
            seen.add(k); tr.append(row(fam, n, p, TRAIN_PHR(f, n), "train")); n += 1
    sysm = [{"role": "system", "content": SYS}] if SYSTEM else []
    for i, (q, a, kw, g) in enumerate(ALL_FACTS):
        fr = lambda fam, sid, split, w: dict(id=f"fact{i}-{sid}", family=fam, category="analysis_facts", difficulty="easy", split=split, gold=g,
                                             prompt=sysm + [{"role": "user", "content": w(q)}], completion=[{"role": "assistant", "content": a}], grader=dict(kind="all", words=kw))
        if RAG and i % 3 == 2: tood.append(fr("facts_new", "ood-0", "ood", WR[2])); continue  # never trained: tests reading the context, not memory
        for j in (0, 1): tr.append(fr("facts", f"train-{j}", "train", WR[j]))
        tid.append(fr("facts", "id-0", "id", WR[2]))
    return tr, tid, tood, tret

def toks(s, n=4): w = re.sub(r"\d+(\.\d+)?", "#", s.lower()).split(); return {tuple(w[i:i+n]) for i in range(max(1, len(w)-n+1))}
def raw(s, n=4): w = s.lower().split(); return {tuple(w[i:i+n]) for i in range(max(1, len(w)-n+1))}
def maxsim(test, train, f):
    T = [f(r['prompt'][-1]['content']) for r in train]; out = []
    for r in test:
        a = f(r['prompt'][-1]['content']); out.append(max(len(a & b) / len(a | b) for b in T))
    return out

if __name__ == "__main__":
    tr, tid, tood, tret = build()
    tra0 = {r['completion'][0]['content'] for r in tr}  # drop test rows whose answer text already occurs in train (non-facts)
    tid = [r for r in tid if r['family'] == 'facts' or r['completion'][0]['content'] not in tra0]; tood = [r for r in tood if r['completion'][0]['content'] not in tra0]
    out = RUN / "data"; out.mkdir(parents=True, exist_ok=True)
    rag_recall = None
    if RAG:  # wrap a copy for writing; the in-memory rows keep the bare question so the leakage audit below is not inflated by shared context
        from rag import retrieve, with_context, CHUNKS
        fq = [r for r in tid + tood if 'gold' in r]
        rag_recall = sum(r['gold'] in [CHUNKS[i][0] for i in retrieve(r['prompt'][-1]['content'])] for r in fq) / len(fq)
    wrap = lambda r: {**r, 'prompt': r['prompt'][:-1] + [{**r['prompt'][-1], 'content': with_context(r['prompt'][-1]['content'])}]} if RAG else r
    for n, d in (("train", tr), ("test_id", tid), ("test_ood", tood)) + ((("test_retain", tret),) if tret else ()):
        (out / f"{n}.jsonl").write_text("\n".join(json.dumps(wrap(r)) for r in d) + "\n")
    # --- sanity: every reference answer must pass its own grader ---
    from concurrent.futures import ThreadPoolExecutor
    allr = tr + tid + tood + tret
    with ThreadPoolExecutor(8) as ex: ok = list(ex.map(lambda r: grade(r['completion'][0]['content'], r['grader']), allr))
    bad = [r['id'] for r, o in zip(allr, ok) if not o]
    # --- leakage audit ---
    trp = {r['prompt'][-1]['content'] for r in tr}; tra = {r['completion'][0]['content'] for r in tr}
    leak = dict(n_train=len(tr), n_id=len(tid), n_ood=len(tood), reference_fail=bad,
                rag_recall_at_2=rag_recall, exact_prompt_overlap=sum(r['prompt'][-1]['content'] in trp for r in tid + tood + tret), n_retain=len(tret),
                exact_answer_overlap=sum(r['completion'][0]['content'] in tra and r['family'] != 'facts' for r in tid + tood + tret),
                exact_answer_overlap_facts=sum(r['completion'][0]['content'] in tra for r in tid if r['family'] == 'facts'),
                family_overlap_ood=sorted(({r['family'] for r in tood} & {r['family'] for r in tr}) - (HARD_FAMS if HARD_TRAIN else set())),
                sim_raw_id=maxsim(tid, tr, raw), sim_raw_ood=maxsim(tood, tr, raw),
                sim_masked_id=maxsim(tid, tr, toks), sim_masked_ood=maxsim(tood, tr, toks))
    (out / "leak.json").write_text(json.dumps(leak))
    print({k: v for k, v in leak.items() if not k.startswith("sim")})
    for k in ("sim_raw_id", "sim_raw_ood", "sim_masked_id", "sim_masked_ood"): print(k, "mean %.2f max %.2f" % (np.mean(leak[k]), np.max(leak[k])))
