"""H->ZZ->4l analysis skills, as graded code tasks (same contract as families.py). Shares much with
H->yy (awkward selection, 4-vector mass) and adds the 4l-specific skills: quadruplet selection,
opposite-sign same-flavour (OSSF) pairing, Z-candidate selection, lepton pT-ordering cuts.
Leptons are tuples (pt, eta, phi, charge, flavour) with flavour in {'e','m'} and charge +/-1.
"""
import random
H4L = []
def fam(**k): H4L.append(k)
rf = lambda r, a, b, n=2: round(r.uniform(a, b), n)
def leptons(r, n):  # repr of n random leptons as (pt, eta, phi, charge, flavour)
    return repr([(rf(r,7,80,1), rf(r,-2.5,2.5,2), rf(r,-3.1,3.1,2), r.choice([1,-1]), r.choice(['e','m'])) for _ in range(n)])

fam(name="h4l_quad_mask", capability="h4l_select", difficulty="easy", seen=False, fns=["four_lepton_mask","at_least_4l","quad_sel"],
    sig="{fn}(lepton_pt)",
    desc="Using awkward (ak), `{fn}(lepton_pt)` takes a jagged array of per-event lepton pT and returns a boolean mask of events with at least four leptons.",
    src=lambda p: f"import awkward as ak\ndef {p['fn']}(lepton_pt):\n    return ak.num(lepton_pt) >= 4\n",
    args=lambda r: "(ak.Array(" + repr([[rf(r,7,80,1) for _ in range(r.randint(0,6))] for _ in range(8)]) + "),)")

fam(name="h4l_ptcuts", capability="h4l_select", difficulty="easy", seen=False, fns=["lead_pt_cuts","pt_ordering","trigger_pt"],
    sig="{fn}(pts)",
    desc="`{fn}(pts)` takes a list of the four lepton pT values and returns True iff, after sorting in descending order, the three leading pT exceed {a}, {b} and {c} GeV respectively.",
    const=lambda r: (lambda c: dict(a=c[0], b=c[1], c=c[2]))(r.choice([(20,15,10),(20,10,7),(25,15,10)])),
    src=lambda p: f"def {p['fn']}(pts):\n    s = sorted(pts, reverse=True)\n    return s[0] > {p['a']} and s[1] > {p['b']} and s[2] > {p['c']}\n",
    args=lambda r: repr(([rf(r,5,60,1) for _ in range(4)],)))

fam(name="h4l_ossf", capability="h4l_pairing", difficulty="medium", seen=False, fns=["n_ossf_pairs","count_ossf","ossf_pairs"],
    sig="{fn}(leptons)",
    desc="`{fn}(leptons)` takes a list of leptons, each a tuple (pt, eta, phi, charge, flavour) with flavour 'e' or 'm' and charge +1/-1, and returns the number of opposite-sign same-flavour (OSSF) pairs.",
    src=lambda p: ("from itertools import combinations\n"
                   f"def {p['fn']}(leptons):\n"
                   "    return sum(1 for a, b in combinations(leptons, 2) if a[4] == b[4] and a[3] == -b[3])\n"),
    args=lambda r: "(" + leptons(r, r.randint(4,5)) + ",)")

fam(name="h4l_z1", capability="h4l_pairing", difficulty="hard", seen=False, fns=["best_z_mass","z1_mass","closest_z"],
    sig="{fn}(leptons)", rtol=1e-4,
    desc="Using the `vector` package, `{fn}(leptons)` takes leptons as (pt, eta, phi, charge, flavour) tuples (flavour 'e'=0.000511 GeV, 'm'=0.1057 GeV) and returns the invariant mass of the opposite-sign same-flavour pair whose mass is closest to the Z mass 91.1876 GeV.",
    src=lambda p: ("import vector\nfrom itertools import combinations\n"
                   "M = {'e': 0.000511, 'm': 0.1057}\n"
                   f"def {p['fn']}(leptons):\n"
                   "    mZ = 91.1876; best = None\n"
                   "    for a, b in combinations(leptons, 2):\n"
                   "        if a[4] == b[4] and a[3] == -b[3]:\n"
                   "            va = vector.obj(pt=a[0], eta=a[1], phi=a[2], mass=M[a[4]])\n"
                   "            vb = vector.obj(pt=b[0], eta=b[1], phi=b[2], mass=M[b[4]])\n"
                   "            m = (va + vb).mass\n"
                   "            if best is None or abs(m - mZ) < abs(best - mZ): best = m\n"
                   "    return best\n"),
    args=lambda r: "(" + repr([(rf(r,7,80,1), rf(r,-2.5,2.5,2), rf(r,-3.1,3.1,2), c, fl) for c, fl in
                               [(1,'e'),(-1,'e'),(1,'m'),(-1,'m')]][:r.randint(4,4)]) + ",)")

fam(name="h4l_m4l", capability="h4l_mass", difficulty="medium", seen=True, fns=["mass_4l","m4l","four_lepton_mass_val"],
    sig="{fn}(leptons)", rtol=1e-4,
    desc="Using the `vector` package, `{fn}(leptons)` takes four leptons (pt, eta, phi, charge, flavour) (flavour 'e'=0.000511, 'm'=0.1057 GeV) and returns the four-lepton invariant mass.",
    src=lambda p: ("import vector\nM = {'e': 0.000511, 'm': 0.1057}\n"
                   f"def {p['fn']}(leptons):\n"
                   "    tot = vector.obj(px=0.0, py=0.0, pz=0.0, E=0.0)\n"
                   "    for pt, eta, phi, q, fl in leptons:\n"
                   "        tot = tot + vector.obj(pt=pt, eta=eta, phi=phi, mass=M[fl])\n"
                   "    return tot.mass\n"),
    args=lambda r: "(" + repr([(rf(r,7,70,1), rf(r,-2.5,2.5,2), rf(r,-3.1,3.1,2), r.choice([1,-1]), r.choice(['e','m'])) for _ in range(4)]) + ",)")
