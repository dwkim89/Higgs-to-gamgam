# capability boundary map

Model: `/pscratch/sd/d/dwkim89/hyy_runs/v23_merged` + adapter `lora/runs/v31_14b_broad_s0/adapter`

**Overall** v23 0% · v31 79%

## By capability (framework)
| capability | v23 | v31 | n |
|---|---|---|---|
| jets | 0% | 100% | 2 |
| lep_count | 0% | 100% | 2 |
| lep_gen | 0% | 25% | 4 |
| lep_kin | 0% | 100% | 1 |
| lep_mass | 0% | 100% | 2 |
| lep_pairing | 0% | 100% | 1 |
| lep_selection | 0% | 100% | 1 |
| met | 0% | 100% | 1 |

## By difficulty
| difficulty | v23 | v31 | n |
|---|---|---|---|
| easy | 0% | 100% | 4 |
| medium | 0% | 62% | 8 |
| hard | 0% | 100% | 2 |

## By seen vs unseen (was the model trained on something similar?)
| seen | v23 | v31 | n |
|---|---|---|---|
| True | nan% | nan% | 0 |
| False | 0% | 79% | 14 |

## Per family
| family | v23 | v31 | n |
|---|---|---|---|
| dilepton_mass | 0% | 100% | 1 |
| ht_jets | 0% | 100% | 1 |
| lep_count | 0% | 100% | 1 |
| lep_dilepton_pt | 0% | 100% | 1 |
| lep_dphi_met | 0% | 0% | 1 |
| lep_lead_pt | 0% | 100% | 1 |
| lep_nelec | 0% | 100% | 1 |
| lep_njet_pt30 | 0% | 0% | 1 |
| lep_selection | 0% | 100% | 1 |
| lep_sublead_eta | 0% | 0% | 1 |
| met_mean | 0% | 100% | 1 |
| mt_w | 0% | 100% | 1 |
| n_bjets | 0% | 100% | 1 |
| ossf_z | 0% | 100% | 1 |

## Example failures (v31, weakest families)

**lep_njet_pt30** — lep_gen/medium

```
```python
def count_events_two_jets_30(path):
    import uproot, awkward as ak, numpy as np, vector
    vector.register_awkward()
    V = ['lep_n','lep_pt','lep_eta','lep_phi','lep_e','lep_charge','lep_type','met','met_phi','jet_n','jet_pt','jet_btag_quantile']
    a = uproot.open(path)['analysis'].arrays(V, library='ak')
    return int(ak.sum(a['jet_n'] >= 2))

```
```

**lep_dphi_met** — lep_gen/medium

```
```python
def avg_abs_dphi_leadlep_met(path):
    import uproot, awkward as ak, numpy as np, vector
    vector.register_awkward()
    V = ['lep_n','lep_pt','lep_eta','lep_phi','lep_e','lep_charge','lep_type','met','met_phi','jet_n','jet_pt','jet_btag_quantile']
    a = uproot.open(path)['analysis'].arrays(V, library='ak')
    a = a[a['lep_n'] >= 1]
    return float(ak.mean(ak.abs(ak.wrap_diff_angle(a['lep_phi'][:, 0], a['met_phi']))))

```
```

**lep_sublead_eta** — lep_gen/medium

```
```python
def sublead_abs_eta_mean(path):
    import uproot, awkward as ak, numpy as np, vector
    vector.register_awkward()
    V = ['lep_n','lep_pt','lep_eta','lep_phi','lep_e','lep_charge','lep_type','met','met_phi','jet_n','jet_pt','jet_btag_quantile']
    a = uproot.open(path)['analysis'].arrays(V, library='ak')
    a = a[a['lep_n'] >= 2]
    return float(ak.mean(ak.abs(a['lep_eta'][:, 1]))

```
```
