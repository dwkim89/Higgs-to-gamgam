# capability boundary map

Model: `/pscratch/sd/d/dwkim89/hyy_runs/v23_merged` + adapter `lora/runs/v32_14b_suite_s0/adapter`

**Overall** v23 0% · v32 94%

## By capability (framework)
| capability | v23 | v32 | n |
|---|---|---|---|
| an_4l | 0% | 100% | 1 |
| an_boosted | 0% | 100% | 1 |
| an_gen | 0% | 80% | 5 |
| an_hww | 0% | 100% | 2 |
| an_susy | 0% | 100% | 2 |
| an_tau | 0% | 100% | 2 |
| an_top | 0% | 100% | 2 |
| an_wz | 0% | 100% | 1 |

## By difficulty
| difficulty | v23 | v32 | n |
|---|---|---|---|
| easy | 0% | 100% | 2 |
| medium | 0% | 86% | 7 |
| hard | 0% | 100% | 7 |

## By seen vs unseen (was the model trained on something similar?)
| seen | v23 | v32 | n |
|---|---|---|---|
| True | nan% | nan% | 0 |
| False | 0% | 94% | 16 |

## Per family
| family | v23 | v32 | n |
|---|---|---|---|
| an_ditau_mass | 0% | 100% | 1 |
| an_dphi_ll | 0% | 100% | 1 |
| an_emu_count | 0% | 100% | 1 |
| an_four_lepton_mass | 0% | 100% | 1 |
| an_four_lepton_pt | 0% | 100% | 1 |
| an_ht_plus_met | 0% | 100% | 1 |
| an_largeR_lead_eta | 0% | 0% | 1 |
| an_largeR_mass | 0% | 100% | 1 |
| an_meff | 0% | 100% | 1 |
| an_met_sig | 0% | 100% | 1 |
| an_njet4 | 0% | 100% | 1 |
| an_reco_w_jj | 0% | 100% | 1 |
| an_tau_count | 0% | 100% | 1 |
| an_tau_lead_pt | 0% | 100% | 1 |
| an_third_lep_pt | 0% | 100% | 1 |
| an_trilepton_z | 0% | 100% | 1 |

## Example failures (v32, weakest families)

**an_largeR_lead_eta** — an_gen/medium

```
```python
def largeR_abs_eta_mean(path):
    import uproot, awkward as ak, numpy as np, vector
    vector.register_awkward()
    V = ['lep_n','lep_pt','lep_eta','lep_phi','lep_e','lep_charge','lep_type',
         'tau_n','tau_pt','tau_eta','tau_phi','tau_e','tau_charge','tau_isTight',
         'largeRJet_n','largeRJet_pt','largeRJet_eta','largeRJet_phi','largeRJet_m',
         'jet_n','jet_pt','jet_eta','jet_phi','jet_e','jet_btag_quantile','met','met_phi']
    a = uproot.open(path)['analysis'].arrays(V, library='ak')
    a = a[a['largeRJet_n'] >= 1]
    return float(ak.mean(abs(a['largeRJet_e
```
