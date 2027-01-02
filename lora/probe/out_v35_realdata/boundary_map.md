# capability boundary map

Model: `/pscratch/sd/d/dwkim89/hyy_runs/v23_merged` + adapter `lora/runs/v35_14b_balanced_s0/adapter`

**Overall** v23 0% · v35 93%

## By capability (framework)
| capability | v23 | v35 | n |
|---|---|---|---|
| rd_gen | 0% | 75% | 4 |
| rd_io | 0% | 100% | 2 |
| rd_kin | 0% | 100% | 5 |
| rd_mass | 0% | 100% | 2 |
| rd_selection | 0% | 100% | 1 |
| rd_spectrum | 0% | 100% | 1 |

## By difficulty
| difficulty | v23 | v35 | n |
|---|---|---|---|
| easy | 0% | 100% | 2 |
| medium | 0% | 100% | 9 |
| hard | 0% | 75% | 4 |

## By seen vs unseen (was the model trained on something similar?)
| seen | v23 | v35 | n |
|---|---|---|---|
| True | nan% | nan% | 0 |
| False | 0% | 93% | 15 |

## Per family
| family | v23 | v35 | n |
|---|---|---|---|
| rd_count | 0% | 100% | 1 |
| rd_deltar_gg | 0% | 100% | 1 |
| rd_deta_gg | 0% | 100% | 1 |
| rd_dphi_gg | 0% | 100% | 1 |
| rd_fit_peak | 0% | 0% | 1 |
| rd_histogram | 0% | 100% | 1 |
| rd_lead_eta_mean | 0% | 100% | 1 |
| rd_lead_pt_mean | 0% | 100% | 1 |
| rd_myy_mean | 0% | 100% | 1 |
| rd_peak | 0% | 100% | 1 |
| rd_selection | 0% | 100% | 1 |
| rd_sideband | 0% | 100% | 1 |
| rd_sublead_pt | 0% | 100% | 1 |
| rd_sum_et | 0% | 100% | 1 |
| rd_twophoton | 0% | 100% | 1 |

## Example failures (v35, weakest families)

**rd_fit_peak** — rd_gen/hard

```
```python
def fit_peak(path):
    import uproot, awkward as ak, numpy as np, vector
    vector.register_awkward()
    V = ['photon_n','photon_pt','photon_eta','photon_phi','photon_e','photon_isTightID','photon_isLooseIso']
    a = uproot.open(path)['analysis'].arrays(V, library='ak')
    a = a[a['photon_n'] == 2]
    p = {k: a[k][:, :2] for k in V if k != 'photon_n'}
    ok = (p['photon_isTightID'][:,0] & p['photon_isTightID'][:,1] & (p['photon_pt'][:,0] > 35) & (p['photon_pt'][:,1] > 25) & p['photon_isLooseIso'][:,0] & p['photon_isLooseIso'][:,1])
    for i in (0, 1):
        ae = abs(p['phot
```
