# capability boundary map

Model: `/pscratch/sd/d/dwkim89/hyy_runs/v23_merged` + adapter `lora/runs/v31_14b_broad_s0/adapter`

**Overall** v23 0% · v31 90%

## By capability (framework)
| capability | v23 | v31 | n |
|---|---|---|---|
| rd_gen | 0% | 75% | 4 |
| rd_io | 0% | 100% | 2 |
| rd_mass | 0% | 100% | 2 |
| rd_selection | 0% | 100% | 1 |
| rd_spectrum | 0% | 100% | 1 |

## By difficulty
| difficulty | v23 | v31 | n |
|---|---|---|---|
| easy | 0% | 100% | 2 |
| medium | 0% | 80% | 5 |
| hard | 0% | 100% | 3 |

## By seen vs unseen (was the model trained on something similar?)
| seen | v23 | v31 | n |
|---|---|---|---|
| True | nan% | nan% | 0 |
| False | 0% | 90% | 10 |

## Per family
| family | v23 | v31 | n |
|---|---|---|---|
| rd_count | 0% | 100% | 1 |
| rd_fit_peak | 0% | 100% | 1 |
| rd_histogram | 0% | 100% | 1 |
| rd_lead_eta_mean | 0% | 0% | 1 |
| rd_lead_pt_mean | 0% | 100% | 1 |
| rd_myy_mean | 0% | 100% | 1 |
| rd_peak | 0% | 100% | 1 |
| rd_selection | 0% | 100% | 1 |
| rd_sideband | 0% | 100% | 1 |
| rd_twophoton | 0% | 100% | 1 |

## Example failures (v31, weakest families)

**rd_lead_eta_mean** — rd_gen/medium

```
```python
def lead_abs_eta_mean(path):
    import uproot, awkward as ak, numpy as np, vector
    vector.register_awkward()
    V = ['photon_n','photon_pt','photon_eta','photon_phi','photon_e','photon_isTightID','photon_isLooseIso']
    a = uproot.open(path)['analysis'].arrays(V, library='ak')
    a = a[a['photon_n'] == 2]
    p = {k: a[k][:, :2] for k in V if k != 'photon_n'}
    ok = (p['photon_isTightID'][:,0] & p['photon_isTightID'][:,1] & (p['photon_pt'][:,0] > 35) & (p['photon_pt'][:,1] > 25) & p['photon_isLooseIso'][:,0] & p['photon_isLooseIso'][:,1])
    for i in (0, 1):
        ae = ab
```
