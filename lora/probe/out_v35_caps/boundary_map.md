# capability boundary map

Model: `/pscratch/sd/d/dwkim89/hyy_runs/v23_merged` + adapter `lora/runs/v35_14b_balanced_s0/adapter`

**Overall** v23 100% · v35 99%

## By capability (framework)
| capability | v23 | v35 | n |
|---|---|---|---|
| awkward | 100% | 94% | 18 |
| fitting | 100% | 100% | 12 |
| h4l_mass | 100% | 100% | 6 |
| h4l_pairing | 100% | 100% | 12 |
| h4l_select | 100% | 100% | 12 |
| hist | 100% | 100% | 18 |
| kinematics | 100% | 100% | 6 |
| pyhf | 100% | 100% | 6 |
| vector | 100% | 100% | 12 |

## By difficulty
| difficulty | v23 | v35 | n |
|---|---|---|---|
| easy | 100% | 100% | 36 |
| medium | 100% | 98% | 42 |
| hard | 100% | 100% | 24 |

## By seen vs unseen (was the model trained on something similar?)
| seen | v23 | v35 | n |
|---|---|---|---|
| True | 100% | 97% | 36 |
| False | 100% | 100% | 66 |

## Per family
| family | v23 | v35 | n |
|---|---|---|---|
| aw_count_above | 100% | 100% | 6 |
| aw_deltar | 100% | 100% | 6 |
| aw_mask | 100% | 83% | 6 |
| bin_centers | 100% | 100% | 6 |
| fit_gauss | 100% | 100% | 6 |
| fit_line | 100% | 100% | 6 |
| h4l_m4l | 100% | 100% | 6 |
| h4l_ossf | 100% | 100% | 6 |
| h4l_ptcuts | 100% | 100% | 6 |
| h4l_quad_mask | 100% | 100% | 6 |
| h4l_z1 | 100% | 100% | 6 |
| hist_counts | 100% | 100% | 6 |
| kin_deltar | 100% | 100% | 6 |
| poisson_err | 100% | 100% | 6 |
| pyhf_model | 100% | 100% | 6 |
| vec_mass2 | 100% | 100% | 6 |
| vec_mass4 | 100% | 100% | 6 |

## Example failures (v35, weakest families)

**aw_mask** — awkward/medium

```
```python
import awkward as ak
def two_photon_mask(photon_pt):
    two = ak.num(photon_pt) == 2
    pt = ak.pad_none(photon_pt, 2)
    return two & (pt[:, 0] > 50) & (pt[:, 1] > 30)

```
```
