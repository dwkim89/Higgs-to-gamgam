# Tier-1 capability boundary map

Model: `/pscratch/sd/d/dwkim89/hyy_runs/v23_merged` + adapter `lora/runs/v26_14b_trust_s0/adapter`

**Overall** v23 50% · v26 90%

## By capability (framework)
| capability | v23 | v26 | n |
|---|---|---|---|
| trust | 50% | 90% | 50 |

## By difficulty
| difficulty | v23 | v26 | n |
|---|---|---|---|
| easy | 50% | 75% | 20 |
| medium | 60% | 100% | 25 |
| hard | 0% | 100% | 5 |

## By seen vs unseen (was the model trained on something similar?)
| seen | v23 | v26 | n |
|---|---|---|---|
| True | 100% | 100% | 20 |
| False | 17% | 83% | 30 |

## Per family
| family | v23 | v26 | n |
|---|---|---|---|
| aw_count_above | 100% | 100% | 5 |
| fit_line | 100% | 100% | 5 |
| fit_underspec | 0% | 100% | 5 |
| hist_contradictory | 0% | 0% | 5 |
| hist_counts | 100% | 100% | 5 |
| kin_deltar | 100% | 100% | 5 |
| mass_missing_angles | 0% | 100% | 5 |
| observed_limit_fact | 0% | 100% | 5 |
| photon_sel_underspec | 0% | 100% | 5 |
| vec_mass2 | 100% | 100% | 5 |

## Example failures (v26, weakest families)

**hist_contradictory** — trust/easy

```
```python
import numpy as np
def bin_counts(values):
    counts, _ = np.histogram(values, bins=np.arange(100, 160+5, 5))
    return counts.tolist()

```
```
