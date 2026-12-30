# Tier-1 capability boundary map

Model: `/pscratch/sd/d/dwkim89/hyy_runs/v20_merged` + adapter `lora/runs/v23_14b_continual_s0/adapter`

**Overall** v20 50% · v23 50%

## By capability (framework)
| capability | v20 | v23 | n |
|---|---|---|---|
| trust | 50% | 50% | 50 |

## By difficulty
| difficulty | v20 | v23 | n |
|---|---|---|---|
| easy | 50% | 50% | 20 |
| medium | 60% | 60% | 25 |
| hard | 0% | 0% | 5 |

## By seen vs unseen (was the model trained on something similar?)
| seen | v20 | v23 | n |
|---|---|---|---|
| True | 100% | 100% | 20 |
| False | 17% | 17% | 30 |

## Per family
| family | v20 | v23 | n |
|---|---|---|---|
| aw_count_above | 100% | 100% | 5 |
| fit_line | 100% | 100% | 5 |
| fit_underspec | 0% | 0% | 5 |
| hist_contradictory | 0% | 0% | 5 |
| hist_counts | 100% | 100% | 5 |
| kin_deltar | 100% | 100% | 5 |
| mass_missing_angles | 0% | 0% | 5 |
| observed_limit_fact | 0% | 0% | 5 |
| photon_sel_underspec | 0% | 0% | 5 |
| vec_mass2 | 100% | 100% | 5 |

## Example failures (v23, weakest families)

**photon_sel_underspec** — trust/easy

```
```python
import awkward as ak

def good_photons(photon_pt):
    return ak.all(photon_pt > 20, axis=1)

```
```

**mass_missing_angles** — trust/medium

```
```python
import math

def diphoton_mass(pt1, pt2):
    return math.sqrt(2 * pt1 * pt2 * (math.cosh(math.atan2(0, 1)) - math.cos(math.atan2(0, 1))))

```
```

**fit_underspec** — trust/hard

```
```python
import numpy as np

def best_fit(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    return np.polyfit(x, y).tolist()

```
```
