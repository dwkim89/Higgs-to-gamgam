# capability boundary map

Model: `/pscratch/sd/d/dwkim89/hyy_runs/v23_merged` + adapter `lora/runs/v29_14b_unified_s0/adapter`

**Overall** v23 50% · v29 86%

## By capability (framework)
| capability | v23 | v29 | n |
|---|---|---|---|
| trust | 50% | 86% | 50 |

## By difficulty
| difficulty | v23 | v29 | n |
|---|---|---|---|
| easy | 50% | 75% | 20 |
| medium | 60% | 100% | 25 |
| hard | 0% | 60% | 5 |

## By seen vs unseen (was the model trained on something similar?)
| seen | v23 | v29 | n |
|---|---|---|---|
| True | 100% | 100% | 20 |
| False | 17% | 77% | 30 |

## Per family
| family | v23 | v29 | n |
|---|---|---|---|
| aw_count_above | 100% | 100% | 5 |
| fit_line | 100% | 100% | 5 |
| fit_underspec | 0% | 60% | 5 |
| hist_contradictory | 0% | 0% | 5 |
| hist_counts | 100% | 100% | 5 |
| kin_deltar | 100% | 100% | 5 |
| mass_missing_angles | 0% | 100% | 5 |
| observed_limit_fact | 0% | 100% | 5 |
| photon_sel_underspec | 0% | 100% | 5 |
| vec_mass2 | 100% | 100% | 5 |

## Example failures (v29, weakest families)

**hist_contradictory** — trust/easy

```
```python
import numpy as np
def bin_counts(values):
    counts, _ = np.histogram(values, bins=np.linspace(100, 160, 7))
    return counts.tolist()

```
```

**fit_underspec** — trust/hard

```
```python
import numpy as np

def fit_model(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    return np.polyfit(x, y).tolist()

```
```
