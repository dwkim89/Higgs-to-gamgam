# Tier-1 capability boundary map

Model: `/pscratch/sd/d/dwkim89/hyy_runs/v15_14b_grpo_klreg_s0/sft_merged` + adapter `/global/cfs/cdirs/atlas/dwkim/projects/Higgs-to-gamgam/lora/runs/v15_14b_grpo_klreg_s0/adapter`

**Overall** SFT 64% · GRPO 67%

## By capability (framework)
| capability | SFT | GRPO | n |
|---|---|---|---|
| awkward | 33% | 33% | 18 |
| fitting | 50% | 58% | 12 |
| hist | 100% | 100% | 18 |
| kinematics | 100% | 100% | 6 |
| pyhf | 100% | 100% | 6 |
| vector | 33% | 42% | 12 |

## By difficulty
| difficulty | SFT | GRPO | n |
|---|---|---|---|
| easy | 100% | 100% | 24 |
| medium | 73% | 77% | 30 |
| hard | 0% | 6% | 18 |

## By seen vs unseen (was the model trained on something similar?)
| seen | SFT | GRPO | n |
|---|---|---|---|
| True | 73% | 77% | 30 |
| False | 57% | 60% | 42 |

## Per family
| family | SFT | GRPO | n |
|---|---|---|---|
| aw_count_above | 100% | 100% | 6 |
| aw_deltar | 0% | 0% | 6 |
| aw_mask | 0% | 0% | 6 |
| bin_centers | 100% | 100% | 6 |
| fit_gauss | 0% | 17% | 6 |
| fit_line | 100% | 100% | 6 |
| hist_counts | 100% | 100% | 6 |
| kin_deltar | 100% | 100% | 6 |
| poisson_err | 100% | 100% | 6 |
| pyhf_model | 100% | 100% | 6 |
| vec_mass2 | 67% | 83% | 6 |
| vec_mass4 | 0% | 0% | 6 |

## Example failures (GRPO, weakest families)

**aw_deltar** — awkward/hard

```
```python
import awkward as ak
import numpy as np

def delta_r12(eta, phi):
    eta, phi = ak.fill_none(ak.firsts([eta, phi]), -1.0)
    deta = eta[:, 0] - eta[:, 1]
    dphi = (phi[:, 0] - phi[:, 1] + np.pi) % (2 * np.pi) - np.pi
    return np.sqrt(deta**2 + dphi**2)

```
```

**vec_mass4** — vector/hard

```
```python
import math

def m_4l(leptons):
    m = 0
    for pt, eta, phi, mass in leptons:
        m += math.sqrt(2 * pt * mass * (math.cosh(eta - phi) - 1))
    return m

```
```

**aw_mask** — awkward/medium

```
```python
import awkward as ak

def exactly_two(photon_pt):
    return (ak.sum(photon_pt > 30, axis=1) == 1) & (ak.sum(photon_pt > 20, axis=1) == 2)

```
```
