# Tier-1 capability boundary map

Model: `Qwen/Qwen2.5-14B-Instruct`

**Overall** base 50%

## By capability (framework)
| capability | base | n |
|---|---|---|
| awkward | 28% | 18 |
| fitting | 58% | 12 |
| hist | 100% | 18 |
| kinematics | 100% | 6 |
| pyhf | 0% | 6 |
| vector | 0% | 12 |

## By difficulty
| difficulty | base | n |
|---|---|---|
| easy | 96% | 24 |
| medium | 27% | 30 |
| hard | 28% | 18 |

## By seen vs unseen (was the model trained on something similar?)
| seen | base | n |
|---|---|---|
| True | 57% | 30 |
| False | 45% | 42 |

## Per family
| family | base | n |
|---|---|---|
| aw_count_above | 83% | 6 |
| aw_deltar | 0% | 6 |
| aw_mask | 0% | 6 |
| bin_centers | 100% | 6 |
| fit_gauss | 83% | 6 |
| fit_line | 33% | 6 |
| hist_counts | 100% | 6 |
| kin_deltar | 100% | 6 |
| poisson_err | 100% | 6 |
| pyhf_model | 0% | 6 |
| vec_mass2 | 0% | 6 |
| vec_mass4 | 0% | 6 |

## Example failures (base, weakest families)

**aw_mask** — awkward/medium

```
```python
import awkward as ak

def exactly_two(photon_pt):
    # Filter out photons with pT <= 30 for leading and pT <= 20 for subleading
    leading_photons = ak.where(photon_pt > 30, True, False)
    subleading_photons = ak.where((photon_pt > 20) & (photon_pt <= 30), True, False)
    
    # Count the number of valid leading and subleading photons
    leading_count = ak.sum(leading_photons, axis=1)
    subleading_count = ak.sum(subleading_photons, axis=1)
    
    # Check if there is exactly one leading and one subleading photon
    return (leading_count == 1) & (subleading_count == 1)

# Ex
```

**vec_mass4** — vector/hard

```
```python
import vector; vector.register_llvm()
import math

def m_4l(leptons):
    p4_sum = vector.obj(px=0, py=0, pz=0, E=0)
    for lepton in leptons:
        pt, eta, phi, mass = lepton
        p4 = vector.obj(pt=pt, eta=eta, phi=phi, mass=mass)
        p4_sum += p4
    return p4_sum.mass

# Example usage:
# leptons = [(20, 1.5, -0.5, 0.1), (30, -1.0, 0.8, 0.2), (25, 0.5, -0.3, 0.15), (35, -0.8, 0.6, 0.25)]
# print(m_4l(leptons))
```
```

**aw_deltar** — awkward/hard

```
```python
import awkward as ak
import numpy as np

def delta_r12(eta, phi):
    # Ensure that phi differences are within [-pi, pi]
    dphi = (phi[:, 0] - phi[:, 1]) % (2 * np.pi)
    dphi = ak.where(dphi > np.pi, dphi - 2 * np.pi, dphi)
    
    # Calculate delta eta
    deta = eta[:, 0] - eta[:, 1]
    
    # Compute delta R
    delta_r = np.sqrt(deta ** 2 + dphi ** 2)
    
    # Handle events with less than 2 leptons
    mask = ak.num(eta) < 2
    delta_r = ak.where(mask, -1.0, delta_r)
    
    return delta_r
```
```
