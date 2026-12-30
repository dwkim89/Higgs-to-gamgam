# capability boundary map

Model: `?`

**Overall** v23 80% · v27 80%

## By capability (framework)
| capability | v23 | v27 | n |
|---|---|---|---|
| root_func | 100% | 100% | 6 |
| root_hist | 100% | 100% | 3 |
| root_vector | 50% | 50% | 6 |

## By difficulty
| difficulty | v23 | v27 | n |
|---|---|---|---|
| easy | 100% | 100% | 3 |
| medium | 100% | 100% | 6 |
| hard | 50% | 50% | 6 |

## By seen vs unseen (was the model trained on something similar?)
| seen | v23 | v27 | n |
|---|---|---|---|
| True | nan% | nan% | 0 |
| False | 80% | 80% | 15 |

## Per family
| family | v23 | v27 | n |
|---|---|---|---|
| root_lorentz2 | 100% | 100% | 3 |
| root_lorentz4 | 0% | 0% | 3 |
| root_tf1_eval | 100% | 100% | 3 |
| root_tf1_integral | 100% | 100% | 3 |
| root_th1 | 100% | 100% | 3 |

## Example failures (v27, weakest families)

**root_lorentz4** — root_vector/hard

```
```python
import ROOT

def m4l_root(leptons):
    tot = ROOT.TLorentzVector()
    for pt, eta, phi, m in leptons:
        tot = tot + ROOT.TLorentzVector(pt, eta, phi, mass)
    return tot.M()

```
```
