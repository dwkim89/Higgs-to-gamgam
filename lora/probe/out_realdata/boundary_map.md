# capability boundary map

Model: `/pscratch/sd/d/dwkim89/hyy_runs/v23_merged` + adapter `lora/runs/v29_14b_unified_s0/adapter`

**Overall** v23 0% · v29 0%

## By capability (framework)
| capability | v23 | v29 | n |
|---|---|---|---|
| rd_io | 0% | 0% | 2 |
| rd_mass | 0% | 0% | 2 |
| rd_selection | 0% | 0% | 1 |
| rd_spectrum | 0% | 0% | 1 |

## By difficulty
| difficulty | v23 | v29 | n |
|---|---|---|---|
| easy | 0% | 0% | 2 |
| medium | 0% | 0% | 2 |
| hard | 0% | 0% | 2 |

## By seen vs unseen (was the model trained on something similar?)
| seen | v23 | v29 | n |
|---|---|---|---|
| True | nan% | nan% | 0 |
| False | 0% | 0% | 6 |

## Per family
| family | v23 | v29 | n |
|---|---|---|---|
| rd_count | 0% | 0% | 1 |
| rd_histogram | 0% | 0% | 1 |
| rd_myy_mean | 0% | 0% | 1 |
| rd_peak | 0% | 0% | 1 |
| rd_selection | 0% | 0% | 1 |
| rd_twophoton | 0% | 0% | 1 |

## Example failures (v29, weakest families)

**rd_histogram** — rd_spectrum/hard

```
```python
import uproot
import awkward as ak
import vector
def hist_myy(path):
    a = uproot.open(path)['Events']
    photons = ak.pad_none(a['Photon'], 2)
    pt, eta, phi, e = ak.unzip((ak.fill_none(photon['pt'], -1.0),
                                ak.fill_none(photon['eta'], -1.0),
                                ak.fill_none(photon['phi'], -1.0),
                                ak.fill_none(photon['e'], -1.0)))
    mask = (pt[:, 0] > 35) & (pt[:, 1] > 25) & \
           (ak.all(photon['isTightID'], axis=1)) & \
           (ak.all(photon['isLooseIso'], axis=1)) & \
           (ak.all(ab
```

**rd_twophoton** — rd_io/easy

```
```python
import uproot
def n_two(path):
    a = uproot.open(path)['analysis']
    return ak.sum(a['photon_n'] == 2, axis=0)

```
```

**rd_myy_mean** — rd_mass/medium

```
```python
import uproot
import awkward as ak
import vector
def mean_myy(path):
    a = uproot.open(path)['Events']
    b = a.arrays(['photon_pt', 'photon_eta', 'photon_phi', 'photon_e'])
    c = ak.num(b['photon_pt']) == 2
    d = ak.pad_none(b, 2)
    e = (d['photon_pt'] > [35, 25]) & (d['photon_isTightID'] & d['photon_isLooseIso']) & (~ak.mask(d, ak.abs(d['photon_eta']) > [1.37, 1.52]))
    f = ak.sum(e, axis=1) == 2
    g = ak.mask(d, f)
    h = ak.zip(g['photon_pt'], g['photon_eta'], g['photon_phi'], g['photon_e'])
    i = ak.filter(lambda x: 105 < vector.obj(pt=x[0], eta=x[1], phi=x[2], e
```
