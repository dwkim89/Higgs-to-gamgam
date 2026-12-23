# H→γγ LoRA SFT — run `v8_1.5B_format_kb`

> v6 + full KB (units + methods chunks) + V8 format: verdict families answer with code, mgg names variables, extra train phrasings for ID code families, c_weight test wording now names the dict keys (test fix). Seed 0.

**Findings:** Format fixes work on ID: ID 86.9% -> 89.4%; crack 4->8, ptm_cut 4->8, c_weight 0->8 (test wording now names the keys), expected 6->8. New failures: mgg 2->0 (with the test wording 'm^2 = ...' the model prints m^2 and forgets the sqrt), c_crack 0/8 (reads 'strictly between 1.37 and 1.52' as list membership), c_pull 4/8 (same KB pull note as v6d). OOD 33.9% -> 21.4%: mu prints only mu (not dmu), ndf forgets the Gaussian parameters, sig_asimov misplaces a bracket, chi2_verdict writes wrong if-logic - the notes are retrieved (correct chunk in every case checked) but the 1.5B model does not apply them reliably. Retention 82.5% -> 87.5%. Overall 76.9%.

Settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`

Model `Qwen/Qwen2.5-1.5B-Instruct` · LoRA r=16 on all linear layers · 18.5M trainable of 1562M params · 2 epochs · 1282 train examples · 3087s on Apple MPS.

**Headline:** overall accuracy base **40.4%** → LoRA **76.9%** (n=312). ID 36.1% → 89.4%; OOD 26.8% → 21.4%.

**Forgetting check:** on general tasks never trained on (plain Python, general knowledge), base **82%** → LoRA **88%** (n=40). A drop here means the adapter has degraded abilities outside the fine-tuning domain (catastrophic forgetting). The `retain/general` curve in the training plot tracks it per epoch.

## 1. Data and leakage control

| split | stats | physics | analysis_facts | code | general |
|---|---|---|---|---|---|
| train | 500 | 150 | 32 | 600 | 0 |
| test_id | 80 | 24 | 16 | 96 | 0 |
| test_ood | 32 | 0 | 8 | 16 | 0 |
| test_retain | 0 | 0 | 0 | 0 | 40 |

Every answer is auto-graded: numeric tolerance (2%), label choice, required keywords, or **executing generated code against hidden test cases**.

Leakage rules: (1) **OOD families** (Asimov significance, signal strength μ, ndf, χ²-verdict, awkward mask, polyfit) never appear in training; (2) **ID families** use a phrasing template not used in train and parameter draws disjoint from train; (3) test inputs for code are hidden random cases.

| check | result |
|---|---|
| exact prompt overlap test↔train | 0 |
| exact answer overlap test↔train | 0 |
| OOD families present in train | none |
| reference answers failing own grader | 0 |
| RAG: gold chunk in top-2 (fact test rows) | 96% |
| max prompt similarity, raw (mean / max) ID | 0.07 / 0.77 |
| … OOD | 0.01 / 0.25 |
| max prompt similarity, numbers masked ID | 0.07 / 0.77 |
| … OOD | 0.04 / 0.25 |

Reading: ID tests share *problem structure* with train (high masked similarity is expected — that is what ID means) but not parameters, phrasing or answers. `analysis_facts` ID tests are only re-phrasings of facts seen in training, so that category measures recall, not generalisation. OOD is the fair test of transfer.

![leak](plots/leakage.png)

## 2. Training dynamics
![train](plots/training.png)

| held-out group | loss epoch 0 | loss final |
|---|---|---|
| id/stats | 1.28 | 0.00 |
| id/physics | 0.73 | 0.01 |
| id/code | 0.34 | 0.00 |
| id/analysis_facts | 0.66 | 0.03 |
| ood/stats | 1.14 | 0.95 |
| ood/code | 0.67 | 0.99 |
| ood/analysis_facts | 1.41 | 1.38 |
| retain/general | 0.57 | 0.29 |

Loss is computed on answer tokens only. A group whose loss stops improving (or rises) while train loss falls signals overfitting.

## 3. Accuracy
![cat](plots/acc_category.png)

| category | split | n | base | LoRA | Δ |
|---|---|---|---|---|---|
| stats | id | 80 | 61% [50%,71%] | 99% [93%,100%] | +38% |
| physics | id | 24 | 0% [0%,14%] | 67% [47%,82%] | +67% |
| analysis_facts | id | 16 | 56% [33%,77%] | 94% [72%,99%] | +38% |
| code | id | 96 | 21% [14%,30%] | 86% [78%,92%] | +66% |
| stats | ood | 32 | 34% [20%,52%] | 12% [5%,28%] | -22% |
| analysis_facts | ood | 8 | 50% [22%,78%] | 38% [14%,69%] | -12% |
| code | ood | 16 | 0% [0%,19%] | 31% [14%,56%] | +31% |
| general | retain | 40 | 82% [68%,91%] | 88% [74%,95%] | +5% |

**Format-agnostic accuracy** (correct number/label anywhere in the output, not only after `Final answer:`) — separates 'knows the answer' from 'follows the format':

| category | split | base | LoRA |
|---|---|---|---|
| stats | id | 57% | 90% |
| physics | id | 12% | 4% |
| analysis_facts | id | 56% | 94% |
| code | id | 21% | 86% |
| stats | ood | 53% | 12% |
| analysis_facts | ood | 50% | 38% |
| code | ood | 0% | 31% |
| general | retain | 82% | 88% |

**By difficulty**

| difficulty | split | n | base | LoRA |
|---|---|---|---|---|
| easy | id | 128 | 50% | 89% |
| easy | ood | 8 | 50% | 38% |
| easy | retain | 32 | 78% | 84% |
| medium | id | 88 | 16% | 90% |
| medium | ood | 24 | 17% | 0% |
| medium | retain | 8 | 100% | 100% |
| hard | ood | 24 | 29% | 38% |

**By problem family**

![fam](plots/acc_family.png)

## 4. Behaviour beyond accuracy
![beh](plots/behaviour.png)

| model | format compliance | repetition | length / reference | mean words |
|---|---|---|---|---|
| base | 88% | 0.016 | 5.69 | 79 |
| lora | 92% | 0.000 | 1.28 | 17 |

Format compliance = ends with `Final answer:` (numeric/label tasks) or contains a code block (code tasks). Repetition = share of repeated word 4-grams (degeneration).

## 5. Examples (intermediate reasoning and final answers)

**stats / id / z_label — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[p-values and significance labels] One-sided p-value p = 0.5 * erfc(Z/sqrt(2)). Below 3 sigma is inconclusive, 3-5 sigma is evidence, 5 sigma or more is an observation. The pull of a bin is (data - bkg)/sqrt(bkg). A Gaussian FWHM is 2 sqrt(2 ln 2) sigma = 2.3548 sigma.<br>[Significance formulas] Simple significance Z = s/sqrt(b); with signal uncertainty Z = s/sqrt(s+b). The profile-l … |
| reference | Thresholds: 3 sigma evidence, 5 sigma observation. 3.9 sigma is evidence.<br>Final answer: evidence |
| base (✓) | To determine if a significance of 3.9 sigma counts as inconclusive, evidence, or observation:<br><br>1. **Inconclusive**: If the significance is below 3 sigma, it's considered inconclusive. This means there isn't enough data to claim either evidence or an observation yet.<br>   \[<br>   \text{If } p < 0.5 \times \text{erfc}(Z/\sqrt{2}) \text{ then it's inconclusive}<br>   \]<br><br>2. **Evidence**: If the significance is between 3 and 5  … |
| LoRA (✗) | Thresholds: 3 sigma evidence, 5 sigma observation. 3.9 sigma is inconclusive.<br>Final answer: inconclusive |

**stats / id / units — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Units and expected yields] 1 pb = 1000 fb, 1 GeV = 1000 MeV, 1 TeV = 1000 GeV. Expected events N = sigma * L * efficiency; with sigma in pb and L in fb^-1 this is N = sigma[pb] * 1000 * L[fb^-1] * efficiency. Yields scale linearly with luminosity.<br>[Integrated luminosity] The integrated luminosity is 3.2 fb^-1 for 2015 and 33.0 fb^-1 for 2016, 36.2 fb^-1 in total. The open-data pa … |
| reference | 1 fb = 0.001 pb.<br>```python<br>import math<br>print(370326.0*0.001)<br>``` |
| base (✓) | To convert from fb to pb, we use the conversion factor:<br>\[ \text{pb} = \frac{\text{fb}}{1000} \]<br><br>Given \( \text{fb} = 370326.0 \), we can calculate the equivalent in pb as follows:<br><br>```python<br># Given values<br>fb_value = 370326.0<br><br># Conversion factor from fb to pb<br>conversion_factor = 1 / 1000<br><br># Calculate pb<br>pb_value = fb_value * conversion_factor<br><br>print(pb_value)<br>```<br><br>Running this code will output the number of picoba … |
| LoRA (✓) | 1 fb = 0.001 pb.<br>```python<br>import math<br>print(370326.0*0.001)<br>``` |

**physics / id / mgg — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Data periods and event counts] All 16 Run 2 data periods in the release are used: 6 from 2015 (periods D, E, F, G, H, J) and 10 from 2016 (periods A, B, C, D, E, F, G, I, K, L). The GamGa … |
| reference | For massless photons m = sqrt(2 pT1 pT2 (cosh(d_eta) - cos(d_phi))).<br>```python<br>import math<br>pt1, eta1, phi1 = 79.4, 0.49, 1.76<br>pt2, eta2, phi2 = 74.5, -0.85, 1.11<br>print(math.sqrt(2*pt1*pt2*(math.cosh(eta1-eta2)-math.cos(phi1-phi2))))<br>``` |
| base (✗) | The formula to calculate \(m^2\) for two photons is given by:<br>\[ m^2 = 2 \cdot p_{T1} \cdot p_{T2} \cdot (\cos(\Delta\eta) - \cos(\Delta\phi)) \]<br>where \(p_{T1}\) and \(p_{T2}\) are the transverse momenta of the first and second photons respectively, and \(\Delta\eta\) and \(\Delta\phi\) are their pseudorapidities separated by the angle between them.<br><br>Given the values:<br>- Photon 1: \(p_{T1} = 79.4 \text{ GeV}\)<br>- Phot … |
| LoRA (✗) | For massless photons m^2 = 2 pT1 pT2 (cosh(d_eta) - cos(d_phi)).<br>```python<br>import math<br>pt1, eta1, phi1 = 79.4, 0.49, 1.76<br>pt2, eta2, phi2 = 74.5, -0.85, 1.11<br>print(2*pt1*pt2*(math.cosh(eta1-eta2)-math.cos(phi1-phi2)))<br>``` |

**physics / id / ptm_cut — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Event wit … |
| reference | Both pT/m ratios must exceed their cuts (0.35 leading, 0.25 subleading).<br>```python<br>pt1, pt2, m = 73.2, 42.9, 109<br>print('passes' if pt1/m > 0.35 and pt2/m > 0.25 else 'fails')<br>``` |
| base (✗) | To determine if the event passes or fails the pT/m selection, we need to calculate the ratio of the transverse momentum of the photons to their invariant mass:<br><br>```python<br>pT_over_mass = photon_pT / diphoton_mass<br>print(pT_over_mass)<br>```<br><br>The calculation yields approximately `2.8`, which is greater than `0.35`. Therefore, this event **fails** the pT/m selection criterion. |
| LoRA (✓) | Both pT/m ratios must exceed their cuts (0.35 leading, 0.25 subleading).<br>```python<br>pt1, pt2, m = 73.2, 42.9, 109<br>print('passes' if pt1/m > 0.35 and pt2/m > 0.25 else 'fails')<br>``` |

**analysis_facts / id / facts — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Data periods and event counts] All 16 Run 2 data periods in the release are used: 6 from 2015 (periods D, E, F, G, H, J) and 10 from 2016 (periods A, B, C, D, E, F, G, I, K, L). The GamGam skim holds 3,578,295 events from 2015 and 32,985,849 events from 2016.<br>[Isolation choice] A topoetcone40 < 0.022 pT cut removed about 54% of the signal and was dropped; tight ID plus isLooseIso … |
| reference | All 16 Run 2 periods in the release: 6 from 2015 and 10 from 2016, 36.2 fb^-1 in total. |
| base (✗) | The data periods used in this analysis include:<br><br>- **2015**: Periods D, E, F, G, H, J (6 out of 16 total)<br>- **2016**: Periods A, B, C, D, E, F, G, I, K, L (10 out of 16 total)<br><br>These data periods cover a significant portion of the Run 2 dataset, providing ample material to study the decay H->γγ. |
| LoRA (✗) | All 16 Run 2 periods in the release: 6 from 2015 and 10 from 2016. |

**analysis_facts / id / facts — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[MC sum of weights] sum_of_weights is 5,660,115 for ggH (343981), 299,915.7 for VBF (346214) and 3,083,771 for the diphoton background (364352).<br>[MC event weight] weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000.<br><br>Question: Please explain briefly. What is the sum of weights of  … |
| reference | 5,660,115. |
| base (✓) | The sum of weights for the ggH sample is given as 5,660,115. This value represents the total number of events simulated for the ggH process across all MC samples. |
| LoRA (✓) | 5,660,115. |

**code / id / c_pull — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[p-values and significance labels] One-sided p-value p = 0.5 * erfc(Z/sqrt(2)). Below 3 sigma is inconclusive, 3-5 sigma is evidence, 5 sigma or more is an observation. The pull of a bin is (data - bkg)/sqrt(bkg). A Gaussian FWHM is 2 sqrt(2 ln 2) sigma = 2.3548 sigma.<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV,  … |
| reference | ```python<br>import numpy as np<br><br>def residual_pull(data, bkg):<br>    data, bkg = np.asarray(data, float), np.asarray(bkg, float)<br>    return ((data - bkg) / np.sqrt(data)).tolist()<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br>def residual_pull(data, bkg):<br>    """<br>    Calculate the residuals and their associated pull values given data and background estimates.<br><br>    Parameters:<br>        data (np.array): Data points.<br>        bkg (np.array): Background estimate per bin.<br><br>    Returns:<br>        tuple: A tuple containing the residuals and their corresponding pull values.<br>    """<br>    residuals = data - bkg<br>    std_devs … |
| LoRA (✗) | ```python<br>import numpy as np<br><br>def residual_pull(data, bkg):<br>    data, bkg = np.asarray(data, float), np.asarray(bkg, float)<br>    return ((data - bkg) / np.sqrt(bkg)).tolist()<br><br>``` |

**code / id / c_awk_above — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Isolation choice] A topoetcone40 < 0.022 pT cut removed about 54% of the signal and was dropped; tight ID plus isLooseIso reproduces the open-data paper at 10 fb^-1 (85.6k data events, 39 … |
| reference | ```python<br>import awkward as ak<br><br>def n_above(photon_pt):<br>    return ak.sum(photon_pt > 25, axis=1)<br><br>``` |
| base (✗) | ```python<br>import awkward as ak<br><br># Assuming 'events' is your dataset containing 'photon_pt'<br>n_above = ak.sum(events['photon_pt'] > 25)<br>print(n_above)<br>```<br><br>This code snippet uses Awkward Array to sum over all entries in the 'photon_pt' array where the value is greater than 25. The result will be printed out. |
| LoRA (✓) | ```python<br>import awkward as ak<br><br>def n_above(photon_pt):<br>    return ak.sum(photon_pt > 25, axis=1)<br><br>``` |

**stats / ood / mu — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Signal strength] The signal strength is mu = N_fit / N_SM (fitted signal yield over the Standard Model expectation); its uncertainty is dmu = dN_fit / N_SM. mu = 1 means the SM rate.<br>[Degrees of freedom] ndf = number of bins - number of free fit parameters. A polynomial of order n has n+1 parameters; a Gaussian has amplitude, mean and width, and a parameter that is fixed (e.g. th … |
| reference | mu = N_fit/N_SM and dmu = dN/N_SM.<br>```python<br>import math<br>print((641/770, 157/770))<br>``` |
| base (✗) | ```python<br># Given values<br>N_fit = 641<br>dN_fit = 157<br><br># Compute mu<br>mu = N_fit / N_SM<br><br># Compute dmu<br>dmu = dN_fit / N_SM<br><br># Print results<br>print(f"mu = {mu:.3f} +/- {dmu:.3f}")<br>```<br>Output:<br>```<br>mu = 0.849 +/- 0.114<br>``` |
| LoRA (✗) | mu = N_fit / N_SM, dmu = dN_fit / N_SM.<br>```python<br>import math<br>print(641/770)<br>``` |

**stats / ood / sig_asimov — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Significance formulas] Simple significance Z = s/sqrt(b); with signal uncertainty Z = s/sqrt(s+b). The profile-likelihood (Asimov) significance, valid also when s is not small compared with b, is Z = sqrt(2((s+b) ln(1+s/b) - s)).<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2  … |
| reference | Z = sqrt(2((s+b)ln(1+s/b) - s)).<br>```python<br>import math<br>print(math.sqrt(2*((109+5200)*math.log(1+109/5200)-109)))<br>``` |
| base (✓) | ```python<br>import math<br><br># Given values<br>s = 109<br>b = 5200<br><br># Profile-likelihood Asimov significance formula<br>Z_profile_likelihood = math.sqrt(2 * ((s + b) * math.log(1 + s / b) - s))<br><br>print(Z_profile_likelihood)<br>```<br>Output:<br>```output<br>4.687444040000001<br>``` |
| LoRA (✓) | Z = sqrt(2((s+b) ln(1+s/b) - s)).<br>```python<br>import math<br>print(math.sqrt(2*((109+5200)*math.log(1+109/5200)-109)))<br>``` |

**analysis_facts / ood / facts_new — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Trigger] trigP is not required. It passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and the --trigger flag requires it.<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br><br>Question: Please  … |
| reference | No. trigP passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and --trigger requires it. |
| base (✓) | The trigP trigger is not required for the ATLAS H->γγ analysis as stated in the reference notes. It passes only about 1.2% of events, which means it is not considered part of the standard diphoton trigger in this release. The trigP trigger is turned off by default and must be explicitly enabled using the --trigger flag. |
| LoRA (✗) | No, it passes only about 1.2% of events; it is off by default and the --trigger flag requires it. |

**analysis_facts / ood / facts_new — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Plot] The plot uses the ATLAS Open Data style (mplhep) and is saved to plots/myy.png. The bottom panel is Data - Bkg, not a ratio: the signal is only about 5% of the background, so a ratio would hide the peak.<br>[p-values and significance labels] One-sided p-value p = 0.5 * erfc(Z/sqrt(2)). Below 3 sigma is inconclusive, 3-5 sigma is evidence, 5 sigma or more is an observation. The … |
| reference | The signal is only about 5% of the background, so a ratio would hide the peak; the absolute difference shows the excess directly. |
| base (✗) | The bottom panel in the plot represents "Data - Bkg," which means it shows the difference between the observed data points and the expected background-only distribution. This approach is used because the signal contribution is very small compared to the background, making a direct comparison of the data with the background alone more informative than comparing the data directly with itself after dividing by the backg … |
| LoRA (✓) | The bottom panel is Data - Bkg, not a ratio, because the signal is only about 5% of the background, so a ratio would hide the peak. |

**code / ood / c_polyfit — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br>[Awkward arrays] For jagged photon arrays: ak.num(x) gives the multiplicity per event; x[:, 0] fails on events with no entries, so use ak.pad_none(x, 2) and ak.fill_none(mask, False) for safe indexing; ak.sum/ … |
| reference | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    xc = np.asarray(x, float) - 125<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    """<br>    Fits a polynomial of specified degree to the given data points (x, y).<br>    <br>    Parameters:<br>        x (np.ndarray): Array of x-coordinates.<br>        y (np.ndarray): Array of y-coordinates corresponding to each x-coordinate.<br>        order (int): Degree of the polynomial to fit.<br>        <br>    Returns:<br>        np.ndarray: Coefficients of the polynomial f … |
| LoRA (✗) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    x, y = map(np.asarray, (x, y))<br>    b = np.polyfit((x - 125) * 0.5, y, order)<br>    return list(b)<br><br>``` |

**code / ood / c_polyfit — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Awkward arrays] For jagged photon arrays: ak.num(x) gives the multiplicity per event; x[:, 0] fails on events with no entries, so use ak.pad_none(x, 2) and ak.fill_none(mask, False) for safe indexing; ak.sum/ak.max(x, axis=1) reduce per event; boolean masks like (ak.num(x) == 2) select events.<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with i … |
| reference | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    xc = np.asarray(x, float) - 125<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    """<br>    Fit a polynomial of the specified order to the data points (x, y).<br>    <br>    Parameters:<br>        x (np.ndarray): Independent variable values.<br>        y (np.ndarray): Dependent variable values.<br>        order (int): Degree of the polynomial to fit.<br>        <br>    Returns:<br>        list: Coefficients of the polynomial in descending powers.<br>    """<br>    # Sh … |
| LoRA (✓) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    x, y = map(np.asarray, (x, y))<br>    x -= 125<br>    p = np.polyfit(x, y, order)<br>    return p.tolist()<br><br>``` |

**general / retain / g_reverse — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Significance formulas] Simple significance Z = s/sqrt(b); with signal uncertainty Z = s/sqrt(s+b). The profile-likelihood (Asimov) significance, valid also when s is not small compared with b, is Z = sqrt(2((s+b) ln(1+s/b) - s)).<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2  … |
| reference | ```python<br>def reverse_words(s):<br>    return ' '.join(s.split()[::-1])<br><br>``` |
| base (✗) | ```python<br>def reverse_words(s):<br>    # Splitting the string into words, then reversing each word individually,<br>    # and joining them back together.<br>    return " ".join(word[::-1] for word in s.split())<br><br># Example usage:<br>print(reverse_words("hello world"))  # Output: "olleh dlrow"<br>```<br><br>This function works by first splitting the input string into individual words using the `split()` method. It then reverses each word u … |
| LoRA (✗) | ```python<br>def reverse_words(s):<br>    return ' '.join(word[::-1] for word in s.split())<br><br>``` |

**general / retain / g_knowledge — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Significance formulas] Simple significance Z = s/sqrt(b); with signal uncertainty Z = s/sqrt(s+b). The profile-likelihood (Asimov) significance, valid also when s is not small compared with b, is Z = sqrt(2((s+b) ln(1+s/b) - s)).<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2  … |
| reference | H2O |
| base (✗) | The chemical formula of water is H₂O. |
| LoRA (✓) | H2O. |

## 6. Caveats
- Single run, one seed, 0.5B model; differences of a few points on n≈8 per family are noise (see CIs).
- Synthetic data are template-generated: ID accuracy partly measures template familiarity.
- Word-count repetition and keyword grading are crude proxies; code is judged only by hidden test cases, not style.
- Loss is computed on answer tokens only; the SFT objective also masks the prompt.
