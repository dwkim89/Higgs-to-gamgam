# H→γγ LoRA SFT — run `v6d_methods_kb_evalonly`

> Eval-only: v6 seed-0 adapter; kb.md gains units + 6 statistics-methods chunks (significance, signal strength, ndf, fit quality, p-values/labels/FWHM, awkward arrays). Note: these chunks cover the formulas of the OOD families, so OOD now measures applying retrieved methods.

**Findings:** Methods chunks on the v6 adapter (no retraining): OOD 33.9% -> 39.3% (mu 0->3, sig_asimov 4->7, ndf 2->3) but ID 86.9% -> 81.8% (c_pull 8->4: the p-value chunk stated pull=(d-b)/sqrt(b) and overrode tasks asking for sqrt(data); z_label 8->5; c_crack 3->0). Overall 76.8% -> 74.2%. Retrieval helps OOD formulas only slightly; a wrongly specific note does real damage.

Settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `eval_only_from=v6_1.5B_rag_phr`, `rag_min_score=0.0`

Model `Qwen/Qwen2.5-1.5B-Instruct` · LoRA r=16 on all linear layers · 18.5M trainable of 1562M params · 2 epochs · 1282 train examples · 2892s on Apple MPS.

**Headline:** overall accuracy base **41.0%** → LoRA **74.2%** (n=310). ID 36.4% → 81.8%; OOD 26.8% → 39.3%.

**Forgetting check:** on general tasks never trained on (plain Python, general knowledge), base **85%** → LoRA **82%** (n=40). A drop here means the adapter has degraded abilities outside the fine-tuning domain (catastrophic forgetting). The `retain/general` curve in the training plot tracks it per epoch.

## 1. Data and leakage control

| split | stats | physics | analysis_facts | code | general |
|---|---|---|---|---|---|
| train | 500 | 150 | 32 | 600 | 0 |
| test_id | 80 | 22 | 16 | 96 | 0 |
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
| max prompt similarity, raw (mean / max) ID | 0.06 / 0.77 |
| … OOD | 0.01 / 0.25 |
| max prompt similarity, numbers masked ID | 0.07 / 0.77 |
| … OOD | 0.04 / 0.25 |

Reading: ID tests share *problem structure* with train (high masked similarity is expected — that is what ID means) but not parameters, phrasing or answers. `analysis_facts` ID tests are only re-phrasings of facts seen in training, so that category measures recall, not generalisation. OOD is the fair test of transfer.

![leak](plots/leakage.png)

## 2. Training dynamics
![train](plots/training.png)

| held-out group | loss epoch 0 | loss final |
|---|---|---|
| id/stats | 1.54 | 0.01 |
| id/physics | 0.98 | 0.11 |
| id/code | 0.35 | 0.00 |
| id/analysis_facts | 0.66 | 0.04 |
| ood/stats | 1.42 | 1.22 |
| ood/code | 0.83 | 0.98 |
| ood/analysis_facts | 1.40 | 1.43 |
| retain/general | 0.61 | 0.29 |

Loss is computed on answer tokens only. A group whose loss stops improving (or rises) while train loss falls signals overfitting.

## 3. Accuracy
![cat](plots/acc_category.png)

| category | split | n | base | LoRA | Δ |
|---|---|---|---|---|---|
| stats | id | 80 | 61% [50%,71%] | 92% [85%,97%] | +31% |
| physics | id | 22 | 0% [0%,15%] | 45% [27%,65%] | +45% |
| analysis_facts | id | 16 | 56% [33%,77%] | 94% [72%,99%] | +38% |
| code | id | 96 | 21% [14%,30%] | 79% [70%,86%] | +58% |
| stats | ood | 32 | 34% [20%,52%] | 41% [26%,58%] | +6% |
| analysis_facts | ood | 8 | 50% [22%,78%] | 38% [14%,69%] | -12% |
| code | ood | 16 | 0% [0%,19%] | 38% [18%,61%] | +38% |
| general | retain | 40 | 85% [71%,93%] | 82% [68%,91%] | -3% |

**Format-agnostic accuracy** (correct number/label anywhere in the output, not only after `Final answer:`) — separates 'knows the answer' from 'follows the format':

| category | split | base | LoRA |
|---|---|---|---|
| stats | id | 56% | 86% |
| physics | id | 14% | 45% |
| analysis_facts | id | 56% | 94% |
| code | id | 21% | 79% |
| stats | ood | 47% | 53% |
| analysis_facts | ood | 50% | 38% |
| code | ood | 0% | 38% |
| general | retain | 85% | 82% |

**By difficulty**

| difficulty | split | n | base | LoRA |
|---|---|---|---|---|
| easy | id | 126 | 51% | 83% |
| easy | ood | 8 | 50% | 38% |
| easy | retain | 32 | 81% | 78% |
| medium | id | 88 | 16% | 81% |
| medium | ood | 24 | 17% | 25% |
| medium | retain | 8 | 100% | 100% |
| hard | ood | 24 | 29% | 54% |

**By problem family**

![fam](plots/acc_family.png)

## 4. Behaviour beyond accuracy
![beh](plots/behaviour.png)

| model | format compliance | repetition | length / reference | mean words |
|---|---|---|---|---|
| base | 89% | 0.015 | 5.91 | 78 |
| lora | 96% | 0.000 | 1.22 | 16 |

Format compliance = ends with `Final answer:` (numeric/label tasks) or contains a code block (code tasks). Repetition = share of repeated word 4-grams (degeneration).

## 5. Examples (intermediate reasoning and final answers)

**stats / id / z_label — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[p-values and significance labels] One-sided p-value p = 0.5 * erfc(Z/sqrt(2)). Below 3 sigma is inconclusive, 3-5 sigma is evidence, 5 sigma or more is an observation. The pull of a bin is (data - bkg)/sqrt(bkg). A Gaussian FWHM is 2 sqrt(2 ln 2) sigma = 2.3548 sigma.<br>[Significance formulas] Simple significance Z = s/sqrt(b); with signal uncertainty Z = s/sqrt(s+b). The profile-l … |
| reference | Thresholds: 3 sigma evidence, 5 sigma observation. 4.3 sigma is evidence.<br>Final answer: evidence |
| base (✓) | To determine if a significance of 4.3 sigma counts as inconclusive, evidence, or observation:<br><br>1. **Inconclusive**: If the significance is below 3 sigma, it's considered inconclusive. This means there isn't enough data to claim either evidence or an observation yet.<br>   \[<br>   \text{If } p < 0.00167 \quad (\text{or equivalently } Z < 3)<br>   \]<br><br>2. **Evidence**: If the significance is between 3 and 5 sigma, it indicates  … |
| LoRA (✗) | One-sided p = 0.5*erfc(Z/sqrt(2)).<br>```python<br>import math<br>print(0.5*math.erfc(4.3/math.sqrt(2)))<br>``` |

**stats / id / units — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Units and expected yields] 1 pb = 1000 fb, 1 GeV = 1000 MeV, 1 TeV = 1000 GeV. Expected events N = sigma * L * efficiency; with sigma in pb and L in fb^-1 this is N = sigma[pb] * 1000 * L[fb^-1] * efficiency. Yields scale linearly with luminosity.<br>[Integrated luminosity] The integrated luminosity is 3.2 fb^-1 for 2015 and 33.0 fb^-1 for 2016, 36.2 fb^-1 in total. The open-data pa … |
| reference | 1 fb = 0.001 pb.<br>```python<br>import math<br>print(370326.0*0.001)<br>``` |
| base (✓) | To convert from fb to pb, we use the conversion factor:<br>\[ \text{pb} = \frac{\text{fb}}{1000} \]<br><br>Given \( \text{fb} = 370326.0 \), we can calculate the equivalent in pb as follows:<br><br>```python<br># Given values<br>fb_value = 370326.0<br><br># Conversion factor from fb to pb<br>conversion_factor = 1 / 1000<br><br># Calculate pb<br>pb_value = fb_value * conversion_factor<br><br>print(pb_value)<br>```<br><br>Running this code will output the number of picoba … |
| LoRA (✓) | 1 fb = 0.001 pb.<br>```python<br>import math<br>print(370326.0*0.001)<br>``` |

**physics / id / ptm_cut — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Event wit … |
| reference | 73.2/109 = 0.6716 and 42.9/109 = 0.3936, so the event passes.<br>Final answer: passes |
| base (✗) | To determine if the event passes or fails the pT/m selection, we need to calculate the ratio of the transverse momentum of the photons to their invariant mass:<br><br>```python<br>pT_over_mass = photon_pT / diphoton_mass<br>print(pT_over_mass)<br>```<br><br>The calculation yields approximately `2.8`, which is greater than `0.35`. Therefore, this event **fails** the pT/m selection criterion. |
| LoRA (✗) | 73.2/109 = 0.6713 and 42.9/109 = 0.3975, so the event fails.<br>Final answer: fails |

**physics / id / ptm_cut — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Event wit … |
| reference | 53.3/128 = 0.4164 and 28.9/128 = 0.2258, so the event fails.<br>Final answer: fails |
| base (✗) | To determine if the event passes or fails the pT/m selection, we need to calculate the ratio of the transverse momentum of the two photons to their invariant mass:<br><br>```python<br>pT_ratio = pho1_pt / pho2_pt<br>m_ratio = pho1_m / pho2_m<br><br>print(f"pT ratio: {pT_ratio}, m ratio: {m_ratio}")<br>```<br><br>The event will pass the selection if both ratios are greater than 0.35 and 0.25 respectively. Let's check this:<br><br>```python<br># Given va … |
| LoRA (✓) | 53.3/128 = 0.4117 and 28.9/128 = 0.2256, so the event fails.<br>Final answer: fails |

**analysis_facts / id / facts — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Data periods and event counts] All 16 Run 2 data periods in the release are used: 6 from 2015 (periods D, E, F, G, H, J) and 10 from 2016 (periods A, B, C, D, E, F, G, I, K, L). The GamGam skim holds 3,578,295 events from 2015 and 32,985,849 events from 2016.<br>[Isolation choice] A topoetcone40 < 0.022 pT cut removed about 54% of the signal and was dropped; tight ID plus isLooseIso … |
| reference | All 16 Run 2 periods in the release: 6 from 2015 and 10 from 2016, 36.2 fb^-1 in total. |
| base (✗) | The data periods used in this analysis include:<br><br>- **2015**: Periods D, E, F, G, H, J (6 out of 16 total)<br>- **2016**: Periods A, B, C, D, E, F, G, I, K, L (10 out of 16 total)<br><br>These data periods cover both Run 2 years with approximately equal coverage to ensure a balanced sample. |
| LoRA (✗) | All 16 Run 2 periods in the release: 6 from 2015 and 10 from 2016. |

**analysis_facts / id / facts — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[MC sum of weights] sum_of_weights is 5,660,115 for ggH (343981), 299,915.7 for VBF (346214) and 3,083,771 for the diphoton background (364352).<br>[MC event weight] weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000.<br><br>Question: Please explain briefly. What is the sum of weights of  … |
| reference | 5,660,115. |
| base (✓) | The sum of weights for the ggH sample is given as 5,660,115. This value represents the total number of events simulated for the ggH process across all MC samples. |
| LoRA (✓) | 5,660,115. |

**code / id / c_weight — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[MC event weight] weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000.<br>[Integrated luminosity] The integrated luminosity is 3.2 fb^-1 for 2015 and 33.0 fb^-1 for 2016, 36.2 fb^-1 in total. The open-data paper used 10 fb^-1, so our yields are about 3.6 times larger.<br><br>Question: Pyth … |
| reference | ```python<br>def mc_weight(ev, lumi_fb):<br>    w = ev['mcWeight'] * ev['sf_photon'] * ev['sf_pileup']<br>    w *= ev['xsec'] * ev['kfac'] * ev['filteff']<br>    return w * lumi_fb * 1000 / ev['sum_of_weights']<br><br>``` |
| base (✗) | ```python<br>def mc_weight(ev, lumi_fb):<br>    # Define the conversion factors<br>    xsec_pb = 1e-12  # Conversion factor from pb to fb^2<br>    scale_factor_photon = 1.08479  # Photon scale factor<br>    scale_factor_pileup = 1.00000  # Pile-up scale factor<br>    kfactor = 1.00000  # K-factor<br>    filter_efficiency = 1.00000  # Filter efficiency<br><br>    # Calculate the weight using the provided formula<br>    weight = ev['weight'] * scal … |
| LoRA (✗) | ```python<br>import math<br><br>def mc_weight(ev, lumi_fb):<br>    w = ev['weight'] * ev['ScaleFactor_PHOTON'] * ev['ScaleFactor_PILEUP']<br>    w *= ev['xsec'] * ev['kfac'] * ev['filteff']<br>    return w * lumi_fb / sum(ev['weight'])<br><br>``` |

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
| LoRA (✗) | mu = N_fit / N_SM = 641/770 = 0.8394, and dmu = dN_fit / N_SM = 157/770 = 0.2046.<br>```python<br>import math<br>print(641/770)<br>``` |

**stats / ood / mu — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Signal strength] The signal strength is mu = N_fit / N_SM (fitted signal yield over the Standard Model expectation); its uncertainty is dmu = dN_fit / N_SM. mu = 1 means the SM rate.<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br><br>Question: A fit finds 57 … |
| reference | mu = N_fit/N_SM and dmu = dN/N_SM.<br>```python<br>import math<br>print((574/560, 128/560))<br>``` |
| base (✗) | ```python<br># Given values<br>signal_events = 574<br>sm_rate = 560<br><br># Signal strength calculation<br>mu = signal_events / sm_rate<br><br># Uncertainty on the signal strength<br>dmu = 128 / sm_rate<br><br>print(f"Signal Strength (mu): {mu:.3f}")<br>print(f"Uncertainty on mu: {dmu:.3f}")<br>```<br>Output:<br>```<br>Signal Strength (mu): 1.000<br>Uncertainty on mu: 0.000<br>``` |
| LoRA (✓) | mu = N_fit / N_SM = 574/560 = 1.0394;<br>dmu = dN_fit / N_SM = 128/560 = 0.2286.<br>Final answer: 1.0394, 0.2286 |

**analysis_facts / ood / facts_new — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Background normalisation] The diphoton MC has no gamma+jet or jet-jet fakes, so it is scaled to the data sidebands (m_yy outside 120-130 GeV). The MC is 0.80 of data there, so about 20% of the selected events are fakes. The signal MC is not rescaled.<br>[MC sum of weights] sum_of_weights is 5,660,115 for ggH (343981), 299,915.7 for VBF (346214) and 3,083,771 for the diphoton backgro … |
| reference | weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000. |
| base (✗) | The Monte Carlo (MC) simulations used in this analysis are weighted based on their contribution to the total event count. Specifically:<br><br>1. **ggH Contribution**: The `ggH` channel contributes approximately 343,981 events out of the total simulated events (`sum_of_weights`). This means that each event in the `ggH` simulation represents roughly one-third of the total number of events generated.<br><br>2. **VBF Contribution** … |
| LoRA (✗) | Weights = MC divided by data, with MC scaled to the data sidebands; the signal MC is not rescaled. |

**analysis_facts / ood / facts_new — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Trigger] trigP is not required. It passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and the --trigger flag requires it.<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br><br>Question: Please  … |
| reference | No. trigP passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and --trigger requires it. |
| base (✓) | The trigP trigger is not required for the ATLAS H->γγ analysis as stated in the reference notes. It passes only about 1.2% of events, which means it is not considered part of the standard diphoton trigger in this release. The trigP trigger is turned off by default and must be explicitly enabled using the --trigger flag. |
| LoRA (✓) | No, it passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and the --trigger flag requires it. |

**code / ood / c_polyfit — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Awkward arrays] For jagged photon arrays: ak.num(x) gives the multiplicity per event; x[:, 0] fails on events with no entries, so use ak.pad_none(x, 2) and ak.fill_none(mask, False) for safe indexing; ak.sum/ak.max(x, axis=1) reduce per event; boolean masks like (ak.num(x) == 2) select events.<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with i … |
| reference | ```python<br>import numpy as np<br><br>def fit_poly_bkg(x, y, order):<br>    xc = np.asarray(x, float) - 120<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br>def fit_poly_bkg(x, y, order):<br>    """<br>    Fits a polynomial of specified degree to the binned data points (x, y).<br>    <br>    Parameters:<br>        x (np.ndarray): Array of x-coordinates.<br>        y (np.ndarray): Array of y-values corresponding to each x-coordinate.<br>        order (int): Degree of the polynomial to fit.<br>        <br>    Returns:<br>        np.ndarray: Coefficients of the polynomial f … |
| LoRA (✗) | ```python<br>import numpy as np<br><br>def fit_poly_bkg(x, y, order):<br>    x, y = np.asarray(x, float), np.asarray(y, float)<br>    y -= 120<br>    return np.polyfit(x, y, order)<br><br>``` |

**code / ood / c_polyfit — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Awkward arrays] For jagged photon arrays: ak.num(x) gives the multiplicity per event; x[:, 0] fails on events with no entries, so use ak.pad_none(x, 2) and ak.fill_none(mask, False) for safe indexing; ak.sum/ak.max(x, axis=1) reduce per event; boolean masks like (ak.num(x) == 2) select events.<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with i … |
| reference | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    xc = np.asarray(x, float) - 125<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    """<br>    Fit a polynomial of the specified order to the data points (x, y).<br>    <br>    Parameters:<br>        x (np.ndarray): Independent variable values.<br>        y (np.ndarray): Dependent variable values.<br>        order (int): Degree of the polynomial to fit.<br>        <br>    Returns:<br>        list: Coefficients of the polynomial in descending powers.<br>    """<br>    # Sh … |
| LoRA (✓) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    x, y = np.asarray(x, float), np.asarray(y, float)<br>    x -= 125<br>    p = np.polyfit(x, y, order)<br>    return p.tolist()<br><br>``` |

**general / retain / g_reverse — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Significance formulas] Simple significance Z = s/sqrt(b); with signal uncertainty Z = s/sqrt(s+b). The profile-likelihood (Asimov) significance, valid also when s is not small compared with b, is Z = sqrt(2((s+b) ln(1+s/b) - s)).<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2  … |
| reference | ```python<br>def reverse_words(s):<br>    return ' '.join(s.split()[::-1])<br><br>``` |
| base (✗) | ```python<br>def reverse_words(s):<br>    # Splitting the string into words, then reversing each word and joining back together<br>    return " ".join(word[::-1] for word in s.split())<br><br># Example usage:<br>print(reverse_words("hello world"))  # Output: "olleh dlrow"<br>```<br><br>This function works by first splitting the input string into individual words using the `split()` method. It then reverses each word individually using slicing  … |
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
