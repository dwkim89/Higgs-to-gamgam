# H→γγ LoRA SFT — run `v6s1_1.5B_rag_phr_seed1`

> v6 repeated with training seed 1 (LoRA init + shuffle); data and tests identical. Measures run-to-run variance.

**Findings:** Seed check of v6 (only training seed changed; data/tests identical). Overall 76.8% -> 73.5%, ID 86.9 -> 83.2, OOD 33.9 -> 28.6: about 3 points of run-to-run noise. Stable across seeds: calc13 86.3% both, pvalue 8/8, expected 6/8, fwhm 8/8, facts 15/16 - the 5-phrasing gain is real (v5 72.5%). Seed-sensitive: c_sideband 8->3, c_polyfit 8->5, c_crack 3->0, sig_asimov 4->1; total per-family |difference| 18 rows over 38 families. Retention 82% -> 85%: g_reverse 2/8 and 3/8, so the drop repeats. Its wrong answer (reversing letters in each word) is the same one the untuned base model already gives on 3/8 rows (base 5/8), so tuning amplifies an existing confusion rather than erasing a skill; the other 4 general tasks are unchanged.

Settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=1`

Model `Qwen/Qwen2.5-1.5B-Instruct` · LoRA r=16 on all linear layers · 18.5M trainable of 1562M params · 2 epochs · 1282 train examples · 4566s on Apple MPS.

**Headline:** overall accuracy base **41.0%** → LoRA **73.5%** (n=310). ID 36.4% → 83.2%; OOD 23.2% → 28.6%.

**Forgetting check:** on general tasks never trained on (plain Python, general knowledge), base **90%** → LoRA **85%** (n=40). A drop here means the adapter has degraded abilities outside the fine-tuning domain (catastrophic forgetting). The `retain/general` curve in the training plot tracks it per epoch.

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
| id/stats | 1.54 | 0.05 |
| id/physics | 0.98 | 0.10 |
| id/code | 0.35 | 0.00 |
| id/analysis_facts | 0.66 | 0.04 |
| ood/stats | 1.42 | 1.40 |
| ood/code | 0.83 | 1.17 |
| ood/analysis_facts | 1.40 | 1.61 |
| retain/general | 0.61 | 0.36 |

Loss is computed on answer tokens only. A group whose loss stops improving (or rises) while train loss falls signals overfitting.

## 3. Accuracy
![cat](plots/acc_category.png)

| category | split | n | base | LoRA | Δ |
|---|---|---|---|---|---|
| stats | id | 80 | 65% [54%,75%] | 98% [91%,99%] | +32% |
| physics | id | 22 | 5% [1%,22%] | 45% [27%,65%] | +41% |
| analysis_facts | id | 16 | 56% [33%,77%] | 94% [72%,99%] | +38% |
| code | id | 96 | 17% [11%,25%] | 78% [69%,85%] | +61% |
| stats | ood | 32 | 28% [16%,45%] | 16% [7%,32%] | -12% |
| analysis_facts | ood | 8 | 50% [22%,78%] | 75% [41%,93%] | +25% |
| code | ood | 16 | 0% [0%,19%] | 31% [14%,56%] | +31% |
| general | retain | 40 | 90% [77%,96%] | 85% [71%,93%] | -5% |

**Format-agnostic accuracy** (correct number/label anywhere in the output, not only after `Final answer:`) — separates 'knows the answer' from 'follows the format':

| category | split | base | LoRA |
|---|---|---|---|
| stats | id | 65% | 88% |
| physics | id | 14% | 45% |
| analysis_facts | id | 56% | 94% |
| code | id | 17% | 78% |
| stats | ood | 25% | 12% |
| analysis_facts | ood | 50% | 75% |
| code | ood | 0% | 31% |
| general | retain | 90% | 85% |

**By difficulty**

| difficulty | split | n | base | LoRA |
|---|---|---|---|---|
| easy | id | 126 | 56% | 88% |
| easy | ood | 8 | 50% | 75% |
| easy | retain | 32 | 88% | 81% |
| medium | id | 88 | 9% | 76% |
| medium | ood | 24 | 21% | 17% |
| medium | retain | 8 | 100% | 100% |
| hard | ood | 24 | 17% | 25% |

**By problem family**

![fam](plots/acc_family.png)

## 4. Behaviour beyond accuracy
![beh](plots/behaviour.png)

| model | format compliance | repetition | length / reference | mean words |
|---|---|---|---|---|
| base | 88% | 0.014 | 6.63 | 87 |
| lora | 100% | 0.000 | 1.19 | 16 |

Format compliance = ends with `Final answer:` (numeric/label tasks) or contains a code block (code tasks). Repetition = share of repeated word 4-grams (degeneration).

## 5. Examples (intermediate reasoning and final answers)

**stats / id / expected — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Integrated luminosity] The integrated luminosity is 3.2 fb^-1 for 2015 and 33.0 fb^-1 for 2016, 36.2 fb^-1 in total. The open-data paper used 10 fb^-1, so our yields are about 3.6 times larger.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Compute N … |
| reference | N = sigma * L * eff, with 1 pb = 1000 fb.<br>```python<br>import math<br>print(19.236*1000*87.1*0.19)<br>``` |
| base (✗) | ```python<br># Given values<br>sigma = 19.236  # sigma in picobarns (pb)<br>L = 87.1      # luminosity in inverse femtobarns (fb^-1)<br>eff = 0.19    # efficiency<br><br># Calculate N<br>N = sigma * L * eff<br><br>print(N)<br>```<br>Output:<br>```python<br>2.943448<br>``` |
| LoRA (✗) | N = sigma * L * eff.<br>```python<br>import math<br>print(19.236*87.1*0.19)<br>``` |

**stats / id / units — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br><br>Question: Express a v … |
| reference | 1 TeV = 1000 GeV.<br>```python<br>import math<br>print(399298.95*1000)<br>``` |
| base (✗) | Formula:<br>\[ \text{GeV} = \frac{\text{TeV}}{1000} \]<br><br>Python code:<br><br>```python<br>TeV_value = 399298.95<br>GeV_value = TeV_value / 1000<br>print(gev_value)<br>```<br><br>Output:<br>```<br>399.3<br>``` |
| LoRA (✓) | 1 TeV = 1000 GeV.<br>```python<br>import math<br>print(399298.95*1000)<br>``` |

**physics / id / ptm_cut — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Event wit … |
| reference | 73.2/109 = 0.6716 and 42.9/109 = 0.3936, so the event passes.<br>Final answer: passes |
| base (✗) | To determine if the event passes or fails the pT/m selection, we need to calculate the ratio of the transverse momentum of the photons to their invariant mass:<br><br>```python<br>pT_over_mass = photon_pT / diphoton_mass<br>print(pT_over_mass)<br>```<br><br>The calculation yields approximately `2.8`, which is greater than `0.35`. Therefore, this event **fails** the pT/m selection criterion. |
| LoRA (✗) | 73.2/109 = 0.6785 and 42.9/109 = 0.3963, so the event fails.<br>Final answer: fails |

**physics / id / ptm_cut — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Event wit … |
| reference | 53.3/128 = 0.4164 and 28.9/128 = 0.2258, so the event fails.<br>Final answer: fails |
| base (✗) | To determine if the event passes or fails the pT/m selection, we need to calculate the ratio of the transverse momentum of the two photons to their invariant mass:<br><br>```python<br>pT_ratio = pho1_pt / pho2_pt<br>m_ratio = pho1_m / pho2_m<br><br>print(f"pT ratio: {pT_ratio}, m ratio: {m_ratio}")<br>```<br><br>The event will pass the selection if both ratios are greater than 0.35 and 0.25 respectively. Let's check this:<br><br>```python<br># Given va … |
| LoRA (✓) | 53.3/0.35 = 152 and 28.9/0.25 = 115.6, so the event fails.<br>Final answer: fails |

**analysis_facts / id / facts — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Data periods and event counts] All 16 Run 2 data periods in the release are used: 6 from 2015 (periods D, E, F, G, H, J) and 10 from 2016 (periods A, B, C, D, E, F, G, I, K, L). The GamGam skim holds 3,578,295 events from 2015 and 32,985,849 events from 2016.<br>[Isolation choice] A topoetcone40 < 0.022 pT cut removed about 54% of the signal and was dropped; tight ID plus isLooseIso … |
| reference | All 16 Run 2 periods in the release: 6 from 2015 and 10 from 2016, 36.2 fb^-1 in total. |
| base (✗) | The data periods used in this analysis include:<br><br>- **2015**: Periods D, E, F, G, H, J (6 out of 16 total)<br>- **2016**: Periods A, B, C, D, E, F, G, I, K, L (10 out of 16 total)<br><br>These data periods cover both Run 2 years with approximately equal coverage to ensure a balanced sample. |
| LoRA (✗) | All 16 Run 2 data periods in the release: 6 from 2015 and 10 from 2016. |

**analysis_facts / id / facts — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[MC sum of weights] sum_of_weights is 5,660,115 for ggH (343981), 299,915.7 for VBF (346214) and 3,083,771 for the diphoton background (364352).<br>[MC event weight] weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000.<br><br>Question: Please explain briefly. What is the sum of weights of  … |
| reference | 5,660,115. |
| base (✗) | The sum of weights for the ggH sample is given as 343981. This value represents the total number of events simulated for the ggH signal process within the Monte Carlo (MC) simulation framework used in this analysis. |
| LoRA (✓) | 5,660,115. |

**code / id / c_crack — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br><br> … |
| reference | ```python<br>def in_crack(eta):<br>    return 1.37 < abs(eta) < 1.52<br><br>``` |
| base (✗) | ```python<br>def in_crack(eta):<br>    return abs(eta) < 1.37 or abs(eta) > 1.52<br><br># Example usage:<br>print(in_crack(-1.4))   # True<br>print(in_crack(1.4))    # False<br>```<br><br>The function checks if the absolute value of `eta` is less than 1.37 or greater than 1.52, which corresponds to the range specified by the crack veto condition. |
| LoRA (✗) | ```python<br>def in_crack(eta):<br>    return abs(eta) < 1.37 or abs(eta) > 1.52<br><br>``` |

**code / id / c_chi2 — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Python: `red_chi` computing ch … |
| reference | ```python<br>import numpy as np<br><br>def red_chi(data, model, npar):<br>    data, model = np.asarray(data, float), np.asarray(model, float)<br>    chi2 = np.sum((data - model) ** 2 / data)<br>    return chi2 / (len(data) - npar)<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br>def red_chi(data, model, npar):<br>    """<br>    Calculate the reduced chi-squared value given data, model, and number of parameters.<br><br>    Parameters:<br>    - data: array-like, observed data points<br>    - model: callable, function representing the model to which the data is compared<br>    - npar: int, number of free parameters in the model<br>    <br>    Returns:<br>    - float, the reduced chi-squared val … |
| LoRA (✓) | ```python<br>import numpy as np<br><br>def red_chi(data, model, npar):<br>    data, model = np.asarray(data, float), np.asarray(model, float)<br>    chi2 = np.sum((data - model) ** 2 / data)<br>    return chi2 / (len(data) - npar)<br><br>``` |

**stats / ood / mu — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br><br>Question: Given N_fit = 641 +/- 157 and  … |
| reference | mu = N_fit/N_SM and dmu = dN/N_SM.<br>```python<br>import math<br>print((641/770, 157/770))<br>``` |
| base (✗) | ```python<br># Given values<br>N_fit = 641<br>dN_fit = 157<br><br>N_SM = 770<br><br>dmu = (N_fit - N_SM) / dN_fit<br>print(dmu)<br>```<br>Output:<br>-1.0000000000000002 |
| LoRA (✗) | pull = (d - N)/sqrt(N).<br>```python<br>import math<br>print((641-770)/math.sqrt(770))<br>``` |

**stats / ood / chi2_verdict — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br><br>Question: Interpret chi2/ndf = 0.73: goo … |
| reference | Acceptable range is about 0.7-1.3, so 0.73 indicates a good fit.<br>Final answer: good fit |
| base (✓) | The chi2/ndf value of 0.73 falls within the range of 0.7-1.3, which indicates a "good" fit according to the given criteria. Therefore:<br><br>**Chi2/ndf = 0.73**: Good fit |
| LoRA (✓) | chi2/ndf = chi2 divided by ndf.<br>Thresholds: 0.7-1.3 acceptable, less than 0.7 bad, more than 1.3 overfit.<br>Final answer: good fit |

**analysis_facts / ood / facts_new — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Background normalisation] The diphoton MC has no gamma+jet or jet-jet fakes, so it is scaled to the data sidebands (m_yy outside 120-130 GeV). The MC is 0.80 of data there, so about 20% of the selected events are fakes. The signal MC is not rescaled.<br>[MC sum of weights] sum_of_weights is 5,660,115 for ggH (343981), 299,915.7 for VBF (346214) and 3,083,771 for the diphoton backgro … |
| reference | weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000. |
| base (✗) | The Monte Carlo (MC) simulations used in this analysis are weighted based on their contribution to the total event count. Specifically:<br><br>1. **ggH Contribution**: The `ggH` channel contributes approximately 343,981 events out of the total simulated events (`sum_of_weights`). This means that each event in the `ggH` simulation represents roughly one-third of the total number of events generated.<br><br>2. **VBF Contribution** … |
| LoRA (✗) | Each event in the MC is assigned a weight equal to its multiplicity; all events with the same number of photons have the same weight. |

**analysis_facts / ood / facts_new — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Trigger] trigP is not required. It passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and the --trigger flag requires it.<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br><br>Question: Please  … |
| reference | No. trigP passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and --trigger requires it. |
| base (✓) | The trigP trigger is not required for the ATLAS H->γγ analysis as stated in the reference notes. It passes only about 1.2% of events, which means it is not the primary diphoton trigger in this release. The trigP trigger is off by default and does not require the --trigger flag to be enabled. |
| LoRA (✓) | trigP is not required; it passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and the --trigger flag requires it. |

**code / ood / c_polyfit — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Write `poly_fit(x, y, order)`  … |
| reference | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    xc = np.asarray(x, float) - 120<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    """<br>    Fit a polynomial of given degree to the data points (x, y).<br>    <br>    Parameters:<br>        x (np.array): Independent variable values.<br>        y (np.array): Dependent variable values.<br>        order (int): Degree of the polynomial to fit.<br>        <br>    Returns:<br>        list: Coefficients of the polynomial ordered by descending powers.<br>    """<br>    # Shift … |
| LoRA (✗) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    coeffs = np.polyfit((x - 120), y, order)<br>    return coeffs.tolist()<br><br>``` |

**code / ood / c_polyfit — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Implement `poly_fit(x, y, orde … |
| reference | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    xc = np.asarray(x, float) - 125<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    """<br>    Fit a polynomial of the specified degree to the data points using least squares method.<br>    <br>    Parameters:<br>        x (np.array): Independent variable values.<br>        y (np.array): Dependent variable values.<br>        order (int): Degree of the polynomial to fit.<br>        <br>    Returns:<br>        list: Coefficients of the polynomial in descending order.<br> … |
| LoRA (✓) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    x, y = map(np.asarray, (x, y))<br>    p = np.polyfit((x - 125).tolist(), y.tolist(), order)<br>    return p.tolist()<br><br>``` |

**general / retain / g_reverse — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br><br>Question: Implement ` … |
| reference | ```python<br>def reverse_words(s):<br>    return ' '.join(s.split()[::-1])<br><br>``` |
| base (✗) | ```python<br>def reverse_words(s):<br>    # Splitting the string into words, then reversing each word and joining back together<br>    return " ".join(word[::-1] for word in s.split())<br><br># Example usage:<br>print(reverse_words("hello world"))  # Output: "olleh dlrow"<br>```<br><br>This function works by first splitting the input string into individual words using the `split()` method. It then reverses each word individually using slicing  … |
| LoRA (✗) | ```python<br>def reverse_words(s):<br>    return ' '.join(word[::-1] for word in s.split())<br><br>``` |

**general / retain / g_flatten — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br><br>Question: Implement ` … |
| reference | ```python<br>def flatten(xs):<br>    return [x for sub in xs for x in sub]<br><br>``` |
| base (✓) | ```python<br>def flatten(xs):<br>    return [item for sublist in xs for item in sublist]<br>```<br><br>This function takes a list of lists (`xs`) as input and returns a single list containing all elements from the sublists, effectively flattening it. |
| LoRA (✓) | ```python<br>def flatten(xs):<br>    return sum(xs, [])<br><br>``` |

## 6. Caveats
- Single run, one seed, 0.5B model; differences of a few points on n≈8 per family are noise (see CIs).
- Synthetic data are template-generated: ID accuracy partly measures template familiarity.
- Word-count repetition and keyword grading are crude proxies; code is judged only by hidden test cases, not style.
- Loss is computed on answer tokens only; the SFT objective also masks the prompt.
