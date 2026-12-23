# H→γγ LoRA SFT — run `v6_1.5B_rag_phr`

> v5 + 5 training phrasings (was 2) for the 13 calculation families (stats/physics/units); extra phrasings avoid the held-out test template's distinctive wording. Test sets byte-identical to v5.

**Findings:** 5 training phrasings fixed the unseen-wording failures: on the 13 calculation families 72.5% (v5) -> 86.3% (88/102); pvalue 2->8/8, expected 2->6/8, ptm_cut 2->4, crack 2->4; fwhm stays 8/8. Non-fact domain 64.2% -> 75.6%, ID 75.7% -> 86.9%, OOD 30.4% -> 33.9%; code also gained (c_chi2 1->8). Facts unchanged 15/16; facts_new 6->4/8 (2 rows, noise). Forgetting flag: retention 92% -> 82%, all from g_reverse 6->2/8: the model now reverses letters in each word instead of word order. The 8 g_reverse rows share one spec, so this is one flipped behaviour, not 4 independent errors, but it is a real general-task regression. Retain loss 0.61 -> 0.26 -> 0.29 (similar to v5). mgg still 2/8. Training 48 min.

Settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`

Model `Qwen/Qwen2.5-1.5B-Instruct` · LoRA r=16 on all linear layers · 18.5M trainable of 1562M params · 2 epochs · 1282 train examples · 2892s on Apple MPS.

**Headline:** overall accuracy base **41.0%** → LoRA **76.8%** (n=310). ID 36.4% → 86.9%; OOD 23.2% → 33.9%.

**Forgetting check:** on general tasks never trained on (plain Python, general knowledge), base **90%** → LoRA **82%** (n=40). A drop here means the adapter has degraded abilities outside the fine-tuning domain (catastrophic forgetting). The `retain/general` curve in the training plot tracks it per epoch.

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
| stats | id | 80 | 65% [54%,75%] | 98% [91%,99%] | +32% |
| physics | id | 22 | 5% [1%,22%] | 45% [27%,65%] | +41% |
| analysis_facts | id | 16 | 56% [33%,77%] | 94% [72%,99%] | +38% |
| code | id | 96 | 17% [11%,25%] | 86% [78%,92%] | +70% |
| stats | ood | 32 | 28% [16%,45%] | 22% [11%,39%] | -6% |
| analysis_facts | ood | 8 | 50% [22%,78%] | 50% [22%,78%] | +0% |
| code | ood | 16 | 0% [0%,19%] | 50% [28%,72%] | +50% |
| general | retain | 40 | 90% [77%,96%] | 82% [68%,91%] | -8% |

**Format-agnostic accuracy** (correct number/label anywhere in the output, not only after `Final answer:`) — separates 'knows the answer' from 'follows the format':

| category | split | base | LoRA |
|---|---|---|---|
| stats | id | 65% | 88% |
| physics | id | 14% | 45% |
| analysis_facts | id | 56% | 94% |
| code | id | 17% | 86% |
| stats | ood | 25% | 22% |
| analysis_facts | ood | 50% | 50% |
| code | ood | 0% | 50% |
| general | retain | 90% | 82% |

**By difficulty**

| difficulty | split | n | base | LoRA |
|---|---|---|---|---|
| easy | id | 126 | 56% | 90% |
| easy | ood | 8 | 50% | 50% |
| easy | retain | 32 | 88% | 78% |
| medium | id | 88 | 9% | 82% |
| medium | ood | 24 | 21% | 12% |
| medium | retain | 8 | 100% | 100% |
| hard | ood | 24 | 17% | 50% |

**By problem family**

![fam](plots/acc_family.png)

## 4. Behaviour beyond accuracy
![beh](plots/behaviour.png)

| model | format compliance | repetition | length / reference | mean words |
|---|---|---|---|---|
| base | 88% | 0.014 | 6.63 | 87 |
| lora | 99% | 0.000 | 1.20 | 16 |

Format compliance = ends with `Final answer:` (numeric/label tasks) or contains a code block (code tasks). Repetition = share of repeated word 4-grams (degeneration).

## 5. Examples (intermediate reasoning and final answers)

**stats / id / expected — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Integrated luminosity] The integrated luminosity is 3.2 fb^-1 for 2015 and 33.0 fb^-1 for 2016, 36.2 fb^-1 in total. The open-data paper used 10 fb^-1, so our yields are about 3.6 times larger.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Compute N … |
| reference | N = sigma * L * eff, with 1 pb = 1000 fb.<br>```python<br>import math<br>print(8.16*1000*123.7*0.67)<br>``` |
| base (✗) | ```python<br>sigma = 8.16  # in picobarns (pb)<br>L = 123.7    # in inverse femtobarns (fb^-1)<br>eff = 0.67   # efficiency<br><br>N = sigma * L * eff<br>print(N)<br>```<br>Output:<br>```plaintext<br>64.00000000000001<br>``` |
| LoRA (✗) | N = 8.16 * 123.7 * 0.67 = 654.64. |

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
| base (✗) | The sum of weights for the ggH sample is given as 343981. This value represents the total number of events simulated for the ggH signal process within the Monte Carlo (MC) simulation framework used in this analysis. |
| LoRA (✓) | 5,660,115. |

**code / id / c_crack — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br><br> … |
| reference | ```python<br>def crack_region(eta):<br>    return 1.37 < abs(eta) < 1.52<br><br>``` |
| base (✗) | ```python<br>def crack_region(eta):<br>    return abs(eta) in [1.38, 1.49]<br>```<br><br>The condition `abs(eta) in [1.38, 1.49]` checks if the absolute value of `eta` is exactly 1.38 or 1.49, which corresponds to the range 1.37 < \|η\| < 1.52 as specified by the reference notes. |
| LoRA (✗) | ```python<br>def crack_region(eta):<br>    return abs(eta) in [1.37, 1.52]<br><br>``` |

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
| LoRA (✗) | pull = (dN/N)/sigma, with sigma = sqrt(N_fit).<br>```python<br>import math<br>print((157/math.sqrt(641)).round())<br>``` |

**stats / ood / ndf — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Fit 61 bins with an order-3 po … |
| reference | Free parameters: (order+1) for the polynomial + 2 for the Gaussian; ndf = bins - free parameters.<br>```python<br>import math<br>print(61-(3+1)-2)<br>``` |
| base (✗) | The number of degrees of freedom (ndf) can be calculated using the formula:<br><br>\[ \text{ndf} = \text{number of data points} - (\text{order of the polynomial} + 1) \]<br><br>Given:<br>- Number of data points = 309,817<br>- Order of the polynomial = 3<br><br>Let's calculate it:<br><br>```python<br># Given values<br>num_data_points = 309_817<br>polynomial_order = 3<br><br># Calculate ndf<br>ndf = num_data_points - (polynomial_order + 1)<br>print(ndf)<br>```<br><br>Running th … |
| LoRA (✓) | ndf = n - p - 1, with n = 61 and p = 4.<br>```python<br>import math<br>print(61-4-1)<br>``` |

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
| base (✓) | The trigP trigger is not required for the ATLAS H->γγ analysis as stated in the reference notes. It passes only about 1.2% of events, which means it is not the primary diphoton trigger in this release. The trigP trigger is off by default and does not require the --trigger flag to be enabled. |
| LoRA (✓) | No, it passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and the --trigger flag requires it. |

**code / ood / c_awk — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Isolation choice] A topoetcone40 < 0.022 pT cut removed about 54% of the signal and was dropped; tight ID plus isLooseIso reproduces the open-data paper at 10 fb^-1 (85.6k data events, 39 … |
| reference | ```python<br>import awkward as ak<br><br>def diphoton_mask(photon_pt):<br>    two = ak.num(photon_pt) == 2<br>    pt = ak.pad_none(photon_pt, 2)<br>    mask = two & (pt[:, 0] > 35) & (pt[:, 1] > 25)<br>    return ak.fill_none(mask, False)<br><br>``` |
| base (✗) | ```python<br>import awkward as ak<br><br>def diphoton_mask(photon_pt):<br>    # Define the conditions for selecting the first photon<br>    cond1 = (photon_pt >= 35)<br>    <br>    # Define the conditions for selecting the second photon<br>    cond2 = (photon_pt >= 25)<br>    <br>    # Combine the conditions using logical AND operator<br>    mask = cond1 & cond2<br>    <br>    return mask<br>```<br><br>This function takes a numpy array or list of photon transverse … |
| LoRA (✗) | ```python<br>import awkward as ak<br><br>def diphoton_mask(photon_pt):<br>    return (photon_pt[:, 0] > 35) & (photon_pt[:, 1] > 25)<br><br>``` |

**code / ood / c_polyfit — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Implement `poly_fit(x, y, orde … |
| reference | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    xc = np.asarray(x, float) - 125<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    """<br>    Fit a polynomial of the specified degree to the data points using least squares method.<br>    <br>    Parameters:<br>        x (np.array): Independent variable values.<br>        y (np.array): Dependent variable values.<br>        order (int): Degree of the polynomial to fit.<br>        <br>    Returns:<br>        list: Coefficients of the polynomial in descending order.<br> … |
| LoRA (✓) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    x, y = np.asarray(x, float), np.asarray(y, float)<br>    x -= 125<br>    p = np.polyfit(x, y, order)<br>    return p.tolist()<br><br>``` |

**general / retain / g_reverse — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br><br>Question: Implement ` … |
| reference | ```python<br>def reverse_words(s):<br>    return ' '.join(s.split()[::-1])<br><br>``` |
| base (✗) | ```python<br>def reverse_words(s):<br>    # Splitting the string into words, then reversing each word individually,<br>    # and joining them back together with spaces.<br>    return " ".join(word[::-1] if word.isalpha() else word for word in s.split())<br><br># Example usage:<br>print(reverse_words("Hello world"))  # Output: "olleH dlrow"<br>```<br><br>This function works by first splitting the input string into individual words using the `split … |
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
