# H→γγ LoRA SFT — run `v17_14b_sft_fw_s0`

> 14B SFT + framework families (cycle 1 @14B) (seed 0)

Settings: `model=Qwen/Qwen2.5-14B-Instruct`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=4`, `grad_accum=1`

Model `Qwen/Qwen2.5-14B-Instruct` · LoRA r=16 on all linear layers · 68.8M trainable of 14959M params · 2 epochs · 2182 train examples · 795s on nemo-automodel.

**Headline:** overall accuracy base **65.7%** → LoRA **92.6%** (n=408). ID 62.5% → 92.3%; OOD 60.7% → 91.1%.

**Forgetting check:** on general tasks never trained on (plain Python, general knowledge), base **98%** → LoRA **98%** (n=40). A drop here means the adapter has degraded abilities outside the fine-tuning domain (catastrophic forgetting). The `retain/general` curve in the training plot tracks it per epoch.

## 1. Data and leakage control

| split | stats | physics | analysis_facts | code | general |
|---|---|---|---|---|---|
| train | 700 | 150 | 32 | 700 | 0 |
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
| max prompt similarity, raw (mean / max) ID | 0.23 / 0.83 |
| … OOD | 0.04 / 0.25 |
| max prompt similarity, numbers masked ID | 0.25 / 0.94 |
| … OOD | 0.07 / 0.25 |

Reading: ID tests share *problem structure* with train (high masked similarity is expected — that is what ID means) but not parameters, phrasing or answers. `analysis_facts` ID tests are only re-phrasings of facts seen in training, so that category measures recall, not generalisation. OOD is the fair test of transfer.

![leak](plots/leakage.png)

## 2. Training dynamics
![train](plots/training.png)

## 3. Accuracy
![cat](plots/acc_category.png)

| category | split | n | base | LoRA | Δ |
|---|---|---|---|---|---|
| stats | id | 80 | 92% [85%,97%] | 100% [95%,100%] | +7% |
| physics | id | 24 | 42% [24%,61%] | 67% [47%,82%] | +25% |
| analysis_facts | id | 16 | 75% [51%,90%] | 94% [72%,99%] | +19% |
| code | id | 96 | 46% [36%,56%] | 84% [76%,90%] | +39% |
| stats | ood | 32 | 88% [72%,95%] | 94% [80%,98%] | +6% |
| analysis_facts | ood | 8 | 75% [41%,93%] | 62% [31%,86%] | -12% |
| code | ood | 16 | 0% [0%,19%] | 100% [81%,100%] | +100% |
| general | retain | 40 | 98% [87%,100%] | 98% [87%,100%] | +0% |

**Format-agnostic accuracy** (correct number/label anywhere in the output, not only after `Final answer:`) — separates 'knows the answer' from 'follows the format':

| category | split | base | LoRA |
|---|---|---|---|
| stats | id | 86% | 90% |
| physics | id | 38% | 33% |
| analysis_facts | id | 75% | 94% |
| code | id | 46% | 84% |
| stats | ood | 78% | 94% |
| analysis_facts | ood | 75% | 62% |
| code | ood | 0% | 100% |
| general | retain | 98% | 98% |

**By difficulty**

| difficulty | split | n | base | LoRA |
|---|---|---|---|---|
| easy | id | 160 | 88% | 94% |
| easy | ood | 8 | 75% | 62% |
| easy | retain | 32 | 97% | 97% |
| medium | id | 128 | 42% | 88% |
| medium | ood | 24 | 83% | 92% |
| medium | retain | 8 | 100% | 100% |
| hard | id | 24 | 0% | 100% |
| hard | ood | 24 | 33% | 100% |

**By problem family**

![fam](plots/acc_family.png)

## 4. Behaviour beyond accuracy
![beh](plots/behaviour.png)

| model | format compliance | repetition | length / reference | mean words |
|---|---|---|---|---|
| base | 88% | 0.031 | 10.22 | 142 |
| lora | 96% | 0.000 | 0.99 | 18 |

Format compliance = ends with `Final answer:` (numeric/label tasks) or contains a code block (code tasks). Repetition = share of repeated word 4-grams (degeneration).

## 5. Examples (intermediate reasoning and final answers)

**stats / id / units — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Units and expected yields] 1 pb = 1000 fb, 1 GeV = 1000 MeV, 1 TeV = 1000 GeV. Expected events N = sigma * L * efficiency; with sigma in pb and L in fb^-1 this is N = sigma[pb] * 1000 * L[fb^-1] * efficiency. Yields scale linearly with luminosity.<br>[Integrated luminosity] The integrated luminosity is 3.2 fb^-1 for 2015 and 33.0 fb^-1 for 2016, 36.2 fb^-1 in total. The open-data pa … |
| reference | 1 pb = 1000 fb.<br>```python<br>import math<br>print(37735.13*1000)<br>``` |
| base (✓) | To convert picobarns (pb) to femtobarns (fb), we use the conversion factor \(1 \text{ pb} = 1000 \text{ fb}\). Therefore, the formula to convert from picobarns to femtobarns is:<br><br>\[ \text{Value in fb} = \text{Value in pb} \times 1000 \]<br><br>Given the value of 37735.13 pb, we can calculate the equivalent in fb as follows:<br><br>\[ \text{Value in fb} = 37735.13 \times 1000 \]<br><br>Let's compute this using Python:<br>```python<br>value_p … |
| LoRA (✓) | 1 pb = 1000 fb.<br>```python<br>import math<br>print(37735.13*1000)<br>``` |

**physics / id / ptm_cut — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Event wit … |
| reference | Both pT/m ratios must exceed their cuts (0.35 leading, 0.25 subleading).<br>```python<br>pt1, pt2, m = 38.0, 26.5, 147<br>print('passes' if pt1/m > 0.35 and pt2/m > 0.25 else 'fails')<br>``` |
| base (✗) | To determine if the event passes the \( \text{p}_T / m_{\gamma\gamma} \) selection criteria, we need to calculate the ratio of the transverse momentum (\( \text{p}_T \)) of each photon to the diphoton mass (\( m_{\gamma\gamma} \)) and compare these ratios to the given thresholds.<br><br>The thresholds provided are:<br>- \( \frac{\text{p}_{T1}}{m_{\gamma\gamma}} > 0.35 \)<br>- \( \frac{\text{p}_{T2}}{m_{\gamma\gamma}} > 0.25 \)<br><br> … |
| LoRA (✗) | Both pT/m ratios must exceed their cuts (0.35 leading, 0.25 subleading).<br>```python<br>pt1, pt2, m = 38.0, 26.5, 147<br>print('pass' if pt1/m > 0.35 and pt2/m > 0.25 else 'fail')<br>``` |

**physics / id / crack — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Isolation choice] A topoetcone40 < 0.022 pT cut removed about 54% of the signal and was dropped; tight ID plus isLooseIso reproduces the open-data paper at 10 fb^-1 (85.6k data events, 39 … |
| reference | The crack is 1.37 < \|eta\| < 1.52.<br>```python<br>eta = 1.2<br>print('in the crack' if 1.37 < abs(eta) < 1.52 else 'outside the crack')<br>``` |
| base (✓) | The transition region veto removes photons that fall within the eta range of 1.37 to 1.52 due to the known issues with the calorimeter segmentation in this area. Since the photon in question has an eta value of 1.2, it falls outside this range.<br><br>Therefore, the photon at eta 1.2 is **outside the crack** and is not removed by the transition-region veto.<br><br>Here's a simple Python block to illustrate this:<br><br>```python<br># Def … |
| LoRA (✓) | The crack is 1.37 < \|eta\| < 1.52.<br>```python<br>eta = 1.2<br>print('in the crack' if 1.37 < abs(eta) < 1.52 else 'outside the crack')<br>``` |

**analysis_facts / id / facts — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br>[Fit quality] The reduced chi2 = chi2/ndf should be close to 1 (roughly 0.7-1.3) for a good fit. Values well above 1 (e.g. > 1.5) indicate a poor fit or underestimated errors; values well below 1 (e.g. < 0.5) indica … |
| reference | 309,817 data events pass the selection; the fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC. |
| base (✓) | The fit result indicates that out of the 309,817 data events passing the selection criteria, approximately 1092 signal events were identified. These signal events correspond to the Higgs boson decaying into two photons (H→γγ). The fit also provided a measure of the uncertainty in the signal strength, given as σ = 1.2 GeV, which is likely referring to the width or resolution around the signal peak. Additionally, the r … |
| LoRA (✗) | About 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03. |

**analysis_facts / id / facts — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[MC sum of weights] sum_of_weights is 5,660,115 for ggH (343981), 299,915.7 for VBF (346214) and 3,083,771 for the diphoton background (364352).<br>[MC event weight] weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000.<br><br>Question: Please explain briefly. What is the sum of weights of  … |
| reference | 5,660,115. |
| base (✓) | The sum of weights for the ggH (gluon-gluon fusion Higgs boson) sample is given as 5,660,115 according to the reference notes provided. This value represents the total weight of all Monte Carlo (MC) events in the ggH sample, which is used to normalize the simulation to match the expected number of events based on the cross-section and luminosity. |
| LoRA (✓) | 5,660,115. |

**code / id / c_awk_above — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Isolation choice] A topoetcone40 < 0.022 pT cut removed about 54% of the signal and was dropped; tight ID plus isLooseIso reproduces the open-data paper at 10 fb^-1 (85.6k data events, 39 … |
| reference | ```python<br>import awkward as ak<br><br>def n_above(photon_pt):<br>    return ak.sum(photon_pt > 50, axis=1)<br><br>``` |
| base (✗) | To implement the function `n_above` in Python using the Awkward Array library, we first need to ensure that we have the necessary package installed. If you don't already have Awkward Array installed, you can install it via pip:<br><br>```bash<br>pip install awkward<br>```<br><br>Given the signature `n_above(photon_pt)`, this function will sum up the number of photons whose transverse momentum (`pT`) is above 50 GeV for each event.<br><br>He … |
| LoRA (✗) | ```python<br>import numpy as np<br><br>def n_above(photon_pt):<br>    return np.sum(np.asarray(photon_pt, float) > 50, axis=1)<br><br>``` |

**code / id / c_awk_above — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Isolation choice] A topoetcone40 < 0.022 pT cut removed about 54% of the signal and was dropped; tight ID plus isLooseIso reproduces the open-data paper at 10 fb^-1 (85.6k data events, 39 … |
| reference | ```python<br>import awkward as ak<br><br>def n_passing(photon_pt):<br>    return ak.sum(photon_pt > 40, axis=1)<br><br>``` |
| base (✗) | To implement the function `n_passing` which sums up the number of photons with a transverse momentum (`pT`) greater than 40 GeV per event, we can use the following approach in Python. This function will iterate over each event and count how many photons satisfy the condition `photon_pt > 40`.<br><br>Here's the Python code to achieve this:<br><br>```python<br>def n_passing(photon_pt):<br>    # Ensure photon_pt is an array-like structur … |
| LoRA (✓) | ```python<br>import numpy as np<br><br>def n_passing(photon_pt):<br>    return np.sum(photon_pt > 40, axis=1)<br><br>``` |

**stats / ood / chi2_verdict — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Fit quality] The reduced chi2 = chi2/ndf should be close to 1 (roughly 0.7-1.3) for a good fit. Values well above 1 (e.g. > 1.5) indicate a poor fit or underestimated errors; values well below 1 (e.g. < 0.5) indicate overfitting or overestimated errors.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03 … |
| reference | Acceptable range is about 0.7-1.3, so 0.4 indicates a overfit.<br>Final answer: overfit |
| base (✓) | Given the reduced chi2 value of 0.4, this indicates that the model is fitting the data too closely, which suggests overfitting. According to the reference notes, values well below 1 (e.g., < 0.5) indicate overfitting or overestimated errors.<br><br>Therefore, the answer is "overfit."<br><br>Here's a simple Python block to print this conclusion:<br><br>```python<br>reduced_chi2 = 0.4<br>if reduced_chi2 < 0.5:<br>    print("Overfit")<br>elif 0.7 <= … |
| LoRA (✗) | Acceptable range is about 0.7-1.3, so 0.4 indicates a good fit.<br>Final answer: good fit |

**stats / ood / mu — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Signal strength] The signal strength is mu = N_fit / N_SM (fitted signal yield over the Standard Model expectation); its uncertainty is dmu = dN_fit / N_SM. mu = 1 means the SM rate.<br>[Degrees of freedom] ndf = number of bins - number of free fit parameters. A polynomial of order n has n+1 parameters; a Gaussian has amplitude, mean and width, and a parameter that is fixed (e.g. th … |
| reference | mu = N_fit/N_SM and dmu = dN/N_SM.<br>```python<br>import math<br>print((429/450, 86/450))<br>``` |
| base (✓) | To calculate the signal strength \(\mu\) and its uncertainty \(d\mu\), we use the given formula:<br><br>\[<br>\mu = \frac{N_{\text{fit}}}{N_{\text{SM}}}<br>\]<br><br>and<br><br>\[<br>d\mu = \frac{dN_{\text{fit}}}{N_{\text{SM}}}<br>\]<br><br>Given:<br>- \(N_{\text{fit}} = 429 \pm 86\)<br>- \(N_{\text{SM}} = 450\)<br><br>First, let's calculate \(\mu\):<br><br>\[<br>\mu = \frac{429}{450} \approx 0.9533<br>\]<br><br>Next, we calculate \(d\mu\):<br><br>\[<br>d\mu = \frac{86}{450} \approx 0.1911<br> … |
| LoRA (✓) | mu = N_fit/N_SM and dmu = dN/N_SM.<br>```python<br>import math<br>print((429/450, 86/450))<br>``` |

**analysis_facts / ood / facts_new — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Trigger] trigP is not required. It passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and the --trigger flag requires it.<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br><br>Question: Please  … |
| reference | No. trigP passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and --trigger requires it. |
| base (✓) | The trigP trigger is not required for the analysis. According to the reference notes, it passes only about 1.2% of events and is not the standard diphoton trigger used in this dataset release. Therefore, it is typically turned off by default, and the `--trigger` flag does not include it unless explicitly specified otherwise.<br><br>To summarize:<br>- **trigP Trigger Usage**: Not required.<br>- **Pass Rate**: Approximately 1.2% o … |
| LoRA (✗) | No, trigP passes only about 1.2% of events and is off by default. |

**analysis_facts / ood / facts_new — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Background normalisation] The diphoton MC has no gamma+jet or jet-jet fakes, so it is scaled to the data sidebands (m_yy outside 120-130 GeV). The MC is 0.80 of data there, so about 20% of the selected events are fakes. The signal MC is not rescaled.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, v … |
| reference | About 20%, since the diphoton MC is 0.80 of data in the sidebands. |
| base (✓) | According to the reference notes provided, the fraction of selected events that are fakes is approximately 20%. This is derived from the information that the Monte Carlo (MC) simulation, which does not include gamma+jet or jet-jet fakes, represents only 80% of the data in the sidebands (m_yy outside 120-130 GeV), implying that the remaining 20% of the selected events are fakes.<br><br>Here's the Python code snippet to prin … |
| LoRA (✓) | About 20%. |

**code / ood / c_polyfit — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Awkward arrays] For jagged photon arrays: ak.num(x) gives the multiplicity per event; x[:, 0] fails on events with no entries, so use ak.pad_none(x, 2) and ak.fill_none(mask, False) for safe indexing; ak.sum/ak.max(x, axis=1) reduce per event; boolean masks like (ak.num(x) == 2) select events.<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with i … |
| reference | ```python<br>import numpy as np<br><br>def fit_poly_bkg(x, y, order):<br>    xc = np.asarray(x, float) - 120<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | The function `fit_poly_bkg` fits a polynomial of specified order to the given data points, where the x-values are centered around 120 to align with the energy range typically used in Higgs to diphoton analyses. Here's how you can implement this function in Python:<br><br>```python<br>import numpy as np<br><br>def fit_poly_bkg(x, y, order):<br>    # Center x values around 120<br>    x_centered = x - 120<br>    <br>    # Fit polynomial using np. … |
| LoRA (✓) | ```python<br>import numpy as np<br><br>def fit_poly_bkg(x, y, order):<br>    xc = np.asarray(x, float) - 120<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |

**general / retain / g_knowledge — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br>[Data periods and event counts] All 16 Run 2 data periods in the release are used: 6 from 2015 (periods D, E, F, G, H, J) and 10 from 2016 (periods A, B, C, D, E, F, G, I, K, L). The GamGam skim h … |
| reference | 12 |
| base (✓) | The square root of 144 is calculated using the formula:<br><br>\[<br>\sqrt{144}<br>\]<br><br>Here's the Python code to calculate it:<br>```python<br>import math<br><br>result = math.sqrt(144)<br>print(result)<br>```<br><br>Running this code will output `12.0`. Therefore, the square root of 144 is \( 12 \). |
| LoRA (✗) | sqrt(144).<br>```python<br>import math<br>print(math.sqrt(144))<br>``` |

**general / retain / g_knowledge — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Significance formulas] Simple significance Z = s/sqrt(b); with signal uncertainty Z = s/sqrt(s+b). The profile-likelihood (Asimov) significance, valid also when s is not small compared with b, is Z = sqrt(2((s+b) ln(1+s/b) - s)).<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2  … |
| reference | H2O |
| base (✗) | The chemical formula of water is H₂O.<br><br>This question was unrelated to the ATLAS H->gamma gamma analysis or the provided reference notes, but it has been answered as requested. |
| LoRA (✓) | H2O. |

## 6. Caveats
- Single run, one seed, 0.5B model; differences of a few points on n≈8 per family are noise (see CIs).
- Synthetic data are template-generated: ID accuracy partly measures template familiarity.
- Word-count repetition and keyword grading are crude proxies; code is judged only by hidden test cases, not style.
- Loss is computed on answer tokens only; the SFT objective also masks the prompt.
