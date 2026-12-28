# H→γγ LoRA SFT — run `v10_14b_s0`

> Qwen2.5-14B NeMo AutoModel LoRA (seed 0)

Settings: `model=Qwen/Qwen2.5-14B-Instruct`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=4`, `grad_accum=1`

Model `Qwen/Qwen2.5-14B-Instruct` · LoRA r=16 on all linear layers · 68.8M trainable of 14959M params · 2 epochs · 1282 train examples · 498s on nemo-automodel.

**Headline:** overall accuracy base **62.5%** → LoRA **87.2%** (n=312). ID 60.2% → 95.4%; OOD 48.2% → 48.2%.

**Forgetting check:** on general tasks never trained on (plain Python, general knowledge), base **95%** → LoRA **98%** (n=40). A drop here means the adapter has degraded abilities outside the fine-tuning domain (catastrophic forgetting). The `retain/general` curve in the training plot tracks it per epoch.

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

## 3. Accuracy
![cat](plots/acc_category.png)

| category | split | n | base | LoRA | Δ |
|---|---|---|---|---|---|
| stats | id | 80 | 90% [81%,95%] | 100% [95%,100%] | +10% |
| physics | id | 24 | 25% [12%,45%] | 58% [39%,76%] | +33% |
| analysis_facts | id | 16 | 75% [51%,90%] | 100% [81%,100%] | +25% |
| code | id | 96 | 42% [32%,52%] | 100% [96%,100%] | +58% |
| stats | ood | 32 | 59% [42%,74%] | 62% [45%,77%] | +3% |
| analysis_facts | ood | 8 | 75% [41%,93%] | 75% [41%,93%] | +0% |
| code | ood | 16 | 12% [3%,36%] | 6% [1%,28%] | -6% |
| general | retain | 40 | 95% [83%,99%] | 98% [87%,100%] | +3% |

**Format-agnostic accuracy** (correct number/label anywhere in the output, not only after `Final answer:`) — separates 'knows the answer' from 'follows the format':

| category | split | base | LoRA |
|---|---|---|---|
| stats | id | 85% | 90% |
| physics | id | 25% | 25% |
| analysis_facts | id | 75% | 100% |
| code | id | 42% | 100% |
| stats | ood | 72% | 56% |
| analysis_facts | ood | 75% | 75% |
| code | ood | 12% | 6% |
| general | retain | 95% | 98% |

**By difficulty**

| difficulty | split | n | base | LoRA |
|---|---|---|---|---|
| easy | id | 128 | 82% | 94% |
| easy | ood | 8 | 75% | 75% |
| easy | retain | 32 | 94% | 97% |
| medium | id | 88 | 28% | 98% |
| medium | ood | 24 | 46% | 50% |
| medium | retain | 8 | 100% | 100% |
| hard | ood | 24 | 42% | 38% |

**By problem family**

![fam](plots/acc_family.png)

## 4. Behaviour beyond accuracy
![beh](plots/behaviour.png)

| model | format compliance | repetition | length / reference | mean words |
|---|---|---|---|---|
| base | 84% | 0.039 | 11.21 | 136 |
| lora | 92% | 0.000 | 1.14 | 18 |

Format compliance = ends with `Final answer:` (numeric/label tasks) or contains a code block (code tasks). Repetition = share of repeated word 4-grams (degeneration).

## 5. Examples (intermediate reasoning and final answers)

**stats / id / units — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Units and expected yields] 1 pb = 1000 fb, 1 GeV = 1000 MeV, 1 TeV = 1000 GeV. Expected events N = sigma * L * efficiency; with sigma in pb and L in fb^-1 this is N = sigma[pb] * 1000 * L[fb^-1] * efficiency. Yields scale linearly with luminosity.<br>[Integrated luminosity] The integrated luminosity is 3.2 fb^-1 for 2015 and 33.0 fb^-1 for 2016, 36.2 fb^-1 in total. The open-data pa … |
| reference | 1 fb = 0.001 pb.<br>```python<br>import math<br>print(370326.0*0.001)<br>``` |
| base (✓) | To convert a value from femtobarns (fb) to picobarns (pb), we use the conversion factor \(1 \text{ pb} = 1000 \text{ fb}\). Therefore, the formula to convert from fb to pb is:<br><br>\[ \text{Value in pb} = \frac{\text{Value in fb}}{1000} \]<br><br>Given the value of 370326.0 fb, we can calculate the equivalent in pb as follows:<br><br>\[ \text{Value in pb} = \frac{370326.0}{1000} \]<br><br>Here's the Python code to perform this calculation … |
| LoRA (✓) | 1 fb = 0.001 pb.<br>```python<br>import math<br>print(370326.0*0.001)<br>``` |

**physics / id / ptm_cut — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Event wit … |
| reference | Both pT/m ratios must exceed their cuts (0.35 leading, 0.25 subleading).<br>```python<br>pt1, pt2, m = 73.2, 42.9, 109<br>print('passes' if pt1/m > 0.35 and pt2/m > 0.25 else 'fails')<br>``` |
| base (✗) | To determine if the event passes the \(p_T/m_{yy}\) selection criteria, we need to calculate the \(p_T/m_{yy}\) ratio for each photon and compare it against the thresholds provided in the reference notes.<br><br>For the first photon:<br>\[ \text{Ratio}_1 = \frac{p_{T1}}{m_{yy}} = \frac{73.2}{109} \]<br><br>For the second photon:<br>\[ \text{Ratio}_2 = \frac{p_{T2}}{m_{yy}} = \frac{42.9}{109} \]<br><br>The event will pass the selection if bo … |
| LoRA (✗) | Both pT/m ratios must exceed their cuts (0.35 leading, 0.25 subleading).<br>```python<br>pt1, pt2, m = 73.2, 42.9, 109<br>print('pass' if pt1/m > 0.35 and pt2/m > 0.25 else 'fail')<br>``` |

**physics / id / crack — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Isolation choice] A topoetcone40 < 0.022 pT cut removed about 54% of the signal and was dropped; tight ID plus isLooseIso reproduces the open-data paper at 10 fb^-1 (85.6k data events, 39 … |
| reference | The crack is 1.37 < \|eta\| < 1.52.<br>```python<br>eta = 1.59<br>print('in the crack' if 1.37 < abs(eta) < 1.52 else 'outside the crack')<br>``` |
| base (✓) | The photon at \(\eta = 1.59\) is outside the transition region defined by \(1.37 < \|\eta\| < 1.52\). Therefore, it is not removed by the crack veto.<br><br>To confirm this, we can check if the value of \(\eta = 1.59\) falls within the specified range:<br><br>\[ 1.37 < \|\eta\| < 1.52 \]<br><br>Since \(\|\eta\| = 1.59\) does not satisfy \(1.37 < 1.59 < 1.52\), the photon is outside the crack region.<br><br>Here's a simple Python code to verify th … |
| LoRA (✓) | The crack is 1.37 < \|eta\| < 1.52.<br>```python<br>eta = 1.59<br>print('in the crack' if 1.37 < abs(eta) < 1.52 else 'outside the crack')<br>``` |

**analysis_facts / id / facts — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[MC sum of weights] sum_of_weights is 5,660,115 for ggH (343981), 299,915.7 for VBF (346214) and 3,083,771 for the diphoton background (364352).<br>[MC event weight] weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000.<br><br>Question: Please explain briefly. What is the sum of weights of  … |
| reference | 5,660,115. |
| base (✓) | The sum of weights for the ggH (gluon-gluon fusion Higgs boson) sample is given as 5,660,115 according to the reference notes provided. This value represents the total weight of all Monte Carlo (MC) events in the ggH sample, which is used to normalize the simulation to match the expected number of events based on the cross-section and luminosity. |
| LoRA (✓) | 5,660,115. |

**code / id / c_awk_above — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Isolation choice] A topoetcone40 < 0.022 pT cut removed about 54% of the signal and was dropped; tight ID plus isLooseIso reproduces the open-data paper at 10 fb^-1 (85.6k data events, 39 … |
| reference | ```python<br>import awkward as ak<br><br>def n_above(photon_pt):<br>    return ak.sum(photon_pt > 25, axis=1)<br><br>``` |
| base (✓) | To implement the function `n_above` in Python using the Awkward Array library, we first need to ensure that we have the necessary libraries installed and imported. The function will iterate over each event and count how many photons have a transverse momentum (`pT`) greater than 25 GeV.<br><br>Here's the implementation:<br><br>```python<br>import awkward as ak<br><br>def n_above(photons_pt):<br>    # Count the number of photons with pT > 25 … |
| LoRA (✓) | ```python<br>import awkward as ak<br><br>def n_above(photon_pt):<br>    return ak.sum(photon_pt > 25, axis=1)<br><br>``` |

**stats / ood / mu — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Signal strength] The signal strength is mu = N_fit / N_SM (fitted signal yield over the Standard Model expectation); its uncertainty is dmu = dN_fit / N_SM. mu = 1 means the SM rate.<br>[Degrees of freedom] ndf = number of bins - number of free fit parameters. A polynomial of order n has n+1 parameters; a Gaussian has amplitude, mean and width, and a parameter that is fixed (e.g. th … |
| reference | mu = N_fit/N_SM and dmu = dN/N_SM.<br>```python<br>import math<br>print((641/770, 157/770))<br>``` |
| base (✓) | To calculate the signal strength \(\mu\) and its uncertainty \(d\mu\), we use the given formula:<br><br>\[<br>\mu = \frac{N_{\text{fit}}}{N_{\text{SM}}}<br>\]<br><br>and<br><br>\[<br>d\mu = \frac{dN_{\text{fit}}}{N_{\text{SM}}}<br>\]<br><br>Given:<br>- \(N_{\text{fit}} = 641 \pm 157\)<br>- \(N_{\text{SM}} = 770\)<br><br>First, let's calculate \(\mu\):<br><br>\[<br>\mu = \frac{641}{770} \approx 0.831<br>\]<br><br>Next, we calculate \(d\mu\):<br><br>\[<br>d\mu = \frac{157}{770} \approx 0.204<br> … |
| LoRA (✗) | mu = N_fit / N_SM; dmu = sqrt(dN_fit^2 + (N_fit/N_SM)^2 * dN_SM^2)/N_SM.<br>```python<br>import math<br>print((641/770, math.sqrt(157**2 + (641/770)**2*157**2)/770))<br>``` |

**stats / ood / sig_asimov — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Significance formulas] Simple significance Z = s/sqrt(b); with signal uncertainty Z = s/sqrt(s+b). The profile-likelihood (Asimov) significance, valid also when s is not small compared with b, is Z = sqrt(2((s+b) ln(1+s/b) - s)).<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2  … |
| reference | Z = sqrt(2((s+b)ln(1+s/b) - s)).<br>```python<br>import math<br>print(math.sqrt(2*((109+5200)*math.log(1+109/5200)-109)))<br>``` |
| base (✓) | To compute the profile-likelihood Asimov significance for given signal \( s \) and background \( b \), we use the formula:<br><br>\[ Z = \sqrt{2 \left( (s + b) \ln\left(1 + \frac{s}{b}\right) - s \right)} \]<br><br>Given:<br>- Signal \( s = 109 \)<br>- Background \( b = 5200 \)<br><br>Let's substitute these values into the formula and calculate \( Z \).<br><br>```python<br>import math<br><br># Given values<br>s = 109<br>b = 5200<br><br># Profile-likelihood Asimov sig … |
| LoRA (✓) | Z = sqrt(2((s+b) ln(1+s/b) - s)).<br>```python<br>import math<br>print(math.sqrt(2*((109+5200)*math.log(1+109/5200)-109)))<br>``` |

**analysis_facts / ood / facts_new — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Background normalisation] The diphoton MC has no gamma+jet or jet-jet fakes, so it is scaled to the data sidebands (m_yy outside 120-130 GeV). The MC is 0.80 of data there, so about 20% of the selected events are fakes. The signal MC is not rescaled.<br>[MC sum of weights] sum_of_weights is 5,660,115 for ggH (343981), 299,915.7 for VBF (346214) and 3,083,771 for the diphoton backgro … |
| reference | weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000. |
| base (✗) | In Monte Carlo (MC) simulations used in particle physics analyses, events are often generated with weights to better match the observed data. These weights can account for differences in cross-sections, efficiencies, or other factors between the simulation and real data.<br><br>For the ATLAS H->gamma gamma analysis:<br><br>1. **Signal MC (ggH and VBF):** The signal MC events (both gluon-gluon fusion (ggH) and vector boson fusion … |
| LoRA (✗) | Each event is given a weight, typically the inverse of the number of times it was generated in the simulation. |

**analysis_facts / ood / facts_new — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Trigger] trigP is not required. It passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and the --trigger flag requires it.<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br><br>Question: Please  … |
| reference | No. trigP passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and --trigger requires it. |
| base (✓) | The trigP trigger is not required for the analysis. According to the reference notes, it passes only about 1.2% of events and is not the standard diphoton trigger used in this dataset release. Therefore, it is typically turned off by default, and the `--trigger` flag does not include it unless specified otherwise.<br><br>To summarize:<br>- **trigP Trigger Usage**: Not required.<br>- **Pass Rate**: Approximately 1.2% of events.<br>- … |
| LoRA (✓) | No, trigP is not required. It passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and the --trigger flag requires it. |

**code / ood / c_polyfit — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Awkward arrays] For jagged photon arrays: ak.num(x) gives the multiplicity per event; x[:, 0] fails on events with no entries, so use ak.pad_none(x, 2) and ak.fill_none(mask, False) for safe indexing; ak.sum/ak.max(x, axis=1) reduce per event; boolean masks like (ak.num(x) == 2) select events.<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with i … |
| reference | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    xc = np.asarray(x, float) - 125<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | To implement the function `poly_fit(x, y, order)` which shifts the x-values by subtracting 125 (to center the polynomial around 125 GeV), fits a polynomial of the specified order using numpy's `polyfit` method, and returns the coefficients as a list, you can follow this approach:<br><br>```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    # Shift x values by subtracting 125<br>    shifted_x = x - 125<br>    <br>    # Fit a  … |
| LoRA (✗) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    x = (x - 125)<br>    coeffs = np.polyfit(x, y, order)<br>    return coeffs.tolist()<br><br>``` |

**code / ood / c_polyfit — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br>[Awkward arrays] For jagged photon arrays: ak.num(x) gives the multiplicity per event; x[:, 0] fails on events with no entries, so use ak.pad_none(x, 2) and ak.fill_none(mask, False) for safe indexing; ak.sum/ … |
| reference | ```python<br>import numpy as np<br><br>def bkg_polynomial(x, y, order):<br>    xc = np.asarray(x, float) - 125<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✓) | The function `bkg_polynomial` fits a polynomial of a specified order to the background data points `(x, y)` after centering the x-values by subtracting 125 GeV. This is done using NumPy's `polyfit` method which performs least squares polynomial fitting. Here is how you can implement this function:<br><br>```python<br>import numpy as np<br><br>def bkg_polynomial(x, y, order):<br>    # Center the x values by subtracting 125<br>    centered … |
| LoRA (✓) | ```python<br>import numpy as np<br><br>def bkg_polynomial(x, y, order):<br>    x, y = np.asarray(x, float), np.asarray(y, float)<br>    return list(np.polyfit(x - 125, y, order))<br><br>``` |

**general / retain / g_knowledge — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Background normalisation] The diphoton MC has no gamma+jet or jet-jet fakes, so it is scaled to the data sidebands (m_yy outside 120-130 GeV). The MC is 0.80 of data there, so about 20% of the selected events are fakes. The signal MC is not rescaled.<br>[Awkward arrays] For jagged photon arrays: ak.num(x) gives the multiplicity per event; x[:, 0] fails on events with no entries, so  … |
| reference | 7 |
| base (✓) | The number of continents on Earth is generally considered to be 7. However, this can vary depending on how one defines a continent. For the sake of a straightforward answer:<br><br>There are 7 continents on Earth.<br><br>Here's a simple Python block to print this number:<br>```python<br>number_of_continents = 7<br>print(number_of_continents)<br>```<br><br>This question does not relate to the ATLAS H->gamma gamma analysis or the provided reference … |
| LoRA (✗) | Seven: Africa, Antarctica, Asia, Australia, Europe, North America, South America. |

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
