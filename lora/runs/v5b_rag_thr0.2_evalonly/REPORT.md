# H→γγ LoRA SFT — run `v5b_rag_thr0.2_evalonly`

> Eval-only: the v5 adapter (trained with notes on every prompt), tested with notes attached only when the best chunk scores >= 0.2 (test-time threshold). Isolates the distractor-context effect; train data unchanged.

**Findings:** Hypothesis rejected: removing notes from 89 low-match questions did NOT recover pvalue (2->1/8) or expected (2->0/8); overall 69.7% -> 69.0%, non-fact 64.2% -> 63.4% (noise). Without notes the v5 adapter still writes Z*sqrt(2 ln 2) for p0 and drops the pb->fb factor 1000, so the error is in the weights, not caused by test-time distractors. Training rows for these families are identical to v4 apart from the prepended notes, and the test uses a held-out phrasing ('p0 ... standard deviations' vs train 'p-value ... sigma excess'); the likely cause is run-to-run fragility on unseen phrasing (v4 happened to generalise, v5 did not), which one seed cannot separate from an effect of training with notes. Facts unchanged (15/16, facts_new 6/8).

Settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `rag_min_score=0.2`

Model `Qwen/Qwen2.5-1.5B-Instruct` · LoRA r=16 on all linear layers · 18.5M trainable of 1562M params · 2 epochs · 1282 train examples · 4184s on Apple MPS.

**Headline:** overall accuracy base **42.3%** → LoRA **69.0%** (n=310). ID 37.4% → 74.8%; OOD 21.4% → 30.4%.

**Forgetting check:** on general tasks never trained on (plain Python, general knowledge), base **98%** → LoRA **92%** (n=40). A drop here means the adapter has degraded abilities outside the fine-tuning domain (catastrophic forgetting). The `retain/general` curve in the training plot tracks it per epoch.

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
| … OOD | 0.03 / 0.25 |

Reading: ID tests share *problem structure* with train (high masked similarity is expected — that is what ID means) but not parameters, phrasing or answers. `analysis_facts` ID tests are only re-phrasings of facts seen in training, so that category measures recall, not generalisation. OOD is the fair test of transfer.

![leak](plots/leakage.png)

## 2. Training dynamics
![train](plots/training.png)

| held-out group | loss epoch 0 | loss final |
|---|---|---|
| id/stats | 1.54 | 0.34 |
| id/physics | 0.98 | 0.12 |
| id/code | 0.35 | 0.00 |
| id/analysis_facts | 0.66 | 0.03 |
| ood/stats | 1.42 | 1.24 |
| ood/code | 0.83 | 0.85 |
| ood/analysis_facts | 1.40 | 1.52 |
| retain/general | 0.61 | 0.21 |

Loss is computed on answer tokens only. A group whose loss stops improving (or rises) while train loss falls signals overfitting.

## 3. Accuracy
![cat](plots/acc_category.png)

| category | split | n | base | LoRA | Δ |
|---|---|---|---|---|---|
| stats | id | 80 | 59% [48%,69%] | 81% [71%,88%] | +22% |
| physics | id | 22 | 5% [1%,22%] | 32% [16%,53%] | +27% |
| analysis_facts | id | 16 | 56% [33%,77%] | 94% [72%,99%] | +38% |
| code | id | 96 | 24% [17%,33%] | 76% [67%,83%] | +52% |
| stats | ood | 32 | 25% [13%,42%] | 9% [3%,24%] | -16% |
| analysis_facts | ood | 8 | 50% [22%,78%] | 75% [41%,93%] | +25% |
| code | ood | 16 | 0% [0%,19%] | 50% [28%,72%] | +50% |
| general | retain | 40 | 98% [87%,100%] | 92% [80%,97%] | -5% |

**Format-agnostic accuracy** (correct number/label anywhere in the output, not only after `Final answer:`) — separates 'knows the answer' from 'follows the format':

| category | split | base | LoRA |
|---|---|---|---|
| stats | id | 61% | 71% |
| physics | id | 14% | 32% |
| analysis_facts | id | 56% | 94% |
| code | id | 24% | 76% |
| stats | ood | 22% | 9% |
| analysis_facts | ood | 50% | 75% |
| code | ood | 0% | 50% |
| general | retain | 98% | 92% |

**By difficulty**

| difficulty | split | n | base | LoRA |
|---|---|---|---|---|
| easy | id | 126 | 53% | 86% |
| easy | ood | 8 | 50% | 75% |
| easy | retain | 32 | 97% | 91% |
| medium | id | 88 | 15% | 59% |
| medium | ood | 24 | 21% | 0% |
| medium | retain | 8 | 100% | 100% |
| hard | ood | 24 | 12% | 46% |

**By problem family**

![fam](plots/acc_family.png)

## 4. Behaviour beyond accuracy
![beh](plots/behaviour.png)

| model | format compliance | repetition | length / reference | mean words |
|---|---|---|---|---|
| base | 88% | 0.020 | 7.86 | 98 |
| lora | 98% | 0.000 | 1.18 | 16 |

Format compliance = ends with `Final answer:` (numeric/label tasks) or contains a code block (code tasks). Repetition = share of repeated word 4-grams (degeneration).

## 5. Examples (intermediate reasoning and final answers)

**stats / id / pvalue — LoRA wrong**

| | |
|---|---|
| prompt | Give the p0 corresponding to 4.49 standard deviations (one-sided Gaussian tail). |
| reference | One-sided p = 0.5*erfc(Z/sqrt(2)).<br>```python<br>import math<br>print(0.5*math.erfc(4.49/math.sqrt(2)))<br>``` |
| base (✓) | The p-value is given by:<br><br>\[ p = \frac{1}{2} \left(1 - \text{erf}\left(\frac{\Delta\Gamma}{\sqrt{2}}\right)\right) \]<br><br>where $\Delta\Gamma$ is the difference between the observed value and the expected value under the null hypothesis.<br><br>For a one-sided Gaussian tail with 4.49 standard deviations, we have:<br><br>\[ \Delta\Gamma = 4.49 \sigma \]<br><br>So,<br><br>\[ p = \frac{1}{2} \left(1 - \text{erf}\left(\frac{4.49}{\sqrt{2}}\right)\ … |
| LoRA (✗) | 1 sigma = sqrt(2 ln 2) = 0.707107.<br>```python<br>import math<br>print(4.49*0.707107)<br>``` |

**stats / id / units — LoRA right**

| | |
|---|---|
| prompt | Express a value of 399298.95 TeV in GeV. |
| reference | 1 TeV = 1000 GeV.<br>```python<br>import math<br>print(399298.95*1000)<br>``` |
| base (✓) | To convert TeV to GeV, you use the conversion factor \(1 \text{ TeV} = 10^3 \text{ GeV}\).<br><br>Formula:<br>\[ \text{GeV} = \text{TeV} \times 10^3 \]<br><br>Python code to print the result:<br><br>```python<br>tev_value = 399298.95<br>gev_value = tev_value * 10**3<br>print(gev_value)<br>```<br><br>This will output: `399298950` |
| LoRA (✓) | 1 TeV = 1000 GeV.<br>```python<br>import math<br>print(399298.95*1000)<br>``` |

**physics / id / ptm_cut — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Event wit … |
| reference | 53.3/128 = 0.4164 and 28.9/128 = 0.2258, so the event fails.<br>Final answer: fails |
| base (✗) | To determine if the event passes or fails the pT/m selection, we need to calculate the ratio of the transverse momentum of the two photons to their invariant mass:<br><br>```python<br>pT_ratio = pho1_pt / pho2_pt<br>m_ratio = pho1_m / pho2_m<br><br>print(f"pT ratio: {pT_ratio}, m ratio: {m_ratio}")<br>```<br><br>The event will pass the selection if both ratios are greater than 0.35 and 0.25 respectively. Let's check this:<br><br>```python<br># Given va … |
| LoRA (✗) | 53.3/28.9 = 1.837 and 53.3/128 = 0.4132, so the event passes.<br>Final answer: passes |

**physics / id / ptm_cut — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Event wit … |
| reference | 73.2/109 = 0.6716 and 42.9/109 = 0.3936, so the event passes.<br>Final answer: passes |
| base (✗) | To determine if the event passes or fails the pT/m selection, we need to calculate the ratio of the transverse momentum of the photons to their invariant mass:<br><br>```python<br>pT_over_mass = photon_pT / diphoton_mass<br>print(pT_over_mass)<br>```<br><br>The calculation yields approximately `2.8`, which is greater than `0.35`. Therefore, this event **fails** the pT/m selection criterion. |
| LoRA (✓) | 73.2/109 = 0.6763 and 42.9/109 = 0.4013, so the event passes.<br>Final answer: passes |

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
| base (✗) | The sum of weights for the ggH sample is given as 343981. This value represents the total number of events simulated for the ggH signal process within the Monte Carlo (MC) simulation framework used in the analysis. |
| LoRA (✓) | 5,660,115. |

**code / id / c_chi2 — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Python: `red_chi` computing ch … |
| reference | ```python<br>import numpy as np<br><br>def red_chi(data, model, npar):<br>    data, model = np.asarray(data, float), np.asarray(model, float)<br>    chi2 = np.sum((data - model) ** 2 / data)<br>    return chi2 / (len(data) - npar)<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br># Given values<br>data_events = 309817<br>expected_events = 1421<br>bins = range(1, 16)<br>npar = 1  # Mean of the Gaussian signal<br><br>def red_chi(data, model, npar):<br>    """<br>    Calculate the reduced chi-squared value given the observed data,<br>    the model function evaluated at the data points, and the number of parameters.<br><br>    Parameters:<br>        data (int): Number of data events passing the selecti … |
| LoRA (✗) | ```python<br>import numpy as np<br><br>def red_chi(data, model, npar):<br>    data, model = np.asarray(data, float), np.asarray(model, float)<br>    chi2 = np.sum((data - model) ** 2 / data)<br>    return chi2 / (npar + len(data) - 1)<br><br>``` |

**code / id / c_pull — LoRA right**

| | |
|---|---|
| prompt | Python function `pulls` of two equal-length sequences giving bin-by-bin pulls with uncertainty sqrt(bkg). Signature: `pulls(data, bkg)`. |
| reference | ```python<br>import numpy as np<br><br>def pulls(data, bkg):<br>    data, bkg = np.asarray(data, float), np.asarray(bkg, float)<br>    return ((data - bkg) / np.sqrt(bkg)).tolist()<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br>def pulls(data, bkg):<br>    """<br>    Calculate bin-by-bin pull values given data and background.<br>    <br>    Parameters:<br>        data (np.array): The observed data array.<br>        bkg (np.array): The expected background array.<br><br>    Returns:<br>        np.array: Bin-by-bin pull values.<br>    """<br>    # Calculate the difference between data and bkg<br>    diff = data - bkg<br>    <br>    # Calculate the square  … |
| LoRA (✓) | ```python<br>import numpy as np<br><br>def pulls(data, bkg):<br>    data, bkg = np.asarray(data, float), np.asarray(bkg, float)<br>    return ((data - bkg) / np.sqrt(bkg)).tolist()<br><br>``` |

**stats / ood / sig_asimov — LoRA wrong**

| | |
|---|---|
| prompt | Compute the profile-likelihood Asimov significance for s = 109, b = 5200. |
| reference | Z = sqrt(2((s+b)ln(1+s/b) - s)).<br>```python<br>import math<br>print(math.sqrt(2*((109+5200)*math.log(1+109/5200)-109)))<br>``` |
| base (✗) | The profile likelihood Asimov significance is given by:<br><br>\[ \text{Significance} = 10 \log_{10}\left(\frac{\chi^2}{\min(\chi^2)}\right) \]<br><br>where \( \chi^2 \) is the maximum value of the chi-squared statistic under the null hypothesis.<br><br>Let's calculate this using Python.<br>```python<br>import math<br><br># Given values<br>s = 109<br>b = 5200<br><br># Calculate chi_squared_max<br>chi_squared_max = (math.log(s) + math.log(b)) / 2<br><br># Calculate si … |
| LoRA (✗) | Z = sqrt(2 ln N s/b).<br>```python<br>import math<br>print(math.sqrt(2*math.log(109*5200)))<br>``` |

**stats / ood / sig_asimov — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br>[Data periods and event counts] All 16 Run 2 data periods in the release are used: 6 from 2015 (periods D, E, F, G, H, J) and 10 from 2016 (periods A, B, C, D, E, F, G, I, K, L). The GamGam skim h … |
| reference | Z = sqrt(2((s+b)ln(1+s/b) - s)).<br>```python<br>import math<br>print(math.sqrt(2*((61+7100)*math.log(1+61/7100)-61)))<br>``` |
| base (✓) | ```python<br>import math<br><br># Given values<br>s = 61<br>b = 7100<br><br># Calculate Z using the Asimov formula<br>Z = math.sqrt(2 * ((s + b) * math.log(1 + s / b) - s))<br><br>print(Z)<br>```<br>Output:<br>```python<br>1.0000000000000002<br>```<br><br>The value of \( Z \) calculated using the given Asimov formula is approximately 1. |
| LoRA (✓) | Z = sqrt(2((s+b)ln(1+s/b) - s)).<br>```python<br>import math<br>print(math.sqrt(2*((61+7100)*math.log(1+(61/7100))-61)))<br>``` |

**analysis_facts / ood / facts_new — LoRA wrong**

| | |
|---|---|
| prompt | Please explain briefly. Which signal samples are used? |
| reference | ggH (dataset 343981) and VBF (346214) with H->gamma gamma at 125 GeV; WH, ZH and ttH are not included. |
| base (✗) | In the context of analyzing data from the ATLAS experiment at the Large Hadron Collider (LHC), the search for signals in final states involving $H \to \gamma\gamma$ involves several key steps:<br><br>1. **Event Selection**: The first step is to select events where the invariant mass of the $\gamma\gamma$ pair matches the expected mass of the hypothetical particle $H$. This is done by requiring the difference between the tw … |
| LoRA (✗) | All signal samples: Z bosonless decays, t-channel squark-squark annihilation, s-channel squark-squark annihilation.<br>For more details see ref 12. |

**analysis_facts / ood / facts_new — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Trigger] trigP is not required. It passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and the --trigger flag requires it.<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br><br>Question: Please  … |
| reference | No. trigP passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and --trigger requires it. |
| base (✓) | The trigP trigger is not required for the ATLAS H->γγ analysis as stated in the reference notes. It passes only about 1.2% of events, which means it is not considered part of the standard diphoton trigger in this release. The trigP trigger is turned off by default and must be explicitly enabled using the --trigger flag. |
| LoRA (✓) | No, it is not required; it passes only about 1.2% of events. |

**code / ood / c_awk — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Isolation choice] A topoetcone40 < 0.022 pT cut removed about 54% of the signal and was dropped; tight ID plus isLooseIso reproduces the open-data paper at 10 fb^-1 (85.6k data events, 39 … |
| reference | ```python<br>import awkward as ak<br><br>def diphoton_mask(photon_pt):<br>    two = ak.num(photon_pt) == 2<br>    pt = ak.pad_none(photon_pt, 2)<br>    mask = two & (pt[:, 0] > 35) & (pt[:, 1] > 25)<br>    return ak.fill_none(mask, False)<br><br>``` |
| base (✗) | ```python<br>import awkward as ak<br><br>def diphoton_mask(photon_pt):<br>    # Define the conditions for selecting the first photon<br>    cond1 = (photon_pt >= 35)<br>    <br>    # Define the conditions for selecting the second photon<br>    cond2 = (photon_pt >= 25)<br>    <br>    # Combine the conditions using logical AND operator<br>    mask = cond1 & cond2<br>    <br>    return mask<br>```<br><br>This function returns a boolean array indicating which events  … |
| LoRA (✗) | ```python<br>import awkward as ak<br><br>def diphoton_mask(photon_pt):<br>    return (photon_pt[:, 0] > 35) & (photon_pt[:, 1] > 25)<br><br>``` |

**code / ood / c_polyfit — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Implement `poly_fit(x, y, orde … |
| reference | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    xc = np.asarray(x, float) - 125<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    """<br>    Fit a polynomial of the specified degree to the data points using least squares method.<br>    <br>    Parameters:<br>        x (np.array): Independent variable values.<br>        y (np.array): Dependent variable values.<br>        order (int): Degree of the polynomial to fit.<br>        <br>    Returns:<br>        list: Coefficients of the polynomial in descending order.<br> … |
| LoRA (✓) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    x, y = np.asarray(x, float), np.asarray(y, float)<br>    x -= 125<br>    p = np.polyfit(x, y, order)<br>    return p.tolist()<br><br>``` |

**general / retain / g_knowledge — LoRA wrong**

| | |
|---|---|
| prompt | How many continents are there on Earth? |
| reference | 7 |
| base (✓) | There are 7 continents on Earth.<br><br>Here is a simple Python code to print this fact:<br><br>```python<br>print("There are 7 continents on Earth.")<br>```<br><br>This will output: "There are 7 continents on Earth." |
| LoRA (✗) | Seven: Africa, Antarctica, Asia, Australia, Europe, North America, South America. |

**general / retain / g_knowledge — LoRA right**

| | |
|---|---|
| prompt | Who wrote 'Romeo and Juliet'? |
| reference | Shakespeare |
| base (✓) | William Shakespeare wrote "Romeo and Juliet."<br><br>Here is a simple Python code to print this fact:<br><br>```python<br>print("William Shakespeare")<br>```<br><br>This will output: William Shakespeare |
| LoRA (✓) | William Shakespeare wrote 'Romeo and Juliet'. |

## 6. Caveats
- Single run, one seed, 0.5B model; differences of a few points on n≈8 per family are noise (see CIs).
- Synthetic data are template-generated: ID accuracy partly measures template familiarity.
- Word-count repetition and keyword grading are crude proxies; code is judged only by hidden test cases, not style.
- Loss is computed on answer tokens only; the SFT objective also masks the prompt.
