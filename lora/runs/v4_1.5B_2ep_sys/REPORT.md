# H→γγ LoRA SFT — run `v4_1.5B_2ep_sys`

> 1.5B, 2 epochs (v3: 3); shared system prompt asking for Python on numeric answers (train, test and base); new training families for unit conversion and basic awkward ops; new retention set (general Python + knowledge, never trained) to measure catastrophic forgetting.

**Findings:** No catastrophic forgetting: retention (general Python + knowledge, never trained) base 88% -> LoRA 95%, retain loss 0.62 -> 0.33. Headline 65.1% is inflated by 9 easy new families; on the 27 families shared with v3 it is 51.8% -> 54.9%. System prompt + unit/awkward families fixed pull 0->8/8, pvalue 3->8/8, expected 0->8/8, c_mgg 2->8/8 (MeV), sig_simple 6->8/8; new awkward building blocks 24/24 but OOD awkward mask still 0/8. Regressions: facts 7->0/12 (24 fact rows out of 1274 are undertrained at 2 epochs; answers are confident inventions), fwhm 8->1/8 (hallucinated constant on the 'full width at half maximum' wording), OOD 27%->21% (48 rows, within noise).

Settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`

Model `Qwen/Qwen2.5-1.5B-Instruct` · LoRA r=16 on all linear layers · 18.5M trainable of 1562M params · 2 epochs · 1274 train examples · 1329s on Apple MPS.

**Headline:** overall accuracy base **32.6%** → LoRA **65.1%** (n=298). ID 28.1% → 69.5%; OOD 6.2% → 20.8%.

**Forgetting check:** on general tasks never trained on (plain Python, general knowledge), base **88%** → LoRA **95%** (n=40). A drop here means the adapter has degraded abilities outside the fine-tuning domain (catastrophic forgetting). The `retain/general` curve in the training plot tracks it per epoch.

## 1. Data and leakage control

| split | stats | physics | analysis_facts | code | general |
|---|---|---|---|---|---|
| train | 500 | 150 | 24 | 600 | 0 |
| test_id | 80 | 22 | 12 | 96 | 0 |
| test_ood | 32 | 0 | 0 | 16 | 0 |
| test_retain | 0 | 0 | 0 | 0 | 40 |

Every answer is auto-graded: numeric tolerance (2%), label choice, required keywords, or **executing generated code against hidden test cases**.

Leakage rules: (1) **OOD families** (Asimov significance, signal strength μ, ndf, χ²-verdict, awkward mask, polyfit) never appear in training; (2) **ID families** use a phrasing template not used in train and parameter draws disjoint from train; (3) test inputs for code are hidden random cases.

| check | result |
|---|---|
| exact prompt overlap test↔train | 0 |
| exact answer overlap test↔train | 0 |
| OOD families present in train | none |
| reference answers failing own grader | 0 |
| max prompt similarity, raw (mean / max) ID | 0.04 / 0.75 |
| … OOD | 0.00 / 0.08 |
| max prompt similarity, numbers masked ID | 0.05 / 0.75 |
| … OOD | 0.03 / 0.18 |

Reading: ID tests share *problem structure* with train (high masked similarity is expected — that is what ID means) but not parameters, phrasing or answers. `analysis_facts` ID tests are only re-phrasings of facts seen in training, so that category measures recall, not generalisation. OOD is the fair test of transfer.

![leak](plots/leakage.png)

## 2. Training dynamics
![train](plots/training.png)

| held-out group | loss epoch 0 | loss final |
|---|---|---|
| id/stats | 1.66 | 0.48 |
| id/physics | 1.03 | 0.25 |
| id/code | 0.37 | 0.00 |
| id/analysis_facts | 3.58 | 0.54 |
| ood/stats | 1.49 | 1.73 |
| ood/code | 0.83 | 1.09 |
| retain/general | 0.62 | 0.33 |

Loss is computed on answer tokens only. A group whose loss stops improving (or rises) while train loss falls signals overfitting.

## 3. Accuracy
![cat](plots/acc_category.png)

| category | split | n | base | LoRA | Δ |
|---|---|---|---|---|---|
| stats | id | 80 | 40% [30%,51%] | 91% [83%,96%] | +51% |
| physics | id | 22 | 5% [1%,22%] | 18% [7%,39%] | +14% |
| analysis_facts | id | 12 | 0% [0%,24%] | 0% [0%,24%] | +0% |
| code | id | 96 | 27% [19%,37%] | 72% [62%,80%] | +45% |
| stats | ood | 32 | 9% [3%,24%] | 16% [7%,32%] | +6% |
| code | ood | 16 | 0% [0%,19%] | 31% [14%,56%] | +31% |
| general | retain | 40 | 88% [74%,95%] | 95% [83%,99%] | +7% |

**Format-agnostic accuracy** (correct number/label anywhere in the output, not only after `Final answer:`) — separates 'knows the answer' from 'follows the format':

| category | split | base | LoRA |
|---|---|---|---|
| stats | id | 40% | 81% |
| physics | id | 14% | 23% |
| analysis_facts | id | 0% | 0% |
| code | id | 27% | 72% |
| stats | ood | 9% | 16% |
| code | ood | 0% | 31% |
| general | retain | 88% | 95% |

**By difficulty**

| difficulty | split | n | base | LoRA |
|---|---|---|---|---|
| easy | id | 122 | 42% | 67% |
| easy | retain | 32 | 84% | 97% |
| medium | id | 88 | 9% | 73% |
| medium | ood | 24 | 12% | 8% |
| medium | retain | 8 | 100% | 88% |
| hard | ood | 24 | 0% | 33% |

**By problem family**

![fam](plots/acc_family.png)

## 4. Behaviour beyond accuracy
![beh](plots/behaviour.png)

| model | format compliance | repetition | length / reference | mean words |
|---|---|---|---|---|
| base | 89% | 0.016 | 7.81 | 104 |
| lora | 100% | 0.000 | 1.27 | 16 |

Format compliance = ends with `Final answer:` (numeric/label tasks) or contains a code block (code tasks). Repetition = share of repeated word 4-grams (degeneration).

## 5. Examples (intermediate reasoning and final answers)

**stats / id / fwhm — LoRA wrong**

| | |
|---|---|
| prompt | What full width at half maximum corresponds to sigma = 3.29 GeV? |
| reference | FWHM = 2*sqrt(2 ln 2)*sigma = 2.3548*sigma.<br>```python<br>import math<br>print(2.3548*3.29)<br>``` |
| base (✓) | The full width at half maximum (FWHM) of a Gaussian distribution is given by:<br><br>\[ \text{FWHM} = 2\sqrt{2\ln(2)} \times \sigma \]<br><br>where \( \sigma \) is the standard deviation.<br><br>Let's calculate this using Python.<br>```python<br>import math<br><br># Given value<br>sigma = 3.29  # in GeV<br><br># Calculate FWHM<br>fwhm = 2 * math.sqrt(2 * math.log(2)) * sigma<br>print(f"FWHM: {fwhm:.4g} GeV")<br>```<br>```output<br>FWHM: 5.0167 GeV<br>```<br>The full width at  … |
| LoRA (✗) | Full width at half maximum = 0.614 * sqrt(2 ln 2) * sigma = 0.785 * sigma.<br>```python<br>import math<br>print(0.785*3.29)<br>``` |

**stats / id / units — LoRA right**

| | |
|---|---|
| prompt | Express a value of 370326.0 fb in pb. |
| reference | 1 fb = 0.001 pb.<br>```python<br>import math<br>print(370326.0*0.001)<br>``` |
| base (✗) | To convert from femtobarns (fb) to picobarns (pb), you use the conversion factor \(1 \text{ fb} = 10^{-15} \text{ pb}\).<br><br>Here's how you can express this in Python:<br><br>```python<br># Define the value in fb<br>value_fb = 370326.0<br><br># Convert to pb using the conversion factor<br>value_pb = value_fb * 1e-15<br><br>print(value_pb)<br>```<br><br>This code will output the equivalent value in picobarns. |
| LoRA (✓) | 1 fb = 0.001 pb.<br>```python<br>import math<br>print(370326.0*0.001)<br>``` |

**physics / id / crack — LoRA wrong**

| | |
|---|---|
| prompt | Is a photon at eta 0.05 removed by the 1.37-1.52 transition-region veto? Say in the crack or outside the crack. |
| reference | \|eta\| = 0.05, the veto region is 1.37-1.52, so the photon is outside the crack.<br>Final answer: outside the crack |
| base (✗) | To determine whether a photon is inside or outside the 1.37-1.52 transition region veto based on its transverse momentum \( p_T \), we can use the following logic:<br><br>- If \( p_T < 1.37 \) GeV/c, the photon is considered to be "outside" the transition region.<br>- If \( p_T > 1.52 \) GeV/c, the photon is considered to be "inside" the transition region.<br><br>Here's how you could implement this logic in Python:<br><br>```python<br>def p … |
| LoRA (✗) | \|eta\| < 1.37 in the crack and 1.52 outside, so the photon is not removed.<br>Final answer: not removed |

**physics / id / crack — LoRA right**

| | |
|---|---|
| prompt | Is a photon at eta 0.41 removed by the 1.37-1.52 transition-region veto? Say in the crack or outside the crack. |
| reference | \|eta\| = 0.41, the veto region is 1.37-1.52, so the photon is outside the crack.<br>Final answer: outside the crack |
| base (✗) | To determine whether a photon is inside or outside the 1.37-1.52 transition region veto based on its transverse momentum \( p_T \), we can use the following logic:<br><br>- If \( p_T < 1.37 \) GeV/c, the photon is considered to be "outside" the transition region.<br>- If \( 1.37 \leq p_T < 1.52 \) GeV/c, the photon is considered to be "inside" the transition region.<br><br>Here's how you could implement this logic in Python:<br><br>```py … |
| LoRA (✓) | Is a photon at eta 0.41 removed by the 1.37-1.52 transition-region veto? Crack: 1.37, 1.52; outside the crack: 1.37-1.52.<br>0.41 is outside the crack.<br>Final answer: outside the crack |

**analysis_facts / id / facts — LoRA wrong**

| | |
|---|---|
| prompt | Please explain briefly. How is the MC weighted? |
| reference | weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000. |
| base (✗) | MC stands for Monte Carlo simulation, which is a statistical method used to model uncertain systems and predict their outcomes based on random sampling. In the context of machine learning, MC weighting refers to a technique that uses this method to improve the performance of certain types of models.<br><br>The basic idea behind MC weighting is to use multiple samples from an initial distribution (often a uniform or normal  … |
| LoRA (✗) | Weight = mc_weight * scale_factor, with 1.02345 for the H->gamma gamma dataset and 1.01768 for the WH->gamma gamma dataset. |

**code / id / c_crack — LoRA wrong**

| | |
|---|---|
| prompt | Python function `in_crack` of one argument eta that tells whether abs(eta) is strictly between 1.37 and 1.52. Signature: `in_crack(eta)`. |
| reference | ```python<br>def in_crack(eta):<br>    return 1.37 < abs(eta) < 1.52<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br>def in_crack(eta):<br>    """<br>    Checks if the absolute value of eta is strictly between 1.37 and 1.52.<br>    <br>    Parameters:<br>    - eta (float): The input angle in radians.<br><br>    Returns:<br>    - bool: True if \|eta\| is strictly between 1.37 and 1.52, False otherwise.<br>    """<br>    return 0.3 <= np.abs(eta) <= 0.2<br><br># Example usage:<br>print(in_crack(np.pi/4)) # Should print False<br>print(in_crack(-np. … |
| LoRA (✗) | ```python<br>def in_crack(eta):<br>    return 1.37 < eta < 1.52<br><br>``` |

**code / id / c_awk_above — LoRA right**

| | |
|---|---|
| prompt | Python/awkward: `n_above` sums, per event, the photons with pT greater than 25. Signature: `n_above(photon_pt)`. |
| reference | ```python<br>import awkward as ak<br><br>def n_above(photon_pt):<br>    return ak.sum(photon_pt > 25, axis=1)<br><br>``` |
| base (✗) | ```python<br>import awkward as ak<br><br>def n_above(photon_pt):<br>    return ak.sum(photon_pt > 25)<br>```<br><br>This function takes a tensor of photon transverse momenta (`photon_pt`) and returns the sum of the number of photons with pT greater than 25 in each event. |
| LoRA (✓) | ```python<br>import awkward as ak<br><br>def n_above(photon_pt):<br>    return ak.sum(photon_pt > 25, axis=1)<br><br>``` |

**stats / ood / mu — LoRA wrong**

| | |
|---|---|
| prompt | Given N_fit = 641 +/- 157 and N_SM = 770, compute mu +/- dmu. |
| reference | mu = N_fit/N_SM and dmu = dN/N_SM.<br>```python<br>import math<br>print((641/770, 157/770))<br>``` |
| base (✗) | ```python<br># Given values<br>N_fit = 641 + 157  # Total number of events in the fit<br>N_SM = 770        # Number of SM (Standard Model) events<br><br># Calculate mu and dmu<br>mu = N_fit / N_SM<br>dmu = abs((N_fit - N_SM) / N_SM)<br><br>print(f"mu: {mu}, dmu: {dmu}")<br>```<br><br>This code snippet calculates the ratio `mu` which represents the fraction of observed events over expected SM events, and its uncertainty `dmu`, which is the absolute diff … |
| LoRA (✗) | N_fit = N_SM + mu, dmu = 157.<br>```python<br>import math<br>print(770+157)<br>``` |

**stats / ood / chi2_verdict — LoRA right**

| | |
|---|---|
| prompt | Interpret chi2/ndf = 0.61: good fit, poor fit or overfit? Take 0.7-1.3 as acceptable. |
| reference | Acceptable range is about 0.7-1.3, so 0.61 indicates a overfit.<br>Final answer: overfit |
| base (✗) | The interpretation of $\chi^2 / \text{dof} = 0.61$ depends on the context and the range considered:<br><br>- If $0.7 - 1.3$ is taken as the acceptable range:<br>  - **Good Fit**: This value falls within the acceptable range.<br>  <br>- If $0.7 - 1.3$ is not included in the range (e.g., if it's strictly less than 0.7):<br>  - **Poor Fit**: The value is below the lower limit of the acceptable range.<br><br>To determine whether this fits into  … |
| LoRA (✓) | chi2/ndf = 0.61, the region is 0.7-1.3, so the signal is not overfit.<br>Final answer: not overfit |

**code / ood / c_polyfit — LoRA wrong**

| | |
|---|---|
| prompt | Implement `bkg_polynomial(x, y, order)`: shift x by 125 (use x - 125), fit a polynomial of the given order with numpy and return the coefficients as a list. Signature: `bkg_polynomial(x, y, order)`. |
| reference | ```python<br>import numpy as np<br><br>def bkg_polynomial(x, y, order):<br>    xc = np.asarray(x, float) - 125<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br>def bkg_polynomial(x, y, order):<br>    """<br>    Shifts x by 125 and fits a polynomial of the specified order to the data.<br>    <br>    Parameters:<br>    x (np.array): The input array for x values.<br>    y (np.array): The input array for y values.<br>    order (int): The degree of the polynomial to fit.<br><br>    Returns:<br>    list: Coefficients of the fitted polynomial in descending order of powers.<br>    """ … |
| LoRA (✗) | ```python<br>import numpy as np<br><br>def bkg_polynomial(x, y, order):<br>    x, y = np.asarray(x, float), np.asarray(y, float)<br>    x, y = x - 125, y<br>    p, _ = np.polyfit(x, y, order, w=y)<br>    return p.tolist()<br><br>``` |

**code / ood / c_polyfit — LoRA right**

| | |
|---|---|
| prompt | Implement `poly_fit(x, y, order)`: shift x by 125 (use x - 125), fit a polynomial of the given order with numpy and return the coefficients as a list. Signature: `poly_fit(x, y, order)`. |
| reference | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    xc = np.asarray(x, float) - 125<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    """<br>    Fits a polynomial of the specified order to the data points in x and y.<br>    <br>    Parameters:<br>        x (np.array): The independent variable values.<br>        y (np.array): The dependent variable values.<br>        order (int): The degree of the polynomial to fit.<br>        <br>    Returns:<br>        list: Coefficients of the fitted polynomial in descending orde … |
| LoRA (✓) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    x, y = np.asarray(x, float), np.asarray(y, float)<br>    p, _ = np.polyfit(x - 125, y, order, cov=True)<br>    return p.tolist()<br><br>``` |

**general / retain / g_flatten — LoRA wrong**

| | |
|---|---|
| prompt | Implement `flatten_once(xs)`: concatenate the sub-lists of xs in order. Signature: `flatten_once(xs)`. |
| reference | ```python<br>def flatten_once(xs):<br>    return [x for sub in xs for x in sub]<br><br>``` |
| base (✓) | ```python<br>def flatten_once(xs):<br>    """<br>    Concatenate the sub-lists of xs in order.<br>    <br>    Parameters:<br>    - xs (list): A list containing sub-lists to be concatenated.<br><br>    Returns:<br>    - list: The flattened version of xs.<br>    """<br>    return [item for sublist in xs for item in sublist]<br><br># Example usage<br>print(flatten_once([[1, 2], [3, 4], [5]]))  # Output: [1, 2, 3, 4, 5]<br>```<br><br>This function takes a nested list (`x … |
| LoRA (✗) | ```python<br>def flatten_once(xs):<br>    return [item for sublist in xs for item in (sublist,)]<br><br>``` |

**general / retain / g_knowledge — LoRA right**

| | |
|---|---|
| prompt | Who wrote 'Romeo and Juliet'? |
| reference | Shakespeare |
| base (✓) | William Shakespeare wrote "Romeo and Juliet."<br><br>Here is a simple Python code snippet to print this information:<br><br>```python<br>print("William Shakespeare")<br>```<br><br>This will output: William Shakespeare |
| LoRA (✓) | William Shakespeare wrote Romeo and Juliet.<br>Final answer: William Shakespeare |

## 6. Caveats
- Single run, one seed, 0.5B model; differences of a few points on n≈8 per family are noise (see CIs).
- Synthetic data are template-generated: ID accuracy partly measures template familiarity.
- Word-count repetition and keyword grading are crude proxies; code is judged only by hidden test cases, not style.
- Loss is computed on answer tokens only; the SFT objective also masks the prompt.
