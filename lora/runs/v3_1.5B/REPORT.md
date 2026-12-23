# H→γγ LoRA SFT — run `v3_1.5B`

> v2 settings (executed arithmetic, code signatures, augmented phrasings) on Qwen2.5-1.5B-Instruct, 3 epochs (v2: 0.5B, 2 epochs).

**Findings:** Same data as v2, so the gain is from model size (+1 epoch). Overall 34.5%->51.8%, OOD 2%->27%. Unseen phrasings now map to the right formula (sig_simple 0->6/8, fwhm 0->8/8, redchi2 1->8/8, sig_asimov OOD 0->4/8, c_polyfit OOD 1->7/8, c_pull 0->7/8, c_sideband 0->8/8). Facts 1->7/12. Regressions: pull 8->0/8 because the model sometimes skips the code block and does the arithmetic itself (wrong); c_mgg 8->2/8 ignores 'pT in MeV' (missing /1000). Still 0: mgg, expected, mu, c_awk, c_weight. OOD loss is lowest at epoch 1 and rises after: 1-2 epochs is the sweet spot.

Settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=3`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`

Model `Qwen/Qwen2.5-1.5B-Instruct` · LoRA r=16 on all linear layers · 18.5M trainable of 1562M params · 3 epochs · 1074 train examples · 1546s on Apple MPS.

**Headline:** overall accuracy base **15.0%** → LoRA **51.8%** (n=226). ID 19.1% → 58.4%; OOD 0.0% → 27.1%.

## 1. Data and leakage control

| split | stats | physics | analysis_facts | code |
|---|---|---|---|---|
| train | 450 | 150 | 24 | 450 |
| test_id | 72 | 22 | 12 | 72 |
| test_ood | 32 | 0 | 0 | 16 |

Every answer is auto-graded: numeric tolerance (2%), label choice, required keywords, or **executing generated code against hidden test cases**.

Leakage rules: (1) **OOD families** (Asimov significance, signal strength μ, ndf, χ²-verdict, awkward mask, polyfit) never appear in training; (2) **ID families** use a phrasing template not used in train and parameter draws disjoint from train; (3) test inputs for code are hidden random cases.

| check | result |
|---|---|
| exact prompt overlap test↔train | 0 |
| exact answer overlap test↔train | 0 |
| OOD families present in train | none |
| reference answers failing own grader | 0 |
| max prompt similarity, raw (mean / max) ID | 0.05 / 0.75 |
| … OOD | 0.00 / 0.08 |
| max prompt similarity, numbers masked ID | 0.06 / 0.75 |
| … OOD | 0.03 / 0.18 |

Reading: ID tests share *problem structure* with train (high masked similarity is expected — that is what ID means) but not parameters, phrasing or answers. `analysis_facts` ID tests are only re-phrasings of facts seen in training, so that category measures recall, not generalisation. OOD is the fair test of transfer.

![leak](plots/leakage.png)

## 2. Training dynamics
![train](plots/training.png)

| held-out group | loss epoch 0 | loss final |
|---|---|---|
| id/stats | 1.95 | 0.33 |
| id/physics | 1.21 | 0.19 |
| id/code | 0.49 | 0.02 |
| id/analysis_facts | 3.58 | 0.14 |
| ood/stats | 1.64 | 1.51 |
| ood/code | 0.97 | 1.12 |

Loss is computed on answer tokens only. A group whose loss stops improving (or rises) while train loss falls signals overfitting.

## 3. Accuracy
![cat](plots/acc_category.png)

| category | split | n | base | LoRA | Δ |
|---|---|---|---|---|---|
| stats | id | 72 | 18% [11%,28%] | 68% [57%,78%] | +50% |
| physics | id | 22 | 5% [1%,22%] | 23% [10%,43%] | +18% |
| analysis_facts | id | 12 | 0% [0%,24%] | 58% [32%,81%] | +58% |
| code | id | 72 | 28% [19%,39%] | 60% [48%,70%] | +32% |
| stats | ood | 32 | 0% [0%,11%] | 19% [9%,35%] | +19% |
| code | ood | 16 | 0% [0%,19%] | 44% [23%,67%] | +44% |

**Format-agnostic accuracy** (correct number/label anywhere in the output, not only after `Final answer:`) — separates 'knows the answer' from 'follows the format':

| category | split | base | LoRA |
|---|---|---|---|
| stats | id | 22% | 57% |
| physics | id | 27% | 27% |
| analysis_facts | id | 0% | 58% |
| code | id | 28% | 60% |
| stats | ood | 0% | 25% |
| code | ood | 0% | 44% |

**By difficulty**

| difficulty | split | n | base | LoRA |
|---|---|---|---|---|
| easy | id | 114 | 26% | 72% |
| medium | id | 64 | 6% | 34% |
| medium | ood | 24 | 0% | 8% |
| hard | ood | 24 | 0% | 46% |

**By problem family**

![fam](plots/acc_family.png)

## 4. Behaviour beyond accuracy
![beh](plots/behaviour.png)

| model | format compliance | repetition | length / reference | mean words |
|---|---|---|---|---|
| base | 48% | 0.028 | 10.41 | 165 |
| lora | 100% | 0.000 | 1.03 | 18 |

Format compliance = ends with `Final answer:` (numeric/label tasks) or contains a code block (code tasks). Repetition = share of repeated word 4-grams (degeneration).

## 5. Examples (intermediate reasoning and final answers)

**stats / id / pull — LoRA wrong**

| | |
|---|---|
| prompt | Bin content 2773, background expectation 2822: what is (data - bkg)/sqrt(bkg)? |
| reference | pull = (d - b)/sqrt(b).<br>```python<br>import math<br>print((2773-2822)/math.sqrt(2822))<br>``` |
| base (✗) | The expression \((\text{data} - \text{bkg}) / \sqrt{\text{bkg}}\) represents the standard deviation of the data relative to the background subtracted from the data.<br><br>Here's a breakdown:<br><br>1. **Data**: This is the measured value or set of values you're analyzing.<br>2. **Background (\(bkg\))**: This is typically the expected value or average that you subtract from your data to remove systematic effects like noise or basel … |
| LoRA (✗) | ((2773-2822)/sqrt(2822)) = -0.1459.<br>Final answer: -0.1459 |

**stats / id / fwhm — LoRA right**

| | |
|---|---|
| prompt | What full width at half maximum corresponds to sigma = 3.29 GeV? |
| reference | FWHM = 2*sqrt(2 ln 2)*sigma = 2.3548*sigma.<br>```python<br>import math<br>print(2.3548*3.29)<br>``` |
| base (✗) | The term "full width at half maximum" (FWHM) refers to the distance between two points on either side of the peak in a Gaussian distribution where the intensity is reduced to half its value at the peak. For a Gaussian function \( f(x) = \frac{1}{\sigma \sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}} \), the FWHM can be calculated using the formula:<br><br>\[ \text{FWHM} = 2 \sqrt{2 \ln(2)} \cdot \sigma \]<br><br>Given that \(\sigm … |
| LoRA (✓) | FWHM = 2*sqrt(2 ln 2)*sigma = 2.3548*sigma.<br>```python<br>import math<br>print(2.3548*3.29)<br>``` |

**physics / id / crack — LoRA wrong**

| | |
|---|---|
| prompt | Is a photon at eta 1.45 removed by the 1.37-1.52 transition-region veto? Say in the crack or outside the crack. |
| reference | \|eta\| = 1.45, the veto region is 1.37-1.52, so the photon is in the crack.<br>Final answer: in the crack |
| base (✗) | The question is about particle physics and specifically relates to the concept of "eta" mesons and their decay into other particles. The term "veto" typically refers to a mechanism used in high-energy physics experiments to detect and exclude certain types of events from analysis.<br><br>In this context:<br><br>1. **Eta Meson Decay**: An eta meson (η) can decay through various processes, including transitions involving protons a … |
| LoRA (✗) | eta = 1.45, the veto region is 1.37-1.52, so the photon is outside the crack.<br>Final answer: outside the crack |

**physics / id / crack — LoRA right**

| | |
|---|---|
| prompt | Is a photon at eta 0.41 removed by the 1.37-1.52 transition-region veto? Say in the crack or outside the crack. |
| reference | \|eta\| = 0.41, the veto region is 1.37-1.52, so the photon is outside the crack.<br>Final answer: outside the crack |
| base (✗) | The 1.37-1.52 keV transition region veto is designed to detect high-energy photons that might be produced during particle interactions within certain regions of an experiment. The term "eta" (η) refers to the transverse momentum of the detected particles.<br><br>In this context:<br><br>- **Eta (η)**: This parameter measures the transverse momentum of the detected particles relative to the beam direction.<br>- **Transition Region Ve … |
| LoRA (✓) | eta = 0.41, the veto region is 1.37-1.52, so the photon is outside the crack.<br>Final answer: outside the crack |

**analysis_facts / id / facts — LoRA wrong**

| | |
|---|---|
| prompt | Please explain briefly. What was the fit result? |
| reference | 309,817 data events pass the selection; the fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC. |
| base (✗) | I'm sorry, but I don't have any specific context or information about what you're referring to when asking "What was the fit result?" without more details. Could you please provide some additional context or clarify your question? This will help me give you a more accurate and relevant response. |
| LoRA (✗) | 30896 data events pass the selection; the fit gives about 1072 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1452 expected from ggH+VBF MC. |

**analysis_facts / id / facts — LoRA right**

| | |
|---|---|
| prompt | Please explain briefly. How is the MC weighted? |
| reference | weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000. |
| base (✗) | MC stands for Monte Carlo simulation, which is a statistical method used to model uncertain events and predict their outcomes based on random sampling. In the context of machine learning, MC weighting refers to a technique that uses this method to assign weights to data points during training.<br><br>Here's how it works in simple terms:<br><br>1. **Data Collection**: Gather a large dataset with multiple examples (e.g., images, t … |
| LoRA (✓) | weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000. |

**code / id / c_pull — LoRA wrong**

| | |
|---|---|
| prompt | Python function `pulls` of two equal-length sequences giving bin-by-bin pulls with uncertainty sqrt(bkg). Signature: `pulls(data, bkg)`. |
| reference | ```python<br>import numpy as np<br><br>def pulls(data, bkg):<br>    data, bkg = np.asarray(data, float), np.asarray(bkg, float)<br>    return ((data - bkg) / np.sqrt(bkg)).tolist()<br><br>``` |
| base (✗) | The Python function you're referring to is likely from the `astropy.stats` module, which provides tools for statistical analysis in astronomy and astrophysics. The function `pulls` computes the bin-by-bin pull values between two datasets (`data` and `bkg`). A pull value indicates how much one dataset deviates from another within each bin.<br><br>Here's a brief explanation of what the function does:<br><br>- **Parameters**:<br>  - ` … |
| LoRA (✗) | ```python<br>import numpy as np<br><br>def pulls(data, bkg):<br>    data, bkg = np.asarray(data, float), np.asarray(bkg, float)<br>    return ((data - bkg) / bkg).sqrt()<br><br>``` |

**code / id / c_sig — LoRA right**

| | |
|---|---|
| prompt | Define `sig` with arguments s (signal) and b (background) that computes the significance s/sqrt(s+b). Signature: `sig(s, b)`. |
| reference | ```python<br>import math<br><br>def sig(s, b):<br>    return s / math.sqrt(s + b)<br><br>``` |
| base (✓) | To define the function `sig(s, b)` which computes the significance \( \frac{s}{\sqrt{s + b}} \), you can use Python's standard library functions for mathematical operations. Here is how you could write this in Python:<br><br>```python<br>import math<br><br>def sig(s, b):<br>    # Compute the significance using the given formula<br>    return s / math.sqrt(s + b)<br><br># Example usage:<br>s = 10<br>b = 5<br>result = sig(s, b)<br>print(f"The significance o … |
| LoRA (✓) | ```python<br>import math<br><br>def sig(s, b):<br>    return s / math.sqrt(s + b)<br><br>``` |

**stats / ood / mu — LoRA wrong**

| | |
|---|---|
| prompt | Given N_fit = 641 +/- 157 and N_SM = 770, compute mu +/- dmu. |
| reference | mu = N_fit/N_SM and dmu = dN/N_SM.<br>```python<br>import math<br>print((641/770, 157/770))<br>``` |
| base (✗) | To compute the mean (\(\mu\)) and its uncertainty (\(d\mu\)), we need to use the given values for \(N_{fit}\) and \(N_{SM}\). The formula for the mean is:<br><br>\[<br>\mu = \frac{N_{fit} + N_{SM}}{2}<br>\]<br><br>The uncertainty in the mean (\(d\mu\)) can be calculated using the following steps:<br><br>1. Calculate the total number of data points:<br>   \[<br>   N_{total} = N_{fit} + N_{SM}<br>   \]<br>   <br>2. Use the standard error of the mean (SEM),  … |
| LoRA (✗) | Delta mu = mu - m_yy, with m_yy = 95 GeV.<br>```python<br>import math<br>print(641-95)<br>``` |

**stats / ood / chi2_verdict — LoRA right**

| | |
|---|---|
| prompt | Interpret chi2/ndf = 0.73: good fit, poor fit or overfit? Take 0.7-1.3 as acceptable. |
| reference | Acceptable range is about 0.7-1.3, so 0.73 indicates a good fit.<br>Final answer: good fit |
| base (✗) | The interpretation of the chi-squared (χ²) statistic and degrees of freedom (d.f.) is crucial in statistical analysis, particularly when assessing model fit. Let's break down your question:<br><br>### Chi-Squared (χ²) Statistic:<br>- **Value**: The χ² value measures how well the observed data fits the expected values under the null hypothesis.<br>- **Range**: Typically ranges from 0 to ∞.<br>- **Significance**:<br>  - A high χ² value  … |
| LoRA (✓) | chi2/ndf = 0.73, the model fits the data reasonably well (chi2/ndf < 1).<br>Final answer: good fit |

**code / ood / c_polyfit — LoRA wrong**

| | |
|---|---|
| prompt | Implement `bkg_polynomial(x, y, order)`: shift x by 125 (use x - 125), fit a polynomial of the given order with numpy and return the coefficients as a list. Signature: `bkg_polynomial(x, y, order)`. |
| reference | ```python<br>import numpy as np<br><br>def bkg_polynomial(x, y, order):<br>    xc = np.asarray(x, float) - 125<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | To implement the function `bkg_polynomial(x, y, order)`, we need to follow these steps:<br><br>1. Shift the values in `x` by subtracting 125 from each element.<br>2. Fit a polynomial of the specified order using NumPy's curve fitting capabilities.<br><br>Here is how you can do it:<br><br>```python<br>import numpy as np<br><br>def bkg_polynomial(x, y, order):<br>    """<br>    Fits a polynomial of the given order to the shifted data points (x, y).<br>    <br> … |
| LoRA (✗) | ```python<br>import numpy as np<br><br>def bkg_polynomial(x, y, order):<br>    x, y = np.asarray(x, float), np.asarray(y, float)<br>    x, y = x - 125, y - y.mean()<br>    p = np.polyfit(x, y, order)<br>    return p.tolist()<br><br>``` |

**code / ood / c_polyfit — LoRA right**

| | |
|---|---|
| prompt | Implement `poly_fit(x, y, order)`: shift x by 125 (use x - 125), fit a polynomial of the given order with numpy and return the coefficients as a list. Signature: `poly_fit(x, y, order)`. |
| reference | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    xc = np.asarray(x, float) - 125<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | To implement the function `poly_fit(x, y, order)` that shifts the values in `x` by 125 and fits a polynomial of the given order using NumPy, you can follow these steps:<br><br>1. Shift the values in `x` by 125.<br>2. Use NumPy's `polyfit` to fit a polynomial of the specified order to the shifted data.<br><br>Here is how you can do it:<br><br>```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    """<br>    Fits a polynomial of the giv … |
| LoRA (✓) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    x, y = np.asarray(x, float), np.asarray(y, float)<br>    x -= 125<br>    p = np.polyfit(x, y, order)<br>    return p.tolist()<br><br>``` |

## 6. Caveats
- Single run, one seed, 0.5B model; differences of a few points on n≈8 per family are noise (see CIs).
- Synthetic data are template-generated: ID accuracy partly measures template familiarity.
- Word-count repetition and keyword grading are crude proxies; code is judged only by hidden test cases, not style.
- Loss is computed on answer tokens only; the SFT objective also masks the prompt.
