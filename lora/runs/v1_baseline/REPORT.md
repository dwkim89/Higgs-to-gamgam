# H→γγ LoRA SFT — run `v1_baseline`

> Baseline. Numeric answers as text (model does arithmetic). 2 train phrasings/family, no augmentation. Some held-out code phrasings omit the signature.

**Findings:** Model computes numbers itself: correct formula but wrong arithmetic (e.g. lumi_scale 0/8). Some held-out code prompts lacked signatures (c_pull/c_chi2/c_sideband/c_weight 0/8). OOD stats loss rises after epoch 1 (overfitting).

Settings: `model=Qwen/Qwen2.5-0.5B-Instruct`, `epochs=4`, `lora_r=16`, `lr=0.0002`

Model `Qwen/Qwen2.5-0.5B-Instruct` · LoRA r=16 on all linear layers · 8.8M trainable of 503M params · 4 epochs · 1074 train examples · 803s on Apple MPS.

**Headline:** overall accuracy base **6.2%** → LoRA **36.4%** (n=225). ID 7.9% → 44.1%; OOD 0.0% → 8.3%.

## 1. Data and leakage control

| split | stats | physics | analysis_facts | code |
|---|---|---|---|---|
| train | 450 | 150 | 24 | 450 |
| test_id | 72 | 21 | 12 | 72 |
| test_ood | 32 | 0 | 0 | 16 |

Every answer is auto-graded: numeric tolerance (2%), label choice, required keywords, or **executing generated code against hidden test cases**.

Leakage rules: (1) **OOD families** (Asimov significance, signal strength μ, ndf, χ²-verdict, awkward mask, polyfit) never appear in training; (2) **ID families** use a phrasing template not used in train and parameter draws disjoint from train; (3) test inputs for code are hidden random cases.

| check | result |
|---|---|
| exact prompt overlap test↔train | 0 |
| exact answer overlap test↔train | 0 |
| OOD families present in train | none |
| reference answers failing own grader | 0 |
| max prompt similarity, raw (mean / max) ID | 0.04 / 0.75 |
| … OOD | 0.00 / 0.07 |
| max prompt similarity, numbers masked ID | 0.05 / 0.75 |
| … OOD | 0.02 / 0.18 |

Reading: ID tests share *problem structure* with train (high masked similarity is expected — that is what ID means) but not parameters, phrasing or answers. `analysis_facts` ID tests are only re-phrasings of facts seen in training, so that category measures recall, not generalisation. OOD is the fair test of transfer.

![leak](plots/leakage.png)

## 2. Training dynamics
![train](plots/training.png)

| held-out group | loss epoch 0 | loss final |
|---|---|---|
| id/stats | 1.75 | 0.48 |
| id/physics | 1.52 | 0.59 |
| id/code | 0.71 | 0.02 |
| id/analysis_facts | 3.90 | 0.10 |
| ood/stats | 2.01 | 2.40 |
| ood/code | 1.36 | 1.45 |

Loss is computed on answer tokens only. A group whose loss stops improving (or rises) while train loss falls signals overfitting.

## 3. Accuracy
![cat](plots/acc_category.png)

| category | split | n | base | LoRA | Δ |
|---|---|---|---|---|---|
| stats | id | 72 | 0% [0%,5%] | 33% [24%,45%] | +33% |
| physics | id | 21 | 24% [11%,45%] | 24% [11%,45%] | +0% |
| analysis_facts | id | 12 | 0% [0%,24%] | 75% [47%,91%] | +75% |
| code | id | 72 | 12% [7%,22%] | 56% [44%,66%] | +43% |
| stats | ood | 32 | 0% [0%,11%] | 12% [5%,28%] | +12% |
| code | ood | 16 | 0% [0%,19%] | 0% [0%,19%] | +0% |

**Format-agnostic accuracy** (correct number/label anywhere in the output, not only after `Final answer:`) — separates 'knows the answer' from 'follows the format':

| category | split | base | LoRA |
|---|---|---|---|
| stats | id | 1% | 25% |
| physics | id | 10% | 24% |
| analysis_facts | id | 0% | 75% |
| code | id | 12% | 56% |
| stats | ood | 0% | 12% |
| code | ood | 0% | 0% |

**By difficulty**

| difficulty | split | n | base | LoRA |
|---|---|---|---|---|
| easy | id | 113 | 12% | 52% |
| medium | id | 64 | 0% | 30% |
| medium | ood | 24 | 0% | 17% |
| hard | ood | 24 | 0% | 0% |

**By problem family**

![fam](plots/acc_family.png)

## 4. Behaviour beyond accuracy
![beh](plots/behaviour.png)

| model | format compliance | repetition | length / reference | mean words |
|---|---|---|---|---|
| base | 42% | 0.036 | 10.43 | 167 |
| lora | 100% | 0.000 | 0.97 | 17 |

Format compliance = ends with `Final answer:` (numeric/label tasks) or contains a code block (code tasks). Repetition = share of repeated word 4-grams (degeneration).

## 5. Examples (intermediate reasoning and final answers)

**stats / id / fwhm — LoRA wrong**

| | |
|---|---|
| prompt | What full width at half maximum corresponds to sigma = 1.01 GeV? |
| reference | FWHM = 2.3548*sigma = 2.3548*1.01 = 2.378 GeV.<br>Final answer: 2.378 |
| base (✗) | To determine the full width at half-maximum (FWHM) corresponding to a specific value of \(\sigma\) in GeV, we need to understand the relationship between \(\sigma\), \(W_{\text{max}}\), and \(W_{\text{min}}\).<br><br>The FWHM is defined as:<br>\[ W_{\text{max}} - W_{\text{min}} = \frac{\sigma}{2} \]<br><br>Given that you want to find the FWHM for a specific \(\sigma\), let's assume you have a set of data points where \(\sigma\) val … |
| LoRA (✗) | sigma = 0.5*erfc(Z/sqrt(2)) with Z = 1.01 gives Z = 1.647.<br>Final answer: 1.647 |

**stats / id / pull — LoRA right**

| | |
|---|---|
| prompt | Bin content 577, background expectation 577: what is (data - bkg)/sqrt(bkg)? |
| reference | pull = (577 - 577)/sqrt(577) = 0.<br>Final answer: 0 |
| base (✗) | The expression you've provided appears to be in the context of statistical analysis or data processing, particularly when dealing with the difference between two sets of data and their variances. Let's break down the components:<br><br>1. **Data**: This refers to the actual values or measurements that make up your dataset.<br>2. **Bkg (Background)**: This typically represents some constant or noise term that might influence t … |
| LoRA (✓) | (data - bkg)/sqrt(bkg) = (577 - 577)/sqrt(577) = 0.<br>Final answer: 0 |

**physics / id / crack — LoRA wrong**

| | |
|---|---|
| prompt | Is a photon at eta 1.43 removed by the 1.37-1.52 transition-region veto? Say in the crack or outside the crack. |
| reference | \|eta\| = 1.43, the veto region is 1.37-1.52, so the photon is in the crack.<br>Final answer: in the crack |
| base (✗) | The 1.37-1.52 transition region is a key region in the cosmic ray spectrum where high-energy protons and antiprotons are produced. The presence of these particles can be detected through various methods, including particle detectors like the ATLAS experiment at CERN.<br><br>When a proton or anti-proton interacts with matter, it can produce a wide range of secondary particles depending on its energy and the properties of th … |
| LoRA (✗) | eta = 1.43, the veto region is 1.37-1.52, so the photon is outside the crack.<br>Final answer: outside the crack |

**physics / id / crack — LoRA right**

| | |
|---|---|
| prompt | Is a photon at eta 0.1 removed by the 1.37-1.52 transition-region veto? Say in the crack or outside the crack. |
| reference | \|eta\| = 0.1, the veto region is 1.37-1.52, so the photon is outside the crack.<br>Final answer: outside the crack |
| base (✗) | The 1.37-1.52 transition region is a key region in the cosmic ray physics of high-energy particles, particularly those with energies above about 10 MeV. The presence of this region can significantly affect the detection efficiency of certain types of particle detectors.<br><br>When a photon (a type of electromagnetic radiation) hits an ionized gas (such as air), it can be deflected and scattered into different energy state … |
| LoRA (✓) | eta = 0.1, the veto region is 1.37-1.52, so the photon is outside the crack.<br>Final answer: outside the crack |

**analysis_facts / id / facts — LoRA wrong**

| | |
|---|---|
| prompt | Please explain briefly. What was the fit result? |
| reference | 309,817 data events pass the selection; the fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC. |
| base (✗) | I apologize, but I'm not able to provide an answer as you've not specified what "the fit result" refers to in your message. Could you please clarify which specific aspect of AI or machine learning is being referred to and what kind of result you're asking about? The information provided so far does not contain enough context for me to understand what you're looking for. If you have any questions related to AI, machin … |
| LoRA (✗) | 309,845 data events pass the selection; the fit gives about 1292 signal events with sigma 1.2 GeV and chi2/ndf 1.07, versus 1362 expected from ggH+VBF MC. |

**analysis_facts / id / facts — LoRA right**

| | |
|---|---|
| prompt | Please explain briefly. How is the MC weighted? |
| reference | weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000. |
| base (✗) | The "MC" in the context of machine learning models refers to the mean (average) value of the model's performance metrics over all training data. In other words, it represents the average outcome or score that the model achieves across all examples it has seen during its training process.<br><br>When you train a machine learning model using a dataset, the model learns to predict outcomes based on the input features and para … |
| LoRA (✓) | weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000. |

**code / id / c_pull — LoRA wrong**

| | |
|---|---|
| prompt | Python function `pulls` of two equal-length sequences giving bin-by-bin pulls with uncertainty sqrt(bkg). |
| reference | ```python<br>import numpy as np<br><br>def pulls(data, bkg):<br>    data, bkg = np.asarray(data, float), np.asarray(bkg, float)<br>    return ((data - bkg) / np.sqrt(bkg)).tolist()<br><br>``` |
| base (✗) | Certainly! I'll provide you with the Python function `pulls` that performs bin-by-bin pulls with uncertainty \(\sqrt{bkg}\) for two equal-length sequences.<br><br>Here's the code:<br><br>```python<br>import numpy as np<br><br>def pulls(x, y, bkg):<br>    """<br>    Perform bin-by-bin pulls on two equal-length sequences.<br>    <br>    Parameters:<br>    x (np.ndarray): The first input sequence.<br>    y (np.ndarray): The second input sequence.<br>    bkg (fl … |
| LoRA (✗) | ```python<br>import math<br><br>def pulls(seq1, seq2):<br>    data, sigma = zip(*seq1 * seq2)<br>    return data, sigma<br><br>``` |

**code / id / c_sig — LoRA right**

| | |
|---|---|
| prompt | Define `sig` with arguments s (signal) and b (background) that computes the significance s/sqrt(s+b). |
| reference | ```python<br>import math<br><br>def sig(s, b):<br>    return s / math.sqrt(s + b)<br><br>``` |
| base (✓) | The function you've described is called "significance" or "signal-to-background ratio" in some contexts. It's often used in signal processing to quantify how much of a particular signal is being filtered out by a background noise.<br><br>Here’s an example implementation in Python:<br><br>```python<br>import math<br><br>def sig(s, b):<br>    # Calculate the significance using the formula: s / sqrt(s + b)<br>    return s / math.sqrt(s + b)<br><br># Ex … |
| LoRA (✓) | ```python<br>import math<br><br>def sig(s, b):<br>    return s / math.sqrt(s + b)<br><br>``` |

**stats / ood / mu — LoRA wrong**

| | |
|---|---|
| prompt | Given N_fit = 1954 +/- 69 and N_SM = 1620, compute mu +/- dmu. |
| reference | mu = 1954/1620 = 1.206, dmu = 69/1620 = 0.04259.<br>Final answer: mu = 1.206 +/- 0.04259 |
| base (✗) | To compute the mean (μ) and standard deviation of the fitted values \(N_{\text{fit}}\) and the standard deviation of the residuals \(N_{\text{residual}}\), we can use the given information:<br><br>- \(N_{\text{fit}} = 1954 \pm 69\)<br>- \(N_{\text{residual}} = 1620\)<br><br>### Step-by-Step Calculation<br><br>#### 1. Compute the Mean (\(\mu\))<br><br>The mean is calculated as:<br>\[ \mu = \frac{N_{\text{fit}} + N_{\text{residual}}}{2} \]<br><br>Substit … |
| LoRA (✗) | mu = (N_fit + N_SM)/2 = 1954 + 1620 = 3574, dmu = (N_fit - N_SM)/2 = 69.<br>Final answer: 3574 69 |

**stats / ood / chi2_verdict — LoRA right**

| | |
|---|---|
| prompt | Interpret chi2/ndf = 1.0: good fit, poor fit or overfit? Take 0.7-1.3 as acceptable. |
| reference | Acceptable range is about 0.7-1.3, so 1.0 indicates a good fit.<br>Final answer: good fit |
| base (✗) | The Chi-Square (χ²) statistic and the Number of Good Folds (ndf) value together provide a measure of how well your model fits your data. The Chi-Square statistic is used to determine if there's a significant difference between the observed and expected frequencies in each cell of a contingency table. A high Chi-Square value indicates that the observed frequencies do not match the expected frequencies, suggesting that … |
| LoRA (✓) | chi2/ndf = 1.0: good fit.<br>Final answer: good fit |

**code / ood / c_polyfit — LoRA wrong**

| | |
|---|---|
| prompt | Python: `poly_fit` fits a background polynomial to bin contents y at positions x, centred by subtracting 125, and returns np.polyfit's coefficients as a list. |
| reference | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    xc = np.asarray(x, float) - 125<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | To fit a background polynomial to bin contents \( y \) at positions \( x \), you can use the `polyfit` function from the NumPy library in Python. The background polynomial is typically defined as:<br><br>\[ y = b_0 + b_1 x + b_2 x^2 + b_3 x^3 \]<br><br>where \( b_0, b_1, b_2, \) and \( b_3 \) are the coefficients that need to be determined.<br><br>Here's how you can do it using `polyfit`:<br><br>```python<br>import numpy as np<br><br># Define the da … |
| LoRA (✗) | ```python<br>import numpy as np<br><br>def poly_fit(x, y):<br>    x, y = np.asarray(x, float), np.asarray(y, float)<br>    return np.polyfit(x, y, 1)<br><br>``` |

## 6. Caveats
- Single run, one seed, 0.5B model; differences of a few points on n≈8 per family are noise (see CIs).
- Synthetic data are template-generated: ID accuracy partly measures template familiarity.
- Word-count repetition and keyword grading are crude proxies; code is judged only by hidden test cases, not style.
- Loss is computed on answer tokens only; the SFT objective also masks the prompt.
