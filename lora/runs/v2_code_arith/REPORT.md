# H→γγ LoRA SFT — run `v2_code_arith`

> Numeric answers = formula + python print (executed); every code prompt states the signature; train prompts get 6 wrapper phrasings; 2 epochs (v1: 4).

**Findings:** Executed arithmetic fixes formula-correct tasks (lumi_scale 0->8/8, pull 2->8/8). Remaining failures are wrong formulas on the unseen test phrasing (sig_simple, fwhm, mgg drop terms) and logic slips (c_crack 'or' vs 'and'). Facts collapse 9/12->1/12: 2 epochs underfit the 24 fact examples. Bottleneck moved from arithmetic to understanding.

Settings: `model=Qwen/Qwen2.5-0.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`

Model `Qwen/Qwen2.5-0.5B-Instruct` · LoRA r=16 on all linear layers · 8.8M trainable of 503M params · 2 epochs · 1074 train examples · 450s on Apple MPS.

**Headline:** overall accuracy base **10.2%** → LoRA **34.5%** (n=226). ID 12.4% → 43.3%; OOD 2.1% → 2.1%.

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
| id/stats | 2.08 | 0.45 |
| id/physics | 1.46 | 0.21 |
| id/code | 0.61 | 0.01 |
| id/analysis_facts | 3.90 | 0.70 |
| ood/stats | 1.95 | 1.74 |
| ood/code | 1.26 | 1.24 |

Loss is computed on answer tokens only. A group whose loss stops improving (or rises) while train loss falls signals overfitting.

## 3. Accuracy
![cat](plots/acc_category.png)

| category | split | n | base | LoRA | Δ |
|---|---|---|---|---|---|
| stats | id | 72 | 3% [1%,10%] | 49% [37%,60%] | +46% |
| physics | id | 22 | 18% [7%,39%] | 36% [20%,57%] | +18% |
| analysis_facts | id | 12 | 0% [0%,24%] | 8% [1%,35%] | +8% |
| code | id | 72 | 22% [14%,33%] | 46% [35%,57%] | +24% |
| stats | ood | 32 | 3% [1%,16%] | 0% [0%,11%] | -3% |
| code | ood | 16 | 0% [0%,19%] | 6% [1%,28%] | +6% |

**Format-agnostic accuracy** (correct number/label anywhere in the output, not only after `Final answer:`) — separates 'knows the answer' from 'follows the format':

| category | split | base | LoRA |
|---|---|---|---|
| stats | id | 1% | 39% |
| physics | id | 5% | 36% |
| analysis_facts | id | 0% | 8% |
| code | id | 22% | 46% |
| stats | ood | 0% | 0% |
| code | ood | 0% | 6% |

**By difficulty**

| difficulty | split | n | base | LoRA |
|---|---|---|---|---|
| easy | id | 114 | 19% | 50% |
| medium | id | 64 | 0% | 31% |
| medium | ood | 24 | 4% | 0% |
| hard | ood | 24 | 0% | 4% |

**By problem family**

![fam](plots/acc_family.png)

## 4. Behaviour beyond accuracy
![beh](plots/behaviour.png)

| model | format compliance | repetition | length / reference | mean words |
|---|---|---|---|---|
| base | 40% | 0.038 | 10.82 | 170 |
| lora | 96% | 0.005 | 1.22 | 20 |

Format compliance = ends with `Final answer:` (numeric/label tasks) or contains a code block (code tasks). Repetition = share of repeated word 4-grams (degeneration).

## 5. Examples (intermediate reasoning and final answers)

**stats / id / fwhm — LoRA wrong**

| | |
|---|---|
| prompt | What full width at half maximum corresponds to sigma = 3.29 GeV? |
| reference | FWHM = 2*sqrt(2 ln 2)*sigma = 2.3548*sigma.<br>```python<br>import math<br>print(2.3548*3.29)<br>``` |
| base (✗) | To determine the full width at half-maximum (FWHM) corresponding to a specific value of \(\sigma\) in GeV, we need to understand the relationship between \(\sigma\), \(W_{\text{max}}\), and \(W_{\text{min}}\).<br><br>The FWHM is defined as:<br>\[ W_{\text{max}} - W_{\text{min}} = \frac{\sigma}{2} \]<br><br>Given that you want to find the FWHM for \(\sigma = 3.29 \times 10^6 \text{ GeV}\), we can rearrange the formula to solve for \ … |
| LoRA (✗) | For a symmetric PDF with its peak at x = sigma, the integral of the signal over its full width is proportional to the total energy in the window.<br>```python<br>import math<br>print(3.29*1000)<br>``` |

**stats / id / pull — LoRA right**

| | |
|---|---|
| prompt | Bin content 2773, background expectation 2822: what is (data - bkg)/sqrt(bkg)? |
| reference | pull = (d - b)/sqrt(b).<br>```python<br>import math<br>print((2773-2822)/math.sqrt(2822))<br>``` |
| base (✗) | The expression you've provided appears to be part of a mathematical calculation or formula used in the context of data processing and analysis. Let's break down the components:<br><br>1. **Data**: This likely refers to some form of numerical data that needs to be processed.<br>2. **Bkg (Background)**: This could represent some kind of noise, uncertainty, or other irrelevant information that might be present in the data.<br><br>Give … |
| LoRA (✓) | (data - bkg)/sqrt(bkg) = (x - y)/sqrt(y).<br>```python<br>import math<br>print((2773-2822)/math.sqrt(2822))<br>``` |

**physics / id / crack — LoRA wrong**

| | |
|---|---|
| prompt | Is a photon at eta 1.45 removed by the 1.37-1.52 transition-region veto? Say in the crack or outside the crack. |
| reference | \|eta\| = 1.45, the veto region is 1.37-1.52, so the photon is in the crack.<br>Final answer: in the crack |
| base (✗) | The 1.37-1.52 transition region is a key region in the cosmic ray spectrum where high-energy protons and alpha particles can be detected. The presence of these particles in this region suggests that they may have been produced in collisions with other particles, such as electrons or positrons.<br><br>When a photon (a particle of light) interacts with matter, it can produce various types of particles depending on its energy … |
| LoRA (✗) | 3.07-3.32, so the photon is outside the crack.<br>Final answer: outside the crack |

**physics / id / crack — LoRA right**

| | |
|---|---|
| prompt | Is a photon at eta 0.41 removed by the 1.37-1.52 transition-region veto? Say in the crack or outside the crack. |
| reference | \|eta\| = 0.41, the veto region is 1.37-1.52, so the photon is outside the crack.<br>Final answer: outside the crack |
| base (✗) | The 1.37-1.52 transition region is a key region in the cosmic ray spectrum where high-energy protons and alpha particles can be detected. The energy of these particles ranges from about 10 to 100 MeV (MeV being the unit of energy).<br><br>When a proton or an alpha particle hits a target material, it can produce secondary particles such as electrons, positrons, and other charged particles. These secondary particles can then … |
| LoRA (✓) | 3.57-3.62, so the photon is outside the crack.<br>Final answer: outside the crack |

**analysis_facts / id / facts — LoRA wrong**

| | |
|---|---|
| prompt | Please explain briefly. What was the fit result? |
| reference | 309,817 data events pass the selection; the fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC. |
| base (✗) | I apologize, but I'm not able to provide an answer as you've not specified what "the fit result" refers to in your message. Could you please clarify which specific aspect of AI or machine learning is being referred to and what kind of result you're asking about? The information provided so far does not contain enough context for me to understand what you're looking for. If you have any questions related to AI, machin … |
| LoRA (✗) | 3 sigma signal in 1 sigma background; tight ID plus photon is about 25%; tight ID minus photon is about 75%; tight ID is about 40% in 1 sigma; tight ID plus photon is about 60% in 1 sigma; tight ID minus photon is about 40% in 1 sigma; tight ID is about 35% in 1 sigma; tight ID plus photon is about 85% in 1 sigma; tight ID minus photon is about 15% in 1 sigma; tight ID is about 90% in 1 sigma; tight ID plus photon is … |

**analysis_facts / id / facts — LoRA right**

| | |
|---|---|
| prompt | Please explain briefly. How is the MC weighted? |
| reference | weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000. |
| base (✗) | The "MC" in the context of machine learning models refers to the mean (average) value of the model's performance metrics over all training data. This means that the model's overall performance is calculated as the average of its various performance measures across all examples it has seen during training.<br><br>In other words, if you have a set of predictions from your machine learning model and want to evaluate how well  … |
| LoRA (✓) | weight = mcWeight * xsec * lumi / sum_of_weights, with xsec and lumi in pb and sum_of_weights in fb^-1, respectively. |

**code / id / c_pull — LoRA wrong**

| | |
|---|---|
| prompt | Python function `pulls` of two equal-length sequences giving bin-by-bin pulls with uncertainty sqrt(bkg). Signature: `pulls(data, bkg)`. |
| reference | ```python<br>import numpy as np<br><br>def pulls(data, bkg):<br>    data, bkg = np.asarray(data, float), np.asarray(bkg, float)<br>    return ((data - bkg) / np.sqrt(bkg)).tolist()<br><br>``` |
| base (✗) | The Python function `pulls` is designed to perform pull analysis on two equal-length sequences, where each sequence contains data points with some level of uncertainty due to the nature of the measurements or uncertainties in the system being studied. The function takes two arguments:<br><br>1. `data`: A list or array containing the data points from which we want to extract information.<br>2. `bkg`: An integer representing th … |
| LoRA (✗) | ```python<br>import numpy as np<br><br>def pulls(data, bkg):<br>    data, bkg = np.asarray(data, float), np.asarray(bkg, float)<br>    return np.sqrt(bkg)<br><br>``` |

**code / id / c_sig — LoRA right**

| | |
|---|---|
| prompt | Define `sig` with arguments s (signal) and b (background) that computes the significance s/sqrt(s+b). Signature: `sig(s, b)`. |
| reference | ```python<br>import math<br><br>def sig(s, b):<br>    return s / math.sqrt(s + b)<br><br>``` |
| base (✓) | The signature `sig(s, b)` is defined to compute the significance \( \frac{s}{\sqrt{s + b}} \), where \( s \) is the signal and \( b \) is the background noise level.<br><br>Here's how you can implement this in Python:<br><br>```python<br>import math<br><br>def sig(s, b):<br>    return s / math.sqrt(s + b)<br><br># Example usage:<br>s = 10.5<br>b = 2.3<br>print(sig(s, b))  # Output will be approximately 1.467895167424777<br>```<br><br>In this example, we define the … |
| LoRA (✓) | ```python<br>import math<br><br>def sig(s, b):<br>    return s / math.sqrt(s + b)<br><br>``` |

**stats / ood / mu — LoRA wrong**

| | |
|---|---|
| prompt | Given N_fit = 641 +/- 157 and N_SM = 770, compute mu +/- dmu. |
| reference | mu = N_fit/N_SM and dmu = dN/N_SM.<br>```python<br>import math<br>print((641/770, 157/770))<br>``` |
| base (✗) | To compute the mean (μ) plus or minus the standard deviation of the sample means (N_fit), we need to follow these steps:<br><br>### Step 1: Calculate the Mean (μ)<br>The formula for the mean is:<br>\[ \mu = \frac{\sum_{i=1}^{n} x_i}{n} \]<br><br>Where \( n \) is the number of observations in the sample.<br><br>For your data set:<br>- \( N_fit = 641 \)<br>- \( N_SM = 770 \)<br><br>So,<br>\[ \mu = \frac{641 + 770}{2} = \frac{1411}{2} = 705.5 \]<br><br>### Step 2: … |
| LoRA (✗) | mu = N_fit - N_SM, and dmu = (N_fit - N_SM)/N.<br>```python<br>import math<br>print(641-770+0.25)<br>``` |

**code / ood / c_polyfit — LoRA wrong**

| | |
|---|---|
| prompt | Implement `poly_fit(x, y, order)`: shift x by 125 (use x - 125), fit a polynomial of the given order with numpy and return the coefficients as a list. Signature: `poly_fit(x, y, order)`. |
| reference | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    xc = np.asarray(x, float) - 125<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | To implement the `poly_fit` function in Python using NumPy, you can follow these steps:<br><br>1. Import necessary packages.<br>2. Define the function to perform polynomial fitting.<br>3. Use NumPy's `polyfit` function to find the coefficients of the polynomial.<br><br>Here is how you can do it:<br><br>```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    """<br>    Fit a polynomial of the specified order to the given data points.<br>    <br> … |
| LoRA (✗) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    x, y = np.asarray(x, float), np.asarray(y, float)<br>    return [x_i - 125 for x_i in x]<br><br>``` |

**code / ood / c_polyfit — LoRA right**

| | |
|---|---|
| prompt | Implement `poly_fit(x, y, order)`: shift x by 132.5 (use x - 132.5), fit a polynomial of the given order with numpy and return the coefficients as a list. Signature: `poly_fit(x, y, order)`. |
| reference | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    xc = np.asarray(x, float) - 132.5<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✗) | To implement the `poly_fit` function in Python using NumPy, you can follow these steps:<br><br>1. Import the necessary packages.<br>2. Define the function `poly_fit`.<br>3. Use NumPy to perform the polynomial fitting.<br><br>Here's how you can do it:<br><br>```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    """<br>    Fit a polynomial of the specified order to the data points provided in 'x' and 'y'.<br>    <br>    Parameters:<br>    x (array … |
| LoRA (✓) | ```python<br>import numpy as np<br><br>def poly_fit(x, y, order):<br>    x, y = np.asarray((x, y), float)<br>    coeffs = np.polyfit(x - 132.5, y, order)<br>    return coeffs.tolist()<br><br>``` |

## 6. Caveats
- Single run, one seed, 0.5B model; differences of a few points on n≈8 per family are noise (see CIs).
- Synthetic data are template-generated: ID accuracy partly measures template familiarity.
- Word-count repetition and keyword grading are crude proxies; code is judged only by hidden test cases, not style.
- Loss is computed on answer tokens only; the SFT objective also masks the prompt.
