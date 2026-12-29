# H→γγ LoRA SFT — run `v15_14b_grpo_klreg_s0`

> 14B GRPO + KL leash (beta0.04) + replay 0.3, design B (seed 0)

Settings: `model=/pscratch/sd/d/dwkim89/hyy_runs/v15_14b_grpo_klreg_s0/sft_merged`, `backend=grpo-trl`, `epochs=1`, `lr=0.0002`, `lora_r=16`, `sft_adapter=/pscratch/sd/d/dwkim89/hyy_runs/v10_14b_s0/ckpt/epoch_1_step_641/model`, `g=8`, `beta=0.04`, `max_steps=150`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=True`, `v8_format=True`, `v9_format=True`, `eval_base_is_sft=True`

Model `Qwen/Qwen2.5-14B-Instruct` · LoRA r=16 on all linear layers · 68.8M trainable of 14839M params · 1 epochs · 390 train examples · 2073s on grpo-trl.

**Headline:** overall accuracy base **89.4%** → LoRA **93.9%** (n=312). ID 96.3% → 94.0%; OOD 57.1% → 89.3%.

**Forgetting check:** on general tasks never trained on (plain Python, general knowledge), base **98%** → LoRA **100%** (n=40). A drop here means the adapter has degraded abilities outside the fine-tuning domain (catastrophic forgetting). The `retain/general` curve in the training plot tracks it per epoch.

## 1. Data and leakage control

| split | stats | physics | analysis_facts | code | general |
|---|---|---|---|---|---|
| train | 700 | 150 | 32 | 700 | 56 |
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
| … OOD | 0.04 / 0.25 |
| max prompt similarity, numbers masked ID | 0.07 / 0.77 |
| … OOD | 0.07 / 0.25 |

Reading: ID tests share *problem structure* with train (high masked similarity is expected — that is what ID means) but not parameters, phrasing or answers. `analysis_facts` ID tests are only re-phrasings of facts seen in training, so that category measures recall, not generalisation. OOD is the fair test of transfer.

![leak](plots/leakage.png)

## 2. Training dynamics
![train](plots/training.png)

## 3. Accuracy
![cat](plots/acc_category.png)

| category | split | n | base | LoRA | Δ |
|---|---|---|---|---|---|
| stats | id | 80 | 100% [95%,100%] | 100% [95%,100%] | +0% |
| physics | id | 24 | 67% [47%,82%] | 67% [47%,82%] | +0% |
| analysis_facts | id | 16 | 100% [81%,100%] | 100% [81%,100%] | +0% |
| code | id | 96 | 100% [96%,100%] | 95% [88%,98%] | -5% |
| stats | ood | 32 | 56% [39%,72%] | 88% [72%,95%] | +31% |
| analysis_facts | ood | 8 | 75% [41%,93%] | 75% [41%,93%] | +0% |
| code | ood | 16 | 50% [28%,72%] | 100% [81%,100%] | +50% |
| general | retain | 40 | 98% [87%,100%] | 100% [91%,100%] | +3% |

**Format-agnostic accuracy** (correct number/label anywhere in the output, not only after `Final answer:`) — separates 'knows the answer' from 'follows the format':

| category | split | base | LoRA |
|---|---|---|---|
| stats | id | 90% | 90% |
| physics | id | 33% | 33% |
| analysis_facts | id | 100% | 100% |
| code | id | 100% | 95% |
| stats | ood | 44% | 62% |
| analysis_facts | ood | 75% | 75% |
| code | ood | 50% | 100% |
| general | retain | 98% | 100% |

**By difficulty**

| difficulty | split | n | base | LoRA |
|---|---|---|---|---|
| easy | id | 128 | 94% | 90% |
| easy | ood | 8 | 75% | 75% |
| easy | retain | 32 | 97% | 100% |
| medium | id | 88 | 100% | 100% |
| medium | ood | 24 | 42% | 83% |
| medium | retain | 8 | 100% | 100% |
| hard | ood | 24 | 67% | 100% |

**By problem family**

![fam](plots/acc_family.png)

## 4. Behaviour beyond accuracy
![beh](plots/behaviour.png)

| model | format compliance | repetition | length / reference | mean words |
|---|---|---|---|---|
| base | 92% | 0.000 | 1.16 | 18 |
| lora | 92% | 0.000 | 1.14 | 18 |

Format compliance = ends with `Final answer:` (numeric/label tasks) or contains a code block (code tasks). Repetition = share of repeated word 4-grams (degeneration).

## 5. Examples (intermediate reasoning and final answers)

**stats / id / units — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Units and expected yields] 1 pb = 1000 fb, 1 GeV = 1000 MeV, 1 TeV = 1000 GeV. Expected events N = sigma * L * efficiency; with sigma in pb and L in fb^-1 this is N = sigma[pb] * 1000 * L[fb^-1] * efficiency. Yields scale linearly with luminosity.<br>[Integrated luminosity] The integrated luminosity is 3.2 fb^-1 for 2015 and 33.0 fb^-1 for 2016, 36.2 fb^-1 in total. The open-data pa … |
| reference | 1 pb = 1000 fb.<br>```python<br>import math<br>print(37735.13*1000)<br>``` |
| base (✓) | 1 pb = 1000 fb.<br>```python<br>import math<br>print(37735.13*1000)<br>``` |
| LoRA (✓) | 1 pb = 1000 fb.<br>```python<br>import math<br>print(37735.13*1000)<br>``` |

**physics / id / ptm_cut — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Fit result] 309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.<br><br>Question: Event wit … |
| reference | Both pT/m ratios must exceed their cuts (0.35 leading, 0.25 subleading).<br>```python<br>pt1, pt2, m = 38.0, 26.5, 147<br>print('passes' if pt1/m > 0.35 and pt2/m > 0.25 else 'fails')<br>``` |
| base (✗) | Both pT/m ratios must exceed their cuts (0.35 leading, 0.25 subleading).<br>```python<br>pt1, pt2, m = 38.0, 26.5, 147<br>print('pass' if pt1/m > 0.35 and pt2/m > 0.25 else 'fail')<br>``` |
| LoRA (✗) | Both pT/m ratios must exceed their cuts (0.35 leading, 0.25 subleading).<br>```python<br>pt1, pt2, m = 38.0, 26.5, 147<br>print('pass' if pt1/m > 0.35 and pt2/m > 0.25 else 'fail')<br>``` |

**physics / id / crack — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Isolation choice] A topoetcone40 < 0.022 pT cut removed about 54% of the signal and was dropped; tight ID plus isLooseIso reproduces the open-data paper at 10 fb^-1 (85.6k data events, 39 … |
| reference | The crack is 1.37 < \|eta\| < 1.52.<br>```python<br>eta = 1.2<br>print('in the crack' if 1.37 < abs(eta) < 1.52 else 'outside the crack')<br>``` |
| base (✓) | The crack is 1.37 < \|eta\| < 1.52.<br>```python<br>eta = 1.2<br>print('in the crack' if 1.37 < abs(eta) < 1.52 else 'outside the crack')<br>``` |
| LoRA (✓) | The crack is 1.37 < \|eta\| < 1.52.<br>```python<br>eta = 1.2<br>print('in the crack' if 1.37 < abs(eta) < 1.52 else 'outside the crack')<br>``` |

**analysis_facts / id / facts — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[MC sum of weights] sum_of_weights is 5,660,115 for ggH (343981), 299,915.7 for VBF (346214) and 3,083,771 for the diphoton background (364352).<br>[MC event weight] weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000.<br><br>Question: Please explain briefly. What is the sum of weights of  … |
| reference | 5,660,115. |
| base (✓) | 5,660,115. |
| LoRA (✓) | 5,660,115. |

**code / id / c_pull — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[p-values and significance labels] One-sided p-value p = 0.5 * erfc(Z/sqrt(2)). Below 3 sigma is inconclusive, 3-5 sigma is evidence, 5 sigma or more is an observation. The pull of a bin is (data - expected)/uncertainty, with the uncertainty as specified in the task (e.g. sqrt(bkg) or sqrt(data)). A Gaussian FWHM is 2 sqrt(2 ln 2) sigma = 2.3548 sigma.<br>[Fit model] The background i … |
| reference | ```python<br>import numpy as np<br><br>def pulls(data, bkg):<br>    data, bkg = np.asarray(data, float), np.asarray(bkg, float)<br>    return ((data - bkg) / np.sqrt(bkg)).tolist()<br><br>``` |
| base (✓) | ```python<br>import numpy as np<br><br>def pulls(data, bkg):<br>    data, bkg = np.asarray(data, float), np.asarray(bkg, float)<br>    return ((data - bkg) / np.sqrt(bkg)).tolist()<br><br>``` |
| LoRA (✗) | ```python<br>import numpy as np<br><br>def pulls(data, bkg):<br>    data, bkg = np.asarray(data, float), np.asarray(bkg, float)<br>    return ((data - data.mean()) / np.sqrt(bkg)).tolist()<br><br>``` |

**code / id / c_awk_above — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Photon selection] Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < \|eta\| < 1.52, and 105 < m_yy < 160 GeV.<br>[Isolation choice] A topoetcone40 < 0.022 pT cut removed about 54% of the signal and was dropped; tight ID plus isLooseIso reproduces the open-data paper at 10 fb^-1 (85.6k data events, 39 … |
| reference | ```python<br>import awkward as ak<br><br>def n_above(photon_pt):<br>    return ak.sum(photon_pt > 50, axis=1)<br><br>``` |
| base (✓) | ```python<br>import awkward as ak<br><br>def n_above(photon_pt):<br>    return ak.sum(photon_pt > 50, axis=1)<br><br>``` |
| LoRA (✓) | ```python<br>import awkward as ak<br><br>def n_above(photon_pt):<br>    return ak.sum(photon_pt > 50, axis=1)<br><br>``` |

**stats / ood / ndf — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Degrees of freedom] ndf = number of bins - number of free fit parameters. A polynomial of order n has n+1 parameters; a Gaussian has amplitude, mean and width, and a parameter that is fixed (e.g. the mean at 125 GeV) does not count.<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 10 … |
| reference | Free parameters: (order+1) for the polynomial + 2 for the Gaussian; ndf = bins - free parameters.<br>```python<br>import math<br>print(48-(5+1)-2)<br>``` |
| base (✓) | ndf = (number of bins - number of free fit parameters). A polynomial of order n has n+1 parameters; a Gaussian has amplitude, mean and width, with the mean fixed.<br>```python<br>import math<br>print(48-(5+1+2))<br>``` |
| LoRA (✗) | ndf = (number of bins - number of free fit parameters). A polynomial of order n has n+1 parameters; a Gaussian has amplitude, mean and width, and a parameter that is fixed (e.g. the mean at 125 GeV) does not count.<br>```python<br>import math<br>print(48-(5+1+3))<br>``` |

**stats / ood / mu — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Signal strength] The signal strength is mu = N_fit / N_SM (fitted signal yield over the Standard Model expectation); its uncertainty is dmu = dN_fit / N_SM. mu = 1 means the SM rate.<br>[Degrees of freedom] ndf = number of bins - number of free fit parameters. A polynomial of order n has n+1 parameters; a Gaussian has amplitude, mean and width, and a parameter that is fixed (e.g. th … |
| reference | mu = N_fit/N_SM and dmu = dN/N_SM.<br>```python<br>import math<br>print((429/450, 86/450))<br>``` |
| base (✓) | mu = N_fit / N_SM; dmu = sqrt(dN_fit^2 + (N_fit/N_SM^2)*dN_SM^2)/N_SM.<br>```python<br>import math<br>print((429/450, math.sqrt(86**2 + (429/450**2)*86**2)/450))<br>``` |
| LoRA (✓) | mu = N_fit / N_SM; dmu = dN_fit / N_SM.<br>```python<br>import math<br>print((429/450, 86/450))<br>``` |

**analysis_facts / ood / facts_new — LoRA wrong**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Background normalisation] The diphoton MC has no gamma+jet or jet-jet fakes, so it is scaled to the data sidebands (m_yy outside 120-130 GeV). The MC is 0.80 of data there, so about 20% of the selected events are fakes. The signal MC is not rescaled.<br>[MC sum of weights] sum_of_weights is 5,660,115 for ggH (343981), 299,915.7 for VBF (346214) and 3,083,771 for the diphoton backgro … |
| reference | weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000. |
| base (✗) | Each event is given a weight, typically the inverse of the number of times it was generated in the simulation. |
| LoRA (✗) | Each event in the MC is assigned a weight, typically the inverse of the number of times it was generated. The sum of these weights is 5,660,115 for ggH, 299,915.7 for VBF and 3,083,771 for the diphoton background. |

**analysis_facts / ood / facts_new — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Trigger] trigP is not required. It passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and the --trigger flag requires it.<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.<br><br>Question: Please  … |
| reference | No. trigP passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and --trigger requires it. |
| base (✓) | No, trigP is not required. It passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and the --trigger flag requires it. |
| LoRA (✓) | No, trigP is not required. It passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and the --trigger flag requires it. |

**code / ood / c_polyfit — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Awkward arrays] For jagged photon arrays: ak.num(x) gives the multiplicity per event; x[:, 0] fails on events with no entries, so use ak.pad_none(x, 2) and ak.fill_none(mask, False) for safe indexing; ak.sum/ak.max(x, axis=1) reduce per event; boolean masks like (ak.num(x) == 2) select events.<br>[Fit model] The background is a third-order polynomial and the signal a Gaussian with i … |
| reference | ```python<br>import numpy as np<br><br>def fit_poly_bkg(x, y, order):<br>    xc = np.asarray(x, float) - 120<br>    return np.polyfit(xc, np.asarray(y, float), order).tolist()<br><br>``` |
| base (✓) | ```python<br>import numpy as np<br><br>def fit_poly_bkg(x, y, order):<br>    x, y = np.asarray(x, float), np.asarray(y, float)<br>    return list(np.polyfit(x - 120, y, order))<br><br>``` |
| LoRA (✓) | ```python<br>import numpy as np<br><br>def fit_poly_bkg(x, y, order):<br>    x, y = np.asarray(x, float), np.asarray(y, float)<br>    return np.polyfit(x - 120, y, order).tolist()<br><br>``` |

**general / retain / g_knowledge — LoRA right**

| | |
|---|---|
| prompt | Reference notes (may be irrelevant):<br>[Significance formulas] Simple significance Z = s/sqrt(b); with signal uncertainty Z = s/sqrt(s+b). The profile-likelihood (Asimov) significance, valid also when s is not small compared with b, is Z = sqrt(2((s+b) ln(1+s/b) - s)).<br>[Dataset and release] The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2  … |
| reference | H2O |
| base (✓) | H2O. |
| LoRA (✓) | H2O. |

## 6. Caveats
- Single run, one seed, 0.5B model; differences of a few points on n≈8 per family are noise (see CIs).
- Synthetic data are template-generated: ID accuracy partly measures template familiarity.
- Word-count repetition and keyword grading are crude proxies; code is judged only by hidden test cases, not style.
- Loss is computed on answer tokens only; the SFT objective also masks the prompt.
