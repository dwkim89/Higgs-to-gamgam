# Tier-1 capability boundary map

Model: `Qwen/Qwen2.5-1.5B-Instruct` + adapter `/global/cfs/cdirs/atlas/dwkim/projects/Higgs-to-gamgam/lora/runs/v16_1p5b_sft_fw_s0/adapter`

**Overall** base 22% · SFTfw 100%

## By capability (framework)
| capability | base | SFTfw | n |
|---|---|---|---|
| awkward | 0% | 100% | 18 |
| fitting | 33% | 100% | 12 |
| hist | 67% | 100% | 18 |
| kinematics | 0% | 100% | 6 |
| pyhf | 0% | 100% | 6 |
| vector | 0% | 100% | 12 |

## By difficulty
| difficulty | base | SFTfw | n |
|---|---|---|---|
| easy | 25% | 100% | 24 |
| medium | 33% | 100% | 30 |
| hard | 0% | 100% | 18 |

## By seen vs unseen (was the model trained on something similar?)
| seen | base | SFTfw | n |
|---|---|---|---|
| True | 20% | 100% | 30 |
| False | 24% | 100% | 42 |

## Per family
| family | base | SFTfw | n |
|---|---|---|---|
| aw_count_above | 0% | 100% | 6 |
| aw_deltar | 0% | 100% | 6 |
| aw_mask | 0% | 100% | 6 |
| bin_centers | 0% | 100% | 6 |
| fit_gauss | 0% | 100% | 6 |
| fit_line | 67% | 100% | 6 |
| hist_counts | 100% | 100% | 6 |
| kin_deltar | 0% | 100% | 6 |
| poisson_err | 100% | 100% | 6 |
| pyhf_model | 0% | 100% | 6 |
| vec_mass2 | 0% | 100% | 6 |
| vec_mass4 | 0% | 100% | 6 |

## Example failures (SFTfw, weakest families)
