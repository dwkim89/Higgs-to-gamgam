# Tier-1 capability boundary map

Model: `Qwen/Qwen2.5-14B-Instruct` + adapter `/global/cfs/cdirs/atlas/dwkim/projects/Higgs-to-gamgam/lora/runs/v20_14b_sft_fw2_s0/adapter`

**Overall** base 50% · SFTv20 100%

## By capability (framework)
| capability | base | SFTv20 | n |
|---|---|---|---|
| awkward | 33% | 100% | 18 |
| fitting | 58% | 100% | 12 |
| hist | 94% | 100% | 18 |
| kinematics | 100% | 100% | 6 |
| pyhf | 0% | 100% | 6 |
| vector | 0% | 100% | 12 |

## By difficulty
| difficulty | base | SFTv20 | n |
|---|---|---|---|
| easy | 100% | 100% | 24 |
| medium | 20% | 100% | 30 |
| hard | 33% | 100% | 18 |

## By seen vs unseen (was the model trained on something similar?)
| seen | base | SFTv20 | n |
|---|---|---|---|
| True | 57% | 100% | 30 |
| False | 45% | 100% | 42 |

## Per family
| family | base | SFTv20 | n |
|---|---|---|---|
| aw_count_above | 100% | 100% | 6 |
| aw_deltar | 0% | 100% | 6 |
| aw_mask | 0% | 100% | 6 |
| bin_centers | 100% | 100% | 6 |
| fit_gauss | 100% | 100% | 6 |
| fit_line | 17% | 100% | 6 |
| hist_counts | 83% | 100% | 6 |
| kin_deltar | 100% | 100% | 6 |
| poisson_err | 100% | 100% | 6 |
| pyhf_model | 0% | 100% | 6 |
| vec_mass2 | 0% | 100% | 6 |
| vec_mass4 | 0% | 100% | 6 |

## Example failures (SFTv20, weakest families)
