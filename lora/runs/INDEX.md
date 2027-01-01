# LoRA SFT progress

One row per run (LoRA-tuned model; `base` = untuned model on the same test set). Each run's full report is linked.

![progress](progress.png)

| run | overall | base | ID | OOD | retention base→LoRA | format-agnostic | format ok | train min | id/analysis_facts | id/code | id/physics | id/stats | ood/analysis_facts | ood/code | ood/stats | retain/general |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [v10_14b_s0](v10_14b_s0/REPORT.md) | 87.2% | 62.5% | 95.4% | 48.2% | 95%→98% | 81.4% | 92% | 8 | 100% | 100% | 58% | 100% | 75% | 6% | 62% | 98% |
| [v10_14b_s1](v10_14b_s1/REPORT.md) | 87.2% | 62.5% | 95.4% | 48.2% | 95%→98% | 81.4% | 92% | 8 | 100% | 100% | 58% | 100% | 75% | 6% | 62% | 98% |
| [v12_1p5b_grpo_s0](v12_1p5b_grpo_s0/REPORT.md) | 78.8% | 44.2% | 94.4% | 17.9% | 90%→80% | 71.2% | 91% | 11 | 94% | 89% | 100% | 100% | 50% | 38% | 0% | 80% |
| [v12_1p5b_sft_s0](v12_1p5b_sft_s0/REPORT.md) | 79.5% | 44.2% | 95.8% | 16.1% | 90%→80% | 71.8% | 92% | 2 | 100% | 91% | 100% | 100% | 38% | 38% | 0% | 80% |
| [v13_1p5b_grpo_hard_s0](v13_1p5b_grpo_hard_s0/REPORT.md) | 60.3% | 44.9% | 57.9% | 69.6% | 85%→60% | 58.0% | 90% | 23 | 88% | 52% | 54% | 60% | 62% | 56% | 78% | 60% |
| [v14_1p5b_grpo_klreg_s0](v14_1p5b_grpo_klreg_s0/REPORT.md) | 86.5% | 80.4% | 95.4% | 53.6% | 82%→85% | 76.3% | 92% | 16 | 100% | 90% | 100% | 100% | 25% | 0% | 88% | 85% |
| [v16_1p5b_sft_fw_s0](v16_1p5b_sft_fw_s0/REPORT.md) | 89.7% | 38.5% | 92.0% | 83.9% | 85%→80% | 85.8% | 96% | 3 | 94% | 95% | 58% | 89% | 38% | 100% | 88% | 80% |
| [v17_14b_sft_fw_s0](v17_14b_sft_fw_s0/REPORT.md) | 92.6% | 65.7% | 92.3% | 91.1% | 98%→98% | 88.7% | 96% | 13 | 94% | 84% | 67% | 100% | 62% | 100% | 94% | 98% |
| [v18_14b_grpo_fw_s0](v18_14b_grpo_fw_s0/REPORT.md) | 94.1% | 92.9% | 94.2% | 91.1% | 98%→98% | 90.2% | 96% | 31 | 94% | 91% | 67% | 100% | 62% | 100% | 94% | 98% |
| [v19_14b_sft_fw_e3_s0](v19_14b_sft_fw_e3_s0/REPORT.md) | 94.6% | 65.7% | 94.2% | 94.6% | 98%→98% | 90.7% | 96% | 19 | 88% | 92% | 67% | 100% | 62% | 100% | 100% | 98% |
| [v1_baseline](v1_baseline/REPORT.md) | 36.4% | 6.2% | 44.1% | 8.3% | – | 33.8% | 100% | 13 | 75% | 56% | 24% | 33% | nan% | 0% | 12% | nan% |
| [v20_14b_sft_fw2_s0](v20_14b_sft_fw2_s0/REPORT.md) | 95.6% | 65.7% | 95.8% | 92.9% | 98%→98% | 91.7% | 96% | 13 | 100% | 95% | 67% | 100% | 50% | 100% | 100% | 98% |
| [v21_14b_sft_h4l_s0](v21_14b_sft_h4l_s0/REPORT.md) | 92.6% | 60.5% | 91.8% | 96.4% | 98%→95% | 89.1% | 96% | 15 | 100% | 86% | 67% | 100% | 75% | 100% | 100% | 95% |
| [v22_14b_sft_stable_s0](v22_14b_sft_stable_s0/REPORT.md) | 94.8% | 57.8% | 94.6% | 96.4% | 98%→95% | 91.4% | 97% | 16 | 94% | 92% | 67% | 100% | 75% | 100% | 100% | 95% |
| [v23_14b_continual_s0](v23_14b_continual_s0/REPORT.md) | 96.8% | 92.7% | 96.5% | 96.4% | 98%→100% | 93.3% | 97% | 16 | 100% | 95% | 67% | 100% | 75% | 100% | 100% | 100% |
| [v24_14b_trust_s0](v24_14b_trust_s0/REPORT.md) | 96.3% | 96.1% | 96.5% | 94.6% | 98%→98% | 92.9% | 97% | 18 | 100% | 95% | 67% | 100% | 62% | 100% | 100% | 98% |
| [v25_14b_trust_s0](v25_14b_trust_s0/REPORT.md) | 94.8% | 96.1% | 95.1% | 92.9% | 98%→95% | 91.4% | 97% | 20 | 100% | 90% | 67% | 100% | 50% | 100% | 100% | 95% |
| [v26_14b_trust_s0](v26_14b_trust_s0/REPORT.md) | 95.7% | 96.1% | 95.4% | 96.4% | 98%→98% | 92.2% | 97% | 22 | 100% | 92% | 62% | 100% | 75% | 100% | 100% | 98% |
| [v27_14b_trust_s0](v27_14b_trust_s0/REPORT.md) | 97.2% | 96.1% | 97.8% | 94.6% | 98%→95% | 93.8% | 97% | 22 | 100% | 100% | 67% | 100% | 62% | 100% | 100% | 95% |
| [v28_14b_unified_s0](v28_14b_unified_s0/REPORT.md) | 97.2% | 96.1% | 97.6% | 94.6% | 98%→98% | 93.8% | 97% | 22 | 100% | 100% | 62% | 100% | 62% | 100% | 100% | 98% |
| [v29_14b_unified_s0](v29_14b_unified_s0/REPORT.md) | 95.4% | 96.7% | 96.7% | 94.6% | 98%→82% | 92.3% | 97% | 24 | 100% | 95% | 62% | 100% | 62% | 100% | 100% | 82% |
| [v2_code_arith](v2_code_arith/REPORT.md) | 34.5% | 10.2% | 43.3% | 2.1% | – | 31.4% | 96% | 8 | 8% | 46% | 36% | 49% | nan% | 6% | 0% | nan% |
| [v30_14b_unified_s0](v30_14b_unified_s0/REPORT.md) | 96.4% | 97.2% | 96.5% | 94.6% | 98%→98% | 93.8% | 97% | 34 | 100% | 97% | 67% | 91% | 62% | 100% | 100% | 98% |
| [v31_14b_broad_s0](v31_14b_broad_s0/REPORT.md) | 96.8% | 97.6% | 96.9% | 94.6% | 98%→98% | 94.5% | 98% | 21 | 100% | 89% | 67% | 100% | 62% | 100% | 100% | 98% |
| [v32_14b_suite_s0](v32_14b_suite_s0/REPORT.md) | 97.5% | 98.0% | 98.3% | 96.4% | 98%→85% | 95.6% | 98% | 25 | 100% | 95% | 67% | 100% | 75% | 100% | 100% | 85% |
| [v3_1.5B](v3_1.5B/REPORT.md) | 51.8% | 15.0% | 58.4% | 27.1% | – | 49.6% | 100% | 26 | 58% | 60% | 23% | 68% | nan% | 44% | 19% | nan% |
| [v4_1.5B_2ep_sys](v4_1.5B_2ep_sys/REPORT.md) | 65.1% | 32.6% | 69.5% | 20.8% | 88%→95% | 62.8% | 100% | 22 | 0% | 72% | 18% | 91% | nan% | 31% | 16% | 95% |
| [v5_1.5B_rag](v5_1.5B_rag/REPORT.md) | 69.7% | 41.0% | 75.7% | 30.4% | 90%→92% | 67.1% | 98% | 70 | 94% | 76% | 27% | 85% | 75% | 50% | 9% | 92% |
| [v5b_rag_thr0.2_evalonly](v5b_rag_thr0.2_evalonly/REPORT.md) | 69.0% | 42.3% | 74.8% | 30.4% | 98%→92% | 66.5% | 98% | 70 | 94% | 76% | 32% | 81% | 75% | 50% | 9% | 92% |
| [v6_1.5B_rag_phr](v6_1.5B_rag_phr/REPORT.md) | 76.8% | 41.0% | 86.9% | 33.9% | 90%→82% | 74.2% | 99% | 48 | 94% | 86% | 45% | 98% | 50% | 50% | 22% | 82% |
| [v6c_units_kb_evalonly](v6c_units_kb_evalonly/REPORT.md) | 76.8% | 34.8% | 86.4% | 35.7% | 90%→82% | 74.2% | 100% | 48 | 94% | 86% | 45% | 96% | 50% | 50% | 25% | 82% |
| [v6d_methods_kb_evalonly](v6d_methods_kb_evalonly/REPORT.md) | 74.2% | 41.0% | 81.8% | 39.3% | 85%→82% | 73.9% | 96% | 48 | 94% | 79% | 45% | 92% | 38% | 38% | 41% | 82% |
| [v6s1_1.5B_rag_phr_seed1](v6s1_1.5B_rag_phr_seed1/REPORT.md) | 73.5% | 41.0% | 83.2% | 28.6% | 90%→85% | 70.6% | 100% | 76 | 94% | 78% | 45% | 98% | 75% | 31% | 16% | 85% |
| [v7_1.5B_mix_seed0](v7_1.5B_mix_seed0/REPORT.md) | 74.8% | 41.0% | 82.7% | 39.3% | 90%→82% | 71.9% | 100% | 61 | 88% | 83% | 50% | 90% | 62% | 50% | 28% | 82% |
| [v7_1.5B_mix_seed1](v7_1.5B_mix_seed1/REPORT.md) | 73.9% | 41.0% | 83.2% | 33.9% | 90%→80% | 71.9% | 100% | 49 | 94% | 86% | 45% | 88% | 75% | 50% | 16% | 80% |
| [v8_1.5B_format_kb](v8_1.5B_format_kb/REPORT.md) | 76.9% | 40.4% | 89.4% | 21.4% | 82%→88% | 69.9% | 92% | 51 | 94% | 86% | 67% | 99% | 38% | 31% | 12% | 88% |
| [v9_1.5B_fix](v9_1.5B_fix/REPORT.md) | 81.4% | 42.3% | 93.5% | 30.4% | 82%→88% | 73.1% | 95% | 50 | 94% | 88% | 96% | 100% | 38% | 12% | 38% | 88% |

## What changed in each run

- **v10_14b_s0** — Qwen2.5-14B NeMo AutoModel LoRA (seed 0)  
  settings: `model=Qwen/Qwen2.5-14B-Instruct`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=4`, `grad_accum=1`
- **v10_14b_s1** — Qwen2.5-14B NeMo AutoModel LoRA (seed 1)  
  settings: `model=Qwen/Qwen2.5-14B-Instruct`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=1`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=4`, `grad_accum=1`
- **v12_1p5b_grpo_s0** — 1.5B GRPO (RLVR) on SFT model (PoC) (seed 0)  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `backend=grpo-trl`, `epochs=1`, `lr=0.0002`, `lora_r=16`, `sft_adapter=/global/cfs/cdirs/atlas/dwkim/projects/Higgs-to-gamgam/lora/runs/v12_1p5b_sft_s0/adapter`, `g=8`, `beta=0.0`, `max_steps=150`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`
- **v12_1p5b_sft_s0** — 1.5B NeMo SFT (GRPO PoC baseline) (seed 0)  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=8`, `grad_accum=1`
- **v13_1p5b_grpo_hard_s0** — 1.5B GRPO on hard families (design B) (seed 0)  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `backend=grpo-trl`, `epochs=1`, `lr=0.0002`, `lora_r=16`, `sft_adapter=/pscratch/sd/d/dwkim89/hyy_runs/v12_1p5b_sft_s0/ckpt/epoch_1_step_321/model`, `g=8`, `beta=0.0`, `max_steps=150`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`
- **v14_1p5b_grpo_klreg_s0** — 1.5B GRPO + KL leash (beta0.04) + replay 0.3 (seed 0)  
  settings: `model=/pscratch/sd/d/dwkim89/hyy_runs/v14_1p5b_grpo_klreg_s0/sft_merged`, `backend=grpo-trl`, `epochs=1`, `lr=0.0002`, `lora_r=16`, `sft_adapter=/pscratch/sd/d/dwkim89/hyy_runs/v12_1p5b_sft_s0/ckpt/epoch_1_step_321/model`, `g=8`, `beta=0.04`, `max_steps=150`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=True`, `v8_format=True`, `v9_format=True`, `eval_base_is_sft=True`
- **v16_1p5b_sft_fw_s0** — 1.5B SFT + framework families (cycle 1) (seed 0)  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=8`, `grad_accum=1`
- **v17_14b_sft_fw_s0** — 14B SFT + framework families (cycle 1 @14B) (seed 0)  
  settings: `model=Qwen/Qwen2.5-14B-Instruct`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=4`, `grad_accum=1`
- **v18_14b_grpo_fw_s0** — 14B GRPO+KL on framework families from v17 (fix aw_mask) (seed 0)  
  settings: `model=/pscratch/sd/d/dwkim89/hyy_runs/v18_14b_grpo_fw_s0/sft_merged`, `backend=grpo-trl`, `epochs=1`, `lr=0.0002`, `lora_r=16`, `sft_adapter=/global/cfs/cdirs/atlas/dwkim/projects/Higgs-to-gamgam/lora/runs/v17_14b_sft_fw_s0/adapter`, `g=8`, `beta=0.04`, `max_steps=120`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `eval_base_is_sft=True`
- **v19_14b_sft_fw_e3_s0** — 14B SFT+framework, 3 epochs (converge aw_mask fill_none) (seed 0)  
  settings: `model=Qwen/Qwen2.5-14B-Instruct`, `backend=nemo-automodel`, `epochs=3`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=4`, `grad_accum=1`
- **v1_baseline** — Baseline. Numeric answers as text (model does arithmetic). 2 train phrasings/family, no augmentation. Some held-out code phrasings omit the signature.  
  settings: `model=Qwen/Qwen2.5-0.5B-Instruct`, `epochs=4`, `lora_r=16`, `lr=0.0002`
- **v20_14b_sft_fw2_s0** — 14B SFT+framework, fixed aw_mask reference (seed 0)  
  settings: `model=Qwen/Qwen2.5-14B-Instruct`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=4`, `grad_accum=1`
- **v21_14b_sft_h4l_s0** — 14B SFT + framework + H4L families (seed 0)  
  settings: `model=Qwen/Qwen2.5-14B-Instruct`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=4`, `grad_accum=1`
- **v22_14b_sft_stable_s0** — 14B SFT + framework + H4L + aw_mask boost (seed 0)  
  settings: `model=Qwen/Qwen2.5-14B-Instruct`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=4`, `grad_accum=1`
- **v23_14b_continual_s0** — 14B SFT from v20_merged + framework + H4L (continual, keep aw_mask add H4l) (seed 0)  
  settings: `model=/pscratch/sd/d/dwkim89/hyy_runs/v20_merged`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=4`, `grad_accum=1`
- **v24_14b_trust_s0** — 14B continual SFT from v23_merged + TRUST abstention (keep all caps, add honest-abstain) (seed 0)  
  settings: `model=/pscratch/sd/d/dwkim89/hyy_runs/v23_merged`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=8`, `grad_accum=1`
- **v25_14b_trust_s0** — 14B continual SFT from v23_merged + TRUST (4x boost on 2 hard abstain families) (seed 0)  
  settings: `model=/pscratch/sd/d/dwkim89/hyy_runs/v23_merged`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=8`, `grad_accum=1`
- **v26_14b_trust_s0** — 14B continual SFT from v23_merged + TRUST (balanced abstain boost 4x/3x) (seed 0)  
  settings: `model=/pscratch/sd/d/dwkim89/hyy_runs/v23_merged`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=8`, `grad_accum=1`
- **v27_14b_trust_s0** — 14B continual SFT + TRUST (balanced boost + hist_contradictory CoT) (seed 0)  
  settings: `model=/pscratch/sd/d/dwkim89/hyy_runs/v23_merged`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=8`, `grad_accum=1`
- **v28_14b_unified_s0** — 14B continual from v23_merged: framework+H4l+trust+pyROOT (full unified) (seed 0)  
  settings: `model=/pscratch/sd/d/dwkim89/hyy_runs/v23_merged`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=8`, `grad_accum=1`
- **v29_14b_unified_s0** — 14B continual from v23_merged: framework+H4l+trust+pyROOT (ROOT flag fixed) (seed 0)  
  settings: `model=/pscratch/sd/d/dwkim89/hyy_runs/v23_merged`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=8`, `grad_accum=1`
- **v2_code_arith** — Numeric answers = formula + python print (executed); every code prompt states the signature; train prompts get 6 wrapper phrasings; 2 epochs (v1: 4).  
  settings: `model=Qwen/Qwen2.5-0.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`
- **v30_14b_unified_s0** — 14B continual: framework+H4l+trust+pyROOT+realdata-IO (batch2 for long completions) (seed 0)  
  settings: `model=/pscratch/sd/d/dwkim89/hyy_runs/v23_merged`, `backend=nemo-automodel`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=2`, `grad_accum=2`
- **v31_14b_broad_s0** — 14B continual: +lepton/jet/MET breadth atop full recipe (1 epoch for backfill) (seed 0)  
  settings: `model=/pscratch/sd/d/dwkim89/hyy_runs/v23_merged`, `backend=nemo-automodel`, `epochs=1`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=2`, `grad_accum=2`
- **v32_14b_suite_s0** — 14B continual from v23_merged: full ATLAS Open Data analysis suite atop everything (1h backfill) (seed 0)  
  settings: `model=/pscratch/sd/d/dwkim89/hyy_runs/v23_merged`, `backend=nemo-automodel`, `epochs=1`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`, `batch=2`, `grad_accum=2`
- **v3_1.5B** — v2 settings (executed arithmetic, code signatures, augmented phrasings) on Qwen2.5-1.5B-Instruct, 3 epochs (v2: 0.5B, 2 epochs).  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=3`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`
- **v4_1.5B_2ep_sys** — 1.5B, 2 epochs (v3: 3); shared system prompt asking for Python on numeric answers (train, test and base); new training families for unit conversion and basic awkward ops; new retention set (general Python + knowledge, never trained) to measure catastrophic forgetting.  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`
- **v5_1.5B_rag** — v4 + RAG: every prompt gets top-2 TF-IDF chunks from lora/kb.md (lumi, cross-sections, sum of weights, selection, fit); 12 new lumi/xsec facts; every 3rd fact held out of training (facts_new, OOD) to test reading context vs memory; fact rows now carry the system prompt.  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`
- **v5b_rag_thr0.2_evalonly** — Eval-only: the v5 adapter (trained with notes on every prompt), tested with notes attached only when the best chunk scores >= 0.2 (test-time threshold). Isolates the distractor-context effect; train data unchanged.  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `rag_min_score=0.2`
- **v6_1.5B_rag_phr** — v5 + 5 training phrasings (was 2) for the 13 calculation families (stats/physics/units); extra phrasings avoid the held-out test template's distinctive wording. Test sets byte-identical to v5.  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`
- **v6c_units_kb_evalonly** — Eval-only: v6 seed-0 adapter; kb.md gains a 'Units and expected yields' chunk (1 pb = 1000 fb, N = sigma[pb]*1000*L*eff). Tests the fix for the unstable expected family without retraining.  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `eval_only_from=v6_1.5B_rag_phr`, `rag_min_score=0.0`
- **v6d_methods_kb_evalonly** — Eval-only: v6 seed-0 adapter; kb.md gains units + 6 statistics-methods chunks (significance, signal strength, ndf, fit quality, p-values/labels/FWHM, awkward arrays). Note: these chunks cover the formulas of the OOD families, so OOD now measures applying retrieved methods.  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `eval_only_from=v6_1.5B_rag_phr`, `rag_min_score=0.0`
- **v6s1_1.5B_rag_phr_seed1** — v6 repeated with training seed 1 (LoRA init + shuffle); data and tests identical. Measures run-to-run variance.  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=1`
- **v7_1.5B_mix_seed0** — v6 + 56 train-only general-task replay rows (6 simple Python functions + 8 general-knowledge questions, distinct from the retention set, no string reversal); training seed 0. Tests identical to v6.  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=True`
- **v7_1.5B_mix_seed1** — v6 + 56 train-only general-task replay rows (6 simple Python functions + 8 general-knowledge questions, distinct from the retention set, no string reversal); training seed 1. Tests identical to v6.  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=1`, `general_mix=True`
- **v8_1.5B_format_kb** — v6 + full KB (units + methods chunks) + V8 format: verdict families answer with code, mgg names variables, extra train phrasings for ID code families, c_weight test wording now names the dict keys (test fix). Seed 0.  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`
- **v9_1.5B_fix** — v8 + V9: mgg code computes m2 then sqrt; 2 more c_crack train phrasings ('between ... exclusive'); KB pull note made neutral (sqrt as specified by the task). 1.5B, seed 0.  
  settings: `model=Qwen/Qwen2.5-1.5B-Instruct`, `epochs=2`, `lr=0.0002`, `lora_r=16`, `numeric_as_code=True`, `code_signature=True`, `augment=True`, `system_prompt=True`, `extra_families=True`, `retain_set=True`, `rag=True`, `more_phrases=True`, `seed=0`, `general_mix=False`, `v8_format=True`, `v9_format=True`
