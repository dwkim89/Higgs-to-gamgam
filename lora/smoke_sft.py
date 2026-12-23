"""LoRA SFT smoke test: tiny model + toy data on MPS/CPU. Confirms torch/peft/trl work before the real run."""
import torch
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
rows = [{"messages": [{"role": "user", "content": "What is the Higgs diphoton peak mass?"},
                      {"role": "assistant", "content": "About 125 GeV."}]}] * 16
cfg = SFTConfig(output_dir="lora/outputs/smoke", max_steps=3, per_device_train_batch_size=2,
                logging_steps=1, report_to="none", save_strategy="no", use_cpu=not torch.backends.mps.is_available())
tr = SFTTrainer(model=MODEL, args=cfg, train_dataset=Dataset.from_list(rows),
                peft_config=LoraConfig(r=8, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM"))
tr.train()
print("LoRA SFT smoke test OK, device:", tr.model.device)
