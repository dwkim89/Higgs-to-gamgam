"""Merge a LoRA adapter into its base and save a standalone model (for continual learning: SFT/GRPO from
an already-good checkpoint). Env: MODEL (base), ADAPTER, OUT."""
import os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained(os.environ["MODEL"], torch_dtype=torch.bfloat16)
merged = PeftModel.from_pretrained(base, os.environ["ADAPTER"]).merge_and_unload()
merged.save_pretrained(os.environ["OUT"]); AutoTokenizer.from_pretrained(os.environ["MODEL"]).save_pretrained(os.environ["OUT"])
print("merged ->", os.environ["OUT"])
