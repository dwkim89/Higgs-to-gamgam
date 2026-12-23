"""Compare base vs LoRA-tuned answers. Usage: python lora/ask.py "question" [model]"""
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
q, name = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-0.5B-Instruct")
tok = AutoTokenizer.from_pretrained(name); dev = "mps" if torch.backends.mps.is_available() else "cpu"
m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).to(dev)
def gen(model):
    x = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
    return tok.decode(model.generate(**x, max_new_tokens=120, do_sample=False)[0][x["input_ids"].shape[1]:], skip_special_tokens=True)
print("BASE :", gen(m))
m = PeftModel.from_pretrained(m, "lora/outputs/hyy/adapter")
print("LORA :", gen(m))
