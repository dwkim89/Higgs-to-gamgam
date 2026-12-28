"""GRPO (RLVR) for the run in $RUN. Policy = base + SFT adapter (if $SFT_ADAPTER set) continued, else a
fresh LoRA. Reward = lora/grpo/reward.grade_reward (the verifiable grader). Saves a peft adapter to
$RUN/adapter + a train_log.json report.py can read. Knobs via env (see defaults below)."""
import json, os, sys, time, pathlib, torch
sys.path.insert(0, "lora"); sys.path.insert(0, "lora/grpo")
from common import RUN
from reward import grade_reward
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, LoraConfig
from trl import GRPOTrainer, GRPOConfig

C = json.load(open(RUN / "config.json")); model = C["model"]
env = lambda k, d: type(d)(os.environ.get(k, d))
G          = env("G", 8)                # completions sampled per prompt (group size)
PER_DEVICE = env("PER_DEVICE", G)       # completions per forward; PER_DEVICE*GRAD_ACCUM must divide-by G
GRAD_ACCUM = env("GRAD_ACCUM", 2)
LR         = env("LR", 1e-6)
MAX_STEPS  = env("MAX_STEPS", 300)
TEMP       = env("TEMP", 0.9)
BETA       = env("BETA", 0.0)           # 0 = no-KL (DeepSeek-style); avoids the ref-toward-base subtlety
MAX_PROMPTS = env("MAX_PROMPTS", 0)     # 0 = all; else subsample (fast smoke)
SFT_ADAPTER = os.environ.get("SFT_ADAPTER", "")

rows = [json.loads(l) for l in open(RUN / "data/train.jsonl")]
if MAX_PROMPTS: rows = rows[:MAX_PROMPTS]
ds = Dataset.from_list([{"prompt": r["prompt"], "grader": r["grader"]} for r in rows])  # answer-free

tok = AutoTokenizer.from_pretrained(model)
if SFT_ADAPTER:                          # continue the SFT LoRA as the trainable policy
    base = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16)
    policy, peft_cfg = PeftModel.from_pretrained(base, SFT_ADAPTER, is_trainable=True), None
else:                                    # no SFT adapter (e.g. loop smoke): fresh LoRA
    policy = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16)
    peft_cfg = LoraConfig(r=C.get("lora_r", 16), lora_alpha=2 * C.get("lora_r", 16),
                          lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")

cfg = GRPOConfig(output_dir=str(RUN / "trainer"), num_generations=G, max_completion_length=320,
                 temperature=TEMP, beta=BETA, learning_rate=LR,
                 per_device_train_batch_size=PER_DEVICE, gradient_accumulation_steps=GRAD_ACCUM,
                 max_steps=MAX_STEPS, bf16=True, logging_steps=1, save_strategy="no", report_to="none",
                 gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
tr = GRPOTrainer(model=policy, reward_funcs=[grade_reward], args=cfg, train_dataset=ds,
                 processing_class=tok, peft_config=peft_cfg)
t0 = time.time(); tr.train()
tr.model.save_pretrained(RUN / "adapter"); tok.save_pretrained(RUN / "adapter")

hist = [{"step": h.get("step", i), "loss": h["loss"], "reward": h.get("reward")}
        for i, h in enumerate(tr.state.log_history) if "loss" in h]
json.dump(dict(model=model, epochs=C.get("epochs", 1), n_train=len(rows), seconds=time.time() - t0,
               trainable=sum(p.numel() for p in tr.model.parameters() if p.requires_grad),
               total=sum(p.numel() for p in tr.model.parameters()), history=hist, cat_loss=[]),
          open(RUN / "train_log.json", "w"))
print("GRPO done", round(time.time() - t0), "s; final reward",
      next((h["reward"] for h in reversed(tr.state.log_history) if h.get("reward") is not None), None))
