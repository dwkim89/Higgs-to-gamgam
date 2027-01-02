"""GRPO (RLVR) for the run in $RUN. Policy = base + SFT adapter (if $SFT_ADAPTER set) continued, else a
fresh LoRA. Reward = lora/grpo/reward.grade_reward (the verifiable grader). Saves a peft adapter to
$RUN/adapter + a train_log.json report.py can read. Knobs via env (see defaults below)."""
import json, os, sys, time, pathlib, random, torch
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
SEED       = env("SEED", 0)
HARD_ONLY = os.environ.get("HARD_ONLY", "1") == "1"  # GRPO on the hard families (reward variance); easy prompts give no gradient
REPLAY_FRAC = env("REPLAY_FRAC", 0.0)   # mix this fraction of non-hard rows back in; with beta>0 the KL leash anchors them to SFT (anti-forgetting)
SFT_ADAPTER = os.environ.get("SFT_ADAPTER", "")
HARD_FAMS = {"sig_asimov", "mu", "ndf", "chi2_verdict", "c_awk", "c_polyfit"}
if os.environ.get("FOM_ONLY", "0") == "1":   # focus GRPO on the FOM objective; REPLAY_FRAC mixes solved families back as KL-anchored retention
    HARD_FAMS = {"fom_hyy"}

rows = [json.loads(l) for l in open(RUN / "data/train.jsonl")]
if HARD_ONLY:
    _fw = os.environ.get("FOM_ONLY", "0") != "1"   # FOM_ONLY: only fom_hyy is "hard"; framework families go to the replay pool instead
    hard = [r for r in rows if r["family"] in HARD_FAMS or (_fw and r["family"].startswith("fw_"))]  # H->yy hard + framework families
    if REPLAY_FRAC > 0:  # replay a sample of the already-solved families so the KL penalty holds them near SFT
        other = [r for r in rows if r["family"] not in HARD_FAMS]
        random.Random(SEED).shuffle(other); hard += other[:int(len(hard) * REPLAY_FRAC)]
    rows = hard
if MAX_PROMPTS: rows = rows[:MAX_PROMPTS]
print(f"GRPO prompts: {len(rows)} (HARD_ONLY={HARD_ONLY}, REPLAY_FRAC={REPLAY_FRAC})")
ds = Dataset.from_list([{"prompt": r["prompt"], "grader": r["grader"]} for r in rows])  # answer-free

tok = AutoTokenizer.from_pretrained(model)
peft_cfg = LoraConfig(r=C.get("lora_r", 16), lora_alpha=2 * C.get("lora_r", 16),
                      lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")  # fresh GRPO LoRA
eval_base = model                        # what evaluate.py loads as the base (adapter off)
if SFT_ADAPTER:
    # MERGE SFT into the base so GRPO trains a fresh LoRA on the SFT model. Two wins: with beta>0 trl's
    # KL reference is adapter-off = the SFT model (leash toward SFT, not raw base); and evaluate.py's
    # "base" becomes SFT, so the run reports SFT -> GRPO directly. Save the merged base for eval.
    base = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16)
    policy = PeftModel.from_pretrained(base, SFT_ADAPTER).merge_and_unload()
    eval_base = str(pathlib.Path(os.environ["SCRATCH"]) / "hyy_runs" / RUN.name / "sft_merged")
    policy.save_pretrained(eval_base); tok.save_pretrained(eval_base)   # clean SFT base (GRPO LoRA saved separately below)
else:                                    # no SFT adapter (e.g. loop smoke): fresh LoRA on the raw base
    policy = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16)

from transformers import TrainerCallback
class StreamRewards(TrainerCallback):   # append each step's metrics so a walltime timeout still leaves the trajectory
    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "reward" in logs:
            with open(RUN / "reward_log.jsonl", "a") as f:
                f.write(json.dumps({"step": state.global_step, **{k: logs[k] for k in ("reward", "reward_std", "loss", "kl") if k in logs}}) + "\n")

cfg = GRPOConfig(output_dir=str(RUN / "trainer"), num_generations=G, max_completion_length=320,
                 temperature=TEMP, beta=BETA, learning_rate=LR,
                 per_device_train_batch_size=PER_DEVICE, gradient_accumulation_steps=GRAD_ACCUM,
                 max_steps=MAX_STEPS, bf16=True, logging_steps=1, save_strategy="no", report_to="none", seed=SEED,
                 gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
tr = GRPOTrainer(model=policy, reward_funcs=[grade_reward], args=cfg, train_dataset=ds,
                 processing_class=tok, peft_config=peft_cfg, callbacks=[StreamRewards()])
t0 = time.time(); tr.train()
tr.model.save_pretrained(RUN / "adapter"); tok.save_pretrained(RUN / "adapter")
if SFT_ADAPTER:   # evaluate.py loads config['model'] as the base: make it the SFT-merged model (base off = SFT, on = GRPO)
    cj = json.load(open(RUN / "config.json")); cj["model"] = eval_base; cj["eval_base_is_sft"] = True
    json.dump(cj, open(RUN / "config.json", "w"), indent=1)

hist = [{"step": h.get("step", i), "loss": h["loss"], "reward": h.get("reward")}
        for i, h in enumerate(tr.state.log_history) if "loss" in h]
json.dump(dict(model=model, epochs=C.get("epochs", 1), n_train=len(rows), seconds=time.time() - t0,
               trainable=sum(p.numel() for p in tr.model.parameters() if p.requires_grad),
               total=sum(p.numel() for p in tr.model.parameters()), history=hist, cat_loss=[]),
          open(RUN / "train_log.json", "w"))
print("GRPO done", round(time.time() - t0), "s; final reward",
      next((h["reward"] for h in reversed(tr.state.log_history) if h.get("reward") is not None), None))
