"""LoRA SFT for the run in $RUN (settings from $RUN/config.json). Logs step loss + per-(split,category) answer loss every epoch."""
import json, sys, time, collections, torch
from datasets import Dataset
from peft import LoraConfig
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, "lora")
from common import RUN
C = json.load(open(RUN / "config.json")); model, epochs = C["model"], C["epochs"]
rd = lambda n: [json.loads(l) for l in open(RUN / f"data/{n}.jsonl")]
train, tid, tood = rd("train"), rd("test_id"), rd("test_ood")
tret = rd("test_retain") if (RUN / "data/test_retain.jsonl").exists() else []  # forgetting probe, never trained on
keep = lambda rows: Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in rows])

# fixed monitor subset: <=24 rows per (split, category), only used to log loss (never for training)
mon = collections.defaultdict(list)
for r in tid + tood + tret:
    if len(mon[(r["split"], r["category"])]) < 24: mon[(r["split"], r["category"])].append(r)

@torch.no_grad()
def ans_loss(m, tok, rows):
    m.eval(); tot = n = 0
    for r in rows:
        p = tok(tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids
        c = tok(r["completion"][0]["content"] + tok.eos_token, add_special_tokens=False).input_ids
        ids = torch.tensor([p + c], device=m.device); lab = torch.tensor([[-100] * len(p) + c], device=m.device)
        tot += m(input_ids=ids, labels=lab).loss.item() * len(c); n += len(c)
    m.train(); return tot / n

class CatLoss(TrainerCallback):
    def __init__(s): s.log = []
    def snap(s, m, tok, ep): s.log.append(dict(epoch=ep, **{f"{k[0]}/{k[1]}": ans_loss(m, tok, v) for k, v in mon.items()}))
    def on_train_begin(s, args, state, control, model=None, processing_class=None, **kw): s.snap(model, processing_class, 0.0)
    def on_epoch_end(s, args, state, control, model=None, processing_class=None, **kw): s.snap(model, processing_class, round(state.epoch))

cb = CatLoss()
cfg = SFTConfig(output_dir=str(RUN / "trainer"), num_train_epochs=epochs, per_device_train_batch_size=C.get("batch", 8), gradient_accumulation_steps=C.get("grad_accum", 1), learning_rate=C["lr"], lr_scheduler_type="cosine",
                warmup_steps=0.05, logging_steps=5, save_strategy="no", report_to="none", max_length=768, seed=C.get("seed", 0),
                gradient_checkpointing=C.get("grad_ckpt", False), gradient_checkpointing_kwargs={"use_reentrant": False},  # recompute activations: less memory, ~30% slower
                use_cpu=not (torch.cuda.is_available() or torch.backends.mps.is_available()))
tr = SFTTrainer(model=model, args=cfg, train_dataset=keep(train), callbacks=[cb],
                peft_config=LoraConfig(r=C["lora_r"], lora_alpha=2 * C["lora_r"], lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"))
t0 = time.time(); tr.train()
tr.model.save_pretrained(RUN / "adapter"); tr.processing_class.save_pretrained(RUN / "adapter")
json.dump(dict(model=model, epochs=epochs, n_train=len(train), seconds=time.time() - t0, history=tr.state.log_history, cat_loss=cb.log,
               trainable=sum(p.numel() for p in tr.model.parameters() if p.requires_grad), total=sum(p.numel() for p in tr.model.parameters())),
          open(RUN / "train_log.json", "w"))
print("done", round(time.time() - t0), "s")
