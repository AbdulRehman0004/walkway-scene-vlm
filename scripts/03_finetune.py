#!/usr/bin/env python3
"""LoRA fine-tuning of Qwen3-VL-2B on the mask-derived ground truth.

- One question and one answer per sample (single turn), so the model must answer from the image and
  cannot copy from an earlier answer in the same conversation.
- Sampling version 2: every image once, plus a balanced yes/no pool per object, plus extra passes for
  images that contain a rare object (see build_epoch below).
- Only the answer tokens are trained (prompt and image tokens are masked out of the loss).
- LoRA adapters on the language model only; the vision encoder and the base weights stay frozen.
- Checkpoints and the log are written to --out_dir (put it on Drive so a disconnect loses nothing).
- With --epochs 2 or more, the weights after each pass are also saved (adapter_epoch1, ...).
"""
import argparse, json, math, os, random, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from PIL import Image
from vlm_common import read_jsonl, load_model, conversation, encode

# ---- what the model is shown in one epoch (sampling version 2) ----
# 1. Base pass: every image once, with one question of a random type.
BASE_WEIGHTS = {"general": 0.40, "json": 0.25, "surface": 0.20, "where": 0.10, "safety": 0.05}
# 2. Balanced yes/no pool: for every object, the same number of "Yes" and "No" questions.
#    Rare objects use every image that contains them; common objects are capped.
#    (Run 1 drew yes/no at random per image, so rare objects were asked about almost only when absent:
#     manhole cover 23 Yes / 146 No, drain 2 Yes / 143 No. The model learned to answer "No".)
RARE = ("cautious-zone", "curb-cut", "manhole", "drain")
YESNO_CAP_COMMON = 300
# 3. Images that contain a rare object get extra passes with a general or JSON question,
#    and half of their rare objects also get a "where is it" question.
RARE_EXTRA_PASSES = 2
RARE_WEIGHTS = {"general": 0.6, "json": 0.4}
RARE_WHERE_P = 0.5
# sometimes use the closed wording that the evaluation script uses
CLOSED_P = 0.3
SURFACE_CLOSED = ("What am I standing on? Choose one: sidewalk, crosswalk, road, shared alley, bike lane, "
                  "parking area, unpaved ground.")
LORA_TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def wording(qa, rnd):
    q = qa["q"]
    if rnd.random() < CLOSED_P:
        if qa["type"] == "yesno":
            q += " Answer yes or no."
        elif qa["type"] == "surface":
            q = SURFACE_CLOSED
        elif qa["type"] == "where":
            q = q[:-1] + "? Answer left, ahead or right."
    return q, qa["a"]


def pick_qa(rec, rnd, weights):
    by_type = {}
    for qa in rec["qa"]:
        by_type.setdefault(qa["type"], []).append(qa)
    t = rnd.choices(list(weights), weights=list(weights.values()))[0]
    if t not in by_type:
        t = "general"
    return wording(rnd.choice(by_type[t]), rnd)


def build_epoch(recs, rnd):
    """Returns a list of (record index, question, answer) and a summary of what is in it."""
    items = [(i,) + pick_qa(r, rnd, BASE_WEIGHTS) for i, r in enumerate(recs)]
    summary = {"base_pass": len(items), "yesno": {}}
    yes, no, where = {}, {}, {}
    for i, r in enumerate(recs):
        for qa in r["qa"]:
            if qa["type"] == "yesno":
                (yes if qa["label"] else no).setdefault(qa["class"], []).append((i, qa))
            elif qa["type"] == "where":
                where[(i, qa["class"])] = qa
    n_where = 0
    for cls in sorted(set(yes) | set(no)):
        pos, neg = yes.get(cls, []), no.get(cls, [])
        k = min(len(pos), len(neg), len(pos) if cls in RARE else YESNO_CAP_COMMON)
        chosen_pos = rnd.sample(pos, k)
        for i, qa in chosen_pos + rnd.sample(neg, k):
            items.append((i,) + wording(qa, rnd))
        summary["yesno"][cls] = {"yes": k, "no": k}
        if cls in RARE:
            for i, _ in chosen_pos:
                if (i, cls) in where and rnd.random() < RARE_WHERE_P:
                    items.append((i,) + wording(where[(i, cls)], rnd)); n_where += 1
    rare_images = [i for i, r in enumerate(recs) if any(o["what"] in RARE for o in r["facts"]["objects"])]
    for _ in range(RARE_EXTRA_PASSES):
        items += [(i,) + pick_qa(recs[i], rnd, RARE_WEIGHTS) for i in rare_images]
    summary.update({"rare_where": n_where, "images_with_rare_object": len(rare_images),
                    "rare_extra": RARE_EXTRA_PASSES * len(rare_images), "total": len(items)})
    rnd.shuffle(items)
    return items, summary


class EpochData(torch.utils.data.Dataset):
    def __init__(self, recs, data_root, seed):
        self.items, self.summary = build_epoch(recs, random.Random(seed))
        self.paths = [os.path.join(data_root, r["image"]) for r in recs]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, n):
        i, q, a = self.items[n]
        return Image.open(self.paths[i]).convert("RGB"), q, a


def make_collate(proc):
    tok = proc.tokenizer
    start = tok.convert_tokens_to_ids("<|im_start|>")
    end = tok.convert_tokens_to_ids("<|im_end|>")
    head = tok.encode("assistant\n", add_special_tokens=False)

    def collate(samples):
        batch = encode(proc, [conversation(i, q, a) for i, q, a in samples], False)
        ids = batch["input_ids"]
        labels = torch.full_like(ids, -100)
        for row in range(ids.shape[0]):
            seq = ids[row].tolist()
            # the answer is everything after the last "<|im_start|>assistant\n" up to and including <|im_end|>
            pos = max(p for p in range(len(seq) - len(head)) if seq[p] == start and seq[p + 1:p + 1 + len(head)] == head)
            a0 = pos + 1 + len(head)
            a1 = seq.index(end, a0) + 1
            labels[row, a0:a1] = ids[row, a0:a1]
        batch["labels"] = labels
        return batch
    return collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--data_root", default="/content/ped/data")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1,
                    help="add up the gradients of N batches before each update (batch 2 with --accum 2 trains like batch 4 on a small GPU)")
    ap.add_argument("--max_steps", type=int, default=0, help="stop early (quick check)")
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--amp", default="fp16", choices=["fp16", "bf16"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    log_path = os.path.join(a.out_dir, "train_log.txt")

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    recs = read_jsonl(os.path.join(a.gt_dir, "train.jsonl"))
    proc, model = load_model(dtype=torch.float16)  # frozen base in half precision to save memory
    from peft import LoraConfig, get_peft_model
    targets = [n for n, _ in model.named_modules() if n.split(".")[-1] in LORA_TARGETS and "visual" not in n]
    assert targets, "no LoRA target layers found"
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias="none",
                                             target_modules=targets, task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:  # the trained LoRA weights stay in full precision
        p.data = p.data.float()
    log("TRAIN setup: %d images, %d LoRA layers, %.1fM trainable of %.0fM parameters, amp %s, args %s" % (
        len(recs), len(targets), sum(p.numel() for p in params) / 1e6,
        sum(p.numel() for p in model.parameters()) / 1e6, a.amp, json.dumps(vars(a))))

    datasets = [EpochData(recs, a.data_root, a.seed + e) for e in range(a.epochs)]
    log("TRAIN samples in epoch 1: " + json.dumps(datasets[0].summary))
    total = a.max_steps or sum(math.ceil(math.ceil(len(d) / a.batch) / a.accum) for d in datasets)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    amp_dtype = torch.float16 if a.amp == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp == "fp16")
    collate = make_collate(proc)

    model.train()
    base = model.get_base_model()  # the same network with the LoRA layers inside
    step, t0, run, seen = 0, time.time(), 0.0, 0
    opt.zero_grad(set_to_none=True)
    for epoch in range(a.epochs):
        loader = torch.utils.data.DataLoader(datasets[epoch], batch_size=a.batch,
                                             shuffle=False, num_workers=2, collate_fn=collate, drop_last=False)
        for n_batch, batch in enumerate(loader, 1):
            batch = batch.to("cuda")
            labels = batch.pop("labels")
            with torch.autocast("cuda", dtype=amp_dtype):
                # Run the network once, then score only the answer positions. Building word scores for
                # every prompt and image token as well would need over 1 GB more memory per step.
                hidden = base.model(**batch)[0]
                keep = labels[:, 1:] != -100
                logits = base.lm_head(hidden[:, :-1][keep])
            loss = torch.nn.functional.cross_entropy(logits.float(), labels[:, 1:][keep])
            if not torch.isfinite(loss):
                log("TRAIN stopped: loss is not finite at step %d" % step)
                sys.exit(1)
            scaler.scale(loss / a.accum).backward()
            run += loss.item(); seen += 1
            if n_batch % a.accum and n_batch < len(loader):
                continue  # keep adding gradients until --accum batches are in (or the pass ends)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == 1 or step == total:
                el = time.time() - t0
                log("TRAIN step %d/%d epoch %d loss %.4f lr %.2e  %.2f s/step  %.0f min left  gpu %.1f GB" % (
                    step, total, epoch + 1, run / seen, sched.get_last_lr()[0], el / step,
                    el / step * (total - step) / 60, torch.cuda.max_memory_allocated() / 2**30))
                run, seen = 0.0, 0
            if step % a.save_every == 0 and step < total:
                model.save_pretrained(os.path.join(a.out_dir, "checkpoint"))
                json.dump({"step": step, "total": total}, open(os.path.join(a.out_dir, "checkpoint", "progress.json"), "w"))
            if step >= total:
                break
        if epoch + 1 < a.epochs and step < total:  # keep the weights after each pass so every pass can be scored
            model.save_pretrained(os.path.join(a.out_dir, "adapter_epoch%d" % (epoch + 1)))
            log("TRAIN pass %d finished at step %d, weights saved to adapter_epoch%d" % (epoch + 1, step, epoch + 1))
        if step >= total:
            break
    model.save_pretrained(os.path.join(a.out_dir, "adapter"))
    json.dump({"step": step, "total": total, "minutes": round((time.time() - t0) / 60, 1), "args": vars(a)},
              open(os.path.join(a.out_dir, "adapter", "progress.json"), "w"))
    log("TRAIN_DONE %d steps in %.1f min, adapter saved to %s" % (step, (time.time() - t0) / 60, os.path.join(a.out_dir, "adapter")))


if __name__ == "__main__":
    main()
