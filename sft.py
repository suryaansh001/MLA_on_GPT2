"""
Supervised fine-tuning (SFT) of a pretrained checkpoint on lmsys/lmsys-chat-1m.

The dataset is gated on Hugging Face: accept its terms on the dataset page and log in
(`huggingface-cli login`) before preparing.

  # 1) download + tokenize conversations once (writes data/sft_lmsys/{train,val}_{ids,mask}.npy)
  python sft.py --prepare                       # all English, unflagged conversations
  python sft.py --prepare --max_convs 20000     # small subset for a quick test

  # 2) fine-tune a pretrained checkpoint (writes out_mla_sft/ and plots/out_mla_sft_*.png)
  python sft.py --base_ckpt out_mla/ckpt_best.pt
  python sft.py --base_ckpt out_mha/ckpt_best.pt                 # -> out_mha_sft/
  python plot.py out_mla_sft out_mha_sft                         # compare the two SFT runs

  # 3) the result is a normal checkpoint; generate.py detects the chat format
  python generate.py --ckpt out_mla_sft/ckpt_best.pt --prompt "What is the capital of France?"
  python generate.py --mla_ckpt out_mla_sft/ckpt_best.pt --mha_ckpt out_mha_sft/ckpt_best.pt --prompt "..."

Chat format. GPT-2's tokenizer has 50257 tokens but the model's vocab is padded to 50304,
so two unused ids are used as role markers:
  <|user|> user text <|assistant|> assistant text <|endoftext|> <|user|> ...
Loss is computed only on the assistant text and the <|endoftext|> that ends each reply;
the user turns are context only (their targets are set to -1, which cross_entropy ignores).
Each conversation is truncated to block_size + 1 tokens and padded.
"""

import argparse
import csv
import os
from contextlib import nullcontext
from dataclasses import dataclass, fields

import numpy as np
import torch
from tqdm import tqdm

from model import GPT
from train import get_lr, save_checkpoint

USER_TOKEN, ASSISTANT_TOKEN = 50257, 50258   # unused ids in the padded vocab
EOT = 50256                                  # <|endoftext|>


@dataclass
class SFTConfig:
    # data
    dataset: str = "lmsys/lmsys-chat-1m"
    data_dir: str = "data/sft_lmsys"
    max_convs: int = 0            # conversations to keep (0 = all that pass the filters)
    val_convs: int = 2000         # held out for validation
    language: str = "English"     # "" = all languages
    skip_flagged: bool = True     # drop conversations flagged by the OpenAI moderation API
    block_size: int = 256         # must match the base model (only used by --prepare)
    num_proc: int = max(1, (os.cpu_count() or 2) // 2)
    chat_format: bool = True      # stored in the checkpoint; tells generate.py to use the chat format
    # model
    base_ckpt: str = "out_mla/ckpt_best.pt"
    out_dir: str = ""             # default: <base_ckpt dir>_sft, e.g. out_mla_sft
    dropout: float = -1.0         # -1 = keep the base model's dropout
    # i/o
    eval_interval: int = 100
    eval_iters: int = 40
    log_interval: int = 10
    sample_prompt: str = "What is the capital of France?"   # answered at each eval ("" = off)
    # optimization (smaller lr than pretraining, so the base model is not overwritten)
    batch_size: int = 32
    grad_accum_steps: int = 1
    max_iters: int = 3000
    learning_rate: float = 1e-4
    min_lr: float = 1e-5
    warmup_iters: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    patience: int = 5             # early stopping: evals without val improvement (0 = off)
    min_delta: float = 0.001
    # system
    device: str = "auto"
    dtype: str = "auto"
    compile: bool = False
    seed: int = 1337


# --------------------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------------------
def encode_conversation(enc, conversation, block_size):
    """Token ids and loss mask (1 = train on this token) for one conversation, or None."""
    ids, mask = [], []
    for turn in conversation:
        toks = enc.encode_ordinary(turn["content"] or "")
        if turn["role"] == "user":
            ids += [USER_TOKEN] + toks
            mask += [0] * (len(toks) + 1)
        elif turn["role"] == "assistant":
            ids += [ASSISTANT_TOKEN] + toks + [EOT]
            mask += [0] + [1] * (len(toks) + 1)   # learn the reply and when to stop
        if len(ids) > block_size + 1:
            break
    ids, mask = ids[:block_size + 1], mask[:block_size + 1]
    if sum(mask[1:]) == 0:  # no assistant tokens left after truncation
        return None
    pad = block_size + 1 - len(ids)
    return ids + [EOT] * pad, mask + [0] * pad


def prepare_data(sc: SFTConfig):
    from datasets import load_dataset
    import tiktoken

    os.makedirs(sc.data_dir, exist_ok=True)
    if os.path.exists(os.path.join(sc.data_dir, "train_ids.npy")):
        print(f"{sc.data_dir} already prepared; delete it to re-prepare.")
        return

    ds = load_dataset(sc.dataset, split="train")  # full download (~1.5 GB of parquet)
    print(ds)
    n_all = len(ds)

    def keep(ex):
        if sc.language and ex["language"] != sc.language:
            return False
        return not (sc.skip_flagged and any(m["flagged"] for m in ex["openai_moderation"]))

    ds = ds.filter(keep, num_proc=sc.num_proc, desc="filtering")
    ds = ds.shuffle(seed=sc.seed)
    if sc.max_convs:
        ds = ds.select(range(min(sc.max_convs + sc.val_convs, len(ds))))

    enc = tiktoken.get_encoding("gpt2")

    def tokenize(batch):
        out = {"ids": [], "mask": [], "ok": []}
        for conv in batch["conversation"]:
            r = encode_conversation(enc, conv, sc.block_size)
            out["ok"].append(r is not None)
            out["ids"].append(r[0] if r else [EOT] * (sc.block_size + 1))
            out["mask"].append(r[1] if r else [0] * (sc.block_size + 1))
        return out

    tok = ds.map(tokenize, batched=True, remove_columns=ds.column_names, num_proc=sc.num_proc, desc="tokenizing")
    tok = tok.filter(lambda ok: ok, input_columns="ok", num_proc=sc.num_proc).with_format("numpy")
    cols = tok[:]                          # dict of stacked numpy arrays
    ids = np.asarray(cols["ids"], dtype=np.uint16)   # (N, block_size + 1)
    mask = np.asarray(cols["mask"], dtype=np.uint8)
    val_idx, train_idx = np.arange(sc.val_convs), np.arange(sc.val_convs, len(ids))  # already shuffled
    for name, idx in (("train", train_idx), ("val", val_idx)):
        np.save(os.path.join(sc.data_dir, f"{name}_ids.npy"), ids[idx])
        np.save(os.path.join(sc.data_dir, f"{name}_mask.npy"), mask[idx])
        print(f"{name}: {len(idx):,} conversations, {int(mask[idx].sum()):,} assistant (trained) tokens")
    print(f"kept {len(ids):,} of {n_all:,} conversations -> {sc.data_dir}")


# --------------------------------------------------------------------------------------
# Fine-tuning
# --------------------------------------------------------------------------------------
def load_split(data_dir, split):
    """Inputs x and targets y (on the CPU; batches are moved to the GPU in get_batch)."""
    ids = torch.from_numpy(np.load(os.path.join(data_dir, f"{split}_ids.npy")).astype(np.int32))
    mask = torch.from_numpy(np.load(os.path.join(data_dir, f"{split}_mask.npy")).astype(bool))
    x = ids[:, :-1]
    y = ids[:, 1:].masked_fill(~mask[:, 1:], -1)  # -1 = ignored by the loss
    return x, y


def get_batch(data, batch_size, device):
    x, y = data
    ix = torch.randint(len(x), (batch_size,))
    x, y = x[ix].long(), y[ix].long()
    if device.startswith("cuda"):
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, data, sc, ctx):
    model.eval()
    out = {}
    for split, d in data.items():
        losses = torch.zeros(sc.eval_iters)
        for k in range(sc.eval_iters):
            x, y = get_batch(d, sc.batch_size, sc.device)
            with ctx:
                _, loss, _ = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def chat_prompt_ids(enc, prompt):
    """Token ids for a single user message, ready for the model to write the reply."""
    return [USER_TOKEN] + enc.encode_ordinary(prompt) + [ASSISTANT_TOKEN]


def chat_reply_text(enc, reply_ids):
    """Decode generated reply tokens, stopping at the first <|endoftext|>."""
    if EOT in reply_ids:
        reply_ids = reply_ids[:reply_ids.index(EOT)]
    return enc.decode([t for t in reply_ids if t < enc.n_vocab])


def sft(sc: SFTConfig):
    import tiktoken

    if sc.device == "auto":
        sc.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device_type = "cuda" if sc.device.startswith("cuda") else sc.device
    if sc.dtype == "auto":
        sc.dtype = ("bfloat16" if torch.cuda.is_bf16_supported() else "float16") if device_type == "cuda" else "float32"
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[sc.dtype]
    ctx = nullcontext() if ptdtype == torch.float32 else torch.autocast(device_type=device_type, dtype=ptdtype)
    torch.manual_seed(sc.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if not sc.out_dir:
        sc.out_dir = os.path.dirname(os.path.normpath(sc.base_ckpt)).rstrip("/") + "_sft"
    os.makedirs(sc.out_dir, exist_ok=True)

    if not os.path.exists(os.path.join(sc.data_dir, "train_ids.npy")):
        raise SystemExit(f"{sc.data_dir}/train_ids.npy not found -- run `python sft.py --prepare` first.")

    # ---- base model ----
    model, ckpt = GPT.from_checkpoint(sc.base_ckpt, sc.device)
    mc = model.config
    print(f"loaded base model {sc.base_ckpt} (iter {ckpt['iter']}, val loss {ckpt['best_val_loss']:.4f})")
    del ckpt
    if sc.dropout >= 0:
        mc.dropout = sc.dropout
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = sc.dropout
    data = {s: load_split(sc.data_dir, s) for s in ("train", "val")}
    if data["train"][0].size(1) != mc.block_size:
        raise SystemExit(f"data was prepared with block_size {data['train'][0].size(1)}, "
                         f"model has {mc.block_size}; re-run --prepare --block_size {mc.block_size}")
    print(f"device={sc.device} dtype={sc.dtype} attn={mc.attn_type} params={model.num_params() / 1e6:.2f}M  "
          f"train convs={len(data['train'][0]):,} val convs={len(data['val'][0]):,}")

    optimizer = model.configure_optimizer(sc.weight_decay, sc.learning_rate, (sc.beta1, sc.beta2), device_type)
    raw_model = model
    if sc.compile:
        model = torch.compile(model)
    scaler = torch.amp.GradScaler(enabled=(sc.dtype == "float16"))
    enc = tiktoken.get_encoding("gpt2")

    # same log format as train.py, so plot.py works unchanged
    log_path = os.path.join(sc.out_dir, "log.csv")
    step_log_path = os.path.join(sc.out_dir, "train_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["iter", "train_loss", "val_loss", "lr"])
    with open(step_log_path, "w", newline="") as f:
        csv.writer(f).writerow(["iter", "loss", "lr"])

    log = tqdm.write
    best_val, bad_evals = float("inf"), 0
    pbar = tqdm(total=sc.max_iters, desc=f"sft {mc.attn_type}", unit="it", dynamic_ncols=True)
    x, y = get_batch(data["train"], sc.batch_size, sc.device)
    for it in range(sc.max_iters + 1):
        lr = get_lr(it, sc)
        for g in optimizer.param_groups:
            g["lr"] = lr

        if it % sc.eval_interval == 0:
            losses = estimate_loss(model, data, sc, ctx)
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([it, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{lr:.2e}"])
            improved = losses["val"] < best_val - sc.min_delta
            bad_evals = 0 if improved else bad_evals + 1
            msg = f"[eval] iter {it}: train {losses['train']:.4f}  val {losses['val']:.4f}"
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_checkpoint(os.path.join(sc.out_dir, "ckpt_best.pt"), model, optimizer, mc, sc, it, best_val, bad_evals)
                msg += "  (new best, saved)"
            if not improved and sc.patience:
                msg += f"  (no significant improvement {bad_evals}/{sc.patience})"
            log(msg)
            if sc.sample_prompt:
                raw_model.eval()
                ids = chat_prompt_ids(enc, sc.sample_prompt)
                with ctx:
                    out = raw_model.generate(torch.tensor([ids], device=sc.device), 48, temperature=0.7, top_k=50)
                text = chat_reply_text(enc, out[0, len(ids):].tolist())
                log(f"  user: {sc.sample_prompt!r}\n  assistant: {text!r}")
                raw_model.train()
            if sc.patience and bad_evals >= sc.patience:
                log(f"early stopping at iter {it}")
                break
        if it == sc.max_iters:
            break

        for _ in range(sc.grad_accum_steps):
            with ctx:
                _, loss, _ = model(x, y)
                loss = loss / sc.grad_accum_steps
            x, y = get_batch(data["train"], sc.batch_size, sc.device)
            scaler.scale(loss).backward()
        if sc.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), sc.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        pbar.update(1)

        if it % sc.log_interval == 0:
            step_loss = loss.item() * sc.grad_accum_steps
            pbar.set_postfix(loss=f"{step_loss:.4f}", lr=f"{lr:.2e}", best_val=f"{best_val:.4f}")
            with open(step_log_path, "a", newline="") as f:
                csv.writer(f).writerow([it, f"{step_loss:.4f}", f"{lr:.2e}"])
    pbar.close()

    save_checkpoint(os.path.join(sc.out_dir, "ckpt_last.pt"), model, optimizer, mc, sc, it, best_val, bad_evals)
    print(f"done. best val loss {best_val:.4f}; best model in {sc.out_dir}/ckpt_best.pt")
    try:
        from plot import plot_run
        for p in plot_run(sc.out_dir):
            print(f"saved plot {p}")
    except Exception as e:
        print(f"could not create plots: {e}")


def parse_args():
    def str2bool(v):
        return str(v).lower() in ("1", "true", "yes", "y")

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepare", action="store_true", help="download + tokenize the dataset, then exit")
    for f in fields(SFTConfig):
        if f.type in (bool, "bool"):
            p.add_argument(f"--{f.name}", type=str2bool, nargs="?", const=True, default=f.default)
        else:
            typ = {"int": int, "float": float, "str": str}.get(f.type, f.type)
            p.add_argument(f"--{f.name}", type=typ, default=f.default)
    args = vars(p.parse_args())
    sc = SFTConfig(**{f.name: args[f.name] for f in fields(SFTConfig)})
    return args, sc


if __name__ == "__main__":
    args, sc = parse_args()
    if args["prepare"]:
        prepare_data(sc)
    else:
        sft(sc)
