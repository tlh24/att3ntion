"""Match3 training inside the Strassen Attention paper's own model stack.

Everything below the attention module is the paper's, vendored unedited under
`models/`: the theoretical embedding, the pre-norm-free residual layer, the
depth-3 ReLU FFN, the token classifier, and the sigmoid + BCE objective. The
attention mechanism is the single swapped part, selected by --attn.

Protocol follows cmds/empirical/match3/hyperparams.json entry "33": 1 layer,
d=128, 2 heads, dropout 0.4, AdamW lr 1e-3 with no scheduler, effective batch
2500, 500 epochs, fp64, per-token BCE with -100 marking padding.

Deviations from the paper's own runner, all forced or explicitly reported:

* Gradient accumulation. The cubic arms cannot hold 2500 sequences of N^3 fp64
  logits at once. --micro-batch sequences are processed at a time and the
  window is normalized by its true token count, so the update equals the
  full-batch one exactly rather than approximately (a plain mean-of-means would
  not, because sequences differ in length).
* Data comes from ../gen_data.py's cache rather than being regenerated in
  process, so every arm and seed sees identical sequences.
* test / test_above are evaluated every --eval-test-every epochs instead of
  every epoch; the paper's per-epoch evaluation of both triples the cost of a
  run and neither is used for model selection.
* The paper's runner is broken as published -- it indexes MAX_LEN["train"]
  (the config only defines "train_val"/"test"/"test_above") and then asks for
  dataloaders["test"], which its own override block never builds. The split
  sizes here follow the config: 50000 sequences split 90/10.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for d in (str(HERE), str(HERE.parent)):
    if d not in sys.path:
        sys.path.insert(0, d)

import adapters  # noqa: E402
from gen_data import PAD_LABEL  # noqa: E402

adapters.register()
from models.tasks.transformer_for_match3 import TransformerEncoderForMATCH3  # noqa: E402

#: the paper's seed list, cmds/empirical/match3/train.py
SEEDS = [42, 23, 54, 96, 12, 48, 67, 33]
M_NUMBER = 37


def load_split(data_dir, name, seed):
    z = np.load(Path(data_dir) / f"match3_{name}_seed{seed}.npz")
    return z["seqs"].astype(np.int64), z["labels"].astype(np.int64), z["lens"].astype(np.int64)


def make_batch(seqs, labels, lens, idx, device, dtype):
    """Trim to the batch's longest sequence, as the paper's collate_fn does."""
    n = int(lens[idx].max())
    seq = torch.from_numpy(seqs[idx][:, :n]).to(device)
    label = torch.from_numpy(labels[idx][:, :n]).to(device)
    pad = torch.from_numpy(lens[idx]).to(device)[:, None] <= torch.arange(n, device=device)[None, :]
    position = torch.arange(n, device=device)[None, :].expand(len(idx), -1)
    batch = {
        "seq": seq.unsqueeze(-1),
        "batch_mask": {"attention_mask": pad, "mask": None},
        "label": label,
        "shape": position,
        "position": position.unsqueeze(-1),
    }
    return batch, label


def forward_loss(model, batch, label, dtype):
    y_hat, _ = model(batch)
    y_hat = y_hat.reshape(-1).to(dtype)
    target = label.reshape(-1).to(dtype)
    keep = target != PAD_LABEL
    p = y_hat[keep].clamp(1e-7, 1 - 1e-7)
    t = target[keep]
    return F.binary_cross_entropy(p, t, reduction="sum"), p.detach(), t


@torch.no_grad()
def evaluate(model, split, device, dtype, micro_batch):
    seqs, labels, lens = split
    model.eval()
    loss_sum, n_tok, correct = 0.0, 0, 0
    tp = fp = fn = 0
    for start in range(0, len(lens), micro_batch):
        idx = np.arange(start, min(start + micro_batch, len(lens)))
        batch, label = make_batch(seqs, labels, lens, idx, device, dtype)
        l, p, t = forward_loss(model, batch, label, dtype)
        loss_sum += l.item()
        n_tok += t.numel()
        pred = p > 0.5
        correct += (pred == (t > 0.5)).sum().item()
        tp += (pred & (t > 0.5)).sum().item()
        fp += (pred & (t <= 0.5)).sum().item()
        fn += (~pred & (t > 0.5)).sum().item()
    model.train()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return loss_sum / max(n_tok, 1), 100.0 * correct / max(n_tok, 1), f1


def build_model(attn, hidden_dim, num_layers, num_heads, dropout_rate, device, dtype):
    # The vendored stack builds every Linear as fp64 regardless, and the final
    # .to() below settles the precision -- so do NOT touch the global default
    # dtype here. It is process-wide state and leaks into anything that runs
    # afterwards in the same interpreter.
    model = TransformerEncoderForMATCH3(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout_rate=dropout_rate,
        embedding_norm_scalar=M_NUMBER,
        use_norm=False,
        use_attention_dropout=False,
        share_layers=False,
        device=device,
        embedding_type="theoretical",
        attention_type=attn,
        mode="match3",
    )
    return model.to(device=device, dtype=dtype)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--attn", type=str, required=True,
                    help="paper's own: standard, smarter (Strassen), third_order, "
                         "triangular; att3ntion's: " + ", ".join(adapters.ATT3NTION_ATTENTIONS))
    ap.add_argument("--seed-index", type=int, default=0, help=f"index into {SEEDS}")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=2500, help="effective batch")
    ap.add_argument("--micro-batch", type=int, default=250)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dtype", type=str, default="float64", choices=["float64", "float32"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--data-seed", type=int, default=45)
    ap.add_argument("--data-dir", type=Path, default=HERE.parent / "data")
    ap.add_argument("--out-dir", type=Path, default=HERE.parent / "runs" / "parity")
    ap.add_argument("--eval-test-every", type=int, default=25)
    ap.add_argument("--limit-train", type=int, default=0, help="smoke tests only")
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    seed = SEEDS[args.seed_index]

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    splits = {name: load_split(args.data_dir, name, args.data_seed)
              for name in ("train", "val", "test", "test_above")}
    if args.limit_train:
        splits["train"] = tuple(a[:args.limit_train] for a in splits["train"])
    train_seqs, train_labels, train_lens = splits["train"]
    n_train = len(train_lens)

    model = build_model(args.attn, args.hidden, args.layers, args.heads,
                        args.dropout, device, dtype)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_attn_params = sum(p.numel() for layer in model.encoder.layers
                        for p in layer.attention.parameters() if p.requires_grad)
    print(f"attn={args.attn} seed={seed} params={n_params} attn_params={n_attn_params} "
          f"dtype={args.dtype} train={n_train}")

    tag = args.tag or args.attn
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"{tag}_s{seed}"
    fd = open(f"{stem}.csv", "w")
    fd.write("epoch,train_loss,train_acc,val_loss,val_acc,val_f1,"
             "test_acc,test_f1,test_above_acc,test_above_f1,train_seconds\n")

    rng = np.random.default_rng(seed)
    history, train_seconds = [], 0.0
    for epoch in range(args.epochs):
        t0 = time.perf_counter()
        order = rng.permutation(n_train)
        ep_loss, ep_tok, ep_correct = 0.0, 0, 0

        for start in range(0, n_train, args.batch_size):
            window = order[start:start + args.batch_size]
            # exact full-batch mean: normalize by the window's real token count
            window_tokens = int((train_labels[window] != PAD_LABEL).sum())
            if window_tokens == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            for micro in range(0, len(window), args.micro_batch):
                idx = window[micro:micro + args.micro_batch]
                batch, label = make_batch(train_seqs, train_labels, train_lens,
                                          idx, device, dtype)
                loss_sum, p, t = forward_loss(model, batch, label, dtype)
                (loss_sum / window_tokens).backward()
                ep_loss += loss_sum.item()
                ep_tok += t.numel()
                ep_correct += ((p > 0.5) == (t > 0.5)).sum().item()
            optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds += time.perf_counter() - t0

        val_loss, val_acc, val_f1 = evaluate(model, splits["val"], device, dtype, args.micro_batch)
        row = dict(epoch=epoch, train_loss=ep_loss / max(ep_tok, 1),
                   train_acc=100.0 * ep_correct / max(ep_tok, 1),
                   val_loss=val_loss, val_acc=val_acc, val_f1=val_f1,
                   test_acc="", test_f1="", test_above_acc="", test_above_f1="")
        last = epoch == args.epochs - 1
        if args.eval_test_every and (epoch % args.eval_test_every == 0 or last):
            _, row["test_acc"], row["test_f1"] = evaluate(
                model, splits["test"], device, dtype, args.micro_batch)
            _, row["test_above_acc"], row["test_above_f1"] = evaluate(
                model, splits["test_above"], device, dtype, args.micro_batch)

        fd.write(",".join(str(row[k]) for k in
                 ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_f1",
                  "test_acc", "test_f1", "test_above_acc", "test_above_f1"])
                 + f",{train_seconds}\n")
        fd.flush()
        history.append(row)
        if epoch % 10 == 0 or last:
            print(f"  ep {epoch:3d} train {row['train_loss']:.4f}/{row['train_acc']:.2f}%  "
                  f"val {val_loss:.4f}/{val_acc:.2f}% f1 {val_f1:.3f}  [{train_seconds:.0f}s]")

    fd.close()
    final = history[-1]
    summary = dict(attn=args.attn, tag=tag, seed=seed, seed_index=args.seed_index,
                   params=n_params, attn_params=n_attn_params, dtype=args.dtype,
                   epochs=args.epochs, batch_size=args.batch_size,
                   micro_batch=args.micro_batch, hidden=args.hidden,
                   layers=args.layers, heads=args.heads, dropout=args.dropout,
                   lr=args.lr, n_train=n_train, train_seconds=train_seconds,
                   best_val_acc=max(h["val_acc"] for h in history), **{
                       f"final_{k}": final[k] for k in
                       ["val_acc", "val_f1", "test_acc", "test_f1",
                        "test_above_acc", "test_above_f1"]})
    Path(f"{stem}.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {stem}.json")


if __name__ == "__main__":
    main()
