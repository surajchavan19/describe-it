"""Shared training loop for Describe-It (Omkar). Works for all 3 encoders x 2 versions.

Examples (Colab, after copying splits/ to local disk as the data notes say):
    # 1) sanity check: overfit 100 images (loss should fall close to 0)
    python train.py --data /content/describe-it --encoder cnn --overfit 100 --epochs 150
    # 2) full runs
    python train.py --data /content/describe-it --encoder cnn --epochs 30 --out runs/cnn_scratch
    python train.py --data /content/describe-it --encoder cnn --pretrained --epochs 12 --out runs/cnn_pre
    # resume after a Colab disconnect
    python train.py ... --resume runs/cnn_scratch/last.pt

Encoders: cnn (Omkar), hybrid (Suraj, hybrid_encoder.py), vit (Gauransh, vit_encoder.py).

Validation / test split of COCO val2017 (5000 images):
    the first 1000 val ids (sorted)  -> DEV: early stopping + model selection
    the other 4000                   -> TEST: predict.py / eval.py only (never used in training)
"""
import argparse, csv, json, math, os, random, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import DescribeIt, compute_loss, count_params  # noqa: E402

N_DEV = 1000


# ----------------------------------------------------------------------------- encoders
def build_encoder(name, pretrained):
    """Returns (encoder, d_enc, pool). Add or fix entries here if an encoder's constructor differs."""
    if name == "cnn":
        from resnet_encoder import ResNet18Encoder
        enc = ResNet18Encoder.from_pretrained() if pretrained else ResNet18Encoder()
        return enc, 512, "mean"
    if name == "hybrid":
        # Suraj: hybrid_encoder.py should expose HybridEncoder(pretrained_stem: bool) with .out_dim
        from hybrid_encoder import HybridEncoder
        enc = HybridEncoder(pretrained_stem=pretrained)
        return enc, enc.out_dim, "mean"
    if name == "vit":
        from vit_encoder import ViTTiny
        if not pretrained:
            return ViTTiny(), 192, "cls"
        try:
            from vit_encoder import ViTPretrained  # use Gauransh's wrapper if he adds one
            return ViTPretrained(), 192, "cls"
        except ImportError:
            return ViTPretrainedFallback(), 192, "cls"
    raise ValueError(name)


class ViTPretrainedFallback(torch.nn.Module):
    """ViTTiny + timm vit_tiny_patch16_224 ImageNet weights.
    The dataloader normalizes with ImageNet mean/std, but these timm weights expect mean=std=0.5,
    so inputs are re-normalized here first. Needs: pip install timm"""

    def __init__(self):
        super().__init__()
        import timm
        from vit_encoder import ViTTiny
        self.vit = ViTTiny()
        sd = timm.create_model("vit_tiny_patch16_224", pretrained=True).state_dict()
        missing, unexpected = self.vit.load_state_dict(sd, strict=False)
        unexpected = [k for k in unexpected if not k.startswith("head")]
        assert not missing and not unexpected, f"weight mismatch: {missing} {unexpected}"
        self.register_buffer("in_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("in_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = x * self.in_std + self.in_mean      # back to [0, 1]
        return self.vit((x - 0.5) / 0.5)        # timm normalization


def build_model(encoder_name, pretrained, vocab_size):
    enc, d_enc, pool = build_encoder(encoder_name, pretrained)
    return DescribeIt(enc, d_enc, vocab_size, pool=pool)


# ----------------------------------------------------------------------------- utils
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def to_device(batch, dev):
    img, cap, n, obj, ids = batch
    return (img.to(dev, non_blocking=True), cap.to(dev, non_blocking=True), n,
            obj.to(dev, non_blocking=True), ids)


def dev_ids(data_root):
    with open(os.path.join(data_root, "splits", "val_ids.json")) as f:
        return set(sorted(json.load(f))[:N_DEV])


def cosine_lr(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


@torch.no_grad()
def evaluate_loss(model, loader, keep_ids, dev, amp):
    """Mean loss over DEV images only."""
    model.eval()
    tot = {"loss": 0.0, "cap": 0.0, "obj": 0.0}
    n = 0
    for batch in loader:
        ids = batch[4]
        mask = torch.tensor([int(i) in keep_ids for i in ids])
        if not mask.any():
            continue
        if not mask.all():
            batch = tuple(x[mask] for x in batch)
        batch = to_device(batch, dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss, parts = compute_loss(model, batch)
        b = batch[0].size(0)
        tot["loss"] += loss.item() * b; tot["cap"] += parts["cap"] * b; tot["obj"] += parts["obj"] * b
        n += b
    model.train()
    return {k: v / max(n, 1) for k, v in tot.items()}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to describe-it/ (with splits/ and dataloader.py)")
    ap.add_argument("--encoder", choices=["cnn", "hybrid", "vit"], required=True)
    ap.add_argument("--pretrained", action="store_true", help="ImageNet-initialized encoder")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4, help="decoder / head LR (and encoder LR from scratch)")
    ap.add_argument("--enc_lr_mult", type=float, default=0.1, help="encoder LR multiplier when --pretrained")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500, help="linear warmup steps before cosine")
    ap.add_argument("--patience", type=int, default=3, help="early stopping on DEV loss")
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--overfit", type=int, default=0, help="train on this many images only (sanity check)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    sys.path.insert(0, args.data)
    from dataloader import make_loader
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda" and not args.no_amp
    tag = f"{args.encoder}_{'pre' if args.pretrained else 'scratch'}"
    out = args.out or os.path.join("runs", tag + ("_overfit" if args.overfit else ""))
    os.makedirs(out, exist_ok=True)

    with open(os.path.join(args.data, "splits", "vocab.json")) as f:
        vocab = json.load(f)
    vocab_size = len(vocab["itos"])

    model = build_model(args.encoder, args.pretrained, vocab_size).to(dev)
    print(f"[{tag}] params: total {count_params(model):.2f}M | encoder {count_params(model.encoder):.2f}M"
          f" | decoder {count_params(model.decoder):.2f}M | obj head {count_params(model.obj_head):.2f}M")

    # pretrained encoder gets a smaller LR so ImageNet features are not wiped out early
    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    enc_lr = args.lr * (args.enc_lr_mult if args.pretrained else 1.0)
    groups = [{"params": enc_params, "base_lr": enc_lr}, {"params": rest, "base_lr": args.lr}]
    opt = torch.optim.AdamW([{"params": g["params"], "lr": g["base_lr"]} for g in groups], weight_decay=args.wd)
    for pg, g in zip(opt.param_groups, groups):
        pg["base_lr"] = g["base_lr"]
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    # data
    if args.overfit:
        # cache the first `overfit` training images once; reuse the same tensors every epoch
        tmp = make_loader(args.data, "train", batch_size=min(50, args.overfit))
        cached, seen = [], 0
        for batch in tmp:
            cached.append(batch); seen += batch[0].size(0)
            if seen >= args.overfit:
                break
        train_batches = lambda: cached  # noqa: E731
        steps_per_epoch = len(cached)
        val_loader, keep = None, None
        args.warmup = min(args.warmup, 20)
    else:
        train_loader = make_loader(args.data, "train", batch_size=args.batch)
        train_batches = lambda: train_loader  # noqa: E731
        steps_per_epoch = len(train_loader)
        val_loader = make_loader(args.data, "val", batch_size=args.batch)
        keep = dev_ids(args.data)
    total_steps = steps_per_epoch * args.epochs

    start_epoch, step, best, bad = 0, 0, float("inf"), 0
    if args.resume:
        ck = torch.load(args.resume, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, step, best, bad = ck["epoch"] + 1, ck["step"], ck["best"], ck["bad"]
        print(f"resumed from epoch {ck['epoch']}")

    log_path = os.path.join(out, "history.csv")
    new_log = not (args.resume and os.path.exists(log_path))
    logf = open(log_path, "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["epoch", "train_loss", "train_cap", "train_obj", "dev_loss", "dev_cap", "dev_obj",
                      "epoch_sec", "lr"])
    t_start = time.time()

    model.train()
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        run = {"loss": 0.0, "cap": 0.0, "obj": 0.0}
        nb = 0
        for batch in train_batches():
            batch = to_device(batch, dev)
            for pg in opt.param_groups:
                pg["lr"] = cosine_lr(step, total_steps, args.warmup, pg["base_lr"])
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss, parts = compute_loss(model, batch, label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            run["loss"] += loss.item(); run["cap"] += parts["cap"]; run["obj"] += parts["obj"]
            nb += 1; step += 1
            if step % 100 == 0:
                print(f"  ep {epoch} step {step}/{total_steps} loss {loss.item():.3f} "
                      f"(cap {parts['cap']:.3f} obj {parts['obj']:.4f})", flush=True)
        tr = {k: v / max(nb, 1) for k, v in run.items()}
        dv = evaluate_loss(model, val_loader, keep, dev, amp) if val_loader else {"loss": tr["loss"], "cap": tr["cap"], "obj": tr["obj"]}
        sec = time.time() - t0
        lr_now = opt.param_groups[-1]["lr"]
        log.writerow([epoch, tr["loss"], tr["cap"], tr["obj"], dv["loss"], dv["cap"], dv["obj"], sec, lr_now])
        logf.flush()
        print(f"[{tag}] epoch {epoch}: train {tr['loss']:.3f} | dev {dv['loss']:.3f} "
              f"(cap {dv['cap']:.3f}) | {sec:.0f}s", flush=True)

        improved = dv["loss"] < best
        if improved:
            best, bad = dv["loss"], 0
            torch.save({"model": model.state_dict(), "encoder": args.encoder, "pretrained": args.pretrained,
                        "vocab_size": vocab_size, "epoch": epoch, "dev_loss": best}, os.path.join(out, "best.pt"))
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "step": step, "best": best, "bad": bad}, os.path.join(out, "last.pt"))
        if not args.overfit and bad >= args.patience:
            print(f"early stopping at epoch {epoch} (best dev loss {best:.3f})")
            break

    logf.close()
    info = {"tag": tag, "params_M": count_params(model), "train_minutes": (time.time() - t_start) / 60,
            "best_dev_loss": best, "epochs_run": epoch + 1}
    with open(os.path.join(out, "train_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(info)


if __name__ == "__main__":
    main()
