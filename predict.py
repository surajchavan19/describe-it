"""Generate test-set predictions with a trained Describe-It model (Omkar).

    python predict.py --data /content/describe-it --ckpt runs/cnn_scratch/best.pt --name cnn_scratch
    python predict.py ... --limit 500        # quicker partial run

Writes, in --out_dir (default results/):
    <name>.jsonl         one line per TEST image: {"image_id", "caption", "objects": [[name, "left|center|right"], ...]}
    <name>_objprobs.npy  (N, 80, 3) sigmoid probabilities, rows in the same order as the jsonl
"""
import argparse, json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import decode_tokens  # noqa: E402
from train import build_model, dev_ids, to_device  # noqa: E402

POS = ["left", "center", "right"]


def objects_from_probs(probs, names, thr=0.5):
    """(80,3) probabilities -> [[name, position], ...], sorted by confidence."""
    out = []
    for c, p in sorted(((c, p) for c in range(probs.shape[0]) for p in range(3)),
                       key=lambda cp: -probs[cp[0], cp[1]]):
        if probs[c, p] >= thr:
            out.append([names[c], POS[p]])
    return out


def load_names(data_root):
    """categories.json = {"cat2idx": {coco_id: idx}, "names": {coco_id: name}} -> list of 80 names by index."""
    with open(os.path.join(data_root, "splits", "categories.json")) as f:
        cats = json.load(f)
    names = [None] * len(cats["cat2idx"])
    for coco_id, idx in cats["cat2idx"].items():
        names[idx] = cats["names"][coco_id]
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True, help="e.g. cnn_scratch, cnn_pre, vit_pre")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many test images (0 = all 4000)")
    ap.add_argument("--thr", type=float, default=0.5, help="object probability threshold")
    ap.add_argument("--split", choices=["test", "dev"], default="test",
                    help="dev = object probabilities on the 1000 DEV images only (for choosing the cutoff)")
    args = ap.parse_args()

    sys.path.insert(0, args.data)
    from dataloader import make_loader
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with open(os.path.join(args.data, "splits", "vocab.json")) as f:
        itos = json.load(f)["itos"]
    names = load_names(args.data)

    ck = torch.load(args.ckpt, map_location=dev)
    # weights come from the checkpoint; only the pretrained ViT needs its own wrapper class
    # (ViTPretrained re-normalizes inputs to mean/std 0.5)
    vit_pre = ck["encoder"] == "vit" and ck["pretrained"]
    model = build_model(ck["encoder"], vit_pre, ck["vocab_size"])
    model.load_state_dict(ck["model"])
    model.to(dev).eval()

    skip = dev_ids(args.data)  # never report on the DEV images used for early stopping
    os.makedirs(args.out_dir, exist_ok=True)

    if args.split == "dev":
        # object head only (no captions): fast, works on CPU too
        ids, probs_all = [], []
        with torch.no_grad():
            for batch in make_loader(args.data, "val", batch_size=args.batch):
                mask = torch.tensor([int(i) in skip for i in batch[4]])
                if not mask.any():
                    continue
                img = batch[0][mask].to(dev)
                _, obj_logits = model.encode(img)
                probs_all.append(torch.sigmoid(obj_logits.float()).cpu().numpy())
                ids += [int(i) for i in batch[4][mask].tolist()]
                print(f"  {len(ids)} DEV images", flush=True)
        np.save(os.path.join(args.out_dir, f"{args.name}_dev_objprobs.npy"), np.concatenate(probs_all))
        json.dump(ids, open(os.path.join(args.out_dir, f"{args.name}_dev_ids.json"), "w"))
        print(f"wrote {args.name}_dev_objprobs.npy ({len(ids)} DEV images)")
        return
    jpath = os.path.join(args.out_dir, f"{args.name}.jsonl")
    all_probs, n, t_gen = [], 0, 0.0
    with open(jpath, "w") as f:
        for batch in make_loader(args.data, "val", batch_size=args.batch):
            mask = torch.tensor([int(i) not in skip for i in batch[4]])
            if not mask.any():
                continue
            batch = to_device(tuple(x[mask] for x in batch), dev)
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            tokens, probs = model.generate(batch[0])
            if dev == "cuda":
                torch.cuda.synchronize()
            t_gen += time.time() - t0
            probs = probs.float().cpu().numpy()
            for i, img_id in enumerate(batch[4].tolist()):
                f.write(json.dumps({"image_id": int(img_id), "caption": decode_tokens(tokens[i], itos),
                                    "objects": objects_from_probs(probs[i], names, args.thr)}) + "\n")
            all_probs.append(probs)
            n += len(tokens)
            print(f"  {n} images", flush=True)
            if args.limit and n >= args.limit:
                break
    np.save(os.path.join(args.out_dir, f"{args.name}_objprobs.npy"), np.concatenate(all_probs))
    print(f"wrote {jpath} ({n} images) | generation {1000 * t_gen / max(n, 1):.1f} ms/image (beam 3)")


if __name__ == "__main__":
    main()
