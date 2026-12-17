"""Grad-CAM for the CNN encoder (Omkar): where does the ResNet look?

For each test image and each CNN model it shows:
  1. the image and the model's generated description
  2. Grad-CAM for the OBJECT HEAD, for one object that is really in the image
  3. Grad-CAM for the CAPTION, for the first object word the model wrote (e.g. "laptop")
Grad-CAM uses the last ResNet stage (layer4, 7x7 grid), upsampled to 224x224.

    python gradcam.py --data /content/describe-it \
        --ckpts /content/drive/MyDrive/omkar-runs/cnn_scratch/best.pt /content/drive/MyDrive/omkar-runs/cnn_pre30/best.pt \
        --names "CNN scratch" "CNN pretrained" --n 6 --out gradcam
Works on CPU (a few seconds per image). Uses TEST images only (never DEV).
"""
import argparse, importlib, json, os, random, sys, textwrap
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import BOS, decode_tokens  # noqa: E402
from train import build_model, dev_ids  # noqa: E402
ev = importlib.import_module("eval")  # our eval.py (synonym lists)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_cnn(path, dev):
    ck = torch.load(path, map_location=dev)
    assert ck["encoder"] == "cnn", "Grad-CAM here is for the CNN encoder"
    m = build_model("cnn", False, ck["vocab_size"])
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()


def grad_cam(model, x, target_fn):
    """target_fn(model, x) -> scalar. Returns a (224,224) map in [0,1]."""
    store = {}

    def hook(_mod, _inp, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    h = model.encoder.layer4.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            target_fn(model, x).backward()
    finally:
        h.remove()
    a, g = store["a"][0].detach(), store["g"][0]           # (512,7,7)
    cam = F.relu((g.mean((1, 2))[:, None, None] * a).sum(0))
    cam = cam / (cam.max() + 1e-8)
    cam = F.interpolate(cam[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    return cam.cpu().numpy()


def object_word_index(tokens, itos, word2cat, prefer=None):
    """Position of the first caption word naming a COCO object (prefer the given category)."""
    hits = [(k, word2cat[ev._singular(itos[t])]) for k, t in enumerate(tokens)
            if ev._singular(itos[t]) in word2cat]
    for k, c in hits:
        if c == prefer:
            return k
    return hits[0][0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--n", type=int, default=6, help="number of random test images")
    ap.add_argument("--ids", nargs="*", type=int, default=None, help="specific COCO val image ids instead")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="gradcam")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sp = os.path.join(args.data, "splits")
    itos = json.load(open(os.path.join(sp, "vocab.json")))["itos"]
    cats = json.load(open(os.path.join(sp, "categories.json")))
    names = [None] * len(cats["cat2idx"])
    for coco_id, idx in cats["cat2idx"].items():
        names[idx] = cats["names"][coco_id]
    word2cat = {}
    for idx, name in enumerate(names):
        for syn in ev.SYNONYMS.get(name, [name]):
            if " " not in syn:
                word2cat[ev._singular(syn)] = idx

    val_ids = json.load(open(os.path.join(sp, "val_ids.json")))
    images = np.load(os.path.join(sp, "images_val.npy"), mmap_mode="r")
    gt_all = np.load(os.path.join(sp, "objpos_val.npy")).astype(bool)
    skip = dev_ids(args.data)
    rows = {int(i): r for r, i in enumerate(val_ids)}
    if args.ids:
        chosen = args.ids
    else:
        pool = [int(i) for i in val_ids if int(i) not in skip and gt_all[rows[int(i)]].any()]
        chosen = random.Random(args.seed).sample(pool, args.n)

    models = [load_cnn(p, dev) for p in args.ckpts]
    labels = args.names or [os.path.basename(os.path.dirname(p)) for p in args.ckpts]
    os.makedirs(args.out, exist_ok=True)

    for img_id in chosen:
        r = rows[img_id]
        img = np.array(images[r])                                         # (224,224,3) uint8
        x = ((torch.from_numpy(img).permute(2, 0, 1).float() / 255 - MEAN) / STD)[None].to(dev)
        gt_cats = np.where(gt_all[r].any(1))[0]
        with torch.no_grad():
            first_probs = torch.sigmoid(models[0].encode(x)[1])[0].max(1).values.cpu().numpy()
        target = int(gt_cats[np.argmax(first_probs[gt_cats])])           # a real object in the image

        fig, axes = plt.subplots(len(models), 3, figsize=(12, 5.0 * len(models)), squeeze=False)
        for row, (m, label) in enumerate(zip(models, labels)):
            with torch.no_grad():
                tokens, probs = m.generate(x)
            tokens = tokens[0]
            caption = decode_tokens(tokens, itos)
            p_obj = float(probs[0, target].max())
            cam_obj = grad_cam(m, x, lambda mm, xx: mm.encode(xx)[1][0, target].sum())

            ax = axes[row]
            ax[0].imshow(img); ax[0].set_title(label, fontsize=11, fontweight="bold")
            ax[0].set_xlabel("\n".join(textwrap.wrap(caption, 55)[:6]), fontsize=8)
            ax[1].imshow(img); ax[1].imshow(cam_obj, cmap="jet", alpha=0.45)
            ax[1].set_title(f"object head: '{names[target]}' (p={p_obj:.2f})", fontsize=10)

            k = object_word_index(tokens, itos, word2cat, prefer=target)
            if k is not None:
                seq = torch.tensor([[BOS] + tokens], device=dev)
                cam_word = grad_cam(m, x, lambda mm, xx: mm.decoder(seq, mm.encode(xx)[0])[0, k, tokens[k]])
                ax[2].imshow(img); ax[2].imshow(cam_word, cmap="jet", alpha=0.45)
                ax[2].set_title(f"caption word: '{itos[tokens[k]]}'", fontsize=10)
            else:
                ax[2].imshow(img); ax[2].set_title("no object word in caption", fontsize=10)
            for a in ax:
                a.set_xticks([]); a.set_yticks([])
        fig.suptitle(f"COCO val image {img_id}", fontsize=12)
        fig.tight_layout(h_pad=4.0)
        path = os.path.join(args.out, f"gradcam_{img_id}.png")
        fig.savefig(path, dpi=130); plt.close(fig)
        print("saved", path)


if __name__ == "__main__":
    main()
