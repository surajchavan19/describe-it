"""Describe-It inference: one image in -> accessibility description out.

Needs in the same folder: model.py, resnet_encoder.py, train.py  (+ vit_encoder.py / hybrid_encoder.py for those models)
plus vocab.json and categories.json (from describe-it/splits) and a checkpoint (best.pt).

Command line:
    python describe_it_infer.py --ckpt cnn_pre30/best.pt --splits /content/describe-it/splits photo.jpg

From Python (e.g. inside a web app, bot or notebook):
    from describe_it_infer import Describer
    d = Describer("cnn_pre30/best.pt", "/content/describe-it/splits")
    out = d.describe("photo.jpg")      # path, PIL.Image or numpy array
    print(out["text"])
"""
import argparse, json, os, sys
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import decode_tokens          # noqa: E402
from train import build_model            # noqa: E402

POS_WORDS = {"left": "on the left", "center": "in the center", "right": "on the right"}
POS = ["left", "center", "right"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class Describer:
    def __init__(self, ckpt_path, splits_dir, device=None, obj_threshold=0.3):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.thr = obj_threshold
        self.itos = json.load(open(os.path.join(splits_dir, "vocab.json")))["itos"]
        cats = json.load(open(os.path.join(splits_dir, "categories.json")))
        self.names = [None] * len(cats["cat2idx"])
        for coco_id, idx in cats["cat2idx"].items():
            self.names[idx] = cats["names"][coco_id]
        ck = torch.load(ckpt_path, map_location=self.dev)
        vit_pre = ck["encoder"] == "vit" and ck["pretrained"]
        self.model = build_model(ck["encoder"], vit_pre, ck["vocab_size"])
        self.model.load_state_dict(ck["model"])
        self.model.to(self.dev).eval()

    def preprocess(self, image):
        """Same as training: squash to 224x224 (no crop), scale to [0,1], ImageNet normalization."""
        if isinstance(image, str):
            image = Image.open(image)
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        image = image.convert("RGB").resize((224, 224), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0
        return ((x - MEAN) / STD).unsqueeze(0).to(self.dev)

    @torch.no_grad()
    def describe(self, image):
        tokens, probs = self.model.generate(self.preprocess(image))
        caption = decode_tokens(tokens[0], self.itos)
        probs = probs[0].float().cpu().numpy()                  # (80, 3)
        objects = {}
        for c in range(probs.shape[0]):
            places = [POS[p] for p in range(3) if probs[c, p] >= self.thr]
            if places:
                objects[self.names[c]] = (places, float(probs[c].max()))
        objects = dict(sorted(objects.items(), key=lambda kv: -kv[1][1]))
        return {"caption": caption,
                "objects": {k: v[0] for k, v in objects.items()},
                "text": self.to_text(caption, objects)}

    @staticmethod
    def to_text(caption, objects):
        """Readable description: summary sentence(s), then objects and where they are."""
        sentences = [s.strip() for s in caption.split(".") if s.strip()]
        summary = ". ".join(s[0].upper() + s[1:] for s in sentences) + "."
        if not objects:
            return f"Summary: {summary}"
        parts = []
        for name, (places, _) in objects.items():
            where = " and ".join(POS_WORDS[p] for p in places)
            parts.append(f"a {name} {where}")
        return f"Summary: {summary}\nObjects: " + "; ".join(parts) + "."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--splits", required=True, help="folder with vocab.json and categories.json")
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()
    d = Describer(args.ckpt, args.splits, obj_threshold=args.thr)
    for path in args.images:
        print(f"--- {path}\n{d.describe(path)['text']}\n")


if __name__ == "__main__":
    main()
