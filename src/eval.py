"""Evaluation for Describe-It (Omkar). Same script for all 6 models.

    python eval.py --data /content/describe-it results/cnn_scratch.jsonl results/cnn_pre.jsonl ...

For each predictions file (from predict.py) it reports:
  caption : BLEU-4, METEOR, CIDEr (pycocoevalcap; METEOR needs Java, skipped if missing)
  length  : avg words, unique words used, repeated-trigram rate
  objects : presence precision/recall/F1 and mAP, position-level F1, position accuracy
            (needs <name>_objprobs.npy next to the jsonl)
  halluc. : CHAIR-i (share of mentioned COCO objects not in the image) and
            CHAIR-s (share of captions with at least one such object)
Writes <name>_metrics.json next to each file and results/summary.csv with one row per model.

Install once:  pip install pycocoevalcap
"""
import argparse, csv, json, os, re
import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9']+|[.,!?;:]")
PUNCT = set(".,!?;:")

# words that count as a mention of each COCO category (plurals handled automatically)
SYNONYMS = {
    "person": ["person", "people", "man", "men", "woman", "women", "boy", "girl", "child", "children",
               "kid", "kids", "lady", "ladies", "guy", "player", "baby", "persons", "human"],
    "bicycle": ["bicycle", "bike", "cycle"], "car": ["car", "cars", "taxi", "jeep"],
    "motorcycle": ["motorcycle", "motorbike", "scooter"], "airplane": ["airplane", "aeroplane", "plane", "jet", "aircraft"],
    "bus": ["bus", "buses"], "train": ["train", "locomotive"], "truck": ["truck", "lorry"],
    "boat": ["boat", "ship", "yacht", "canoe", "kayak"], "traffic light": ["traffic light", "traffic signal"],
    "fire hydrant": ["fire hydrant", "hydrant"], "stop sign": ["stop sign"], "parking meter": ["parking meter"],
    "bench": ["bench"], "bird": ["bird", "pigeon", "duck", "seagull"], "cat": ["cat", "kitten"],
    "dog": ["dog", "puppy"], "horse": ["horse", "pony"], "sheep": ["sheep", "lamb"], "cow": ["cow", "cattle", "bull", "calf"],
    "elephant": ["elephant"], "bear": ["bear"], "zebra": ["zebra"], "giraffe": ["giraffe"],
    "backpack": ["backpack"], "umbrella": ["umbrella"], "handbag": ["handbag", "purse"], "tie": ["tie"],
    "suitcase": ["suitcase", "luggage"], "frisbee": ["frisbee"], "skis": ["ski", "skis"], "snowboard": ["snowboard"],
    "sports ball": ["ball", "football", "basketball", "soccer ball", "tennis ball"], "kite": ["kite"],
    "baseball bat": ["baseball bat", "bat"], "baseball glove": ["baseball glove", "glove"],
    "skateboard": ["skateboard"], "surfboard": ["surfboard"], "tennis racket": ["tennis racket", "racket"],
    "bottle": ["bottle"], "wine glass": ["wine glass"], "cup": ["cup", "mug"], "fork": ["fork"],
    "knife": ["knife", "knives"], "spoon": ["spoon"], "bowl": ["bowl"], "banana": ["banana"], "apple": ["apple"],
    "sandwich": ["sandwich", "burger"], "orange": ["oranges"], "broccoli": ["broccoli"], "carrot": ["carrot"],
    "hot dog": ["hot dog"], "pizza": ["pizza"], "donut": ["donut", "doughnut"], "cake": ["cake", "cupcake"],
    "chair": ["chair", "stool"], "couch": ["couch", "sofa"], "potted plant": ["potted plant", "plant", "houseplant"],
    "bed": ["bed"], "dining table": ["dining table", "table"], "toilet": ["toilet"],
    "tv": ["tv", "television", "monitor", "screen"], "laptop": ["laptop"], "mouse": ["mouse"],
    "remote": ["remote"], "keyboard": ["keyboard"], "cell phone": ["cell phone", "phone", "mobile", "smartphone"],
    "microwave": ["microwave"], "oven": ["oven", "stove"], "toaster": ["toaster"], "sink": ["sink"],
    "refrigerator": ["refrigerator", "fridge"], "book": ["book"], "clock": ["clock"], "vase": ["vase"],
    "scissors": ["scissors"], "teddy bear": ["teddy bear", "teddy"], "hair drier": ["hair drier", "hair dryer"],
    "toothbrush": ["toothbrush"],
}
# note: "orange" alone is ambiguous (color), so only "oranges" counts; "bear" inside "teddy bear" is handled
# by matching longer phrases first.


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def words(text):
    return [t for t in tokenize(text) if t not in PUNCT]


def _singular(w):
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("es") and w[:-2].endswith(("ch", "sh", "x", "ss")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def build_phrase_table(names):
    """phrase (tuple of singular words) -> category index; longest phrases matched first."""
    table = {}
    for idx, name in enumerate(names):
        for syn in SYNONYMS.get(name, [name]):
            table[tuple(_singular(w) for w in syn.split())] = idx
    return sorted(table.items(), key=lambda kv: -len(kv[0]))


def mentioned_categories(text, phrase_table):
    toks = [_singular(w) for w in words(text)]
    used = [False] * len(toks)
    found = []
    for phrase, idx in phrase_table:
        L = len(phrase)
        for i in range(len(toks) - L + 1):
            if not any(used[i:i + L]) and tuple(toks[i:i + L]) == phrase:
                found.append(idx)
                for j in range(i, i + L):
                    used[j] = True
    return found


# ----------------------------------------------------------------------------- metrics
def caption_metrics(preds, refs, meteor=True):
    """preds/refs: {id: text}. Uses our own tokenizer (same as training), so no Java needed except METEOR."""
    gts = {i: [" ".join(words(refs[i]))] for i in preds}
    res = {i: [" ".join(words(preds[i])) or "empty"] for i in preds}
    out = {}
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.cider.cider import Cider
        out["BLEU-4"] = Bleu(4).compute_score(gts, res, verbose=0)[0][3]
        out["CIDEr"] = Cider().compute_score(gts, res)[0]
    except ImportError:
        print("pycocoevalcap not installed: pip install pycocoevalcap")
    if not meteor:
        return out
    try:
        from pycocoevalcap.meteor.meteor import Meteor
        out["METEOR"] = Meteor().compute_score(gts, res)[0]
    except Exception as e:  # usually missing Java
        print("METEOR skipped:", e)
    return out


def length_metrics(preds):
    lens, vocab, rep, tri_total = [], set(), 0, 0
    for text in preds.values():
        w = words(text)
        lens.append(len(w)); vocab.update(w)
        tris = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
        tri_total += len(tris); rep += len(tris) - len(set(tris))
    return {"avg_words": float(np.mean(lens)), "unique_words": len(vocab),
            "repeated_trigram_rate": rep / max(tri_total, 1)}


def average_precision(scores, labels):
    order = np.argsort(-scores)
    labels = labels[order]
    if labels.sum() == 0:
        return None
    tp = np.cumsum(labels)
    precision = tp / np.arange(1, len(labels) + 1)
    return float((precision * labels).sum() / labels.sum())


def object_metrics(probs, gt, thr=0.5):
    """probs (N,80,3) float, gt (N,80,3) {0,1}."""
    gt = gt.astype(bool)
    pres_p, pres_g = probs.max(2), gt.any(2)
    pred = pres_p >= thr

    def prf(p, g):
        tp = (p & g).sum(); fp = (p & ~g).sum(); fn = (~p & g).sum()
        P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
        return float(P), float(R), float(2 * P * R / max(P + R, 1e-9))

    P, R, F = prf(pred, pres_g)
    aps = [a for a in (average_precision(pres_p[:, c], pres_g[:, c].astype(float)) for c in range(gt.shape[1]))
           if a is not None]
    _, _, Fpos = prf(probs >= thr, gt)
    both = pred & pres_g                                     # objects found and really present
    best_pos = probs.argmax(2)                               # (N,80)
    hit = np.take_along_axis(gt, best_pos[..., None], 2)[..., 0]
    pos_acc = float(hit[both].mean()) if both.any() else 0.0
    return {"obj_precision": P, "obj_recall": R, "obj_F1": F, "obj_mAP": float(np.mean(aps)),
            "objpos_F1": Fpos, "position_accuracy": pos_acc}


def hallucination_metrics(preds, gt_presence, phrase_table):
    """gt_presence: {id: set(category idx)}. Only COCO-80 objects can be checked."""
    mentions = halluc = caps_h = caps_with_mentions = 0
    for i, text in preds.items():
        found = set(mentioned_categories(text, phrase_table))
        bad = [c for c in found if c not in gt_presence[i]]
        mentions += len(found); halluc += len(bad)
        caps_with_mentions += bool(found); caps_h += bool(bad)
    return {"CHAIR_i": halluc / max(mentions, 1), "CHAIR_s": caps_h / max(len(preds), 1),
            "objects_mentioned_per_caption": mentions / max(len(preds), 1)}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--summary", default="results/summary.csv")
    ap.add_argument("--no_meteor", action="store_true", help="skip METEOR (Java tool can fail or hang)")
    ap.add_argument("preds", nargs="+", help="predictions .jsonl files from predict.py")
    args = ap.parse_args()

    sp = os.path.join(args.data, "splits")
    refs = {int(k): v for k, v in json.load(open(os.path.join(sp, "captions.json")))["val"].items()}
    val_ids = json.load(open(os.path.join(sp, "val_ids.json")))
    row_of = {int(i): r for r, i in enumerate(val_ids)}
    gt_all = np.load(os.path.join(sp, "objpos_val.npy"))
    cats = json.load(open(os.path.join(sp, "categories.json")))
    names = [None] * len(cats["cat2idx"])               # index 0..79 -> name
    for coco_id, idx in cats["cat2idx"].items():
        names[idx] = cats["names"][coco_id]
    table = build_phrase_table(names)

    rows = []
    for path in args.preds:
        name = os.path.splitext(os.path.basename(path))[0]
        lines = [json.loads(l) for l in open(path)]
        ids = [int(l["image_id"]) for l in lines]
        preds = {i: l["caption"] for i, l in zip(ids, lines)}
        gt = gt_all[[row_of[i] for i in ids]]
        gt_presence = {i: set(np.where(gt[k].any(1))[0].tolist()) for k, i in enumerate(ids)}

        m = {"model": name, "n_images": len(ids)}
        m.update(caption_metrics(preds, refs, meteor=not args.no_meteor))
        m.update(length_metrics(preds))
        ppath = os.path.join(os.path.dirname(path), f"{name}_objprobs.npy")
        if os.path.exists(ppath):
            m.update(object_metrics(np.load(ppath)[:len(ids)], gt, args.thr))
        m.update(hallucination_metrics(preds, gt_presence, table))
        json.dump(m, open(os.path.join(os.path.dirname(path), f"{name}_metrics.json"), "w"), indent=2)
        print(json.dumps(m, indent=2))
        rows.append(m)

    os.makedirs(os.path.dirname(args.summary) or ".", exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.summary, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("summary ->", args.summary)


if __name__ == "__main__":
    main()
