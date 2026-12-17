"""Choose ONE object cutoff for all models, on the DEV images only (never the test set).

Step 1, for each of the 6 models (fast, object head only, CPU is fine):
    python predict.py --data <describe-it> --ckpt <best.pt> --name cnn_scratch --split dev --out_dir results
Step 2:
    python pick_threshold.py --data <describe-it> --results results \
        cnn_scratch cnn_pre hybrid_scratch hybrid_pre vit_scratch vit_pre
Step 3: use the printed cutoff for every model on the TEST set:
    python eval.py --data <describe-it> --thr <cutoff> results/cnn_scratch.jsonl ...

Criterion: object-position F1 (the 80 x 3 (object, left/center/right) decisions the model makes),
micro-averaged over the 1000 DEV images. The shared cutoff maximizes the mean F1 over the models.
"""
import argparse, json, os
import numpy as np


def f1(pred, gt):
    tp = (pred & gt).sum(); fp = (pred & ~gt).sum(); fn = (~pred & gt).sum()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return float(2 * p * r / max(p + r, 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None, help="where to save the choice (default <results>/dev_threshold.json)")
    ap.add_argument("models", nargs="+", help="model names used with predict.py --split dev")
    args = ap.parse_args()

    sp = os.path.join(args.data, "splits")
    row_of = {int(i): r for r, i in enumerate(json.load(open(os.path.join(sp, "val_ids.json"))))}
    gt_all = np.load(os.path.join(sp, "objpos_val.npy")).astype(bool)
    grid = np.round(np.arange(0.05, 0.951, 0.05), 2)

    curves = {}
    for name in args.models:
        probs = np.load(os.path.join(args.results, f"{name}_dev_objprobs.npy"))
        ids = json.load(open(os.path.join(args.results, f"{name}_dev_ids.json")))
        gt = gt_all[[row_of[i] for i in ids]]
        curves[name] = np.array([f1(probs >= t, gt) for t in grid])

    mean = np.mean(list(curves.values()), axis=0)
    best = float(grid[int(mean.argmax())])

    print("DEV object-position F1 by cutoff")
    print("cutoff  " + "  ".join(f"{n[:14]:>14}" for n in curves) + "      mean")
    for k, t in enumerate(grid):
        mark = "  <- chosen" if t == best else ""
        print(f"{t:6.2f}  " + "  ".join(f"{curves[n][k]:14.3f}" for n in curves) + f"  {mean[k]:8.3f}{mark}")
    per_model = {n: float(grid[int(c.argmax())]) for n, c in curves.items()}
    print(f"\nshared cutoff = {best}  (each model's own best on DEV: {per_model})")

    out = args.out or os.path.join(args.results, "dev_threshold.json")
    json.dump({"shared_cutoff": best, "criterion": "objpos micro-F1 on 1000 DEV images",
               "per_model_best": per_model,
               "dev_f1_at_shared": {n: float(c[int(mean.argmax())]) for n, c in curves.items()}},
              open(out, "w"), indent=2)
    print("saved ->", out)


if __name__ == "__main__":
    main()
