# Describe-It Streamlit app

Upload or take a photo and get a description (summary + objects with left/center/right)
from the trained models. Runs on a laptop CPU, a few seconds per model.

## 1. Make the folder

```
describe-it-app/
  app.py
  requirements.txt
  code/
    model.py  train.py  describe_it_infer.py  resnet_encoder.py  vit_encoder.py   <- Drive describe-it/3_code/
    hybrid_encoder.py                                                           <- this zip
  splits/
    vocab.json  categories.json                                                 <- Drive describe-it/splits/ (only these 2)
  models/
    vit_pre/best.pt          <- Drive describe-it/vit_pre/best.pt
    vit_scratch/best.pt      <- Drive describe-it/vit_scratch/best.pt
    cnn_pre/best.pt          <- Drive describe-it/cnn_pre/best.pt
    cnn_scratch/best.pt      <- Drive describe-it/cnn_scratch/best.pt
    hybrid_pre_v2/best.pt    <- Drive describe-it/hybrid_results/runs/hybrid_pre_v2/best.pt
    hybrid_scratch/best.pt   <- Drive describe-it/hybrid_results/runs/hybrid_scratch/best.pt
```

You don't need all 6 models: the app shows whatever is in `models/`.

## 2. Install and run

```
cd describe-it-app
pip install -r requirements.txt
streamlit run app.py
```

It opens at http://localhost:8501.

The first time vit_pre loads it downloads the timm ViT-Tiny weights (about 22 MB), so internet must be on.
After that the checkpoint's own weights replace them.

## Notes
- Object cutoff defaults to 0.25 (the team's DEV-tuned value) and can be changed in the sidebar.
- "Read aloud" uses the browser's built-in voice.
- The CIDEr numbers next to the model names are the TEST scores from summary_all6.csv.
