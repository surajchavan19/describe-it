# Describe-It

Image descriptions for blind and visually impaired users. Give it a photo and it describes the scene and says where the main objects are (left, center or right).

DLCV final project, Columbia Fall 2026, by Omkar Kubal, Suraj Chavan and Gauransh Goel.

## Models

Three image encoders (CNN, Hybrid CNN + Transformer, ViT) with one shared Transformer decoder. Each is trained from scratch and with an ImageNet-pretrained encoder, giving 6 models. Trained on 31,756 COCO images with Localized Narratives captions.

| Model | CIDEr | Object F1 |
|---|---|---|
| vit_pre | **0.267** | **0.679** |
| cnn_pre | 0.248 | 0.638 |
| hybrid_pre_v2 | 0.181 | 0.539 |
| cnn_scratch | 0.180 | 0.482 |
| hybrid_scratch | 0.173 | 0.506 |
| vit_scratch | 0.123 | 0.361 |

TEST set: 4,000 COCO val images. Full results are in `results/summary_all6.csv`.

## Run the app

```
git clone https://github.com/surajchavan19/describe-it.git
cd describe-it
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Upload or take a photo, pick the models, and get the descriptions. Works best on everyday photos (people, animals, food, streets, rooms).

## Structure

```
app.py         Streamlit demo
src/           model, training, prediction, evaluation, encoders
notebooks/     training and analysis notebooks
models/        trained models (best.pt per model)
results/       final scores and predictions
figures/       charts, example outputs, Grad-CAM, attention maps
splits/        vocab.json, categories.json (full data is in Google Drive)
```

## Team

- **Omkar Kubal**: CNN encoder, shared decoder, training and evaluation, Grad-CAM
- **Suraj Chavan**: Hybrid encoder, Streamlit app
- **Gauransh Goel**: Data pipeline, ViT encoder, attention maps
