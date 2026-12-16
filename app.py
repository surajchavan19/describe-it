"""Describe-It: Streamlit demo.

Upload a photo (or take one with the camera) and get an accessibility description
(summary + objects with left / center / right) from any of the 6 trained models.

Folder layout (see README_app.md):
    describe-it-app/
      app.py
      code/      model.py, train.py, describe_it_infer.py, resnet_encoder.py,
                 vit_encoder.py, hybrid_encoder.py   (from Drive 3_code/ + hybrid_encoder.py)
      splits/    vocab.json, categories.json         (from Drive splits/)
      models/    <model_name>/best.pt                (one folder per model)

Run:  streamlit run app.py
"""
import json
import os
import sys
import time

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(HERE, "code")
SPLITS_DIR = os.path.join(HERE, "splits")
MODELS_DIR = os.path.join(HERE, "models")
sys.path.insert(0, CODE_DIR)

from describe_it_infer import Describer  # noqa: E402

# TEST CIDEr from 1_final_results/summary_all6.csv (shown next to each model name)
CIDER = {"vit_pre": 0.267, "cnn_pre": 0.248, "hybrid_pre_v2": 0.181, "cnn_scratch": 0.180,
         "hybrid_scratch": 0.173, "vit_scratch": 0.123}
TEAM_CUTOFF = 0.25          # shared object cutoff chosen on DEV


def find_models():
    """Every models/<name>/best.pt, best CIDEr first."""
    found = []
    if os.path.isdir(MODELS_DIR):
        for name in os.listdir(MODELS_DIR):
            if os.path.isfile(os.path.join(MODELS_DIR, name, "best.pt")):
                found.append(name)
    return sorted(found, key=lambda n: -CIDER.get(n, 0))


def label(name):
    return f"{name}  (CIDEr {CIDER[name]:.3f})" if name in CIDER else name


@st.cache_resource(show_spinner="Loading model...")
def load_describer(name):
    return Describer(os.path.join(MODELS_DIR, name, "best.pt"), SPLITS_DIR, obj_threshold=TEAM_CUTOFF)


def read_aloud_button(text, key):
    """A button that reads the text with the browser's own speech voice (no extra packages)."""
    components.html(f"""
        <button id="b" style="padding:6px 14px;border-radius:8px;border:1px solid #999;
                cursor:pointer;font-size:14px;background:white">🔊 Read aloud</button>
        <script>
          document.getElementById("b").onclick = () => {{
            speechSynthesis.cancel();
            speechSynthesis.speak(new SpeechSynthesisUtterance({json.dumps(text)}));
          }};
        </script>""", height=45)


# ---------------------------------------------------------------- page
st.set_page_config(page_title="Describe-It", page_icon="🖼️", layout="wide")
st.title("Describe-It")
st.write("Image descriptions for blind and visually impaired users. "
         "Upload a photo and each model describes the scene and says where the main objects are.")

models = find_models()
if not models:
    st.error(f"No models found. Put each best.pt in {MODELS_DIR}/<model_name>/best.pt")
    st.stop()

with st.sidebar:
    st.header("Settings")
    default = [m for m in ("vit_pre", "cnn_pre", "hybrid_pre_v2") if m in models] or models[:1]
    chosen = st.multiselect("Models", models, default=default, format_func=label)
    cutoff = st.slider("Object cutoff", 0.05, 0.9, TEAM_CUTOFF, 0.05,
                       help="An object is listed if the model is at least this sure. 0.25 is the team's DEV-tuned value.")
    st.caption("Models trained on COCO photos (Localized Narratives). "
               "They cannot read text, and drawings or cartoons often fail.")

source = st.radio("Image source", ["Upload a photo", "Take a photo"], horizontal=True)
if source == "Upload a photo":
    file = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp"])
else:
    file = st.camera_input("Camera")

if file is None:
    st.info("Add a photo to get descriptions.")
    st.stop()
if not chosen:
    st.warning("Pick at least one model in the sidebar.")
    st.stop()

image = Image.open(file).convert("RGB")
left, right = st.columns([1, 2])
with left:
    st.image(image, caption="Input", use_container_width=True)

with right:
    for name in chosen:
        d = load_describer(name)
        d.thr = cutoff
        t0 = time.time()
        out = d.describe(image)
        secs = time.time() - t0
        with st.container(border=True):
            st.subheader(label(name))
            st.text(out["text"])
            st.caption(f"{secs:.1f} s on {d.dev}")
            read_aloud_button(out["text"], key=name)
