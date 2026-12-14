"""Streamlit demo: ask a question about a radiology (SLAKE) or pathology (PathVQA) image.

Run from the repository root:
    streamlit run app/streamlit_app.py
"""
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.attention_maps import overlay_heatmap  # noqa: E402
from src.demo_inference import VQAPredictor  # noqa: E402

EXAMPLES_DIR = REPO_ROOT / "app" / "examples"

DOMAINS = {
    "slake": {
        "label": "Radiology (SLAKE)",
        "env": "SLAKE_CKPT",
        "default": REPO_ROOT / "checkpoints" / "best_medvqa_r50_biomedbert.pt",
        "about": "CT, MRI and X-ray images of the head, neck, chest, abdomen and pelvis.",
        "placeholder": "Which organ is abnormal in this image?",
    },
    "pathvqa": {
        "label": "Pathology (PathVQA)",
        "env": "PATHVQA_CKPT",
        "default": REPO_ROOT / "checkpoints" / "best_medvqa_pathvqa_r50_biomedbert.pt",
        "about": "Pathology images from textbooks and the PEIR digital library.",
        "placeholder": "Is there evidence of necrosis?",
    },
}

st.set_page_config(page_title="Medical VQA Demo", layout="wide")


@st.cache_resource(show_spinner="Loading the model (the first load takes up to a minute)...")
def load_predictor(checkpoint_path: str, modified: float) -> VQAPredictor:
    # `modified` makes the cache reload the model if the checkpoint file is replaced
    return VQAPredictor(checkpoint_path, device=os.environ.get("VQA_DEVICE", "auto"))


@st.cache_data
def load_examples() -> list:
    index = EXAMPLES_DIR / "examples.json"
    if not index.exists():
        return []
    examples = json.loads(index.read_text(encoding="utf-8"))
    return [ex for ex in examples if (EXAMPLES_DIR / ex["file"]).exists()]


def checkpoint_path(domain: str) -> Path:
    cfg = DOMAINS[domain]
    return Path(os.environ.get(cfg["env"], cfg["default"]))


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("Medical VQA")
domain = st.sidebar.radio(
    "Image domain", list(DOMAINS), format_func=lambda d: DOMAINS[d]["label"]
)
st.sidebar.caption(DOMAINS[domain]["about"])

examples = [ex for ex in load_examples() if ex["domain"] == domain]
sources = ["Upload an image"] + (["Use an example"] if examples else [])
source = st.sidebar.radio("Image", sources)

image_bytes, example = None, None
if source == "Use an example":
    example = st.sidebar.selectbox(
        "Example", examples, format_func=lambda ex: ex.get("title", ex["file"])
    )
    image_bytes = (EXAMPLES_DIR / example["file"]).read_bytes()
else:
    upload = st.sidebar.file_uploader("Upload a PNG or JPEG image", type=["png", "jpg", "jpeg"])
    if upload is not None:
        image_bytes = upload.getvalue()

st.sidebar.divider()
opacity = st.sidebar.slider("Heatmap opacity", 0.0, 1.0, 0.45, 0.05)

# ----------------------------------------------------------------------------- main
st.title("Multimodal Clinical Visual Question Answering")
st.warning(
    "Research demo for a course project. It is not a medical device and must not be used for "
    "diagnosis or any clinical decision.",
    icon="⚠️",
)

ckpt = checkpoint_path(domain)
if not ckpt.exists():
    st.error(
        f"Checkpoint not found: `{ckpt}`.\n\n"
        f"Download it from the team's shared folder into `checkpoints/`, or set the "
        f"`{DOMAINS[domain]['env']}` environment variable to its path. See the README section "
        f"*How to run the Streamlit demo locally*."
    )
    st.stop()

predictor = load_predictor(str(ckpt), ckpt.stat().st_mtime)

if image_bytes is None:
    st.info("Upload an image in the sidebar to begin.")
    st.stop()

try:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
except UnidentifiedImageError:
    st.error("That file could not be read as an image. Please upload a PNG or JPEG.")
    st.stop()

with st.form("ask"):
    question = st.text_input(
        "Question",
        value=example["question"] if example else "",
        placeholder=DOMAINS[domain]["placeholder"],
    )
    asked = st.form_submit_button("Ask", type="primary")

# Keep the last answer so moving the slider or picking a word does not re-run the model
request_key = (domain, hashlib.md5(image_bytes).hexdigest(), question.strip())
if asked:
    if not question.strip():
        st.info("Type a question first.")
        st.stop()
    with st.spinner("Thinking..."):
        st.session_state["result"] = (request_key, predictor.predict(image, question))

result = st.session_state.get("result")
if result is None or result[0] != request_key:
    left, _ = st.columns(2)
    left.image(image, caption="Input image", width="stretch")
    st.stop()

pred = result[1]
if pred.truncated:
    st.caption("The question was longer than 64 tokens, so only its beginning was used.")

word_options = ["Whole question"] + [f"{i + 1}. {w}" for i, (w, _) in enumerate(pred.word_grids)]
focus = st.selectbox(
    "Attention for", range(len(word_options)), format_func=lambda i: word_options[i],
    help="Choose one word to see which image regions that word attended to.",
)
if focus == 0:
    grid, focus_label = pred.attention_grid, "the whole question"
else:
    word, grid = pred.word_grids[focus - 1]
    focus_label = f"the word \u201c{word}\u201d"

left, right = st.columns(2)
left.image(image, caption="Input image", width="stretch")
right.image(
    overlay_heatmap(image, grid, alpha=opacity),
    caption=f"Cross-attention for {focus_label} (red = more attention)",
    width="stretch",
)
st.caption(
    "The heatmap shows where the question directed the model's attention over a 7×7 grid of image "
    "regions. It is not proof of what caused the answer."
)

st.subheader(f"Answer: {pred.answer}")
st.write(f"Confidence: **{pred.confidence * 100:.1f}%**")
if example and example.get("answer"):
    correct = pred.answer == str(example["answer"]).strip().lower()
    st.write(f"Reference answer: **{example['answer']}** ({'correct' if correct else 'incorrect'})")

top = pd.DataFrame(
    {"Answer": [a for a, _ in pred.top_k], "Probability": [p * 100 for _, p in pred.top_k]}
)
st.dataframe(
    top,
    hide_index=True,
    column_config={
        "Probability": st.column_config.ProgressColumn(
            "Probability", format="%.1f%%", min_value=0, max_value=100
        )
    },
)
st.caption(f"The model chooses among the {predictor.num_answers:,} answers seen in its training data.")
