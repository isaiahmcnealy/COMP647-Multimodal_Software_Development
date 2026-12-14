# Streamlit Demo Plan

A small web app that lets anyone try the trained cross-attention models: upload or pick a medical image, type a question, and see the predicted answer with a heatmap of where the model looked.

Status: **Implemented and merged.** The demo was later narrowed to **PathVQA only**: the SLAKE domain and its two example images were removed from the app, and the README section *How to run the Streamlit demo locally* covers setup. The SLAKE notes below describe the original two-domain plan. `src/` still loads both checkpoints, for the notebooks.

## 1. Goal and scope

**In scope**

- Both trained cross-attention checkpoints: SLAKE (radiology, 221 answers) and PathVQA (pathology, 3,225 answers).
- An image (uploaded or chosen from examples) plus a typed question gives:
  - the predicted answer and its confidence;
  - the 5 most likely answers, as a bar chart;
  - the question-level attention heatmap over the image, with an opacity slider;
  - a per-word heatmap: pick one word of the question and see where that word looked.
- Runs on a laptop CPU. No GPU needed.
- A visible "research demo, not for clinical use" notice.

**Out of scope** (unless time allows; see Phase 3)

- The concatenation baseline and its Grad-CAM.
- Training or fine-tuning anything. The app only loads the existing checkpoints.

## 2. What the app looks like

```
┌ Sidebar ─────────────────┐ ┌ Main ───────────────────────────────────────────┐
│ Domain: (•) Radiology    │ │ [ Image ]            [ Image + attention map ]  │
│         ( ) Pathology    │ │                                                 │
│                          │ │ Question: [ Which organ is abnormal?        ]   │
│ Image: [Upload]  or      │ │ [ Ask ]                                         │
│        [Example ▾]       │ │                                                 │
│                          │ │ Answer: liver  (82.4%)                          │
│ Heatmap opacity: ──●──   │ │ Top 5: ████████ liver  ██ kidney  █ spleen ...  │
│ Show word: [ all ▾ ]     │ │                                                 │
│                          │ │ ⚠ Research demo. Not for clinical use.          │
└──────────────────────────┘ └─────────────────────────────────────────────────┘
```

## 3. What already exists

| Piece | Where | Usable as is? |
|---|---|---|
| Model definition | `src/fusion_pipeline.py`: `MedVQAModel` | Yes for SLAKE. **No for PathVQA**: notebook 05 trained a different classifier (see 4.1). |
| Checkpoint loader | `src/evaluation_pipeline.py`: `load_trained_medvqa` | Mostly. It builds the model with pretrained weights first, which downloads about 540 MB that is then overwritten (see 4.1). |
| Image preprocessing | `src/evaluation_pipeline.py`: `get_eval_transform` | Yes. Same 224×224 resize and ImageNet normalisation used in training. |
| Attention heatmap | `src/evaluation_pipeline.py`: `visualize_cross_attention` | **No.** It reads from a dataset object, draws with matplotlib and calls `plt.show()`. The maths (rows 1 to L−2, mean, 7×7, min–max, bilinear) is right and gets moved into a reusable function. |
| Checkpoint contents | Saved by notebooks 04 and 05 | Yes. Each holds `model_state_dict`, `ans2idx`, `idx2ans`, `epoch` and `val_metrics`, so no separate answer-list file is needed. |
| Checkpoint files | Shared Drive, `checkpoints/best_medvqa_r50_biomedbert.pt` (SLAKE) and `checkpoints/best_medvqa_pathvqa_r50_biomedbert.pt` (PathVQA) | Must be downloaded; about 540 MB each and never committed (`.gitignore` already blocks `*.pt`). |
| Tokenizer | `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, max 64 tokens | Downloaded from Hugging Face on first run (small). |

The model already returns the attention weights averaged over heads, shape `(1, L, 49)`, from `forward`, so the per-word view needs no model change.

## 4. Work plan

### Phase 1: make the models loadable outside Colab (about 1 hour)

**4.1 `src/fusion_pipeline.py` and `src/vision_pipeline.py`**

- Add a `classifier_hidden: int | None = None` argument to `MedVQAModel`.
  - `None` keeps today's head (`Dropout(0.2)` then `Linear`), used by SLAKE.
  - `512` builds notebook 05's head (`Linear(512, 512)`, `LayerNorm`, `GELU`, `Dropout(0.2)`, `Linear`), used by PathVQA.
  - The encoder and fusion layer names already match notebook 05, so only the head differs.
- Add a `pretrained: bool = True` argument to `MedVQAModel`, passed through to:
  - `MedicalVisionEncoder` (already supports it), and
  - `MedicalTextEncoder`, which on `pretrained=False` builds BiomedBERT from `AutoConfig` with `AutoModel.from_config` instead of downloading its weights.
- Defaults stay as they are, so notebook 04 and anything else that imports `src` behaves the same.

**4.2 `src/evaluation_pipeline.py`**

- `load_trained_medvqa` gains `classifier_hidden` and builds the model with `pretrained=False` before loading the state dict.
- It should work out `classifier_hidden` from the checkpoint itself (for example, whether the key `classifier.4.weight` exists), so callers don't need to know which head a file uses.

**Done when:** both checkpoints load with `load_state_dict(strict=True)` on CPU, and a SLAKE test question gives the same answer as in `checkpoints/stage3_test_predictions.csv`.

### Phase 2: inference module and app (about 3–4 hours)

**4.3 New file `src/demo_inference.py`**, with no Streamlit or matplotlib inside it, so it can be tested on its own:

```python
@dataclass
class Prediction:
    answer: str
    confidence: float
    top_k: list[tuple[str, float]]      # 5 (answer, probability) pairs
    attention_grid: np.ndarray           # 7x7, question-level, min-max normalised
    word_grids: list[tuple[str, np.ndarray]]  # (word, 7x7 map), [CLS] and [SEP] excluded
    truncated: bool                      # question was cut at 64 tokens

class VQAPredictor:
    def __init__(self, checkpoint_path: str, device: str = "auto"): ...
    def predict(self, image: PIL.Image.Image, question: str, k: int = 5) -> Prediction: ...

# in src/attention_maps.py, shared with the notebooks:
def overlay_heatmap(image: PIL.Image.Image, grid: np.ndarray, alpha: float = 0.45) -> PIL.Image.Image: ...
```

- `device="auto"` picks CUDA, then Apple MPS, then CPU.
- The question is lowercased before tokenising (the tokenizer is uncased anyway) and truncated at 64 tokens, as in training.
- WordPiece pieces (for example `necro`, `##sis`) are merged back into whole words for the word picker by averaging their rows.
- `visualize_cross_attention` now uses the same helpers (`src/attention_maps.py`), so the notebooks and the app share one heatmap implementation.

**4.4 New file `app/streamlit_app.py`** (about 150 lines)

- `@st.cache_resource` loads each `VQAPredictor` once per domain.
- Sidebar: domain, upload (`png`, `jpg`, `jpeg`) or example picker, opacity slider, word picker.
- Main area: question box, Ask button, image beside its overlay, answer and confidence, top-5 table with probability bars, and the clinical-use notice.
- Each example has a suggested question that fills the box when picked.
- Checkpoint paths come from environment variables (`SLAKE_CKPT`, `PATHVQA_CKPT`) with a default of `checkpoints/…`. If a file is missing, the app shows a message with download instructions instead of crashing.

**4.5 New folder `app/examples/`**

- About 4 SLAKE and 4 PathVQA test images, ideally mixing correct and incorrect predictions so the demo is honest. Picked from the test prediction files on Drive.
- `app/examples/examples.json` lists each file, its domain, a suggested question and the reference answer.
- **Licence check first:**
  - PathVQA from Hugging Face is MIT-licensed, so its images can be included with attribution.
  - SLAKE's licence must be checked on its official page before its images are committed. If redistribution isn't allowed, ship only PathVQA examples and let users upload their own SLAKE images.

**4.6 New file `requirements-app.txt`**

- `-r requirements.txt` plus a pinned `streamlit` (the current local version is 1.61.1; pin whatever the team installs and tests).
- Kept separate so Colab notebooks don't install Streamlit.

**4.7 README section "Running the demo"**

```bash
pip install -r requirements-app.txt
```

```bash
streamlit run app/streamlit_app.py
```

The section also covers where to download the two checkpoints, where to put them, and the environment variables.

**Done when:** a fresh clone, plus the two downloaded checkpoints, runs the app on a laptop CPU and answers an example question in a few seconds, in both domains.

### Phase 3: optional, only if Phases 1–2 are finished

- **Baseline with Grad-CAM.** A "Compare with baseline" toggle for PathVQA showing the baseline's answer and Grad-CAM map beside the attention map. Needs a new `src/baseline.py` (frozen ResNet-50 plus BioBERT plus the MLP) and the baseline's trained MLP weights. First confirm notebook 03 saved those weights.
- **Hosting on Hugging Face Spaces**, so the grader can open a link instead of installing anything. Needs the checkpoints in a public place (see Decisions).
- **A screenshot of the app as a figure in the report.**

## 5. Decisions the team needs to make

1. **Where the checkpoints live for people outside the team.**
   - (a) A Drive folder shared as "anyone with the link": quickest.
   - (b) A public Hugging Face Hub model repo: also lets the app download them itself.
   - Either way the README needs the link. The grader can't open the team's private Drive.
2. **Local only, or also hosted.** Local is enough for the submission; hosting is nicer for a demo.
3. **Whether SLAKE example images can be shipped** (licence check, 4.5).
4. **Who owns the demo**, since each student must own a specific component.

## 6. Risks

| Risk | Mitigation |
|---|---|
| The PathVQA checkpoint fails to load with `src` code. | Phase 1 fixes the head; test it before writing the app. |
| A slow first run (downloads the tokenizer, about 540 MB checkpoint load). | `st.cache_resource`; say "first load takes about a minute" in the README. |
| Library versions differ from the training versions (checkpoints were saved under `torch 2.14.1`, `transformers 5.24.0`, `timm 1.0.31`). | Install from `requirements.txt`, which pins those versions. |
| `torch.load` refuses the checkpoint because of its default `weights_only=True`. | The checkpoints hold only tensors, strings, ints and floats, which should load. If not, load with `weights_only=False`; the files are the team's own. |
| Uploaded images unlike the training data (for example, a photo) give confident nonsense. | The notice says the model only knows SLAKE-style radiology and PathVQA-style pathology images; show the confidence prominently. |
| Attention maps read as proof of reasoning. | Caption under the heatmap: "where the question directed the model's attention, not proof of what caused the answer". This matches the report. |

## 7. Test checklist

- [ ] Both checkpoints load with `strict=True` on CPU.
- [ ] Three SLAKE and three PathVQA test questions match the answers in the saved test prediction files.
- [ ] Attention grids from `src/demo_inference.py` match the notebook figures for the same samples.
- [ ] The app handles a missing checkpoint, a non-image upload, an empty question and a question over 64 tokens without crashing.
- [ ] A fresh virtual environment with only `requirements-app.txt` runs the app.
- [ ] The README instructions work as written, from a fresh clone.

## 8. Files touched

| File | Change |
|---|---|
| `src/fusion_pipeline.py` | `classifier_hidden` and `pretrained` arguments |
| `src/vision_pipeline.py` | none (already supports `pretrained`) |
| `src/evaluation_pipeline.py` | loader detects the head and skips pretrained downloads; heatmap uses the shared helpers |
| `src/attention_maps.py` | new: shared attention-map helpers |
| `src/demo_inference.py` | new |
| `app/streamlit_app.py` | new |
| `app/examples/` | new (after the licence check) |
| `requirements-app.txt` | new |
| `README.md` | new "Running the demo" section |
