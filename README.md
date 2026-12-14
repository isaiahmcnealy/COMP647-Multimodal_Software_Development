# Multimodal Clinical Visual Question Answering with Explainability

Given a medical image and a question about it, the models predict a short answer and show which image regions the prediction relied on. Two medical domains are covered: **PathVQA** (pathology) and **SLAKE** (radiology).

Two models are compared:
 
- **Concatenation baseline:** frozen ResNet-50 and BioBERT features, concatenated and classified by a small network. Explained with Grad-CAM.
- **Cross-attention model:** ResNet-50 and BiomedBERT fine-tuned end to end, with question tokens attending over the 7×7 grid of image regions. Explained with its attention maps.

Improved PathVQA models (Option 1, Option 2) and a generative baseline are described in [Improved PathVQA models](#improved-pathvqa-models).


## Results
 
Test-set exact-match accuracy (%):
 
| Dataset | Model | Overall | Closed-ended | Open-ended |
|---|---|---|---|---|
| PathVQA | Trivial ("yes", or the most common train answer) | 28.4 | 54.0 | 2.7 |
| PathVQA | Concatenation baseline | 58.4 | 86.8 | **30.0** |
| PathVQA | Cross-attention | **58.8** | **89.7** | 27.9 |
| SLAKE | Cross-attention | 74.5 | 73.6 | 75.0 |
 
Closed-ended questions are yes/no in PathVQA. In SLAKE they also include questions with a small fixed set of answers (e.g. left or right).


## Improved PathVQA models

* **PathVQA Discriminative Baseline:** Fine-tuned ImageNet `ResNet-50` (`7×7` spatial grid) + `BiomedBERT-base` with cross-attention fusion trained under standard Cross-Entropy loss.
* **PathVQA Generative Baseline:** End-to-end `BLIP-VQA` (`ViT-B/16` + text decoder) trained with autoregressive language modeling.
* **PathVQA Option 1 (Class-Balanced Regularization):** `ResNet-50` (`7×7`) + `BiomedBERT-base` trained with **Class-Balanced Label Smoothing** ($\beta = 0.999, \epsilon = 0.05$) to mitigate severe long-tail class imbalance across 3,225 pathology answers.
* **PathVQA Option 2 (Domain-Adapted Foundation Backbone + LoRA):** `BiomedCLIP ViT-B/16` (`14×14` dense spatial tokens, pretrained on PMC-15M) + `BiomedBERT-base` adapted via **PEFT LoRA** ($r = 16, \alpha = 32$) and trained with Class-Balanced Label Smoothing ($\beta = 0.999, \epsilon = 0.05$).

### PathVQA Held-Out Test Set Benchmark Results ($N = 6,719$)

| Model Variant | Vision Backbone | Text Backbone & Adaptation | Training Objective | Overall Acc. | Closed Acc. (`yes`/`no`) | Open-Ended Acc. |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Baseline (Discriminative)** | ResNet-50 (`7×7`, ImageNet) | BiomedBERT-base (Full fine-tune) | Cross-Entropy | 58.79% | 89.68% | 27.85% |
| **Baseline (Generative)** | BLIP-VQA ViT-B/16 | BLIP Text Decoder (Seq2Seq) | Autoregressive LM | 59.77% | 87.80% | 31.69% |
| **Option 1 (Upgraded ResNet)** | ResNet-50 (`7×7`, ImageNet) | BiomedBERT-base (Full fine-tune) | CB-Label Smoothing ($\beta=0.999, \epsilon=0.05$) | **59.59%** | **89.80%** | **29.34%** |
| **Option 2 (BiomedCLIP + LoRA)** | BiomedCLIP ViT-B/16 (`14×14`, PMC-15M) | BiomedBERT-base + LoRA ($r=16, \alpha=32$) | CB-Label Smoothing ($\beta=0.999, \epsilon=0.05$) | **62.11%** | **89.05%** | **35.12%** |

#### Key Findings
* **Domain-Specific Vision + High Spatial Resolution:** Replacing ImageNet `ResNet-50` (`7×7` = 49 tokens) with PMC-15M `BiomedCLIP ViT-B/16` (`14×14` = 196 tokens) yields a **+2.52%** overall accuracy gain ($p < 0.0001$, paired McNemar's test) and a **+5.78%** gain on open-ended pathology questions ($p < 0.0001$) over Option 1, while preserving closed-ended statistical parity ($p > 0.15$).
* **Parameter Efficiency:** LoRA adapts only **1.05%** of vision parameters and **0.80%** of text parameters, preventing catastrophic overfitting on fine-grained medical vocabulary.
* **Spatial Explainability:** Cross-attention maps in `figures/` demonstrate tighter localization on diagnostic cellular structures when upgrading from `7×7` ResNet grids to `14×14` BiomedCLIP patch tokens.

### Notebooks, package, Gradio app and tests

The notebooks are `notebooks/PathVQA Pipeline.ipynb`, `notebooks/pathvqa_pipeline_improvement_option_1.ipynb` and `notebooks/pathvqa_improvement_option_2.ipynb`. To reproduce training, evaluation, and attention visualization on PathVQA, open any of them in Google Colab (T4/A100 GPU) and run all cells; PathVQA splits load automatically from Hugging Face (`flaviagiammarino/path-vqa`). Held-out test predictions are in `results/` and attention heatmaps in `figures/`.

```bash
# 1. Run paired statistical evaluation (McNemar's test + 95% bootstrap CIs) on saved test CSVs
python -m src.evaluate --csv_a results/option1_pathvqa_test_predictions.csv --csv_b results/option2_pathvqa_test_predictions.csv

# 2. Launch the interactive Gradio Clinical VQA & Attention Heatmap web app
python app.py

# 3. Run the automated unit & smoke test suite
pytest -v
```


## Setup

Large files (data, cached features, checkpoints, results and figures) are in the team's shared Google Drive.
Every notebook starts from `notebooks/00_template.ipynb`, which mounts the Drive, installs the pinned requirements, sets the seed and copies the data to Colab's local disk.
See [docs/setup.md](docs/setup.md) for details.


## Running the notebooks

The notebooks run in Google Colab on a T4 GPU (**Runtime > Change runtime type > T4 GPU**). Notebooks 00–03 clone this repository's `main` branch and import `src/`; notebooks 04 and 05 are self-contained. Run them in this order:

| Step | Notebook | What it does | Needs | Writes to the Drive |
|---|---|---|---|---|
| – | [`00_template`](notebooks/00_template.ipynb) | Starting point for new notebooks; not part of the pipeline | – | – |
| 1 | [`01_dataset_pathvqa`](notebooks/01_dataset_pathvqa.ipynb) | Downloads PathVQA from Hugging Face and checks the row counts. Run once. | – | `raw/*.parquet` |
| 2 | [`01_eda`](notebooks/01_eda.ipynb) | Optional exploration of PathVQA: question lengths and sample images | Step 1 | `figures/eda/` |
| 3 | [`02_question_encoder`](notebooks/02_question_encoder.ipynb) | Builds the baseline's 782-answer vocabulary and encodes every question with BioBERT | Step 1 | `features/answer_vocab.json`, `features/biobert/` |
| 4 | [`03_pathvqa_baseline`](notebooks/03_pathvqa_baseline.ipynb) | Extracts ResNet-50 features, trains and tests the concatenation baseline, and draws Grad-CAM maps | Steps 1 and 3 | `features/resnet50/`, `checkpoints/baseline_concat/best.pt`, `results/baseline_concat/`, `figures/baseline_concat/` |
| 5 | [`04_cross_attention_slake`](notebooks/04_cross_attention_slake.ipynb) | Trains and tests the cross-attention model on SLAKE and draws attention maps | SLAKE files at the top level of the Drive (see below) | `checkpoints/best_medvqa_r50_biomedbert.pt`, `checkpoints/stage3_test_predictions.csv` |
| 6 | [`05_cross_attention_pathvqa`](notebooks/05_cross_attention_pathvqa.ipynb) | Trains and tests the cross-attention model on PathVQA and draws attention maps | Nothing: it downloads PathVQA from Hugging Face itself | `checkpoints/best_medvqa_pathvqa_r50_biomedbert.pt`, `results/stage3_pathvqa_test_predictions.csv`, `figures/pathvqa_attn_sample_*.png` |

Steps 5 and 6 do not depend on steps 1–4 or on each other. Each notebook has an **Open in Colab** badge at the top, or open it from GitHub with **File > Open notebook > GitHub** in Colab.

**Training overwrites the saved results.** Notebook 04's CELL 5 and notebook 05 (a single cell) retrain from scratch and overwrite the checkpoint and test predictions listed above. To evaluate the trained SLAKE model without retraining, put its checkpoint in `checkpoints/` and run notebook 04's CELL 1–3 and CELL 6 only, skipping CELL 4 and 5. Notebook 05 cannot skip training.

### Without access to the team's shared Drive

The notebooks look for the team's shared Drive. To run them with your own Google account:

1. In your own Google Drive, make a project folder, for example `My Drive/COMP647`, with five subfolders: `raw`, `features`, `checkpoints`, `results` and `figures`.
2. Point each notebook at that folder. This is the only code change needed:
   - Notebooks 00–03: in **Setup 2**, set `DRIVE_ROOT = "/content/drive/MyDrive/COMP647"`.
   - Notebook 04: in **CELL 1**, set `SHARED_DRIVE_DIR = '/content/drive/MyDrive/COMP647'`.
   - Notebook 05: in section **1**, replace the three lines that search `/content/drive/Shareddrives` (from `matches = glob.glob(...)` to `SHARED_DRIVE_DIR = matches[0]`) with `SHARED_DRIVE_DIR = '/content/drive/MyDrive/COMP647'`.
3. Get the data:
   - **PathVQA:** run notebook `01_dataset_pathvqa`, which downloads it into `raw/`. Notebook 05 downloads its own copy.
   - **SLAKE:** download `train.json`, `validation.json`, `test.json` and `imgs.zip` from the Hugging Face copy [`BoKelvin/SLAKE`](https://huggingface.co/datasets/BoKelvin/SLAKE). These are the files the team used. Put them in the **top level** of your project folder, not in `raw/`, because that is where notebook 04 looks.
4. To skip training, download the trained cross-attention checkpoints from the link in [How to run the Streamlit demo locally](#how-to-run-the-streamlit-demo-locally) into your `checkpoints/` folder.


## How to run the Streamlit demo locally

A Streamlit app ([`app/streamlit_app.py`](app/streamlit_app.py)) answers questions about a radiology (SLAKE) or pathology (PathVQA) image with the trained cross-attention models, and shows the attention heatmap for the whole question or for any single word. It runs on a laptop CPU; no GPU is needed.

**You need:** Python 3.11, git, about 1.1 GB of disk space for the two trained checkpoints, and an internet connection the first time the app starts. The commands below are for macOS and Linux; the Windows equivalents are noted where they differ.

### 1. Clone the repository

```bash
git clone https://github.com/isaiahmcnealy/COMP647-Multimodal_Software_Development.git
```

```bash
cd COMP647-Multimodal_Software_Development
```

### 2. Create a virtual environment

A separate environment keeps the pinned versions (such as `torch==2.14.1` and `numpy==2.4.6`) from replacing packages that other projects on your machine rely on.

```bash
python3.11 -m venv .venv
```

```bash
source .venv/bin/activate
```

On Windows, activate it with `.venv\Scripts\activate`. Run the activate command again in every new terminal before starting the app. `.venv/` is already in `.gitignore`.

### 3. Install the requirements

```bash
pip install -r requirements-app.txt
```

This installs the project's pinned requirements plus Streamlit.

### 4. Download the trained checkpoints

The checkpoints are about 540 MB each, so they are kept on Google Drive instead of in git (`.gitignore` blocks `*.pt`). Create the folder they go in:

```bash
mkdir checkpoints
```

Then [download both files from Google Drive](https://drive.google.com/drive/folders/1o4kWybdE-NP_2ReAc8NN7P4WptVv3n2f?usp=sharing) into it. Drive warns that it cannot scan files this large for viruses; choose **Download anyway**. Keep the file names exactly as they are:

| Domain | File |
|---|---|
| Radiology (SLAKE) | `checkpoints/best_medvqa_r50_biomedbert.pt` (551 MB) |
| Pathology (PathVQA) | `checkpoints/best_medvqa_pathvqa_r50_biomedbert.pt` (559 MB) |

To keep them somewhere else, set `SLAKE_CKPT` and `PATHVQA_CKPT` to their full paths instead. You only need the checkpoint for the domain you want to try.

### 5. Start the app

```bash
streamlit run app/streamlit_app.py
```

Streamlit opens the app in your browser at http://localhost:8501. If that port is already in use, it picks the next free one (8502, 8503, ...) and prints the address in the terminal. Stop the app with **Ctrl+C** in the terminal.

### 6. Try it

1. In the sidebar, choose **Radiology (SLAKE)** or **Pathology (PathVQA)**.
2. Choose **Use an example** to load one of the four test images in `app/examples/` with its question, or upload your own image and type a question.
3. Click **Ask**. The app shows the predicted answer and its confidence, the five most likely answers, and the attention heatmap. Use **Attention for** to see where a single word looked, and **Heatmap opacity** to adjust the overlay. For the examples, it also reports whether the answer matches the reference.

The first question to each model takes up to a minute, because the model is loaded and the BiomedBERT tokenizer is downloaded from Hugging Face. After that, answers take a second or two.

Each model only knows its own domain: a pathology image asked under **Radiology (SLAKE)** gets radiology-style answers. The caption under the answer shows how many answers the model chooses from (221 for SLAKE, 3,225 for PathVQA).

### Troubleshooting

| Problem | Fix |
|---|---|
| `Checkpoint not found` | The file is missing from `checkpoints/` or has a different name, for example `best_medvqa_r50_biomedbert (1).pt` after a repeated download. Rename it to match the table in step 4. Refreshing the page is enough; no restart is needed. |
| `OSError: Could not load this library: .../libtorchaudio...` or `Could not import module 'BertModel'` | An older `torchaudio` is installed in the same environment and does not match `torch` 2.14.1. Use the virtual environment from step 2, or run `pip uninstall torchaudio` (the app does not use it). Then stop the app with Ctrl+C and start it again, because the running process keeps the old state. |
| `streamlit: command not found` | The virtual environment is not active. Run `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`) and try again. |
| The first answer is slow, or fails offline | The first load downloads the BiomedBERT tokenizer from Hugging Face. Connect to the internet once; later runs use the cached copy. |

### Options

- `VQA_DEVICE`: `cpu`, `cuda` or `mps` (default: the fastest available), for example `VQA_DEVICE=cpu streamlit run app/streamlit_app.py`.
- `SLAKE_CKPT`, `PATHVQA_CKPT`: paths to the checkpoints, if they are not in `checkpoints/`.

### Adding example images

Sources and licences of the bundled examples are in [`app/examples/CREDITS.md`](app/examples/CREDITS.md). To add more, put the image files in `app/examples/` and list them in `app/examples/examples.json`:

```json
[
  {"file": "slake_lung.png", "domain": "slake", "title": "Chest X-ray", "question": "Which organ is abnormal?", "answer": "lung"}
]
```

`domain` is `slake` or `pathvqa`; `title` and `answer` are optional. Check each dataset's licence before committing its images.

The demo is for a course project. It is not a medical device and must not be used for diagnosis.


## Data

| | PathVQA [1] | SLAKE [2] |
|---|---|---|
| Domain | Pathology (slides, specimen photos, diagrams) | Radiology (CT, MRI, X-ray) |
| Source | Hugging Face [`flaviagiammarino/path-vqa`](https://huggingface.co/datasets/flaviagiammarino/path-vqa) (MIT license) | SLAKE 1.0, English questions only |
| QA pairs (train / val / test) | 19,654 / 6,259 / 6,719 | 4,919 / 1,053 / 1,061 |
| Images | 4,289 | 642 |
| Format | 13 parquet files (`image`, `question`, `answer`) | JSON splits + `imgs.zip`, with organ and lesion bounding boxes |
| Location on Drive | `raw/` | `raw/slake/` |
 
- **PathVQA:** about half the questions (49.6% of train) are yes/no; the rest are open-ended, with 3,223 distinct open-ended answers in train. The files were downloaded and checked in [`notebooks/01_dataset_pathvqa.ipynb`](notebooks/01_dataset_pathvqa.ipynb).
- **SLAKE:** questions are filtered to English (`q_lang == "en"`). Horizontal flips are not used in augmentation, since they would reverse left and right anatomy.
- All images are resized to 224×224 for the models.


## Repository structure

```text
COMP647-Multimodal_Software_Development/
├── app/                   # Streamlit demo (streamlit_app.py) and its example images
├── app.py                 # Gradio demo for the Option 1 & Option 2 models
├── docs/                  # Setup notes and the Streamlit demo plan
├── figures/               # Cross-attention heatmaps (7x7 ResNet-50 & 14x14 BiomedCLIP)
├── notebooks/             # Colab notebooks: 00–05 (baseline and cross-attention), PathVQA Option 1 & Option 2
├── results/               # Held-out PathVQA test prediction CSVs
├── src/                   # Shared Python code (data, models, evaluation, explainability, inference)
├── tests/                 # pytest suite
├── requirements.txt       # Pinned dependencies
└── requirements-app.txt   # Requirements plus Streamlit, for the Streamlit demo
```


## Contributors

* **Isaiah McNealy** (`isaiahmcnealy`)
* **Louisa Masembe** (`lnm6`)
* **Chibuchina Stanley Nwosu** (`Chibuchina`)
* **Desirae Sidney**


## References
 
[1] X. He, Z. Cai, W. Wei, Y. Zhang, L. Mou, E. Xing and P. Xie, "Towards Visual Question Answering on Pathology Images," in *Proc. ACL-IJCNLP*, 2021, pp. 708–718.
 
[2] B. Liu, L.-M. Zhan, L. Xu, L. Ma, Y. Yang and X.-M. Wu, "SLAKE: A Semantically-Labeled Knowledge-Enhanced Dataset for Medical Visual Question Answering," in *Proc. IEEE ISBI*, 2021.
