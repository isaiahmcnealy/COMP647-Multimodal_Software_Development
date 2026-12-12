# Multimodal Clinical Visual Question Answering with Explainability

Given a medical image and a question about it, the models predict a short answer and show which image regions the prediction relied on. Two medical domains are covered: **PathVQA** (pathology) and **SLAKE** (radiology).

Two models are compared:
 
- **Concatenation baseline:** frozen ResNet-50 and BioBERT features, concatenated and classified by a small network. Explained with Grad-CAM.
- **Cross-attention model:** ResNet-50 and BiomedBERT fine-tuned end to end, with question tokens attending over the 7×7 grid of image regions. Explained with its attention maps.


## Results
 
Test-set exact-match accuracy (%):
 
| Dataset | Model | Overall | Closed-ended | Open-ended |
|---|---|---|---|---|
| PathVQA | Trivial ("yes", or the most common train answer) | 28.4 | 54.0 | 2.7 |
| PathVQA | Concatenation baseline | 58.4 | 86.8 | **30.0** |
| PathVQA | Cross-attention | **58.8** | **89.7** | 27.9 |
| SLAKE | Cross-attention | 74.5 | 73.6 | 75.0 |
 
Closed-ended questions are yes/no in PathVQA. In SLAKE they also include questions with a small fixed set of answers (e.g. left or right).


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
4. To skip training, download the trained cross-attention checkpoints from the link in [Running the demo](#running-the-demo) into your `checkpoints/` folder.


## Running the demo

A Streamlit app ([`app/streamlit_app.py`](app/streamlit_app.py)) answers questions about a radiology (SLAKE) or pathology (PathVQA) image with the trained cross-attention models, and shows the attention heatmap for the whole question or for any single word. It runs on a laptop CPU; no GPU is needed.

1. Install the requirements (Python 3.11):

   ```bash
   pip install -r requirements-app.txt
   ```

2. Download the two trained checkpoints (about 540 MB each) into `checkpoints/` at the repository root:

   | Domain | File |
   |---|---|
   | Radiology (SLAKE) | `checkpoints/best_medvqa_r50_biomedbert.pt` |
   | Pathology (PathVQA) | `checkpoints/best_medvqa_pathvqa_r50_biomedbert.pt` |

   [Download both trained checkpoints from Google Drive](https://drive.google.com/drive/folders/1o4kWybdE-NP_2ReAc8NN7P4WptVv3n2f?usp=sharing). To keep them elsewhere, set `SLAKE_CKPT` and `PATHVQA_CKPT` to their paths. Checkpoints are never committed (`.gitignore` blocks `*.pt`).

3. Start the app from the repository root:

   ```bash
   streamlit run app/streamlit_app.py
   ```

The first load of each model takes up to a minute, because the BiomedBERT tokenizer is downloaded from Hugging Face. Set `VQA_DEVICE` to `cpu`, `cuda` or `mps` to choose the device (default: the fastest available).

**Example images.** Four test images (two SLAKE, two PathVQA) ship in `app/examples/`; pick **Use an example** in the sidebar to try them, and the app reports whether its answer matches the reference. Sources and licences are in [`app/examples/CREDITS.md`](app/examples/CREDITS.md). To add more, put the image files in `app/examples/` and list them in `app/examples/examples.json`:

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


## References
 
[1] X. He, Z. Cai, W. Wei, Y. Zhang, L. Mou, E. Xing and P. Xie, "Towards Visual Question Answering on Pathology Images," in *Proc. ACL-IJCNLP*, 2021, pp. 708–718.
 
[2] B. Liu, L.-M. Zhan, L. Xu, L. Ma, Y. Yang and X.-M. Wu, "SLAKE: A Semantically-Labeled Knowledge-Enhanced Dataset for Medical Visual Question Answering," in *Proc. IEEE ISBI*, 2021.
