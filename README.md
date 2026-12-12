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
