# Multimodal Clinical Visual Question Answering with Explainability

COMP 647 (Deep Learning) final project, Rice University. Given a pathology image and a natural-language question about it, the models predict a short answer and show which image regions the prediction relied on. All main experiments use **PathVQA** [1].

The primary model is **Option 2**: a BiomedCLIP ViT-B/16 image encoder [3] and a BiomedBERT text encoder, both adapted with LoRA [4], fused by multi-head cross-attention in which question tokens attend over 14×14 image patches, and trained with a class-balanced, label-smoothed loss [5]. Its cross-attention weights give a 14×14 heatmap over the image for every answer.


## Results

Exact-match accuracy (%) on the held-out PathVQA test split: 6,719 questions, 3,362 closed-ended (yes/no) and 3,357 open-ended.

| Model | Overall | Closed | Open |
|---|---|---|---|
| Trivial ("yes" for closed questions, the most common training answer for open ones) | 28.4 | 54.0 | 2.7 |
| Concatenation baseline (frozen ResNet-50 + BioBERT) | 58.4 | 86.8 | 30.0 |
| Baseline (Discriminative): ResNet-50 + BiomedBERT, cross-attention | 58.79 | 89.68 | 27.85 |
| Baseline (Generative): BLIP-VQA [6] | 59.77 | 87.80 | 31.69 |
| Option 1: ResNet-50 + BiomedBERT, class-balanced label smoothing | 59.59 | 89.80 | 29.34 |
| **Option 2: BiomedCLIP + BiomedBERT with LoRA, class-balanced label smoothing** | **62.11** | 89.05 | **35.12** |

Each number is the test accuracy printed by the notebook that trained the model. Two prediction files in `results/` come from other runs with the same settings, so they score slightly differently:

- `results/stage3_pathvqa_test_predictions.csv`: Baseline (Discriminative), 58.71 / 89.65 / 27.73, from [`notebooks/PathVQA Pipeline.ipynb`](notebooks/PathVQA%20Pipeline.ipynb).
- `results/option2_pathvqa_test_predictions.csv`: Option 2, 61.39 / 88.43 / 34.32.

Comparing the committed Option 1 and Option 2 prediction files (see [Tools and tests](#tools-and-tests)) gives Option 2 a gain of 1.80 points overall (95% bootstrap CI 1.01 to 2.56; McNemar p < 0.001) and 4.97 points on open-ended questions, and a loss of 1.37 points on closed-ended questions (p = 0.005).


## Models

- **Concatenation baseline.** Frozen ResNet-50 and BioBERT features, concatenated and classified over 782 answers by a small network. Explained with Grad-CAM. Notebooks 02–03.
- **Baseline (Discriminative).** ResNet-50 (7×7 grid of image regions) and BiomedBERT, fine-tuned end to end, with question tokens attending over the image regions; standard cross-entropy over 3,225 answers. Explained with its attention maps. Notebook 05 and `notebooks/PathVQA Pipeline.ipynb`. **This is the model in the Streamlit demo.**
- **Baseline (Generative).** BLIP-VQA (ViT-B/16 with a text decoder), trained to generate the answer. Its test predictions are in `results/stage3_pathvqa_blip_generative_predictions.csv`; its training notebook is not in this repository.
- **Option 1.** The discriminative architecture trained with class-balanced label smoothing (β = 0.999, ε = 0.05) to counter the long tail of 3,225 answers. `notebooks/pathvqa_pipeline_improvement_option_1.ipynb`.
- **Option 2.** BiomedCLIP ViT-B/16 (14×14 patch tokens) and BiomedBERT, both adapted with LoRA (r = 16, α = 32; 1.05% of the image encoder's parameters and 0.80% of the text encoder's are trained), cross-attention fusion, and class-balanced label smoothing. `notebooks/pathvqa_improvement_option_2.ipynb`.

**Additional experiment (radiology).** The discriminative cross-attention model was also trained on SLAKE [2] (notebook 04): 74.5% overall, 73.6% closed-ended and 75.0% open-ended on the 1,061 English test questions. In SLAKE, closed-ended questions also include those with a small fixed set of answers, such as left or right.


## Setup

Large files (data, cached features, checkpoints, results and figures) are in the team's shared Google Drive.
Notebooks 00–03 start from `notebooks/00_template.ipynb`, which mounts the Drive, installs the pinned requirements, sets the seed and copies the data to Colab's local disk.
See [docs/setup.md](docs/setup.md) for details.


## Running the notebooks

The notebooks run in Google Colab on a GPU (**Runtime > Change runtime type**; T4 or better). Notebooks 00–03 clone this repository's `main` branch and import `src/`; the others are self-contained. Run them in this order:

| Step | Notebook | What it does | Needs | Writes to the Drive |
|---|---|---|---|---|
| – | [`00_template`](notebooks/00_template.ipynb) | Starting point for new notebooks; not part of the pipeline | – | – |
| 1 | [`01_dataset_pathvqa`](notebooks/01_dataset_pathvqa.ipynb) | Downloads PathVQA from Hugging Face and checks the row counts. Run once. | – | `raw/*.parquet` |
| 2 | [`01_eda`](notebooks/01_eda.ipynb) | Optional exploration of PathVQA: question lengths and sample images | Step 1 | `figures/eda/` |
| 3 | [`02_question_encoder`](notebooks/02_question_encoder.ipynb) | Builds the concatenation baseline's 782-answer vocabulary and encodes every question with BioBERT | Step 1 | `features/answer_vocab.json`, `features/biobert/` |
| 4 | [`03_pathvqa_baseline`](notebooks/03_pathvqa_baseline.ipynb) | Extracts ResNet-50 features, trains and tests the concatenation baseline, and draws Grad-CAM maps | Steps 1 and 3 | `features/resnet50/`, `checkpoints/baseline_concat/best.pt`, `results/baseline_concat/`, `figures/baseline_concat/` |
| 5 | [`04_cross_attention_slake`](notebooks/04_cross_attention_slake.ipynb) | Additional experiment: trains and tests the cross-attention model on SLAKE and draws attention maps | SLAKE files at the top level of the Drive (see below) | `checkpoints/best_medvqa_r50_biomedbert.pt`, `checkpoints/stage3_test_predictions.csv` |
| 6 | [`05_cross_attention_pathvqa`](notebooks/05_cross_attention_pathvqa.ipynb) | Trains and tests Baseline (Discriminative) on PathVQA and draws attention maps | Nothing: it downloads PathVQA from Hugging Face itself | `checkpoints/best_medvqa_pathvqa_r50_biomedbert.pt`, `results/stage3_pathvqa_test_predictions.csv`, `figures/pathvqa_attn_sample_*.png` |
| 7 | [`PathVQA Pipeline`](notebooks/PathVQA%20Pipeline.ipynb) | A rerun of step 6 with the same settings; its checkpoint is the one the Streamlit demo uses | Nothing | Same files as step 6 |
| 8 | [`pathvqa_pipeline_improvement_option_1`](notebooks/pathvqa_pipeline_improvement_option_1.ipynb) | Trains and tests Option 1 and draws attention maps | Nothing | `checkpoints/option1_pathvqa_r50_biomedbert_best.pt`, `results/option1_pathvqa_test_predictions.csv`, `figures/option1_pathvqa_attn_sample_*.png` |
| 9 | [`pathvqa_improvement_option_2`](notebooks/pathvqa_improvement_option_2.ipynb) | Trains and tests Option 2 and draws attention maps | Nothing | `checkpoints/option2_pathvqa_biomedclip_lora_best.pt`, `results/option2_pathvqa_test_predictions.csv`, `figures/option2_pathvqa_attn_sample_*.png` |

Steps 5–9 do not depend on steps 1–4 or on each other. Notebooks 00–05 have an **Open in Colab** badge at the top; any notebook can also be opened from GitHub with **File > Open notebook > GitHub** in Colab.

**Training overwrites the saved results.** Notebook 04's CELL 5 and steps 6–9 retrain from scratch and overwrite the checkpoint and test predictions listed above (steps 6 and 7 write the same files). To evaluate the trained SLAKE model without retraining, put its checkpoint in `checkpoints/` and run notebook 04's CELL 1–3 and CELL 6 only, skipping CELL 4 and 5.

### Without access to the team's shared Drive

The notebooks look for the team's shared Drive. To run them with your own Google account:

1. In your own Google Drive, make a project folder, for example `My Drive/COMP647`, with five subfolders: `raw`, `features`, `checkpoints`, `results` and `figures`.
2. Point each notebook at that folder. This is the only code change needed:
   - Notebooks 00–03: in **Setup 2**, set `DRIVE_ROOT = "/content/drive/MyDrive/COMP647"`.
   - Notebook 04: in **CELL 1**, set `SHARED_DRIVE_DIR = '/content/drive/MyDrive/COMP647'`.
   - Notebook 05, `PathVQA Pipeline` and the Option 1 and Option 2 notebooks: replace each line or block that searches `/content/drive/Shareddrives` (from `matches = glob.glob(...)` to `SHARED_DRIVE_DIR = matches[0]`, or the single line `SHARED_DRIVE_DIR = glob.glob(...)[0]`) with `SHARED_DRIVE_DIR = '/content/drive/MyDrive/COMP647'`.
3. Get the data:
   - **PathVQA:** run notebook `01_dataset_pathvqa`, which downloads it into `raw/`. Steps 6–9 download their own copy.
   - **SLAKE:** download `train.json`, `validation.json`, `test.json` and `imgs.zip` from the Hugging Face copy [`BoKelvin/SLAKE`](https://huggingface.co/datasets/BoKelvin/SLAKE). These are the files the team used. Put them in the **top level** of your project folder, not in `raw/`, because that is where notebook 04 looks.
4. To skip training the discriminative models, download their checkpoints from the link in [How to run the Streamlit demo locally](#how-to-run-the-streamlit-demo-locally) into your `checkpoints/` folder.


## Tools and tests

```bash
# Compare two prediction files: accuracy, McNemar's test and 95% bootstrap confidence intervals
python -m src.evaluate --csv_a results/option1_pathvqa_test_predictions.csv --csv_b results/option2_pathvqa_test_predictions.csv
```

```bash
# Run the unit and smoke tests
pytest -v
```

`app.py` is a Gradio interface for Option 1 and Option 2 (`python app.py`). It looks for `checkpoints/option1_best.pt` and `checkpoints/option2_best.pt`, which are not the checkpoint names the notebooks save, and it does not yet load trained weights or the training answer vocabulary correctly, so its answers are not meaningful. Use the Streamlit demo below to try a trained model.


## How to run the Streamlit demo locally

A Streamlit app ([`app/streamlit_app.py`](app/streamlit_app.py)) answers questions about a pathology image with Baseline (Discriminative), the ResNet-50 + BiomedBERT cross-attention model trained on PathVQA, and shows the attention heatmap for the whole question or for any single word. It runs on a laptop CPU; no GPU is needed.

**You need:** Python 3.11, git, about 560 MB of disk space for the trained checkpoint, and an internet connection the first time the app starts. The commands below are for macOS and Linux; the Windows equivalents are noted where they differ.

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

### 4. Download the trained checkpoint

The checkpoint is about 560 MB, so it is kept on Google Drive instead of in git (`.gitignore` blocks `*.pt`). Create the folder it goes in:

```bash
mkdir checkpoints
```

Then download `best_medvqa_pathvqa_r50_biomedbert.pt` (559 MB) from the [shared checkpoints folder on Google Drive](https://drive.google.com/drive/folders/1o4kWybdE-NP_2ReAc8NN7P4WptVv3n2f?usp=sharing) into it, keeping the file name exactly as it is, so that it ends up at `checkpoints/best_medvqa_pathvqa_r50_biomedbert.pt`. Drive warns that it cannot scan files this large for viruses; choose **Download anyway**. The folder also holds the SLAKE checkpoint used by notebook 04, which the demo does not need.

To keep the checkpoint somewhere else, set `PATHVQA_CKPT` to its full path instead.

### 5. Start the app

```bash
streamlit run app/streamlit_app.py
```

Streamlit opens the app in your browser at http://localhost:8501. If that port is already in use, it picks the next free one (8502, 8503, ...) and prints the address in the terminal. Stop the app with **Ctrl+C** in the terminal.

### 6. Try it

1. In the sidebar, choose **Use an example** to load one of the two PathVQA test images in `app/examples/` with its question, or upload your own image and type a question.
2. Click **Ask**. The app shows the predicted answer and its confidence, the five most likely answers, and the attention heatmap. Use **Attention for** to see where a single word looked, and **Heatmap opacity** to adjust the overlay. For an example asked with its own question, it also reports whether the answer matches the reference.

The first question takes up to a minute, because the model is loaded and the BiomedBERT tokenizer is downloaded from Hugging Face. After that, answers take a second or two.

The model only knows pathology images like those in PathVQA, and it chooses among the 3,225 answers seen in its training data. Radiology scans or ordinary photos still get an answer, but it is meaningless; check the confidence.

### Troubleshooting

| Problem | Fix |
|---|---|
| `Checkpoint not found` | The file is missing from `checkpoints/` or has a different name, for example `best_medvqa_pathvqa_r50_biomedbert (1).pt` after a repeated download. Rename it to match step 4. Refreshing the page is enough; no restart is needed. |
| `OSError: Could not load this library: .../libtorchaudio...` or `Could not import module 'BertModel'` | An older `torchaudio` is installed in the same environment and does not match `torch` 2.14.1. Use the virtual environment from step 2, or run `pip uninstall torchaudio` (the app does not use it). Then stop the app with Ctrl+C and start it again, because the running process keeps the old state. |
| `streamlit: command not found` | The virtual environment is not active. Run `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`) and try again. |
| The first answer is slow, or fails offline | The first load downloads the BiomedBERT tokenizer from Hugging Face. Connect to the internet once; later runs use the cached copy. |

### Options

- `VQA_DEVICE`: `cpu`, `cuda` or `mps` (default: the fastest available), for example `VQA_DEVICE=cpu streamlit run app/streamlit_app.py`.
- `PATHVQA_CKPT`: path to the checkpoint, if it is not in `checkpoints/`.

### Adding example images

Sources and licences of the bundled examples are in [`app/examples/CREDITS.md`](app/examples/CREDITS.md). To add more, put the image files in `app/examples/` and list them in `app/examples/examples.json`:

```json
[
  {"file": "pathvqa_liver.jpg", "title": "Liver section", "question": "is there evidence of necrosis?", "answer": "yes"}
]
```

`title` and `answer` are optional. Check the dataset's licence before committing its images.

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
├── notebooks/             # Colab notebooks: 00–05, PathVQA Pipeline, Option 1 and Option 2
├── results/               # Held-out PathVQA test prediction CSVs
├── src/                   # Shared Python code (data, models, evaluation, explainability, inference)
├── tests/                 # pytest suite
├── requirements.txt       # Pinned dependencies
└── requirements-app.txt   # Requirements plus Streamlit, for the Streamlit demo
```

The three notebooks at the top level (`Multimodal_software_development.ipynb`, `PathVQA_Pipeline.ipynb` and `pathvqa_improvement_option_2_(1).ipynb`) are earlier Colab copies; the notebooks in `notebooks/` are the current versions.


## Contributors

* **Stanley Nwosu** (`Chibuchina`)
* **Louisa Masembe** (`lnm6`)
* **Isaiah McNealy** (`isaiahmcnealy`)
* **Desirae Sidney**


## References
 
[1] X. He, Z. Cai, W. Wei, Y. Zhang, L. Mou, E. Xing and P. Xie, "Towards Visual Question Answering on Pathology Images," in *Proc. ACL-IJCNLP*, 2021, pp. 708–718.
 
[2] B. Liu, L.-M. Zhan, L. Xu, L. Ma, Y. Yang and X.-M. Wu, "SLAKE: A Semantically-Labeled Knowledge-Enhanced Dataset for Medical Visual Question Answering," in *Proc. IEEE ISBI*, 2021.

[3] S. Zhang et al., "BiomedCLIP: A Multimodal Biomedical Foundation Model Pretrained from Fifteen Million Scientific Image-Text Pairs," arXiv:2303.00915, 2023.

[4] E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," in *Proc. ICLR*, 2022.

[5] Y. Cui, M. Jia, T.-Y. Lin, Y. Song and S. Belongie, "Class-Balanced Loss Based on Effective Number of Samples," in *Proc. IEEE/CVF CVPR*, 2019, pp. 9268–9277.

[6] J. Li, D. Li, C. Xiong and S. Hoi, "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation," in *Proc. ICML*, 2022, pp. 12888–12900.
