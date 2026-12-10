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
