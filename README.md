# Multimodal Clinical Visual Question Answering with Explainability

Given a pathology image and a question about it, the model predicts a short answer
along with a Grad-CAM heatmap of the image regions, along with attention weights
over words that support the answer.


## Setup

Large files (data, cached features, checkpoints, figures and results) are in a
shared Google Drive. Every notebook starts from the template, that mounts the Drive,
installing the pinned requirements, setting the seed and copying the data to Colab's local disk.

## Data

Uses **PathVQZ** [1], a pathology question-answering dataset built from educational
library. We use the publicly available version on Hugging Face, [`flaviagiammarino/path-vqa`](https://huggingface.co/datasets/flaviagiammarino/path-vqa),
which keeps only images referenced by questions.

| Split | QA pairs |
|---|---|
| Train | 19,654 |
| Validation | 6,259 |
| Test | 6,719 |
| **Total** | **32,632** (4,289 images) |

- **Format:** 13 parquet files with 3 columns: `image`(raw image), `question` and `answer`. A question counts as a yes/no when its answer is 'yes' or 'no'.
- **Question types:** Around nearly half (49.6%) of the questions are yes/no. The remainder are open-ended with 3225 distinct answers in train.
- **Storage:** The parquet files are in raw/ on the shared drive, then downloaded and checked against the split sizes above in [`notebooks/01_dataset_pathvqa.ipynb`](notebooks/01_dataset_pathvqa.ipynb) which was run once when setting up the project.
- **Notes:** The images were a mix of microscopic slides, photos and diagrams, and in varying sizes (resized to 224x224 for the models). The SLAKE files were an alternative dataset considered earlier in the project and were retained in `raw/slake/` for reference.




