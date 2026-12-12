Medical Visual Question Answering (Med-VQA) — Stage 1: Vision Pipeline & Spatial Feature Extraction
This repository documents Stage 1 of our Multimodal Medical VQA project (COMP 647), built on the SLAKE 1.0 dataset. This stage implements a domain-safe medical image preprocessing pipeline, a spatial vision encoder (`ResNet-50` / `Swin Transformer`) that preserves local anatomical grid tokens for downstream cross-attention, and a verification suite for inspecting bounding boxes and spatial activation maps.
📋 Table of Contents
Overview & Architecture
Dataset Structure (SLAKE 1.0)
Domain-Safe Preprocessing & Augmentations
Spatial Vision Encoder
Google Colab & Shared Drive Setup
Verification & Visual Diagnostics
Next Steps (Stage 2)
🧠 Overview & Architecture
Standard vision encoders typically apply global average pooling (GAP) to collapse a 2D feature map into a single 1D vector. In medical VQA, collapsing spatial information makes it difficult for the model to answer region-specific questions (e.g., "Which organ is enlarged on the left side?" or "Is there a nodule in the upper lobe?").
To solve this, Stage 1 implements a Spatial Tokenization Pipeline:
English QA Filtering: Filters raw SLAKE annotations (`train.json`, `validation.json`, `test.json`) to retain English question-answer pairs (`q_lang == 'en'`).
Anatomically Safe Augmentation: Applies subtle geometric and intensity transformations while strictly avoiding horizontal flips or aggressive crops that would corrupt left/right clinical laterality or cut off peripheral pathology.
Spatial Feature Extraction: Extracts a $7 \times 7$ spatial feature grid from the vision backbone, flattens it into 49 spatial visual tokens, and projects each token into a shared $512$-dimensional multimodal embedding space ready for cross-attention with text embeddings.
📂 Dataset Structure (SLAKE 1.0)
Our project data is hosted on Google Shared Drive (`Multimodal Software Development. COMP 647`) and extracted locally in Colab during runtime for fast I/O:
```
SLAKE_ROOT/
├── train.json          # Training QA pairs (filtered to q_lang == 'en')
├── validation.json     # Validation QA pairs
├── test.json           # Test QA pairs
├── KG.zip              # Medical Knowledge Graph triples (used in later stages)
└── imgs/               # Extracted from imgs.zip
    ├── xmlab0/
    │   ├── source.jpg      # Medical scan (CT, MRI, X-Ray)
    │   ├── detection.json  # Ground-truth organ/pathology bounding boxes
    │   └── ...
    └── ...

```
🛡️ Domain-Safe Preprocessing & Augmentations
Medical scans require strict preservation of anatomical orientation and diagnostic features:
Transform	Training (`train_transform`)	Evaluation (`eval_transform`)	Clinical Rationale
Resize	`(224, 224)`	`(224, 224)`	Standardizes input resolution for ResNet/Swin backbones.
Horizontal Flip	❌ Disabled	❌ Disabled	Flipping reverses left/right anatomy (e.g., situs inversus, left vs. right lung), invalidating laterality questions.
Random Rotation	$\pm 10^\circ$	❌ Disabled	Simulates minor patient positioning variance without disorienting anatomical structures.
Random Affine	Translate $\pm 5%$, Scale $0.95\text{–}1.05$	❌ Disabled	Minor spatial jitter without cropping out peripheral lesions.
Color Jitter	Brightness $\pm 10%$, Contrast $\pm 10%$	❌ Disabled	Simulates scanner exposure/windowing differences while preserving tissue contrast.
Normalization	ImageNet Mean/Std	ImageNet Mean/Std	Aligns pixel distributions with pretrained `timm` backbone weights.
🏗️ Spatial Vision Encoder
Implemented in `MedicalVisionEncoder` (`timm` backend):
Supported Backbones:
`resnet50`: Produces raw feature maps of shape `(B, 2048, 7, 7)`.
`swin_tiny_patch4_window7_224`: Produces raw feature maps of shape `(B, 7, 7, 768)`.
Spatial Preservation: Configured with `num_classes=0` and `global_pool=''` to retain the $7 \times 7 = 49$ spatial patches.
Multimodal Projection Head:

$$
\text{Linear}(C_{\text{in}} \rightarrow 512) \rightarrow \text{LayerNorm}(512) \rightarrow \text{GELU}
$$
Outputs:
`projected_tokens`: Tensor of shape `(B, 49, 512)` for multimodal cross-attention.
`feats`: Unprojected spatial feature map `(B, C, 7, 7)` retained for Grad-CAM interpretability and spatial energy visualization.
🚀 Google Colab & Shared Drive Setup
To prevent Google Drive FUSE I/O bottlenecks when loading thousands of images during training, `imgs.zip` is extracted to Colab's local SSD (`/content/slake_data`) at session startup:
```
import os
import zipfile
from google.colab import drive

drive.mount('/content/drive')

SHARED_DRIVE_DIR = '/content/drive/Shareddrives/Multimodal Software Development. COMP 647'
LOCAL_DATA_DIR = '/content/slake_data'
os.makedirs(LOCAL_DATA_DIR, exist_ok=True)

imgs_zip_path = os.path.join(SHARED_DRIVE_DIR, 'imgs.zip')
if not os.path.exists(os.path.join(LOCAL_DATA_DIR, 'imgs')):
    with zipfile.ZipFile(imgs_zip_path, 'r') as zip_ref:
        zip_ref.extractall(LOCAL_DATA_DIR)

```
Dependencies
```
pip install torch torchvision timm pillow matplotlib numpy

```
🔍 Verification & Visual Diagnostics
The `visualize_slake_sample()` diagnostic utility generates a 3-panel verification figure for any dataset index:
Original Scan + Ground-Truth Detections: Renders the raw scan overlaid with organ/lesion bounding boxes parsed from `detection.json`.
Domain-Safe Augmented Input: Un-normalizes and displays the exact $224 \times 224$ tensor fed into the vision encoder.
7×7 Spatial Activation Overlay: Computes the L2 norm across the 2048 ResNet-50 channels at each of the $7 \times 7$ grid locations and upsamples the resulting heatmap over the scan to verify spatial feature alignment.
🗺️ Next Steps (Stage 2)
[ ] Implement the Biomedical Text Encoder (e.g., `BioBERT` / `PubMedBERT`) to tokenize and encode SLAKE questions.
[ ] Build the Cross-Attention Multimodal Fusion Module combining the `(B, 49, 512)` visual tokens with question token embeddings.
[ ] Construct the Answer Vocabulary & Classification/Generation Head for closed-ended and open-ended VQA evaluation.

## PathVQA Multimodal Experiments (Option 1 & Option 2)

Domain-adapted multimodal VQA architectures for histopathology slide interpretation on **PathVQA** (19,654 train / 6,259 val / 6,719 test QA pairs; 3,225 answer classes).

### Added Artifacts
- `notebooks/`: End-to-end Google Colab training & evaluation notebooks (Option 1 & Option 2)
- `results/`: Held-out test set predictions (`6,719` QA pairs per model)
- `figures/`: Cross-attention spatial heatmaps (`7x7` ResNet-50 & `14x14` BiomedCLIP)

### Held-Out Test Set Benchmark Results (6,719 Questions)

| Model Variant | Vision Backbone | Text Backbone & Adaptation | Training Objective | Overall Acc. | Closed Acc. (`yes`/`no`) | Open-Ended Acc. |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Baseline (Discriminative)** | ResNet-50 (`7x7`, ImageNet) | BiomedBERT-base (Full fine-tune) | Cross-Entropy | 58.79% | 89.68% | 27.85% |
| **Baseline (Generative)** | BLIP-VQA ViT-B/16 | BLIP Text Decoder (Seq2Seq) | Autoregressive LM | 59.77% | 87.80% | 31.69% |
| **Option 1 (Upgraded ResNet)** | ResNet-50 (`7x7`, ImageNet) | BiomedBERT-base (Full fine-tune) | CB-Label Smoothing (`beta=0.999, eps=0.05`) | **59.59%** | **89.80%** | **29.34%** |
| **Option 2 (BiomedCLIP + LoRA)** | BiomedCLIP ViT-B/16 (`14x14`, PMC-15M) | BiomedBERT-base + PEFT LoRA (`r=16, alpha=32`) | CB-Label Smoothing (`beta=0.999, eps=0.05`) | **62.11%** | **89.05%** | **35.12%** |
