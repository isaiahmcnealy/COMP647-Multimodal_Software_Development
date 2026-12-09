# Multimodal Clinical Visual Question Answering with Explainability

**Course:** COMP 647 — Multimodal Software Development  
**Team Members:** Stanley Nwosu, Louisa Masembe, Isaiah McNealy, and Desirae Sidney  

---

## Overview

This project implements an end-to-end **Multimodal Medical Visual Question Answering (Med-VQA)** system with spatial cross-attention explainability across two distinct clinical imaging domains: **Radiology (SLAKE)** and **Histopathology (PathVQA)**.

Given a medical scan or pathology slide and a natural-language clinical question, the model predicts an accurate diagnostic answer while producing $7 \times 7 \rightarrow 224 \times 224$ cross-attention heatmaps highlighting the exact anatomical or cellular regions driving its prediction.

---

## System Architecture

The pipeline is organized into three modular stages:

1. **Stage 1 — Spatial Vision Encoder (`src/vision_pipeline.py`):**
   * Uses a `ResNet-50` backbone (`timm`, `global_pool=''`) to preserve unpooled $7 \times 7 \times 2048$ spatial feature maps, flattened into **49 visual tokens** and projected to a 512-dimensional shared embedding space (`Linear -> LayerNorm -> GELU`).
   * Includes deterministic feature extraction (`slake_resnet50_spatial_fp16.pt`, 642 unique scans) to support rapid frozen-backbone fusion baselines.
2. **Stage 2 — Biomedical Text Encoder & Cross-Attention Fusion (`src/fusion_pipeline.py`):**
   * Encodes clinical questions with `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` and projects token embeddings into the 512-dimensional multimodal space.
   * Fuses modalities via **8-head Cross-Attention (`CrossAttentionFusion`)**, where question tokens attend directly over the 49 visual spatial patches, followed by residual LayerNorm, an FFN block, attention-masked mean pooling, and an MLP answer classifier.
   * Trained end-to-end using mixed precision (`AMP`), AdamW with differential learning rates (`3e-5` vision backbone, `2e-5` BiomedBERT, `1e-4` fusion/classifier heads), cosine warmup scheduling, and domain-safe image augmentations (no horizontal flips to preserve anatomical laterality).
3. **Stage 3 — Held-Out Evaluation & Spatial Explainability (`src/evaluation_pipeline.py`):**
   * Evaluates best validation checkpoints on held-out test splits, breaking down accuracy across **Overall**, **Closed-Ended** (`yes`/`no`), and **Open-Ended** clinical questions.
   * Extracts multi-head cross-attention weights over the $7 \times 7$ spatial grid and overlays bilinearly upsampled heatmaps onto clinical images for visual verification.

---

## Cross-Domain Benchmark Results

| Dataset | Medical Domain | Test Questions | Answer Classes | Overall Accuracy | Closed-Ended | Open-Ended |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SLAKE (EN)** | Radiology (CT, MRI, X-Ray) | 1,061 | 222 | **74.46%** | **73.56%** | **75.04%** |
| **PathVQA** | Histopathology Slides | 6,719 | 3,225 | **58.79%** | **89.68%** | **27.85%** |

### Key Findings
* **Strong Cross-Domain Generalization:** Without altering model hyperparameters or architecture, the `ResNet-50 + BiomedBERT + Cross-Attention` pipeline transfers seamlessly from macroscopic radiology scans (SLAKE) to microscopic pathology slides (PathVQA).
* **Closed- vs. Open-Ended Dynamics:** On PathVQA, binary diagnostic reasoning reaches **89.68%**, whereas exact-match open-ended classification spans **3,225** fine-grained pathology classes compared to **222** standardized radiology labels in SLAKE.
* **Clinical Explainability:** Cross-attention overlays verify that text queries ground onto relevant anatomical structures (e.g., lungs, liver, brain lesions) and histopathological tissue regions rather than background artifacts.

---

## Repository Structure

```text
COMP647-Multimodal_Software_Development/
├── README.md
├── requirements.txt
├── docs/
│   └── stage_1_vision_pipeline_documentation.md
├── notebooks/
│   └── multimodal_vqa_slake_and_pathvqa.ipynb
└── src/
    ├── vision_pipeline.py         # Stage 1: Spatial ResNet-50 encoder & fp16 feature caching
    ├── fusion_pipeline.py         # Stage 2: BiomedBERT encoder, CrossAttentionFusion & MedVQAModel
    └── evaluation_pipeline.py     # Stage 3: Held-out test evaluation & attention heatmap generation
```

---

## Quickstart & Reproduction

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Datasets & Shared Drive Artifacts
* **SLAKE (English Subset):** Place `train.json`, `validation.json`, `test.json`, and `imgs.zip` in the data root.
* **PathVQA:** Automatically loaded via Hugging Face (`flaviagiammarino/path-vqa`) or local disk (`load_from_disk`).
* **Saved Artifacts (Google Shared Drive):**
  * `checkpoints/best_medvqa_r50_biomedbert.pt` & `checkpoints/best_medvqa_pathvqa_r50_biomedbert.pt`
  * `features/slake_resnet50_spatial_fp16.pt`
  * `results/stage3_test_predictions.csv` & `results/stage3_pathvqa_test_predictions.csv`
  * `figures/` (cross-attention explainability visualizations)

### 3. Run End-to-End Training & Evaluation
Open `notebooks/multimodal_vqa_slake_and_pathvqa.ipynb` in Google Colab with a **T4 GPU** runtime enabled and run all cells to reproduce training, test metrics, and attention heatmaps.