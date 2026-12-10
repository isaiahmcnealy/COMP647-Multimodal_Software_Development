## Stage 2 & Stage 3: Multimodal Cross-Attention & Held-Out SLAKE Results

### Architecture Summary
* **Spatial Vision Encoder (`src/vision_pipeline.py`):** Pretrained `ResNet-50` preserving the unpooled $7 \times 7$ spatial feature map projected to **49 visual tokens** `(B, 49, 512)` with domain-safe augmentations (no horizontal flips).
* **Biomedical Text Encoder (`src/fusion_pipeline.py`):** `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` projected into the shared 512-dimensional embedding space `(B, L, 512)`.
* **Cross-Attention Fusion & Classifier (`src/fusion_pipeline.py`):** 8-head `nn.MultiheadAttention` where question tokens query the 49 anatomical patches, followed by masked mean pooling and a linear classification head over the English training answer vocabulary.

### Held-Out Test Set Benchmark (`test.json` — 1,061 English Questions)

| Evaluation Split / Question Format | Sample Count | Accuracy (%) |
| :--- | :---: | :---: |
| **Validation Set (Best Checkpoint — Epoch 9)** | 1,053 | **76.16%** |
| **Held-Out Test Set (Overall)** | **1,061** | **74.46%** |
| — Closed-Ended Questions (`Yes`/`No`, Binary) | 416 | **73.56%** |
| — Open-Ended Questions (Organ, Modality, Abnormality, etc.) | 645 | **75.04%** |

#### Test Accuracy by Clinical Question Category

| Clinical Category (`content_type`) | Question Count | Test Accuracy (%) |
| :--- | :---: | :---: |
| **Color** | 34 | 94.12% |
| **Modality** | 108 | 92.59% |
| **Plane** | 58 | 87.93% |
| **Size** | 65 | 83.08% |
| **Organ** | 253 | 77.47% |
| **Shape** | 7 | 71.43% |
| **Knowledge Graph (KG)** | 148 | 68.92% |
| **Abnormality** | 150 | 65.33% |
| **Position** | 186 | 63.98% |
| **Quantity** | 52 | 63.46% |