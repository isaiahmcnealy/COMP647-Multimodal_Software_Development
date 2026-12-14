# Multimodal Clinical Visual Question Answering with Explainability

**COMP 647 — Multimodal Software Development**

Given a clinical medical image and a natural-language question about it, our multimodal Visual Question Answering (VQA) models predict an accurate diagnostic answer and highlight the exact spatial regions of the image relied upon for the decision.

---

## 1. Medical Domains & Datasets

1. **PathVQA (Histopathology):**
   * **Scale:** 32,632 question–answer pairs across 4,998 pathology slides (`19,654` train / `6,259` validation / `6,719` held-out test QA pairs; `3,225` answer classes).
   * **Question Types:** Balanced split of closed-ended binary questions (`yes`/`no`) and open-ended clinical questions (*what*, *where*, *how*, *why*).
2. **SLAKE 1.0 (Radiology):**
   * **Scale:** Semantically labeled multi-modal radiology dataset covering CT, MRI, and X-ray scans across major anatomical structures with bounding-box annotations for spatial grounding verification.

---

## 2. Repository Structure

```text
COMP647-Multimodal_Software_Development/
├── docs/                  # Architecture notes, pipeline design, and evaluation reports
├── notebooks/             # End-to-end Google Colab training, evaluation, and ablation notebooks
│   ├── PathVQA Pipeline.ipynb
│   ├── pathvqa_pipeline_improvement_option_1.ipynb
│   └── pathvqa_improvement_option_2.ipynb
├── src/                   # Modular Python source code (datasets, models, fusion, explainability)
├── results/               # Held-out test set prediction CSVs (6,719 QA pairs per PathVQA model)
├── figures/               # Cross-attention spatial heatmaps (7x7 ResNet-50 & 14x14 BiomedCLIP)
├── requirements.txt       # Reproducible Python & PyTorch dependencies
└── README.md              # Project overview and benchmark results
```

---

## 3. Model Architectures & Progression

* **Concatenation Baseline (SLAKE & Early Exploration):** Frozen `ResNet-50` visual features concatenated with `BioBERT` text embeddings and classified via a lightweight MLP, explained using **Grad-CAM**.
* **PathVQA Discriminative Baseline:** Fine-tuned ImageNet `ResNet-50` (`7×7` spatial grid) + `BiomedBERT-base` with cross-attention fusion trained under standard Cross-Entropy loss.
* **PathVQA Generative Baseline:** End-to-end `BLIP-VQA` (`ViT-B/16` + text decoder) trained with autoregressive language modeling.
* **PathVQA Option 1 (Class-Balanced Regularization):** `ResNet-50` (`7×7`) + `BiomedBERT-base` trained with **Class-Balanced Label Smoothing** ($\beta = 0.999, \epsilon = 0.05$) to mitigate severe long-tail class imbalance across 3,225 pathology answers.
* **PathVQA Option 2 (Domain-Adapted Foundation Backbone + LoRA):** `BiomedCLIP ViT-B/16` (`14×14` dense spatial tokens, pretrained on PMC-15M) + `BiomedBERT-base` adapted via **PEFT LoRA** ($r = 16, \alpha = 32$) and trained with Class-Balanced Label Smoothing ($\beta = 0.999, \epsilon = 0.05$).

---

## 4. PathVQA Held-Out Test Set Benchmark Results ($N = 6,719$)

| Model Variant | Vision Backbone | Text Backbone & Adaptation | Training Objective | Overall Acc. | Closed Acc. (`yes`/`no`) | Open-Ended Acc. |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Baseline (Discriminative)** | ResNet-50 (`7×7`, ImageNet) | BiomedBERT-base (Full fine-tune) | Cross-Entropy | 58.79% | 89.68% | 27.85% |
| **Baseline (Generative)** | BLIP-VQA ViT-B/16 | BLIP Text Decoder (Seq2Seq) | Autoregressive LM | 59.77% | 87.80% | 31.69% |
| **Option 1 (Upgraded ResNet)** | ResNet-50 (`7×7`, ImageNet) | BiomedBERT-base (Full fine-tune) | CB-Label Smoothing ($\beta=0.999, \epsilon=0.05$) | **59.59%** | **89.80%** | **29.34%** |
| **Option 2 (BiomedCLIP + LoRA)** | BiomedCLIP ViT-B/16 (`14×14`, PMC-15M) | BiomedBERT-base + LoRA ($r=16, \alpha=32$) | CB-Label Smoothing ($\beta=0.999, \epsilon=0.05$) | **62.11%** | **89.05%** | **35.12%** |

### Key Findings
* **Domain-Specific Vision + High Spatial Resolution:** Replacing ImageNet `ResNet-50` (`7×7` = 49 tokens) with PMC-15M `BiomedCLIP ViT-B/16` (`14×14` = 196 tokens) yields a **+2.52%** overall accuracy gain ($p < 0.0001$, paired McNemar's test) and a **+5.78%** gain on open-ended pathology questions ($p < 0.0001$) over Option 1, while preserving closed-ended statistical parity ($p > 0.15$).
* **Parameter Efficiency:** LoRA adapts only **1.05%** of vision parameters and **0.80%** of text parameters, preventing catastrophic overfitting on fine-grained medical vocabulary.
* **Spatial Explainability:** Cross-attention maps in `figures/` demonstrate tighter localization on diagnostic cellular structures when upgrading from `7×7` ResNet grids to `14×14` BiomedCLIP patch tokens.

---

## 5. Quickstart & Reproducibility

```bash
# 1. Clone the repository
git clone [https://github.com/isaiahmcnealy/COMP647-Multimodal_Software_Development.git](https://github.com/isaiahmcnealy/COMP647-Multimodal_Software_Development.git)
cd COMP647-Multimodal_Software_Development

# 2. Install dependencies
pip install -r requirements.txt
```

To reproduce training, evaluation, and attention visualization on PathVQA, open any notebook inside `notebooks/` in Google Colab (T4/A100 GPU) and run all cells; PathVQA splits load automatically from Hugging Face (`flaviagiammarino/path-vqa`).

---


### Modular Software Package, Interactive Demo & Testing

```bash
# 1. Run paired statistical evaluation (McNemar's test + 95% bootstrap CIs) on saved test CSVs
python -m src.evaluate --csv_a results/option1_pathvqa_test_predictions.csv --csv_b results/option2_pathvqa_test_predictions.csv

# 2. Launch the interactive Gradio Clinical VQA & Attention Heatmap web app
python app.py

# 3. Run the automated unit & smoke test suite
pytest -v
```
---

## 6. Contributors

* **Isaiah McNealy** (`isaiahmcnealy`)
* **Louisa Masembe** (`lnm6`)
* **Chibuchina Stanley Nwosu** (`Chibuchina`)
