import os
import pandas as pd
import torch
import gradio as gr
from transformers import AutoTokenizer
from src.models import PathVQAOption1Model, PathVQAOption2Model
from src.inference import predict_single

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOKENIZER_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"


def load_answer_vocab():
    csv_path = "results/option2_pathvqa_test_predictions.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        for col in ["gt_answer", "true_answer", "ground_truth", "answer", "target", "label"]:
            if col in df.columns:
                unique_ans = sorted(df[col].dropna().astype(str).unique().tolist())
                return {i: ans for i, ans in enumerate(unique_ans)}
    return {0: "yes", 1: "no", 2: "tissue", 3: "epithelial cells", 4: "adenocarcinoma"}


IDX_TO_ANSWER = load_answer_vocab()
TOKENIZER = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
MODEL_CACHE = {}


def get_model(variant: str):
    if variant not in MODEL_CACHE:
        num_classes = max(len(IDX_TO_ANSWER), 3225)
        if "Option 2" in variant:
            model = PathVQAOption2Model(num_answers=num_classes).to(DEVICE)
            ckpt = "checkpoints/option2_best.pt"
        else:
            model = PathVQAOption1Model(num_answers=num_classes, pretrained_vision=True).to(DEVICE)
            ckpt = "checkpoints/option1_best.pt"
        if os.path.exists(ckpt):
            state = torch.load(ckpt, map_location=DEVICE)
            model.load_state_dict(state, strict=False)
        MODEL_CACHE[variant] = model
    return MODEL_CACHE[variant]


def run_vqa(image, question, variant):
    if image is None or not question.strip():
        return {"Please provide both an image and a question": 1.0}, None
    model = get_model(variant)
    use_clip = "Option 2" in variant
    preds, heatmap = predict_single(
        model=model,
        tokenizer=TOKENIZER,
        pil_img=image,
        question=question,
        idx_to_answer=IDX_TO_ANSWER,
        device=DEVICE,
        use_clip_norm=use_clip,
        top_k=5,
    )
    return preds, heatmap


demo = gr.Interface(
    fn=run_vqa,
    inputs=[
        gr.Image(type="pil", label="Clinical Medical Image (Histopathology / Radiology)"),
        gr.Textbox(lines=2, placeholder="e.g., Is there evidence of malignant gland formation?", label="Clinical Question"),
        gr.Radio(
            choices=[
                "Option 2: BiomedCLIP ViT-B/16 (14x14) + BiomedBERT + LoRA (62.11% Test Acc)",
                "Option 1: ResNet-50 (7x7) + BiomedBERT + CB-Smoothing (59.59% Test Acc)",
            ],
            value="Option 2: BiomedCLIP ViT-B/16 (14x14) + BiomedBERT + LoRA (62.11% Test Acc)",
            label="Model Architecture",
        ),
    ],
    outputs=[
        gr.Label(num_top_classes=5, label="Top-5 Predicted Clinical Answers"),
        gr.Image(type="pil", label="Cross-Attention Spatial Grounding Heatmap"),
    ],
    title="Multimodal Clinical Visual Question Answering with Spatial Explainability",
    description="COMP 647 — Upload a medical slide or scan, ask a diagnostic question, and inspect both the predicted answer and spatial cross-attention grounding.",
)

if __name__ == "__main__":
    demo.launch(share=False)
