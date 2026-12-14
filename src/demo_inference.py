"""Single-question inference for a trained cross-attention MedVQA checkpoint (used by the Streamlit demo).

Example:
    predictor = VQAPredictor("checkpoints/best_medvqa_pathvqa_r50_biomedbert.pt")
    pred = predictor.predict(Image.open("slide.png"), "Is there evidence of necrosis?")
    print(pred.answer, pred.confidence)
    overlay_heatmap(image, pred.attention_grid).save("attention.png")
"""
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer

from src.attention_maps import question_attention_grid, word_attention_grids
from src.evaluation_pipeline import get_eval_transform, load_trained_medvqa

TEXT_BACKBONE = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
MAX_QUESTION_TOKENS = 64  # same limit as training


def pick_device(device: str = "auto") -> torch.device:
    """'auto' picks CUDA, then Apple MPS, then CPU."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class Prediction:
    answer: str
    confidence: float                                  # probability of `answer`, 0-1
    top_k: List[Tuple[str, float]]                     # (answer, probability), most likely first
    attention_grid: np.ndarray                         # (7, 7) question-level map, normalized
    word_grids: List[Tuple[str, np.ndarray]] = field(default_factory=list)  # (word, 7x7 map)
    truncated: bool = False                            # question was cut at MAX_QUESTION_TOKENS


class VQAPredictor:
    """Loads one checkpoint (SLAKE or PathVQA) once and answers questions about single images."""

    def __init__(self, checkpoint_path: str, device: str = "auto", text_backbone: str = TEXT_BACKBONE):
        self.device = pick_device(device)
        self.model, self.ans2idx, self.idx2ans = load_trained_medvqa(checkpoint_path, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(text_backbone)
        self.transform = get_eval_transform()

    @property
    def num_answers(self) -> int:
        return len(self.ans2idx)

    @torch.no_grad()
    def predict(self, image: Image.Image, question: str, k: int = 5) -> Prediction:
        question = question.strip()
        if not question:
            raise ValueError("The question is empty.")

        pixels = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        encoded = self.tokenizer(
            [question], truncation=True, max_length=MAX_QUESTION_TOKENS, return_tensors="pt"
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        truncated = len(self.tokenizer(question)["input_ids"]) > MAX_QUESTION_TOKENS

        logits, attn_weights = self.model(pixels, input_ids, attention_mask)
        probs = torch.softmax(logits.float(), dim=-1)[0].cpu()
        top_p, top_i = probs.topk(min(k, probs.numel()))
        top_k = [(self.idx2ans[int(i)], float(p)) for p, i in zip(top_p, top_i)]

        valid_len = int(attention_mask[0].sum().item())
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0, :valid_len].tolist())

        return Prediction(
            answer=top_k[0][0],
            confidence=top_k[0][1],
            top_k=top_k,
            attention_grid=question_attention_grid(attn_weights, attention_mask),
            word_grids=word_attention_grids(tokens, attn_weights),
            truncated=truncated,
        )
