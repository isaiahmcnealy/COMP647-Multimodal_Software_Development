import json
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from src.vision_pipeline import MedicalVisionEncoder


# 1. Answer Vocabulary Builder
def build_answer_vocab(train_json_path: str) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Builds answer-to-index and index-to-answer mappings from English SLAKE training data."""
    with open(train_json_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    unique_answers = sorted({
        str(item["answer"]).strip().lower()
        for item in raw_data
        if item.get("q_lang") == "en"
    })
    ans2idx = {ans: idx for idx, ans in enumerate(unique_answers)}
    idx2ans = {idx: ans for ans, idx in ans2idx.items()}
    return ans2idx, idx2ans


# 2. Biomedical Text Encoder
class MedicalTextEncoder(nn.Module):
    """Encodes clinical questions into token embeddings projected to `out_dim` (512)."""

    def __init__(
        self,
        model_name: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        out_dim: int = 512,
        freeze_backbone: bool = False,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if pretrained:
            self.encoder = AutoModel.from_pretrained(model_name)
        else:
            # Same architecture without downloading the weights (used when a trained checkpoint is loaded next)
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_name))
        hidden_size = self.encoder.config.hidden_size  # 768 for BERT-base

        if freeze_backbone:
            for param in self.encoder.parameters():
                param.requires_grad = False

        self.proj = nn.Sequential(
            nn.Linear(hidden_size, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # outputs.last_hidden_state: (B, seq_len, 768) -> projected: (B, seq_len, 512)
        return self.proj(outputs.last_hidden_state)


# 3. Multimodal Cross-Attention Fusion
class CrossAttentionFusion(nn.Module):
    """Aligns question tokens (Queries) with 49 visual spatial tokens (Keys/Values)."""

    def __init__(self, embed_dim: int = 512, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(
        self,
        text_tokens: torch.Tensor,
        visual_tokens: torch.Tensor,
        text_padding_mask: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Query = Text (B, L, 512), Key/Value = Vision (B, 49, 512)
        attn_out, attn_weights = self.cross_attn(
            query=text_tokens,
            key=visual_tokens,
            value=visual_tokens,
        )
        fused = self.norm1(text_tokens + attn_out)
        fused = self.norm2(fused + self.ffn(fused))

        # Mean-pool across non-padded text tokens to form a single multimodal vector (B, 512)
        if text_padding_mask is not None:
            mask = text_padding_mask.unsqueeze(-1).float()  # (B, L, 1)
            pooled = (fused * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        else:
            pooled = fused.mean(dim=1)

        return pooled, attn_weights


# 4. Complete End-to-End Med-VQA Model
class MedVQAModel(nn.Module):
    """Combines Stage 1 Vision Encoder, Biomedical Text Encoder, Cross-Attention, and Classifier."""

    def __init__(
        self,
        num_answers: int,
        vision_backbone: str = "resnet50",
        text_backbone: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        embed_dim: int = 512,
        classifier_hidden: Optional[int] = None,
        pretrained: bool = True,
    ) -> None:
        """
        classifier_hidden: None gives the SLAKE head (Dropout -> Linear). An integer adds one hidden
            layer (Linear -> LayerNorm -> GELU -> Dropout -> Linear), the head trained on PathVQA (512).
        pretrained: False builds the encoders without downloading ImageNet / BiomedBERT weights,
            for when a trained checkpoint is loaded straight afterwards.
        """
        super().__init__()
        self.vision_encoder = MedicalVisionEncoder(
            backbone_name=vision_backbone, pretrained=pretrained, out_dim=embed_dim
        )
        self.text_encoder = MedicalTextEncoder(
            model_name=text_backbone, out_dim=embed_dim, pretrained=pretrained
        )
        self.fusion = CrossAttentionFusion(embed_dim=embed_dim, num_heads=8)
        if classifier_hidden is None:
            self.classifier = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(embed_dim, num_answers),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Linear(embed_dim, classifier_hidden),
                nn.LayerNorm(classifier_hidden),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(classifier_hidden, num_answers),
            )

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        visual_tokens, _ = self.vision_encoder(images)           # (B, 49, 512)
        text_tokens = self.text_encoder(input_ids, attention_mask)  # (B, L, 512)
        fused_vec, attn_weights = self.fusion(
            text_tokens, visual_tokens, text_padding_mask=attention_mask
        )
        logits = self.classifier(fused_vec)                      # (B, num_answers)
        return logits, attn_weights