import math
import torch
import torch.nn as nn
import torchvision.models as tv_models
from transformers import AutoModel
from peft import LoraConfig, get_peft_model


class CrossModalAttentionFusion(nn.Module):
    """Multi-head cross-attention where question tokens attend over spatial image patches."""

    def __init__(self, hidden_dim: int = 512, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, text_feats: torch.Tensor, visual_tokens: torch.Tensor):
        attn_out, attn_weights = self.cross_attn(
            query=text_feats, key=visual_tokens, value=visual_tokens, need_weights=True
        )
        fused = self.norm1(text_feats + attn_out)
        fused = self.norm2(fused + self.ffn(fused))
        spatial_attn = attn_weights.mean(dim=1)
        return fused[:, 0, :], spatial_attn


class PathVQAOption1Model(nn.Module):
    """Option 1: ImageNet ResNet-50 (7x7 spatial grid) + BiomedBERT-base + Cross-Attention."""

    def __init__(
        self,
        num_answers: int = 3225,
        text_model_name: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        hidden_dim: int = 512,
        pretrained_vision: bool = True,
    ):
        super().__init__()
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained_vision else None
        backbone = tv_models.resnet50(weights=weights)
        self.vision_encoder = nn.Sequential(*list(backbone.children())[:-2])
        self.visual_proj = nn.Linear(2048, hidden_dim)

        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, hidden_dim)

        self.fusion = CrossModalAttentionFusion(hidden_dim=hidden_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_answers),
        )

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        vis_map = self.vision_encoder(images)
        B, C, H, W = vis_map.shape
        vis_tokens = vis_map.flatten(2).transpose(1, 2)
        vis_tokens = self.visual_proj(vis_tokens)

        txt_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        txt_feats = self.text_proj(txt_out)

        pooled, spatial_attn = self.fusion(txt_feats, vis_tokens)
        logits = self.classifier(pooled)
        grid_size = int(math.sqrt(spatial_attn.size(-1)))
        attn_map = spatial_attn.view(B, grid_size, grid_size)
        return logits, attn_map


class PathVQAOption2Model(nn.Module):
    """Option 2: BiomedCLIP ViT-B/16 (14x14 spatial grid) + BiomedBERT-base + PEFT LoRA."""

    def __init__(
        self,
        num_answers: int = 3225,
        clip_model_name: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        text_model_name: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        hidden_dim: int = 512,
        lora_r: int = 16,
        lora_alpha: int = 32,
    ):
        super().__init__()
        import open_clip  # Lazy import so Option 1 & unit tests do not require open_clip_torch

        clip_model, _ = open_clip.create_model_from_pretrained(clip_model_name)
        self.vision_trunk = clip_model.visual.trunk

        for p in self.vision_trunk.parameters():
            p.requires_grad = False
        vis_lora_cfg = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, target_modules=["qkv", "proj"], lora_dropout=0.1
        )
        self.vision_trunk = get_peft_model(self.vision_trunk, vis_lora_cfg)
        self.visual_proj = nn.Linear(768, hidden_dim)

        base_text = AutoModel.from_pretrained(text_model_name)
        txt_lora_cfg = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, target_modules=["query", "value"], lora_dropout=0.1
        )
        self.text_encoder = get_peft_model(base_text, txt_lora_cfg)
        self.text_proj = nn.Linear(base_text.config.hidden_size, hidden_dim)

        self.fusion = CrossModalAttentionFusion(hidden_dim=hidden_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_answers),
        )

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        tokens = self.vision_trunk.forward_features(images)[:, 1:, :]
        vis_tokens = self.visual_proj(tokens)

        txt_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        txt_feats = self.text_proj(txt_out)

        pooled, spatial_attn = self.fusion(txt_feats, vis_tokens)
        logits = self.classifier(pooled)
        B = images.size(0)
        grid_size = int(math.sqrt(spatial_attn.size(-1)))
        attn_map = spatial_attn.view(B, grid_size, grid_size)
        return logits, attn_map
