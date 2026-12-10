"""
Stage 1 Vision Pipeline for Medical Visual Question Answering (SLAKE Dataset).

Provides domain-safe image transformations, the PyTorch Dataset wrapper for
English SLAKE VQA samples, and the spatial visual encoder (`MedicalVisionEncoder`)
that outputs projected 49-token spatial grids ready for multimodal cross-attention.
"""

import json
import os
from typing import Any, Callable, Dict, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

# 1. Domain-Safe Transforms (Preserves anatomical laterality; avoids destructive crops)
train_transform: T.Compose = T.Compose([
    T.Resize((224, 224)),
    T.RandomRotation(degrees=10),
    T.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    T.ColorJitter(brightness=0.1, contrast=0.1),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

eval_transform: T.Compose = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# 2. SLAKE English Vision Dataset
class SLAKEVisionDataset(Dataset):
    """PyTorch Dataset for loading English QA pairs and radiology scans from SLAKE."""

    def __init__(
        self,
        json_path: str,
        img_root: str,
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
    ) -> None:
        with open(json_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        # Keep English QA pairs only
        self.samples = [item for item in raw_data if item.get("q_lang") == "en"]
        self.img_root = img_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        img_path = os.path.join(self.img_root, item["img_name"])

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return {
            "image": image,
            "img_id": item["img_id"],
            "img_name": item["img_name"],
            "question": item["question"],
            "answer": str(item["answer"]).strip().lower(),
        }


# 3. Spatial Vision Encoder
class MedicalVisionEncoder(nn.Module):
    """
    Extracts unpooled 7x7 spatial feature grids from a vision backbone and projects
    them into a sequence of 49 visual tokens for downstream cross-attention.

    Supported backbones:
      - 'resnet50' -> raw map (B, 2048, 7, 7) -> tokens (B, 49, out_dim)
      - 'swin_tiny_patch4_window7_224' -> raw map (B, 7, 7, 768) -> tokens (B, 49, out_dim)
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        out_dim: int = 512,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        # num_classes=0 and global_pool='' preserve the 7x7 spatial feature map
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )
        in_features = self.backbone.num_features

        # Project spatial features to the shared multimodal hidden dimension
        self.proj = nn.Sequential(
            nn.Linear(in_features, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone(x)
        if "swin" in self.backbone_name:
            # timm Swin returns (B, H, W, C) -> flatten spatial dims to (B, 49, C)
            b, h, w, c = feats.shape
            spatial_tokens = feats.reshape(b, h * w, c)
        else:
            # CNN backbones (e.g., ResNet-50) return (B, C, H, W) -> (B, 49, C)
            b, c, h, w = feats.shape
            spatial_tokens = (
                feats.permute(0, 2, 3, 1).contiguous().reshape(b, h * w, c)
            )

        projected_tokens = self.proj(spatial_tokens)  # (B, 49, out_dim)
        return projected_tokens, feats


if __name__ == "__main__":
    # Quick shape verification when run directly
    dummy_batch = torch.randn(2, 3, 224, 224)
    encoder = MedicalVisionEncoder(backbone_name="resnet50", pretrained=False, out_dim=512)
    tokens, raw_feats = encoder(dummy_batch)
    print(f"Projected tokens shape: {tokens.shape}")  # Expected: (2, 49, 512)
    print(f"Raw feature map shape:  {raw_feats.shape}")  # Expected: (2, 2048, 7, 7)
