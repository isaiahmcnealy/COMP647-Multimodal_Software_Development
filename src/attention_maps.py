"""Turns cross-attention weights into 7x7 spatial maps and image overlays.

Shared by the evaluation notebooks (src/evaluation_pipeline.py) and the Streamlit demo (src/demo_inference.py),
so both draw exactly the same heatmap.
"""
from typing import List, Sequence, Tuple

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image

GRID_SIZE = 7  # ResNet-50 at 224x224 gives a 7x7 feature map (49 image regions)


def normalize_grid(grid: np.ndarray) -> np.ndarray:
    """Min-max normalizes a map to [0, 1]."""
    return (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)


def question_attention_grid(attn_weights: torch.Tensor, attention_mask: torch.Tensor) -> np.ndarray:
    """
    Question-level map: averages the head-averaged attention rows of the question's content tokens
    ([CLS] and [SEP] excluded) for the first item in the batch.

    attn_weights: (B, L, 49) as returned by MedVQAModel.forward. attention_mask: (B, L).
    Returns a normalized (7, 7) array.
    """
    valid_len = int(attention_mask[0].sum().item())
    if valid_len > 2:
        token_attn = attn_weights[0, 1 : valid_len - 1, :].mean(dim=0)
    else:
        token_attn = attn_weights[0, :valid_len, :].mean(dim=0)
    grid = token_attn.float().cpu().numpy().reshape(GRID_SIZE, GRID_SIZE)
    return normalize_grid(grid)


def word_attention_grids(
    tokens: Sequence[str], attn_weights: torch.Tensor
) -> List[Tuple[str, np.ndarray]]:
    """
    Per-word maps for the first item in the batch. WordPiece pieces ("necro", "##sis") are merged back into
    whole words by averaging their rows. `tokens` are the non-padding tokens, [CLS] and [SEP] included.

    Returns (word, normalized 7x7 map) pairs in question order; repeated words stay separate entries.
    """
    rows = attn_weights[0].float().cpu().numpy()  # (L, 49)
    words: List[Tuple[str, List[int]]] = []
    for i in range(1, len(tokens) - 1):  # skip [CLS] and [SEP]
        token = tokens[i]
        if token.startswith("##") and words:
            text, idxs = words[-1]
            words[-1] = (text + token[2:], idxs + [i])
        else:
            words.append((token, [i]))
    return [
        (text, normalize_grid(rows[idxs].mean(axis=0).reshape(GRID_SIZE, GRID_SIZE)))
        for text, idxs in words
    ]


def upsample_grid(grid: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Bilinearly upsamples a [0, 1] map to `size` = (width, height). Returns floats in [0, 1]."""
    small = Image.fromarray((grid * 255).astype(np.uint8))
    return np.array(small.resize(size, Image.BILINEAR)) / 255.0


def overlay_heatmap(
    image: Image.Image, grid: np.ndarray, alpha: float = 0.45, cmap: str = "jet"
) -> Image.Image:
    """Blends a coloured heatmap of `grid` over `image`, at the image's own size."""
    base = image.convert("RGB")
    heat = upsample_grid(grid, base.size)
    colored = (colormaps[cmap](heat)[..., :3] * 255).astype(np.uint8)
    return Image.blend(base, Image.fromarray(colored), alpha)
