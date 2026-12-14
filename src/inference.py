import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from transformers import AutoTokenizer


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(use_clip_norm: bool = True):
    mean, std = (CLIP_MEAN, CLIP_STD) if use_clip_norm else (IMAGENET_MEAN, IMAGENET_STD)
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def overlay_attention_heatmap(pil_img: Image.Image, attn_map: torch.Tensor, alpha: float = 0.45) -> Image.Image:
    base = pil_img.convert("RGB").resize((224, 224))
    attn = attn_map.detach().cpu().float()
    attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-8)
    upsampled = F.interpolate(
        attn.unsqueeze(0).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False
    ).squeeze().numpy()

    r = np.clip(2.0 * upsampled, 0.0, 1.0)
    g = np.clip(2.0 * upsampled - 0.5, 0.0, 1.0)
    b = np.clip(1.0 - 2.0 * upsampled, 0.0, 1.0) * 0.3
    heat = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)

    blended = (1.0 - alpha) * np.asarray(base, dtype=np.float32) + alpha * heat.astype(np.float32)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


@torch.no_grad()
def predict_single(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    pil_img: Image.Image,
    question: str,
    idx_to_answer: dict,
    device: str = "cpu",
    use_clip_norm: bool = True,
    top_k: int = 5,
):
    model.eval()
    tfm = build_transform(use_clip_norm=use_clip_norm)
    img_tensor = tfm(pil_img.convert("RGB")).unsqueeze(0).to(device)
    enc = tokenizer(
        question, padding="max_length", truncation=True, max_length=32, return_tensors="pt"
    )
    logits, attn_map = model(
        img_tensor, enc["input_ids"].to(device), enc["attention_mask"].to(device)
    )
    probs = torch.softmax(logits, dim=-1).squeeze(0)
    top_probs, top_indices = torch.topk(probs, k=min(top_k, probs.size(0)))

    predictions = {
        idx_to_answer.get(int(idx), f"class_{int(idx)}"): float(prob)
        for prob, idx in zip(top_probs, top_indices)
    }
    heatmap_img = overlay_attention_heatmap(pil_img, attn_map.squeeze(0))
    return predictions, heatmap_img
