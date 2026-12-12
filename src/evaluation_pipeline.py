import json
import os
from typing import Dict, Optional, Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as T
from transformers import AutoTokenizer

from src.fusion_pipeline import MedVQAModel


def get_eval_transform(image_size: int = 224) -> T.Compose:
    """Returns deterministic ImageNet-normalized evaluation transforms."""
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def classifier_hidden_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> Optional[int]:
    """Returns the classifier's hidden width (512 for the PathVQA head), or None for the SLAKE head."""
    if "classifier.4.weight" in state_dict:
        return int(state_dict["classifier.0.weight"].shape[0])
    return None


def load_trained_medvqa(
    checkpoint_path: str,
    device: torch.device,
    vision_backbone: str = "resnet50",
    embed_dim: int = 512,
) -> Tuple[MedVQAModel, Dict[str, int], Dict[int, str]]:
    """Loads a saved MedVQAModel checkpoint (SLAKE or PathVQA head) along with its answer vocabulary."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    ans2idx = checkpoint["ans2idx"]
    idx2ans = checkpoint["idx2ans"]
    state_dict = checkpoint["model_state_dict"]

    # pretrained=False: every weight comes from the checkpoint, so skip the ImageNet / BiomedBERT downloads
    model = MedVQAModel(
        num_answers=len(ans2idx),
        vision_backbone=vision_backbone,
        embed_dim=embed_dim,
        classifier_hidden=classifier_hidden_from_state_dict(state_dict),
        pretrained=False,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, ans2idx, idx2ans


def evaluate_test_set(
    model: MedVQAModel,
    test_loader: DataLoader,
    idx2ans: Dict[int, str],
    device: torch.device,
    output_csv_path: str = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Evaluates a trained MedVQAModel on a held-out split and returns per-sample results and summary metrics."""
    model.eval()
    dataset = test_loader.dataset
    records = []
    sample_pointer = 0

    with torch.no_grad():
        for batch in test_loader:
            images = batch["images"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            logits, _ = model(images, input_ids, attention_mask)
            preds = logits.argmax(dim=-1).cpu()

            for pred, target in zip(preds, labels.cpu()):
                raw_item = dataset.samples[sample_pointer]
                sample_pointer += 1
                pred_str = idx2ans.get(pred.item(), "<UNK>")
                gt_str = str(raw_item["answer"]).strip().lower()
                is_correct = pred.item() == target.item()

                records.append({
                    "img_name": raw_item["img_name"],
                    "question": raw_item["question"],
                    "gt_answer": gt_str,
                    "pred_answer": pred_str,
                    "answer_type": raw_item.get("answer_type", "OPEN").upper(),
                    "content_type": raw_item.get("content_type", "Unknown"),
                    "modality": raw_item.get("modality", "Unknown"),
                    "correct": int(is_correct),
                })

    results_df = pd.DataFrame(records)
    metrics = {
        "overall_acc": float(results_df["correct"].mean() * 100.0),
        "closed_acc": float(
            results_df[results_df["answer_type"] == "CLOSED"]["correct"].mean() * 100.0
        ),
        "open_acc": float(
            results_df[results_df["answer_type"] == "OPEN"]["correct"].mean() * 100.0
        ),
    }

    if output_csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
        results_df.to_csv(output_csv_path, index=False)

    return results_df, metrics


def visualize_cross_attention(
    model: MedVQAModel,
    dataset,
    sample_idx: int,
    img_root: str,
    tokenizer: AutoTokenizer,
    idx2ans: Dict[int, str],
    device: torch.device,
    save_path: str = None,
) -> None:
    """Plots ground-truth anatomical boxes alongside the question-guided 7x7 cross-attention heatmap."""
    model.eval()
    item = dataset.samples[sample_idx]
    img_path = os.path.join(img_root, item["img_name"])
    det_path = os.path.join(os.path.dirname(img_path), "detection.json")

    with Image.open(img_path) as img:
        raw_img = img.convert("RGB")

    img_tensor = dataset[sample_idx]["image"].unsqueeze(0).to(device)
    encoded = tokenizer(
        [item["question"]],
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.no_grad():
        logits, attn_weights = model(img_tensor, input_ids, attention_mask)
        probs = torch.softmax(logits, dim=-1)
        conf, pred_idx = probs.max(dim=-1)
        pred_answer = idx2ans[pred_idx.item()]

    valid_len = int(attention_mask.sum().item())
    if valid_len > 2:
        token_attn = attn_weights[0, 1 : valid_len - 1, :].mean(dim=0)
    else:
        token_attn = attn_weights[0, :valid_len, :].mean(dim=0)

    attn_grid = token_attn.cpu().numpy().reshape(7, 7)
    attn_grid = (attn_grid - attn_grid.min()) / (attn_grid.max() - attn_grid.min() + 1e-8)

    heatmap = (
        np.array(
            Image.fromarray((attn_grid * 255).astype(np.uint8)).resize(
                (224, 224), Image.BILINEAR
            )
        )
        / 255.0
    )

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    disp_img = (img_tensor.squeeze(0).cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(raw_img)
    axes[0].set_title(
        f"Ground-Truth Anatomy ({item.get('modality', 'N/A')})\nScan: {item['img_name']}",
        fontsize=10,
    )
    axes[0].axis("off")

    if os.path.exists(det_path):
        with open(det_path, "r", encoding="utf-8") as f:
            detections = json.load(f)
        for det in detections:
            for label, bbox in det.items():
                x, y, w, h = bbox
                rect = patches.Rectangle(
                    (x, y), w, h, linewidth=2, edgecolor="lime", facecolor="none"
                )
                axes[0].add_patch(rect)
                axes[0].text(
                    x,
                    max(y - 4, 5),
                    label,
                    color="black",
                    fontsize=8,
                    bbox=dict(facecolor="lime", alpha=0.75, pad=1, edgecolor="none"),
                )

    axes[1].imshow(disp_img)
    axes[1].imshow(heatmap, cmap="jet", alpha=0.45)
    axes[1].set_title(
        f"Cross-Attention Spatial Focus (7x7 -> 224x224)\nPred: '{pred_answer}' ({conf.item() * 100:.1f}% conf)",
        fontsize=10,
    )
    axes[1].axis("off")

    status = "CORRECT" if pred_answer == str(item["answer"]).strip().lower() else "INCORRECT"
    plt.suptitle(
        f"[{status}] Q: {item['question']}  |  GT: '{item['answer']}'",
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.show()