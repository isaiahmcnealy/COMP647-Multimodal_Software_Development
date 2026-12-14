import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassBalancedLabelSmoothingLoss(nn.Module):
    """Class-Balanced Loss with Label Smoothing for long-tail VQA vocabularies."""

    def __init__(self, class_counts, beta: float = 0.999, smoothing: float = 0.05):
        super().__init__()
        self.smoothing = smoothing
        counts = np.asarray(class_counts, dtype=np.float64)
        counts = np.maximum(counts, 1.0)
        effective_num = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / effective_num
        weights = weights / np.sum(weights) * len(counts)
        self.register_buffer("class_weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            smooth_dist = torch.full_like(log_probs, self.smoothing / (num_classes - 1))
            smooth_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        sample_weights = self.class_weights[targets]
        per_sample_loss = -(smooth_dist * log_probs).sum(dim=-1)
        return (per_sample_loss * sample_weights).mean()
