import torch
from PIL import Image
from src.losses import ClassBalancedLabelSmoothingLoss
from src.models import PathVQAOption1Model
from src.inference import overlay_attention_heatmap


def test_class_balanced_label_smoothing_loss():
    counts = [1000, 100, 10, 2]
    criterion = ClassBalancedLabelSmoothingLoss(class_counts=counts, beta=0.999, smoothing=0.05)
    logits = torch.randn(4, 4, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 3])
    loss = criterion(logits, targets)
    assert loss.ndim == 0 and loss.item() > 0
    loss.backward()
    assert logits.grad is not None


def test_option1_forward_and_attention_grid():
    model = PathVQAOption1Model(num_answers=10, pretrained_vision=False)
    images = torch.randn(2, 3, 224, 224)
    input_ids = torch.randint(0, 100, (2, 16))
    attention_mask = torch.ones(2, 16, dtype=torch.long)
    logits, attn_map = model(images, input_ids, attention_mask)
    assert logits.shape == (2, 10)
    assert attn_map.shape == (2, 7, 7)


def test_heatmap_overlay_output():
    dummy_img = Image.new("RGB", (300, 300), color=(180, 120, 150))
    dummy_attn = torch.rand(14, 14)
    out = overlay_attention_heatmap(dummy_img, dummy_attn)
    assert out.size == (224, 224)
