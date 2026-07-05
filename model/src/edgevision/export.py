"""Export a pretrained MobileNetV2 (ImageNet-1k) to ONNX, and its class labels."""

from __future__ import annotations

from pathlib import Path

import torch
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

_WEIGHTS = MobileNet_V2_Weights.IMAGENET1K_V2


def export_fp32(path: Path) -> Path:
    """Export MobileNetV2 to an FP32 ONNX graph with a dynamic batch axis."""
    model = mobilenet_v2(weights=_WEIGHTS).eval()
    dummy = torch.randn(1, 3, 224, 224)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13,
        dynamo=False,
    )
    return path


def imagenet_labels() -> list[str]:
    """The 1000 ImageNet class names, in output-index order."""
    return list(_WEIGHTS.meta["categories"])
