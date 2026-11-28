"""CIFAR-style ResNets.

torchvision's ResNet with the ImageNet stem swapped for the CIFAR stem:
3x3 stride-1 first convolution and no max-pool, so a 32x32 input reaches the
first residual stage at 32x32. Reusing torchvision's blocks keeps the models
compatible with Torch-Pruning's dependency graph, ONNX export and quantization
tooling, and makes module names identical across all runs.
"""
import torch.nn as nn
from torchvision.models import resnet18, resnet50

_BUILDERS = {"resnet18": resnet18, "resnet50": resnet50}


def build_model(name: str, num_classes: int = 100) -> nn.Module:
    if name not in _BUILDERS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(_BUILDERS)}")
    model = _BUILDERS[name](weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    # Same init as torchvision applies to its own convs.
    nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
    return model


def count_params(model: nn.Module, nonzero: bool = False) -> int:
    if nonzero:
        return int(sum((p != 0).sum().item() for p in model.parameters()))
    return int(sum(p.numel() for p in model.parameters()))
