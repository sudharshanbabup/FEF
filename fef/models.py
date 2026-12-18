"""fef/models.py -- backbones, CAM target layers, and cascading randomisation."""
from __future__ import annotations
import copy
import torch
import torch.nn as nn
from torchvision import models

BACKBONES = ("resnet18", "efficientnet_b0")
EXTRA_BACKBONES = ("vit_tiny",)          # version_8: transformer backbone


class GridTap(nn.Module):
    """Identity on a ViT token sequence that exposes the patch tokens as a map.

    The CAM family needs a [B, C, h, w] activation and its gradient.  A ViT
    carries patch tokens as [B, 1 + h*w, C].  This module reshapes the patch
    tokens into a grid, passes them through ``self.grid`` (an ``nn.Identity``
    on which hooks are registered) and reshapes them back, so the forward pass
    is unchanged while ``self.grid`` behaves like a convolutional feature map.
    """

    def __init__(self, inner: nn.Module, hw: int, n_prefix: int = 1):
        super().__init__()
        self.inner, self.hw, self.n_prefix = inner, hw, n_prefix
        self.grid = nn.Identity()

    def forward(self, x):
        x = self.inner(x)
        pre, tok = x[:, :self.n_prefix], x[:, self.n_prefix:]
        B, N, C = tok.shape
        g = self.grid(tok.transpose(1, 2).reshape(B, C, self.hw, self.hw))
        return torch.cat([pre, g.reshape(B, C, N).transpose(1, 2)], dim=1)


def _build_vit(num_classes: int, pretrained: bool, img_size: int = 176):
    import timm
    m = timm.create_model("vit_tiny_patch16_224.augreg_in21k_ft_in1k",
                          pretrained=pretrained, num_classes=num_classes,
                          img_size=img_size)
    hw = img_size // 16
    # Target layers follow the usual ViT CAM convention: the normalised input
    # of the last block (patch tokens still feed the class token through that
    # block's attention) and of the block before it (penultimate stage).
    m.blocks[-1].norm1 = GridTap(m.blocks[-1].norm1, hw)
    m.blocks[-2].norm1 = GridTap(m.blocks[-2].norm1, hw)
    return m, m.blocks[-1].norm1.grid, m.blocks[-2].norm1.grid


def _disable_inplace(module: nn.Module) -> None:
    """Turn off in-place activations.

    torchvision defaults to ``nn.ReLU(inplace=True)`` / ``nn.SiLU(inplace=True)``.
    In-place ops overwrite the tensors that forward hooks capture and that
    autograd needs for double-backward, which silently corrupts CAM activations
    and the Grad-CAM++ higher-order terms.  Disabling them is a no-op for the
    forward pass.
    """
    for m in module.modules():
        if hasattr(m, "inplace"):
            m.inplace = False


def build_model(name: str, num_classes: int, pretrained: bool = True, img_size: int = 176):
    """Return ``(model, final_conv_layer, penultimate_stage_layer)``.

    ``final_conv_layer`` is the last convolutional feature map (stride 32; 6x6
    for a 176x176 input) -- the universal target for the CAM family.

    ``penultimate_stage_layer`` is the last feature map of the preceding stage
    (stride 16; 11x11).  It is needed because at the terminal layer of a
    global-average-pool + linear head the gradient of the explained logit with
    respect to the feature map is spatially constant, which makes HiResCAM
    *provably identical* to Grad-CAM there (Draelos & Carin).  Evaluating
    HiResCAM one stage earlier is the only place it carries distinct
    information; the equivalence itself is verified in
    ``tests/test_attributions.py``.
    """
    if name == "resnet18":
        m = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        final, penult = m.layer4, m.layer3
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        final, penult = m.features[-1], m.features[5]
    elif name == "vit_tiny":
        m, final, penult = _build_vit(num_classes, pretrained, img_size)
    else:
        raise ValueError(f"unknown backbone {name!r}")
    _disable_inplace(m)
    return m, final, penult


# --------------------------------------------------------------------------- #
# Cascading weight randomisation (Adebayo et al., 2018)
# --------------------------------------------------------------------------- #
def _named_blocks(model: nn.Module, name: str) -> list[tuple[str, nn.Module]]:
    """Blocks ordered *output-first*, as the cascading test requires."""
    if name == "resnet18":
        order = [("fc", model.fc), ("layer4", model.layer4), ("layer3", model.layer3),
                 ("layer2", model.layer2), ("layer1", model.layer1),
                 ("conv1", model.conv1)]
    elif name == "efficientnet_b0":
        order = [("classifier", model.classifier)]
        order += [(f"features.{i}", model.features[i])
                  for i in range(len(model.features) - 1, -1, -1)]
    else:
        raise ValueError(name)
    return order


@torch.no_grad()
def cascading_randomisation(model: nn.Module, name: str, upto: str | None = None,
                            seed: int = 0) -> nn.Module:
    """Re-initialise blocks from the output layer down to (and including) ``upto``.

    ``upto=None`` randomises the whole network (the "full" cascade end-point).
    Returns a deep copy; the input model is untouched.
    """
    g = torch.Generator().manual_seed(seed)
    out = copy.deepcopy(model).eval()
    for bname, block in _named_blocks(out, name):
        for p in block.parameters():
            if p.dim() > 1:
                fan_in = p[0].numel()
                p.copy_(torch.randn(p.shape, generator=g) * (2.0 / fan_in) ** 0.5)
            else:
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
        if upto is not None and bname == upto:
            break
    return out
