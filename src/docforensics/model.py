"""Modelo de segmentação e inferência em imagem inteira."""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from .features import n_channels


def build_model(inputs, encoder: str = "resnet34", pretrained: bool = True) -> torch.nn.Module:
    """U-Net (Ronneberger et al., 2015) com encoder ResNet pré-treinado no ImageNet.
    Para entradas com != 3 canais, o smp adapta os pesos da primeira convolução."""
    return smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                    in_channels=n_channels(inputs), classes=1)


def use_amp(device: torch.device, setting="auto") -> bool:
    if setting is False or device.type != "cuda":
        return False
    if setting is True:
        return True
    # Pascal (GTX 10xx, capability 6.x) tem FP16 lento: só usa AMP a partir de Volta/Turing.
    return torch.cuda.get_device_capability(device)[0] >= 7


@torch.no_grad()
def predict(model, x: torch.Tensor, amp: bool = False) -> torch.Tensor:
    """x: Bx C x H x W -> probabilidades B x 1 x H x W (com padding para múltiplo de 32)."""
    h, w = x.shape[-2:]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        logits = model(x)
    return torch.sigmoid(logits.float())[..., :h, :w]
