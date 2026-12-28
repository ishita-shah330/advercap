"""PyTorch ResNet-18 FGSM adversarial CAPTCHA generation engine."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models

from captcha_tools import CaptchaTools


class AdverCapEngine:
    """Generates FGSM-perturbed CAPTCHA images and verifies bot resistance via OCR."""

    def __init__(self, pretrained: bool = True, tools: CaptchaTools | None = None) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tools = tools or CaptchaTools()

        self.model = self._load_resnet18(pretrained=pretrained).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self.loss = nn.CrossEntropyLoss()

        # ImageNet channel statistics for ResNet-18 input normalization
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @staticmethod
    def _load_resnet18(pretrained: bool) -> nn.Module:
        """Load ResNet-18 proxy model with graceful offline fallback."""
        if pretrained:
            try:
                weights = models.ResNet18_Weights.DEFAULT
                return models.resnet18(weights=weights)
            except Exception:
                # Fallback if pretrained weights cannot be downloaded offline
                return models.resnet18(weights=None)
        return models.resnet18(weights=None)

    def fgsm(self, img: Image.Image, eps: float) -> Image.Image:
        """Apply Fast Gradient Sign Method perturbation of strength `eps` to `img`."""
        if eps <= 0.0:
            return img.copy()

        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        # [1, 3, H, W] in [0, 1]
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        x.requires_grad_(True)

        x_norm = (x - self._mean) / self._std
        logits = self.model(x_norm)
        target = logits.argmax(dim=1)

        self.model.zero_grad(set_to_none=True)
        loss_val = self.loss(logits, target)
        loss_val.backward()

        grad_sign = x.grad.detach().sign()
        perturbed = torch.clamp(x.detach() + float(eps) * grad_sign, 0.0, 1.0)

        out_np = (perturbed.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(out_np, mode="RGB")

    def generate(self, token: str | None = None) -> dict[str, Any]:
        """
        Render a CAPTCHA and adaptively step through EPS_SCHEDULE until Tesseract OCR
        is fooled or the maximum epsilon cap is reached.
        """
        secret_token = (token or self.tools.new_token()).upper()
        base_img = self.tools.render(secret_token)

        chosen_img = base_img
        chosen_eps = 0.0
        ocr_out = ""
        blinded = 0

        for eps in self.tools.EPS_SCHEDULE:
            adv_img = self.fgsm(base_img, eps)
            ocr_out = self.tools.ocr(adv_img)
            blinded = int(ocr_out != secret_token)
            chosen_img = adv_img
            chosen_eps = float(eps)
            if blinded == 1:
                break

        return {
            "token": secret_token,
            "image": chosen_img,
            "base_image": base_img,
            "epsilon": chosen_eps,
            "ocr_output": ocr_out,
            "blinded": blinded,
            "psnr": self.tools.psnr(base_img, chosen_img),
        }
