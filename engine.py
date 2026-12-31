"""PyTorch ResNet-18 MI-FGSM + EoT adversarial CAPTCHA generation engine."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from captcha_tools import CaptchaTools
import config


class AdverCapEngine:
    """Generates MI-FGSM + EoT adversarial CAPTCHAs and verifies bot resistance via OCR."""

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

        # 3x3 mild Gaussian kernel for differentiable EoT transform
        k = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
            device=self.device,
        )
        k = (k / k.sum()).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        self._gauss_kernel = k

    @staticmethod
    def _load_resnet18(pretrained: bool) -> nn.Module:
        """Load ResNet-18 proxy model with graceful offline fallback."""
        if pretrained:
            try:
                weights = models.ResNet18_Weights.DEFAULT
                return models.resnet18(weights=weights)
            except Exception:
                return models.resnet18(weights=None)
        return models.resnet18(weights=None)

    def _eot_transform(self, x: torch.Tensor) -> torch.Tensor:
        """
        Expectation over Transformation (EoT): random slight resize (0.9x-1.1x)
        and mild Gaussian blur so perturbations survive screenshots & compression.
        """
        _, _, h, w = x.shape
        scale = random.uniform(0.9, 1.1)
        nh = max(8, int(round(h * scale)))
        nw = max(8, int(round(w * scale)))
        resized = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)

        # Center crop or pad back to (h, w)
        if nh > h:
            top = (nh - h) // 2
            resized = resized[:, :, top : top + h, :]
        elif nh < h:
            pad_top = (h - nh) // 2
            pad_bot = h - nh - pad_top
            resized = F.pad(resized, (0, 0, pad_top, pad_bot), mode="replicate")

        if nw > w:
            left = (nw - w) // 2
            resized = resized[:, :, :, left : left + w]
        elif nw < w:
            pad_left = (w - nw) // 2
            pad_right = w - nw - pad_left
            resized = F.pad(resized, (pad_left, pad_right, 0, 0), mode="replicate")

        if random.random() < 0.75:
            resized = F.conv2d(resized, self._gauss_kernel, padding=1, groups=3)
        return resized

    def mi_fgsm(
        self,
        img: Image.Image,
        eps: float,
        steps: int = config.MI_FGSM_STEPS,
        decay: float = config.MI_FGSM_DECAY,
        eot_samples: int = config.EOT_SAMPLES,
    ) -> Image.Image:
        """
        Apply Momentum Iterative FGSM (MI-FGSM) wrapped in EoT so perturbations
        avoid 0/255 saturation clipping and transfer across unseen models.
        """
        if eps <= 0.0:
            return img.copy()

        steps = max(1, int(steps))
        eot_samples = max(1, int(eot_samples))
        alpha = float(eps) / float(steps)

        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        x_orig = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        x_adv = x_orig.clone()
        momentum = torch.zeros_like(x_orig)

        with torch.no_grad():
            base_logits = self.model((x_orig - self._mean) / self._std)
            target = base_logits.argmax(dim=1)

        for _ in range(steps):
            grad_accum = torch.zeros_like(x_orig)
            for _ in range(eot_samples):
                x_var = x_adv.detach().clone().requires_grad_(True)
                x_t = self._eot_transform(x_var)
                logits = self.model((x_t - self._mean) / self._std)
                loss_val = self.loss(logits, target)
                self.model.zero_grad(set_to_none=True)
                loss_val.backward()
                if x_var.grad is not None:
                    grad_accum += x_var.grad.detach()

            grad = grad_accum / float(eot_samples)
            norm = grad.abs().mean().clamp(min=1e-8)
            momentum = float(decay) * momentum + (grad / norm)

            x_adv = x_adv + alpha * momentum.sign()
            # Keep strictly inside L-inf ball around x_orig and [0, 1]
            delta = torch.clamp(x_adv - x_orig, -float(eps), float(eps))
            x_adv = torch.clamp(x_orig + delta, 0.0, 1.0)

        out_np = (x_adv.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(out_np, mode="RGB")

    def fgsm(self, img: Image.Image, eps: float) -> Image.Image:
        """Backwards-compatible alias delegating to MI-FGSM + EoT."""
        return self.mi_fgsm(img, eps)

    def generate(
        self,
        token: str | None = None,
        animated: bool = config.ANIMATED_CAPTCHA,
    ) -> dict[str, Any]:
        """
        Render a luminance-equalized CAPTCHA, apply MI-FGSM + EoT starting at the
        sweet-spot epsilon (0.045), verify Tesseract OCR failure, and optionally
        split strokes across animated WebP frames.
        """
        secret_token = (token or self.tools.new_token()).upper()
        bg, fg_layer, _ = self.tools.render_layers(secret_token)
        comp = bg.convert("RGBA")
        comp.alpha_composite(self.tools._apply_diagonal_hatch(fg_layer, phase=0))
        base_img = comp.convert("RGB")

        chosen_img = base_img
        chosen_eps = config.DEFAULT_EPSILON
        ocr_out = ""
        blinded = 0

        for eps in self.tools.EPS_SCHEDULE:
            adv_img = self.mi_fgsm(base_img, eps)
            ocr_out = self.tools.ocr(adv_img)
            blinded = int(ocr_out != secret_token)
            chosen_img = adv_img
            chosen_eps = float(eps)
            if blinded == 1:
                break

        frames = (
            self.tools.build_animated_frames(bg, fg_layer, base_img, chosen_img, num_frames=3)
            if animated
            else None
        )

        return {
            "token": secret_token,
            "image": chosen_img,
            "frames": frames,
            "base_image": base_img,
            "epsilon": chosen_eps,
            "ocr_output": ocr_out,
            "blinded": blinded,
            "psnr": self.tools.psnr(base_img, chosen_img),
        }
