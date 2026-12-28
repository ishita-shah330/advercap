"""CAPTCHA image generation and Tesseract OCR evaluation utilities."""

from __future__ import annotations

import math
import os
import random
import re
import secrets
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import pytesseract

import config


class CaptchaTools:
    """Provides token generation, CAPTCHA rendering, and automated OCR testing."""

    W: int = config.CAPTCHA_W
    H: int = config.CAPTCHA_H
    EPS_SCHEDULE: list[float] = list(config.EPS_SCHEDULE)
    OCR_CFG: str = config.OCR_CFG

    def __init__(
        self,
        width: int | None = None,
        height: int | None = None,
        eps_schedule: Iterable[float] | None = None,
        ocr_cfg: str | None = None,
    ) -> None:
        if width is not None:
            self.W = width
        if height is not None:
            self.H = height
        if eps_schedule is not None:
            self.EPS_SCHEDULE = list(eps_schedule)
        if ocr_cfg is not None:
            self.OCR_CFG = ocr_cfg

        tess_cmd = config.find_tesseract_cmd()
        if tess_cmd:
            pytesseract.pytesseract.tesseract_cmd = tess_cmd
        self.tesseract_available = tess_cmd is not None

    @staticmethod
    def new_token(n: int = config.TOKEN_LEN) -> str:
        """Generate a random uppercase alphanumeric CAPTCHA token."""
        return "".join(secrets.choice(config.CHARSET) for _ in range(n))

    @staticmethod
    def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        """Load a clean TrueType font available on Windows/Linux with PIL fallback."""
        font_candidates = [
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
            r"C:\Windows\Fonts\consolab.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        for path in font_candidates:
            if os.path.isfile(path):
                try:
                    return ImageFont.truetype(path, size=size)
                except OSError:
                    continue
        return ImageFont.load_default()

    def render(self, token: str) -> Image.Image:
        """Render a human-readable base CAPTCHA image before FGSM perturbation."""
        # Subtle textured light background so humans read clearly and ResNet gradients stay rich
        rng = np.random.default_rng()
        bg = np.full((self.H, self.W, 3), 245, dtype=np.int16)
        grad_x = np.linspace(-8, 8, self.W, dtype=np.int16)[None, :, None]
        bg = np.clip(bg + grad_x + rng.integers(-4, 5, size=(self.H, self.W, 3)), 225, 255).astype(np.uint8)
        img = Image.fromarray(bg, mode="RGB")

        font = self._load_font(size=42)
        n = max(len(token), 1)
        slot_w = (self.W - 28) / n

        for idx, ch in enumerate(token):
            char_canvas = Image.new("RGBA", (60, 64), (0, 0, 0, 0))
            char_draw = ImageDraw.Draw(char_canvas)
            color = (
                random.randint(15, 55),
                random.randint(20, 65),
                random.randint(35, 85),
                255,
            )
            char_draw.text((12, 8), ch, font=font, fill=color)
            angle = random.uniform(-10.0, 10.0)
            rotated = char_canvas.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)

            x = int(14 + idx * slot_w + random.uniform(-2, 3))
            y = int((self.H - 64) / 2 + random.uniform(-4, 4))
            img.paste(rotated, (x, y), rotated)

        # Very light anti-alias smoothing; heavy noise is left to FGSM
        return img.filter(ImageFilter.SMOOTH_MORE) if False else img

    def ocr(self, img: Image.Image) -> str:
        """Run Tesseract OCR on a CAPTCHA image (via OpenCV preprocessing) to simulate a bot."""
        if not self.tesseract_available:
            # Refresh lookup in case PATH changed after startup
            tess_cmd = config.find_tesseract_cmd()
            if tess_cmd:
                pytesseract.pytesseract.tesseract_cmd = tess_cmd
                self.tesseract_available = True

        rgb = np.array(img.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        # Standard bot OCR preprocessing: upscale 2x + Otsu threshold
        scaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        _, thresh = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        try:
            raw = pytesseract.image_to_string(thresh, config=self.OCR_CFG)
        except pytesseract.TesseractNotFoundError as exc:
            raise RuntimeError(
                "Tesseract OCR executable not found. Install Tesseract-OCR or set TESSERACT_CMD."
            ) from exc

        cleaned = re.sub(r"[^A-Z0-9]", "", raw.upper())
        return cleaned

    @staticmethod
    def psnr(clean_img: Image.Image, adv_img: Image.Image) -> float:
        """Compute Peak Signal-to-Noise Ratio (dB) to measure visual quality preservation."""
        a = np.asarray(clean_img.convert("RGB"), dtype=np.float64)
        b = np.asarray(adv_img.convert("RGB"), dtype=np.float64)
        mse = float(np.mean((a - b) ** 2))
        if mse <= 1e-12:
            return 99.9
        return 20.0 * math.log10(255.0 / math.sqrt(mse))
