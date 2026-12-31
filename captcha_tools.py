"""CAPTCHA rendering (luminance-equalized + animated stroke split) and OCR utilities."""

from __future__ import annotations

import io
import math
import os
import random
import re
import secrets
from typing import Callable, Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytesseract

import config


class CaptchaTools:
    """Provides token generation, anti-VLM/anti-threshold rendering, and OCR testing."""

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
        """Load a bold TrueType font available on Windows/Linux with PIL fallback."""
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

    @staticmethod
    def _color_at_luminance(rgb_seed: tuple[int, int, int], target_y: float) -> tuple[int, int, int]:
        """Scale/shift an RGB hue so its Rec. 601 luminance matches `target_y`."""
        r, g, b = rgb_seed
        cur_y = 0.299 * r + 0.587 * g + 0.114 * b
        if cur_y < 1.0:
            return (int(target_y), int(target_y), int(target_y))
        scale = target_y / cur_y
        sr, sg, sb = r * scale, g * scale, b * scale
        # Blend toward target_y gray if any channel overflows 255
        max_ch = max(sr, sg, sb)
        if max_ch > 245.0:
            t = (245.0 - target_y) / max(max_ch - target_y, 1.0)
            sr = target_y + (sr - target_y) * t
            sg = target_y + (sg - target_y) * t
            sb = target_y + (sb - target_y) * t
        return (
            int(np.clip(round(sr), 10, 245)),
            int(np.clip(round(sg), 10, 245)),
            int(np.clip(round(sb), 10, 245)),
        )

    def _build_equalized_background(self, lum_center: float = 124.0) -> Image.Image:
        """
        Build a mid-tone textured background whose pixel luminance sits in the same
        ~100-148 band as the foreground characters so Otsu thresholding fails.
        """
        rng = np.random.default_rng()
        yy, xx = np.mgrid[0 : self.H, 0 : self.W].astype(np.float32)

        # Smooth multi-frequency plasma wave in cool/slate/teal mid-tones
        wave = (
            np.sin(xx / 19.0 + rng.uniform(0, 6.28))
            + np.cos(yy / 13.0 + rng.uniform(0, 6.28))
            + 0.7 * np.sin((xx + yy) / 23.0 + rng.uniform(0, 6.28))
        ) / 2.7

        r = lum_center - 32.0 + 18.0 * wave + rng.normal(0, 6.5, (self.H, self.W))
        g = lum_center + 4.0 + 12.0 * np.cos(xx / 29.0) + rng.normal(0, 6.5, (self.H, self.W))
        b = lum_center + 38.0 - 16.0 * wave + rng.normal(0, 6.5, (self.H, self.W))

        bg = np.stack([r, g, b], axis=-1)
        # Re-center each pixel's luminance softly into [102, 146]
        lum = 0.299 * bg[..., 0] + 0.587 * bg[..., 1] + 0.114 * bg[..., 2]
        target = np.clip(lum_center + 14.0 * wave, 104.0, 144.0)
        bg = bg + (target - lum)[..., None]
        bg = np.clip(bg, 20, 235).astype(np.uint8)
        return Image.fromarray(bg, mode="RGB")

    def _draw_distractor_curves(
        self,
        draw: ImageDraw.ImageDraw,
        palette: list[tuple[int, int, int]],
        count: int = 4,
    ) -> None:
        """Draw 3-4 distractor curves matching character stroke thickness and luminance."""
        for _ in range(count):
            col = (*random.choice(palette), 235)
            width = random.choice([2, 3])
            pts: list[tuple[float, float]] = []
            y = random.uniform(10, self.H - 10)
            steps = random.randint(4, 6)
            for s in range(steps + 1):
                px = -8 + (self.W + 16) * (s / steps) + random.uniform(-6, 6)
                py = np.clip(y + random.uniform(-18, 18), 6, self.H - 6)
                y = float(py)
                pts.append((px, py))
            draw.line(pts, fill=col, width=width, joint="curve")

    def render_layers(self, token: str) -> tuple[Image.Image, Image.Image, list[tuple[int, int, int]]]:
        """
        Render (background_rgb, warped_text_rgba, fg_palette) with negative kerning,
        -12..+12 deg character rotation, wave warp, and equalized luminance.
        """
        lum_center = random.uniform(118.0, 130.0)
        bg = self._build_equalized_background(lum_center=lum_center)

        # Warm/vivid foreground hues calibrated to the exact same luminance band as bg
        hue_seeds = [
            (225, 82, 56),   # coral-orange
            (218, 128, 36),  # amber-gold
            (215, 62, 132),  # magenta-rose
            (182, 146, 38),  # warm ochre
            (220, 74, 92),   # crimson-coral
        ]
        fg_palette = [
            self._color_at_luminance(seed, random.uniform(108.0, 140.0))
            for seed in hue_seeds
        ]

        text_layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        font = self._load_font(size=40)
        n = max(len(token), 1)
        # Negative kerning: tighten character spacing so letters touch/slightly overlap
        step = (self.W - 44) / max(n, 1) * 0.80
        total_span = step * (n - 1) + 40
        start_x = max(12.0, (self.W - total_span) / 2.0)

        for idx, ch in enumerate(token):
            char_canvas = Image.new("RGBA", (62, 66), (0, 0, 0, 0))
            char_draw = ImageDraw.Draw(char_canvas)
            col = (*random.choice(fg_palette), 255)
            # Bold stroke feel via subtle 1px stroke + fill in same luminance palette
            char_draw.text((13, 9), ch, font=font, fill=col, stroke_width=1, stroke_fill=col)
            angle = random.uniform(-12.0, 12.0)
            rotated = char_canvas.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)

            x = int(start_x + idx * step + random.uniform(-2.0, 2.0))
            y = int((self.H - 66) / 2 + random.uniform(-5.0, 5.0))
            text_layer.alpha_composite(rotated, (max(0, min(self.W - 62, x)), y))

        # Apply mild sinusoidal wave warp across the character layer to break bounding boxes
        arr = np.array(text_layer)
        map_y, map_x = np.indices((self.H, self.W), dtype=np.float32)
        amp_y = random.uniform(1.8, 3.2)
        amp_x = random.uniform(1.4, 2.6)
        phase1 = random.uniform(0, 6.28)
        phase2 = random.uniform(0, 6.28)
        src_x = map_x + amp_x * np.sin(map_y / 12.0 + phase1)
        src_y = map_y + amp_y * np.sin(map_x / 22.0 + phase2)
        warped_arr = cv2.remap(
            arr,
            src_x,
            src_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        warped_layer = Image.fromarray(warped_arr, mode="RGBA")

        curve_draw = ImageDraw.Draw(warped_layer)
        self._draw_distractor_curves(curve_draw, fg_palette, count=random.randint(3, 4))

        return bg, warped_layer, fg_palette

    def render(self, token: str) -> Image.Image:
        """Render the full single-frame composite CAPTCHA image before adversarial attack."""
        bg, fg_layer, _ = self.render_layers(token)
        comp = bg.convert("RGBA")
        comp.alpha_composite(fg_layer)
        return comp.convert("RGB")

    def build_animated_frames(
        self,
        bg: Image.Image,
        fg_layer: Image.Image,
        base_img: Image.Image,
        adv_img: Image.Image,
        num_frames: int = 3,
    ) -> list[Image.Image]:
        """
        Split character strokes across `num_frames` fast frames so single-frame VLM
        screenshots see incomplete stroke fragments while human vision fuses the full text.
        Preserves the exact MI-FGSM perturbation delta on every frame.
        """
        fg_np = np.array(fg_layer)
        bg_np = np.array(bg.convert("RGB"), dtype=np.float32)
        delta = np.array(adv_img, dtype=np.float32) - np.array(base_img, dtype=np.float32)

        yy, xx = np.indices((self.H, self.W))
        # Interleaved diagonal stripe bands: each frame shows ~55% of strokes, all 3 cover 100%
        band_coord = (xx + yy) // 3
        frames: list[Image.Image] = []
        for k in range(num_frames):
            mask = ((band_coord % num_frames) != k).astype(np.float32)
            # Soften edges slightly so persistence of vision feels smooth
            mask = cv2.GaussianBlur(mask, (3, 3), 0.6)
            alpha = (fg_np[..., 3].astype(np.float32) / 255.0) * mask
            comp = bg_np * (1.0 - alpha[..., None]) + fg_np[..., :3].astype(np.float32) * alpha[..., None]
            comp = np.clip(comp + delta, 0.0, 255.0).round().astype(np.uint8)
            frames.append(Image.fromarray(comp, mode="RGB"))
        return frames

    @staticmethod
    def encode_image_data_url(
        adv_img: Image.Image,
        frames: list[Image.Image] | None = None,
    ) -> str:
        """Encode an adversarial CAPTCHA as animated WebP (if frames given) or PNG data URL."""
        buf = io.BytesIO()
        if frames and len(frames) > 1:
            frames[0].save(
                buf,
                format="WEBP",
                save_all=True,
                append_images=frames[1:],
                duration=95,
                loop=0,
                quality=88,
            )
            b64 = __import__("base64").b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/webp;base64,{b64}"

        adv_img.save(buf, format="PNG")
        b64 = __import__("base64").b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    def ocr(self, img: Image.Image) -> str:
        """Run Tesseract OCR on a CAPTCHA image (via grayscale Otsu thresholding) to simulate a bot."""
        if not self.tesseract_available:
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
    def ocr_vlm(
        img: Image.Image,
        evaluator: Callable[[Image.Image], str] | None = None,
    ) -> str | None:
        """Optional hook to evaluate a generated CAPTCHA against an external VLM."""
        if evaluator is not None:
            raw = evaluator(img)
            return re.sub(r"[^A-Z0-9]", "", (raw or "").upper())
        return None

    @staticmethod
    def psnr(clean_img: Image.Image, adv_img: Image.Image) -> float:
        """Compute Peak Signal-to-Noise Ratio (dB) to measure visual quality preservation."""
        a = np.asarray(clean_img.convert("RGB"), dtype=np.float64)
        b = np.asarray(adv_img.convert("RGB"), dtype=np.float64)
        mse = float(np.mean((a - b) ** 2))
        if mse <= 1e-12:
            return 99.9
        return 20.0 * math.log10(255.0 / math.sqrt(mse))
