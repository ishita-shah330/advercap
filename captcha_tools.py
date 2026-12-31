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

    def _build_equalized_background(
        self,
        lum_center: float = 124.0,
        warm_palette: list[tuple[int, int, int]] | None = None,
    ) -> Image.Image:
        """
        Build a mid-tone textured background whose pixel luminance sits in the same
        ~104-144 band as the text, plus soft warm orange/pink blotches so simple
        Red > Blue or HSV color filters cannot isolate foreground letters.
        """
        rng = np.random.default_rng()
        yy, xx = np.mgrid[0 : self.H, 0 : self.W].astype(np.float32)

        # Smooth multi-frequency plasma wave in cool/slate/teal mid-tones
        wave = (
            np.sin(xx / 19.0 + rng.uniform(0, 6.28))
            + np.cos(yy / 13.0 + rng.uniform(0, 6.28))
            + 0.7 * np.sin((xx + yy) / 23.0 + rng.uniform(0, 6.28))
        ) / 2.7

        r = lum_center - 30.0 + 18.0 * wave + rng.normal(0, 6.5, (self.H, self.W))
        g = lum_center + 4.0 + 12.0 * np.cos(xx / 29.0) + rng.normal(0, 6.5, (self.H, self.W))
        b = lum_center + 36.0 - 16.0 * wave + rng.normal(0, 6.5, (self.H, self.W))

        bg = np.stack([r, g, b], axis=-1)
        lum = 0.299 * bg[..., 0] + 0.587 * bg[..., 1] + 0.114 * bg[..., 2]
        target = np.clip(lum_center + 14.0 * wave, 104.0, 144.0)
        bg = bg + (target - lum)[..., None]
        bg_img = Image.fromarray(np.clip(bg, 20, 235).astype(np.uint8), mode="RGB")

        # Scatter warm orange/pink noise blotches across background to defeat Red > Blue filters
        blotch_layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        blotch_draw = ImageDraw.Draw(blotch_layer)
        blotch_colors = warm_palette or [
            self._color_at_luminance((255, 92, 56), lum_center),
            self._color_at_luminance((248, 68, 138), lum_center),
            self._color_at_luminance((255, 128, 42), lum_center),
        ]
        for _ in range(20):
            cx = random.uniform(-10, self.W + 10)
            cy = random.uniform(-6, self.H + 6)
            rx = random.uniform(10, 22)
            ry = random.uniform(8, 17)
            col = (*random.choice(blotch_colors), random.randint(85, 130))
            blotch_draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=col)

        # Soften blotches so they break color thresholding without obscuring foreground edges
        blotch_np = np.array(blotch_layer)
        blotch_np = cv2.GaussianBlur(blotch_np, (13, 13), 3.6)
        comp = bg_img.convert("RGBA")
        comp.alpha_composite(Image.fromarray(blotch_np, mode="RGBA"))
        return comp.convert("RGB")

    def _draw_distractor_curves(
        self,
        draw: ImageDraw.ImageDraw,
        palette: list[tuple[int, int, int]],
        count: int = 3,
    ) -> None:
        """
        Draw 3 dashed/hatched distractor curves (~70% of font stroke width: 3-4px)
        using mixed warm/cool hues matching character luminance.
        """
        for _ in range(count):
            col = (*random.choice(palette), random.randint(195, 230))
            width = random.choice([3, 4])
            # Build dense polyline points along a smooth wave
            anchors_x = np.linspace(-6, self.W + 6, 7)
            y = random.uniform(12, self.H - 12)
            anchors_y = [y]
            for _ in range(6):
                y = float(np.clip(y + random.uniform(-18, 18), 8, self.H - 8))
                anchors_y.append(y)

            dense_x = np.linspace(-6, self.W + 6, 65)
            dense_y = np.interp(dense_x, anchors_x, anchors_y)

            # Render as dashed segments (60/40 duty cycle: ~9px dash, ~6px gap)
            idx = 0
            while idx < len(dense_x) - 1:
                dash_end = min(len(dense_x) - 1, idx + random.randint(3, 5))
                seg = [(float(dense_x[j]), float(dense_y[j])) for j in range(idx, dash_end + 1)]
                if len(seg) >= 2:
                    draw.line(seg, fill=col, width=width, joint="curve")
                idx = dash_end + random.randint(2, 3)

    def _apply_diagonal_hatch(self, fg_layer: Image.Image, phase: int = 0) -> Image.Image:
        """
        Slice foreground layer with a 60/40 diagonal hatch duty cycle:
        3px stroke (60%) / 2px background gap (40%) per period of 5px.
        """
        fg_np = np.array(fg_layer)
        yy, xx = np.indices((self.H, self.W))
        hatch = (((xx + yy + phase * 2) % 5) < 3).astype(np.float32)
        hatch = cv2.GaussianBlur(hatch, (3, 3), 0.35)
        hatched = fg_np.copy()
        hatched[..., 3] = np.clip(fg_np[..., 3].astype(np.float32) * hatch, 0, 255).astype(np.uint8)
        return Image.fromarray(hatched, mode="RGBA")

    def render_layers(self, token: str) -> tuple[Image.Image, Image.Image, list[tuple[int, int, int]]]:
        """
        Render (background_rgb, warped_text_rgba, mixed_palette) with:
        - Edge-touching proportional kerning (-1px to +1px overlap)
        - Mixed warm + cool cyan/purple segments inside characters
        - Mixed warm blotches in cool background (defeats Red > Blue / HSV filters)
        - Dashed distractor curves at ~70% font stroke width (3-4px)
        """
        lum_center = random.uniform(120.0, 128.0)

        warm_seeds = [
            (255, 76, 52),   # vivid coral-red
            (255, 124, 30),  # bright tangerine
            (248, 56, 138),  # vivid magenta-pink
        ]
        cool_seeds = [
            (46, 178, 210),  # bright cyan-teal
            (148, 92, 232),  # vivid violet-purple
        ]
        warm_palette = [
            self._color_at_luminance(seed, random.uniform(114.0, 138.0))
            for seed in warm_seeds
        ]
        cool_palette = [
            self._color_at_luminance(seed, random.uniform(114.0, 138.0))
            for seed in cool_seeds
        ]
        mixed_palette = warm_palette + cool_palette

        bg = self._build_equalized_background(lum_center=lum_center, warm_palette=warm_palette)

        font = self._load_font(size=42)
        n = max(len(token), 1)

        # Render each character tightly cropped to measure true proportional glyph width
        glyphs: list[tuple[Image.Image, int, int]] = []
        overlaps: list[float] = []
        for idx, ch in enumerate(token):
            char_canvas = Image.new("RGBA", (68, 70), (0, 0, 0, 0))
            char_draw = ImageDraw.Draw(char_canvas)
            primary_col = (*random.choice(warm_palette), 255)
            char_draw.text((14, 10), ch, font=font, fill=primary_col)

            # Mix cool cyan/purple stripe bands directly inside character pixels (~32% of glyph)
            c_np = np.array(char_canvas)
            gy, gx = np.indices((70, 68))
            cool_col = np.array(random.choice(cool_palette), dtype=np.uint8)
            cool_band = ((gx - gy + random.randint(0, 7)) % 9) < 3
            fg_mask = c_np[..., 3] > 20
            c_np[fg_mask & cool_band, :3] = cool_col
            char_tinted = Image.fromarray(c_np, mode="RGBA")

            angle = random.uniform(-9.0, 9.0)
            rotated = char_tinted.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
            bbox = rotated.getbbox()
            if bbox:
                cropped = rotated.crop(bbox)
            else:
                cropped = rotated
            gw, gh = cropped.size
            glyphs.append((cropped, gw, gh))
            if idx < n - 1:
                # Edge-touching kerning: -0.5px to +1.5px grazing between adjacent glyphs
                overlaps.append(random.uniform(-0.5, 1.5))

        total_span = sum(gw for _, gw, _ in glyphs) + sum(overlaps)
        cursor_x = max(8.0, (self.W - total_span) / 2.0)

        text_layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        for idx, (glyph_img, gw, gh) in enumerate(glyphs):
            px = int(round(cursor_x))
            py = int(round((self.H - gh) / 2.0 + random.uniform(-4.5, 4.5)))
            px = max(2, min(self.W - gw - 2, px))
            py = max(2, min(self.H - gh - 2, py))
            text_layer.alpha_composite(glyph_img, (px, py))
            if idx < len(overlaps):
                cursor_x += gw + overlaps[idx]

        # Mild wave warp so letters stay crisp for humans while breaking bounding boxes
        arr = np.array(text_layer)
        map_y, map_x = np.indices((self.H, self.W), dtype=np.float32)
        amp_y = random.uniform(1.0, 1.8)
        amp_x = random.uniform(0.9, 1.5)
        phase1 = random.uniform(0, 6.28)
        phase2 = random.uniform(0, 6.28)
        src_x = map_x + amp_x * np.sin(map_y / 13.0 + phase1)
        src_y = map_y + amp_y * np.sin(map_x / 23.0 + phase2)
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
        self._draw_distractor_curves(curve_draw, mixed_palette, count=3)

        return bg, warped_layer, mixed_palette

    def render(self, token: str) -> Image.Image:
        """Render a single-frame composite CAPTCHA with 60/40 diagonal hatching."""
        bg, fg_layer, _ = self.render_layers(token)
        hatched_fg = self._apply_diagonal_hatch(fg_layer, phase=0)
        comp = bg.convert("RGBA")
        comp.alpha_composite(hatched_fg)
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
        Render `num_frames` fast frames with 60/40 diagonal hatching (60% stroke,
        40% background gap) whose phase shifts smoothly across frames, preserving
        the exact MI-FGSM + EoT perturbation on every frame.
        """
        bg_np = np.array(bg.convert("RGB"), dtype=np.float32)
        delta = np.array(adv_img, dtype=np.float32) - np.array(base_img, dtype=np.float32)

        frames: list[Image.Image] = []
        for k in range(num_frames):
            hatched_fg = self._apply_diagonal_hatch(fg_layer, phase=k)
            fg_np = np.array(hatched_fg)
            alpha = fg_np[..., 3].astype(np.float32) / 255.0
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
                duration=65,
                loop=0,
                quality=90,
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
