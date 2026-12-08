"""Inspección, perceptual hashing y extracción de keyframes para stickers .webp."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import imagehash
from PIL import Image, ImageOps


@dataclass(frozen=True)
class StickerImageInfo:
    """Metadatos visuales y perceptual hash de un archivo de sticker."""

    is_animated: bool
    n_frames: int
    width: int
    height: int
    phash: str


def _frame_to_rgb(image: Image.Image) -> Image.Image:
    """Compone un frame RGBA/palette sobre fondo neutro para hash y visión estables."""
    rgba = image.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (240, 240, 240, 255))
    composed = Image.alpha_composite(bg, rgba)
    return composed.convert("RGB")


def _select_frame_indices(n_frames: int, max_frames: int) -> list[int]:
    if n_frames <= 1 or max_frames <= 1:
        return [0]
    if n_frames <= max_frames:
        return list(range(n_frames))
    if max_frames == 2:
        return [0, n_frames - 1]
    # 3 o más frames: inicio, intermedios equidistantes y final
    step = (n_frames - 1) / (max_frames - 1)
    indices = [round(i * step) for i in range(max_frames)]
    # Garantizar orden y unicidad
    return sorted(set(indices))


def inspect_sticker_image(path: Path) -> StickerImageInfo:
    """Abre un sticker con Pillow y obtiene dimensiones, animación y perceptual hash."""
    with Image.open(path) as img:
        n_frames = int(getattr(img, "n_frames", 1) or 1)
        is_animated = bool(getattr(img, "is_animated", False) or n_frames > 1)
        width, height = img.size

        # Usar frame central en animados para evitar un primer frame en blanco
        hash_frame_idx = n_frames // 2 if is_animated and n_frames > 2 else 0
        if hash_frame_idx > 0:
            img.seek(hash_frame_idx)
        rgb = _frame_to_rgb(img)
        phash_hex = str(imagehash.phash(rgb))

    return StickerImageInfo(
        is_animated=is_animated,
        n_frames=n_frames,
        width=width,
        height=height,
        phash=phash_hex,
    )


def phash_distance(hash_a: str, hash_b: str) -> int:
    """Calcula la distancia de Hamming entre dos hashes perceptuales hexadecimales."""
    return imagehash.hex_to_hash(hash_a) - imagehash.hex_to_hash(hash_b)


def extract_keyframes(
    path: Path,
    max_frames: int = 3,
    max_size: int = 512,
) -> list[bytes]:
    """Extrae 1 a max_frames keyframes representativos en formato PNG para Gemini Vision."""
    frames_bytes: list[bytes] = []
    with Image.open(path) as img:
        n_frames = int(getattr(img, "n_frames", 1) or 1)
        indices = _select_frame_indices(n_frames, max_frames=max_frames)
        for idx in indices:
            if n_frames > 1:
                img.seek(idx)
            rgb = _frame_to_rgb(img)
            resized = ImageOps.contain(rgb, (max_size, max_size), method=Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            resized.save(buf, format="PNG", optimize=True)
            frames_bytes.append(buf.getvalue())
    return frames_bytes
