"""Herramientas deterministas de media (!sticker con Pillow/FFmpeg y !musica con yt-dlp)."""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

HTTP_URL_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)


class MediaToolError(RuntimeError):
    """Error controlado en procesamiento de media (límite superado, URL inválida, etc.)."""


@dataclass(frozen=True)
class GeneratedMedia:
    """Archivo temporal listo para servirse por /v1/media/{media_id}."""

    media_id: str
    path: Path
    media_type: str
    filename: str
    title: str = ""
    duration_seconds: float | None = None


class TempMediaStore:
    """Gestiona archivos temporales generados con limpieza automática (TTL / consumo)."""

    def __init__(self, base_dir: Path, max_files: int = 100) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.max_files = max_files
        self._items: dict[str, GeneratedMedia] = {}

    def save_bytes(
        self,
        data: bytes,
        ext: str,
        media_type: str,
        title: str = "",
        duration_seconds: float | None = None,
    ) -> GeneratedMedia:
        self._prune_if_needed()
        media_id = uuid.uuid4().hex[:16]
        clean_ext = ext if ext.startswith(".") else f".{ext}"
        filename = f"{media_id}{clean_ext}"
        dest = self.base_dir / filename
        dest.write_bytes(data)
        item = GeneratedMedia(
            media_id=media_id,
            path=dest,
            media_type=media_type,
            filename=filename,
            title=title,
            duration_seconds=duration_seconds,
        )
        self._items[media_id] = item
        return item

    def get(self, media_id: str) -> GeneratedMedia | None:
        item = self._items.get(media_id)
        if item is not None and item.path.exists():
            return item
        return None

    def delete(self, media_id: str) -> None:
        item = self._items.pop(media_id, None)
        if item is not None and item.path.exists():
            item.path.unlink(missing_ok=True)

    def _prune_if_needed(self) -> None:
        while len(self._items) >= self.max_files:
            oldest_id = next(iter(self._items))
            self.delete(oldest_id)


def convert_image_to_sticker_webp(image_bytes: bytes, size: int = 512) -> bytes:
    """Convierte una imagen estática en sticker .webp 512x512 RGBA centrado para WhatsApp."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgba = ImageOps.exif_transpose(img).convert("RGBA")
            contained = ImageOps.contain(rgba, (size, size), method=Image.Resampling.LANCZOS)
            canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            offset = ((size - contained.width) // 2, (size - contained.height) // 2)
            canvas.paste(contained, offset, contained)
            buf = io.BytesIO()
            canvas.save(buf, format="WEBP", quality=82, method=4)
            return buf.getvalue()
    except Exception as exc:
        raise MediaToolError(f"No se pudo convertir la imagen a sticker: {exc}") from exc


def convert_video_or_gif_to_sticker_webp(
    media_bytes: bytes,
    filename: str,
    max_duration_seconds: int = 10,
    size: int = 512,
) -> bytes:
    """Convierte GIF o video corto a sticker .webp animado usando FFmpeg con límite de duración."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise MediaToolError("FFmpeg no está instalado en el servidor.")

    suffix = Path(filename).suffix.lower() or ".mp4"
    with tempfile.TemporaryDirectory(prefix="panchobot_stk_") as tmp:
        in_path = Path(tmp) / f"input{suffix}"
        out_path = Path(tmp) / "sticker.webp"
        in_path.write_bytes(media_bytes)

        vf = (
            f"fps=12,scale={size}:{size}:force_original_aspect_ratio=decrease,"
            f"pad={size}:{size}:(ow-iw)/2:(oh-ih)/2:color=0x00000000"
        )
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(in_path),
            "-t",
            str(max_duration_seconds),
            "-vf",
            vf,
            "-vcodec",
            "libwebp",
            "-lossless",
            "0",
            "-compression_level",
            "4",
            "-q:v",
            "65",
            "-loop",
            "0",
            "-an",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45, check=False)
        if proc.returncode != 0 or not out_path.exists():
            raise MediaToolError("FFmpeg no pudo convertir el video/GIF a sticker animado.")
        return out_path.read_bytes()


def create_sticker_from_upload(
    data: bytes,
    filename: str,
    content_type: str = "",
    max_video_seconds: int = 10,
    max_bytes: int = 15 * 1024 * 1024,
) -> bytes:
    """Detecta si el adjunto es imagen estática o video/GIF y devuelve bytes .webp."""
    if not data:
        raise MediaToolError("No se recibió ningún archivo adjunto para !sticker.")
    if len(data) > max_bytes:
        raise MediaToolError("El archivo es demasiado pesado para convertirlo en sticker.")

    ext = Path(filename).suffix.lower()
    is_video_or_gif = (
        ext in {".mp4", ".webm", ".mov", ".mkv", ".gif"}
        or content_type.startswith("video/")
        or content_type == "image/gif"
    )
    if is_video_or_gif:
        return convert_video_or_gif_to_sticker_webp(
            data,
            filename=filename,
            max_duration_seconds=max_video_seconds,
        )
    return convert_image_to_sticker_webp(data)


def download_audio_from_url(
    url: str,
    max_duration_seconds: int = 600,
) -> tuple[bytes, str, float | None]:
    """Descarga audio MP3 desde una URL válida usando yt-dlp + FFmpeg con límite de duración."""
    clean_url = url.strip()
    if not HTTP_URL_RE.match(clean_url):
        raise MediaToolError("Pasá una URL válida que empiece con http:// o https://.")

    try:
        import yt_dlp  # type: ignore[import-untyped]
    except ImportError as exc:
        raise MediaToolError("yt-dlp no está instalado en el entorno Python.") from exc

    with tempfile.TemporaryDirectory(prefix="panchobot_music_") as tmp:
        out_tmpl = str(Path(tmp) / "audio.%(ext)s")
        probe_opts = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "skip_download": True,
        }
        try:
            with yt_dlp.YoutubeDL(probe_opts) as ydl:
                info = ydl.extract_info(clean_url, download=False)
        except Exception as exc:
            raise MediaToolError(f"No se pudo leer la URL de audio: {exc}") from exc

        if not isinstance(info, dict):
            raise MediaToolError("No se encontró contenido descargable en esa URL.")

        duration = info.get("duration")
        if duration is not None and float(duration) > max_duration_seconds:
            mins = round(max_duration_seconds / 60, 1)
            raise MediaToolError(
                f"El audio dura demasiado (máximo permitido: {mins} minutos)."
            )

        title = str(info.get("title") or "audio")
        dl_opts = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "format": "bestaudio/best",
            "outtmpl": out_tmpl,
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "128",
                }
            ],
        }
        try:
            with yt_dlp.YoutubeDL(dl_opts) as ydl:
                ydl.download([clean_url])
        except Exception as exc:
            raise MediaToolError(f"Falló la descarga de audio: {exc}") from exc

        mp3_files = list(Path(tmp).glob("*.mp3"))
        if not mp3_files:
            raise MediaToolError("No se generó el archivo MP3 tras la descarga.")
        return mp3_files[0].read_bytes(), title, float(duration) if duration is not None else None
