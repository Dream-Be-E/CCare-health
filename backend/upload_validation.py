"""Fail-closed validation for user-supplied medical images."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


MAX_IMAGE_FILES = 4
MAX_IMAGE_BYTES = 10 * 1024 * 1024


class UploadValidationError(ValueError):
    """Safe validation message that can be shown to a user."""


def detected_image_format(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return ""


def validate_image_uploads(files: Iterable[Any] | None) -> tuple[list[bytes], list[str]]:
    """Return validated image bytes and display names without trusting suffixes."""
    uploads = list(files or [])
    if len(uploads) > MAX_IMAGE_FILES:
        raise UploadValidationError(f"每次最多上传 {MAX_IMAGE_FILES} 张图片")

    image_bytes: list[bytes] = []
    image_names: list[str] = []
    for upload in uploads:
        name = str(getattr(upload, "name", "未命名图片") or "未命名图片")
        try:
            data = bytes(upload.getvalue())
        except Exception as exc:
            raise UploadValidationError(f"无法读取图片：{name}") from exc
        if not data:
            raise UploadValidationError(f"图片为空：{name}")
        if len(data) > MAX_IMAGE_BYTES:
            raise UploadValidationError(f"图片超过 10 MB：{name}")
        if not detected_image_format(data):
            raise UploadValidationError(f"图片内容不是受支持的 PNG、JPEG 或 WebP：{name}")
        image_bytes.append(data)
        image_names.append(name)
    return image_bytes, image_names
