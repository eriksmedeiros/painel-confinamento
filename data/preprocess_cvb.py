"""Pré-processamento local do dataset CVB (30 fps -> 5 fps, 640 px, formato YOLO)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import Any

DEFAULT_STRIDE = 6
DEFAULT_MAX_SIDE = 640
DEFAULT_JPEG_QUALITY = 85
DEFAULT_MAX_ARCHIVE_BYTES = 15_000_000_000
DEFAULT_CONTINGENCY_CLIPS = 250
YOLO_CLASS_ID = 0
YOLO_CLASS_NAME = "cow"


def _frame_sort_key(record: dict[str, Any]) -> tuple[str, str, int]:
    """Extrai chave determinística de ordenação para um registro de imagem COCO."""
    raw_file_name = record.get("file_name") if isinstance(record, dict) else None
    if not isinstance(raw_file_name, str) or not raw_file_name.strip():
        raise ValueError("Registro de imagem COCO sem campo 'file_name' válido e não vazio.")

    basename = PurePosixPath(raw_file_name.replace("\\", "/")).name
    if not basename:
        raise ValueError(f"Campo 'file_name' inválido (basename vazio): {raw_file_name!r}")

    return (basename, raw_file_name, int(record.get("id", 0)))


def select_subsampled_frames(
    images: Sequence[dict[str, Any]],
    stride: int = DEFAULT_STRIDE,
) -> list[dict[str, Any]]:
    """Ordena registros de imagem por basename e seleciona quadros a cada ``stride`` passos."""
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError(f"Parâmetro 'stride' inválido: {stride!r}. Deve ser inteiro >= 1.")

    ordered = sorted(images, key=_frame_sort_key)
    return [record for idx, record in enumerate(ordered) if idx % stride == 0]
