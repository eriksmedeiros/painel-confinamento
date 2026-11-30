"""Pré-processamento local do dataset CVB (30 fps -> 5 fps, 640 px, formato YOLO)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image

DEFAULT_STRIDE = 6
DEFAULT_MAX_SIDE = 640
DEFAULT_JPEG_QUALITY = 85
DEFAULT_MAX_ARCHIVE_BYTES = 15_000_000_000
DEFAULT_CONTINGENCY_CLIPS = 250
YOLO_CLASS_ID = 0
YOLO_CLASS_NAME = "cow"
_MICRO_UNIT_SCALE = 1_000_000


@dataclass(frozen=True)
class YoloBoxConversion:
    """Resultado da conversão de uma caixa COCO para formato YOLO."""

    line: str | None
    clamped: bool
    dropped: bool


def _as_finite_float(value: Any, name: str) -> float:
    """Valida que um valor é numérico finito (não bool) e retorna float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"Parâmetro '{name}' inválido: {value!r}. Deve ser numérico finito.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Parâmetro '{name}' inválido: {value!r}. Deve ser numérico finito.")
    return num


def _validate_dimensions(
    image_width: int | float,
    image_height: int | float,
) -> tuple[float, float]:
    """Valida dimensões positivas e finitas de uma imagem."""
    width = _as_finite_float(image_width, "image_width")
    height = _as_finite_float(image_height, "image_height")
    if width <= 0.0:
        raise ValueError(f"Parâmetro 'image_width' inválido: {image_width!r}. Deve ser > 0.")
    if height <= 0.0:
        raise ValueError(f"Parâmetro 'image_height' inválido: {image_height!r}. Deve ser > 0.")
    return width, height


def _quantize_axis(center_norm: float, span_norm: float) -> tuple[int, int] | None:
    """Quantiza centro e largura normalizados em micro-unidades preservando invariantes [0, 1]."""
    c_u = round(center_norm * _MICRO_UNIT_SCALE)
    span_u = round(span_norm * _MICRO_UNIT_SCALE)
    if span_u <= 0:
        return None
    if 2 * c_u - span_u < 0:
        if c_u == 0:
            c_u, span_u = 1, 1
        else:
            span_u = 2 * c_u
    if 2 * c_u + span_u > 2 * _MICRO_UNIT_SCALE:
        if c_u == _MICRO_UNIT_SCALE:
            c_u, span_u = _MICRO_UNIT_SCALE - 1, 1
        else:
            span_u = 2 * (_MICRO_UNIT_SCALE - c_u)
    return c_u, span_u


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


def coco_bbox_to_yolo(
    bbox: Sequence[float],
    image_width: int | float,
    image_height: int | float,
    class_id: int = YOLO_CLASS_ID,
) -> YoloBoxConversion:
    """Converte bbox COCO ``[x, y, w, h]`` em pixels para linha YOLO normalizada."""
    width, height = _validate_dimensions(image_width, image_height)
    if isinstance(class_id, bool) or not isinstance(class_id, int) or class_id < 0:
        raise ValueError(f"Parâmetro 'class_id' inválido: {class_id!r}. Deve ser inteiro >= 0.")
    if isinstance(bbox, (str, bytes)) or not isinstance(bbox, Sequence) or len(bbox) != 4:
        raise ValueError(f"Parâmetro 'bbox' inválido: {bbox!r}. Deve ter exatamente 4 valores.")

    x = _as_finite_float(bbox[0], "bbox[0]")
    y = _as_finite_float(bbox[1], "bbox[1]")
    w = _as_finite_float(bbox[2], "bbox[2]")
    h = _as_finite_float(bbox[3], "bbox[3]")

    if w <= 0.0 or h <= 0.0:
        return YoloBoxConversion(line=None, clamped=False, dropped=True)

    x1 = min(max(x, 0.0), width)
    y1 = min(max(y, 0.0), height)
    x2 = min(max(x + w, 0.0), width)
    y2 = min(max(y + h, 0.0), height)
    clamped = (x1 != x) or (y1 != y) or (x2 != x + w) or (y2 != y + h)

    if x2 <= x1 or y2 <= y1:
        return YoloBoxConversion(line=None, clamped=clamped, dropped=True)

    cx_norm = ((x1 + x2) / 2.0) / width
    cy_norm = ((y1 + y2) / 2.0) / height
    bw_norm = (x2 - x1) / width
    bh_norm = (y2 - y1) / height

    qx = _quantize_axis(cx_norm, bw_norm)
    qy = _quantize_axis(cy_norm, bh_norm)
    if qx is None or qy is None:
        return YoloBoxConversion(line=None, clamped=clamped, dropped=True)

    cx_u, bw_u = qx
    cy_u, bh_u = qy
    line = (
        f"{class_id} "
        f"{cx_u / _MICRO_UNIT_SCALE:.6f} "
        f"{cy_u / _MICRO_UNIT_SCALE:.6f} "
        f"{bw_u / _MICRO_UNIT_SCALE:.6f} "
        f"{bh_u / _MICRO_UNIT_SCALE:.6f}"
    )
    return YoloBoxConversion(line=line, clamped=clamped, dropped=False)


def convert_frame_annotations_to_yolo(
    annotations: Sequence[dict[str, Any]],
    image_width: int | float,
    image_height: int | float,
    cow_category_ids: set[int] | None = None,
) -> tuple[list[str], int, int]:
    """Converte todas as anotações de um quadro COCO para linhas YOLO (incluindo ``hidden``)."""
    _validate_dimensions(image_width, image_height)
    yolo_lines: list[str] = []
    clamped_boxes = 0
    dropped_degenerate_boxes = 0

    for ann in annotations:
        if not isinstance(ann, dict):
            raise ValueError(f"Anotação COCO inválida (esperado dict): {ann!r}")
        if cow_category_ids is not None and ann.get("category_id") not in cow_category_ids:
            continue
        if "bbox" not in ann or ann["bbox"] is None:
            raise ValueError(f"Anotação COCO sem campo 'bbox': {ann!r}")

        conversion = coco_bbox_to_yolo(ann["bbox"], image_width, image_height)
        if conversion.clamped:
            clamped_boxes += 1
        if conversion.dropped:
            dropped_degenerate_boxes += 1
        elif conversion.line is not None:
            yolo_lines.append(conversion.line)

    return yolo_lines, clamped_boxes, dropped_degenerate_boxes


def resize_frame(
    source_path: Path | str,
    destination_path: Path | str,
    max_side: int = DEFAULT_MAX_SIDE,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
) -> tuple[int, int]:
    """Redimensiona quadro preservando proporção (sem upscaling) e salva em JPEG leve."""
    if isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < 1:
        raise ValueError(f"Parâmetro 'max_side' inválido: {max_side!r}. Deve ser inteiro >= 1.")
    if (
        isinstance(jpeg_quality, bool)
        or not isinstance(jpeg_quality, int)
        or not (1 <= jpeg_quality <= 100)
    ):
        raise ValueError(
            f"Parâmetro 'jpeg_quality' inválido: {jpeg_quality!r}. Deve ser inteiro entre 1 e 100."
        )

    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"Arquivo de origem não encontrado: {src}")
    dst = Path(destination_path)

    with Image.open(src) as img:
        working = img.convert("RGB") if img.mode != "RGB" else img
        orig_w, orig_h = working.size
        if max(orig_w, orig_h) > max_side:
            if orig_w >= orig_h:
                new_w = max_side
                new_h = max(1, round(orig_h * (max_side / orig_w)))
            else:
                new_h = max_side
                new_w = max(1, round(orig_w * (max_side / orig_h)))
            working = working.resize((new_w, new_h), Image.Resampling.LANCZOS)
        else:
            new_w, new_h = orig_w, orig_h

        dst.parent.mkdir(parents=True, exist_ok=True)
        working.save(dst, format="JPEG", quality=jpeg_quality, optimize=True)

    return new_w, new_h
