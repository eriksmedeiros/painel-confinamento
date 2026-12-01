"""Pré-processamento local do dataset CVB (30 fps -> 5 fps, 640 px, formato YOLO)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import zipfile
import zlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
from PIL import Image

from data.splits import DEFAULT_SEED, DEFAULT_SPLITS_DIR, VALID_SPLITS, load_cvb_split
from train.seed import set_seed

DEFAULT_CVB_DIR = Path("dados/CVB_dataset")
DEFAULT_OUTPUT_DIR = Path("dados/derived/cvb_yolo_5fps_640")
DEFAULT_ARCHIVE_PATH = Path("dados/derived/cvb_yolo_5fps_640.zip")
DEFAULT_STRIDE = 6
DEFAULT_MAX_SIDE = 640
DEFAULT_JPEG_QUALITY = 85
DEFAULT_MAX_ARCHIVE_BYTES = 15_000_000_000
DEFAULT_CONTINGENCY_CLIPS = 250
YOLO_CLASS_ID = 0
YOLO_CLASS_NAME = "cow"
DATA_YAML_CONTENT = (
    "path: .\n"
    "train: images/train\n"
    "val: images/val\n"
    "test: images/test\n"
    "names:\n"
    f"  {YOLO_CLASS_ID}: {YOLO_CLASS_NAME}\n"
)
_MICRO_UNIT_SCALE = 1_000_000
_SHA256_CHUNK_BYTES = 1024 * 1024
_ZIP_DEFLATE_LEVEL = 6


@dataclass(frozen=True)
class YoloBoxConversion:
    """Resultado da conversão de uma caixa COCO para formato YOLO."""

    line: str | None
    clamped: bool
    dropped: bool


def _validate_int_param(
    value: Any,
    name: str,
    *,
    min_value: int,
    max_value: int | None = None,
) -> int:
    """Valida parâmetro inteiro (rejeitando bool) dentro do intervalo especificado."""
    is_bad_type = isinstance(value, bool) or not isinstance(value, int)
    if max_value is None:
        if is_bad_type or value < min_value:
            raise ValueError(
                f"Parâmetro '{name}' inválido: {value!r}. Deve ser inteiro >= {min_value}."
            )
    elif is_bad_type or not (min_value <= value <= max_value):
        raise ValueError(
            f"Parâmetro '{name}' inválido: {value!r}. "
            f"Deve ser inteiro entre {min_value} e {max_value}."
        )
    return value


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
    _validate_int_param(stride, "stride", min_value=1)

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
    _validate_int_param(class_id, "class_id", min_value=0)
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
    _validate_int_param(max_side, "max_side", min_value=1)
    _validate_int_param(jpeg_quality, "jpeg_quality", min_value=1, max_value=100)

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


def write_data_yaml(output_dir: Path | str) -> Path:
    """Grava ``data.yaml`` com caminhos POSIX relativos para consumo pelo ``ultralytics``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_yaml_path = out_dir / "data.yaml"
    with data_yaml_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(DATA_YAML_CONTENT)
    return data_yaml_path


def _write_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    """Grava ``preprocessing_manifest.json`` em UTF-8 LF com chaves ordenadas."""
    manifest_payload = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(manifest_payload)


def _validate_path_outside_root(
    root_path: Path,
    target_path: Path,
    *,
    root_name: str,
    target_name: str,
    reason: str,
) -> None:
    """Garante que ``target_path`` não coincide nem reside dentro de ``root_path``."""
    resolved_root = root_path.resolve()
    resolved_target = target_path.resolve()
    if resolved_target == resolved_root or resolved_target.is_relative_to(resolved_root):
        raise ValueError(
            f"Parâmetro '{target_name}' inválido ({target_path}): "
            f"não pode coincidir ou residir dentro de '{root_name}' ({reason})."
        )


def _validate_output_outside_cvb(cvb_path: Path, output_path: Path) -> None:
    """Garante que ``output_dir`` não coincide nem reside dentro de ``cvb_dir``."""
    _validate_path_outside_root(
        cvb_path,
        output_path,
        root_name="cvb_dir",
        target_name="output_dir",
        reason="invariante somente leitura",
    )


def _load_cvb_split_frames(splits_dir: Path | str) -> dict[str, pd.DataFrame]:
    """Carrega e valida DataFrames congelados ``cvb_{train,val,test}.csv``."""
    split_frames: dict[str, pd.DataFrame] = {}
    owner_by_clip: dict[str, str] = {}

    for split_name in VALID_SPLITS:
        df = load_cvb_split(split_name, splits_dir=splits_dir)
        seen_in_split: set[str] = set()
        for row in df.to_dict(orient="records"):
            clip_id = str(row["clip_id"])
            if not clip_id.strip():
                raise ValueError(f"clip_id vazio encontrado no split '{split_name}'.")
            row_split = str(row["split"])
            if row_split != split_name:
                raise ValueError(
                    f"Coluna 'split' inválida no CSV '{split_name}': "
                    f"esperado '{split_name}', encontrado '{row_split}' ({clip_id})."
                )
            if clip_id in seen_in_split:
                raise ValueError(f"clip_id duplicado no split '{split_name}': {clip_id}")
            if clip_id in owner_by_clip:
                raise ValueError(
                    f"Sobreposição/vazamento de clip_id entre splits "
                    f"'{owner_by_clip[clip_id]}' e '{split_name}': {clip_id}"
                )
            seen_in_split.add(clip_id)
            owner_by_clip[clip_id] = split_name
        split_frames[split_name] = df

    return split_frames


def _load_and_validate_cvb_splits(splits_dir: Path | str) -> dict[str, dict[str, str]]:
    """Carrega ``cvb_{train,val,test}.csv`` via ``load_cvb_split`` e valida isolamento."""
    split_frames = _load_cvb_split_frames(splits_dir)
    return {
        split_name: {
            str(row["clip_id"]): str(row["beh_code"]) for row in df.to_dict(orient="records")
        }
        for split_name, df in split_frames.items()
    }


def _resolve_selected_clips(
    beh_code_by_split: Mapping[str, Mapping[str, str]],
    selected_clips_by_split: Mapping[str, Sequence[str]] | None,
) -> dict[str, list[str]]:
    """Valida e ordena os ``clip_id`` selecionados respeitando os splits congelados."""
    if selected_clips_by_split is None:
        return {split_name: sorted(beh_code_by_split[split_name]) for split_name in VALID_SPLITS}

    if not isinstance(selected_clips_by_split, Mapping):
        raise ValueError("Parâmetro 'selected_clips_by_split' deve ser um mapeamento por split.")

    unknown_splits = sorted(set(selected_clips_by_split) - set(VALID_SPLITS))
    if unknown_splits:
        raise ValueError(
            "Splits inválidos em 'selected_clips_by_split': " + ", ".join(unknown_splits)
        )

    owner_by_clip = {
        clip_id: split_name
        for split_name in VALID_SPLITS
        for clip_id in beh_code_by_split[split_name]
    }
    resolved: dict[str, list[str]] = {}
    for split_name in VALID_SPLITS:
        raw_clips = selected_clips_by_split.get(split_name, ())
        if isinstance(raw_clips, (str, bytes)) or not isinstance(raw_clips, Sequence):
            raise ValueError(
                f"Lista de clipes inválida para split '{split_name}' em 'selected_clips_by_split'."
            )

        seen: set[str] = set()
        for item in raw_clips:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"clip_id inválido em 'selected_clips_by_split[{split_name}]'.")
            if item in seen:
                raise ValueError(
                    f"clip_id duplicado em 'selected_clips_by_split[{split_name}]': {item}"
                )
            if item not in beh_code_by_split[split_name]:
                if item in owner_by_clip:
                    raise ValueError(
                        f"Violação de isolamento de split: clipe '{item}' pertence ao split "
                        f"'{owner_by_clip[item]}', não a '{split_name}'."
                    )
                raise ValueError(f"Clipe '{item}' não pertence ao split congelado '{split_name}'.")
            seen.add(item)
        resolved[split_name] = sorted(seen)

    return resolved


def _load_clip_coco_payload(
    cvb_path: Path,
    clip_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int]]:
    """Lê ``instances_default.json`` de um clipe em modo somente leitura e valida sua estrutura."""
    json_path = cvb_path / "annotations" / clip_id / "annotations" / "instances_default.json"
    if not json_path.is_file():
        raise FileNotFoundError(
            f"Arquivo instances_default.json ausente para o clipe '{clip_id}': {json_path}"
        )

    try:
        with json_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"JSON inválido em instances_default.json para o clipe '{clip_id}': {json_path}"
        ) from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Estrutura JSON inválida em instances_default.json para '{clip_id}'.")

    categories = payload.get("categories")
    if not isinstance(categories, list):
        raise ValueError(f"Campo 'categories' inválido em instances_default.json para '{clip_id}'.")

    cow_category_ids = {
        cat["id"]
        for cat in categories
        if isinstance(cat, dict)
        and cat.get("name") == YOLO_CLASS_NAME
        and not isinstance(cat.get("id"), bool)
        and isinstance(cat.get("id"), int)
    }
    if not cow_category_ids:
        raise ValueError(
            f"Categoria '{YOLO_CLASS_NAME}' ausente em instances_default.json para '{clip_id}'."
        )

    images = payload.get("images")
    annotations = payload.get("annotations")
    if not isinstance(images, list):
        raise ValueError(f"Campo 'images' inválido em instances_default.json para '{clip_id}'.")
    if not isinstance(annotations, list):
        raise ValueError(
            f"Campo 'annotations' inválido em instances_default.json para '{clip_id}'."
        )

    return images, annotations, cow_category_ids


def _index_selected_annotations(
    selected_images: Sequence[dict[str, Any]],
    annotations: Sequence[dict[str, Any]],
    clip_id: str,
) -> dict[int, list[dict[str, Any]]]:
    """Agrupa anotações COCO por ``image_id`` apenas para os quadros subamostrados."""
    anns_by_image_id: dict[int, list[dict[str, Any]]] = {}
    for img_rec in selected_images:
        img_id = img_rec.get("id")
        if isinstance(img_id, bool) or not isinstance(img_id, int):
            raise ValueError(
                f"Registro de imagem sem 'id' inteiro válido no clipe '{clip_id}': {img_rec!r}"
            )
        if img_id in anns_by_image_id:
            raise ValueError(
                f"Campo 'id' de imagem duplicado nos quadros selecionados de '{clip_id}': {img_id}"
            )
        anns_by_image_id[img_id] = []

    for ann in annotations:
        if not isinstance(ann, dict):
            raise ValueError(f"Anotação COCO inválida no clipe '{clip_id}': {ann!r}")
        ann_img_id = ann.get("image_id")
        if (
            not isinstance(ann_img_id, bool)
            and isinstance(ann_img_id, int)
            and ann_img_id in anns_by_image_id
        ):
            anns_by_image_id[ann_img_id].append(ann)

    return anns_by_image_id


def _process_clip(
    cvb_path: Path,
    images_split_dir: Path,
    labels_split_dir: Path,
    clip_id: str,
    *,
    stride: int,
    max_side: int,
    jpeg_quality: int,
) -> dict[str, int]:
    """Processa um clipe CVB em passada única gerando imagens 640px e labels YOLO."""
    images, annotations, cow_category_ids = _load_clip_coco_payload(cvb_path, clip_id)
    selected_images = select_subsampled_frames(images, stride=stride)
    anns_by_image_id = _index_selected_annotations(selected_images, annotations, clip_id)

    clip_raw_dir = cvb_path / "raw_frames" / clip_id
    seen_stems: set[str] = set()
    stats = {
        "raw_frames": len(images),
        "sampled_frames": len(selected_images),
        "boxes": 0,
        "clamped_boxes": 0,
        "dropped_degenerate_boxes": 0,
        "empty_label_frames": 0,
    }

    for img_rec in selected_images:
        basename = PurePosixPath(str(img_rec["file_name"]).replace("\\", "/")).name
        frame_stem = PurePosixPath(basename).stem
        if not frame_stem or frame_stem in seen_stems:
            raise ValueError(
                f"Stem de quadro inválido ou duplicado no clipe '{clip_id}': {basename!r}"
            )
        seen_stems.add(frame_stem)

        source_path = clip_raw_dir / basename
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Quadro bruto selecionado não encontrado para '{clip_id}': {source_path}"
            )

        raw_w = img_rec.get("width")
        raw_h = img_rec.get("height")
        if raw_w is None or raw_h is None:
            with Image.open(source_path) as src_img:
                raw_w, raw_h = src_img.size

        yolo_lines, clamped, dropped = convert_frame_annotations_to_yolo(
            anns_by_image_id[img_rec["id"]],
            raw_w,
            raw_h,
            cow_category_ids=cow_category_ids,
        )

        out_stem = f"{clip_id}__{frame_stem}"
        resize_frame(
            source_path,
            images_split_dir / f"{out_stem}.jpg",
            max_side=max_side,
            jpeg_quality=jpeg_quality,
        )

        label_payload = ("\n".join(yolo_lines) + "\n") if yolo_lines else ""
        with (labels_split_dir / f"{out_stem}.txt").open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(label_payload)

        stats["boxes"] += len(yolo_lines)
        stats["clamped_boxes"] += clamped
        stats["dropped_degenerate_boxes"] += dropped
        if not yolo_lines:
            stats["empty_label_frames"] += 1

    return stats


def preprocess_cvb_dataset(
    cvb_dir: Path | str,
    output_dir: Path | str,
    *,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    stride: int = DEFAULT_STRIDE,
    max_side: int = DEFAULT_MAX_SIDE,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    seed: int = DEFAULT_SEED,
    selected_clips_by_split: Mapping[str, Sequence[str]] | None = None,
    contingency_applied: bool = False,
    contingency_note: str | None = None,
) -> dict[str, Any]:
    """Pré-processa o CVB em passada única somente leitura para formato YOLO (ADR-0004/0005)."""
    _validate_int_param(stride, "stride", min_value=1)
    _validate_int_param(max_side, "max_side", min_value=1)
    _validate_int_param(jpeg_quality, "jpeg_quality", min_value=1, max_value=100)
    _validate_int_param(seed, "seed", min_value=0)
    if not isinstance(contingency_applied, bool):
        raise ValueError(
            f"Parâmetro 'contingency_applied' inválido: {contingency_applied!r}. Deve ser bool."
        )
    if contingency_note is not None and not isinstance(contingency_note, str):
        raise ValueError(
            f"Parâmetro 'contingency_note' inválido: {contingency_note!r}. Deve ser str ou None."
        )

    cvb_path = Path(cvb_dir)
    out_path = Path(output_dir)
    _validate_output_outside_cvb(cvb_path, out_path)
    if not cvb_path.is_dir():
        raise FileNotFoundError(f"Diretório raiz do CVB não encontrado: {cvb_path}")

    set_seed(seed)

    beh_code_by_split = _load_and_validate_cvb_splits(splits_dir)
    clips_to_process = _resolve_selected_clips(beh_code_by_split, selected_clips_by_split)

    write_data_yaml(out_path)
    for managed_name in ("images", "labels"):
        managed_dir = out_path / managed_name
        if managed_dir.is_dir():
            shutil.rmtree(managed_dir)

    split_summaries: dict[str, dict[str, Any]] = {}
    totals = {
        "boxes": 0,
        "clamped_boxes": 0,
        "clips": 0,
        "dropped_degenerate_boxes": 0,
        "empty_label_frames": 0,
        "raw_frames": 0,
        "sampled_frames": 0,
    }

    for split_name in VALID_SPLITS:
        images_split_dir = out_path / "images" / split_name
        labels_split_dir = out_path / "labels" / split_name
        images_split_dir.mkdir(parents=True, exist_ok=True)
        labels_split_dir.mkdir(parents=True, exist_ok=True)

        clip_ids = clips_to_process[split_name]
        beh_counts = Counter(beh_code_by_split[split_name][clip_id] for clip_id in clip_ids)
        split_stats = {
            "beh_code_counts": {beh: int(beh_counts[beh]) for beh in sorted(beh_counts)},
            "boxes": 0,
            "clamped_boxes": 0,
            "clip_ids": list(clip_ids),
            "clips": len(clip_ids),
            "dropped_degenerate_boxes": 0,
            "empty_label_frames": 0,
            "raw_frames": 0,
            "sampled_frames": 0,
        }

        for clip_id in clip_ids:
            clip_stats = _process_clip(
                cvb_path,
                images_split_dir,
                labels_split_dir,
                clip_id,
                stride=stride,
                max_side=max_side,
                jpeg_quality=jpeg_quality,
            )
            for key, value in clip_stats.items():
                split_stats[key] += value

        for key in totals:
            totals[key] += split_stats[key]

        split_summaries[split_name] = split_stats

    manifest: dict[str, Any] = {
        "archive_path": None,
        "archive_sha256": None,
        "archive_size_bytes": None,
        "contingency_applied": contingency_applied,
        "contingency_note": contingency_note,
        "data_yaml": "data.yaml",
        "jpeg_quality": jpeg_quality,
        "max_side": max_side,
        "seed": seed,
        "selected_clips_by_split": {
            split_name: list(clips_to_process[split_name]) for split_name in VALID_SPLITS
        },
        "splits": split_summaries,
        "stride": stride,
        "totals": totals,
        "yolo_class_id": YOLO_CLASS_ID,
        "yolo_class_name": YOLO_CLASS_NAME,
    }

    manifest_path = out_path / "preprocessing_manifest.json"
    _write_manifest(manifest_path, manifest)

    return manifest


def _validate_splits_for_subset(
    splits: Mapping[str, pd.DataFrame],
) -> dict[str, dict[str, list[str]]]:
    """Valida DataFrames de splits CVB e agrupa ``clip_id`` ordenados por ``beh_code``."""
    if not isinstance(splits, Mapping):
        raise ValueError("Parâmetro 'splits' deve ser um mapeamento com chaves train, val e test.")

    expected_keys = set(VALID_SPLITS)
    actual_keys = set(splits.keys())
    if actual_keys != expected_keys:
        raise ValueError(
            "Parâmetro 'splits' deve conter exatamente as chaves "
            f"{sorted(expected_keys)}; recebido {sorted(actual_keys)}."
        )

    clips_by_split_and_beh: dict[str, dict[str, list[str]]] = {}
    owner_by_clip: dict[str, str] = {}

    for split_name in VALID_SPLITS:
        df = splits[split_name]
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError(f"Split '{split_name}' deve ser um DataFrame não vazio.")

        missing_cols = sorted({"clip_id", "beh_code"} - set(df.columns))
        if missing_cols:
            raise ValueError(
                f"Colunas obrigatórias ausentes no split '{split_name}': " + ", ".join(missing_cols)
            )

        if df["clip_id"].isna().any() or df["beh_code"].isna().any():
            raise ValueError(
                f"Valores nulos encontrados em 'clip_id' ou 'beh_code' no split '{split_name}'."
            )

        seen_in_split: set[str] = set()
        beh_groups: dict[str, list[str]] = {}
        for raw_clip, raw_beh in zip(df["clip_id"].tolist(), df["beh_code"].tolist(), strict=True):
            clip_id = str(raw_clip)
            beh_code = str(raw_beh)
            if not clip_id.strip():
                raise ValueError(f"clip_id vazio encontrado no split '{split_name}'.")
            if not beh_code.strip():
                raise ValueError(
                    f"beh_code vazio encontrado para clip_id '{clip_id}' no split '{split_name}'."
                )
            if clip_id in seen_in_split:
                raise ValueError(f"clip_id duplicado no split '{split_name}': {clip_id}")
            if clip_id in owner_by_clip:
                raise ValueError(
                    f"Sobreposição/vazamento de clip_id entre splits "
                    f"'{owner_by_clip[clip_id]}' e '{split_name}': {clip_id}"
                )
            seen_in_split.add(clip_id)
            owner_by_clip[clip_id] = split_name
            beh_groups.setdefault(beh_code, []).append(clip_id)

        clips_by_split_and_beh[split_name] = {
            beh: sorted(clips) for beh, clips in sorted(beh_groups.items())
        }

    return clips_by_split_and_beh


def _allocate_largest_remainder(
    capacities: Mapping[str, int],
    mins: Mapping[str, int],
    target: int,
) -> dict[str, int]:
    """Aloca cotas inteiras proporcionais pelo método dos maiores restos com pisos mínimos."""
    keys = list(capacities.keys())
    total_capacity = sum(capacities[k] for k in keys)
    total_min = sum(mins[k] for k in keys)
    if target < total_min or target > total_capacity:
        raise ValueError(
            f"Alvo de alocação inválido ({target}): "
            f"deve estar entre {total_min} e {total_capacity}."
        )

    ideal = {k: target * (capacities[k] / total_capacity) for k in keys}
    quotas = {k: max(mins[k], min(capacities[k], math.floor(ideal[k]))) for k in keys}
    remainders = {k: ideal[k] - math.floor(ideal[k]) for k in keys}
    key_order = {k: idx for idx, k in enumerate(keys)}

    current_total = sum(quotas.values())
    while current_total < target:
        candidates = sorted(
            (k for k in keys if quotas[k] < capacities[k]),
            key=lambda k: (-remainders[k], key_order[k]),
        )
        for k in candidates:
            if current_total == target:
                break
            quotas[k] += 1
            current_total += 1

    while current_total > target:
        candidates = sorted(
            (k for k in keys if quotas[k] > mins[k]),
            key=lambda k: (remainders[k], -key_order[k]),
        )
        for k in candidates:
            if current_total == target:
                break
            quotas[k] -= 1
            current_total -= 1

    return quotas


def select_stratified_clip_subset(
    splits: Mapping[str, pd.DataFrame],
    target_total: int = DEFAULT_CONTINGENCY_CLIPS,
    seed: int = DEFAULT_SEED,
) -> dict[str, list[str]]:
    """Seleciona subconjunto estratificado determinístico preservando splits congelados."""
    _validate_int_param(target_total, "target_total", min_value=1)
    _validate_int_param(seed, "seed", min_value=0)
    clips_by_split_and_beh = _validate_splits_for_subset(splits)

    set_seed(seed)

    split_capacities = {
        split_name: sum(len(clips) for clips in clips_by_split_and_beh[split_name].values())
        for split_name in VALID_SPLITS
    }
    total_available = sum(split_capacities.values())
    if target_total >= total_available:
        return {
            split_name: sorted(
                clip_id
                for clips in clips_by_split_and_beh[split_name].values()
                for clip_id in clips
            )
            for split_name in VALID_SPLITS
        }

    min_per_split = {
        split_name: len(clips_by_split_and_beh[split_name]) for split_name in VALID_SPLITS
    }
    min_required = sum(min_per_split.values())
    if target_total < min_required:
        raise ValueError(
            f"Parâmetro 'target_total' inválido ({target_total}): "
            f"mínimo necessário para cobrir os estratos por split é {min_required}."
        )

    split_quotas = _allocate_largest_remainder(split_capacities, min_per_split, target_total)
    rng = random.Random(seed)
    selected_by_split: dict[str, list[str]] = {}

    for split_name in VALID_SPLITS:
        beh_map = clips_by_split_and_beh[split_name]
        beh_capacities = {beh: len(clips) for beh, clips in beh_map.items()}
        beh_mins = {beh: 1 for beh in beh_map}
        beh_quotas = _allocate_largest_remainder(beh_capacities, beh_mins, split_quotas[split_name])

        chosen: list[str] = []
        for beh in sorted(beh_map):
            sorted_clips = beh_map[beh]
            quota = beh_quotas[beh]
            if quota == len(sorted_clips):
                chosen.extend(sorted_clips)
            else:
                chosen.extend(rng.sample(sorted_clips, quota))
        selected_by_split[split_name] = sorted(chosen)

    return selected_by_split


def _compute_file_sha256(file_path: Path, chunk_size: int = _SHA256_CHUNK_BYTES) -> str:
    """Calcula SHA-256 em streaming para suportar pacotes grandes sem sobrecarregar RAM."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _write_hybrid_zip(dataset_path: Path, archive_file: Path) -> int:
    """Empacota ``dataset_dir`` em ``.zip`` híbrido com caminhos POSIX relativos."""
    archive_file.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(
        (path for path in dataset_path.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(dataset_path).as_posix(),
    )
    with zipfile.ZipFile(archive_file, mode="w", allowZip64=True) as zf:
        for file_path in files:
            arcname = file_path.relative_to(dataset_path).as_posix()
            if file_path.suffix.lower() in {".jpg", ".jpeg"}:
                zf.write(file_path, arcname=arcname, compress_type=zipfile.ZIP_STORED)
            else:
                zf.write(
                    file_path,
                    arcname=arcname,
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=_ZIP_DEFLATE_LEVEL,
                )
    return archive_file.stat().st_size


def _extract_clip_id_from_stem(stem: str) -> str:
    """Extrai ``clip_id`` de um stem achatado ``<clip_id>__<frame_stem>`` (ADR-0005)."""
    if "__" not in stem:
        raise ValueError(
            f"Stem de arquivo derivado inválido (esperado '<clip_id>__<frame_stem>'): {stem!r}"
        )
    return stem.rsplit("__", 1)[0]


def _validate_derived_dataset_dir(dataset_path: Path) -> tuple[Path, dict[str, Any]]:
    """Valida estrutura derivada YOLO e lê ``preprocessing_manifest.json``."""
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Diretório derivado não encontrado: {dataset_path}")

    data_yaml_path = dataset_path / "data.yaml"
    if not data_yaml_path.is_file():
        raise FileNotFoundError(f"Arquivo data.yaml não encontrado em: {dataset_path}")

    manifest_path = dataset_path / "preprocessing_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Arquivo preprocessing_manifest.json não encontrado em: {dataset_path}"
        )

    for split_name in VALID_SPLITS:
        images_dir = dataset_path / "images" / split_name
        labels_dir = dataset_path / "labels" / split_name
        if not images_dir.is_dir():
            raise FileNotFoundError(f"Subdiretório images/{split_name} ausente em: {dataset_path}")
        if not labels_dir.is_dir():
            raise FileNotFoundError(f"Subdiretório labels/{split_name} ausente em: {dataset_path}")

    try:
        with manifest_path.open("r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"JSON inválido em preprocessing_manifest.json: {manifest_path}") from exc

    if not isinstance(manifest, dict):
        raise ValueError(f"Estrutura inválida em preprocessing_manifest.json: {manifest_path}")

    return manifest_path, manifest


def _list_split_files_with_parity(
    dataset_path: Path,
    split_name: str,
) -> tuple[list[Path], list[Path]]:
    """Lista arquivos de imagem e label de um split garantindo paridade 1:1 de stems."""
    img_files = sorted(
        path for path in (dataset_path / "images" / split_name).iterdir() if path.is_file()
    )
    lbl_files = sorted(
        path for path in (dataset_path / "labels" / split_name).iterdir() if path.is_file()
    )
    if {path.stem for path in img_files} != {path.stem for path in lbl_files}:
        raise ValueError(
            f"Paridade imagem-label violada no split '{split_name}' em: {dataset_path}"
        )
    return img_files, lbl_files


def _collect_present_clips_by_split(dataset_path: Path) -> dict[str, list[str]]:
    """Descobre ``clip_id`` presentes em ``dataset_dir`` verificando paridade imagem-label."""
    present: dict[str, list[str]] = {}
    for split_name in VALID_SPLITS:
        img_files, _ = _list_split_files_with_parity(dataset_path, split_name)
        present[split_name] = sorted({_extract_clip_id_from_stem(path.stem) for path in img_files})
    return present


def _restrict_splits_to_present_clips(
    split_frames: Mapping[str, pd.DataFrame],
    present_clips_by_split: Mapping[str, Sequence[str]],
) -> dict[str, pd.DataFrame]:
    """Restringe DataFrames dos splits congelados aos clipes presentes em ``dataset_dir``."""
    owner_by_clip = {
        str(clip_id): split_name
        for split_name in VALID_SPLITS
        for clip_id in split_frames[split_name]["clip_id"].astype(str).tolist()
    }
    restricted: dict[str, pd.DataFrame] = {}
    for split_name in VALID_SPLITS:
        df = split_frames[split_name]
        valid_in_split = set(df["clip_id"].astype(str).tolist())
        present_list = list(present_clips_by_split[split_name])
        for clip_id in present_list:
            if clip_id not in valid_in_split:
                if clip_id in owner_by_clip:
                    raise ValueError(
                        f"Violação de isolamento de split: clipe '{clip_id}' em "
                        f"'{split_name}' pertence ao split '{owner_by_clip[clip_id]}'."
                    )
                raise ValueError(
                    f"Clipe '{clip_id}' presente em '{split_name}' "
                    "não pertence aos splits congelados."
                )
        present_set = set(present_list)
        restricted[split_name] = df[df["clip_id"].astype(str).isin(present_set)].reset_index(
            drop=True
        )
    return restricted


def _resolve_filtered_optional_count(
    prev_split: Mapping[str, Any],
    key: str,
    *,
    unchanged_split: bool,
) -> int | None:
    """Preserva contagem exata quando inalterada ou zero; caso contrário retorna ``None``."""
    prev_value = prev_split.get(key)
    if isinstance(prev_value, int) and not isinstance(prev_value, bool):
        if unchanged_split or prev_value == 0:
            return prev_value
    return None


def _sum_optional_ints(values: Sequence[int | None]) -> int | None:
    """Soma inteiros retornando ``None`` quando qualquer parcela for desconhecida."""
    if any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def _prune_unselected_split_files(
    dataset_path: Path,
    split_name: str,
    selected_clips: set[str],
) -> None:
    """Remove imagens e labels de clipes não selecionados dentro de um split."""
    for folder_name in ("images", "labels"):
        split_dir = dataset_path / folder_name / split_name
        for file_path in sorted(split_dir.iterdir()):
            if not file_path.is_file():
                continue
            if _extract_clip_id_from_stem(file_path.stem) not in selected_clips:
                file_path.unlink()


def _recompute_split_manifest_entry(
    dataset_path: Path,
    split_name: str,
    selected_clips: list[str],
    split_df: pd.DataFrame,
    prev_split: Mapping[str, Any],
) -> dict[str, Any]:
    """Recalcula estatísticas de um split após filtragem sem reler dados brutos."""
    _, remaining_lbls = _list_split_files_with_parity(dataset_path, split_name)
    boxes = 0
    empty_label_frames = 0
    for lbl_file in remaining_lbls:
        lines = [line for line in lbl_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            boxes += len(lines)
        else:
            empty_label_frames += 1

    clip_meta = {
        str(row["clip_id"]): (str(row["beh_code"]), int(row["num_frames"]))
        for row in split_df.to_dict(orient="records")
    }
    beh_counts = Counter(clip_meta[cid][0] for cid in selected_clips)
    raw_frames = sum(clip_meta[cid][1] for cid in selected_clips)

    prev_clip_ids = prev_split.get("clip_ids")
    unchanged_split = (
        isinstance(prev_clip_ids, list)
        and sorted(str(item) for item in prev_clip_ids) == selected_clips
    )

    return {
        "beh_code_counts": {beh: int(beh_counts[beh]) for beh in sorted(beh_counts)},
        "boxes": boxes,
        "clamped_boxes": _resolve_filtered_optional_count(
            prev_split, "clamped_boxes", unchanged_split=unchanged_split
        ),
        "clip_ids": list(selected_clips),
        "clips": len(selected_clips),
        "dropped_degenerate_boxes": _resolve_filtered_optional_count(
            prev_split, "dropped_degenerate_boxes", unchanged_split=unchanged_split
        ),
        "empty_label_frames": empty_label_frames,
        "raw_frames": raw_frames,
        "sampled_frames": len(remaining_lbls),
    }


def _apply_contingency_filter_in_place(
    dataset_path: Path,
    manifest_path: Path,
    manifest: dict[str, Any],
    split_frames: Mapping[str, pd.DataFrame],
    *,
    target_total: int,
    seed: int,
    contingency_note: str,
) -> dict[str, Any]:
    """Filtra ``dataset_dir`` in-place para subconjunto estratificado sem reler dados brutos."""
    selected_by_split = select_stratified_clip_subset(
        split_frames,
        target_total=target_total,
        seed=seed,
    )

    raw_previous_splits = manifest.get("splits")
    previous_splits: Mapping[str, Any] = (
        raw_previous_splits if isinstance(raw_previous_splits, Mapping) else {}
    )
    new_splits: dict[str, dict[str, Any]] = {}

    for split_name in VALID_SPLITS:
        selected_clips = selected_by_split[split_name]
        _prune_unselected_split_files(dataset_path, split_name, set(selected_clips))
        raw_prev_split = previous_splits.get(split_name)
        prev_split: Mapping[str, Any] = (
            raw_prev_split if isinstance(raw_prev_split, Mapping) else {}
        )
        new_splits[split_name] = _recompute_split_manifest_entry(
            dataset_path,
            split_name,
            selected_clips,
            split_frames[split_name],
            prev_split,
        )

    new_totals: dict[str, Any] = {
        "boxes": sum(new_splits[s]["boxes"] for s in VALID_SPLITS),
        "clamped_boxes": _sum_optional_ints([new_splits[s]["clamped_boxes"] for s in VALID_SPLITS]),
        "clips": sum(new_splits[s]["clips"] for s in VALID_SPLITS),
        "dropped_degenerate_boxes": _sum_optional_ints(
            [new_splits[s]["dropped_degenerate_boxes"] for s in VALID_SPLITS]
        ),
        "empty_label_frames": sum(new_splits[s]["empty_label_frames"] for s in VALID_SPLITS),
        "raw_frames": sum(new_splits[s]["raw_frames"] for s in VALID_SPLITS),
        "sampled_frames": sum(new_splits[s]["sampled_frames"] for s in VALID_SPLITS),
    }

    updated = dict(manifest)
    updated["archive_path"] = None
    updated["archive_sha256"] = None
    updated["archive_size_bytes"] = None
    updated["contingency_applied"] = True
    updated["contingency_note"] = contingency_note
    updated["selected_clips_by_split"] = {
        split_name: list(selected_by_split[split_name]) for split_name in VALID_SPLITS
    }
    updated["splits"] = new_splits
    updated["totals"] = new_totals
    _write_manifest(manifest_path, updated)
    return updated


def package_yolo_dataset(
    dataset_dir: Path | str,
    archive_path: Path | str,
    *,
    max_archive_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    contingency_clips: int = DEFAULT_CONTINGENCY_CLIPS,
    max_clips: int | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Empacota derivado YOLO em ``.zip`` híbrido com contingência estratificada automática."""
    _validate_int_param(max_archive_bytes, "max_archive_bytes", min_value=1)
    _validate_int_param(contingency_clips, "contingency_clips", min_value=1)
    if max_clips is not None:
        _validate_int_param(max_clips, "max_clips", min_value=1)
    _validate_int_param(seed, "seed", min_value=0)

    dataset_path = Path(dataset_dir)
    archive_file = Path(archive_path)
    _validate_path_outside_root(
        dataset_path,
        archive_file,
        root_name="dataset_dir",
        target_name="archive_path",
        reason="evita inclusão recursiva do pacote",
    )
    if archive_file.exists() and archive_file.is_dir():
        raise ValueError(
            f"Parâmetro 'archive_path' inválido ({archive_path}): "
            "não pode apontar para um diretório existente."
        )

    manifest_path, manifest = _validate_derived_dataset_dir(dataset_path)
    present_clips_by_split = _collect_present_clips_by_split(dataset_path)
    current_total_clips = sum(len(clips) for clips in present_clips_by_split.values())

    # Garante archive_* nulos no manifesto empacotado dentro do .zip (ADR-0005).
    if (
        manifest.get("archive_path") is not None
        or manifest.get("archive_sha256") is not None
        or manifest.get("archive_size_bytes") is not None
    ):
        manifest["archive_path"] = None
        manifest["archive_sha256"] = None
        manifest["archive_size_bytes"] = None
        _write_manifest(manifest_path, manifest)

    split_frames: dict[str, pd.DataFrame] | None = None
    contingency_applied = bool(manifest.get("contingency_applied", False))

    if max_clips is not None and current_total_clips > max_clips:
        split_frames = _restrict_splits_to_present_clips(
            _load_cvb_split_frames(splits_dir),
            present_clips_by_split,
        )
        proactive_note = (
            f"Contingência estratificada proativa acionada via max_clips={max_clips}: "
            f"subconjunto reduzido de {current_total_clips} para {max_clips} clipes "
            f"(seed={seed}) preservando splits congelados."
        )
        manifest = _apply_contingency_filter_in_place(
            dataset_path,
            manifest_path,
            manifest,
            split_frames,
            target_total=max_clips,
            seed=seed,
            contingency_note=proactive_note,
        )
        contingency_applied = True
        present_clips_by_split = manifest["selected_clips_by_split"]
        current_total_clips = int(manifest["totals"]["clips"])

    archive_size_bytes = _write_hybrid_zip(dataset_path, archive_file)

    if archive_size_bytes > max_archive_bytes:
        archive_file.unlink(missing_ok=True)
        target_total = (
            min(max_clips, contingency_clips) if max_clips is not None else contingency_clips
        )
        if contingency_applied or current_total_clips <= target_total:
            raise ValueError(
                f"Tamanho do pacote ({archive_size_bytes} bytes) excede o teto "
                f"max_archive_bytes ({max_archive_bytes} bytes) e não pode ser reduzido "
                f"(contingency_applied={contingency_applied}, clips={current_total_clips}, "
                f"target_total={target_total})."
            )

        if split_frames is None:
            split_frames = _restrict_splits_to_present_clips(
                _load_cvb_split_frames(splits_dir),
                present_clips_by_split,
            )
        auto_note = (
            f"Contingência estratificada automática acionada: pacote completo com "
            f"{archive_size_bytes} bytes excedeu max_archive_bytes={max_archive_bytes} bytes; "
            f"subconjunto reduzido de {current_total_clips} para {target_total} clipes "
            f"(seed={seed}) preservando splits congelados."
        )
        manifest = _apply_contingency_filter_in_place(
            dataset_path,
            manifest_path,
            manifest,
            split_frames,
            target_total=target_total,
            seed=seed,
            contingency_note=auto_note,
        )
        archive_size_bytes = _write_hybrid_zip(dataset_path, archive_file)
        if archive_size_bytes > max_archive_bytes:
            archive_file.unlink(missing_ok=True)
            raise ValueError(
                f"Tamanho do pacote após contingência ({archive_size_bytes} bytes) ainda "
                f"excede o teto max_archive_bytes ({max_archive_bytes} bytes)."
            )

    archive_sha256 = _compute_file_sha256(archive_file)
    resolved_archive = archive_file.resolve()
    dataset_parent = dataset_path.resolve().parent
    if resolved_archive.is_relative_to(dataset_parent):
        archive_path_str = resolved_archive.relative_to(dataset_parent).as_posix()
    else:
        archive_path_str = archive_file.name

    manifest["archive_path"] = archive_path_str
    manifest["archive_size_bytes"] = archive_size_bytes
    manifest["archive_sha256"] = archive_sha256
    _write_manifest(manifest_path, manifest)

    return manifest


_INT_TOKEN_RE = re.compile(r"^[+-]?\d+$")
_EXPECTED_DATA_YAML_PATHS = {
    "path": ".",
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
}
_REQUIRED_MANIFEST_FIELDS = (
    "splits",
    "totals",
    "selected_clips_by_split",
    "contingency_applied",
)
_ARCHIVE_MANIFEST_FIELDS = (
    "archive_path",
    "archive_size_bytes",
    "archive_sha256",
)
_MANIFEST_DISK_COUNT_KEYS = (
    "clips",
    "sampled_frames",
    "boxes",
    "empty_label_frames",
)
_ZIP_READ_ERRORS = (zipfile.BadZipFile, OSError, zlib.error, EOFError)


def validate_yolo_label_line(
    line: str,
    *,
    file_path: Path | str = "<inline>",
    line_number: int = 1,
    allowed_class_ids: set[int] | None = None,
    edge_epsilon: float = 1e-9,
) -> tuple[int, float, float, float, float]:
    """Valida uma linha de label YOLO e retorna ``(class_id, cx, cy, w, h)``."""
    _validate_int_param(line_number, "line_number", min_value=1)
    eps = _as_finite_float(edge_epsilon, "edge_epsilon")
    if eps < 0.0:
        raise ValueError(f"Parâmetro 'edge_epsilon' inválido: {edge_epsilon!r}. Deve ser >= 0.")

    valid_classes = {YOLO_CLASS_ID} if allowed_class_ids is None else allowed_class_ids

    def _error(reason: str) -> ValueError:
        return ValueError(f"Label YOLO inválido em '{file_path}', linha {line_number}: {reason}")

    tokens = line.strip().split()
    if len(tokens) != 5:
        raise _error(f"esperados exatamente 5 tokens, encontrados {len(tokens)}.")

    raw_class = tokens[0]
    if not _INT_TOKEN_RE.match(raw_class):
        raise _error(f"class_id não inteiro ({raw_class!r}).")
    class_id = int(raw_class)
    if class_id not in valid_classes:
        raise _error(f"class_id inválido ({class_id}): esperado {sorted(valid_classes)}.")

    coords: list[float] = []
    for coord_name, raw_token in zip(("cx", "cy", "w", "h"), tokens[1:], strict=True):
        if "_" in raw_token:
            raise _error(f"coordenada '{coord_name}' não é float finito ({raw_token!r}).")
        try:
            value = float(raw_token)
        except ValueError as exc:
            raise _error(f"coordenada '{coord_name}' não é float finito ({raw_token!r}).") from exc
        if not math.isfinite(value):
            raise _error(f"coordenada '{coord_name}' não é float finito ({raw_token!r}).")
        coords.append(value)

    cx, cy, w, h = coords

    for name, value in (("cx", cx), ("cy", cy)):
        if value < 0.0 or value > 1.0:
            raise _error(f"coordenada '{name}' fora de [0, 1] ({value}).")

    for name, value in (("w", w), ("h", h)):
        if value <= 0.0:
            raise _error(f"dimensão '{name}' deve ser > 0 ({name}={value}).")
        if value > 1.0:
            raise _error(f"dimensão '{name}' fora de (0, 1] ({name}={value}).")

    left = cx - w / 2.0
    right = cx + w / 2.0
    top = cy - h / 2.0
    bottom = cy + h / 2.0
    if left < -eps:
        raise _error(f"borda esquerda cx - w/2 < 0 ({left}).")
    if right > 1.0 + eps:
        raise _error(f"borda direita cx + w/2 > 1 ({right}).")
    if top < -eps:
        raise _error(f"borda superior cy - h/2 < 0 ({top}).")
    if bottom > 1.0 + eps:
        raise _error(f"borda inferior cy + h/2 > 1 ({bottom}).")

    return class_id, cx, cy, w, h


def _validate_data_yaml_file(data_yaml_path: Path, violations: list[str]) -> bytes | None:
    """Valida ``data.yaml`` sem depender de PyYAML e retorna os bytes lidos se existir."""
    if not data_yaml_path.is_file():
        violations.append(f"Arquivo obrigatório ausente: {data_yaml_path}")
        return None

    raw_bytes = data_yaml_path.read_bytes()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        violations.append(f"data.yaml não é UTF-8 válido ({data_yaml_path}): {exc}")
        return raw_bytes

    if "\r" in text:
        violations.append(
            f"data.yaml contém quebras de linha CR/CRLF (esperado apenas LF): {data_yaml_path}"
        )

    parsed_top: dict[str, str] = {}
    parsed_names: dict[str, str] = {}
    in_names_section = False

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        is_indented = len(raw_line) > len(raw_line.lstrip(" "))
        if not is_indented:
            in_names_section = False
            if ":" not in raw_line:
                violations.append(f"data.yaml inválido na linha {line_no}: {raw_line!r}")
                continue
            key, val = raw_line.split(":", 1)
            key = key.strip()
            val = val.strip()
            if key == "names" and val == "":
                in_names_section = True
            else:
                parsed_top[key] = val
        elif in_names_section:
            if ":" not in stripped:
                violations.append(f"data.yaml seção 'names' inválida na linha {line_no}.")
                continue
            cls_id, cls_name = stripped.split(":", 1)
            parsed_names[cls_id.strip()] = cls_name.strip()
        else:
            violations.append(f"data.yaml indentação inesperada na linha {line_no}: {raw_line!r}")

    for key, expected_val in _EXPECTED_DATA_YAML_PATHS.items():
        actual_val = parsed_top.get(key)
        if actual_val is None:
            violations.append(f"data.yaml sem chave obrigatória '{key}'.")
        elif "\\" in actual_val or actual_val != expected_val:
            violations.append(
                f"data.yaml chave '{key}' inválida: esperado {expected_val!r}, "
                f"encontrado {actual_val!r}."
            )

    expected_names = {str(YOLO_CLASS_ID): YOLO_CLASS_NAME}
    if parsed_names != expected_names:
        violations.append(
            f"data.yaml seção 'names' inválida: esperado {expected_names!r}, "
            f"encontrado {parsed_names!r}."
        )

    return raw_bytes


def _validate_manifest_file(
    manifest_path: Path,
    violations: list[str],
) -> dict[str, Any] | None:
    """Valida ``preprocessing_manifest.json`` e seus campos obrigatórios."""
    if not manifest_path.is_file():
        violations.append(f"Arquivo obrigatório ausente: {manifest_path}")
        return None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        violations.append(f"preprocessing_manifest.json inválido ({manifest_path}): {exc}")
        return None

    if not isinstance(manifest, dict):
        violations.append(f"preprocessing_manifest.json deve ser um objeto JSON: {manifest_path}")
        return None

    for field in _REQUIRED_MANIFEST_FIELDS:
        if field not in manifest:
            violations.append(f"preprocessing_manifest.json sem campo obrigatório '{field}'.")

    for dict_field in ("splits", "totals", "selected_clips_by_split"):
        if dict_field in manifest and not isinstance(manifest[dict_field], dict):
            violations.append(
                f"preprocessing_manifest.json campo '{dict_field}' deve ser objeto JSON."
            )
    if "contingency_applied" in manifest and not isinstance(manifest["contingency_applied"], bool):
        violations.append(
            "preprocessing_manifest.json campo 'contingency_applied' deve ser booleano."
        )

    return manifest


def _validate_split_directory_files(
    split_dir: Path,
    split_name: str,
    folder_name: str,
    allowed_suffixes: set[str],
    violations: list[str],
) -> dict[str, Path]:
    """Valida arquivos dentro de ``images/{split}`` ou ``labels/{split}``."""
    if not split_dir.is_dir():
        violations.append(f"Diretório obrigatório ausente: {split_dir}")
        return {}

    by_stem: dict[str, Path] = {}
    for entry in sorted(split_dir.iterdir(), key=lambda p: p.name):
        if entry.is_dir():
            violations.append(
                f"Subdiretório inesperado em {folder_name}/{split_name}: {entry.name}"
            )
            continue
        if not entry.is_file():
            violations.append(
                f"Entrada inesperada (não arquivo) em {folder_name}/{split_name}: {entry.name}"
            )
            continue
        if entry.suffix.lower() not in allowed_suffixes:
            violations.append(
                f"Extensão inesperada em {folder_name}/{split_name}: {entry.name} "
                f"(esperado {sorted(allowed_suffixes)})."
            )
            continue

        stem = entry.stem
        if "__" not in stem:
            violations.append(
                f"Stem inválido em {folder_name}/{split_name}: {entry.name} "
                "(esperado '<clip_id>__<frame_stem>')."
            )
        else:
            clip_id, frame_stem = stem.rsplit("__", 1)
            if not clip_id.strip() or not frame_stem.strip():
                violations.append(
                    f"Stem inválido em {folder_name}/{split_name}: {entry.name} "
                    "(clip_id ou frame_stem vazio)."
                )

        if stem in by_stem:
            violations.append(f"Stem duplicado em {folder_name}/{split_name}: {stem!r}")
            continue
        by_stem[stem] = entry

    return by_stem


def _validate_split_contents(
    dataset_path: Path,
    split_name: str,
    violations: list[str],
) -> tuple[dict[str, int], set[str], set[str]]:
    """Valida paridade imagem-label, linhas YOLO e coleta clipes de um split."""
    img_by_stem = _validate_split_directory_files(
        dataset_path / "images" / split_name,
        split_name,
        "images",
        {".jpg", ".jpeg"},
        violations,
    )
    lbl_by_stem = _validate_split_directory_files(
        dataset_path / "labels" / split_name,
        split_name,
        "labels",
        {".txt"},
        violations,
    )

    img_stems = set(img_by_stem)
    lbl_stems = set(lbl_by_stem)
    missing_labels = sorted(img_stems - lbl_stems)
    orphan_labels = sorted(lbl_stems - img_stems)
    if missing_labels:
        violations.append(
            f"Paridade imagem-label violada no split '{split_name}': "
            f"labels ausentes para {missing_labels[:5]}"
            + (f" (+{len(missing_labels) - 5})" if len(missing_labels) > 5 else "")
        )
    if orphan_labels:
        violations.append(
            f"Paridade imagem-label violada no split '{split_name}': "
            f"labels órfãs sem imagem para {orphan_labels[:5]}"
            + (f" (+{len(orphan_labels) - 5})" if len(orphan_labels) > 5 else "")
        )

    boxes = 0
    empty_label_frames = 0
    for lbl_path in lbl_by_stem.values():
        raw_bytes = lbl_path.read_bytes()
        if raw_bytes == b"":
            empty_label_frames += 1
            continue
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            violations.append(f"Arquivo de label não é UTF-8 válido ({lbl_path}): {exc}")
            continue

        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            try:
                validate_yolo_label_line(raw_line, file_path=lbl_path, line_number=line_no)
                boxes += 1
            except ValueError as exc:
                violations.append(str(exc))

    clips_in_split = {
        stem.rsplit("__", 1)[0]
        for stem in (img_stems | lbl_stems)
        if "__" in stem and stem.rsplit("__", 1)[0].strip()
    }
    expected_members = {f"images/{split_name}/{p.name}" for p in img_by_stem.values()} | {
        f"labels/{split_name}/{p.name}" for p in lbl_by_stem.values()
    }
    summary = {
        "clips": len(clips_in_split),
        "sampled_frames": len(lbl_by_stem),
        "boxes": boxes,
        "empty_label_frames": empty_label_frames,
    }
    return summary, clips_in_split, expected_members


def _is_clean_posix_member_path(name: str, *, is_dir: bool = False) -> bool:
    """Verifica se o caminho de um membro ``.zip`` é POSIX relativo limpo."""
    if not name or "\\" in name or name.startswith("/") or ":" in name:
        return False
    candidate = name[:-1] if is_dir and name.endswith("/") else name
    parts = candidate.split("/")
    return "." not in parts and ".." not in parts and "" not in parts


def _validate_manifest_count_fields(
    actual_mapping: Mapping[str, Any],
    expected_counts: Mapping[str, int],
    *,
    section_label: str,
    violations: list[str],
) -> None:
    """Compara contagens inteiras esperadas de uma seção do manifesto com o disco."""
    for count_key in _MANIFEST_DISK_COUNT_KEYS:
        expected_val = expected_counts[count_key]
        actual_val = actual_mapping.get(count_key)
        if (
            isinstance(actual_val, bool)
            or not isinstance(actual_val, int)
            or actual_val != expected_val
        ):
            violations.append(
                f"preprocessing_manifest.json: {section_label}.{count_key} ({actual_val!r}) "
                f"diverge do observado em disco ({expected_val})."
            )


def _validate_manifest_against_disk(
    manifest: Mapping[str, Any],
    *,
    split_summaries: Mapping[str, Mapping[str, int]],
    totals: Mapping[str, int],
    clips_by_split: Mapping[str, set[str]],
    violations: list[str],
) -> None:
    """Valida consistência entre ``preprocessing_manifest.json`` e o conteúdo em disco."""
    manifest_splits = manifest.get("splits")
    if isinstance(manifest_splits, dict):
        extra_splits = sorted(set(manifest_splits) - set(VALID_SPLITS))
        if extra_splits:
            violations.append(
                "preprocessing_manifest.json: splits inesperados em 'splits': "
                + ", ".join(extra_splits)
            )
        for split_name in VALID_SPLITS:
            split_entry = manifest_splits.get(split_name)
            if not isinstance(split_entry, dict):
                violations.append(
                    f"preprocessing_manifest.json: entrada 'splits.{split_name}' "
                    "ausente ou inválida."
                )
                continue
            _validate_manifest_count_fields(
                split_entry,
                split_summaries[split_name],
                section_label=f"splits.{split_name}",
                violations=violations,
            )
            expected_clips = sorted(clips_by_split[split_name])
            actual_clips = split_entry.get("clip_ids")
            if not isinstance(actual_clips, list) or actual_clips != expected_clips:
                violations.append(
                    f"preprocessing_manifest.json: splits.{split_name}.clip_ids diverge dos "
                    "clipes observados em disco."
                )

    manifest_totals = manifest.get("totals")
    if isinstance(manifest_totals, dict):
        _validate_manifest_count_fields(
            manifest_totals,
            totals,
            section_label="totals",
            violations=violations,
        )

    manifest_selected = manifest.get("selected_clips_by_split")
    if isinstance(manifest_selected, dict):
        extra_selected = sorted(set(manifest_selected) - set(VALID_SPLITS))
        if extra_selected:
            violations.append(
                "preprocessing_manifest.json: splits inesperados em 'selected_clips_by_split': "
                + ", ".join(extra_selected)
            )
        for split_name in VALID_SPLITS:
            if split_name not in manifest_selected:
                violations.append(
                    "preprocessing_manifest.json: entrada "
                    f"'selected_clips_by_split.{split_name}' ausente."
                )
                continue
            expected_clips = sorted(clips_by_split[split_name])
            actual_clips = manifest_selected[split_name]
            if not isinstance(actual_clips, list) or actual_clips != expected_clips:
                violations.append(
                    f"preprocessing_manifest.json: selected_clips_by_split.{split_name} "
                    "diverge dos clipes observados em disco."
                )


def _validate_zip_manifest_contents(
    zip_manifest: Mapping[str, Any],
    *,
    disk_manifest: Mapping[str, Any] | None,
    violations: list[str],
) -> None:
    """Valida campos ``archive_*`` nulos e paridade com o manifesto em disco no ``.zip``."""
    for field in _ARCHIVE_MANIFEST_FIELDS:
        if field not in zip_manifest or zip_manifest[field] is not None:
            violations.append(
                f"preprocessing_manifest.json no .zip deve ter '{field}' igual a null "
                f"(encontrado {zip_manifest.get(field)!r})."
            )

    if disk_manifest is not None:
        archive_fields = set(_ARCHIVE_MANIFEST_FIELDS)
        disk_non_archive = {k: v for k, v in disk_manifest.items() if k not in archive_fields}
        zip_non_archive = {k: v for k, v in zip_manifest.items() if k not in archive_fields}
        if zip_non_archive != disk_non_archive:
            differing_keys = sorted(
                key
                for key in (set(disk_non_archive) | set(zip_non_archive))
                if (key in disk_non_archive) != (key in zip_non_archive)
                or disk_non_archive.get(key) != zip_non_archive.get(key)
            )
            violations.append(
                "preprocessing_manifest.json no .zip diverge do manifesto em disco nos campos: "
                + ", ".join(differing_keys)
            )


def _validate_zip_archive(
    archive_file: Path,
    *,
    max_archive_bytes: int | None,
    data_yaml_bytes: bytes | None,
    manifest: dict[str, Any] | None,
    expected_split_members: set[str],
    violations: list[str],
) -> tuple[int | None, str | None]:
    """Valida pacote ``.zip`` híbrido, paridade de membros e SHA-256 contra o manifesto."""
    if not archive_file.is_file():
        violations.append(f"Pacote .zip não encontrado ou inválido: {archive_file}")
        return None, None

    archive_size_bytes = archive_file.stat().st_size
    if max_archive_bytes is not None and archive_size_bytes > max_archive_bytes:
        violations.append(
            f"Tamanho do pacote ({archive_size_bytes} bytes) excede "
            f"max_archive_bytes ({max_archive_bytes} bytes)."
        )

    try:
        with zipfile.ZipFile(archive_file, mode="r") as zf:
            try:
                corrupt_member = zf.testzip()
            except _ZIP_READ_ERRORS as exc:
                violations.append(
                    f"Erro ao verificar integridade dos membros do .zip ({archive_file}): {exc}"
                )
            else:
                if corrupt_member is not None:
                    violations.append(f"Membro corrompido no arquivo .zip: {corrupt_member}")

            member_names: list[str] = []
            seen_names: set[str] = set()
            for info in zf.infolist():
                name = info.filename
                raw_name = info.orig_filename
                member_names.append(name)
                if name in seen_names:
                    violations.append(f"Membro duplicado no arquivo .zip: {name}")
                seen_names.add(name)

                is_dir_entry = info.is_dir()
                if not _is_clean_posix_member_path(
                    raw_name, is_dir=is_dir_entry
                ) or not _is_clean_posix_member_path(name, is_dir=is_dir_entry):
                    violations.append(f"Membro .zip sem caminho POSIX relativo limpo: {raw_name!r}")
                if is_dir_entry:
                    violations.append(f"Entrada de diretório inesperada no .zip: {name!r}")
                    continue

                suffix = PurePosixPath(name).suffix.lower()
                if suffix in {".jpg", ".jpeg"}:
                    if info.compress_type != zipfile.ZIP_STORED:
                        violations.append(
                            f"Compressão inválida para imagem '{name}': esperado ZIP_STORED, "
                            f"encontrado {info.compress_type}."
                        )
                elif suffix in {".txt", ".yaml", ".json"}:
                    if info.compress_type != zipfile.ZIP_DEFLATED:
                        violations.append(
                            f"Compressão inválida para metadado/label '{name}': "
                            f"esperado ZIP_DEFLATED, encontrado {info.compress_type}."
                        )

            member_set = set(member_names)
            for root_file in ("data.yaml", "preprocessing_manifest.json"):
                if root_file not in member_set:
                    violations.append(f"Membro obrigatório ausente na raiz do .zip: {root_file}")

            if "data.yaml" in member_set and data_yaml_bytes is not None:
                try:
                    zip_data_yaml = zf.read("data.yaml")
                except _ZIP_READ_ERRORS as exc:
                    violations.append(f"data.yaml ilegível no .zip ({archive_file}): {exc}")
                else:
                    if zip_data_yaml != data_yaml_bytes:
                        violations.append(
                            "Conteúdo de data.yaml no .zip diverge do diretório derivado."
                        )

            if "preprocessing_manifest.json" in member_set:
                try:
                    zip_manifest = json.loads(
                        zf.read("preprocessing_manifest.json").decode("utf-8")
                    )
                except (json.JSONDecodeError, UnicodeDecodeError, *_ZIP_READ_ERRORS) as exc:
                    violations.append(f"preprocessing_manifest.json inválido no .zip: {exc}")
                else:
                    if not isinstance(zip_manifest, dict):
                        violations.append(
                            "preprocessing_manifest.json no .zip não é um objeto JSON."
                        )
                    else:
                        _validate_zip_manifest_contents(
                            zip_manifest,
                            disk_manifest=manifest,
                            violations=violations,
                        )

            expected_all = expected_split_members | {"data.yaml", "preprocessing_manifest.json"}
            missing_members = sorted(expected_all - member_set)
            extra_members = sorted(member_set - expected_all)
            if missing_members:
                violations.append(
                    f"Paridade .zip violada: membros ausentes no .zip: {missing_members[:5]}"
                    + (f" (+{len(missing_members) - 5})" if len(missing_members) > 5 else "")
                )
            if extra_members:
                violations.append(
                    f"Paridade .zip violada: membros extras no .zip: {extra_members[:5]}"
                    + (f" (+{len(extra_members) - 5})" if len(extra_members) > 5 else "")
                )
    except _ZIP_READ_ERRORS as exc:
        violations.append(f"Arquivo .zip inválido ou ilegível ({archive_file}): {exc}")
        return archive_size_bytes, None

    archive_sha256 = _compute_file_sha256(archive_file)
    if manifest is not None:
        manifest_size = manifest.get("archive_size_bytes")
        if manifest_size is not None and manifest_size != archive_size_bytes:
            violations.append(
                f"archive_size_bytes no manifesto ({manifest_size}) diverge do pacote "
                f"({archive_size_bytes})."
            )
        manifest_sha = manifest.get("archive_sha256")
        if manifest_sha is not None and manifest_sha != archive_sha256:
            violations.append(
                f"archive_sha256 no manifesto ({manifest_sha}) diverge do SHA-256 real do "
                f"pacote ({archive_sha256})."
            )

    return archive_size_bytes, archive_sha256


def validate_yolo_dataset(
    dataset_dir: Path | str,
    *,
    archive_path: Path | str | None = None,
    max_archive_bytes: int | None = None,
) -> dict[str, Any]:
    """Valida diretório derivado YOLO e, opcionalmente, seu pacote ``.zip`` híbrido."""
    if max_archive_bytes is not None:
        _validate_int_param(max_archive_bytes, "max_archive_bytes", min_value=1)

    dataset_path = Path(dataset_dir)
    if not dataset_path.is_dir():
        raise ValueError(f"Diretório do dataset YOLO não encontrado: {dataset_path}")

    violations: list[str] = []
    data_yaml_bytes = _validate_data_yaml_file(dataset_path / "data.yaml", violations)
    manifest = _validate_manifest_file(dataset_path / "preprocessing_manifest.json", violations)

    split_summaries: dict[str, dict[str, int]] = {}
    clips_by_split: dict[str, set[str]] = {}
    expected_split_members: set[str] = set()

    for split_name in VALID_SPLITS:
        summary, clips_in_split, split_members = _validate_split_contents(
            dataset_path, split_name, violations
        )
        split_summaries[split_name] = summary
        clips_by_split[split_name] = clips_in_split
        expected_split_members.update(split_members)

    for left_split, right_split in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(clips_by_split[left_split] & clips_by_split[right_split])
        if overlap:
            violations.append(
                f"Vazamento de clip_id entre splits '{left_split}' e '{right_split}': "
                f"{', '.join(overlap)}"
            )

    totals = {
        key: sum(split_summaries[split_name][key] for split_name in VALID_SPLITS)
        for key in _MANIFEST_DISK_COUNT_KEYS
    }
    if manifest is not None:
        _validate_manifest_against_disk(
            manifest,
            split_summaries=split_summaries,
            totals=totals,
            clips_by_split=clips_by_split,
            violations=violations,
        )

    archive_checked = archive_path is not None
    archive_size_bytes: int | None = None
    archive_sha256: str | None = None
    if archive_path is not None:
        archive_size_bytes, archive_sha256 = _validate_zip_archive(
            Path(archive_path),
            max_archive_bytes=max_archive_bytes,
            data_yaml_bytes=data_yaml_bytes,
            manifest=manifest,
            expected_split_members=expected_split_members,
            violations=violations,
        )

    if violations:
        bullet_list = "\n".join(f"- {item}" for item in violations)
        raise ValueError(
            f"Validação do dataset YOLO falhou em '{dataset_path}' "
            f"({len(violations)} violação(ões)):\n{bullet_list}"
        )

    return {
        "valid": True,
        "splits": split_summaries,
        "totals": totals,
        "archive_checked": archive_checked,
        "archive_size_bytes": archive_size_bytes,
        "archive_sha256": archive_sha256,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    """Constrói parser CLI para pré-processamento local e empacotamento do CVB."""
    parser = argparse.ArgumentParser(
        description=(
            "Pré-processa o dataset CVB em passada única (5 fps, 640 px, formato YOLO) "
            "e gera pacote .zip híbrido pronto para Colab/Kaggle."
        ),
    )
    parser.add_argument(
        "--cvb-dir",
        type=Path,
        default=DEFAULT_CVB_DIR,
        help=f"Diretório raiz do dataset CVB (padrão: {DEFAULT_CVB_DIR.as_posix()}).",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help=f"Diretório dos splits congelados (padrão: {DEFAULT_SPLITS_DIR.as_posix()}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Diretório derivado de saída YOLO (padrão: {DEFAULT_OUTPUT_DIR.as_posix()}).",
    )
    parser.add_argument(
        "--archive-path",
        type=Path,
        default=DEFAULT_ARCHIVE_PATH,
        help=f"Caminho do pacote .zip final (padrão: {DEFAULT_ARCHIVE_PATH.as_posix()}).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=DEFAULT_STRIDE,
        help=f"Passo de subamostragem temporal em quadros (padrão: {DEFAULT_STRIDE}).",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=DEFAULT_MAX_SIDE,
        help=f"Lado maior máximo das imagens JPEG em pixels (padrão: {DEFAULT_MAX_SIDE}).",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=DEFAULT_JPEG_QUALITY,
        help=f"Qualidade JPEG de 1 a 100 (padrão: {DEFAULT_JPEG_QUALITY}).",
    )
    parser.add_argument(
        "--max-archive-bytes",
        type=int,
        default=DEFAULT_MAX_ARCHIVE_BYTES,
        help=f"Teto máximo do pacote .zip em bytes (padrão: {DEFAULT_MAX_ARCHIVE_BYTES}).",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=None,
        help="Limite máximo opcional de clipes para subconjunto estratificado proativo.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed determinística (padrão: {DEFAULT_SEED}).",
    )
    return parser


def _format_cli_summary(
    manifest: Mapping[str, Any],
    *,
    max_archive_bytes: int,
) -> str:
    """Formata resumo legível em PT-BR das estatísticas e do pacote final do CVB."""
    splits = manifest["splits"]
    totals = manifest["totals"]
    archive_size_bytes = manifest.get("archive_size_bytes")
    archive_size_mb = (
        f"{archive_size_bytes / (1024 * 1024):.2f} MB"
        if isinstance(archive_size_bytes, int) and not isinstance(archive_size_bytes, bool)
        else "N/A"
    )
    max_archive_mb = max_archive_bytes / (1024 * 1024)
    contingency_applied = bool(manifest.get("contingency_applied", False))
    contingency_note = manifest.get("contingency_note")
    clamped_boxes = totals.get("clamped_boxes")
    dropped_boxes = totals.get("dropped_degenerate_boxes")
    clamped_boxes_str = "N/A" if clamped_boxes is None else str(clamped_boxes)
    dropped_boxes_str = "N/A" if dropped_boxes is None else str(dropped_boxes)

    lines = [
        "=== Pré-processamento local do CVB (YOLO) ===",
        "Splits:",
    ]
    for split_name in VALID_SPLITS:
        split_stats = splits[split_name]
        lines.append(
            f"  - {split_name}: clipes={split_stats['clips']}, "
            f"quadros={split_stats['sampled_frames']}, "
            f"caixas={split_stats['boxes']}, "
            f"quadros_vazios={split_stats['empty_label_frames']}"
        )

    lines.extend(
        [
            "Totais:",
            f"  - clipes: {totals['clips']}",
            f"  - quadros_brutos: {totals['raw_frames']}",
            f"  - quadros_amostrados: {totals['sampled_frames']}",
            f"  - caixas: {totals['boxes']}",
            f"  - caixas_clampadas: {clamped_boxes_str}",
            f"  - caixas_degeneradas_descartadas: {dropped_boxes_str}",
            f"  - quadros_vazios: {totals['empty_label_frames']}",
            "Pacote:",
            f"  - arquivo: {manifest.get('archive_path')}",
            f"  - tamanho: {archive_size_bytes} bytes ({archive_size_mb})",
            f"  - teto_maximo: {max_archive_bytes} bytes ({max_archive_mb:.2f} MB)",
            f"  - sha256: {manifest.get('archive_sha256')}",
            f"  - contingencia_ativa (contingency_applied): {contingency_applied}",
        ]
    )
    if contingency_note:
        lines.append(f"  - nota_contingencia: {contingency_note}")

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada CLI do pré-processamento CVB (`python -m data.preprocess_cvb`)."""
    args = _build_arg_parser().parse_args(argv)
    _validate_int_param(args.max_archive_bytes, "max_archive_bytes", min_value=1)

    selected_clips: dict[str, list[str]] | None = None
    contingency_applied = False
    contingency_note: str | None = None

    if args.max_clips is not None:
        _validate_int_param(args.max_clips, "max_clips", min_value=1)
        _validate_int_param(args.seed, "seed", min_value=0)
        split_frames = _load_cvb_split_frames(args.splits_dir)
        total_clips = sum(len(df) for df in split_frames.values())
        if args.max_clips < total_clips:
            selected_clips = select_stratified_clip_subset(
                split_frames,
                target_total=args.max_clips,
                seed=args.seed,
            )
            contingency_applied = True
            contingency_note = (
                f"Contingência estratificada proativa acionada via --max-clips={args.max_clips}: "
                f"subconjunto reduzido de {total_clips} para {args.max_clips} clipes "
                f"(seed={args.seed}) preservando splits congelados."
            )

    preprocess_cvb_dataset(
        args.cvb_dir,
        args.output_dir,
        splits_dir=args.splits_dir,
        stride=args.stride,
        max_side=args.max_side,
        jpeg_quality=args.jpeg_quality,
        seed=args.seed,
        selected_clips_by_split=selected_clips,
        contingency_applied=contingency_applied,
        contingency_note=contingency_note,
    )

    manifest = package_yolo_dataset(
        args.output_dir,
        args.archive_path,
        max_archive_bytes=args.max_archive_bytes,
        splits_dir=args.splits_dir,
        contingency_clips=DEFAULT_CONTINGENCY_CLIPS,
        max_clips=args.max_clips,
        seed=args.seed,
    )

    validate_yolo_dataset(
        args.output_dir,
        archive_path=args.archive_path,
        max_archive_bytes=args.max_archive_bytes,
    )

    print(_format_cli_summary(manifest, max_archive_bytes=args.max_archive_bytes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
