"""Pré-processamento local do dataset CVB (30 fps -> 5 fps, 640 px, formato YOLO)."""

from __future__ import annotations

import json
import math
import random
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


def _validate_output_outside_cvb(cvb_path: Path, output_path: Path) -> None:
    """Garante que ``output_dir`` não coincide nem reside dentro de ``cvb_dir``."""
    resolved_cvb = cvb_path.resolve()
    resolved_out = output_path.resolve()
    if resolved_out == resolved_cvb or resolved_out.is_relative_to(resolved_cvb):
        raise ValueError(
            f"Parâmetro 'output_dir' inválido ({output_path}): "
            "não pode coincidir ou residir dentro de 'cvb_dir' (invariante somente leitura)."
        )


def _load_and_validate_cvb_splits(splits_dir: Path | str) -> dict[str, dict[str, str]]:
    """Carrega ``cvb_{train,val,test}.csv`` via ``load_cvb_split`` e valida isolamento."""
    beh_code_by_split: dict[str, dict[str, str]] = {}
    owner_by_clip: dict[str, str] = {}

    for split_name in VALID_SPLITS:
        df = load_cvb_split(split_name, splits_dir=splits_dir)
        split_clips: dict[str, str] = {}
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
            if clip_id in split_clips:
                raise ValueError(f"clip_id duplicado no split '{split_name}': {clip_id}")
            if clip_id in owner_by_clip:
                raise ValueError(
                    f"Sobreposição/vazamento de clip_id entre splits "
                    f"'{owner_by_clip[clip_id]}' e '{split_name}': {clip_id}"
                )
            owner_by_clip[clip_id] = split_name
            split_clips[clip_id] = str(row["beh_code"])
        beh_code_by_split[split_name] = split_clips

    return beh_code_by_split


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
    manifest_payload = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(manifest_payload)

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
