"""Índice compacto de ground truth do dataset CVB a 5 fps em formato Parquet."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from data.preprocess_cvb import (
    DEFAULT_CVB_DIR,
    DEFAULT_STRIDE,
    _as_finite_float,
    _index_selected_annotations,
    _load_and_validate_cvb_splits,
    _load_clip_coco_payload,
    _validate_dimensions,
    _validate_int_param,
    _validate_path_outside_root,
    select_subsampled_frames,
)
from data.splits import DEFAULT_SPLITS_DIR, VALID_SPLITS

GT_INDEX_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "split",
    "frame_idx",
    "frame_stem",
    "ann_id",
    "gt_track_id",
    "gt_animal_id",
    "behavior",
    "occluded",
    "x1_norm",
    "y1_norm",
    "x2_norm",
    "y2_norm",
)
DEFAULT_GT_INDEX_PATH = Path("dados/derived/cvb_gt_5fps.parquet")

_COORD_COLUMNS: tuple[str, ...] = ("x1_norm", "y1_norm", "x2_norm", "y2_norm")
_SPLIT_ORDER: dict[str, int] = {name: idx for idx, name in enumerate(VALID_SPLITS)}


def clamp_coco_bbox_xyxy(
    bbox: Sequence[float],
    image_width: int | float,
    image_height: int | float,
) -> tuple[float, float, float, float] | None:
    """Converte bbox COCO ``[x, y, w, h]`` em ``(x1_norm, y1_norm, x2_norm, y2_norm)`` clamped."""
    width, height = _validate_dimensions(image_width, image_height)
    if isinstance(bbox, (str, bytes)) or not isinstance(bbox, Sequence) or len(bbox) != 4:
        raise ValueError(f"Parâmetro 'bbox' inválido: {bbox!r}. Deve ter exatamente 4 valores.")

    x = _as_finite_float(bbox[0], "bbox[0]")
    y = _as_finite_float(bbox[1], "bbox[1]")
    w = _as_finite_float(bbox[2], "bbox[2]")
    h = _as_finite_float(bbox[3], "bbox[3]")

    if w <= 0.0 or h <= 0.0:
        return None

    x1 = min(max(x, 0.0), width)
    y1 = min(max(y, 0.0), height)
    x2 = min(max(x + w, 0.0), width)
    y2 = min(max(y + h, 0.0), height)

    if x2 <= x1 or y2 <= y1:
        return None

    x1_norm = min(max(x1 / width, 0.0), 1.0)
    y1_norm = min(max(y1 / height, 0.0), 1.0)
    x2_norm = min(max(x2 / width, 0.0), 1.0)
    y2_norm = min(max(y2 / height, 0.0), 1.0)

    if float(np.float32(x2_norm)) <= float(np.float32(x1_norm)) or float(
        np.float32(y2_norm)
    ) <= float(np.float32(y1_norm)):
        return None

    return (x1_norm, y1_norm, x2_norm, y2_norm)


def _parse_required_int(value: Any, field_name: str, clip_id: str) -> int:
    """Valida e converte campo inteiro obrigatório (rejeitando bool, nulo e vazio)."""
    if isinstance(value, bool) or value is None:
        raise ValueError(
            f"Campo obrigatório '{field_name}' ausente ou inválido no clipe '{clip_id}': {value!r}"
        )
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            try:
                return int(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"Campo '{field_name}' não é inteiro válido no clipe '{clip_id}': {value!r}"
                ) from exc
    raise ValueError(f"Campo obrigatório '{field_name}' inválido no clipe '{clip_id}': {value!r}")


def _resolve_frame_dimensions(
    cvb_path: Path,
    clip_id: str,
    basename: str,
    img_rec: dict[str, Any],
) -> tuple[float, float]:
    """Obtém ``(width, height)`` do registro COCO ou, em fallback, do quadro bruto."""
    raw_w = img_rec.get("width")
    raw_h = img_rec.get("height")
    if raw_w is not None and raw_h is not None:
        return _validate_dimensions(raw_w, raw_h)

    source_path = cvb_path / "raw_frames" / clip_id / basename
    if not source_path.is_file():
        raise ValueError(
            f"Dimensões ausentes no JSON COCO e quadro bruto indisponível para "
            f"'{clip_id}/{basename}'."
        )
    with Image.open(source_path) as src_img:
        return _validate_dimensions(*src_img.size)


def _format_gt_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Constrói DataFrame com schema, tipos determinísticos e ordenação canônica."""
    if not rows:
        empty_data: dict[str, pd.Series] = {
            "clip_id": pd.Series([], dtype="string"),
            "split": pd.Series([], dtype="string"),
            "frame_idx": pd.Series([], dtype="int32"),
            "frame_stem": pd.Series([], dtype="string"),
            "ann_id": pd.Series([], dtype="int64"),
            "gt_track_id": pd.Series([], dtype="int32"),
            "gt_animal_id": pd.Series([], dtype="string"),
            "behavior": pd.Series([], dtype="string"),
            "occluded": pd.Series([], dtype="bool"),
            "x1_norm": pd.Series([], dtype="float32"),
            "y1_norm": pd.Series([], dtype="float32"),
            "x2_norm": pd.Series([], dtype="float32"),
            "y2_norm": pd.Series([], dtype="float32"),
        }
        return pd.DataFrame(empty_data, columns=list(GT_INDEX_COLUMNS))

    df = pd.DataFrame(rows, columns=list(GT_INDEX_COLUMNS))
    for str_col in ("clip_id", "split", "frame_stem", "gt_animal_id", "behavior"):
        df[str_col] = df[str_col].astype("string")
    df["frame_idx"] = df["frame_idx"].astype(np.int32)
    df["ann_id"] = df["ann_id"].astype(np.int64)
    df["gt_track_id"] = df["gt_track_id"].astype(np.int32)
    df["occluded"] = df["occluded"].astype(np.bool_)
    for coord_col in _COORD_COLUMNS:
        df[coord_col] = df[coord_col].astype(np.float32)

    df = df.assign(_split_rank=df["split"].map(_SPLIT_ORDER))
    df = (
        df.sort_values(
            by=["_split_rank", "clip_id", "frame_idx", "ann_id"],
            kind="mergesort",
        )
        .drop(columns=["_split_rank"])
        .reset_index(drop=True)
    )
    return df


def build_cvb_gt_index(
    cvb_dir: Path | str,
    *,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    stride: int = DEFAULT_STRIDE,
) -> pd.DataFrame:
    """Constrói o índice compacto de GT do CVB a 5 fps em modo somente leitura."""
    _validate_int_param(stride, "stride", min_value=1)

    cvb_path = Path(cvb_dir)
    if not cvb_path.is_dir():
        raise FileNotFoundError(f"Diretório raiz do CVB não encontrado: {cvb_path}")

    beh_code_by_split = _load_and_validate_cvb_splits(splits_dir)
    rows: list[dict[str, Any]] = []

    for split_name in VALID_SPLITS:
        for clip_id in sorted(beh_code_by_split[split_name]):
            images, annotations, cow_category_ids = _load_clip_coco_payload(cvb_path, clip_id)
            selected_images = select_subsampled_frames(images, stride=stride)
            anns_by_image_id = _index_selected_annotations(selected_images, annotations, clip_id)

            seen_stems: set[str] = set()
            for sample_pos, img_rec in enumerate(selected_images):
                frame_idx = sample_pos * stride
                basename = PurePosixPath(str(img_rec["file_name"]).replace("\\", "/")).name
                frame_stem = PurePosixPath(basename).stem
                if not frame_stem or frame_stem in seen_stems:
                    raise ValueError(
                        f"Stem de quadro inválido ou duplicado no clipe '{clip_id}': {basename!r}"
                    )
                seen_stems.add(frame_stem)

                width, height = _resolve_frame_dimensions(cvb_path, clip_id, basename, img_rec)

                for ann in anns_by_image_id[img_rec["id"]]:
                    if ann.get("category_id") not in cow_category_ids:
                        continue
                    if "bbox" not in ann or ann["bbox"] is None:
                        raise ValueError(f"Anotação COCO sem campo 'bbox' no clipe '{clip_id}'.")

                    clamped = clamp_coco_bbox_xyxy(ann["bbox"], width, height)
                    if clamped is None:
                        continue

                    ann_id = _parse_required_int(ann.get("id"), "ann_id", clip_id)
                    attrs = ann.get("attributes")
                    if not isinstance(attrs, dict):
                        raise ValueError(
                            f"Anotação COCO sem 'attributes' válido no clipe '{clip_id}' "
                            f"(ann_id={ann_id})."
                        )

                    gt_track_id = _parse_required_int(attrs.get("track_id"), "track_id", clip_id)
                    raw_behavior = attrs.get("behavior")
                    if raw_behavior is None or not str(raw_behavior).strip():
                        raise ValueError(
                            f"Campo obrigatório 'behavior' ausente/vazio no clipe '{clip_id}' "
                            f"(ann_id={ann_id})."
                        )
                    behavior = str(raw_behavior)

                    raw_animal_id = attrs.get("id")
                    gt_animal_id = "" if raw_animal_id is None else str(raw_animal_id)
                    occluded = bool(attrs.get("occluded", False))

                    x1_norm, y1_norm, x2_norm, y2_norm = clamped
                    rows.append(
                        {
                            "clip_id": clip_id,
                            "split": split_name,
                            "frame_idx": frame_idx,
                            "frame_stem": frame_stem,
                            "ann_id": ann_id,
                            "gt_track_id": gt_track_id,
                            "gt_animal_id": gt_animal_id,
                            "behavior": behavior,
                            "occluded": occluded,
                            "x1_norm": x1_norm,
                            "y1_norm": y1_norm,
                            "x2_norm": x2_norm,
                            "y2_norm": y2_norm,
                        }
                    )

    return _format_gt_dataframe(rows)


def validate_cvb_gt_index(
    gt_index: pd.DataFrame | Path | str,
    *,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
) -> dict[str, Any]:
    """Valida integridade estrutural, paridade de splits e coordenadas do índice GT."""
    if isinstance(gt_index, (str, Path)):
        parquet_path = Path(gt_index)
        if not parquet_path.is_file():
            raise FileNotFoundError(f"Arquivo de índice GT não encontrado: {parquet_path}")
        df = pd.read_parquet(parquet_path, engine="pyarrow")
    elif isinstance(gt_index, pd.DataFrame):
        df = gt_index
    else:
        raise ValueError(
            "Parâmetro 'gt_index' deve ser um pandas.DataFrame ou caminho para arquivo .parquet."
        )

    missing_cols = [col for col in GT_INDEX_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            "Índice GT inválido: colunas obrigatórias ausentes: " + ", ".join(missing_cols)
        )

    if df["gt_track_id"].isna().any():
        raise ValueError("Índice GT inválido: coluna 'gt_track_id' contém valores nulos.")
    if df["gt_track_id"].dtype == object:
        for val in df["gt_track_id"].tolist():
            if isinstance(val, bool) or (isinstance(val, str) and not val.strip()):
                raise ValueError(f"Índice GT inválido: valor inválido em 'gt_track_id': {val!r}.")

    if df["behavior"].isna().any():
        raise ValueError("Índice GT inválido: coluna 'behavior' contém valores nulos.")
    if df["behavior"].astype(str).str.strip().eq("").any():
        raise ValueError("Índice GT inválido: coluna 'behavior' contém valores vazios.")

    if df["clip_id"].isna().any() or df["clip_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Índice GT inválido: coluna 'clip_id' contém valores nulos ou vazios.")

    if df["split"].isna().any():
        raise ValueError("Índice GT inválido: coluna 'split' contém valores nulos.")

    observed_splits = set(df["split"].astype(str).tolist())
    invalid_splits = sorted(observed_splits - set(VALID_SPLITS))
    if invalid_splits:
        raise ValueError(
            "Índice GT inválido: valores desconhecidos na coluna 'split': "
            + ", ".join(invalid_splits)
        )

    beh_code_by_split = _load_and_validate_cvb_splits(splits_dir)
    expected_split_by_clip = {
        clip_id: split_name
        for split_name in VALID_SPLITS
        for clip_id in beh_code_by_split[split_name]
    }

    clips_per_split: dict[str, set[str]] = {
        split_name: set(df.loc[df["split"].astype(str) == split_name, "clip_id"].astype(str))
        for split_name in VALID_SPLITS
    }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(clips_per_split[left] & clips_per_split[right])
        if overlap:
            raise ValueError(
                f"Índice GT inválido: vazamento de clip_id entre splits '{left}' e '{right}': "
                + ", ".join(overlap)
            )

    for split_name in VALID_SPLITS:
        for clip_id in sorted(clips_per_split[split_name]):
            if clip_id not in expected_split_by_clip:
                raise ValueError(
                    f"Índice GT inválido: clip_id '{clip_id}' não pertence aos splits congelados."
                )
            expected_split = expected_split_by_clip[clip_id]
            if expected_split != split_name:
                raise ValueError(
                    f"Índice GT inválido: clip_id '{clip_id}' está no split '{split_name}', "
                    f"mas os splits congelados esperam '{expected_split}'."
                )

    coord_arrays: dict[str, np.ndarray] = {}
    for col in _COORD_COLUMNS:
        if df[col].isna().any():
            raise ValueError(f"Índice GT inválido: coluna de coordenadas '{col}' contém nulos.")
        arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError(
                f"Índice GT inválido: coluna de coordenadas '{col}' contém valores não finitos."
            )
        if (arr < 0.0).any() or (arr > 1.0).any():
            raise ValueError(
                f"Índice GT inválido: coluna '{col}' contém coordenadas fora de [0.0, 1.0]."
            )
        coord_arrays[col] = arr

    if (coord_arrays["x2_norm"] <= coord_arrays["x1_norm"]).any():
        raise ValueError("Índice GT inválido: encontradas caixas com x2_norm <= x1_norm.")
    if (coord_arrays["y2_norm"] <= coord_arrays["y1_norm"]).any():
        raise ValueError("Índice GT inválido: encontradas caixas com y2_norm <= y1_norm.")

    behavior_counts = Counter(df["behavior"].astype(str).tolist())
    split_series = df["split"].astype(str)
    return {
        "total_rows": int(len(df)),
        "total_clips": int(df["clip_id"].astype(str).nunique()),
        "rows_by_split": {
            split_name: int((split_series == split_name).sum()) for split_name in VALID_SPLITS
        },
        "clips_by_split": {
            split_name: len(clips_per_split[split_name]) for split_name in VALID_SPLITS
        },
        "behaviors": {beh: int(cnt) for beh, cnt in sorted(behavior_counts.items())},
    }


def export_cvb_gt_index(
    cvb_dir: Path | str,
    output_path: Path | str = DEFAULT_GT_INDEX_PATH,
    *,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    stride: int = DEFAULT_STRIDE,
) -> dict[str, Any]:
    """Gera, valida e exporta ``cvb_gt_5fps.parquet`` em modo somente leitura sobre ``cvb_dir``."""
    cvb_path = Path(cvb_dir)
    out_path = Path(output_path)
    _validate_path_outside_root(
        cvb_path,
        out_path,
        root_name="cvb_dir",
        target_name="output_path",
        reason="invariante somente leitura",
    )

    df = build_cvb_gt_index(cvb_path, splits_dir=splits_dir, stride=stride)
    summary = validate_cvb_gt_index(df, splits_dir=splits_dir)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, engine="pyarrow")

    return {
        "output_path": out_path.as_posix(),
        "stride": int(stride),
        **summary,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Exporta e valida o índice compacto de GT do CVB a 5 fps em Parquet.",
    )
    parser.add_argument(
        "--cvb-dir",
        type=Path,
        default=DEFAULT_CVB_DIR,
        help="Diretório raiz do dataset CVB (padrão: dados/CVB_dataset).",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help="Diretório dos splits congelados do CVB (padrão: data/splits).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_GT_INDEX_PATH,
        help="Caminho de saída do arquivo Parquet (padrão: dados/derived/cvb_gt_5fps.parquet).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=DEFAULT_STRIDE,
        help=f"Passo de subamostragem temporal (padrão: {DEFAULT_STRIDE}).",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Caminho opcional para salvar o resumo JSON da exportação.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI (``python -m data.cvb_gt_index``)."""
    args = _build_arg_parser().parse_args(argv)
    if args.summary_out is not None:
        _validate_path_outside_root(
            args.cvb_dir,
            args.summary_out,
            root_name="cvb_dir",
            target_name="summary_out",
            reason="invariante somente leitura",
        )

    summary = export_cvb_gt_index(
        args.cvb_dir,
        args.output,
        splits_dir=args.splits_dir,
        stride=args.stride,
    )
    payload = json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_out.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)

    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
