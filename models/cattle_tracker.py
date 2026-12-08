"""Agrupamento temporal, associação IoU e métricas de consistência para rastreamento CVB."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})

_GT_MATCH_REQUIRED_COLUMNS: tuple[str, ...] = (
    "x1_norm",
    "y1_norm",
    "x2_norm",
    "y2_norm",
    "gt_track_id",
    "behavior",
)
_TRACKS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "track_id",
    "frame_idx",
    "gt_track_id",
    "match_iou",
)
_GT_COVERAGE_REQUIRED_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "frame_stem",
    "gt_track_id",
)


@dataclass(frozen=True)
class FrameRecord:
    """Registro ordenado de um quadro no layout achatado ``<clip_id>__<frame_stem>``."""

    clip_id: str
    frame_stem: str
    image_path: Path
    seq_idx: int


@dataclass(frozen=True)
class GtMatch:
    """Resultado da associação 1-para-1 por IoU entre uma detecção e uma caixa GT."""

    gt_track_id: int
    gt_behavior: str | None
    match_iou: float
    gt_row_idx: int | None


_UNMATCHED_GT = GtMatch(
    gt_track_id=-1,
    gt_behavior=None,
    match_iou=0.0,
    gt_row_idx=None,
)


def parse_flat_frame_stem(path_or_name: Path | str) -> tuple[str, str]:
    """Extrai ``(clip_id, frame_stem)`` do nome achatado ``<clip_id>__<frame_stem>.jpg``."""
    if not isinstance(path_or_name, (Path, str)):
        raise ValueError(
            f"Esperado Path ou str para nome de quadro, recebido {type(path_or_name).__name__}."
        )
    raw = str(path_or_name)
    if not raw.strip():
        raise ValueError("Nome de quadro vazio (esperado '<clip_id>__<frame_stem>').")

    stem = Path(raw).stem
    if "__" not in stem:
        raise ValueError(
            f"Nome de quadro sem separador '__' (esperado '<clip_id>__<frame_stem>'): {raw!r}"
        )

    clip_id, frame_stem = stem.rsplit("__", 1)
    if not clip_id.strip() or not frame_stem.strip():
        raise ValueError(
            f"clip_id ou frame_stem vazio no nome de quadro (esperado '<clip_id>__<frame_stem>'): "
            f"{raw!r}"
        )
    return clip_id, frame_stem


def group_frames_by_clip(
    image_paths: Sequence[Path | str] | Path,
) -> dict[str, list[FrameRecord]]:
    """Agrupa imagens por ``clip_id`` em ordem temporal ascendente determinística."""
    if isinstance(image_paths, bytes):
        raise ValueError("image_paths deve ser um diretório (Path) ou sequência de caminhos.")

    if isinstance(image_paths, (Path, str)):
        directory = Path(image_paths)
        if not directory.exists():
            raise FileNotFoundError(f"Diretório de imagens não encontrado: {directory}")
        if not directory.is_dir():
            raise ValueError(f"Caminho informado não é um diretório: {directory}")
        candidates = [
            entry
            for entry in directory.iterdir()
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]
    else:
        candidates = [Path(item) for item in image_paths]

    grouped_raw: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    seen_stems: dict[str, set[str]] = defaultdict(set)

    for path in candidates:
        clip_id, frame_stem = parse_flat_frame_stem(path)
        if frame_stem in seen_stems[clip_id]:
            raise ValueError(
                f"frame_stem duplicado dentro do mesmo clip_id={clip_id!r}: {frame_stem!r}"
            )
        seen_stems[clip_id].add(frame_stem)
        grouped_raw[clip_id].append((frame_stem, path))

    ordered: dict[str, list[FrameRecord]] = {}
    for clip_id in sorted(grouped_raw):
        frames_sorted = sorted(grouped_raw[clip_id], key=lambda pair: pair[0])
        ordered[clip_id] = [
            FrameRecord(
                clip_id=clip_id,
                frame_stem=frame_stem,
                image_path=image_path,
                seq_idx=seq_idx,
            )
            for seq_idx, (frame_stem, image_path) in enumerate(frames_sorted)
        ]
    return ordered


def _as_boxes_array(
    boxes: np.ndarray | Sequence[Sequence[float]],
    param_name: str,
) -> np.ndarray:
    """Converte entrada de caixas ``[x1, y1, x2, y2]`` para ndarray 2D ``(N, 4)`` em float64."""
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.size == 0:
        if arr.ndim == 1 and arr.shape == (0,):
            return np.empty((0, 4), dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 4:
            return arr.reshape((arr.shape[0], 4))
        raise ValueError(f"Parâmetro '{param_name}' com formato inválido para vazio: {arr.shape}.")

    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Parâmetro '{param_name}' deve ter shape (N, 4), recebido {arr.shape}.")
    return arr


def compute_iou_matrix(
    boxes_a: np.ndarray | Sequence[Sequence[float]],
    boxes_b: np.ndarray | Sequence[Sequence[float]],
) -> np.ndarray:
    """Calcula a matriz IoU ``(len(boxes_a), len(boxes_b))`` para caixas ``[x1, y1, x2, y2]``."""
    arr_a = _as_boxes_array(boxes_a, "boxes_a")
    arr_b = _as_boxes_array(boxes_b, "boxes_b")

    num_a = arr_a.shape[0]
    num_b = arr_b.shape[0]
    if num_a == 0 or num_b == 0:
        return np.empty((num_a, num_b), dtype=np.float64)

    width_a = np.maximum(0.0, arr_a[:, 2] - arr_a[:, 0])
    height_a = np.maximum(0.0, arr_a[:, 3] - arr_a[:, 1])
    area_a = width_a * height_a

    width_b = np.maximum(0.0, arr_b[:, 2] - arr_b[:, 0])
    height_b = np.maximum(0.0, arr_b[:, 3] - arr_b[:, 1])
    area_b = width_b * height_b

    inter_x1 = np.maximum(arr_a[:, None, 0], arr_b[None, :, 0])
    inter_y1 = np.maximum(arr_a[:, None, 1], arr_b[None, :, 1])
    inter_x2 = np.minimum(arr_a[:, None, 2], arr_b[None, :, 2])
    inter_y2 = np.minimum(arr_a[:, None, 3], arr_b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union_area = area_a[:, None] + area_b[None, :] - inter_area
    valid = (area_a[:, None] > 0.0) & (area_b[None, :] > 0.0) & (union_area > 0.0)
    safe_union = np.where(valid, union_area, 1.0)
    iou = np.where(valid, inter_area / safe_union, 0.0)
    return np.clip(iou, 0.0, 1.0).astype(np.float64, copy=False)


def match_detections_to_gt(
    det_boxes: np.ndarray | Sequence[Sequence[float]],
    gt_df: pd.DataFrame,
    *,
    iou_threshold: float = 0.50,
) -> list[GtMatch]:
    """Associa detecções a caixas GT em emparelhamento 1-para-1 guloso por IoU decrescente."""
    if (
        isinstance(iou_threshold, bool)
        or not isinstance(iou_threshold, (int, float))
        or not math.isfinite(float(iou_threshold))
        or not (0.0 < float(iou_threshold) <= 1.0)
    ):
        raise ValueError(
            f"iou_threshold deve estar no intervalo (0.0, 1.0], recebido {iou_threshold!r}."
        )
    threshold = float(iou_threshold)

    missing_cols = [col for col in _GT_MATCH_REQUIRED_COLUMNS if col not in gt_df.columns]
    if missing_cols:
        raise ValueError(f"gt_df sem colunas obrigatórias para associação IoU: {missing_cols}.")

    det_arr = _as_boxes_array(det_boxes, "det_boxes")
    num_dets = det_arr.shape[0]
    if num_dets == 0:
        return []
    if gt_df.empty:
        return [_UNMATCHED_GT] * num_dets

    gt_arr = gt_df[["x1_norm", "y1_norm", "x2_norm", "y2_norm"]].to_numpy(dtype=np.float64)
    iou_matrix = compute_iou_matrix(det_arr, gt_arr)

    det_indices, gt_indices = np.where(iou_matrix >= threshold)
    candidates: list[tuple[float, int, int]] = [
        (float(iou_matrix[int(d_idx), int(g_idx)]), int(d_idx), int(g_idx))
        for d_idx, g_idx in zip(det_indices, gt_indices, strict=True)
    ]
    # Ordem decrescente de IoU, desempate determinístico por (det_idx, gt_idx) crescente
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    matches: list[GtMatch] = [_UNMATCHED_GT] * num_dets
    matched_dets: set[int] = set()
    matched_gts: set[int] = set()

    for iou_val, det_idx, gt_idx in candidates:
        if det_idx in matched_dets or gt_idx in matched_gts:
            continue
        matched_dets.add(det_idx)
        matched_gts.add(gt_idx)

        row = gt_df.iloc[gt_idx]
        raw_behavior = row["behavior"]
        gt_behavior = None if pd.isna(raw_behavior) else str(raw_behavior)
        raw_index = gt_df.index[gt_idx]
        gt_row_idx = int(raw_index) if isinstance(raw_index, (int, np.integer)) else int(gt_idx)

        matches[det_idx] = GtMatch(
            gt_track_id=int(row["gt_track_id"]),
            gt_behavior=gt_behavior,
            match_iou=float(iou_val),
            gt_row_idx=gt_row_idx,
        )

    return matches


def _validate_allowed_splits(
    df: pd.DataFrame,
    df_name: str,
    allowed_splits: set[str],
) -> None:
    """Enforça RNF02/ADR-0011 rejeitando split ``test`` ou fora de ``allowed_splits``."""
    if "split" not in df.columns:
        return

    if df["split"].isna().any():
        raise ValueError(f"{df_name} contém valores nulos na coluna 'split'.")

    observed = {str(val) for val in df["split"].unique()}
    if "test" in observed:
        raise ValueError(
            f"Violação RNF02: {df_name} contém split='test', proibido na avaliação de "
            "consistência de rastreamento."
        )
    disallowed = sorted(observed - allowed_splits)
    if disallowed:
        raise ValueError(
            f"{df_name} contém splits fora de allowed_splits={sorted(allowed_splits)}: "
            f"{disallowed}."
        )


def evaluate_track_consistency(
    tracks_df: pd.DataFrame,
    gt_df: pd.DataFrame | None = None,
    *,
    allowed_splits: tuple[str, ...] = ("val",),
) -> dict[str, Any]:
    """Calcula métricas determinísticas de consistência de trajetórias na validação (RNF02)."""
    if not allowed_splits:
        raise ValueError("allowed_splits não pode ser vazio.")
    allowed_set = {str(s) for s in allowed_splits}
    if "test" in allowed_set:
        raise ValueError(
            "Violação RNF02: split='test' não pode ser incluído em allowed_splits para "
            "avaliação de consistência de rastreamento."
        )

    required_track_cols = list(_TRACKS_REQUIRED_COLUMNS)
    if gt_df is not None:
        required_track_cols.append("frame_stem")
    missing_track_cols = [col for col in required_track_cols if col not in tracks_df.columns]
    if missing_track_cols:
        raise ValueError(f"tracks_df sem colunas obrigatórias: {missing_track_cols}.")

    _validate_allowed_splits(tracks_df, "tracks_df", allowed_set)

    if gt_df is not None:
        missing_gt_cols = [col for col in _GT_COVERAGE_REQUIRED_COLUMNS if col not in gt_df.columns]
        if missing_gt_cols:
            raise ValueError(f"gt_df sem colunas obrigatórias: {missing_gt_cols}.")
        _validate_allowed_splits(gt_df, "gt_df", allowed_set)

    num_detections = int(len(tracks_df))
    num_clips = int(tracks_df["clip_id"].nunique()) if num_detections > 0 else 0

    valid_track_mask = tracks_df["track_id"].notna() & (tracks_df["track_id"] >= 0)
    valid_tracks_df = tracks_df.loc[valid_track_mask]

    if valid_tracks_df.empty:
        num_tracks = 0
        track_length_mean = 0.0
        track_length_median = 0.0
        track_length_min = 0
        track_length_max = 0
    else:
        track_lengths = (
            valid_tracks_df.groupby(["clip_id", "track_id"], sort=True).size().to_numpy(dtype=int)
        )
        num_tracks = int(len(track_lengths))
        track_length_mean = float(np.mean(track_lengths))
        track_length_median = float(np.median(track_lengths))
        track_length_min = int(np.min(track_lengths))
        track_length_max = int(np.max(track_lengths))

    matched_mask = (
        tracks_df["gt_track_id"].notna()
        & (tracks_df["gt_track_id"] >= 0)
        & tracks_df["match_iou"].notna()
        & (tracks_df["match_iou"] > 0.0)
    )
    gt_match_rate = float(matched_mask.sum() / num_detections) if num_detections > 0 else 0.0

    matched_valid = tracks_df.loc[matched_mask & valid_track_mask]
    if matched_valid.empty:
        track_purity = 0.0
        fragmentation = 0.0
        id_switches = 0
    else:
        majority_sum = 0
        for _, group in matched_valid.groupby(["clip_id", "track_id"], sort=True):
            majority_sum += int(group["gt_track_id"].value_counts().iloc[0])
        track_purity = float(majority_sum / len(matched_valid))

        distinct_tracks_per_gt: list[int] = []
        total_switches = 0
        for _, group in matched_valid.groupby(["clip_id", "gt_track_id"], sort=True):
            distinct_tracks_per_gt.append(int(group["track_id"].nunique()))
            ordered_group = group.sort_values(
                by=["frame_idx", "track_id"],
                ascending=[True, True],
                kind="mergesort",
            )
            track_seq = ordered_group["track_id"].to_numpy(dtype=np.int64)
            if len(track_seq) > 1:
                total_switches += int(np.sum(track_seq[1:] != track_seq[:-1]))

        fragmentation = float(np.mean(distinct_tracks_per_gt))
        id_switches = int(total_switches)

    if gt_df is None:
        gt_coverage_rate: float | None = None
    elif gt_df.empty:
        gt_coverage_rate = 0.0
    else:
        gt_keys = set(
            zip(
                gt_df["clip_id"].astype(str),
                gt_df["frame_stem"].astype(str),
                gt_df["gt_track_id"].astype(int),
                strict=True,
            )
        )
        matched_rows = tracks_df.loc[matched_mask]
        matched_keys = set(
            zip(
                matched_rows["clip_id"].astype(str),
                matched_rows["frame_stem"].astype(str),
                matched_rows["gt_track_id"].astype(int),
                strict=True,
            )
        )
        gt_coverage_rate = float(len(gt_keys & matched_keys) / len(gt_keys)) if gt_keys else 0.0

    return {
        "num_clips": num_clips,
        "num_detections": num_detections,
        "num_tracks": num_tracks,
        "track_length_mean": track_length_mean,
        "track_length_median": track_length_median,
        "track_length_min": track_length_min,
        "track_length_max": track_length_max,
        "gt_match_rate": gt_match_rate,
        "track_purity": track_purity,
        "fragmentation": fragmentation,
        "id_switches": id_switches,
        "gt_coverage_rate": gt_coverage_rate,
    }
