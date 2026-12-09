"""Agrupamento temporal, associação IoU, extração visual e rastreamento CVB."""

from __future__ import annotations

import contextlib
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageDraw
from torchvision import transforms

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})

VALID_EXTRACTION_MODES: tuple[str, ...] = ("bytetrack", "native", "frame_fallback")
TRACKS_PARQUET_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "split",
    "frame_idx",
    "frame_stem",
    "track_id",
    "x1_norm",
    "y1_norm",
    "x2_norm",
    "y2_norm",
    "cx",
    "cy",
    "w",
    "h",
    "conf",
    "feature_row_idx",
    "gt_track_id",
    "gt_behavior",
    "match_iou",
    "extraction_mode",
)
DEFAULT_FEATURE_BACKBONE: str = "resnet18"
DEFAULT_CROP_PADDING: float = 0.10
DEFAULT_IMAGE_SIZE: int = 224

_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
_NON_INFORMATIVE_BEHAVIORS: frozenset[str] = frozenset({"hidden", "none"})
_TRACK_COLOR_PALETTE: tuple[tuple[int, int, int], ...] = (
    (230, 57, 70),
    (29, 155, 240),
    (42, 157, 143),
    (233, 196, 106),
    (244, 162, 97),
    (155, 93, 229),
    (0, 187, 249),
    (241, 91, 181),
    (67, 170, 139),
    (249, 199, 79),
)
_RENDER_REQUIRED_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "frame_idx",
    "frame_stem",
    "track_id",
    "x1_norm",
    "y1_norm",
    "x2_norm",
    "y2_norm",
)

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


def crop_with_padding(
    image: Image.Image,
    box_norm: Sequence[float],
    padding: float = DEFAULT_CROP_PADDING,
) -> Image.Image:
    """Recorta caixa normalizada ``(x1, y1, x2, y2)`` com padding simétrico limitado às bordas."""
    if len(box_norm) != 4:
        raise ValueError(f"box_norm deve conter 4 coordenadas, recebido {len(box_norm)}.")
    if padding < 0.0 or not math.isfinite(padding):
        raise ValueError(f"padding deve ser finito e >= 0.0, recebido {padding!r}.")

    width, height = image.size
    if width < 1 or height < 1:
        raise ValueError(f"Imagem inválida com dimensões {width}x{height}.")

    x1_n, y1_n, x2_n, y2_n = (float(np.clip(float(c), 0.0, 1.0)) for c in box_norm)
    x1 = min(x1_n, x2_n) * width
    x2 = max(x1_n, x2_n) * width
    y1 = min(y1_n, y2_n) * height
    y2 = max(y1_n, y2_n) * height

    pad_x = padding * (x2 - x1)
    pad_y = padding * (y2 - y1)

    px1 = max(0, int(math.floor(x1 - pad_x)))
    py1 = max(0, int(math.floor(y1 - pad_y)))
    px2 = min(width, int(math.ceil(x2 + pad_x)))
    py2 = min(height, int(math.ceil(y2 + pad_y)))

    if px2 <= px1:
        if px1 < width:
            px2 = px1 + 1
        else:
            px1 = max(0, width - 1)
            px2 = width
    if py2 <= py1:
        if py1 < height:
            py2 = py1 + 1
        else:
            py1 = max(0, height - 1)
            py2 = height

    return image.crop((px1, py1, px2, py2)).convert("RGB")


class CattleFeatureExtractor:
    """Extrator visual congelado baseado em backbone CNN do ``timm`` (ADR-0010)."""

    crop_with_padding = staticmethod(crop_with_padding)

    def __init__(
        self,
        model_name: str = DEFAULT_FEATURE_BACKBONE,
        *,
        pretrained: bool = True,
        device: str | torch.device | None = None,
        crop_padding: float = DEFAULT_CROP_PADDING,
        image_size: int = DEFAULT_IMAGE_SIZE,
        batch_size: int = 256,
    ) -> None:
        if crop_padding < 0.0 or not math.isfinite(crop_padding):
            raise ValueError(f"crop_padding deve ser finito e >= 0.0, recebido {crop_padding!r}.")
        if image_size < 1:
            raise ValueError(f"image_size deve ser >= 1, recebido {image_size!r}.")
        if batch_size < 1:
            raise ValueError(f"batch_size deve ser >= 1, recebido {batch_size!r}.")

        self.model_name = model_name
        self.crop_padding = float(crop_padding)
        self.image_size = int(image_size)
        self.batch_size = int(batch_size)
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )

        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.to(self.device)

        self.feature_dim: int = int(self.model.num_features)
        self._transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
            ]
        )

    def _encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Codifica uma lista de imagens RGB em embeddings ``(N, feature_dim)`` float16."""
        if not images:
            return np.empty((0, self.feature_dim), dtype=np.float16)

        chunks: list[np.ndarray] = []
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), autocast_ctx:
            for start in range(0, len(images), self.batch_size):
                batch_imgs = images[start : start + self.batch_size]
                batch_tensor = torch.stack([self._transform(img) for img in batch_imgs], dim=0).to(
                    self.device
                )
                feats = self.model(batch_tensor)
                if feats.ndim > 2:
                    feats = feats.flatten(start_dim=1)
                chunks.append(feats.detach().cpu().numpy().astype(np.float16, copy=False))

        return np.concatenate(chunks, axis=0).astype(np.float16, copy=False)

    def extract_crops(
        self,
        image: Image.Image,
        boxes_norm: Sequence[Sequence[float]],
    ) -> np.ndarray:
        """Extrai embeddings float16 ``(len(boxes_norm), feature_dim)`` para recortes no quadro."""
        if len(boxes_norm) == 0:
            return np.empty((0, self.feature_dim), dtype=np.float16)

        rgb_image = image.convert("RGB")
        crops = [crop_with_padding(rgb_image, box, padding=self.crop_padding) for box in boxes_norm]
        return self._encode_images(crops)

    def extract_full_frame(self, image: Image.Image) -> np.ndarray:
        """Extrai embedding float16 ``(1, feature_dim)`` do quadro inteiro (modo fallback)."""
        return self._encode_images([image.convert("RGB")])


@dataclass(frozen=True)
class TrackedDetection:
    """Detecção rastreada sob o contrato unificado dos modos de extração (ADR-0011)."""

    frame_idx: int
    frame_stem: str
    track_id: int
    x1_norm: float
    y1_norm: float
    x2_norm: float
    y2_norm: float
    conf: float
    gt_track_id: int = -1
    gt_behavior: str | None = None
    match_iou: float = 0.0
    extraction_mode: str = "bytetrack"


def select_dominant_behavior(
    behaviors: Sequence[str | None],
    fallback: str | None = None,
) -> str | None:
    """Seleciona comportamento dominante com prioridade a classes informativas e desempate fixo."""
    cleaned: list[str] = []
    for item in behaviors:
        if item is None or pd.isna(item):
            continue
        text = str(item).strip()
        if text:
            cleaned.append(text)

    if not cleaned:
        return fallback

    informative = [b for b in cleaned if b.lower() not in _NON_INFORMATIVE_BEHAVIORS]
    pool = informative if informative else cleaned
    counts = Counter(pool)
    return min(counts.items(), key=lambda pair: (-pair[1], pair[0]))[0]


def reset_tracker_state(model: Any) -> None:
    """Reinicializa o estado interno do rastreador Ultralytics na fronteira entre clipes."""
    if model is None:
        return

    reset_fn = getattr(model, "reset_tracker", None)
    if callable(reset_fn):
        reset_fn()

    predictor = getattr(model, "predictor", None)
    if predictor is not None:
        if hasattr(predictor, "trackers"):
            predictor.trackers = []
        if hasattr(model, "predictor"):
            model.predictor = None


def _to_numpy(value: Any) -> np.ndarray:
    """Converte tensor PyTorch ou sequência numérica em ``np.ndarray`` float64."""
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "cpu"):
        return value.cpu().numpy()
    return np.asarray(value)


def _filter_clip_gt(clip_gt_df: pd.DataFrame | None, clip_id: str) -> pd.DataFrame | None:
    """Filtra ``clip_gt_df`` para o ``clip_id`` alvo quando a coluna ``clip_id`` existir."""
    if clip_gt_df is None:
        return None
    if "clip_id" in clip_gt_df.columns:
        return clip_gt_df.loc[clip_gt_df["clip_id"].astype(str) == str(clip_id)]
    return clip_gt_df


def _group_gt_by_frame_stem(clip_gt_df: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    """Indexa linhas de GT por ``frame_stem`` para consulta O(1) durante o rastreamento."""
    if clip_gt_df is None or clip_gt_df.empty:
        return {}
    if "frame_stem" not in clip_gt_df.columns:
        raise ValueError("clip_gt_df deve conter a coluna 'frame_stem'.")
    return {
        str(stem): group.reset_index(drop=True)
        for stem, group in clip_gt_df.groupby("frame_stem", sort=False)
    }


def _infer_frame_idx_mapping(
    frame_records: Sequence[FrameRecord],
    gt_by_stem: Mapping[str, pd.DataFrame],
) -> tuple[int, int, int]:
    """Infere ``(anchor_seq, anchor_gt, stride)`` consistente para ``frame_idx`` no clipe."""
    pairs: list[tuple[int, int]] = []
    for frame_record in frame_records:
        frame_gt = gt_by_stem.get(frame_record.frame_stem)
        if frame_gt is not None and not frame_gt.empty and "frame_idx" in frame_gt.columns:
            raw_idx = frame_gt["frame_idx"].iloc[0]
            if pd.notna(raw_idx):
                pairs.append((int(frame_record.seq_idx), int(raw_idx)))

    if not pairs:
        return (0, 0, 1)

    stride: int | None = None
    for idx in range(len(pairs) - 1):
        s1, g1 = pairs[idx]
        s2, g2 = pairs[idx + 1]
        delta_seq = s2 - s1
        delta_gt = g2 - g1
        if delta_seq > 0 and delta_gt > 0 and delta_gt % delta_seq == 0:
            stride = delta_gt // delta_seq
            break

    if stride is None:
        for seq_idx, gt_idx in pairs:
            if seq_idx > 0 and gt_idx > 0 and gt_idx % seq_idx == 0:
                stride = gt_idx // seq_idx
                break

    if stride is None:
        stride = 1

    anchor_seq, anchor_gt = pairs[0]
    return (anchor_seq, anchor_gt, stride)


def _resolve_frame_idx(
    frame_record: FrameRecord,
    frame_gt: pd.DataFrame | None,
    *,
    anchor_seq: int = 0,
    anchor_gt: int = 0,
    stride: int = 1,
) -> int:
    """Usa ``frame_idx`` do GT quando disponível; caso contrário extrapola com stride do clipe."""
    if frame_gt is not None and not frame_gt.empty and "frame_idx" in frame_gt.columns:
        raw_idx = frame_gt["frame_idx"].iloc[0]
        if pd.notna(raw_idx):
            return int(raw_idx)
    return int(anchor_gt + (int(frame_record.seq_idx) - anchor_seq) * stride)


def _extract_normalized_boxes(result: Any, image_path: Path) -> np.ndarray:
    """Extrai caixas ``xyxyn`` normalizadas em ``[0, 1]`` de um objeto ``Results``."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return np.empty((0, 4), dtype=np.float64)

    xyxyn = getattr(boxes, "xyxyn", None)
    if xyxyn is not None:
        arr = _to_numpy(xyxyn).astype(np.float64, copy=False).reshape(-1, 4)
        return np.clip(arr, 0.0, 1.0)

    xyxy = getattr(boxes, "xyxy", None)
    if xyxy is None:
        return np.empty((0, 4), dtype=np.float64)

    arr = _to_numpy(xyxy).astype(np.float64, copy=True).reshape(-1, 4)
    orig_shape = getattr(result, "orig_shape", None)
    if orig_shape is not None and len(orig_shape) >= 2:
        height, width = float(orig_shape[0]), float(orig_shape[1])
    else:
        with Image.open(image_path) as img:
            width, height = float(img.width), float(img.height)
    if width <= 0.0 or height <= 0.0:
        return np.empty((0, 4), dtype=np.float64)

    arr[:, [0, 2]] /= width
    arr[:, [1, 3]] /= height
    return np.clip(arr, 0.0, 1.0)


class UltralyticsClipTracker:
    """Adaptador de rastreamento ByteTrack sobre modelo ``ultralytics.YOLO`` ou stub compatível."""

    def __init__(
        self,
        model: Any,
        *,
        tracker_config: str = "bytetrack.yaml",
        conf: float = 0.25,
        iou_threshold: float = 0.50,
        imgsz: int = 640,
        device: str | None = None,
    ) -> None:
        if model is None:
            raise ValueError("model é obrigatório para UltralyticsClipTracker.")
        self.model = model
        self.tracker_config = tracker_config
        self.conf = float(conf)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.device = device

    def track_clip(
        self,
        clip_id: str,
        frame_records: Sequence[FrameRecord],
        *,
        clip_gt_df: pd.DataFrame | None = None,
    ) -> list[TrackedDetection]:
        """Rastreia um clipe reinicializando obrigatoriamente o estado do rastreador antes."""
        return track_clip_bytetrack(
            clip_id,
            frame_records,
            model=self.model,
            clip_gt_df=clip_gt_df,
            tracker_config=self.tracker_config,
            conf=self.conf,
            iou_threshold=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
        )


def track_clip_bytetrack(
    clip_id: str,
    frame_records: Sequence[FrameRecord],
    *,
    model: Any,
    clip_gt_df: pd.DataFrame | None = None,
    tracker_config: str = "bytetrack.yaml",
    conf: float = 0.25,
    iou_threshold: float = 0.50,
    imgsz: int = 640,
    device: str | None = None,
) -> list[TrackedDetection]:
    """Executa detecção + ByteTrack quadro a quadro em um clipe com reset obrigatório na borda."""
    if model is None:
        raise ValueError("model é obrigatório no modo 'bytetrack'.")

    reset_tracker_state(model)
    if not frame_records:
        return []

    filtered_gt = _filter_clip_gt(clip_gt_df, clip_id)
    gt_by_stem = _group_gt_by_frame_stem(filtered_gt)
    anchor_seq, anchor_gt, frame_stride = _infer_frame_idx_mapping(frame_records, gt_by_stem)

    detections: list[TrackedDetection] = []
    for frame_record in frame_records:
        raw_results = model.track(
            source=str(frame_record.image_path),
            persist=True,
            tracker=tracker_config,
            conf=conf,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
        if raw_results is None:
            continue
        result_list = list(raw_results) if isinstance(raw_results, (list, tuple)) else [raw_results]
        if not result_list:
            continue
        result = result_list[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue

        det_boxes = _extract_normalized_boxes(result, frame_record.image_path)
        num_boxes = det_boxes.shape[0]
        if num_boxes == 0:
            continue

        raw_conf = getattr(boxes, "conf", None)
        confs = (
            _to_numpy(raw_conf).astype(np.float64, copy=False).reshape(-1)
            if raw_conf is not None
            else np.ones(num_boxes, dtype=np.float64)
        )
        raw_ids = getattr(boxes, "id", None)
        if raw_ids is not None:
            ids_arr = _to_numpy(raw_ids).astype(np.float64, copy=False).reshape(-1)
            track_ids = [
                -1 if not math.isfinite(float(val)) else int(round(float(val))) for val in ids_arr
            ]
        else:
            track_ids = [-1] * num_boxes

        valid_indices = [
            idx
            for idx in range(num_boxes)
            if det_boxes[idx, 2] > det_boxes[idx, 0] and det_boxes[idx, 3] > det_boxes[idx, 1]
        ]
        if not valid_indices:
            continue

        valid_boxes = det_boxes[valid_indices]
        frame_gt = gt_by_stem.get(frame_record.frame_stem)
        if frame_gt is not None and not frame_gt.empty:
            gt_matches = match_detections_to_gt(
                valid_boxes,
                frame_gt,
                iou_threshold=iou_threshold,
            )
        else:
            gt_matches = [_UNMATCHED_GT] * len(valid_indices)

        frame_idx = _resolve_frame_idx(
            frame_record,
            frame_gt,
            anchor_seq=anchor_seq,
            anchor_gt=anchor_gt,
            stride=frame_stride,
        )
        for local_i, orig_idx in enumerate(valid_indices):
            match = gt_matches[local_i]
            box = valid_boxes[local_i]
            detections.append(
                TrackedDetection(
                    frame_idx=frame_idx,
                    frame_stem=frame_record.frame_stem,
                    track_id=track_ids[orig_idx],
                    x1_norm=float(box[0]),
                    y1_norm=float(box[1]),
                    x2_norm=float(box[2]),
                    y2_norm=float(box[3]),
                    conf=float(confs[orig_idx]),
                    gt_track_id=match.gt_track_id,
                    gt_behavior=match.gt_behavior,
                    match_iou=match.match_iou,
                    extraction_mode="bytetrack",
                )
            )

    return detections


def track_clip_native(
    clip_id: str,
    frame_records: Sequence[FrameRecord],
    *,
    clip_gt_df: pd.DataFrame,
) -> list[TrackedDetection]:
    """Adapta caixas e ``gt_track_id`` nativos do CVB para o contrato unificado (ADR-0011)."""
    if clip_gt_df is None:
        raise ValueError("clip_gt_df é obrigatório no modo 'native'.")

    required = (*_GT_MATCH_REQUIRED_COLUMNS, "frame_stem")
    missing = [col for col in required if col not in clip_gt_df.columns]
    if missing:
        raise ValueError(f"clip_gt_df sem colunas obrigatórias para modo 'native': {missing}.")

    filtered_gt = _filter_clip_gt(clip_gt_df, clip_id)
    gt_by_stem = _group_gt_by_frame_stem(filtered_gt)
    anchor_seq, anchor_gt, frame_stride = _infer_frame_idx_mapping(frame_records, gt_by_stem)

    detections: list[TrackedDetection] = []
    for frame_record in frame_records:
        frame_gt = gt_by_stem.get(frame_record.frame_stem)
        if frame_gt is None or frame_gt.empty:
            continue
        frame_idx = _resolve_frame_idx(
            frame_record,
            frame_gt,
            anchor_seq=anchor_seq,
            anchor_gt=anchor_gt,
            stride=frame_stride,
        )
        for row in frame_gt.itertuples(index=False):
            gt_tid = int(row.gt_track_id)
            raw_beh = row.behavior
            behavior = None if pd.isna(raw_beh) else str(raw_beh)
            detections.append(
                TrackedDetection(
                    frame_idx=frame_idx,
                    frame_stem=frame_record.frame_stem,
                    track_id=gt_tid,
                    x1_norm=float(np.clip(float(row.x1_norm), 0.0, 1.0)),
                    y1_norm=float(np.clip(float(row.y1_norm), 0.0, 1.0)),
                    x2_norm=float(np.clip(float(row.x2_norm), 0.0, 1.0)),
                    y2_norm=float(np.clip(float(row.y2_norm), 0.0, 1.0)),
                    conf=1.0,
                    gt_track_id=gt_tid,
                    gt_behavior=behavior,
                    match_iou=1.0,
                    extraction_mode="native",
                )
            )
    return detections


def track_clip_frame_fallback(
    clip_id: str,
    frame_records: Sequence[FrameRecord],
    *,
    clip_gt_df: pd.DataFrame | None = None,
) -> list[TrackedDetection]:
    """Emite 1 registro de quadro inteiro por frame com comportamento dominante (ADR-0011)."""
    filtered_gt = _filter_clip_gt(clip_gt_df, clip_id)
    gt_by_stem = _group_gt_by_frame_stem(filtered_gt)
    anchor_seq, anchor_gt, frame_stride = _infer_frame_idx_mapping(frame_records, gt_by_stem)

    has_clip_gt = filtered_gt is not None and not filtered_gt.empty
    clip_dominant = (
        select_dominant_behavior(filtered_gt["behavior"].tolist())
        if (has_clip_gt and "behavior" in filtered_gt.columns)
        else None
    )

    detections: list[TrackedDetection] = []
    for frame_record in frame_records:
        frame_gt = gt_by_stem.get(frame_record.frame_stem)
        has_frame_gt = frame_gt is not None and not frame_gt.empty
        frame_behaviors = (
            frame_gt["behavior"].tolist()
            if (has_frame_gt and "behavior" in frame_gt.columns)
            else []
        )
        gt_behavior = select_dominant_behavior(frame_behaviors, fallback=clip_dominant)
        match_iou = 1.0 if (has_frame_gt or has_clip_gt) else 0.0
        frame_idx = _resolve_frame_idx(
            frame_record,
            frame_gt,
            anchor_seq=anchor_seq,
            anchor_gt=anchor_gt,
            stride=frame_stride,
        )

        detections.append(
            TrackedDetection(
                frame_idx=frame_idx,
                frame_stem=frame_record.frame_stem,
                track_id=-1,
                x1_norm=0.0,
                y1_norm=0.0,
                x2_norm=1.0,
                y2_norm=1.0,
                conf=1.0,
                gt_track_id=-1,
                gt_behavior=gt_behavior,
                match_iou=match_iou,
                extraction_mode="frame_fallback",
            )
        )
    return detections


def track_clip(
    clip_id: str,
    frame_records: Sequence[FrameRecord],
    *,
    mode: str = "bytetrack",
    clip_gt_df: pd.DataFrame | None = None,
    model: Any = None,
    tracker_config: str = "bytetrack.yaml",
    conf: float = 0.25,
    iou_threshold: float = 0.50,
    imgsz: int = 640,
    device: str | None = None,
) -> list[TrackedDetection]:
    """Despacha o rastreamento de um clipe para ``bytetrack``, ``native`` ou ``frame_fallback``."""
    if mode not in VALID_EXTRACTION_MODES:
        raise ValueError(f"Modo de extração inválido: {mode!r}. Válidos: {VALID_EXTRACTION_MODES}.")

    if mode == "bytetrack":
        return track_clip_bytetrack(
            clip_id,
            frame_records,
            model=model,
            clip_gt_df=clip_gt_df,
            tracker_config=tracker_config,
            conf=conf,
            iou_threshold=iou_threshold,
            imgsz=imgsz,
            device=device,
        )
    if mode == "native":
        return track_clip_native(
            clip_id,
            frame_records,
            clip_gt_df=clip_gt_df,  # type: ignore[arg-type]
        )
    return track_clip_frame_fallback(
        clip_id,
        frame_records,
        clip_gt_df=clip_gt_df,
    )


def _color_for_track_id(track_id: int) -> tuple[int, int, int]:
    """Retorna cor RGB determinística associada a um ``track_id``."""
    if track_id < 0:
        return (200, 200, 200)
    return _TRACK_COLOR_PALETTE[int(track_id) % len(_TRACK_COLOR_PALETTE)]


def _resolve_frame_image_path(
    images_dir: Path,
    clip_id: str,
    frame_stem: str,
    split_name: str | None = None,
) -> Path:
    """Localiza a imagem ``<clip_id>__<frame_stem>.<ext>`` em ``images_dir``."""
    search_dirs = [images_dir]
    if split_name:
        split_subdir = images_dir / split_name
        if split_subdir.is_dir():
            search_dirs.append(split_subdir)

    for base_dir in search_dirs:
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            candidate = base_dir / f"{clip_id}__{frame_stem}{ext}"
            if candidate.is_file():
                return candidate

    raise FileNotFoundError(
        f"Imagem não encontrada para clip_id={clip_id!r}, frame_stem={frame_stem!r} "
        f"em {images_dir}."
    )


def _draw_frame_tracks(image: Image.Image, frame_rows: pd.DataFrame) -> Image.Image:
    """Desenha caixas delimitadoras e rótulos ``ID:<track_id>`` em cópia RGB do quadro."""
    annotated = image.convert("RGB")
    draw = ImageDraw.Draw(annotated)
    width, height = annotated.size

    for row in frame_rows.itertuples(index=False):
        track_id = int(row.track_id)
        color = _color_for_track_id(track_id)
        x1 = int(round(float(np.clip(float(row.x1_norm), 0.0, 1.0)) * width))
        y1 = int(round(float(np.clip(float(row.y1_norm), 0.0, 1.0)) * height))
        x2 = int(round(float(np.clip(float(row.x2_norm), 0.0, 1.0)) * width))
        y2 = int(round(float(np.clip(float(row.y2_norm), 0.0, 1.0)) * height))
        if x2 <= x1 or y2 <= y1:
            continue

        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        label = f"ID:{track_id}"
        text_y = max(0, y1 - 12)
        text_box = (x1, text_y, min(width, x1 + 6 * len(label) + 4), min(height, text_y + 12))
        draw.rectangle(text_box, fill=color)
        draw.text((x1 + 2, text_y + 1), label, fill=(255, 255, 255))

    return annotated


def _compose_contact_sheet(tiles: Sequence[Image.Image]) -> Image.Image:
    """Compõe lista de quadros anotados em grade determinística (2x2 para 4 quadros)."""
    if not tiles:
        raise ValueError("tiles não pode ser vazio ao compor contact sheet.")

    tile_w, tile_h = tiles[0].size
    num_tiles = len(tiles)
    cols = min(2, num_tiles) if num_tiles <= 4 else int(math.ceil(math.sqrt(num_tiles)))
    rows = int(math.ceil(num_tiles / cols))

    canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), color=(18, 18, 18))
    for idx, tile in enumerate(tiles):
        prepared = tile if tile.size == (tile_w, tile_h) else tile.resize((tile_w, tile_h))
        row_i, col_i = divmod(idx, cols)
        canvas.paste(prepared, (col_i * tile_w, row_i * tile_h))
    return canvas


def render_track_consistency_samples(
    tracks_df: pd.DataFrame,
    images_dir: Path | str,
    output_dir: Path | str,
    *,
    clip_ids: Sequence[str] | None = None,
    max_clips: int = 4,
    frames_per_clip: int = 4,
    allowed_splits: tuple[str, ...] = ("val",),
) -> list[Path]:
    """Gera contact sheets JPEG de validação para inspeção visual de consistência (ADR-0011)."""
    if not allowed_splits:
        raise ValueError("allowed_splits não pode ser vazio.")
    allowed_set = {str(s) for s in allowed_splits}
    if "test" in allowed_set:
        raise ValueError(
            "Violação RNF02: split='test' não pode ser incluído em allowed_splits para "
            "renderização de amostras de consistência."
        )
    if max_clips < 1:
        raise ValueError(f"max_clips deve ser >= 1, recebido {max_clips!r}.")
    if frames_per_clip < 1:
        raise ValueError(f"frames_per_clip deve ser >= 1, recebido {frames_per_clip!r}.")

    missing_cols = [col for col in _RENDER_REQUIRED_COLUMNS if col not in tracks_df.columns]
    if missing_cols:
        raise ValueError(f"tracks_df sem colunas obrigatórias para renderização: {missing_cols}.")

    _validate_allowed_splits(tracks_df, "tracks_df", allowed_set)
    if tracks_df.empty:
        return []

    img_root = Path(images_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    available_clips = set(tracks_df["clip_id"].astype(str).unique())
    if clip_ids is not None:
        selected_clips = [str(cid) for cid in clip_ids if str(cid) in available_clips][:max_clips]
    else:
        selected_clips = sorted(available_clips)[:max_clips]

    generated_paths: list[Path] = []
    for clip_id in selected_clips:
        clip_df = tracks_df.loc[tracks_df["clip_id"].astype(str) == clip_id]
        unique_frames = (
            clip_df[["frame_idx", "frame_stem"]]
            .drop_duplicates()
            .sort_values(by=["frame_idx", "frame_stem"], ascending=[True, True], kind="mergesort")
            .reset_index(drop=True)
        )
        if unique_frames.empty:
            continue

        num_pick = min(frames_per_clip, len(unique_frames))
        raw_indices = np.linspace(0, len(unique_frames) - 1, num=num_pick, dtype=int).tolist()
        picked_indices = list(dict.fromkeys(raw_indices))

        split_name = (
            str(clip_df["split"].iloc[0])
            if "split" in clip_df.columns and not clip_df.empty
            else None
        )

        tiles: list[Image.Image] = []
        for pos in picked_indices:
            frame_stem = str(unique_frames.loc[pos, "frame_stem"])
            img_path = _resolve_frame_image_path(img_root, clip_id, frame_stem, split_name)
            frame_rows = clip_df.loc[clip_df["frame_stem"].astype(str) == frame_stem]
            with Image.open(img_path) as img:
                tiles.append(_draw_frame_tracks(img, frame_rows))

        sheet = _compose_contact_sheet(tiles)
        out_path = out_root / f"{clip_id}_tracking_sample.jpg"
        sheet.save(out_path, format="JPEG", quality=90)
        generated_paths.append(out_path)

    return generated_paths
