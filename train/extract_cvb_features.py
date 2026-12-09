"""Extração única congelada de features visuais do CVB em `.npy`/`.parquet` e validador.

Orquestra a passada única sobre ``train``, ``val`` e ``test`` consumindo
``models/cattle_tracker.py``, ``data/splits.py``, ``train/seed.py`` e, opcionalmente,
``train/tracking.py`` (exclusivamente para métricas de consistência de ``val``).

Regras de rigor experimental (RNF02, ADR-0010, ADR-0011):
- Splits sempre carregados dos CSVs congelados via ``load_cvb_split()``;
- Auditoria quantitativa (``val_track_consistency.json``) e amostras visuais
  (*contact sheets*) geradas exclusivamente sobre ``val``;
- Passagem estritamente cega sobre ``test`` (zero métricas de avaliação e zero amostras).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from data.splits import DEFAULT_SPLITS_DIR, load_cvb_split
from models.cattle_tracker import (
    DEFAULT_CROP_PADDING,
    DEFAULT_FEATURE_BACKBONE,
    DEFAULT_IMAGE_SIZE,
    TRACKS_PARQUET_COLUMNS,
    VALID_EXTRACTION_MODES,
    CattleFeatureExtractor,
    TrackedDetection,
    evaluate_track_consistency,
    group_frames_by_clip,
    render_track_consistency_samples,
    track_clip,
)
from train.seed import set_seed
from train.tracking import EXPERIMENT_MODULO_B, _get_mlflow, start_experiment_run

SCHEMA_VERSION: str = "1.0"
MANIFEST_FILENAME: str = "extraction_manifest.json"
VAL_CONSISTENCY_FILENAME: str = "val_track_consistency.json"
EXPECTED_SPLITS: tuple[str, ...] = ("train", "val", "test")

_SPLIT_PAIRS: tuple[tuple[str, str], ...] = (
    ("train", "val"),
    ("train", "test"),
    ("val", "test"),
)


def _normalize_mode(mode: str) -> str:
    """Normaliza alias de CLI ``frame-fallback`` para ``frame_fallback`` e valida o modo."""
    normalized = "frame_fallback" if mode == "frame-fallback" else str(mode)
    if normalized not in VALID_EXTRACTION_MODES:
        raise ValueError(
            f"Modo de extração inválido: {mode!r}. Valores aceitos: {VALID_EXTRACTION_MODES}."
        )
    return normalized


def _compute_sha256(path: Path) -> str:
    """Calcula o hash SHA-256 hexadecimal de um arquivo em blocos."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_yolo_detector(weights_path: Path) -> Any:
    """Importa ``ultralytics.YOLO`` sob demanda e carrega os pesos do detector."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Pesos do detector YOLO não encontrados: {weights_path}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "O pacote 'ultralytics' é necessário para executar a extração no modo 'bytetrack' "
            "sem detector_model injetado. Instale-o no ambiente de treino "
            "(ex.: pip install ultralytics)."
        ) from exc
    return YOLO(str(weights_path))


def _build_tracks_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Monta DataFrame com exatamente as 19 colunas ``TRACKS_PARQUET_COLUMNS`` e dtypes fixos."""
    if not rows:
        data: dict[str, pd.Series] = {
            "clip_id": pd.Series([], dtype="string"),
            "split": pd.Series([], dtype="string"),
            "frame_idx": pd.Series([], dtype=np.int32),
            "frame_stem": pd.Series([], dtype="string"),
            "track_id": pd.Series([], dtype=np.int32),
            "x1_norm": pd.Series([], dtype=np.float32),
            "y1_norm": pd.Series([], dtype=np.float32),
            "x2_norm": pd.Series([], dtype=np.float32),
            "y2_norm": pd.Series([], dtype=np.float32),
            "cx": pd.Series([], dtype=np.float32),
            "cy": pd.Series([], dtype=np.float32),
            "w": pd.Series([], dtype=np.float32),
            "h": pd.Series([], dtype=np.float32),
            "conf": pd.Series([], dtype=np.float32),
            "feature_row_idx": pd.Series([], dtype=np.int64),
            "gt_track_id": pd.Series([], dtype=np.int32),
            "gt_behavior": pd.Series([], dtype="string"),
            "match_iou": pd.Series([], dtype=np.float32),
            "extraction_mode": pd.Series([], dtype="string"),
        }
        return pd.DataFrame(data, columns=list(TRACKS_PARQUET_COLUMNS))

    df = pd.DataFrame(rows, columns=list(TRACKS_PARQUET_COLUMNS))
    for col in ("clip_id", "split", "frame_stem", "extraction_mode"):
        df[col] = df[col].astype("string")
    df["gt_behavior"] = pd.Series(df["gt_behavior"], dtype="string")

    for col in ("frame_idx", "track_id", "gt_track_id"):
        df[col] = df[col].astype(np.int32)
    df["feature_row_idx"] = df["feature_row_idx"].astype(np.int64)

    for col in (
        "x1_norm",
        "y1_norm",
        "x2_norm",
        "y2_norm",
        "cx",
        "cy",
        "w",
        "h",
        "conf",
        "match_iou",
    ):
        df[col] = df[col].astype(np.float32)

    return df


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Grava dicionário JSON determinístico (UTF-8, LF, indentado)."""
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(serialized)


def _load_and_validate_split_frames(
    dataset_path: Path,
    splits_dir: Path | str,
) -> dict[str, dict[str, list[Any]]]:
    """Carrega splits congelados e valida que os clipes em ``images/<split>/`` não vazam."""
    expected_clips: dict[str, set[str]] = {}
    for split_name in EXPECTED_SPLITS:
        split_df = load_cvb_split(split_name, splits_dir=splits_dir)
        expected_clips[split_name] = set(split_df["clip_id"].astype(str))

    for left, right in _SPLIT_PAIRS:
        overlap = sorted(expected_clips[left] & expected_clips[right])
        if overlap:
            raise ValueError(
                f"Vazamento detectado nos CSVs de split congelados entre '{left}' e '{right}': "
                f"{overlap}"
            )

    grouped_by_split: dict[str, dict[str, list[Any]]] = {}
    observed_clips: dict[str, set[str]] = {}
    for split_name in EXPECTED_SPLITS:
        split_img_dir = dataset_path / "images" / split_name
        if not split_img_dir.is_dir():
            raise FileNotFoundError(
                f"Diretório de imagens do split '{split_name}' não encontrado: {split_img_dir}"
            )
        grouped = group_frames_by_clip(split_img_dir)
        clips_found = set(grouped.keys())
        unexpected = sorted(clips_found - expected_clips[split_name])
        if unexpected:
            raise ValueError(
                f"Clipes em images/{split_name}/ não pertencem ao split congelado "
                f"cvb_{split_name}.csv (possível vazamento): {unexpected}"
            )
        grouped_by_split[split_name] = grouped
        observed_clips[split_name] = clips_found

    for left, right in _SPLIT_PAIRS:
        overlap = sorted(observed_clips[left] & observed_clips[right])
        if overlap:
            raise ValueError(
                f"Vazamento de clip_id entre images/{left}/ e images/{right}/: {overlap}"
            )

    return grouped_by_split


def _extract_split(
    split_name: str,
    grouped_clips: dict[str, list[Any]],
    *,
    mode: str,
    split_gt_df: pd.DataFrame | None,
    detector_model: Any,
    extractor: CattleFeatureExtractor,
    tracker_name: str,
    conf: float,
    iou_threshold: float,
    imgsz: int,
    device: str | None,
) -> tuple[np.ndarray, pd.DataFrame, int]:
    """Executa rastreamento e extração visual para um único split."""
    rows: list[dict[str, Any]] = []
    feature_chunks: list[np.ndarray] = []
    total_frames = 0

    for clip_id, frame_records in grouped_clips.items():
        total_frames += len(frame_records)
        if split_gt_df is not None and "clip_id" in split_gt_df.columns:
            clip_gt_df: pd.DataFrame | None = split_gt_df.loc[
                split_gt_df["clip_id"].astype(str) == clip_id
            ]
        else:
            clip_gt_df = split_gt_df

        detections = track_clip(
            clip_id,
            frame_records,
            mode=mode,
            clip_gt_df=clip_gt_df,
            model=detector_model,
            tracker_config=tracker_name,
            conf=conf,
            iou_threshold=iou_threshold,
            imgsz=imgsz,
            device=device,
        )

        dets_by_stem: dict[str, list[TrackedDetection]] = defaultdict(list)
        for det in detections:
            dets_by_stem[det.frame_stem].append(det)

        for frame_record in frame_records:
            frame_dets = dets_by_stem.get(frame_record.frame_stem)
            if not frame_dets:
                continue

            with Image.open(frame_record.image_path) as img:
                if mode == "frame_fallback":
                    frame_feats = extractor.extract_full_frame(img)
                else:
                    boxes = [(d.x1_norm, d.y1_norm, d.x2_norm, d.y2_norm) for d in frame_dets]
                    frame_feats = extractor.extract_crops(img, boxes)

            if frame_feats.shape[0] != len(frame_dets):
                raise RuntimeError(
                    "Divergência interna de embeddings no quadro "
                    f"{clip_id}/{frame_record.frame_stem}: "
                    f"esperado {len(frame_dets)}, obtido {frame_feats.shape[0]}."
                )
            feature_chunks.append(frame_feats)

            for det in frame_dets:
                x1 = float(det.x1_norm)
                y1 = float(det.y1_norm)
                x2 = float(det.x2_norm)
                y2 = float(det.y2_norm)
                rows.append(
                    {
                        "clip_id": clip_id,
                        "split": split_name,
                        "frame_idx": int(det.frame_idx),
                        "frame_stem": det.frame_stem,
                        "track_id": int(det.track_id),
                        "x1_norm": x1,
                        "y1_norm": y1,
                        "x2_norm": x2,
                        "y2_norm": y2,
                        "cx": (x1 + x2) / 2.0,
                        "cy": (y1 + y2) / 2.0,
                        "w": x2 - x1,
                        "h": y2 - y1,
                        "conf": float(det.conf),
                        "feature_row_idx": len(rows),
                        "gt_track_id": int(det.gt_track_id),
                        "gt_behavior": det.gt_behavior,
                        "match_iou": float(det.match_iou),
                        "extraction_mode": mode,
                    }
                )

    if feature_chunks:
        features = np.concatenate(feature_chunks, axis=0).astype(np.float16, copy=False)
    else:
        features = np.empty((0, extractor.feature_dim), dtype=np.float16)

    tracks_df = _build_tracks_dataframe(rows)
    return features, tracks_df, total_frames


def _log_val_consistency_to_mlflow(
    val_consistency: dict[str, Any],
    *,
    mode: str,
    seed: int,
    backbone: str,
    feature_dim: int,
    tracker_name: str | None,
    conf: float,
    iou_threshold: float,
) -> None:
    """Registra exclusivamente as métricas de consistência de ``val`` no MLflow (RNF02)."""
    params: dict[str, Any] = {
        "extraction_mode": mode,
        "contingency_applied": mode == "frame_fallback",
        "feature_backbone": backbone,
        "feature_dim": feature_dim,
        "tracker_name": tracker_name or "none",
        "conf": conf,
        "iou_threshold": iou_threshold,
    }
    with start_experiment_run(
        EXPERIMENT_MODULO_B,
        run_name=f"extract_cvb_{mode}_seed{seed}",
        seed=seed,
        split="val",
        params=params,
        tags={"stage": "feature_extraction", "extraction_mode": mode},
    ):
        mlflow = _get_mlflow()
        metrics = {
            f"val_{key}": float(val)
            for key, val in val_consistency.items()
            if val is not None and isinstance(val, (int, float)) and not isinstance(val, bool)
        }
        if metrics:
            mlflow.log_metrics(metrics)


def extract_cvb_features(
    dataset_dir: Path | str,
    output_dir: Path | str,
    *,
    gt_index_path: Path | str | None = None,
    mode: str = "bytetrack",
    detector_weights: Path | str | None = None,
    detector_model: Any | None = None,
    tracker_name: str = "bytetrack.yaml",
    conf: float = 0.25,
    iou_threshold: float = 0.50,
    imgsz: int = 640,
    feature_backbone: str = DEFAULT_FEATURE_BACKBONE,
    pretrained: bool = True,
    crop_padding: float = DEFAULT_CROP_PADDING,
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = 256,
    feature_extractor: CattleFeatureExtractor | None = None,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    seed: int = 42,
    device: str | None = None,
    samples_dir: Path | str | None = None,
    render_samples: bool = True,
    max_sample_clips: int = 4,
    frames_per_clip: int = 4,
    log_mlflow: bool = False,
) -> dict[str, Any]:
    """Executa passada única congelada sobre ``train``, ``val`` e ``test`` (ADR-0010/ADR-0011)."""
    t0 = time.perf_counter()
    normalized_mode = _normalize_mode(mode)

    if normalized_mode == "native" and gt_index_path is None:
        raise ValueError("gt_index_path é obrigatório no modo 'native'.")

    active_detector = detector_model
    weights_path = Path(detector_weights) if detector_weights is not None else None
    if normalized_mode == "bytetrack" and active_detector is None:
        if weights_path is None:
            raise ValueError(
                "detector_weights é obrigatório no modo 'bytetrack' quando detector_model não é "
                "injetado."
            )
        active_detector = _load_yolo_detector(weights_path)

    set_seed(seed)

    dataset_path = Path(dataset_dir)
    out_path = Path(output_dir)
    grouped_by_split = _load_and_validate_split_frames(dataset_path, splits_dir=splits_dir)

    gt_index_df: pd.DataFrame | None = None
    if gt_index_path is not None:
        gt_path = Path(gt_index_path)
        if not gt_path.is_file():
            raise FileNotFoundError(f"Índice GT não encontrado: {gt_path}")
        gt_index_df = pd.read_parquet(gt_path)

    extractor = (
        feature_extractor
        if feature_extractor is not None
        else CattleFeatureExtractor(
            model_name=feature_backbone,
            pretrained=pretrained,
            device=device,
            crop_padding=crop_padding,
            image_size=image_size,
            batch_size=batch_size,
        )
    )

    out_path.mkdir(parents=True, exist_ok=True)

    splits_manifest: dict[str, dict[str, Any]] = {}
    val_tracks_df: pd.DataFrame | None = None
    val_gt_df: pd.DataFrame | None = None

    for split_name in EXPECTED_SPLITS:
        if gt_index_df is not None and "split" in gt_index_df.columns:
            split_gt_df: pd.DataFrame | None = gt_index_df.loc[
                gt_index_df["split"].astype(str) == split_name
            ]
        else:
            split_gt_df = gt_index_df

        features, tracks_df, total_frames = _extract_split(
            split_name,
            grouped_by_split[split_name],
            mode=normalized_mode,
            split_gt_df=split_gt_df,
            detector_model=active_detector,
            extractor=extractor,
            tracker_name=tracker_name,
            conf=conf,
            iou_threshold=iou_threshold,
            imgsz=imgsz,
            device=device,
        )

        features_path = out_path / f"{split_name}_features.npy"
        tracks_path = out_path / f"{split_name}_tracks.parquet"
        np.save(features_path, features)
        tracks_df.to_parquet(tracks_path, engine="pyarrow", index=False)

        splits_manifest[split_name] = {
            "clips": int(len(grouped_by_split[split_name])),
            "frames": int(total_frames),
            "rows": int(len(tracks_df)),
            "features_file": features_path.name,
            "features_shape": [int(features.shape[0]), int(features.shape[1])],
            "features_sha256": _compute_sha256(features_path),
            "tracks_file": tracks_path.name,
            "tracks_sha256": _compute_sha256(tracks_path),
        }

        if split_name == "val":
            val_tracks_df = tracks_df
            val_gt_df = split_gt_df

    # Auditoria exclusivamente em val; test permanece estritamente cego (RNF02, ADR-0011).
    assert val_tracks_df is not None
    val_consistency = evaluate_track_consistency(
        val_tracks_df,
        val_gt_df,
        allowed_splits=("val",),
    )
    _write_json(out_path / VAL_CONSISTENCY_FILENAME, val_consistency)

    val_sample_files: list[str] = []
    if render_samples and len(val_tracks_df) > 0:
        resolved_samples_dir = (
            Path(samples_dir) if samples_dir is not None else out_path / "val_tracking_samples"
        )
        sample_paths = render_track_consistency_samples(
            val_tracks_df,
            dataset_path / "images" / "val",
            resolved_samples_dir,
            max_clips=max_sample_clips,
            frames_per_clip=frames_per_clip,
            allowed_splits=("val",),
        )
        for path in sample_paths:
            if path.is_relative_to(out_path):
                val_sample_files.append(path.relative_to(out_path).as_posix())
            else:
                val_sample_files.append(str(path))

    resolved_tracker = tracker_name if normalized_mode == "bytetrack" else None
    if log_mlflow:
        _log_val_consistency_to_mlflow(
            val_consistency,
            mode=normalized_mode,
            seed=seed,
            backbone=extractor.model_name,
            feature_dim=int(extractor.feature_dim),
            tracker_name=resolved_tracker,
            conf=float(conf),
            iou_threshold=float(iou_threshold),
        )

    detector_sha256 = (
        _compute_sha256(weights_path)
        if (weights_path is not None and weights_path.is_file())
        else None
    )

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "extraction_mode": normalized_mode,
        "contingency_applied": normalized_mode == "frame_fallback",
        "detector_weights": str(weights_path) if weights_path is not None else None,
        "detector_sha256": detector_sha256,
        "tracker_name": resolved_tracker,
        "feature_backbone": extractor.model_name,
        "feature_dim": int(extractor.feature_dim),
        "feature_dtype": "float16",
        "crop_padding": float(extractor.crop_padding),
        "image_size": int(extractor.image_size),
        "iou_threshold": float(iou_threshold),
        "conf": float(conf),
        "seed": int(seed),
        "splits": splits_manifest,
        "split_overlap_clips": 0,
        "val_consistency_file": VAL_CONSISTENCY_FILENAME,
        "val_sample_files": val_sample_files,
        "elapsed_seconds": round(float(time.perf_counter() - t0), 4),
    }
    _write_json(out_path / MANIFEST_FILENAME, manifest)
    return manifest


def validate_extracted_features(
    output_dir: Path | str,
    *,
    splits_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Valida todos os artefatos, hashes, shapes, caixas e ausência de vazamento entre splits."""
    out_path = Path(output_dir)
    manifest_path = out_path / MANIFEST_FILENAME

    required_files = [manifest_path]
    for split_name in EXPECTED_SPLITS:
        required_files.append(out_path / f"{split_name}_features.npy")
        required_files.append(out_path / f"{split_name}_tracks.parquet")

    for required in required_files:
        if not required.is_file():
            raise FileNotFoundError(f"Artefato obrigatório ausente: {required}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Manifesto JSON inválido em {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError(f"Manifesto deve ser um objeto JSON: {manifest_path}")

    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"schema_version inválido no manifesto: obtido {manifest.get('schema_version')!r}, "
            f"esperado {SCHEMA_VERSION!r}."
        )

    extraction_mode = manifest.get("extraction_mode")
    if extraction_mode not in VALID_EXTRACTION_MODES:
        raise ValueError(
            f"extraction_mode inválido no manifesto: {extraction_mode!r}. "
            f"Esperado um de {VALID_EXTRACTION_MODES}."
        )

    expected_contingency = extraction_mode == "frame_fallback"
    if manifest.get("contingency_applied") is not expected_contingency:
        raise ValueError(
            f"contingency_applied inconsistente no manifesto: obtido "
            f"{manifest.get('contingency_applied')!r}, esperado {expected_contingency!r} "
            f"para extraction_mode={extraction_mode!r}."
        )

    if manifest.get("split_overlap_clips") != 0:
        raise ValueError(
            f"split_overlap_clips deve ser 0 no manifesto, obtido "
            f"{manifest.get('split_overlap_clips')!r}."
        )

    feature_dim = manifest.get("feature_dim")
    if isinstance(feature_dim, bool) or not isinstance(feature_dim, int) or feature_dim <= 0:
        raise ValueError(f"feature_dim inválido no manifesto: {feature_dim!r}.")

    if manifest.get("feature_dtype") != "float16":
        raise ValueError(
            f"feature_dtype inválido no manifesto: obtido {manifest.get('feature_dtype')!r}, "
            "esperado 'float16'."
        )

    splits_meta = manifest.get("splits")
    if not isinstance(splits_meta, dict):
        raise ValueError("Campo 'splits' ausente ou inválido no manifesto.")
    missing_split_keys = [s for s in EXPECTED_SPLITS if s not in splits_meta]
    if missing_split_keys:
        raise ValueError(f"Splits ausentes no manifesto: {missing_split_keys}.")

    clips_by_split: dict[str, set[str]] = {}
    splits_summary: dict[str, dict[str, Any]] = {}

    for split_name in EXPECTED_SPLITS:
        split_meta = splits_meta[split_name]
        if not isinstance(split_meta, dict):
            raise ValueError(f"Bloco de metadados inválido para split '{split_name}' no manifesto.")

        features_path = out_path / f"{split_name}_features.npy"
        tracks_path = out_path / f"{split_name}_tracks.parquet"

        actual_feat_sha = _compute_sha256(features_path)
        if actual_feat_sha != split_meta.get("features_sha256"):
            raise ValueError(
                f"SHA-256 divergente para {features_path.name}: disco={actual_feat_sha}, "
                f"manifesto={split_meta.get('features_sha256')!r}."
            )

        actual_tracks_sha = _compute_sha256(tracks_path)
        if actual_tracks_sha != split_meta.get("tracks_sha256"):
            raise ValueError(
                f"SHA-256 divergente para {tracks_path.name}: disco={actual_tracks_sha}, "
                f"manifesto={split_meta.get('tracks_sha256')!r}."
            )

        features = np.load(features_path, allow_pickle=False)
        tracks = pd.read_parquet(tracks_path)

        if features.ndim != 2:
            raise ValueError(
                f"{features_path.name} deve ser 2D (N, D), recebido shape={features.shape}."
            )
        if features.dtype != np.float16:
            raise ValueError(
                f"{features_path.name} deve ter dtype float16, recebido {features.dtype}."
            )
        expected_shape = (len(tracks), feature_dim)
        if features.shape != expected_shape:
            raise ValueError(
                f"Divergência de shape em {features_path.name}: obtido {features.shape}, "
                f"esperado {expected_shape} (len(tracks)={len(tracks)}, feature_dim={feature_dim})."
            )
        if split_meta.get("features_shape") != [int(features.shape[0]), int(features.shape[1])]:
            raise ValueError(
                f"features_shape divergente no manifesto para '{split_name}': "
                f"manifesto={split_meta.get('features_shape')!r}, disco={list(features.shape)}."
            )
        if split_meta.get("rows") != len(tracks):
            raise ValueError(
                f"Contagem 'rows' divergente no manifesto para '{split_name}': "
                f"manifesto={split_meta.get('rows')!r}, disco={len(tracks)}."
            )

        if not bool(np.isfinite(features).all()):
            raise ValueError(
                f"{features_path.name} contém valores não finitos (NaN ou Inf) nos embeddings."
            )

        if tuple(tracks.columns) != TRACKS_PARQUET_COLUMNS:
            raise ValueError(
                f"Colunas inválidas em {tracks_path.name}: obtido {tuple(tracks.columns)}, "
                f"esperado {TRACKS_PARQUET_COLUMNS}."
            )

        expected_row_idx = np.arange(len(tracks), dtype=np.int64)
        actual_row_idx = tracks["feature_row_idx"].to_numpy(dtype=np.int64)
        if not np.array_equal(actual_row_idx, expected_row_idx):
            raise ValueError(
                f"Coluna 'feature_row_idx' em {tracks_path.name} deve ser exatamente "
                f"0..{len(tracks) - 1}."
            )

        if len(tracks) > 0:
            if tracks["split"].isna().any():
                raise ValueError(f"Coluna 'split' em {tracks_path.name} contém valores nulos.")
            observed_splits = set(tracks["split"].astype(str).unique())
            if observed_splits != {split_name}:
                raise ValueError(
                    f"Coluna 'split' em {tracks_path.name} contém valores inválidos: "
                    f"obtido {sorted(observed_splits)}, esperado ['{split_name}']."
                )

            x1 = tracks["x1_norm"].to_numpy(dtype=np.float64)
            y1 = tracks["y1_norm"].to_numpy(dtype=np.float64)
            x2 = tracks["x2_norm"].to_numpy(dtype=np.float64)
            y2 = tracks["y2_norm"].to_numpy(dtype=np.float64)
            for col_name, arr in (
                ("x1_norm", x1),
                ("y1_norm", y1),
                ("x2_norm", x2),
                ("y2_norm", y2),
            ):
                if not bool(np.isfinite(arr).all()):
                    raise ValueError(
                        f"Coordenada de caixa '{col_name}' não finita em {tracks_path.name}."
                    )
                if bool(((arr < 0.0) | (arr > 1.0)).any()):
                    raise ValueError(
                        f"Coordenada de caixa '{col_name}' fora de [0.0, 1.0] em "
                        f"{tracks_path.name}."
                    )
            if bool((x2 <= x1).any()) or bool((y2 <= y1).any()):
                raise ValueError(
                    f"Caixa degenerada (x2_norm <= x1_norm ou y2_norm <= y1_norm) em "
                    f"{tracks_path.name}."
                )

            observed_modes = set(tracks["extraction_mode"].astype(str).unique())
            if observed_modes != {extraction_mode}:
                raise ValueError(
                    f"Coluna 'extraction_mode' divergente em {tracks_path.name}: "
                    f"obtido {sorted(observed_modes)}, esperado ['{extraction_mode}']."
                )
            if extraction_mode == "frame_fallback":
                if not bool((tracks["track_id"].to_numpy(dtype=np.int64) == -1).all()):
                    raise ValueError(
                        f"Modo 'frame_fallback' exige track_id == -1 em todas as linhas de "
                        f"{tracks_path.name}."
                    )

            clips_by_split[split_name] = set(tracks["clip_id"].astype(str).unique())
        else:
            clips_by_split[split_name] = set()

        splits_summary[split_name] = {
            "clips": int(len(clips_by_split[split_name])),
            "rows": int(len(tracks)),
            "features_shape": [int(features.shape[0]), int(features.shape[1])],
        }

    for left, right in _SPLIT_PAIRS:
        overlap = sorted(clips_by_split[left] & clips_by_split[right])
        if overlap:
            raise ValueError(
                f"Vazamento de clip_id detectado entre '{left}' e '{right}' (interseção não nula): "
                f"{overlap}"
            )

    if splits_dir is not None:
        for split_name in EXPECTED_SPLITS:
            expected_clips = set(
                load_cvb_split(split_name, splits_dir=splits_dir)["clip_id"].astype(str)
            )
            unexpected = sorted(clips_by_split[split_name] - expected_clips)
            if unexpected:
                raise ValueError(
                    f"Clipes em {split_name}_tracks.parquet não pertencem ao split congelado "
                    f"cvb_{split_name}.csv: {unexpected}"
                )

    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "extraction_mode": extraction_mode,
        "contingency_applied": bool(manifest["contingency_applied"]),
        "feature_dim": feature_dim,
        "split_overlap_clips": 0,
        "splits": splits_summary,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    """Constrói parser CLI para ``python -m train.extract_cvb_features``."""
    parser = argparse.ArgumentParser(
        description=(
            "Extrai features visuais congeladas (.npy/.parquet) do CVB em passada única "
            "sobre train/val/test ou valida artefatos já gerados."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Diretório do derivado YOLO com images/{train,val,test}/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Diretório de saída dos artefatos .npy, .parquet e extraction_manifest.json.",
    )
    parser.add_argument(
        "--gt-index",
        type=Path,
        default=None,
        help="Caminho para cvb_gt_5fps.parquet (obrigatório em --mode native).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["bytetrack", "native", "frame-fallback", "frame_fallback"],
        default="bytetrack",
        help="Modo de extração (padrão: bytetrack).",
    )
    parser.add_argument(
        "--detector-weights",
        type=Path,
        default=None,
        help="Caminho dos pesos .pt do detector YOLO (obrigatório em --mode bytetrack).",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="bytetrack.yaml",
        help="Configuração do rastreador Ultralytics (padrão: bytetrack.yaml).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Limiar de confiança das detecções YOLO (padrão: 0.25).",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.50,
        help="Limiar de IoU para associação 1-para-1 com GT (padrão: 0.50).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Resolução de entrada do detector YOLO (padrão: 640).",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=DEFAULT_FEATURE_BACKBONE,
        help=f"Backbone timm congelado (padrão: {DEFAULT_FEATURE_BACKBONE}).",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Desativa pesos pré-treinados do backbone timm (útil em testes offline).",
    )
    parser.add_argument(
        "--crop-padding",
        type=float,
        default=DEFAULT_CROP_PADDING,
        help=f"Padding relativo dos recortes (padrão: {DEFAULT_CROP_PADDING}).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help=f"Tamanho de entrada do extrator visual (padrão: {DEFAULT_IMAGE_SIZE}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Tamanho de lote na extração de embeddings (padrão: 256).",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help=f"Diretório dos splits congelados do CVB (padrão: {DEFAULT_SPLITS_DIR}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed determinística (padrão: 42).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Dispositivo de execução (ex.: 'cpu', 'cuda', '0').",
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=None,
        help="Diretório de saída dos contact sheets de validação.",
    )
    parser.add_argument(
        "--no-samples",
        action="store_true",
        help="Desativa geração dos contact sheets de validação.",
    )
    parser.add_argument(
        "--max-sample-clips",
        type=int,
        default=4,
        help="Número máximo de clipes de validação nos contact sheets (padrão: 4).",
    )
    parser.add_argument(
        "--frames-per-clip",
        type=int,
        default=4,
        help="Quadros por clipe nos contact sheets de validação (padrão: 4).",
    )
    parser.add_argument(
        "--log-mlflow",
        action="store_true",
        help="Registra métricas de consistência de val no MLflow (EXPERIMENT_MODULO_B).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Valida artefatos já extraídos em --output-dir sem reexecutar a extração.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada CLI (`python -m train.extract_cvb_features`)."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.validate_only:
        summary = validate_extracted_features(args.output_dir, splits_dir=args.splits_dir)
        print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    if args.dataset_dir is None:
        parser.error("--dataset-dir é obrigatório quando --validate-only não é informado.")

    manifest = extract_cvb_features(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        gt_index_path=args.gt_index,
        mode=args.mode,
        detector_weights=args.detector_weights,
        tracker_name=args.tracker,
        conf=args.conf,
        iou_threshold=args.iou_threshold,
        imgsz=args.imgsz,
        feature_backbone=args.backbone,
        pretrained=not args.no_pretrained,
        crop_padding=args.crop_padding,
        image_size=args.image_size,
        batch_size=args.batch_size,
        splits_dir=args.splits_dir,
        seed=args.seed,
        device=args.device,
        samples_dir=args.samples_dir,
        render_samples=not args.no_samples,
        max_sample_clips=args.max_sample_clips,
        frames_per_clip=args.frames_per_clip,
        log_mlflow=args.log_mlflow,
    )
    validate_extracted_features(args.output_dir, splits_dir=args.splits_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
