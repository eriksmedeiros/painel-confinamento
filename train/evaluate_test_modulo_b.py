"""Avaliador final somente-teste para o Módulo B (YOLO + classificadores temporais, RNF02)."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from app.simulated_day import DEFAULT_MODULE_B_FILENAME, SCHEMA_VERSION
from data.cvb_temporal_dataset import (
    CANONICAL_BEHAVIORS,
    KINEMATICS_COLUMNS,
    CVBTemporalWindowDataset,
    KinematicsStats,
    SplitFeatureArtifacts,
    TemporalWindow,
    build_temporal_windows,
    load_split_feature_artifacts,
)
from data.splits import DEFAULT_SPLITS_DIR, load_cvb_split
from models.behavior_temporal import (
    VALID_TEMPORAL_ARCHS,
    load_temporal_checkpoint,
    predict_temporal_batch,
)
from train.seed import set_seed
from train.tracking import (
    EXPERIMENT_MODULO_B,
    _get_mlflow,
    get_git_commit,
    resolve_tracking_uri,
    start_experiment_run,
)
from train.train_behavior_temporal import (
    _export_val_predictions_parquet,
    compute_behavior_metrics,
)
from train.train_yolo_cvb import (
    _compute_sha256,
    _disable_ultralytics_mlflow_callback,
    _extract_yolo_metrics,
    _load_yolo_class,
)

ALLOWED_SPLIT: str = "test"
DEFAULT_OUTPUT_DIR: Path = Path("outputs/modulo_b/test_eval")
DEFAULT_SEED: int = 42
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_NUM_WORKERS: int = 0
DEFAULT_DEVICE: str = "auto"
DEFAULT_YOLO_IMGSZ: int = 640
DEFAULT_YOLO_BATCH: int = 16
DEFAULT_VALIDATION_WINNER: str = "lstm"
MANIFEST_FILENAME: str = "test_eval_manifest.json"
COMPARISON_JSON_FILENAME: str = "test_comparison_modulo_b.json"
COMPARISON_MD_FILENAME: str = "test_comparison_modulo_b.md"
BUNDLE_MANIFEST_FILENAME: str = "bundle_manifest.json"


def validate_test_split(split: str) -> str:
    """Garante execução exclusiva sobre o split congelado ``test`` (RNF02)."""
    if not isinstance(split, str) or split != ALLOWED_SPLIT:
        raise ValueError(
            f"Split inválido para o avaliador final do Módulo B (RNF02): {split!r}. "
            f"Apenas '{ALLOWED_SPLIT}' é permitido."
        )
    return split


def compute_file_sha256(path: Path | str) -> str:
    """Calcula o digest SHA-256 hexadecimal de um arquivo."""
    return _compute_sha256(Path(path))


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        cleaned = device.strip()
        if not cleaned or cleaned.lower() == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            return torch.device(cleaned)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(f"Dispositivo PyTorch inválido: {device!r}.") from exc
    raise ValueError(f"Dispositivo PyTorch inválido: {device!r}.")


def _resolve_yolo_device(resolved_device: torch.device) -> str:
    if resolved_device.type == "cpu":
        return "cpu"
    if resolved_device.index is not None:
        return f"cuda:{resolved_device.index}"
    return "0"


def _validate_positive_int(value: Any, *, field_name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
        raise ValueError(f"{field_name} deve ser inteiro >= {minimum}; recebido {value!r}.")
    return int(value)


def _validate_eval_params(
    *,
    validation_winner: str,
    batch_size: int,
    num_workers: int,
    yolo_imgsz: int,
    yolo_batch: int,
    ckpt_paths: Mapping[str, Path],
    yolo_weights: Path | str | None,
    yolo_data_yaml: Path | str | None,
    features_dir: Path | str | None,
    panel_bundle_dir: Path | str | None,
) -> None:
    if validation_winner not in VALID_TEMPORAL_ARCHS:
        raise ValueError(
            f"validation_winner inválido: {validation_winner!r}. "
            f"Valores aceitos: {', '.join(VALID_TEMPORAL_ARCHS)}."
        )
    _validate_positive_int(batch_size, field_name="batch_size", minimum=1)
    _validate_positive_int(num_workers, field_name="num_workers", minimum=0)
    _validate_positive_int(yolo_imgsz, field_name="yolo_imgsz", minimum=32)
    _validate_positive_int(yolo_batch, field_name="yolo_batch", minimum=1)

    has_weights = yolo_weights is not None
    has_yaml = yolo_data_yaml is not None
    if has_weights != has_yaml:
        raise ValueError(
            "Avaliação do detector YOLO exige ambos --yolo-weights e --yolo-data-yaml juntos."
        )
    if not ckpt_paths and not has_weights:
        raise ValueError(
            "Informe ao menos um checkpoint temporal (--gru-checkpoint, --lstm-checkpoint ou "
            "--transformer-checkpoint) ou o par --yolo-weights / --yolo-data-yaml."
        )
    if ckpt_paths and features_dir is None:
        raise ValueError(
            "features_dir (--features-dir) é obrigatório quando checkpoints temporais são "
            "fornecidos."
        )
    if panel_bundle_dir is not None and validation_winner not in ckpt_paths:
        raise ValueError(
            f"--panel-bundle-dir exige a avaliação do modelo vencedor na validação "
            f"({validation_winner!r}), que não foi informado."
        )


def _check_anti_reexecution_lock(output_dir: Path, *, force: bool) -> None:
    """Bloqueia reexecução acidental sobre diretório já avaliado sem ``--force`` (RNF02)."""
    manifest_path = output_dir / MANIFEST_FILENAME
    if not manifest_path.is_file() or force:
        return

    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FileExistsError(
            f"Manifesto existente em {manifest_path} impede reexecução sem --force (RNF02)."
        ) from exc

    if isinstance(payload, dict) and payload.get("status") == "completed":
        raise FileExistsError(
            f"Avaliação final de teste já concluída em {manifest_path} (RNF02). "
            "Reexecução bloqueada para preservar avaliação única; use --force apenas "
            "em recuperação operacional documentada."
        )


def _load_existing_bundle_manifest(panel_bundle_dir: Path | None) -> dict[str, Any]:
    """Pré-valida ``bundle_manifest.json`` existente antes de escrever qualquer saída."""
    if panel_bundle_dir is None:
        return {}
    manifest_path = panel_bundle_dir / BUNDLE_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return {}
    try:
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"bundle_manifest.json inválido em {manifest_path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"bundle_manifest.json deve conter um objeto JSON em {manifest_path}.")
    return dict(loaded)


@dataclass(frozen=True)
class _ValidatedTemporalCheckpoint:
    """Checkpoint temporal congelado validado com metadados e ``KinematicsStats``."""

    arch: str
    path: Path
    model: torch.nn.Module
    metadata: dict[str, Any]
    sha256: str
    feature_dim: int
    input_dim: int
    use_kinematics: bool
    kinematics_stats: KinematicsStats | None
    window_size: int
    window_stride: int
    min_valid_frames: int
    fps: float
    class_names: tuple[str, ...]
    extraction_mode: str


def _parse_kinematics_vector(
    raw_value: Any,
    *,
    field_name: str,
    positive_only: bool = False,
) -> tuple[float, ...]:
    if not isinstance(raw_value, Sequence) or isinstance(raw_value, str | bytes):
        raise ValueError(
            f"Metadado {field_name!r} inválido ou ausente no checkpoint: {raw_value!r}."
        )
    items = list(raw_value)
    if len(items) != len(KINEMATICS_COLUMNS):
        raise ValueError(
            f"Metadado {field_name!r} deve ter {len(KINEMATICS_COLUMNS)} valores; "
            f"recebido {len(items)}."
        )
    parsed: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, Real):
            raise ValueError(f"Valor inválido em {field_name!r}: {item!r}.")
        val = float(item)
        if not math.isfinite(val) or (positive_only and val <= 0.0):
            raise ValueError(f"Valor inválido em {field_name!r}: {val!r}.")
        parsed.append(val)
    return tuple(parsed)


def _load_and_validate_temporal_checkpoint(
    ckpt_path: Path,
    *,
    expected_arch: str,
    device: torch.device,
) -> _ValidatedTemporalCheckpoint:
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint temporal '{expected_arch}' não encontrado: {ckpt_path}"
        )

    sha256 = compute_file_sha256(ckpt_path)
    try:
        model, metadata = load_temporal_checkpoint(ckpt_path, device=device)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(
            f"Checkpoint temporal '{expected_arch}' inválido ou corrompido ({ckpt_path}): {exc}"
        ) from exc

    model_arch = str(getattr(model, "arch", ""))
    meta_arch = str(metadata.get("arch", ""))
    if model_arch != expected_arch or meta_arch != expected_arch:
        raise ValueError(
            f"Inconsistência de arch no checkpoint {ckpt_path}: esperado {expected_arch!r}, "
            f"obtido model.arch={model_arch!r} / metadata['arch']={meta_arch!r}."
        )

    raw_class_names = metadata.get("class_names")
    if not isinstance(raw_class_names, Sequence) or isinstance(raw_class_names, str | bytes):
        raise ValueError(f"Checkpoint {ckpt_path} sem 'class_names' válido: {raw_class_names!r}.")
    class_names = tuple(str(name) for name in raw_class_names)
    if class_names != CANONICAL_BEHAVIORS:
        raise ValueError(f"Checkpoint {ckpt_path} com 'class_names' incompatível: {class_names!r}.")

    window_size = _validate_positive_int(
        metadata.get("window_size"), field_name="window_size", minimum=1
    )
    window_stride = _validate_positive_int(
        metadata.get("window_stride"), field_name="window_stride", minimum=1
    )
    min_valid_frames = _validate_positive_int(
        metadata.get("min_valid_frames"), field_name="min_valid_frames", minimum=1
    )
    if min_valid_frames > window_size:
        raise ValueError(
            f"Checkpoint {ckpt_path} inválido: min_valid_frames ({min_valid_frames}) > "
            f"window_size ({window_size})."
        )

    raw_fps = metadata.get("fps")
    if (
        isinstance(raw_fps, bool)
        or not isinstance(raw_fps, Real)
        or not math.isfinite(float(raw_fps))
        or float(raw_fps) <= 0.0
    ):
        raise ValueError(f"Checkpoint {ckpt_path} sem 'fps' positivo válido: {raw_fps!r}.")
    fps = float(raw_fps)

    feature_dim = _validate_positive_int(
        metadata.get("feature_dim"), field_name="feature_dim", minimum=1
    )
    input_dim = _validate_positive_int(metadata.get("input_dim"), field_name="input_dim", minimum=1)
    raw_use_kin = metadata.get("use_kinematics")
    if not isinstance(raw_use_kin, bool):
        raise ValueError(
            f"Checkpoint {ckpt_path} sem 'use_kinematics' booleano válido: {raw_use_kin!r}."
        )
    use_kinematics = raw_use_kin

    raw_kin_cols = metadata.get("kinematics_cols")
    if raw_kin_cols is not None and tuple(str(c) for c in raw_kin_cols) != KINEMATICS_COLUMNS:
        raise ValueError(
            f"Checkpoint {ckpt_path} com 'kinematics_cols' incompatível: {raw_kin_cols!r}."
        )

    kinematics_stats: KinematicsStats | None = None
    expected_input_dim = feature_dim
    if use_kinematics:
        mean_vec = _parse_kinematics_vector(
            metadata.get("kinematics_mean"),
            field_name="kinematics_mean",
        )
        std_vec = _parse_kinematics_vector(
            metadata.get("kinematics_std"),
            field_name="kinematics_std",
            positive_only=True,
        )
        kinematics_stats = KinematicsStats(
            mean=mean_vec,
            std=std_vec,
            columns=KINEMATICS_COLUMNS,
        )
        expected_input_dim += len(KINEMATICS_COLUMNS)

    if input_dim != expected_input_dim:
        raise ValueError(
            f"Inconsistência de input_dim no checkpoint {ckpt_path}: "
            f"esperado {expected_input_dim}, obtido {input_dim}."
        )

    model.eval()
    return _ValidatedTemporalCheckpoint(
        arch=expected_arch,
        path=ckpt_path,
        model=model,
        metadata=metadata,
        sha256=sha256,
        feature_dim=feature_dim,
        input_dim=input_dim,
        use_kinematics=use_kinematics,
        kinematics_stats=kinematics_stats,
        window_size=window_size,
        window_stride=window_stride,
        min_valid_frames=min_valid_frames,
        fps=fps,
        class_names=class_names,
        extraction_mode=str(metadata.get("extraction_mode", "unknown")),
    )


def _load_and_validate_test_features(
    features_dir: Path,
    splits_dir: Path,
) -> SplitFeatureArtifacts:
    if not features_dir.is_dir():
        raise FileNotFoundError(f"Diretório de features do CVB não encontrado: {features_dir}")

    test_split_df = load_cvb_split(ALLOWED_SPLIT, splits_dir=splits_dir)
    if test_split_df.empty:
        raise ValueError(f"Split de teste está vazio em {splits_dir / 'cvb_test.csv'}.")

    observed_csv_splits = sorted(set(test_split_df["split"].astype(str).tolist()))
    if observed_csv_splits != [ALLOWED_SPLIT]:
        raise ValueError(
            f"Inconsistência na coluna 'split' de cvb_test.csv (RNF02): "
            f"esperado ['{ALLOWED_SPLIT}'], encontrado {observed_csv_splits}."
        )

    try:
        artifacts = load_split_feature_artifacts(
            features_dir,
            ALLOWED_SPLIT,
            splits_dir=splits_dir,
        )
    except (FileNotFoundError, ValueError):
        raise
    except Exception as exc:
        raise ValueError(
            f"Artefatos de teste corrompidos ou inválidos em {features_dir}: {exc}"
        ) from exc

    if artifacts.tracks.empty:
        raise ValueError(f"test_tracks.parquet está vazio em {features_dir}.")

    if "split" in artifacts.tracks.columns:
        observed_track_splits = sorted(set(artifacts.tracks["split"].astype(str).tolist()))
        if observed_track_splits != [ALLOWED_SPLIT]:
            raise ValueError(
                f"Inconsistência na coluna 'split' de test_tracks.parquet (RNF02): "
                f"esperado ['{ALLOWED_SPLIT}'], encontrado {observed_track_splits}."
            )

    return artifacts


def _coerce_test_yolo_metrics(results: Any) -> dict[str, float]:
    """Extrai métricas escalares do detector YOLO em ``split='test'``."""
    extracted = _extract_yolo_metrics(results)
    results_dict: Mapping[str, Any] = {}
    if isinstance(results, Mapping):
        results_dict = results
    elif results is not None:
        raw_dict = getattr(results, "results_dict", None)
        if isinstance(raw_dict, Mapping):
            results_dict = raw_dict

    mapping = {
        "test_mAP50": ("val_mAP50", "test_mAP50"),
        "test_mAP50_95": ("val_mAP50_95", "test_mAP50_95"),
        "test_precision": ("val_precision", "test_precision"),
        "test_recall": ("val_recall", "test_recall"),
    }
    parsed: dict[str, float] = {}
    for target_key, (extracted_key, raw_key) in mapping.items():
        val = extracted.get(extracted_key)
        if val is None and raw_key in results_dict and results_dict[raw_key] is not None:
            try:
                val = float(results_dict[raw_key])
            except (TypeError, ValueError):
                val = None
        if val is not None:
            numeric_val = float(val)
            if math.isfinite(numeric_val):
                parsed[target_key] = numeric_val
    return parsed


def _evaluate_yolo_detector(
    *,
    weights_path: Path,
    weights_sha256: str,
    data_yaml_path: Path,
    imgsz: int,
    batch: int,
    num_workers: int,
    resolved_device: torch.device,
    yolo_model_factory: Callable[[str], Any] | None,
) -> dict[str, Any]:
    yolo_device = _resolve_yolo_device(resolved_device)
    with _disable_ultralytics_mlflow_callback():
        factory = yolo_model_factory or _load_yolo_class()
        yolo_model = factory(str(weights_path))
        results = yolo_model.val(
            data=str(data_yaml_path),
            split=ALLOWED_SPLIT,
            imgsz=int(imgsz),
            batch=int(batch),
            device=yolo_device,
            workers=int(num_workers),
            plots=False,
            save=False,
            verbose=False,
        )

    metrics = _coerce_test_yolo_metrics(results)
    return {
        "weights_path": str(weights_path),
        "checkpoint_sha256": weights_sha256,
        "sha256": weights_sha256,
        "data_yaml": str(data_yaml_path),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "selected_on_val": True,
        "mlflow_run_id": None,
        "metrics": metrics,
        **metrics,
    }


def _evaluate_temporal_checkpoint(
    validated: _ValidatedTemporalCheckpoint,
    *,
    artifacts: SplitFeatureArtifacts,
    windows: Sequence[TemporalWindow],
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dataset = CVBTemporalWindowDataset(
        windows,
        artifacts.features,
        window_size=validated.window_size,
        use_kinematics=validated.use_kinematics,
        kinematics_stats=validated.kinematics_stats,
    )
    loader: DataLoader[Any] = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=(device.type == "cuda"),
    )

    all_targets: list[int] = []
    all_preds: list[int] = []
    prediction_rows: list[dict[str, Any]] = []

    validated.model.eval()
    with torch.inference_mode():
        for x, valid_mask, targets, meta_indices in loader:
            x = x.to(device=device, dtype=torch.float32)
            valid_mask = valid_mask.to(device=device, dtype=torch.bool)
            out = predict_temporal_batch(
                validated.model,
                x,
                valid_mask,
                class_names=validated.class_names,
            )

            probs_np = out["probs"].detach().cpu().numpy()
            pred_np = out["pred_indices"].detach().cpu().numpy()
            conf_np = out["confidences"].detach().cpu().numpy()
            targets_np = targets.detach().cpu().numpy()
            meta_np = meta_indices.detach().cpu().numpy()

            all_targets.extend(int(v) for v in targets_np.tolist())
            all_preds.extend(int(v) for v in pred_np.tolist())

            for i in range(int(targets_np.shape[0])):
                prediction_rows.append(
                    {
                        "meta_idx": int(meta_np[i]),
                        "pred_idx": int(pred_np[i]),
                        "confidence": float(conf_np[i]),
                        "probs": probs_np[i],
                    }
                )

    metrics = compute_behavior_metrics(
        all_targets,
        all_preds,
        class_names=validated.class_names,
    )
    return prediction_rows, metrics


def _log_yolo_to_mlflow(
    *,
    yolo_entry: Mapping[str, Any],
    seed: int,
    tracking_uri: str,
) -> str:
    params: dict[str, Any] = {
        "seed": int(seed),
        "stage": "yolo_detector",
        "selected_on_val": True,
        "checkpoint_sha256": str(yolo_entry["checkpoint_sha256"]),
        "data_yaml": str(yolo_entry["data_yaml"]),
        "yolo_imgsz": int(yolo_entry["imgsz"]),
        "yolo_batch": int(yolo_entry["batch"]),
    }
    tags: dict[str, str] = {
        "task": "final_test_eval",
        "stage": "yolo_detector",
        "checkpoint_path": str(yolo_entry["weights_path"]),
        "checkpoint_sha256": str(yolo_entry["checkpoint_sha256"]),
    }
    scalar_metrics = {
        key: float(value)
        for key, value in yolo_entry.get("metrics", {}).items()
        if value is not None
    }

    mlflow = _get_mlflow()
    with start_experiment_run(
        EXPERIMENT_MODULO_B,
        run_name=f"test-eval-yolo-seed{seed}",
        seed=seed,
        split=ALLOWED_SPLIT,
        params=params,
        tags=tags,
        tracking_uri=tracking_uri,
    ) as run:
        if scalar_metrics:
            mlflow.log_metrics(scalar_metrics)
        return str(run.info.run_id)


def _log_temporal_to_mlflow(
    *,
    arch: str,
    model_entry: Mapping[str, Any],
    seed: int,
    tracking_uri: str,
) -> str:
    params: dict[str, Any] = {
        "seed": int(seed),
        "arch": arch,
        "stage": "temporal_behavior",
        "selected_on_val": bool(model_entry["selected_on_val"]),
        "checkpoint_sha256": str(model_entry["checkpoint_sha256"]),
        "extraction_mode": str(model_entry["extraction_mode"]),
        "feature_dim": int(model_entry["feature_dim"]),
        "input_dim": int(model_entry["input_dim"]),
        "use_kinematics": bool(model_entry["use_kinematics"]),
        "window_size": int(model_entry["window_size"]),
        "window_stride": int(model_entry["window_stride"]),
        "min_valid_frames": int(model_entry["min_valid_frames"]),
        "fps": float(model_entry["fps"]),
        "num_clips": int(model_entry["num_clips"]),
        "num_windows": int(model_entry["num_windows"]),
    }
    tags: dict[str, str] = {
        "task": "final_test_eval",
        "stage": "temporal_behavior",
        "arch": arch,
        "checkpoint_path": str(model_entry["checkpoint_path"]),
        "checkpoint_sha256": str(model_entry["checkpoint_sha256"]),
    }
    scalar_metrics: dict[str, float] = {
        "test_f1_macro_present": float(model_entry["f1_macro_present"]),
        "test_f1_macro_all": float(model_entry["f1_macro_all"]),
        "test_accuracy": float(model_entry["accuracy"]),
        "test_f1_weighted": float(model_entry["f1_weighted"]),
        "test_num_present_classes": float(model_entry["num_present_classes"]),
    }
    for behavior, f1_val in model_entry["f1_per_class"].items():
        scalar_metrics[f"test_f1_{behavior}"] = float(f1_val)

    mlflow = _get_mlflow()
    with start_experiment_run(
        EXPERIMENT_MODULO_B,
        run_name=f"test-eval-{arch}-seed{seed}",
        seed=seed,
        split=ALLOWED_SPLIT,
        params=params,
        tags=tags,
        tracking_uri=tracking_uri,
    ) as run:
        mlflow.log_metrics(scalar_metrics)
        return str(run.info.run_id)


def _export_panel_bundle(
    *,
    panel_bundle_dir: Path,
    existing_manifest: Mapping[str, Any],
    winner_arch: str,
    winner_parquet_path: Path,
    winner_entry: Mapping[str, Any],
    yolo_summary: Mapping[str, Any] | None,
    mlflow_run_id: str | None,
) -> tuple[Path, Path]:
    panel_bundle_dir.mkdir(parents=True, exist_ok=True)
    bundle_parquet_path = panel_bundle_dir / DEFAULT_MODULE_B_FILENAME
    shutil.copyfile(winner_parquet_path, bundle_parquet_path)
    bundle_parquet_sha256 = compute_file_sha256(bundle_parquet_path)

    bundle_manifest = dict(existing_manifest)
    bundle_manifest["schema_version"] = SCHEMA_VERSION
    module_b_entry: dict[str, Any] = {
        "model_name": winner_arch,
        "arch": winner_arch,
        "selected_on_val": True,
        "checkpoint_path": str(winner_entry["checkpoint_path"]),
        "checkpoint_sha256": str(winner_entry["checkpoint_sha256"]),
        "predictions_filename": DEFAULT_MODULE_B_FILENAME,
        "predictions_sha256": bundle_parquet_sha256,
        "num_clips": int(winner_entry["num_clips"]),
        "num_windows": int(winner_entry["num_windows"]),
        "mlflow_run_id": mlflow_run_id,
    }
    if yolo_summary is not None:
        module_b_entry["yolo"] = {
            "weights_path": str(yolo_summary["weights_path"]),
            "checkpoint_sha256": str(yolo_summary["checkpoint_sha256"]),
            "mlflow_run_id": yolo_summary.get("mlflow_run_id"),
        }
    bundle_manifest["module_b"] = module_b_entry

    manifest_path = panel_bundle_dir / BUNDLE_MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(bundle_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return bundle_parquet_path, manifest_path


def format_test_comparison_markdown(summary: Mapping[str, Any]) -> str:
    """Renderiza relatório comparativo final no split ``test`` do Módulo B (PT-BR, cp1252-safe)."""
    models: Mapping[str, Mapping[str, Any]] = summary.get("models", {})
    ordered_archs = [a for a in VALID_TEMPORAL_ARCHS if a in models] + sorted(
        a for a in models if a not in VALID_TEMPORAL_ARCHS
    )
    selected_on_val = str(summary["selected_on_val"])
    yolo_info = summary.get("yolo")

    lines: list[str] = [
        "# Avaliação Final no Conjunto de Teste -- Módulo B (Comportamento Bovino CVB)",
        "",
        f"- **Split avaliado:** `{summary['split']}` (`RNF02` -- avaliação única congelada)",
        (
            f"- **Clipes avaliados:** `{summary['num_clips']}` | "
            f"**Janelas:** `{summary['num_windows']}`"
        ),
        f"- **Seed:** `{summary['seed']}` (`RNF01`)",
        (
            f"- **Modelo congelado pela validação (`selected_on_val`):** `{selected_on_val}` "
            "(sem re-seleção pós-teste)"
        ),
        "",
    ]

    if isinstance(yolo_info, Mapping):
        ym = yolo_info.get("metrics", yolo_info)
        lines.extend(
            [
                "## Detector YOLO Congelado (Split `test`)",
                "",
                "| Pesos | SHA-256 | mAP50 | mAP50-95 | Precisão | Recall | MLflow Run ID |",
                "| --- | --- | ---: | ---: | ---: | ---: | --- |",
                (
                    f"| `{Path(str(yolo_info['weights_path'])).name}` | "
                    f"`{str(yolo_info['checkpoint_sha256'])[:12]}` | "
                    f"{ym.get('test_mAP50', 0.0):.4f} | "
                    f"{ym.get('test_mAP50_95', 0.0):.4f} | "
                    f"{ym.get('test_precision', 0.0):.4f} | "
                    f"{ym.get('test_recall', 0.0):.4f} | "
                    f"`{yolo_info.get('mlflow_run_id') or 'não registrado'}` |"
                ),
                "",
            ]
        )

    if ordered_archs:
        lines.extend(
            [
                "## Classificadores Temporais (Split `test`)",
                "",
                (
                    "| Arquitetura | Janela (T/stride) | F1-macro (presentes) | "
                    "F1-macro (10 classes) | Acurácia | F1-weighted | "
                    "Selecionado em `val` | Checkpoint SHA-256 |"
                ),
                "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for arch in ordered_archs:
            entry = models[arch]
            selected_label = "Sim" if entry["selected_on_val"] else "Não"
            short_sha = str(entry["checkpoint_sha256"])[:12]
            lines.append(
                f"| `{arch}` | {entry['window_size']}/{entry['window_stride']} | "
                f"{entry['f1_macro_present']:.4f} | {entry['f1_macro_all']:.4f} | "
                f"{entry['accuracy']:.4f} | {entry['f1_weighted']:.4f} | "
                f"{selected_label} | `{short_sha}` |"
            )

        first_entry = models[ordered_archs[0]]
        zero_support = list(first_entry["zero_support_classes"])
        lines.append("")
        if zero_support:
            zero_list = ", ".join(f"`{cls}`" for cls in zero_support)
            lines.append(
                f"> **Nota (`ADR-0012`):** `F1-macro (presentes)` considera apenas as "
                f"**{first_entry['num_present_classes']}** classes com `support > 0` em `test`. "
                f"Classes com suporte zero em `test`: {zero_list}."
            )
        else:
            lines.append(
                f"> **Nota (`ADR-0012`):** Todas as **{first_entry['num_present_classes']}** "
                "classes canônicas possuem `support > 0` em `test`."
            )

        lines.extend(
            [
                "",
                "## F1 e Suporte por Comportamento (Split `test`)",
                "",
                "| Comportamento | Suporte | " + " | ".join(f"`{a}`" for a in ordered_archs) + " |",
                "| --- | ---: | " + " | ".join("---:" for _ in ordered_archs) + " |",
            ]
        )
        for behavior in CANONICAL_BEHAVIORS:
            support = int(first_entry["support_per_class"].get(behavior, 0))
            f1_vals = " | ".join(
                f"{models[a]['f1_per_class'].get(behavior, 0.0):.4f}" for a in ordered_archs
            )
            lines.append(f"| `{behavior}` | {support} | {f1_vals} |")

        for arch in ordered_archs:
            entry = models[arch]
            lines.extend(
                [
                    "",
                    f"## Detalhamento -- `{arch}`",
                    "",
                    f"- **Predições Parquet (`ADR-0013`):** `{entry['predictions_parquet_path']}`",
                    f"- **MLflow Run ID:** `{entry.get('mlflow_run_id') or 'não registrado'}`",
                    "",
                    "### Matriz de Confusão (`10 x 10`)",
                    "",
                    "| Real \\ Predito | "
                    + " | ".join(f"`{b}`" for b in CANONICAL_BEHAVIORS)
                    + " |",
                    "| --- | " + " | ".join("---:" for _ in CANONICAL_BEHAVIORS) + " |",
                ]
            )
            for behavior, row in zip(CANONICAL_BEHAVIORS, entry["confusion_matrix"], strict=True):
                lines.append(f"| `{behavior}` | " + " | ".join(str(c) for c in row) + " |")

    lines.extend(
        [
            "",
            "## Notas Metodológicas (`ADR-0012` / `RNF02`)",
            "",
            (
                "- Padronização cinemática reconstruída estritamente de `kinematics_mean` e "
                "`kinematics_std` embutidos em cada checkpoint congelado (`train`)."
            ),
            (
                "- Avaliação executada uma única vez sobre checkpoints congelados "
                "sem retreinamento ou ajuste pós-teste (`RNF02`)."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _prepare_test_windows(
    loaded_checkpoints: Mapping[str, _ValidatedTemporalCheckpoint],
    *,
    features_dir: Path,
    splits_dir: Path,
) -> tuple[SplitFeatureArtifacts, dict[str, list[TemporalWindow]]]:
    """Carrega artefatos congelados de teste e valida compatibilidade de janelas."""
    artifacts = _load_and_validate_test_features(features_dir, splits_dir)
    windows_by_arch: dict[str, list[TemporalWindow]] = {}
    for arch, validated_ckpt in loaded_checkpoints.items():
        if validated_ckpt.feature_dim != artifacts.feature_dim:
            raise ValueError(
                f"feature_dim incompatível no checkpoint '{arch}': "
                f"checkpoint={validated_ckpt.feature_dim}, "
                f"test_features.npy={artifacts.feature_dim}."
            )
        windows = build_temporal_windows(
            artifacts.tracks,
            window_size=validated_ckpt.window_size,
            window_stride=validated_ckpt.window_stride,
            min_valid_frames=validated_ckpt.min_valid_frames,
            supervised_only=True,
        )
        if not windows:
            raise ValueError(f"Nenhuma janela supervisionada gerada no split 'test' para '{arch}'.")
        windows_by_arch[arch] = windows
    return artifacts, windows_by_arch


def _log_all_to_mlflow(
    *,
    yolo_summary: dict[str, Any] | None,
    yolo_manifest: dict[str, Any] | None,
    models_summary: dict[str, dict[str, Any]],
    seed: int,
    tracking_uri: str | None,
) -> dict[str, str]:
    """Registra runs do detector YOLO e classificadores temporais sob ``EXPERIMENT_MODULO_B``."""
    resolved_uri = tracking_uri or resolve_tracking_uri()
    if resolved_uri.startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

    mlflow_run_ids: dict[str, str] = {}
    if yolo_summary is not None and yolo_manifest is not None:
        yolo_run_id = _log_yolo_to_mlflow(
            yolo_entry=yolo_summary,
            seed=seed,
            tracking_uri=resolved_uri,
        )
        mlflow_run_ids["yolo"] = yolo_run_id
        yolo_summary["mlflow_run_id"] = yolo_run_id
        yolo_manifest["mlflow_run_id"] = yolo_run_id

    for arch, model_entry in models_summary.items():
        arch_run_id = _log_temporal_to_mlflow(
            arch=arch,
            model_entry=model_entry,
            seed=seed,
            tracking_uri=resolved_uri,
        )
        mlflow_run_ids[arch] = arch_run_id
        model_entry["mlflow_run_id"] = arch_run_id
    return mlflow_run_ids


def evaluate_test_modulo_b(
    *,
    features_dir: Path | str | None = None,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    gru_checkpoint: Path | str | None = None,
    lstm_checkpoint: Path | str | None = None,
    transformer_checkpoint: Path | str | None = None,
    yolo_weights: Path | str | None = None,
    yolo_data_yaml: Path | str | None = None,
    yolo_imgsz: int = DEFAULT_YOLO_IMGSZ,
    yolo_batch: int = DEFAULT_YOLO_BATCH,
    panel_bundle_dir: Path | str | None = None,
    validation_winner: str = DEFAULT_VALIDATION_WINNER,
    seed: int = DEFAULT_SEED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    device: str | torch.device | None = DEFAULT_DEVICE,
    log_mlflow: bool = False,
    tracking_uri: str | None = None,
    force: bool = False,
    split: str = ALLOWED_SPLIT,
    yolo_model_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Executa avaliação final única do Módulo B sobre ``data/splits/cvb_test.csv``."""
    validate_test_split(split)

    raw_ckpts: dict[str, Path | str | None] = {
        "gru": gru_checkpoint,
        "lstm": lstm_checkpoint,
        "transformer": transformer_checkpoint,
    }
    ckpt_paths: dict[str, Path] = {
        arch: Path(path) for arch, path in raw_ckpts.items() if path is not None
    }
    _validate_eval_params(
        validation_winner=validation_winner,
        batch_size=batch_size,
        num_workers=num_workers,
        yolo_imgsz=yolo_imgsz,
        yolo_batch=yolo_batch,
        ckpt_paths=ckpt_paths,
        yolo_weights=yolo_weights,
        yolo_data_yaml=yolo_data_yaml,
        features_dir=features_dir,
        panel_bundle_dir=panel_bundle_dir,
    )

    out_dir = Path(output_dir)
    _check_anti_reexecution_lock(out_dir, force=force)

    bundle_dir_path = Path(panel_bundle_dir) if panel_bundle_dir is not None else None
    existing_bundle_manifest = _load_existing_bundle_manifest(bundle_dir_path)

    resolved_device = _resolve_device(device)

    yolo_weights_path: Path | None = None
    yolo_data_yaml_path: Path | None = None
    yolo_sha256: str | None = None
    if yolo_weights is not None and yolo_data_yaml is not None:
        yolo_weights_path = Path(yolo_weights)
        yolo_data_yaml_path = Path(yolo_data_yaml)
        if not yolo_weights_path.is_file():
            raise FileNotFoundError(f"Pesos do detector YOLO não encontrados: {yolo_weights_path}")
        if not yolo_data_yaml_path.is_file():
            raise FileNotFoundError(
                f"Arquivo data.yaml do YOLO não encontrado: {yolo_data_yaml_path}"
            )
        yolo_sha256 = compute_file_sha256(yolo_weights_path)

    loaded_checkpoints: dict[str, _ValidatedTemporalCheckpoint] = {
        arch: _load_and_validate_temporal_checkpoint(
            path,
            expected_arch=arch,
            device=resolved_device,
        )
        for arch, path in ckpt_paths.items()
    }

    artifacts: SplitFeatureArtifacts | None = None
    windows_by_arch: dict[str, list[TemporalWindow]] = {}
    if loaded_checkpoints:
        assert features_dir is not None
        artifacts, windows_by_arch = _prepare_test_windows(
            loaded_checkpoints,
            features_dir=Path(features_dir),
            splits_dir=Path(splits_dir),
        )

    set_seed(seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs_manifest: dict[str, str] = {}

    yolo_summary: dict[str, Any] | None = None
    yolo_manifest: dict[str, Any] | None = None
    if (
        yolo_weights_path is not None
        and yolo_data_yaml_path is not None
        and yolo_sha256 is not None
    ):
        yolo_summary = _evaluate_yolo_detector(
            weights_path=yolo_weights_path,
            weights_sha256=yolo_sha256,
            data_yaml_path=yolo_data_yaml_path,
            imgsz=int(yolo_imgsz),
            batch=int(yolo_batch),
            num_workers=int(num_workers),
            resolved_device=resolved_device,
            yolo_model_factory=yolo_model_factory,
        )
        yolo_manifest = {
            "weights_path": yolo_summary["weights_path"],
            "sha256": yolo_summary["sha256"],
            "data_yaml": yolo_summary["data_yaml"],
            "imgsz": yolo_summary["imgsz"],
            "batch": yolo_summary["batch"],
            "metrics": dict(yolo_summary["metrics"]),
            "mlflow_run_id": None,
        }

    models_summary: dict[str, dict[str, Any]] = {}
    checkpoints_manifest: dict[str, dict[str, Any]] = {}
    prediction_parquet_paths: dict[str, Path] = {}

    if artifacts is not None:
        for arch, validated_ckpt in loaded_checkpoints.items():
            windows = windows_by_arch[arch]
            pred_rows, metrics = _evaluate_temporal_checkpoint(
                validated_ckpt,
                artifacts=artifacts,
                windows=windows,
                batch_size=int(batch_size),
                num_workers=int(num_workers),
                device=resolved_device,
            )

            pred_parquet_path = out_dir / f"test_predictions_{arch}_seed{seed}.parquet"
            _export_val_predictions_parquet(pred_parquet_path, windows, pred_rows)
            pred_sha256 = compute_file_sha256(pred_parquet_path)

            arch_clips = len({w.clip_id for w in windows})
            arch_windows = len(windows)
            prediction_parquet_paths[arch] = pred_parquet_path
            outputs_manifest[f"predictions_{arch}"] = str(pred_parquet_path)

            best_epoch = validated_ckpt.metadata.get("best_epoch")
            checkpoints_manifest[arch] = {
                "path": str(validated_ckpt.path),
                "sha256": validated_ckpt.sha256,
                "architecture": arch,
                "input_dim": validated_ckpt.input_dim,
                "feature_dim": validated_ckpt.feature_dim,
                "use_kinematics": validated_ckpt.use_kinematics,
                "window_size": validated_ckpt.window_size,
                "window_stride": validated_ckpt.window_stride,
                "min_valid_frames": validated_ckpt.min_valid_frames,
                "fps": validated_ckpt.fps,
                "best_epoch": int(best_epoch) if best_epoch is not None else None,
                "num_clips": arch_clips,
                "num_windows": arch_windows,
            }

            models_summary[arch] = {
                "arch": arch,
                "architecture": arch,
                "extraction_mode": validated_ckpt.extraction_mode,
                "feature_dim": validated_ckpt.feature_dim,
                "input_dim": validated_ckpt.input_dim,
                "use_kinematics": validated_ckpt.use_kinematics,
                "window_size": validated_ckpt.window_size,
                "window_stride": validated_ckpt.window_stride,
                "min_valid_frames": validated_ckpt.min_valid_frames,
                "fps": validated_ckpt.fps,
                "best_epoch": int(best_epoch) if best_epoch is not None else None,
                "val_metrics": dict(validated_ckpt.metadata.get("val_metrics") or {}),
                "selected_on_val": bool(arch == validation_winner),
                "checkpoint_path": str(validated_ckpt.path),
                "checkpoint_sha256": validated_ckpt.sha256,
                "predictions_parquet_path": str(pred_parquet_path),
                "predictions_sha256": pred_sha256,
                "mlflow_run_id": None,
                "num_clips": arch_clips,
                "num_windows": arch_windows,
                "f1_macro_present": float(metrics["f1_macro_present"]),
                "f1_macro_all": float(metrics["f1_macro_all_classes"]),
                "accuracy": float(metrics["accuracy"]),
                "f1_weighted": float(metrics["f1_weighted"]),
                "num_present_classes": int(metrics["num_present_classes"]),
                "present_classes": list(metrics["present_classes"]),
                "zero_support_classes": list(metrics["zero_support_classes"]),
                "f1_per_class": dict(metrics["f1_per_class"]),
                "support_per_class": dict(metrics["support_per_class"]),
                "confusion_matrix": metrics["confusion_matrix"],
            }

    mlflow_run_ids: dict[str, str] = {}
    if log_mlflow:
        mlflow_run_ids = _log_all_to_mlflow(
            yolo_summary=yolo_summary,
            yolo_manifest=yolo_manifest,
            models_summary=models_summary,
            seed=seed,
            tracking_uri=tracking_uri,
        )

    num_clips = len({w.clip_id for w_list in windows_by_arch.values() for w in w_list})
    if validation_winner in windows_by_arch:
        num_windows = len(windows_by_arch[validation_winner])
    elif windows_by_arch:
        first_arch = next(iter(windows_by_arch))
        num_windows = len(windows_by_arch[first_arch])
    else:
        num_windows = 0

    observed_leader: str | None = None
    if models_summary:
        observed_leader = max(
            models_summary.keys(),
            key=lambda a: (
                models_summary[a]["f1_macro_present"],
                models_summary[a]["f1_macro_all"],
                models_summary[a]["accuracy"],
                a,
            ),
        )

    comparison_summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": "modulo_b",
        "split": ALLOWED_SPLIT,
        "seed": int(seed),
        "num_clips": num_clips,
        "num_windows": num_windows,
        "selected_on_val": validation_winner,
        "post_test_reselection_allowed": False,
        "observed_test_leader": observed_leader,
        "yolo": yolo_summary,
        "models": models_summary,
    }

    comparison_json_path = out_dir / COMPARISON_JSON_FILENAME
    comparison_json_path.write_text(
        json.dumps(comparison_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    outputs_manifest["comparison_json"] = str(comparison_json_path)

    comparison_md_path = out_dir / COMPARISON_MD_FILENAME
    comparison_md_path.write_text(
        format_test_comparison_markdown(comparison_summary),
        encoding="utf-8",
    )
    outputs_manifest["comparison_md"] = str(comparison_md_path)

    if bundle_dir_path is not None:
        bundle_parquet_path, bundle_manifest_path = _export_panel_bundle(
            panel_bundle_dir=bundle_dir_path,
            existing_manifest=existing_bundle_manifest,
            winner_arch=validation_winner,
            winner_parquet_path=prediction_parquet_paths[validation_winner],
            winner_entry=models_summary[validation_winner],
            yolo_summary=yolo_summary,
            mlflow_run_id=mlflow_run_ids.get(validation_winner),
        )
        outputs_manifest["panel_bundle_parquet"] = str(bundle_parquet_path)
        outputs_manifest["panel_bundle_manifest"] = str(bundle_manifest_path)

    manifest_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": "modulo_b",
        "split": ALLOWED_SPLIT,
        "seed": int(seed),
        "num_clips": num_clips,
        "num_windows": num_windows,
        "validation_winner": validation_winner,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": get_git_commit(),
        "yolo": yolo_manifest,
        "checkpoints": checkpoints_manifest,
        "outputs": outputs_manifest,
        "mlflow_run_ids": mlflow_run_ids,
        "status": "completed",
    }
    manifest_path = out_dir / MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "comparison": comparison_summary,
        "manifest": manifest_payload,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Avaliador final somente-teste dos checkpoints congelados do Módulo B "
            "(detector YOLO + classificadores temporais GRU/LSTM/Transformer, RNF02 / ADR-0016)."
        )
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=None,
        help="Diretório com test_features.npy, test_tracks.parquet e extraction_manifest.json.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help=f"Diretório com cvb_test.csv (padrão: {DEFAULT_SPLITS_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Diretório de saída dos artefatos de teste (padrão: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--gru-checkpoint",
        type=Path,
        default=None,
        help="Caminho opcional do checkpoint .pt congelado do modelo GRU.",
    )
    parser.add_argument(
        "--lstm-checkpoint",
        type=Path,
        default=None,
        help="Caminho opcional do checkpoint .pt congelado do modelo LSTM.",
    )
    parser.add_argument(
        "--transformer-checkpoint",
        type=Path,
        default=None,
        help="Caminho opcional do checkpoint .pt congelado do modelo Transformer.",
    )
    parser.add_argument(
        "--yolo-weights",
        type=Path,
        default=None,
        help="Caminho opcional do checkpoint best.pt congelado do detector YOLO.",
    )
    parser.add_argument(
        "--yolo-data-yaml",
        type=Path,
        default=None,
        help="Caminho opcional do data.yaml do derivado CVB para avaliação do detector YOLO.",
    )
    parser.add_argument(
        "--yolo-imgsz",
        type=int,
        default=DEFAULT_YOLO_IMGSZ,
        help=f"Resolução do detector YOLO na avaliação de teste (padrão: {DEFAULT_YOLO_IMGSZ}).",
    )
    parser.add_argument(
        "--yolo-batch",
        type=int,
        default=DEFAULT_YOLO_BATCH,
        help=f"Batch do detector YOLO na avaliação de teste (padrão: {DEFAULT_YOLO_BATCH}).",
    )
    parser.add_argument(
        "--panel-bundle-dir",
        type=Path,
        default=None,
        help="Diretório opcional do panel_test_bundle para exportar o vencedor da validação.",
    )
    parser.add_argument(
        "--validation-winner",
        choices=VALID_TEMPORAL_ARCHS,
        default=DEFAULT_VALIDATION_WINNER,
        help=f"Modelo vencedor congelado na validação (padrão: {DEFAULT_VALIDATION_WINNER}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed determinística passada a set_seed() (padrão: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Tamanho de batch para inferência temporal (padrão: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help=f"Workers do DataLoader / YOLO (padrão: {DEFAULT_NUM_WORKERS}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=DEFAULT_DEVICE,
        help="Dispositivo PyTorch ('auto', 'cpu', 'cuda'). Padrão: auto.",
    )
    parser.add_argument(
        "--log-mlflow",
        action="store_true",
        default=False,
        help="Registra métricas escalares no MLflow sob modulo-b-curral (split='test').",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="Tracking URI opcional do MLflow (padrão: resolve_tracking_uri()).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Permite sobrescrever diretório já avaliado (ignora trava RNF02).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=ALLOWED_SPLIT,
        help="Split avaliado (somente 'test' é permitido; qualquer outro é rejeitado).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI (``python -m train.evaluate_test_modulo_b``)."""
    args = _build_arg_parser().parse_args(argv)
    result = evaluate_test_modulo_b(
        features_dir=args.features_dir,
        splits_dir=args.splits_dir,
        output_dir=args.output_dir,
        gru_checkpoint=args.gru_checkpoint,
        lstm_checkpoint=args.lstm_checkpoint,
        transformer_checkpoint=args.transformer_checkpoint,
        yolo_weights=args.yolo_weights,
        yolo_data_yaml=args.yolo_data_yaml,
        yolo_imgsz=args.yolo_imgsz,
        yolo_batch=args.yolo_batch,
        panel_bundle_dir=args.panel_bundle_dir,
        validation_winner=args.validation_winner,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        log_mlflow=args.log_mlflow,
        tracking_uri=args.tracking_uri,
        force=args.force,
        split=args.split,
    )
    print(format_test_comparison_markdown(result["comparison"]))
    return 0


__all__ = [
    "ALLOWED_SPLIT",
    "BUNDLE_MANIFEST_FILENAME",
    "COMPARISON_JSON_FILENAME",
    "COMPARISON_MD_FILENAME",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_DEVICE",
    "DEFAULT_NUM_WORKERS",
    "DEFAULT_OUTPUT_DIR",
    "DEFAULT_SEED",
    "DEFAULT_VALIDATION_WINNER",
    "DEFAULT_YOLO_BATCH",
    "DEFAULT_YOLO_IMGSZ",
    "MANIFEST_FILENAME",
    "_build_arg_parser",
    "compute_file_sha256",
    "evaluate_test_modulo_b",
    "format_test_comparison_markdown",
    "main",
    "validate_test_split",
]


if __name__ == "__main__":
    raise SystemExit(main())
