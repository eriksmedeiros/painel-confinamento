"""Pipeline de treino, comparação justa em validação e rastreamento MLflow (Módulo B).

Implementa o treino determinístico dos classificadores temporais de comportamento bovino
(GRU, LSTM e Transformer) sobre features congeladas do CVB (ADR-0011/ADR-0012/ADR-0013),
com guarda estrita contra uso do split ``test`` (RNF02), validação de interseção zero de
``clip_id`` entre ``train`` e ``val``, métricas ``f1_macro`` sobre classes presentes
(excluindo classes com ``support == 0`` como ``running`` em ``val``), exportação de
predições em ``.parquet`` e rastreamento MLflow por época (ADR-0008).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from data.cvb_temporal_dataset import (
    CANONICAL_BEHAVIORS,
    DEFAULT_FPS,
    DEFAULT_MIN_VALID_FRAMES,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_WINDOW_STRIDE,
    KINEMATICS_COLUMNS,
    NUM_BEHAVIOR_CLASSES,
    VALID_CLASS_WEIGHT_MODES,
    CVBTemporalWindowDataset,
    KinematicsStats,
    TemporalWindow,
    build_temporal_windows,
    compute_behavior_class_weights,
    fit_kinematics_stats,
    load_split_feature_artifacts,
)
from data.splits import DEFAULT_SPLITS_DIR
from models.behavior_temporal import (
    VALID_TEMPORAL_ARCHS,
    build_temporal_model,
    count_trainable_parameters,
    save_temporal_checkpoint,
)
from train.seed import set_seed
from train.tracking import EXPERIMENT_MODULO_B, _get_mlflow, start_experiment_run

DEFAULT_CHECKPOINTS_DIR = Path("checkpoints/modulo_b/temporal")
DEFAULT_OUTPUTS_DIR = Path("outputs/modulo_b/temporal")


def _ensure_no_test_split(train_split: str, val_split: str) -> None:
    """Bloqueia o uso do split ``test`` ou de splits inválidos no treino/seleção (RNF02)."""
    if train_split != "train" or val_split != "val":
        raise ValueError(
            f"RNF02 violado: treino e seleção aceitam exclusivamente train_split='train' e "
            f"val_split='val' (split 'test' é proibido antes da avaliação final). "
            f"Recebido train_split={train_split!r}, val_split={val_split!r}."
        )


def _validate_checkpoints_dir_outside_mlruns(checkpoints_dir: Path) -> None:
    """Garante que checkpoints ``.pt`` nunca sejam salvos dentro de ``mlruns/`` (ADR-0008)."""
    if any(part.lower() == "mlruns" for part in checkpoints_dir.resolve().parts):
        raise ValueError(
            f"ADR-0008 violado: checkpoints_dir não pode estar dentro de 'mlruns/': "
            f"{checkpoints_dir}."
        )


def _resolve_device(device: str | torch.device | None) -> torch.device:
    """Resolve o dispositivo PyTorch (CUDA automático se disponível, senão CPU)."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def compute_behavior_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    *,
    class_names: Sequence[str] = CANONICAL_BEHAVIORS,
) -> dict[str, Any]:
    """Calcula métricas globais e por classe da taxonomia canônica (ADR-0012).

    ``f1_macro`` (e ``f1_macro_present``) é a média aritmética do F1 exclusivamente
    sobre classes com ``support > 0`` em ``y_true``, evitando penalização artificial
    por classes ausentes no split ``val`` (como ``running`` no CVB).
    """
    true_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pred_arr = np.asarray(y_pred, dtype=np.int64).reshape(-1)

    if true_arr.size == 0 or pred_arr.size == 0:
        raise ValueError("y_true e y_pred não podem ser vazios.")
    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"y_true e y_pred devem ter o mesmo comprimento; "
            f"obtido {true_arr.size} vs {pred_arr.size}."
        )

    names = [str(name) for name in class_names]
    num_classes = len(names)
    if num_classes < 1:
        raise ValueError("class_names não pode ser vazio.")

    if int(true_arr.min()) < 0 or int(true_arr.max()) >= num_classes:
        raise ValueError(
            f"Valores de y_true fora do intervalo [0, {num_classes - 1}]: "
            f"min={int(true_arr.min())}, max={int(true_arr.max())}."
        )
    if int(pred_arr.min()) < 0 or int(pred_arr.max()) >= num_classes:
        raise ValueError(
            f"Valores de y_pred fora do intervalo [0, {num_classes - 1}]: "
            f"min={int(pred_arr.min())}, max={int(pred_arr.max())}."
        )

    labels = list(range(num_classes))
    _, _, f1_vals, support_vals = precision_recall_fscore_support(
        true_arr,
        pred_arr,
        labels=labels,
        average=None,
        zero_division=0,
    )
    f1_arr = np.asarray(f1_vals, dtype=np.float64)
    support_arr = np.asarray(support_vals, dtype=np.int64)

    present_mask = support_arr > 0
    present_classes = [names[i] for i, is_present in enumerate(present_mask) if is_present]
    zero_support_classes = [names[i] for i, is_present in enumerate(present_mask) if not is_present]

    f1_macro_present = float(f1_arr[present_mask].mean()) if present_mask.any() else 0.0
    f1_macro_all = float(f1_arr.mean())
    accuracy = float(accuracy_score(true_arr, pred_arr))
    f1_weighted = float(
        f1_score(
            true_arr,
            pred_arr,
            labels=labels,
            average="weighted",
            zero_division=0,
        )
    )
    cm = confusion_matrix(true_arr, pred_arr, labels=labels).astype(int).tolist()

    return {
        "f1_macro": f1_macro_present,
        "f1_macro_present": f1_macro_present,
        "num_present_classes": len(present_classes),
        "present_classes": present_classes,
        "zero_support_classes": zero_support_classes,
        "f1_macro_all_classes": f1_macro_all,
        "accuracy": accuracy,
        "f1_weighted": f1_weighted,
        "f1_per_class": {names[i]: float(f1_arr[i]) for i in range(num_classes)},
        "support_per_class": {names[i]: int(support_arr[i]) for i in range(num_classes)},
        "confusion_matrix": cm,
    }


@dataclass(frozen=True)
class _PreparedTemporalData:
    """Conjunto de dados compartilhado entre arquiteturas para comparação justa."""

    train_dataset: CVBTemporalWindowDataset
    val_dataset: CVBTemporalWindowDataset
    train_windows: list[TemporalWindow]
    val_windows: list[TemporalWindow]
    kinematics_stats: KinematicsStats | None
    class_weights: torch.Tensor
    feature_dim: int
    extraction_mode: str


def _prepare_temporal_datasets(
    *,
    features_dir: Path | str,
    splits_dir: Path | str,
    train_split: str,
    val_split: str,
    window_size: int,
    window_stride: int,
    min_valid_frames: int,
    use_kinematics: bool,
    class_weights_mode: str,
) -> _PreparedTemporalData:
    """Carrega artefatos congelados, valida ausência de vazamento e monta datasets."""
    _ensure_no_test_split(train_split, val_split)

    train_artifacts = load_split_feature_artifacts(
        features_dir,
        train_split,
        splits_dir=splits_dir,
    )
    val_artifacts = load_split_feature_artifacts(
        features_dir,
        val_split,
        splits_dir=splits_dir,
    )

    if train_artifacts.feature_dim != val_artifacts.feature_dim:
        raise ValueError(
            f"feature_dim incompatível entre '{train_split}' ({train_artifacts.feature_dim}) "
            f"e '{val_split}' ({val_artifacts.feature_dim})."
        )

    train_clips = set(train_artifacts.tracks["clip_id"].astype(str).tolist())
    val_clips = set(val_artifacts.tracks["clip_id"].astype(str).tolist())
    overlap_clips = sorted(train_clips & val_clips)
    if overlap_clips:
        raise ValueError(
            "Vazamento de dados (RNF02): interseção não vazia de clip_id entre "
            f"'{train_split}' e '{val_split}': {', '.join(overlap_clips[:10])}"
        )

    kinematics_stats = fit_kinematics_stats(train_artifacts.tracks) if use_kinematics else None

    train_windows = build_temporal_windows(
        train_artifacts.tracks,
        window_size=window_size,
        window_stride=window_stride,
        min_valid_frames=min_valid_frames,
        supervised_only=True,
    )
    val_windows = build_temporal_windows(
        val_artifacts.tracks,
        window_size=window_size,
        window_stride=window_stride,
        min_valid_frames=min_valid_frames,
        supervised_only=True,
    )

    if not train_windows:
        raise ValueError(
            f"Nenhuma janela supervisionada gerada no split '{train_split}'. "
            "Verifique min_valid_frames e os rótulos gt_behavior."
        )
    if not val_windows:
        raise ValueError(
            f"Nenhuma janela supervisionada gerada no split '{val_split}'. "
            "Verifique min_valid_frames e os rótulos gt_behavior."
        )

    train_dataset = CVBTemporalWindowDataset(
        train_windows,
        train_artifacts.features,
        window_size=window_size,
        use_kinematics=use_kinematics,
        kinematics_stats=kinematics_stats,
    )
    val_dataset = CVBTemporalWindowDataset(
        val_windows,
        val_artifacts.features,
        window_size=window_size,
        use_kinematics=use_kinematics,
        kinematics_stats=kinematics_stats,
    )

    train_targets = [w.target_idx for w in train_windows]
    class_weights = compute_behavior_class_weights(
        train_targets,
        mode=class_weights_mode,
        num_classes=NUM_BEHAVIOR_CLASSES,
    )

    return _PreparedTemporalData(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        train_windows=train_windows,
        val_windows=val_windows,
        kinematics_stats=kinematics_stats,
        class_weights=class_weights,
        feature_dim=train_artifacts.feature_dim,
        extraction_mode=train_artifacts.extraction_mode,
    )


def _evaluate_validation(
    model: nn.Module,
    val_loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, Any], list[dict[str, Any]]]:
    """Avalia o modelo na validação e retorna perda média, métricas e predições por janela."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[int] = []
    all_preds: list[int] = []
    prediction_rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for x, valid_mask, targets, meta_indices in val_loader:
            x = x.to(device=device, dtype=torch.float32)
            valid_mask = valid_mask.to(device=device, dtype=torch.bool)
            targets = targets.to(device=device, dtype=torch.long)

            logits = model(x, valid_mask)
            loss = criterion(logits, targets)

            batch_size = int(targets.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            pred_indices = probs.argmax(axis=-1)
            confidences = probs.max(axis=-1)
            targets_np = targets.cpu().numpy()
            meta_np = meta_indices.cpu().numpy()

            all_targets.extend(int(v) for v in targets_np.tolist())
            all_preds.extend(int(v) for v in pred_indices.tolist())

            for i in range(batch_size):
                prediction_rows.append(
                    {
                        "meta_idx": int(meta_np[i]),
                        "pred_idx": int(pred_indices[i]),
                        "confidence": float(confidences[i]),
                        "probs": probs[i].astype(np.float32),
                    }
                )

    mean_loss = total_loss / max(1, total_samples)
    metrics = compute_behavior_metrics(
        all_targets,
        all_preds,
        class_names=CANONICAL_BEHAVIORS,
    )
    return mean_loss, metrics, prediction_rows


def _export_val_predictions_parquet(
    out_path: Path,
    val_windows: Sequence[TemporalWindow],
    prediction_rows: Sequence[dict[str, Any]],
) -> Path:
    """Exporta predições de validação no contrato fixo `.parquet` (ADR-0013)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for row in prediction_rows:
        window = val_windows[int(row["meta_idx"])]
        pred_behavior = CANONICAL_BEHAVIORS[int(row["pred_idx"])]
        probs = row["probs"]
        record: dict[str, Any] = {
            "clip_id": str(window.clip_id),
            "track_id": np.int32(window.track_id),
            "window_idx": np.int32(window.window_idx),
            "start_frame_idx": np.int32(window.start_frame_idx),
            "end_frame_idx": np.int32(window.end_frame_idx),
            "valid_frames": np.int32(window.valid_frames),
            "true_behavior": str(window.true_behavior),
            "pred_behavior": pred_behavior,
            "confidence": np.float32(row["confidence"]),
        }
        for cls_idx, behavior in enumerate(CANONICAL_BEHAVIORS):
            record[f"prob_{behavior}"] = np.float32(probs[cls_idx])
        records.append(record)

    columns = [
        "clip_id",
        "track_id",
        "window_idx",
        "start_frame_idx",
        "end_frame_idx",
        "valid_frames",
        "true_behavior",
        "pred_behavior",
        "confidence",
        *[f"prob_{beh}" for beh in CANONICAL_BEHAVIORS],
    ]
    df = pd.DataFrame(records, columns=columns)
    for int_col in ("track_id", "window_idx", "start_frame_idx", "end_frame_idx", "valid_frames"):
        df[int_col] = df[int_col].astype(np.int32)
    for float_col in ("confidence", *[f"prob_{beh}" for beh in CANONICAL_BEHAVIORS]):
        df[float_col] = df[float_col].astype(np.float32)

    df.to_parquet(out_path, index=False)
    return out_path


def _train_single_from_prepared(
    prepared: _PreparedTemporalData,
    *,
    arch: str,
    window_size: int,
    window_stride: int,
    min_valid_frames: int,
    fps: float,
    use_kinematics: bool,
    class_weights_mode: str,
    label_smoothing: float,
    lr: float,
    weight_decay: float,
    grad_clip_norm: float,
    batch_size: int,
    epochs: int,
    patience: int,
    seed: int,
    checkpoints_dir: Path,
    outputs_dir: Path,
    log_mlflow: bool,
    tracking_uri: str | None,
    experiment_name: str,
    device: torch.device,
    model_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Executa o loop completo de treino/validação para uma arquitetura sobre dados prontos."""
    if arch not in VALID_TEMPORAL_ARCHS:
        raise ValueError(
            f"Arquitetura temporal inválida: {arch!r}. Aceitas: {VALID_TEMPORAL_ARCHS}."
        )
    if epochs < 1:
        raise ValueError(f"epochs deve ser >= 1; recebido {epochs}.")
    if batch_size < 1:
        raise ValueError(f"batch_size deve ser >= 1; recebido {batch_size}.")
    if patience < 1:
        raise ValueError(f"patience deve ser >= 1; recebido {patience}.")

    _validate_checkpoints_dir_outside_mlruns(checkpoints_dir)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # RNF01: fixa seeds antes de instanciar cada modelo (independência de ordem em --compare)
    set_seed(seed)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    train_loader = DataLoader(
        prepared.train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        prepared.val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    model = build_temporal_model(
        arch,
        input_dim=prepared.train_dataset.input_dim,
        num_classes=NUM_BEHAVIOR_CLASSES,
        **(model_kwargs or {}),
    ).to(device)
    num_parameters = count_trainable_parameters(model)

    criterion = nn.CrossEntropyLoss(
        weight=prepared.class_weights.to(device=device, dtype=torch.float32),
        label_smoothing=float(label_smoothing),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(epochs)),
    )

    checkpoint_path = checkpoints_dir / f"behavior_{arch}_seed{seed}_best.pt"
    val_predictions_path = outputs_dir / f"val_predictions_{arch}_seed{seed}.parquet"

    run_params: dict[str, Any] = {
        "arch": arch,
        "window_size": int(window_size),
        "window_stride": int(window_stride),
        "min_valid_frames": int(min_valid_frames),
        "fps": float(fps),
        "use_kinematics": bool(use_kinematics),
        "class_weights_mode": str(class_weights_mode),
        "label_smoothing": float(label_smoothing),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "batch_size": int(batch_size),
        "epochs": int(epochs),
        "patience": int(patience),
        "num_parameters": int(num_parameters),
        "extraction_mode": prepared.extraction_mode,
        "train_windows": len(prepared.train_windows),
        "val_windows": len(prepared.val_windows),
        "checkpoint_path": str(checkpoint_path),
    }

    run_cm: AbstractContextManager[Any]
    if log_mlflow:
        run_cm = start_experiment_run(
            experiment_name=experiment_name,
            run_name=f"behavior_{arch}_seed{seed}",
            seed=seed,
            split="val",
            params=run_params,
            tags={
                "stage": "temporal_behavior",
                "arch": arch,
                "extraction_mode": prepared.extraction_mode,
                "checkpoint_path": str(checkpoint_path),
            },
            tracking_uri=tracking_uri,
        )
    else:
        run_cm = nullcontext(None)

    start_time = time.perf_counter()
    best_val_f1_macro = -1.0
    best_epoch = 1
    best_metrics: dict[str, Any] | None = None
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    mlflow_run_id: str | None = None
    history: list[dict[str, float | int]] = []

    with run_cm as run:
        mlflow_mod = _get_mlflow() if log_mlflow else None
        if run is not None and hasattr(run, "info"):
            mlflow_run_id = str(run.info.run_id)

        for epoch in range(1, int(epochs) + 1):
            model.train()
            running_loss = 0.0
            seen_samples = 0

            for x, valid_mask, targets, _ in train_loader:
                x = x.to(device=device, dtype=torch.float32)
                valid_mask = valid_mask.to(device=device, dtype=torch.bool)
                targets = targets.to(device=device, dtype=torch.long)

                optimizer.zero_grad(set_to_none=True)
                logits = model(x, valid_mask)
                loss = criterion(logits, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=float(grad_clip_norm),
                )
                optimizer.step()

                bsz = int(targets.shape[0])
                running_loss += float(loss.item()) * bsz
                seen_samples += bsz

            scheduler.step()
            train_loss = running_loss / max(1, seen_samples)

            val_loss, val_metrics, _ = _evaluate_validation(
                model,
                val_loader,
                criterion,
                device,
            )
            epoch_record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_f1_macro": float(val_metrics["f1_macro"]),
                "val_f1_macro_all": float(val_metrics["f1_macro_all_classes"]),
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_f1_weighted": float(val_metrics["f1_weighted"]),
            }
            history.append(epoch_record)

            # ADR-0008: log estritamente por época (nunca por batch)
            if mlflow_mod is not None:
                mlflow_mod.log_metrics(
                    {
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_f1_macro": float(val_metrics["f1_macro"]),
                        "val_f1_macro_all": float(val_metrics["f1_macro_all_classes"]),
                        "val_accuracy": float(val_metrics["accuracy"]),
                        "val_f1_weighted": float(val_metrics["f1_weighted"]),
                    },
                    step=epoch,
                )

            current_f1 = float(val_metrics["f1_macro"])
            if best_state_dict is None or current_f1 > best_val_f1_macro:
                best_val_f1_macro = current_f1
                best_epoch = epoch
                best_metrics = val_metrics
                best_state_dict = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    break

        train_time_sec = float(time.perf_counter() - start_time)

        assert best_state_dict is not None
        model.load_state_dict(best_state_dict)
        model.to(device)

        # Recalcula predições finais na validação usando os pesos do melhor checkpoint
        final_val_loss, final_val_metrics, final_pred_rows = _evaluate_validation(
            model,
            val_loader,
            criterion,
            device,
        )
        best_metrics = final_val_metrics

        save_temporal_checkpoint(
            checkpoint_path,
            model,
            feature_dim=prepared.feature_dim,
            use_kinematics=use_kinematics,
            kinematics_cols=KINEMATICS_COLUMNS,
            kinematics_mean=(
                None if prepared.kinematics_stats is None else prepared.kinematics_stats.mean
            ),
            kinematics_std=(
                None if prepared.kinematics_stats is None else prepared.kinematics_stats.std
            ),
            window_size=window_size,
            window_stride=window_stride,
            min_valid_frames=min_valid_frames,
            fps=fps,
            class_names=CANONICAL_BEHAVIORS,
            extraction_mode=prepared.extraction_mode,
            seed=seed,
            best_epoch=best_epoch,
            val_metrics=best_metrics,
        )

        _export_val_predictions_parquet(
            val_predictions_path,
            prepared.val_windows,
            final_pred_rows,
        )

        if mlflow_mod is not None:
            summary_metrics: dict[str, float] = {
                "best_val_f1_macro": float(best_metrics["f1_macro"]),
                "best_val_f1_macro_all": float(best_metrics["f1_macro_all_classes"]),
                "best_epoch": float(best_epoch),
                "train_time_sec": train_time_sec,
            }
            for behavior in CANONICAL_BEHAVIORS:
                summary_metrics[f"val_f1_{behavior}"] = float(
                    best_metrics["f1_per_class"][behavior]
                )
            mlflow_mod.log_metrics(summary_metrics)

    return {
        "arch": arch,
        "seed": int(seed),
        "num_parameters": int(num_parameters),
        "best_epoch": int(best_epoch),
        "epochs_ran": len(history),
        "train_time_sec": round(train_time_sec, 4),
        "final_val_loss": float(final_val_loss),
        "val_metrics": best_metrics,
        "checkpoint_path": str(checkpoint_path),
        "val_predictions_path": str(val_predictions_path),
        "mlflow_run_id": mlflow_run_id,
        "extraction_mode": prepared.extraction_mode,
        "train_windows": len(prepared.train_windows),
        "val_windows": len(prepared.val_windows),
    }


def train_temporal_model(
    features_dir: Path | str,
    *,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    arch: str = "gru",
    window_size: int = DEFAULT_WINDOW_SIZE,
    window_stride: int = DEFAULT_WINDOW_STRIDE,
    min_valid_frames: int = DEFAULT_MIN_VALID_FRAMES,
    fps: float = DEFAULT_FPS,
    use_kinematics: bool = True,
    class_weights_mode: str = "sqrt_inv",
    label_smoothing: float = 0.05,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    grad_clip_norm: float = 1.0,
    batch_size: int = 128,
    epochs: int = 40,
    patience: int = 10,
    seed: int = 42,
    train_split: str = "train",
    val_split: str = "val",
    checkpoints_dir: Path | str = DEFAULT_CHECKPOINTS_DIR,
    outputs_dir: Path | str = DEFAULT_OUTPUTS_DIR,
    log_mlflow: bool = False,
    tracking_uri: str | None = None,
    experiment_name: str = EXPERIMENT_MODULO_B,
    device: str | torch.device | None = None,
    model_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Treina um único modelo temporal (GRU, LSTM ou Transformer) sobre ``train``/``val``."""
    _ensure_no_test_split(train_split, val_split)
    ckpt_dir = Path(checkpoints_dir)
    out_dir = Path(outputs_dir)
    _validate_checkpoints_dir_outside_mlruns(ckpt_dir)

    prepared = _prepare_temporal_datasets(
        features_dir=features_dir,
        splits_dir=splits_dir,
        train_split=train_split,
        val_split=val_split,
        window_size=window_size,
        window_stride=window_stride,
        min_valid_frames=min_valid_frames,
        use_kinematics=use_kinematics,
        class_weights_mode=class_weights_mode,
    )
    return _train_single_from_prepared(
        prepared,
        arch=arch,
        window_size=window_size,
        window_stride=window_stride,
        min_valid_frames=min_valid_frames,
        fps=fps,
        use_kinematics=use_kinematics,
        class_weights_mode=class_weights_mode,
        label_smoothing=label_smoothing,
        lr=lr,
        weight_decay=weight_decay,
        grad_clip_norm=grad_clip_norm,
        batch_size=batch_size,
        epochs=epochs,
        patience=patience,
        seed=seed,
        checkpoints_dir=ckpt_dir,
        outputs_dir=out_dir,
        log_mlflow=log_mlflow,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        device=_resolve_device(device),
        model_kwargs=model_kwargs,
    )


def _render_comparison_markdown(comparison: dict[str, Any]) -> str:
    """Gera relatório Markdown comparativo de validação (global + por comportamento)."""
    config = comparison["config"]
    models: dict[str, dict[str, Any]] = comparison["models"]
    arch_order = list(models.keys())

    first_metrics = models[arch_order[0]]["val_metrics"]
    zero_support: list[str] = list(first_metrics["zero_support_classes"])
    present_count = int(first_metrics["num_present_classes"])

    lines: list[str] = [
        "# Comparação de Classificadores Temporais na Validação (Módulo B — CVB)",
        "",
        (
            f"- **Seed:** `{config['seed']}` | "
            f"**Janela:** `{config['window_size']}` frames (stride `{config['window_stride']}`, "
            f"mín. `{config['min_valid_frames']}`, `{config['fps']} fps`) | "
            f"**Cinemática:** `{config['use_kinematics']}` | "
            f"**Modo de extração:** `{config['extraction_mode']}`"
        ),
        "",
        "## Métricas Globais na Validação",
        "",
        (
            "| Arquitetura | Parâmetros | Melhor Época | F1-macro (presentes) | "
            "F1-macro (10 classes) | Acurácia | F1-weighted | Tempo (s) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for arch in arch_order:
        res = models[arch]
        m = res["val_metrics"]
        lines.append(
            f"| `{arch}` | {res['num_parameters']:,} | {res['best_epoch']} | "
            f"{m['f1_macro']:.4f} | {m['f1_macro_all_classes']:.4f} | "
            f"{m['accuracy']:.4f} | {m['f1_weighted']:.4f} | {res['train_time_sec']:.2f} |"
        )

    lines.append("")
    if zero_support:
        zero_list = ", ".join(f"`{cls}`" for cls in zero_support)
        lines.append(
            f"> **Nota (ADR-0012):** `F1-macro (presentes)` é calculado sobre as "
            f"**{present_count}** classes com `support > 0` em `val`. "
            f"Classes com suporte zero em `val`: {zero_list}."
        )
    else:
        lines.append(
            f"> **Nota (ADR-0012):** Todas as **{present_count}** classes canônicas "
            "possuem `support > 0` em `val`."
        )

    lines.extend(["", "## F1 e Suporte por Comportamento (Validação)", ""])
    header_cols = ["Comportamento", "Suporte (`val`)"] + [f"F1 `{arch}`" for arch in arch_order]
    sep_cols = ["---", "---:"] + ["---:" for _ in arch_order]
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("| " + " | ".join(sep_cols) + " |")

    for behavior in CANONICAL_BEHAVIORS:
        support = int(first_metrics["support_per_class"][behavior])
        f1_cells = [
            f"{models[arch]['val_metrics']['f1_per_class'][behavior]:.4f}" for arch in arch_order
        ]
        lines.append(f"| `{behavior}` | {support} | " + " | ".join(f1_cells) + " |")

    lines.append("")
    return "\n".join(lines)


def compare_temporal_models(
    features_dir: Path | str,
    *,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    archs: Sequence[str] = ("gru", "transformer"),
    window_size: int = DEFAULT_WINDOW_SIZE,
    window_stride: int = DEFAULT_WINDOW_STRIDE,
    min_valid_frames: int = DEFAULT_MIN_VALID_FRAMES,
    fps: float = DEFAULT_FPS,
    use_kinematics: bool = True,
    class_weights_mode: str = "sqrt_inv",
    label_smoothing: float = 0.05,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    grad_clip_norm: float = 1.0,
    batch_size: int = 128,
    epochs: int = 40,
    patience: int = 10,
    seed: int = 42,
    train_split: str = "train",
    val_split: str = "val",
    checkpoints_dir: Path | str = DEFAULT_CHECKPOINTS_DIR,
    outputs_dir: Path | str = DEFAULT_OUTPUTS_DIR,
    log_mlflow: bool = False,
    tracking_uri: str | None = None,
    experiment_name: str = EXPERIMENT_MODULO_B,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Executa comparação justa entre arquiteturas sobre exatamente os mesmos splits/janelas."""
    _ensure_no_test_split(train_split, val_split)

    arch_list = [str(a) for a in archs]
    if not arch_list:
        raise ValueError("archs não pode ser vazio.")
    for arch in arch_list:
        if arch not in VALID_TEMPORAL_ARCHS:
            raise ValueError(
                f"Arquitetura temporal inválida em archs: {arch!r}. "
                f"Aceitas: {VALID_TEMPORAL_ARCHS}."
            )

    ckpt_dir = Path(checkpoints_dir)
    out_dir = Path(outputs_dir)
    _validate_checkpoints_dir_outside_mlruns(ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prepared = _prepare_temporal_datasets(
        features_dir=features_dir,
        splits_dir=splits_dir,
        train_split=train_split,
        val_split=val_split,
        window_size=window_size,
        window_stride=window_stride,
        min_valid_frames=min_valid_frames,
        use_kinematics=use_kinematics,
        class_weights_mode=class_weights_mode,
    )
    resolved_device = _resolve_device(device)

    model_results: dict[str, dict[str, Any]] = {}
    for arch in arch_list:
        model_results[arch] = _train_single_from_prepared(
            prepared,
            arch=arch,
            window_size=window_size,
            window_stride=window_stride,
            min_valid_frames=min_valid_frames,
            fps=fps,
            use_kinematics=use_kinematics,
            class_weights_mode=class_weights_mode,
            label_smoothing=label_smoothing,
            lr=lr,
            weight_decay=weight_decay,
            grad_clip_norm=grad_clip_norm,
            batch_size=batch_size,
            epochs=epochs,
            patience=patience,
            seed=seed,
            checkpoints_dir=ckpt_dir,
            outputs_dir=out_dir,
            log_mlflow=log_mlflow,
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            device=resolved_device,
        )

    best_arch = max(
        arch_list,
        key=lambda a: float(model_results[a]["val_metrics"]["f1_macro"]),
    )
    comparison: dict[str, Any] = {
        "config": {
            "archs": arch_list,
            "window_size": int(window_size),
            "window_stride": int(window_stride),
            "min_valid_frames": int(min_valid_frames),
            "fps": float(fps),
            "use_kinematics": bool(use_kinematics),
            "class_weights_mode": str(class_weights_mode),
            "label_smoothing": float(label_smoothing),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "grad_clip_norm": float(grad_clip_norm),
            "batch_size": int(batch_size),
            "epochs": int(epochs),
            "patience": int(patience),
            "seed": int(seed),
            "train_split": train_split,
            "val_split": val_split,
            "extraction_mode": prepared.extraction_mode,
            "feature_dim": prepared.feature_dim,
            "input_dim": prepared.train_dataset.input_dim,
            "train_windows": len(prepared.train_windows),
            "val_windows": len(prepared.val_windows),
        },
        "best_arch_on_val": best_arch,
        "models": model_results,
    }

    summary_json_path = out_dir / "comparison_val_summary.json"
    summary_md_path = out_dir / "comparison_val_table.md"
    summary_json_path.write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    summary_md_path.write_text(
        _render_comparison_markdown(comparison),
        encoding="utf-8",
    )
    return comparison


def build_arg_parser() -> argparse.ArgumentParser:
    """Constrói o parser de argumentos da CLI ``python -m train.train_behavior_temporal``."""
    parser = argparse.ArgumentParser(
        description=(
            "Treino e comparação justa na validação dos classificadores temporais "
            "de comportamento bovino (Módulo B — CVB)."
        )
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        required=True,
        help="Diretório com <split>_features.npy, <split>_tracks.parquet e manifesto.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help="Diretório dos CSVs congelados de split do CVB (RNF02).",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=DEFAULT_CHECKPOINTS_DIR,
        help="Diretório de saída dos checkpoints .pt (sempre fora de mlruns/).",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=DEFAULT_OUTPUTS_DIR,
        help="Diretório de saída das predições .parquet e tabelas comparativas.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="gru",
        choices=list(VALID_TEMPORAL_ARCHS),
        help="Arquitetura para treino individual (ignorada quando --compare está ativo).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Executa comparação justa em validação entre as arquiteturas de --archs.",
    )
    parser.add_argument(
        "--archs",
        nargs="+",
        default=["gru", "transformer"],
        choices=list(VALID_TEMPORAL_ARCHS),
        help="Lista de arquiteturas para --compare.",
    )
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--window-stride", type=int, default=DEFAULT_WINDOW_STRIDE)
    parser.add_argument("--min-valid-frames", type=int, default=DEFAULT_MIN_VALID_FRAMES)
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument(
        "--no-kinematics",
        action="store_true",
        help="Desativa concatenação das 9 features cinemáticas (usa apenas embeddings visuais).",
    )
    parser.add_argument(
        "--class-weights",
        type=str,
        default="sqrt_inv",
        choices=list(VALID_CLASS_WEIGHT_MODES),
        help="Estratégia de ponderação de classes na CrossEntropyLoss.",
    )
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument("--val-split", type=str, default="val")
    parser.add_argument("--log-mlflow", action="store_true")
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--experiment-name", type=str, default=EXPERIMENT_MODULO_B)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada da CLI de treino e comparação temporal do Módulo B."""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    _ensure_no_test_split(args.train_split, args.val_split)
    use_kinematics = not bool(args.no_kinematics)

    if args.compare:
        comparison = compare_temporal_models(
            features_dir=args.features_dir,
            splits_dir=args.splits_dir,
            archs=args.archs,
            window_size=args.window_size,
            window_stride=args.window_stride,
            min_valid_frames=args.min_valid_frames,
            fps=args.fps,
            use_kinematics=use_kinematics,
            class_weights_mode=args.class_weights,
            label_smoothing=args.label_smoothing,
            lr=args.lr,
            weight_decay=args.weight_decay,
            grad_clip_norm=args.grad_clip_norm,
            batch_size=args.batch_size,
            epochs=args.epochs,
            patience=args.patience,
            seed=args.seed,
            train_split=args.train_split,
            val_split=args.val_split,
            checkpoints_dir=args.checkpoints_dir,
            outputs_dir=args.outputs_dir,
            log_mlflow=args.log_mlflow,
            tracking_uri=args.tracking_uri,
            experiment_name=args.experiment_name,
        )
        print(f"Comparação concluída. Melhor arquitetura em val: {comparison['best_arch_on_val']}")
    else:
        summary = train_temporal_model(
            features_dir=args.features_dir,
            splits_dir=args.splits_dir,
            arch=args.arch,
            window_size=args.window_size,
            window_stride=args.window_stride,
            min_valid_frames=args.min_valid_frames,
            fps=args.fps,
            use_kinematics=use_kinematics,
            class_weights_mode=args.class_weights,
            label_smoothing=args.label_smoothing,
            lr=args.lr,
            weight_decay=args.weight_decay,
            grad_clip_norm=args.grad_clip_norm,
            batch_size=args.batch_size,
            epochs=args.epochs,
            patience=args.patience,
            seed=args.seed,
            train_split=args.train_split,
            val_split=args.val_split,
            checkpoints_dir=args.checkpoints_dir,
            outputs_dir=args.outputs_dir,
            log_mlflow=args.log_mlflow,
            tracking_uri=args.tracking_uri,
            experiment_name=args.experiment_name,
        )
        print(
            f"Treino concluído ({summary['arch']}): "
            f"best_epoch={summary['best_epoch']}, "
            f"val_f1_macro={summary['val_metrics']['f1_macro']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
