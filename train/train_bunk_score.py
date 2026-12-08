"""Treino reprodutível, avaliação comparativa na validação e rastreamento MLflow (Módulo A)."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from numbers import Integral
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from data.fbsi_dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_SDSU_CLASSES,
    SDSU_SCORES,
    FBSIDataset,
    compute_class_weights,
    index_to_score,
)
from data.splits import DEFAULT_SPLITS_DIR
from models.bunk_score import (
    DEFAULT_BACKBONE,
    VALID_MODES,
    BunkScoreModel,
    compute_bunk_score_loss,
    decode_predictions,
    save_bunk_score_checkpoint,
)
from train.seed import set_seed
from train.tracking import EXPERIMENT_MODULO_A, start_experiment_run

VAL_F1_MACRO_GATE: float = 0.85
DEFAULT_CHECKPOINTS_DIR = Path("checkpoints/modulo_a")
DEFAULT_OUTPUT_DIR = Path("outputs/modulo_a")
PREDICTIONS_CSV_COLUMNS: tuple[str, ...] = (
    "name_id",
    "farm",
    "true_score",
    "pred_score",
    "confidence",
    "prob_0.0",
    "prob_0.5",
    "prob_1.0",
    "prob_2.0",
    "prob_3.0",
    "prob_4.0",
)
VALID_CLASS_WEIGHTS_MODES: tuple[str, ...] = ("balanced", "none")
_CLASS_LABELS = list(range(NUM_SDSU_CLASSES))


def _validate_class_indices(values: Sequence[int], name: str) -> list[int]:
    validated: list[int] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, Integral):
            raise ValueError(f"Índice inválido em {name}: {item!r}. Esperado inteiro em 0..5.")
        idx = int(item)
        if idx < 0 or idx >= NUM_SDSU_CLASSES:
            raise ValueError(
                f"Índice fora do intervalo 0..{NUM_SDSU_CLASSES - 1} em {name}: {idx}."
            )
        validated.append(idx)
    return validated


def compute_bunk_score_metrics(
    y_true_indices: Sequence[int],
    y_pred_indices: Sequence[int],
    farms: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Calcula métricas determinísticas do Módulo A (acurácia, F1-macro, MAE ordinal e fazenda)."""
    if len(y_true_indices) == 0 or len(y_pred_indices) == 0:
        raise ValueError("y_true_indices e y_pred_indices não podem ser vazios.")
    if len(y_true_indices) != len(y_pred_indices):
        raise ValueError(
            "y_true_indices e y_pred_indices devem ter o mesmo tamanho; "
            f"recebido {len(y_true_indices)} e {len(y_pred_indices)}."
        )
    if farms is not None and len(farms) != len(y_true_indices):
        raise ValueError(
            f"farms deve ter o mesmo tamanho que y_true_indices ({len(y_true_indices)}); "
            f"recebido {len(farms)}."
        )

    y_true = _validate_class_indices(y_true_indices, "y_true_indices")
    y_pred = _validate_class_indices(y_pred_indices, "y_pred_indices")

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    f1_macro = float(
        f1_score(
            y_true_arr,
            y_pred_arr,
            labels=_CLASS_LABELS,
            average="macro",
            zero_division=0,
        )
    )
    mae_ordinal = float(np.mean(np.abs(y_true_arr - y_pred_arr)))

    per_class_scores = f1_score(
        y_true_arr,
        y_pred_arr,
        labels=_CLASS_LABELS,
        average=None,
        zero_division=0,
    )
    f1_per_class = {
        f"{score:.1f}": float(val) for score, val in zip(SDSU_SCORES, per_class_scores, strict=True)
    }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=_CLASS_LABELS)
    cm_list = [[int(cell) for cell in row] for row in cm.tolist()]

    per_farm: dict[str, dict[str, Any]] = {}
    if farms is not None:
        farms_arr = np.asarray([int(f) for f in farms], dtype=np.int64)
        for farm_id in sorted(int(f) for f in np.unique(farms_arr)):
            mask = farms_arr == farm_id
            farm_true = y_true_arr[mask]
            farm_pred = y_pred_arr[mask]
            per_farm[str(farm_id)] = {
                "count": int(mask.sum()),
                "accuracy": float(np.mean(farm_true == farm_pred)),
                "mae_ordinal": float(np.mean(np.abs(farm_true - farm_pred))),
            }

    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "mae_ordinal": mae_ordinal,
        "f1_per_class": f1_per_class,
        "confusion_matrix": cm_list,
        "per_farm": per_farm,
    }


def _ensure_no_test_split(train_split: str, val_split: str) -> None:
    """Bloqueia qualquer uso do split 'test' ou combinação fora de ('train', 'val') (RNF02)."""
    if train_split == "test" or val_split == "test":
        raise ValueError(
            "Uso do split 'test' é proibido durante treino, tuning ou seleção de modelo (RNF02)."
        )
    if train_split != "train" or val_split != "val":
        raise ValueError(
            f"Splits inválidos para treino/validação (RNF02): train_split={train_split!r}, "
            f"val_split={val_split!r}. Utilize exclusivamente 'train' e 'val'."
        )


@dataclass
class TrainConfig:
    """Configuração de treino e validação do classificador de escore de cocho (Módulo A)."""

    fbsi_dir: Path | str
    splits_dir: Path | str = DEFAULT_SPLITS_DIR
    backbone: str = DEFAULT_BACKBONE
    mode: str = "multiclass"
    pretrained: bool = True
    image_size: int = 224
    epochs: int = 30
    batch_size: int = 32
    lr: float = 3e-4
    backbone_lr: float | None = None
    weight_decay: float = 1e-2
    class_weights_mode: str = "balanced"
    dropout: float = 0.0
    seed: int = 42
    num_workers: int = 0
    checkpoints_dir: Path | str = DEFAULT_CHECKPOINTS_DIR
    output_dir: Path | str = DEFAULT_OUTPUT_DIR
    run_name: str | None = None
    tracking_uri: str | None = None
    device: str | None = None
    train_split: str = "train"
    val_split: str = "val"


def _build_optimizer(model: BunkScoreModel, cfg: TrainConfig) -> AdamW:
    if cfg.backbone_lr is not None:
        param_groups = [
            {"params": model.backbone.parameters(), "lr": cfg.backbone_lr},
            {"params": model.head.parameters(), "lr": cfg.lr},
        ]
        return AdamW(param_groups, weight_decay=cfg.weight_decay)
    return AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def _train_one_epoch(
    model: BunkScoreModel,
    loader: DataLoader[dict[str, Any]],
    optimizer: AdamW,
    *,
    mode: str,
    class_weights: torch.Tensor | None,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    use_amp = scaler is not None

    for batch in loader:
        images = batch["image"].to(device=device, non_blocking=(device.type == "cuda"))
        targets = batch["target"].to(
            device=device, dtype=torch.long, non_blocking=(device.type == "cuda")
        )

        optimizer.zero_grad(set_to_none=True)
        amp_ctx = torch.amp.autocast("cuda") if use_amp else contextlib.nullcontext()
        with amp_ctx:
            logits = model(images)
            loss = compute_bunk_score_loss(logits, targets, mode=mode, class_weights=class_weights)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        batch_size = int(targets.size(0))
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


def _evaluate_validation(
    model: BunkScoreModel,
    loader: DataLoader[dict[str, Any]],
    *,
    mode: str,
    class_weights: torch.Tensor | None,
    device: torch.device,
) -> tuple[float, dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0

    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    farms_all: list[int] = []
    prediction_rows: list[dict[str, Any]] = []

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device=device, non_blocking=(device.type == "cuda"))
            targets = batch["target"].to(
                device=device, dtype=torch.long, non_blocking=(device.type == "cuda")
            )

            logits = model(images)
            loss = compute_bunk_score_loss(logits, targets, mode=mode, class_weights=class_weights)
            pred_indices, confidences, probs = decode_predictions(logits, mode=mode)

            batch_size = int(targets.size(0))
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            targets_cpu = targets.detach().cpu().tolist()
            preds_cpu = pred_indices.detach().cpu().tolist()
            confs_cpu = confidences.detach().cpu().tolist()
            probs_cpu = probs.detach().cpu().tolist()
            scores_cpu = [float(s) for s in batch["score"].tolist()]
            farms_cpu = [int(f) for f in batch["farm"].tolist()]
            name_ids = [str(n) for n in batch["name_id"]]

            y_true_all.extend(int(t) for t in targets_cpu)
            y_pred_all.extend(int(p) for p in preds_cpu)
            farms_all.extend(farms_cpu)

            for name_id, farm, true_score, pred_idx, conf, prob_row in zip(
                name_ids,
                farms_cpu,
                scores_cpu,
                preds_cpu,
                confs_cpu,
                probs_cpu,
                strict=True,
            ):
                row: dict[str, Any] = {
                    "name_id": name_id,
                    "farm": farm,
                    "true_score": true_score,
                    "pred_score": index_to_score(int(pred_idx)),
                    "confidence": float(conf),
                }
                for score, prob in zip(SDSU_SCORES, prob_row, strict=True):
                    row[f"prob_{score:.1f}"] = float(prob)
                prediction_rows.append(row)

    val_loss = total_loss / max(total_samples, 1)
    metrics = compute_bunk_score_metrics(y_true_all, y_pred_all, farms=farms_all)
    return val_loss, metrics, prediction_rows


def _is_better_epoch(
    val_f1: float,
    val_mae: float,
    best_epoch: int,
    best_f1: float,
    best_mae: float,
) -> bool:
    if best_epoch == 0:
        return True
    return (val_f1 > best_f1) or (val_f1 == best_f1 and val_mae < best_mae)


def train_and_validate(config: TrainConfig | None = None, **kwargs: Any) -> dict[str, Any]:
    """Executa treino reprodutível em ``train`` e seleção de melhor época em ``val`` com MLflow."""
    if config is None:
        cfg = TrainConfig(**kwargs)
    elif kwargs:
        cfg = replace(config, **kwargs)
    else:
        cfg = config

    _ensure_no_test_split(cfg.train_split, cfg.val_split)

    if cfg.mode not in VALID_MODES:
        raise ValueError(
            f"Modo inválido: {cfg.mode!r}. Modos suportados: {', '.join(VALID_MODES)}."
        )
    if cfg.class_weights_mode not in VALID_CLASS_WEIGHTS_MODES:
        raise ValueError(
            f"class_weights_mode inválido: {cfg.class_weights_mode!r}. "
            f"Valores aceitos: {', '.join(VALID_CLASS_WEIGHTS_MODES)}."
        )
    if cfg.epochs < 1:
        raise ValueError(f"epochs deve ser >= 1; recebido {cfg.epochs}.")
    if cfg.batch_size < 1:
        raise ValueError(f"batch_size deve ser >= 1; recebido {cfg.batch_size}.")

    set_seed(cfg.seed)

    device = (
        torch.device(cfg.device)
        if cfg.device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    train_dataset = FBSIDataset(
        fbsi_dir=cfg.fbsi_dir,
        split=cfg.train_split,
        splits_dir=cfg.splits_dir,
        allow_test=False,
        image_size=cfg.image_size,
    )
    val_dataset = FBSIDataset(
        fbsi_dir=cfg.fbsi_dir,
        split=cfg.val_split,
        splits_dir=cfg.splits_dir,
        allow_test=False,
        image_size=cfg.image_size,
    )

    class_weights = (
        compute_class_weights(train_dataset.targets)
        if cfg.class_weights_mode == "balanced"
        else None
    )

    train_generator = torch.Generator().manual_seed(cfg.seed)
    drop_last = len(train_dataset) > cfg.batch_size and (len(train_dataset) % cfg.batch_size == 1)
    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=drop_last,
        generator=train_generator,
    )
    val_loader: DataLoader[dict[str, Any]] = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = BunkScoreModel(
        backbone=cfg.backbone,
        mode=cfg.mode,
        pretrained=cfg.pretrained,
        dropout=cfg.dropout,
    ).to(device)
    optimizer = _build_optimizer(model, cfg)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    resolved_run_name = cfg.run_name or f"{cfg.backbone}_{cfg.mode}_seed{cfg.seed}"
    checkpoint_path = Path(cfg.checkpoints_dir) / f"{resolved_run_name}_best.pt"
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_csv_path = output_dir / f"val_predictions_{cfg.mode}.csv"

    mlflow_params: dict[str, Any] = {
        "backbone": cfg.backbone,
        "mode": cfg.mode,
        "pretrained": cfg.pretrained,
        "image_size": cfg.image_size,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "backbone_lr": cfg.backbone_lr if cfg.backbone_lr is not None else cfg.lr,
        "weight_decay": cfg.weight_decay,
        "class_weights_mode": cfg.class_weights_mode,
        "dropout": cfg.dropout,
        "seed": cfg.seed,
        "device": str(device),
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
    }
    mlflow_tags = {
        "backbone": cfg.backbone,
        "mode": cfg.mode,
        "checkpoint_path": str(checkpoint_path),
    }

    best_epoch = 0
    best_f1 = -1.0
    best_mae = float("inf")
    best_metrics: dict[str, Any] = {}
    best_prediction_rows: list[dict[str, Any]] = []
    history: list[dict[str, float | int]] = []

    if cfg.tracking_uri is None or cfg.tracking_uri.startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

    with start_experiment_run(
        EXPERIMENT_MODULO_A,
        run_name=resolved_run_name,
        seed=cfg.seed,
        split="val",
        params=mlflow_params,
        tags=mlflow_tags,
        tracking_uri=cfg.tracking_uri,
    ) as run:
        run_id = str(run.info.run_id)
        for epoch in range(1, cfg.epochs + 1):
            train_loss = _train_one_epoch(
                model,
                train_loader,
                optimizer,
                mode=cfg.mode,
                class_weights=class_weights,
                device=device,
                scaler=scaler,
            )
            scheduler.step()

            val_loss, val_metrics, val_rows = _evaluate_validation(
                model,
                val_loader,
                mode=cfg.mode,
                class_weights=class_weights,
                device=device,
            )

            epoch_record: dict[str, float | int] = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_f1_macro": val_metrics["f1_macro"],
                "val_mae_ordinal": val_metrics["mae_ordinal"],
            }
            history.append(epoch_record)

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_f1_macro": val_metrics["f1_macro"],
                    "val_mae_ordinal": val_metrics["mae_ordinal"],
                },
                step=epoch,
            )

            if _is_better_epoch(
                val_metrics["f1_macro"],
                val_metrics["mae_ordinal"],
                best_epoch,
                best_f1,
                best_mae,
            ):
                best_epoch = epoch
                best_f1 = float(val_metrics["f1_macro"])
                best_mae = float(val_metrics["mae_ordinal"])
                best_metrics = val_metrics
                best_prediction_rows = val_rows

                save_bunk_score_checkpoint(
                    checkpoint_path,
                    model,
                    image_size=cfg.image_size,
                    seed=cfg.seed,
                    best_epoch=best_epoch,
                    val_metrics={
                        "val_loss": val_loss,
                        "accuracy": val_metrics["accuracy"],
                        "f1_macro": val_metrics["f1_macro"],
                        "mae_ordinal": val_metrics["mae_ordinal"],
                    },
                    normalize_mean=IMAGENET_MEAN,
                    normalize_std=IMAGENET_STD,
                    extra_metadata={"run_id": run_id, "run_name": resolved_run_name},
                )

    pred_df = pd.DataFrame(best_prediction_rows, columns=list(PREDICTIONS_CSV_COLUMNS))
    pred_df.to_csv(predictions_csv_path, index=False, lineterminator="\n")

    return {
        "mode": cfg.mode,
        "backbone": cfg.backbone,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "history": history,
        "checkpoint_path": str(checkpoint_path),
        "predictions_csv_path": str(predictions_csv_path),
        "run_id": run_id,
    }


def _build_diagnostic_note(
    best_mode: str,
    best_metrics: dict[str, Any],
    f1_gate: float,
    gate_passed: bool,
) -> str:
    best_f1 = float(best_metrics["f1_macro"])
    best_mae = float(best_metrics["mae_ordinal"])
    if gate_passed:
        return (
            f"Critério do épico atendido: a abordagem '{best_mode}' atingiu "
            f"val_f1_macro={best_f1:.4f} (>= {f1_gate:.2f}) com MAE ordinal={best_mae:.4f} "
            "degraus na validação."
        )

    f1_per_class: dict[str, float] = best_metrics.get("f1_per_class", {})
    weakest_classes = sorted(f1_per_class.items(), key=lambda kv: kv[1])[:3]
    weak_cls_str = ", ".join(f"escore {cls} (F1={val:.3f})" for cls, val in weakest_classes)

    per_farm: dict[str, dict[str, Any]] = best_metrics.get("per_farm", {})
    worst_farms = sorted(
        per_farm.items(),
        key=lambda kv: (float(kv[1]["accuracy"]), -float(kv[1]["mae_ordinal"])),
    )[:2]
    worst_farms_str = ", ".join(
        f"fazenda {fid} (acc={info['accuracy']:.3f}, MAE={info['mae_ordinal']:.3f})"
        for fid, info in worst_farms
    )

    parts = [
        f"Critério do épico NÃO atingido: melhor abordagem '{best_mode}' obteve "
        f"val_f1_macro={best_f1:.4f} (< {f1_gate:.2f}; MAE ordinal={best_mae:.4f} degraus)."
    ]
    if weak_cls_str:
        parts.append(f"Classes com menor F1 (possível desbalanceamento): {weak_cls_str}.")
    if worst_farms_str:
        parts.append(
            f"Piores fazendas na validação (limitação inter-fazenda da ADR-0001): "
            f"{worst_farms_str}."
        )
    return " ".join(parts)


def build_comparison_summary(
    results_by_mode: dict[str, dict[str, Any]],
    f1_gate: float = VAL_F1_MACRO_GATE,
) -> dict[str, Any]:
    """Consolida comparação lado a lado, seleciona o melhor modelo e avalia o gate de F1-macro."""
    if not results_by_mode:
        raise ValueError("results_by_mode não pode ser vazio.")

    models_summary: dict[str, dict[str, Any]] = {}
    for mode, res in results_by_mode.items():
        metrics = res["best_metrics"]
        models_summary[mode] = {
            "mode": mode,
            "backbone": res.get("backbone", DEFAULT_BACKBONE),
            "best_epoch": int(res["best_epoch"]),
            "accuracy": float(metrics["accuracy"]),
            "f1_macro": float(metrics["f1_macro"]),
            "mae_ordinal": float(metrics["mae_ordinal"]),
            "f1_per_class": dict(metrics["f1_per_class"]),
            "confusion_matrix": metrics["confusion_matrix"],
            "per_farm": dict(metrics.get("per_farm", {})),
            "checkpoint_path": str(res["checkpoint_path"]),
            "predictions_csv_path": str(res["predictions_csv_path"]),
            "run_id": str(res.get("run_id", "")),
        }

    best_mode = max(
        models_summary.keys(),
        key=lambda m: (
            models_summary[m]["f1_macro"],
            -models_summary[m]["mae_ordinal"],
            m,
        ),
    )
    best_entry = models_summary[best_mode]
    best_f1_macro = float(best_entry["f1_macro"])
    best_mae_ordinal = float(best_entry["mae_ordinal"])
    gate_passed = bool(best_f1_macro >= f1_gate)
    diagnostic_note = _build_diagnostic_note(best_mode, best_entry, f1_gate, gate_passed)

    return {
        "models": models_summary,
        "best_mode": best_mode,
        "best_f1_macro": best_f1_macro,
        "best_mae_ordinal": best_mae_ordinal,
        "gate_threshold": float(f1_gate),
        "gate_passed": gate_passed,
        "diagnostic_note": diagnostic_note,
    }


def format_comparison_markdown(summary: dict[str, Any]) -> str:
    """Renderiza relatório comparativo em Markdown (PT-BR) na validação do Módulo A."""
    models: dict[str, dict[str, Any]] = summary["models"]
    ordered_modes = sorted(models.keys())
    best_mode = str(summary["best_mode"])
    best_entry = models[best_mode]
    gate_threshold = float(summary["gate_threshold"])
    gate_status = "Aprovado" if summary["gate_passed"] else "Abaixo do limiar"

    lines: list[str] = [
        "# Comparação na Validação — Módulo A (Leitura de Cocho SDSU)",
        "",
        "## Resumo Comparativo (Split `val`)",
        "",
        "| Abordagem | Acurácia | F1-macro | MAE ordinal (degraus) | Melhor Época | Checkpoint |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]

    for mode in ordered_modes:
        entry = models[mode]
        lines.append(
            f"| `{mode}` | {entry['accuracy']:.4f} | {entry['f1_macro']:.4f} | "
            f"{entry['mae_ordinal']:.4f} | {entry['best_epoch']} | `{entry['checkpoint_path']}` |"
        )

    lines.extend(
        [
            "",
            "## Seleção de Modelo e Critério do Épico",
            "",
            f"- **Modelo selecionado:** `{best_mode}` (backbone `{best_entry['backbone']}`)",
            f"- **Critério (`val_f1_macro >= {gate_threshold:.2f}`):** **{gate_status}** "
            f"(`val_f1_macro = {summary['best_f1_macro']:.4f}`, "
            f"`val_mae_ordinal = {summary['best_mae_ordinal']:.4f}` degraus)",
            f"- **Diagnóstico formal:** {summary['diagnostic_note']}",
            "",
            "## F1 por Classe SDSU",
            "",
            "| Escore SDSU | " + " | ".join(f"`{m}`" for m in ordered_modes) + " |",
            "| --- | " + " | ".join("---:" for _ in ordered_modes) + " |",
        ]
    )

    for score in SDSU_SCORES:
        score_key = f"{score:.1f}"
        vals = " | ".join(
            f"{models[m]['f1_per_class'].get(score_key, 0.0):.4f}" for m in ordered_modes
        )
        lines.append(f"| `{score_key}` | {vals} |")

    lines.extend(
        [
            "",
            f"## Diagnóstico por Fazenda — `{best_mode}` (ADR-0001)",
            "",
        ]
    )

    per_farm: dict[str, dict[str, Any]] = best_entry.get("per_farm", {})
    if per_farm:
        lines.extend(
            [
                "| Fazenda | Amostras | Acurácia | MAE ordinal (degraus) |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for farm_id in sorted(per_farm.keys(), key=int):
            info = per_farm[farm_id]
            lines.append(
                f"| `{farm_id}` | {info['count']} | {info['accuracy']:.4f} | "
                f"{info['mae_ordinal']:.4f} |"
            )
        lines.append("")
    else:
        lines.append("_Sem quebra por fazenda disponível._\n")

    lines.extend(
        [
            "> **Nota (ADR-0001):** O split estratificado do FBSI não garante isolamento total "
            "por fazenda; variações de iluminação, ângulo e distribuição de escores entre fazendas "
            "devem ser consideradas como limitação metodológica na interpretação dos resultados.",
            "",
            "## Artefatos de Predição na Validação (Issue #6)",
            "",
        ]
    )
    for mode in ordered_modes:
        pred_path = models[mode]["predictions_csv_path"]
        lines.append(f"- `{mode}`: `{pred_path}` (consumível pelo motor de alertas da Issue #6)")

    lines.append("")
    return "\n".join(lines)


def compare_approaches(
    *,
    fbsi_dir: Path | str,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    backbone: str = DEFAULT_BACKBONE,
    pretrained: bool = True,
    image_size: int = 224,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-4,
    backbone_lr: float | None = None,
    weight_decay: float = 1e-2,
    class_weights_mode: str = "balanced",
    dropout: float = 0.0,
    seed: int = 42,
    num_workers: int = 0,
    checkpoints_dir: Path | str = DEFAULT_CHECKPOINTS_DIR,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    tracking_uri: str | None = None,
    device: str | None = None,
    train_split: str = "train",
    val_split: str = "val",
    f1_gate: float = VAL_F1_MACRO_GATE,
) -> dict[str, Any]:
    """Treina e compara ``multiclass`` vs ``ordinal`` sob a mesma configuração no split ``val``."""
    _ensure_no_test_split(train_split, val_split)

    results_by_mode: dict[str, dict[str, Any]] = {}
    for mode in VALID_MODES:
        cfg = TrainConfig(
            fbsi_dir=fbsi_dir,
            splits_dir=splits_dir,
            backbone=backbone,
            mode=mode,
            pretrained=pretrained,
            image_size=image_size,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            backbone_lr=backbone_lr,
            weight_decay=weight_decay,
            class_weights_mode=class_weights_mode,
            dropout=dropout,
            seed=seed,
            num_workers=num_workers,
            checkpoints_dir=checkpoints_dir,
            output_dir=output_dir,
            tracking_uri=tracking_uri,
            device=device,
            train_split=train_split,
            val_split=val_split,
        )
        results_by_mode[mode] = train_and_validate(cfg)

    summary = build_comparison_summary(results_by_mode, f1_gate=f1_gate)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "validation_comparison.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md_path = out_dir / "validation_comparison.md"
    md_path.write_text(format_comparison_markdown(summary), encoding="utf-8")

    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Treino reprodutível e comparação multiclasse vs ordinal do Módulo A (SDSU)."
    )
    parser.add_argument("--fbsi-dir", type=Path, required=True, help="Diretório raiz do FBSI.")
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help="Diretório com os CSVs de splits do FBSI.",
    )
    parser.add_argument(
        "--mode",
        choices=("compare", "multiclass", "ordinal"),
        default="compare",
        help="Modo de execução: 'compare' (ambos), 'multiclass' ou 'ordinal'.",
    )
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE, help="Backbone timm.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Desativa pesos pré-treinados do timm (útil para testes offline).",
    )
    parser.add_argument("--image-size", type=int, default=224, help="Tamanho da imagem de entrada.")
    parser.add_argument("--epochs", type=int, default=30, help="Número de épocas de treino.")
    parser.add_argument("--batch-size", type=int, default=32, help="Tamanho do batch.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Taxa de aprendizado da cabeça.")
    parser.add_argument(
        "--backbone-lr",
        type=float,
        default=None,
        help="Taxa de aprendizado diferencial para o backbone (opcional).",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="Weight decay do AdamW.")
    parser.add_argument(
        "--class-weights",
        choices=VALID_CLASS_WEIGHTS_MODES,
        default="balanced",
        help="Estratégia de ponderação por classe no treino.",
    )
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout antes da cabeça.")
    parser.add_argument("--seed", type=int, default=42, help="Seed global de reprodutibilidade.")
    parser.add_argument("--num-workers", type=int, default=0, help="Workers do DataLoader.")
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=DEFAULT_CHECKPOINTS_DIR,
        help="Diretório para salvar checkpoints .pt fora do MLflow.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Diretório de saída para CSVs de predição e relatório comparativo.",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="Tracking URI opcional do MLflow.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Dispositivo de execução (ex.: 'cuda', 'cpu'). Padrão: automático.",
    )
    parser.add_argument(
        "--train-split",
        type=str,
        default="train",
        help="Split de treino (apenas 'train' é permitido; RNF02).",
    )
    parser.add_argument(
        "--val-split",
        "--eval-split",
        dest="val_split",
        type=str,
        default="val",
        help="Split de validação (apenas 'val' é permitido; RNF02).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI (`python -m train.train_bunk_score`)."""
    args = _build_arg_parser().parse_args(argv)
    _ensure_no_test_split(args.train_split, args.val_split)

    common_kwargs: dict[str, Any] = {
        "fbsi_dir": args.fbsi_dir,
        "splits_dir": args.splits_dir,
        "backbone": args.backbone,
        "pretrained": not args.no_pretrained,
        "image_size": args.image_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "backbone_lr": args.backbone_lr,
        "weight_decay": args.weight_decay,
        "class_weights_mode": args.class_weights,
        "dropout": args.dropout,
        "seed": args.seed,
        "num_workers": args.num_workers,
        "checkpoints_dir": args.checkpoints_dir,
        "output_dir": args.output_dir,
        "tracking_uri": args.tracking_uri,
        "device": args.device,
        "train_split": args.train_split,
        "val_split": args.val_split,
    }

    if args.mode == "compare":
        summary = compare_approaches(**common_kwargs)
        print(format_comparison_markdown(summary))
    else:
        result = train_and_validate(mode=args.mode, **common_kwargs)
        print(json.dumps(result["best_metrics"], indent=2, ensure_ascii=False))

    return 0


__all__ = [
    "DEFAULT_CHECKPOINTS_DIR",
    "DEFAULT_OUTPUT_DIR",
    "PREDICTIONS_CSV_COLUMNS",
    "VAL_F1_MACRO_GATE",
    "TrainConfig",
    "build_comparison_summary",
    "compare_approaches",
    "compute_bunk_score_metrics",
    "format_comparison_markdown",
    "main",
    "train_and_validate",
]


if __name__ == "__main__":
    raise SystemExit(main())
