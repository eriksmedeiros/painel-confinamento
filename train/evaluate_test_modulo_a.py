"""Avaliador final somente-teste para o Módulo A (FBSI / SDSU, RNF02 / ADR-0016)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from app.simulated_day import (
    DEFAULT_MODULE_A_FILENAME,
    MODULE_A_REQUIRED_COLUMNS,
    SCHEMA_VERSION,
)
from data.fbsi_dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    SDSU_SCORES,
    FBSIDataset,
    build_fbsi_transforms,
    score_to_index,
)
from data.splits import DEFAULT_SPLITS_DIR, load_fbsi_split
from models.bunk_action import compute_action_impact
from models.bunk_score import (
    VALID_MODES,
    BunkScoreModel,
    load_bunk_score_checkpoint,
    predict_batch,
)
from train.seed import set_seed
from train.tracking import (
    EXPERIMENT_MODULO_A,
    get_git_commit,
    resolve_tracking_uri,
    start_experiment_run,
)
from train.train_bunk_score import compute_bunk_score_metrics

ALLOWED_SPLIT: str = "test"
DEFAULT_OUTPUT_DIR: Path = Path("outputs/modulo_a/test_eval")
DEFAULT_SEED: int = 42
DEFAULT_BATCH_SIZE: int = 32
DEFAULT_NUM_WORKERS: int = 0
DEFAULT_DEVICE: str = "auto"
DEFAULT_VALIDATION_WINNER: str = "multiclass"
MANIFEST_FILENAME: str = "test_eval_manifest.json"
COMPARISON_JSON_FILENAME: str = "test_comparison_modulo_a.json"
COMPARISON_MD_FILENAME: str = "test_comparison_modulo_a.md"
BUNDLE_MANIFEST_FILENAME: str = "bundle_manifest.json"

VIT_SCOPE_NOTE: str = (
    "Variante ViT (RF07) explicitamente cortada no escopo de 2 semanas (PRD / US05); "
    "comparação final do Módulo A restrita a CNN multiclass vs. CNN ordinal (CORAL)."
)
FBSI_INTER_FARM_NOTE: str = (
    "Conforme ADR-0001, os splits estratificados do FBSI não isolam fazendas entre "
    "train/val/test; diferenças por fazenda devem ser interpretadas considerando essa limitação."
)


def validate_test_split(split: str) -> str:
    """Garante execução exclusiva sobre o split congelado ``test`` (RNF02)."""
    if not isinstance(split, str) or split != ALLOWED_SPLIT:
        raise ValueError(
            f"Split inválido para o avaliador final do Módulo A (RNF02): {split!r}. "
            f"Apenas '{ALLOWED_SPLIT}' é permitido."
        )
    return split


def compute_file_sha256(path: Path | str) -> str:
    """Calcula o digest SHA-256 hexadecimal de um arquivo em streaming."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _validate_eval_params(
    *,
    validation_winner: str,
    batch_size: int,
    num_workers: int,
) -> None:
    if validation_winner not in VALID_MODES:
        raise ValueError(
            f"validation_winner inválido: {validation_winner!r}. "
            f"Valores aceitos: {', '.join(VALID_MODES)}."
        )
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or int(batch_size) < 1:
        raise ValueError(f"batch_size deve ser inteiro >= 1; recebido {batch_size!r}.")
    if (
        isinstance(num_workers, bool)
        or not isinstance(num_workers, Integral)
        or int(num_workers) < 0
    ):
        raise ValueError(f"num_workers deve ser inteiro >= 0; recebido {num_workers!r}.")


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


@dataclass(frozen=True)
class _ValidatedCheckpoint:
    """Checkpoint congelado validado com metadados de pré-processamento normalizados."""

    model: BunkScoreModel
    metadata: dict[str, Any]
    sha256: str
    image_size: int
    normalize_mean: tuple[float, float, float]
    normalize_std: tuple[float, float, float]


def _parse_norm_stats(
    raw_value: Any,
    *,
    field_name: str,
    default: tuple[float, float, float],
    positive_only: bool = False,
) -> tuple[float, float, float]:
    if raw_value is None:
        return default
    if not isinstance(raw_value, Sequence) or isinstance(raw_value, str | bytes):
        raise ValueError(f"Metadado {field_name!r} inválido no checkpoint: {raw_value!r}.")
    items = list(raw_value)
    if len(items) != 3:
        raise ValueError(f"Metadado {field_name!r} deve ter 3 canais; recebido {len(items)}.")
    parsed: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, Real):
            raise ValueError(f"Valor inválido em {field_name!r}: {item!r}.")
        val = float(item)
        if not math.isfinite(val) or (positive_only and val <= 0.0):
            raise ValueError(f"Valor inválido em {field_name!r}: {val!r}.")
        parsed.append(val)
    return (parsed[0], parsed[1], parsed[2])


def _load_and_validate_checkpoint(
    ckpt_path: Path,
    *,
    expected_mode: str,
    device: torch.device,
) -> _ValidatedCheckpoint:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint '{expected_mode}' não encontrado: {ckpt_path}")

    sha256 = compute_file_sha256(ckpt_path)
    try:
        model, metadata = load_bunk_score_checkpoint(ckpt_path, device=device)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(
            f"Checkpoint '{expected_mode}' inválido ou corrompido ({ckpt_path}): {exc}"
        ) from exc

    meta_mode = str(metadata.get("mode", ""))
    if model.mode != expected_mode or meta_mode != expected_mode:
        raise ValueError(
            f"Inconsistência de mode no checkpoint {ckpt_path}: "
            f"esperado {expected_mode!r}, obtido model.mode={model.mode!r} / "
            f"metadata['mode']={meta_mode!r}."
        )

    raw_image_size = metadata.get("image_size")
    if (
        isinstance(raw_image_size, bool)
        or not isinstance(raw_image_size, Integral)
        or int(raw_image_size) <= 0
    ):
        raise ValueError(
            f"Checkpoint {ckpt_path} sem 'image_size' inteiro positivo válido: {raw_image_size!r}."
        )

    raw_scores = metadata.get("sdsu_scores")
    if raw_scores is not None and [float(s) for s in raw_scores] != list(SDSU_SCORES):
        raise ValueError(f"Checkpoint {ckpt_path} com 'sdsu_scores' incompatível: {raw_scores!r}.")

    normalize_mean = _parse_norm_stats(
        metadata.get("normalize_mean"),
        field_name="normalize_mean",
        default=IMAGENET_MEAN,
    )
    normalize_std = _parse_norm_stats(
        metadata.get("normalize_std"),
        field_name="normalize_std",
        default=IMAGENET_STD,
        positive_only=True,
    )

    model.eval()
    return _ValidatedCheckpoint(
        model=model,
        metadata=metadata,
        sha256=sha256,
        image_size=int(raw_image_size),
        normalize_mean=normalize_mean,
        normalize_std=normalize_std,
    )


def _validate_test_dataset_inputs(images_dir: Path, splits_dir: Path) -> pd.DataFrame:
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Diretório de imagens do FBSI não encontrado: {images_dir}")

    test_df = load_fbsi_split(ALLOWED_SPLIT, splits_dir=splits_dir)
    if test_df.empty:
        raise ValueError(f"Split de teste está vazio em {splits_dir / 'fbsi_test.csv'}.")

    observed_splits = sorted(set(test_df["split"].astype(str).tolist()))
    if observed_splits != [ALLOWED_SPLIT]:
        raise ValueError(
            f"Inconsistência na coluna 'split' de fbsi_test.csv (RNF02): "
            f"esperado ['{ALLOWED_SPLIT}'], encontrado {observed_splits}."
        )

    name_ids = [str(nid).strip() for nid in test_df["name_id"].tolist()]
    if any(not nid for nid in name_ids):
        raise ValueError("Valores vazios encontrados em 'name_id' de fbsi_test.csv.")

    id_counts = Counter(name_ids)
    duplicates = sorted(nid for nid, cnt in id_counts.items() if cnt > 1)
    if duplicates:
        raise ValueError(
            f"Identificadores 'name_id' duplicados em fbsi_test.csv: {', '.join(duplicates[:5])}."
        )

    for score in test_df["score"].tolist():
        score_to_index(float(score))

    for _, row in test_df.iterrows():
        raw_rel_path = str(row["image_path"]).strip()
        if not raw_rel_path:
            raise ValueError(
                f"Caminho 'image_path' vazio para name_id={row['name_id']!r} em fbsi_test.csv."
            )
        img_path = images_dir / Path(raw_rel_path)
        if not img_path.is_file():
            raise FileNotFoundError(
                f"Imagem do split 'test' ausente para name_id={row['name_id']!r}: {img_path}"
            )
        try:
            with Image.open(img_path) as img:
                img.verify()
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"Imagem corrompida ou ilegível para name_id={row['name_id']!r} ({img_path}): {exc}"
            ) from exc

    return test_df


def _evaluate_single_checkpoint(
    validated: _ValidatedCheckpoint,
    *,
    images_dir: Path,
    splits_dir: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    transform = build_fbsi_transforms(
        image_size=validated.image_size,
        is_train=False,
        mean=validated.normalize_mean,
        std=validated.normalize_std,
    )
    dataset = FBSIDataset(
        fbsi_dir=images_dir,
        split=ALLOWED_SPLIT,
        splits_dir=splits_dir,
        transform=transform,
        allow_test=True,
        image_size=validated.image_size,
    )
    loader: DataLoader[dict[str, Any]] = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    y_true_indices: list[int] = []
    y_pred_indices: list[int] = []
    true_scores: list[float] = []
    pred_scores: list[float] = []
    farms: list[int] = []
    prediction_rows: list[dict[str, Any]] = []

    validated.model.eval()
    with torch.inference_mode():
        for batch in loader:
            preds = predict_batch(validated.model, batch["image"], device=device)
            batch_targets = [int(t) for t in batch["target"].tolist()]
            batch_scores = [float(s) for s in batch["score"].tolist()]
            batch_farms = [int(f) for f in batch["farm"].tolist()]
            batch_name_ids = [str(n) for n in batch["name_id"]]

            for name_id, farm, true_idx, true_score, pred in zip(
                batch_name_ids,
                batch_farms,
                batch_targets,
                batch_scores,
                preds,
                strict=True,
            ):
                y_true_indices.append(true_idx)
                y_pred_indices.append(pred.predicted_index)
                true_scores.append(true_score)
                pred_scores.append(pred.predicted_score)
                farms.append(farm)

                row: dict[str, Any] = {
                    "name_id": name_id,
                    "farm": farm,
                    "true_score": true_score,
                    "pred_score": pred.predicted_score,
                    "confidence": float(pred.confidence),
                }
                for score in SDSU_SCORES:
                    row[f"prob_{score:.1f}"] = float(pred.probabilities[score])
                prediction_rows.append(row)

    cls_metrics = compute_bunk_score_metrics(y_true_indices, y_pred_indices, farms=farms)
    action_metrics = compute_action_impact(
        true_scores=true_scores,
        pred_scores=pred_scores,
        farms=farms,
    )
    return prediction_rows, cls_metrics, action_metrics


def _log_mode_to_mlflow(
    *,
    mode: str,
    model_entry: Mapping[str, Any],
    seed: int,
    num_samples: int,
    tracking_uri: str,
) -> str:
    cls_metrics = model_entry
    act_metrics = model_entry["action_impact"]

    params: dict[str, Any] = {
        "seed": int(seed),
        "mode": mode,
        "backbone": str(model_entry["backbone"]),
        "image_size": int(model_entry["image_size"]),
        "num_samples": int(num_samples),
        "checkpoint_sha256": str(model_entry["checkpoint_sha256"]),
        "selected_on_val": bool(model_entry["selected_on_val"]),
    }
    tags: dict[str, str] = {
        "task": "final_test_eval",
        "mode": mode,
        "backbone": str(model_entry["backbone"]),
        "checkpoint_path": str(model_entry["checkpoint_path"]),
    }
    scalar_metrics: dict[str, float] = {
        "test_accuracy": float(cls_metrics["accuracy"]),
        "test_f1_macro": float(cls_metrics["f1_macro"]),
        "test_mae_ordinal": float(cls_metrics["mae_ordinal"]),
        "test_score_error_rate": float(act_metrics["score_error_rate"]),
        "test_action_accuracy": float(act_metrics["action_accuracy"]),
        "test_action_error_rate": float(act_metrics["action_error_rate"]),
        "test_action_change_rate_among_errors": float(
            act_metrics["action_change_rate_among_errors"]
        ),
        "test_opposite_direction_errors": float(act_metrics["opposite_direction_errors"]),
        "test_harmless_score_errors": float(act_metrics["harmless_score_errors"]),
        "test_score_errors": float(act_metrics["score_errors"]),
        "test_action_errors": float(act_metrics["action_errors"]),
    }
    for score_key, f1_val in cls_metrics["f1_per_class"].items():
        scalar_metrics[f"test_f1_score_{score_key}"] = float(f1_val)

    with start_experiment_run(
        EXPERIMENT_MODULO_A,
        run_name=f"test-eval-{mode}-{model_entry['backbone']}-seed{seed}",
        seed=seed,
        split=ALLOWED_SPLIT,
        params=params,
        tags=tags,
        tracking_uri=tracking_uri,
    ) as run:
        mlflow.log_metrics(scalar_metrics)
        return str(run.info.run_id)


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


def _export_panel_bundle(
    *,
    panel_bundle_dir: Path,
    existing_manifest: Mapping[str, Any],
    winner_mode: str,
    winner_csv_path: Path,
    winner_entry: Mapping[str, Any],
    num_samples: int,
    mlflow_run_id: str | None,
) -> tuple[Path, Path]:
    panel_bundle_dir.mkdir(parents=True, exist_ok=True)
    bundle_csv_path = panel_bundle_dir / DEFAULT_MODULE_A_FILENAME
    shutil.copyfile(winner_csv_path, bundle_csv_path)
    bundle_csv_sha256 = compute_file_sha256(bundle_csv_path)

    manifest_path = panel_bundle_dir / BUNDLE_MANIFEST_FILENAME
    bundle_manifest = dict(existing_manifest)

    bundle_manifest["schema_version"] = SCHEMA_VERSION
    bundle_manifest["module_a"] = {
        "model_name": winner_mode,
        "mode": winner_mode,
        "backbone": str(winner_entry["backbone"]),
        "selected_on_val": True,
        "checkpoint_path": str(winner_entry["checkpoint_path"]),
        "checkpoint_sha256": str(winner_entry["checkpoint_sha256"]),
        "predictions_filename": DEFAULT_MODULE_A_FILENAME,
        "predictions_sha256": bundle_csv_sha256,
        "num_samples": int(num_samples),
        "mlflow_run_id": mlflow_run_id,
    }
    manifest_path.write_text(
        json.dumps(bundle_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return bundle_csv_path, manifest_path


def _format_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def format_test_comparison_markdown(summary: Mapping[str, Any]) -> str:
    """Renderiza relatório comparativo final no split ``test`` do Módulo A (PT-BR, cp1252-safe)."""
    models: Mapping[str, Mapping[str, Any]] = summary["models"]
    ordered_modes = [m for m in VALID_MODES if m in models] + sorted(
        m for m in models if m not in VALID_MODES
    )
    selected_on_val = str(summary["selected_on_val"])

    lines: list[str] = [
        "# Avaliação Final no Conjunto de Teste — Módulo A (Leitura de Cocho SDSU)",
        "",
        f"- **Split avaliado:** `{summary['split']}` (`RNF02` — avaliação única congelada)",
        f"- **Amostras avaliadas:** `{summary['num_samples']}` (`fbsi_test.csv`)",
        f"- **Seed:** `{summary['seed']}` (`RNF01`)",
        (
            f"- **Modelo congelado pela validação (`selected_on_val`):** `{selected_on_val}` "
            "(sem re-seleção pós-teste)"
        ),
        f"- **Escopo (`RF07`):** {summary['scope_notes']['vit_rf07']}",
        "",
        "## Métricas de Classificação (Split `test`)",
        "",
        (
            "| Abordagem | Backbone | Acurácia | F1-macro | MAE ordinal (degraus) "
            "| Selecionado em `val` | Checkpoint SHA-256 |"
        ),
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ]

    for mode in ordered_modes:
        entry = models[mode]
        selected_label = "Sim" if entry["selected_on_val"] else "Não"
        short_sha = str(entry["checkpoint_sha256"])[:12]
        lines.append(
            f"| `{mode}` | `{entry['backbone']}` | {entry['accuracy']:.4f} | "
            f"{entry['f1_macro']:.4f} | {entry['mae_ordinal']:.4f} | {selected_label} | "
            f"`{short_sha}` |"
        )

    lines.extend(
        [
            "",
            "## Impacto Operacional na Ação de Manejo SDSU (`ADR-0009`)",
            "",
            (
                "| Abordagem | Acurácia de Ação | Taxa Global de Erro de Ação "
                "| Taxa entre Erros de Escore | Direção Oposta (`aumentar <-> reduzir`) "
                "| Erros Inofensivos |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for mode in ordered_modes:
        act = models[mode]["action_impact"]
        lines.append(
            f"| `{mode}` | {_format_pct(act['action_accuracy'])} | "
            f"{_format_pct(act['action_error_rate'])} | "
            f"{_format_pct(act['action_change_rate_among_errors'])} | "
            f"{act['opposite_direction_errors']} | {act['harmless_score_errors']} |"
        )

    lines.extend(
        [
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

    for mode in ordered_modes:
        entry = models[mode]
        act = entry["action_impact"]
        lines.extend(
            [
                "",
                f"## Detalhamento — `{mode}`",
                "",
                f"- **Predições CSV (`ADR-0007`):** `{entry['predictions_csv_path']}`",
                f"- **MLflow Run ID:** `{entry.get('mlflow_run_id') or 'não registrado'}`",
                "",
                "### Matriz de Confusão SDSU (`6 × 6`)",
                "",
                "| Real \\ Predito | " + " | ".join(f"`{s:.1f}`" for s in SDSU_SCORES) + " |",
                "| --- | " + " | ".join("---:" for _ in SDSU_SCORES) + " |",
            ]
        )
        for score, row in zip(SDSU_SCORES, entry["confusion_matrix"], strict=True):
            lines.append(f"| `{score:.1f}` | " + " | ".join(str(c) for c in row) + " |")

        labels = list(act["action_labels"])
        lines.extend(
            [
                "",
                "### Matriz de Confusão de Ações (`3 × 3`)",
                "",
                "| Real \\ Predito | " + " | ".join(f"`{lbl}`" for lbl in labels) + " |",
                "| --- | " + " | ".join("---:" for _ in labels) + " |",
            ]
        )
        for lbl, row in zip(labels, act["action_confusion_matrix"], strict=True):
            lines.append(f"| `{lbl}` | " + " | ".join(str(c) for c in row) + " |")

        per_farm = entry.get("per_farm", {})
        act_per_farm = act.get("per_farm") or {}
        if per_farm:
            lines.extend(
                [
                    "",
                    "### Análise por Fazenda (`ADR-0001`)",
                    "",
                    (
                        "| Fazenda | Amostras | Acurácia Escore | MAE Ordinal "
                        "| Acurácia Ação | Erros Opostos |"
                    ),
                    "| --- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for farm_id in sorted(per_farm.keys(), key=int):
                fm = per_farm[farm_id]
                afm = act_per_farm.get(int(farm_id))
                if afm is None:
                    afm = act_per_farm.get(str(farm_id), {})
                act_acc_str = _format_pct(afm["action_accuracy"]) if afm else "—"
                opp_str = str(afm["opposite_direction_errors"]) if afm else "—"
                lines.append(
                    f"| `{farm_id}` | {fm['count']} | {fm['accuracy']:.4f} | "
                    f"{fm['mae_ordinal']:.4f} | {act_acc_str} | {opp_str} |"
                )

    lines.extend(
        [
            "",
            "## Notas Metodológicas (`ADR-0001` / `RNF02`)",
            "",
            f"- {summary['scope_notes']['fbsi_inter_farm']}",
            (
                "- Avaliação executada uma única vez sobre checkpoints congelados "
                "sem retreinamento ou ajuste pós-teste (`RNF02`)."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def evaluate_test_modulo_a(
    *,
    multiclass_checkpoint: Path | str,
    ordinal_checkpoint: Path | str,
    images_dir: Path | str,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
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
) -> dict[str, Any]:
    """Executa avaliação final única do Módulo A sobre ``data/splits/fbsi_test.csv``."""
    validate_test_split(split)
    _validate_eval_params(
        validation_winner=validation_winner,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    out_dir = Path(output_dir)
    _check_anti_reexecution_lock(out_dir, force=force)

    bundle_dir_path = Path(panel_bundle_dir) if panel_bundle_dir is not None else None
    existing_bundle_manifest = _load_existing_bundle_manifest(bundle_dir_path)

    resolved_device = _resolve_device(device)
    ckpt_paths = {
        "multiclass": Path(multiclass_checkpoint),
        "ordinal": Path(ordinal_checkpoint),
    }
    loaded_checkpoints = {
        mode: _load_and_validate_checkpoint(path, expected_mode=mode, device=resolved_device)
        for mode, path in ckpt_paths.items()
    }

    images_path = Path(images_dir)
    splits_path = Path(splits_dir)
    test_df = _validate_test_dataset_inputs(images_path, splits_path)
    num_samples = int(len(test_df))

    set_seed(seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    models_summary: dict[str, dict[str, Any]] = {}
    checkpoints_manifest: dict[str, dict[str, Any]] = {}
    outputs_manifest: dict[str, str] = {}
    prediction_csv_paths: dict[str, Path] = {}

    for mode in VALID_MODES:
        validated_ckpt = loaded_checkpoints[mode]
        pred_rows, cls_metrics, action_metrics = _evaluate_single_checkpoint(
            validated_ckpt,
            images_dir=images_path,
            splits_dir=splits_path,
            batch_size=int(batch_size),
            num_workers=int(num_workers),
            device=resolved_device,
        )

        pred_csv_path = out_dir / f"test_predictions_{mode}.csv"
        pred_df = pd.DataFrame(pred_rows, columns=list(MODULE_A_REQUIRED_COLUMNS))
        pred_df.to_csv(pred_csv_path, index=False, lineterminator="\n")
        pred_sha256 = compute_file_sha256(pred_csv_path)

        prediction_csv_paths[mode] = pred_csv_path
        outputs_manifest[f"predictions_{mode}"] = str(pred_csv_path)

        best_epoch = validated_ckpt.metadata.get("best_epoch")
        checkpoints_manifest[mode] = {
            "path": str(ckpt_paths[mode]),
            "sha256": validated_ckpt.sha256,
            "mode": mode,
            "backbone": str(validated_ckpt.model.backbone_name),
            "image_size": validated_ckpt.image_size,
            "best_epoch": int(best_epoch) if best_epoch is not None else None,
        }

        models_summary[mode] = {
            "mode": mode,
            "backbone": str(validated_ckpt.model.backbone_name),
            "image_size": validated_ckpt.image_size,
            "normalize_mean": list(validated_ckpt.normalize_mean),
            "normalize_std": list(validated_ckpt.normalize_std),
            "best_epoch": int(best_epoch) if best_epoch is not None else None,
            "val_metrics": dict(validated_ckpt.metadata.get("val_metrics") or {}),
            "selected_on_val": bool(mode == validation_winner),
            "checkpoint_path": str(ckpt_paths[mode]),
            "checkpoint_sha256": validated_ckpt.sha256,
            "predictions_csv_path": str(pred_csv_path),
            "predictions_sha256": pred_sha256,
            "mlflow_run_id": None,
            "accuracy": float(cls_metrics["accuracy"]),
            "f1_macro": float(cls_metrics["f1_macro"]),
            "mae_ordinal": float(cls_metrics["mae_ordinal"]),
            "f1_per_class": dict(cls_metrics["f1_per_class"]),
            "confusion_matrix": cls_metrics["confusion_matrix"],
            "per_farm": dict(cls_metrics["per_farm"]),
            "action_impact": action_metrics,
        }

    mlflow_run_ids: dict[str, str] = {}
    if log_mlflow:
        resolved_uri = tracking_uri or resolve_tracking_uri()
        if resolved_uri.startswith("file:"):
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        for mode in VALID_MODES:
            run_id = _log_mode_to_mlflow(
                mode=mode,
                model_entry=models_summary[mode],
                seed=seed,
                num_samples=num_samples,
                tracking_uri=resolved_uri,
            )
            mlflow_run_ids[mode] = run_id
            models_summary[mode]["mlflow_run_id"] = run_id

    observed_leader = max(
        VALID_MODES,
        key=lambda m: (
            models_summary[m]["f1_macro"],
            -models_summary[m]["mae_ordinal"],
            m,
        ),
    )

    comparison_summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": "modulo_a",
        "split": ALLOWED_SPLIT,
        "seed": int(seed),
        "num_samples": num_samples,
        "selected_on_val": validation_winner,
        "post_test_reselection_allowed": False,
        "observed_test_leader": observed_leader,
        "scope_notes": {
            "vit_rf07": VIT_SCOPE_NOTE,
            "fbsi_inter_farm": FBSI_INTER_FARM_NOTE,
        },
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
        bundle_csv_path, bundle_manifest_path = _export_panel_bundle(
            panel_bundle_dir=bundle_dir_path,
            existing_manifest=existing_bundle_manifest,
            winner_mode=validation_winner,
            winner_csv_path=prediction_csv_paths[validation_winner],
            winner_entry=models_summary[validation_winner],
            num_samples=num_samples,
            mlflow_run_id=mlflow_run_ids.get(validation_winner),
        )
        outputs_manifest["panel_bundle_csv"] = str(bundle_csv_path)
        outputs_manifest["panel_bundle_manifest"] = str(bundle_manifest_path)

    manifest_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": "modulo_a",
        "split": ALLOWED_SPLIT,
        "seed": int(seed),
        "num_samples": num_samples,
        "validation_winner": validation_winner,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": get_git_commit(),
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
            "Avaliador final somente-teste dos checkpoints congelados do Módulo A "
            "(CNN multiclass vs. CNN ordinal CORAL, RNF02 / ADR-0016)."
        )
    )
    parser.add_argument(
        "--multiclass-checkpoint",
        type=Path,
        required=True,
        help="Caminho do checkpoint .pt congelado do modelo multiclass.",
    )
    parser.add_argument(
        "--ordinal-checkpoint",
        type=Path,
        required=True,
        help="Caminho do checkpoint .pt congelado do modelo ordinal CORAL.",
    )
    parser.add_argument(
        "--images-dir",
        "--fbsi-dir",
        dest="images_dir",
        type=Path,
        required=True,
        help="Diretório raiz das imagens do dataset FBSI.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help=f"Diretório com fbsi_test.csv (padrão: {DEFAULT_SPLITS_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Diretório de saída dos artefatos de teste (padrão: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--panel-bundle-dir",
        type=Path,
        default=None,
        help="Diretório opcional do panel_test_bundle para exportar o vencedor da validação.",
    )
    parser.add_argument(
        "--validation-winner",
        choices=VALID_MODES,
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
        help=f"Tamanho de batch para inferência (padrão: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help=f"Workers do DataLoader (padrão: {DEFAULT_NUM_WORKERS}).",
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
        help="Registra métricas escalares no MLflow sob modulo-a-cocho (split='test').",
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
    """Ponto de entrada CLI (``python -m train.evaluate_test_modulo_a``)."""
    args = _build_arg_parser().parse_args(argv)
    result = evaluate_test_modulo_a(
        multiclass_checkpoint=args.multiclass_checkpoint,
        ordinal_checkpoint=args.ordinal_checkpoint,
        images_dir=args.images_dir,
        splits_dir=args.splits_dir,
        output_dir=args.output_dir,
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
    "FBSI_INTER_FARM_NOTE",
    "MANIFEST_FILENAME",
    "VIT_SCOPE_NOTE",
    "_build_arg_parser",
    "compute_file_sha256",
    "evaluate_test_modulo_a",
    "format_test_comparison_markdown",
    "main",
    "validate_test_split",
]


if __name__ == "__main__":
    raise SystemExit(main())
