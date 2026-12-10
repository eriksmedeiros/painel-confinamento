"""Testes TDD em CPU da avaliação final somente-teste (Módulos A e B / RNF02)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from app.simulated_day import (
    CANONICAL_BEHAVIORS,
    DEFAULT_MODULE_A_FILENAME,
    DEFAULT_MODULE_B_FILENAME,
    MODULE_A_REQUIRED_COLUMNS,
    MODULE_B_REQUIRED_COLUMNS,
    SCHEMA_VERSION,
    load_cvb_test_split,
    load_fbsi_test_split,
    load_simulated_day,
)
from data.cvb_temporal_dataset import KINEMATICS_COLUMNS
from data.fbsi_dataset import IMAGENET_MEAN, IMAGENET_STD, SDSU_SCORES, score_to_index
from data.splits import CVB_COLUMNS, FBSI_COLUMNS
from models.behavior_temporal import (
    VALID_TEMPORAL_ARCHS,
    build_temporal_model,
    save_temporal_checkpoint,
)
from models.bunk_action import compute_action_impact
from models.bunk_score import BunkScoreModel, save_bunk_score_checkpoint
from models.cattle_tracker import TRACKS_PARQUET_COLUMNS
from train.evaluate_test_modulo_a import (
    ALLOWED_SPLIT,
    BUNDLE_MANIFEST_FILENAME,
    DEFAULT_VALIDATION_WINNER,
    MANIFEST_FILENAME,
    _build_arg_parser,
    evaluate_test_modulo_a,
    main,
    validate_test_split,
)
from train.tracking import EXPERIMENT_MODULO_A, EXPERIMENT_MODULO_B
from train.train_behavior_temporal import compute_behavior_metrics
from train.train_bunk_score import compute_bunk_score_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_SPLITS_DIR = REPO_ROOT / "data" / "splits"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_synthetic_test_split_and_images(
    tmp_path: Path,
    *,
    image_size: tuple[int, int] = (48, 48),
    create_images: bool = True,
) -> tuple[Path, Path, pd.DataFrame]:
    """Cria fbsi_test.csv sintético com as 6 classes SDSU e 2 fazendas."""
    fbsi_dir = tmp_path / "fbsi_images"
    splits_dir = tmp_path / "splits"
    fbsi_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for idx, score in enumerate(SDSU_SCORES):
        for farm in (1, 2):
            name_id = f"test_c{idx}_f{farm}"
            rel_path = f"dataset/test/{name_id}.jpg"
            rows.append(
                {
                    "name_id": name_id,
                    "image_path": rel_path,
                    "score": score,
                    "farm": farm,
                    "adjustment": "increase"
                    if score < 1.0
                    else ("maintenance" if score == 1.0 else "decrease"),
                    "split": "test",
                }
            )
            if create_images:
                img_path = fbsi_dir / Path(rel_path)
                img_path.parent.mkdir(parents=True, exist_ok=True)
                color = (30 + idx * 35, 60 + farm * 40, 90 + idx * 20)
                Image.new("RGB", image_size, color=color).save(img_path)

    df = pd.DataFrame(rows, columns=list(FBSI_COLUMNS))
    df.to_csv(splits_dir / "fbsi_test.csv", index=False, lineterminator="\n")
    return fbsi_dir, splits_dir, df


def _create_synthetic_checkpoints(
    tmp_path: Path,
    *,
    backbone: str = "resnet18",
    image_size: int = 48,
    normalize_mean: tuple[float, float, float] = IMAGENET_MEAN,
    normalize_std: tuple[float, float, float] = IMAGENET_STD,
) -> tuple[Path, Path]:
    """Salva checkpoints sintéticos congelados multiclass e ordinal em CPU."""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(101)
    multiclass_model = BunkScoreModel(backbone=backbone, mode="multiclass", pretrained=False)
    multiclass_ckpt = ckpt_dir / f"{backbone}_multiclass_seed42_best.pt"
    save_bunk_score_checkpoint(
        multiclass_ckpt,
        multiclass_model,
        image_size=image_size,
        seed=42,
        best_epoch=3,
        val_metrics={"accuracy": 0.90, "f1_macro": 0.89, "mae_ordinal": 0.11},
        normalize_mean=normalize_mean,
        normalize_std=normalize_std,
    )

    torch.manual_seed(202)
    ordinal_model = BunkScoreModel(backbone=backbone, mode="ordinal", pretrained=False)
    ordinal_ckpt = ckpt_dir / f"{backbone}_ordinal_seed42_best.pt"
    save_bunk_score_checkpoint(
        ordinal_ckpt,
        ordinal_model,
        image_size=image_size,
        seed=42,
        best_epoch=4,
        val_metrics={"accuracy": 0.78, "f1_macro": 0.75, "mae_ordinal": 0.24},
        normalize_mean=normalize_mean,
        normalize_std=normalize_std,
    )
    return multiclass_ckpt, ordinal_ckpt


def _create_synthetic_module_b_parquet(bundle_dir: Path, cvb_test_df: pd.DataFrame) -> Path:
    """Cria predições sintéticas mínimas do Módulo B para validar load_simulated_day."""
    rows: list[dict[str, object]] = []
    for idx, row in cvb_test_df.iterrows():
        clip_id = str(row["clip_id"])
        dominant = str(row["dominant_behavior"])
        probs = {behavior: 0.0 for behavior in CANONICAL_BEHAVIORS}
        if dominant == "grazing":
            probs["grazing"] = 0.85
            probs["drinking"] = 0.05
            probs["ruminating-standing"] = 0.10
        elif dominant in ("ruminating-lying", "ruminating-standing"):
            probs[dominant] = 0.80
            probs["grazing"] = 0.10
            probs["drinking"] = 0.10
        else:
            probs["resting-lying"] = 0.75
            probs["grazing"] = 0.10
            probs["ruminating-lying"] = 0.15

        pred_behavior = max(CANONICAL_BEHAVIORS, key=lambda b: probs[b])
        record: dict[str, object] = {
            "clip_id": clip_id,
            "track_id": -1 if idx % 5 == 0 else 1,
            "window_idx": 0,
            "start_frame_idx": 0,
            "end_frame_idx": 144,
            "valid_frames": 25,
            "true_behavior": dominant if dominant in CANONICAL_BEHAVIORS else "other",
            "pred_behavior": pred_behavior,
            "confidence": probs[pred_behavior],
        }
        for behavior in CANONICAL_BEHAVIORS:
            record[f"prob_{behavior}"] = probs[behavior]
        rows.append(record)

    parquet_path = bundle_dir / DEFAULT_MODULE_B_FILENAME
    pd.DataFrame(rows).to_parquet(parquet_path, index=False)
    return parquet_path


class TestSplitIsolationAndPrechecks:
    @pytest.mark.parametrize("bad_split", ["train", "val", "dev", "", None])
    def test_validate_test_split_rejects_non_test(self, bad_split: object) -> None:
        with pytest.raises(ValueError, match="RNF02|test"):
            validate_test_split(bad_split)  # type: ignore[arg-type]

    def test_rejects_non_test_split_before_io_or_mlflow(self, tmp_path: Path) -> None:
        output_dir = tmp_path / "out"
        mlruns_dir = tmp_path / "mlruns"
        missing_ckpt = tmp_path / "missing.pt"

        with pytest.raises(ValueError, match="RNF02|test"):
            evaluate_test_modulo_a(
                multiclass_checkpoint=missing_ckpt,
                ordinal_checkpoint=missing_ckpt,
                images_dir=tmp_path / "missing_imgs",
                splits_dir=tmp_path / "missing_splits",
                output_dir=output_dir,
                split="val",
                log_mlflow=True,
                tracking_uri=mlruns_dir.resolve().as_uri(),
            )
        assert not output_dir.exists()
        assert not mlruns_dir.exists()

        with pytest.raises(ValueError, match="RNF02|test"):
            main(
                [
                    "--multiclass-checkpoint",
                    str(missing_ckpt),
                    "--ordinal-checkpoint",
                    str(missing_ckpt),
                    "--images-dir",
                    str(tmp_path / "missing_imgs"),
                    "--splits-dir",
                    str(tmp_path / "missing_splits"),
                    "--output-dir",
                    str(output_dir),
                    "--split",
                    "train",
                ]
            )
        assert not output_dir.exists()

    def test_missing_checkpoint_raises_file_not_found_before_outputs(self, tmp_path: Path) -> None:
        fbsi_dir, splits_dir, _ = _create_synthetic_test_split_and_images(tmp_path)
        multiclass_ckpt, _ = _create_synthetic_checkpoints(tmp_path)
        output_dir = tmp_path / "out"
        mlruns_dir = tmp_path / "mlruns"

        with pytest.raises(FileNotFoundError):
            evaluate_test_modulo_a(
                multiclass_checkpoint=multiclass_ckpt,
                ordinal_checkpoint=tmp_path / "nao_existe.pt",
                images_dir=fbsi_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                log_mlflow=True,
                tracking_uri=mlruns_dir.resolve().as_uri(),
                device="cpu",
            )
        assert not output_dir.exists()
        assert not mlruns_dir.exists()

    def test_corrupt_checkpoint_raises_value_error_before_outputs(self, tmp_path: Path) -> None:
        fbsi_dir, splits_dir, _ = _create_synthetic_test_split_and_images(tmp_path)
        multiclass_ckpt, _ = _create_synthetic_checkpoints(tmp_path)
        corrupt_ckpt = tmp_path / "corrupt.pt"
        corrupt_ckpt.write_bytes(b"not a valid torch checkpoint")
        output_dir = tmp_path / "out"
        mlruns_dir = tmp_path / "mlruns"

        with pytest.raises(ValueError):
            evaluate_test_modulo_a(
                multiclass_checkpoint=multiclass_ckpt,
                ordinal_checkpoint=corrupt_ckpt,
                images_dir=fbsi_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                log_mlflow=True,
                tracking_uri=mlruns_dir.resolve().as_uri(),
                device="cpu",
            )
        assert not output_dir.exists()
        assert not mlruns_dir.exists()

    def test_checkpoint_mode_mismatch_raises_value_error(self, tmp_path: Path) -> None:
        fbsi_dir, splits_dir, _ = _create_synthetic_test_split_and_images(tmp_path)
        multiclass_ckpt, ordinal_ckpt = _create_synthetic_checkpoints(tmp_path)
        output_dir = tmp_path / "out"

        with pytest.raises(ValueError, match="mode|multiclass|ordinal"):
            evaluate_test_modulo_a(
                multiclass_checkpoint=ordinal_ckpt,
                ordinal_checkpoint=multiclass_ckpt,
                images_dir=fbsi_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                device="cpu",
            )
        assert not output_dir.exists()

    def test_missing_test_image_raises_file_not_found_before_outputs(self, tmp_path: Path) -> None:
        fbsi_dir, splits_dir, df = _create_synthetic_test_split_and_images(tmp_path)
        multiclass_ckpt, ordinal_ckpt = _create_synthetic_checkpoints(tmp_path)
        output_dir = tmp_path / "out"
        mlruns_dir = tmp_path / "mlruns"

        missing_img = fbsi_dir / Path(str(df.iloc[0]["image_path"]))
        missing_img.unlink()

        with pytest.raises(FileNotFoundError):
            evaluate_test_modulo_a(
                multiclass_checkpoint=multiclass_ckpt,
                ordinal_checkpoint=ordinal_ckpt,
                images_dir=fbsi_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                log_mlflow=True,
                tracking_uri=mlruns_dir.resolve().as_uri(),
                device="cpu",
            )
        assert not output_dir.exists()
        assert not mlruns_dir.exists()

    def test_inconsistent_split_csv_raises_value_error_before_outputs(self, tmp_path: Path) -> None:
        fbsi_dir, splits_dir, df = _create_synthetic_test_split_and_images(tmp_path)
        multiclass_ckpt, ordinal_ckpt = _create_synthetic_checkpoints(tmp_path)
        output_dir = tmp_path / "out"

        bad_df = df.copy()
        bad_df.loc[0, "split"] = "val"
        bad_df.to_csv(splits_dir / "fbsi_test.csv", index=False, lineterminator="\n")

        with pytest.raises(ValueError, match="split|test|RNF02"):
            evaluate_test_modulo_a(
                multiclass_checkpoint=multiclass_ckpt,
                ordinal_checkpoint=ordinal_ckpt,
                images_dir=fbsi_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                device="cpu",
            )
        assert not output_dir.exists()

    def test_corrupt_test_image_raises_value_error_before_outputs(self, tmp_path: Path) -> None:
        fbsi_dir, splits_dir, df = _create_synthetic_test_split_and_images(tmp_path)
        multiclass_ckpt, ordinal_ckpt = _create_synthetic_checkpoints(tmp_path)
        output_dir = tmp_path / "out"
        mlruns_dir = tmp_path / "mlruns"

        corrupt_img = fbsi_dir / Path(str(df.iloc[0]["image_path"]))
        corrupt_img.write_bytes(b"corrupt image payload")

        with pytest.raises(ValueError, match="Imagem"):
            evaluate_test_modulo_a(
                multiclass_checkpoint=multiclass_ckpt,
                ordinal_checkpoint=ordinal_ckpt,
                images_dir=fbsi_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                log_mlflow=True,
                tracking_uri=mlruns_dir.resolve().as_uri(),
                device="cpu",
            )
        assert not output_dir.exists()
        assert not mlruns_dir.exists()

    @pytest.mark.parametrize("raw_manifest", ["{json invalido", "[]"])
    def test_malformed_bundle_manifest_raises_value_error_before_outputs(
        self, tmp_path: Path, raw_manifest: str
    ) -> None:
        fbsi_dir, splits_dir, _ = _create_synthetic_test_split_and_images(tmp_path)
        multiclass_ckpt, ordinal_ckpt = _create_synthetic_checkpoints(tmp_path)
        output_dir = tmp_path / "out"
        mlruns_dir = tmp_path / "mlruns"
        bad_bundle = tmp_path / "bad_bundle"
        bad_bundle.mkdir(parents=True, exist_ok=True)
        (bad_bundle / BUNDLE_MANIFEST_FILENAME).write_text(raw_manifest, encoding="utf-8")

        with pytest.raises(ValueError, match="bundle_manifest"):
            evaluate_test_modulo_a(
                multiclass_checkpoint=multiclass_ckpt,
                ordinal_checkpoint=ordinal_ckpt,
                images_dir=fbsi_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                panel_bundle_dir=bad_bundle,
                log_mlflow=True,
                tracking_uri=mlruns_dir.resolve().as_uri(),
                device="cpu",
            )
        assert not output_dir.exists()
        assert not mlruns_dir.exists()


class TestSingleRunLockAndReproducibility:
    def test_anti_reexecution_lock_requires_force_and_preserves_outputs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        fbsi_dir, splits_dir, _ = _create_synthetic_test_split_and_images(tmp_path)
        multiclass_ckpt, ordinal_ckpt = _create_synthetic_checkpoints(tmp_path)
        output_dir = tmp_path / "eval_out"
        mlruns_dir = tmp_path / "mlruns"
        tracking_uri = mlruns_dir.resolve().as_uri()

        evaluate_test_modulo_a(
            multiclass_checkpoint=multiclass_ckpt,
            ordinal_checkpoint=ordinal_ckpt,
            images_dir=fbsi_dir,
            splits_dir=splits_dir,
            output_dir=output_dir,
            log_mlflow=True,
            tracking_uri=tracking_uri,
            device="cpu",
        )

        manifest_path = output_dir / MANIFEST_FILENAME
        comparison_json_path = output_dir / "test_comparison_modulo_a.json"
        original_manifest = manifest_path.read_text(encoding="utf-8")
        original_comparison = comparison_json_path.read_text(encoding="utf-8")

        mlflow.set_tracking_uri(tracking_uri)
        runs_before = mlflow.search_runs(experiment_names=[EXPERIMENT_MODULO_A])
        assert len(runs_before) == 2

        with pytest.raises(FileExistsError, match="RNF02"):
            evaluate_test_modulo_a(
                multiclass_checkpoint=multiclass_ckpt,
                ordinal_checkpoint=ordinal_ckpt,
                images_dir=fbsi_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                log_mlflow=True,
                tracking_uri=tracking_uri,
                device="cpu",
                force=False,
            )

        assert manifest_path.read_text(encoding="utf-8") == original_manifest
        assert comparison_json_path.read_text(encoding="utf-8") == original_comparison
        runs_after_blocked = mlflow.search_runs(experiment_names=[EXPERIMENT_MODULO_A])
        assert len(runs_after_blocked) == 2

        # Com --force via CLI, reavaliação controlada deve sobrescrever normalmente
        exit_code = main(
            [
                "--multiclass-checkpoint",
                str(multiclass_ckpt),
                "--ordinal-checkpoint",
                str(ordinal_ckpt),
                "--images-dir",
                str(fbsi_dir),
                "--splits-dir",
                str(splits_dir),
                "--output-dir",
                str(output_dir),
                "--device",
                "cpu",
                "--force",
            ]
        )
        assert exit_code == 0
        assert manifest_path.is_file()

    def test_uses_checkpoint_image_size_and_normalization_metadata(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import train.evaluate_test_modulo_a as eval_mod

        fbsi_dir, splits_dir, _ = _create_synthetic_test_split_and_images(
            tmp_path, image_size=(80, 80)
        )
        custom_mean = (0.25, 0.50, 0.75)
        custom_std = (0.10, 0.20, 0.30)
        multiclass_ckpt, ordinal_ckpt = _create_synthetic_checkpoints(
            tmp_path,
            image_size=40,
            normalize_mean=custom_mean,
            normalize_std=custom_std,
        )

        observed_calls: list[dict[str, Any]] = []
        real_builder = eval_mod.build_fbsi_transforms

        def _spy_transforms(
            image_size: int = 224,
            is_train: bool = False,
            mean: tuple[float, float, float] = IMAGENET_MEAN,
            std: tuple[float, float, float] = IMAGENET_STD,
        ) -> Any:
            observed_calls.append(
                {
                    "image_size": image_size,
                    "is_train": is_train,
                    "mean": tuple(mean),
                    "std": tuple(std),
                }
            )
            return real_builder(image_size=image_size, is_train=is_train, mean=mean, std=std)

        monkeypatch.setattr(eval_mod, "build_fbsi_transforms", _spy_transforms)

        output_dir = tmp_path / "custom_meta_out"
        evaluate_test_modulo_a(
            multiclass_checkpoint=multiclass_ckpt,
            ordinal_checkpoint=ordinal_ckpt,
            images_dir=fbsi_dir,
            splits_dir=splits_dir,
            output_dir=output_dir,
            device="cpu",
        )

        assert len(observed_calls) == 2
        for call in observed_calls:
            assert call["image_size"] == 40
            assert call["is_train"] is False
            assert call["mean"] == pytest.approx(custom_mean)
            assert call["std"] == pytest.approx(custom_std)

    def test_deterministic_outputs_across_repeated_seeded_runs(self, tmp_path: Path) -> None:
        fbsi_dir, splits_dir, _ = _create_synthetic_test_split_and_images(tmp_path)
        multiclass_ckpt, ordinal_ckpt = _create_synthetic_checkpoints(tmp_path)

        out_a = tmp_path / "run_a"
        out_b = tmp_path / "run_b"
        evaluate_test_modulo_a(
            multiclass_checkpoint=multiclass_ckpt,
            ordinal_checkpoint=ordinal_ckpt,
            images_dir=fbsi_dir,
            splits_dir=splits_dir,
            output_dir=out_a,
            seed=42,
            device="cpu",
        )
        evaluate_test_modulo_a(
            multiclass_checkpoint=multiclass_ckpt,
            ordinal_checkpoint=ordinal_ckpt,
            images_dir=fbsi_dir,
            splits_dir=splits_dir,
            output_dir=out_b,
            seed=42,
            device="cpu",
        )

        for mode in ("multiclass", "ordinal"):
            csv_a = (out_a / f"test_predictions_{mode}.csv").read_text(encoding="utf-8")
            csv_b = (out_b / f"test_predictions_{mode}.csv").read_text(encoding="utf-8")
            assert csv_a == csv_b


class TestMetricsComparisonManifestAndMlflow:
    def test_end_to_end_cpu_metrics_comparison_and_manifest(self, tmp_path: Path) -> None:
        fbsi_dir, splits_dir, test_df = _create_synthetic_test_split_and_images(tmp_path)
        multiclass_ckpt, ordinal_ckpt = _create_synthetic_checkpoints(tmp_path)
        output_dir = tmp_path / "eval_out"

        result = evaluate_test_modulo_a(
            multiclass_checkpoint=multiclass_ckpt,
            ordinal_checkpoint=ordinal_ckpt,
            images_dir=fbsi_dir,
            splits_dir=splits_dir,
            output_dir=output_dir,
            seed=42,
            device="cpu",
        )

        # Valida esquema ADR-0007 e paridade métrica com métricas e impacto operacional
        comparison_json_path = output_dir / "test_comparison_modulo_a.json"
        comparison_md_path = output_dir / "test_comparison_modulo_a.md"
        manifest_path = output_dir / MANIFEST_FILENAME
        assert comparison_json_path.is_file()
        assert comparison_md_path.is_file()
        assert manifest_path.is_file()

        comparison = json.loads(comparison_json_path.read_text(encoding="utf-8"))
        assert comparison["schema_version"] == SCHEMA_VERSION
        assert comparison["module"] == "modulo_a"
        assert comparison["split"] == ALLOWED_SPLIT
        assert comparison["seed"] == 42
        assert comparison["num_samples"] == len(test_df)
        assert comparison["selected_on_val"] == DEFAULT_VALIDATION_WINNER
        assert comparison["post_test_reselection_allowed"] is False
        assert "RF07" in comparison["scope_notes"]["vit_rf07"]
        assert "ViT" in comparison["scope_notes"]["vit_rf07"]

        for mode, ckpt_path in (("multiclass", multiclass_ckpt), ("ordinal", ordinal_ckpt)):
            pred_csv = output_dir / f"test_predictions_{mode}.csv"
            assert pred_csv.is_file()
            pred_df = pd.read_csv(pred_csv, dtype={"name_id": str})
            assert tuple(pred_df.columns) == MODULE_A_REQUIRED_COLUMNS
            assert len(pred_df) == len(test_df)
            assert pred_df["name_id"].tolist() == test_df["name_id"].tolist()

            prob_cols = [c for c in MODULE_A_REQUIRED_COLUMNS if c.startswith("prob_")]
            prob_sums = pred_df[prob_cols].sum(axis=1)
            assert all(abs(val - 1.0) < 1e-4 for val in prob_sums)
            assert bool(((pred_df["confidence"] >= 0.0) & (pred_df["confidence"] <= 1.0)).all())

            y_true = [score_to_index(s) for s in pred_df["true_score"].tolist()]
            y_pred = [score_to_index(s) for s in pred_df["pred_score"].tolist()]
            farms = pred_df["farm"].astype(int).tolist()
            expected_cls = compute_bunk_score_metrics(y_true, y_pred, farms=farms)
            expected_act = compute_action_impact(
                true_scores=pred_df["true_score"].tolist(),
                pred_scores=pred_df["pred_score"].tolist(),
                farms=farms,
            )

            model_entry = comparison["models"][mode]
            assert model_entry["mode"] == mode
            assert model_entry["backbone"] == "resnet18"
            assert model_entry["selected_on_val"] is (mode == "multiclass")
            assert model_entry["checkpoint_sha256"] == _sha256_file(ckpt_path)
            assert model_entry["predictions_sha256"] == _sha256_file(pred_csv)
            assert model_entry["accuracy"] == pytest.approx(expected_cls["accuracy"])
            assert model_entry["f1_macro"] == pytest.approx(expected_cls["f1_macro"])
            assert model_entry["mae_ordinal"] == pytest.approx(expected_cls["mae_ordinal"])
            assert model_entry["f1_per_class"] == expected_cls["f1_per_class"]
            assert model_entry["confusion_matrix"] == expected_cls["confusion_matrix"]
            assert model_entry["per_farm"] == expected_cls["per_farm"]

            act = model_entry["action_impact"]
            assert act["action_accuracy"] == pytest.approx(expected_act["action_accuracy"])
            assert act["action_error_rate"] == pytest.approx(expected_act["action_error_rate"])
            assert act["action_change_rate_among_errors"] == pytest.approx(
                expected_act["action_change_rate_among_errors"]
            )
            assert act["opposite_direction_errors"] == expected_act["opposite_direction_errors"]
            assert act["action_confusion_matrix"] == expected_act["action_confusion_matrix"]

        md_text = comparison_md_path.read_text(encoding="utf-8")
        md_text.encode("cp1252")  # Garante compatibilidade com stdout Windows cp1252
        assert "multiclass" in md_text
        assert "ordinal" in md_text
        assert "RF07" in md_text
        assert "ViT" in md_text
        assert "ADR-0001" in md_text
        assert "RNF02" in md_text

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["schema_version"] == SCHEMA_VERSION
        assert manifest["module"] == "modulo_a"
        assert manifest["split"] == "test"
        assert manifest["seed"] == 42
        assert manifest["num_samples"] == len(test_df)
        assert manifest["validation_winner"] == "multiclass"
        assert manifest["status"] == "completed"
        assert manifest["mlflow_run_ids"] == {}
        assert manifest["checkpoints"]["multiclass"]["sha256"] == _sha256_file(multiclass_ckpt)
        assert manifest["checkpoints"]["ordinal"]["sha256"] == _sha256_file(ordinal_ckpt)
        assert isinstance(manifest["git_commit"], str) and len(manifest["git_commit"]) > 0
        assert isinstance(manifest["timestamp_utc"], str) and len(manifest["timestamp_utc"]) > 0
        assert result["manifest"]["status"] == "completed"

    def test_mlflow_logging_records_test_metrics_without_binary_artifacts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        fbsi_dir, splits_dir, _ = _create_synthetic_test_split_and_images(tmp_path)
        multiclass_ckpt, ordinal_ckpt = _create_synthetic_checkpoints(tmp_path)
        output_dir = tmp_path / "mlflow_out"
        mlruns_dir = tmp_path / "mlruns"
        tracking_uri = mlruns_dir.resolve().as_uri()

        exit_code = main(
            [
                "--multiclass-checkpoint",
                str(multiclass_ckpt),
                "--ordinal-checkpoint",
                str(ordinal_ckpt),
                "--images-dir",
                str(fbsi_dir),
                "--splits-dir",
                str(splits_dir),
                "--output-dir",
                str(output_dir),
                "--seed",
                "42",
                "--device",
                "cpu",
                "--log-mlflow",
                "--tracking-uri",
                tracking_uri,
            ]
        )
        assert exit_code == 0

        forbidden_files = (
            list(mlruns_dir.rglob("*.pt"))
            + list(mlruns_dir.rglob("*.pth"))
            + list(mlruns_dir.rglob("*.npy"))
            + list(mlruns_dir.rglob("*.parquet"))
        )
        assert forbidden_files == []

        mlflow.set_tracking_uri(tracking_uri)
        runs_df = mlflow.search_runs(experiment_names=[EXPERIMENT_MODULO_A])
        assert len(runs_df) == 2
        assert set(runs_df["tags.split"].tolist()) == {"test"}
        assert set(runs_df["params.mode"].tolist()) == {"multiclass", "ordinal"}

        for mode, expected_selected, ckpt in (
            ("multiclass", "True", multiclass_ckpt),
            ("ordinal", "False", ordinal_ckpt),
        ):
            row = runs_df.loc[runs_df["params.mode"] == mode].iloc[0]
            assert str(row["params.seed"]) == "42"
            assert str(row["params.selected_on_val"]) == expected_selected
            assert str(row["params.checkpoint_sha256"]) == _sha256_file(ckpt)
            assert str(row["params.backbone"]) == "resnet18"
            for metric_col in (
                "metrics.test_accuracy",
                "metrics.test_f1_macro",
                "metrics.test_mae_ordinal",
                "metrics.test_action_accuracy",
                "metrics.test_action_error_rate",
                "metrics.test_action_change_rate_among_errors",
                "metrics.test_opposite_direction_errors",
            ):
                assert pd.notna(row[metric_col])

        manifest = json.loads((output_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
        assert set(manifest["mlflow_run_ids"].keys()) == {"multiclass", "ordinal"}
        assert set(manifest["mlflow_run_ids"].values()) == set(runs_df["run_id"].tolist())


class TestPanelBundleExportAndSimulatedDayIntegration:
    def test_panel_bundle_exports_only_val_winner_and_preserves_module_b(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        fbsi_dir, splits_dir, _ = _create_synthetic_test_split_and_images(tmp_path)
        multiclass_ckpt, ordinal_ckpt = _create_synthetic_checkpoints(tmp_path)
        output_dir = tmp_path / "eval_out"
        bundle_dir = tmp_path / "panel_test_bundle"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        mlruns_dir = tmp_path / "mlruns"

        existing_module_b_entry = {
            "model_name": "lstm",
            "checkpoint_sha256": "deadbeef",
            "predictions_filename": DEFAULT_MODULE_B_FILENAME,
            "predictions_sha256": "cafebabe",
        }
        (bundle_dir / BUNDLE_MANIFEST_FILENAME).write_text(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "module_b": existing_module_b_entry,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        evaluate_test_modulo_a(
            multiclass_checkpoint=multiclass_ckpt,
            ordinal_checkpoint=ordinal_ckpt,
            images_dir=fbsi_dir,
            splits_dir=splits_dir,
            output_dir=output_dir,
            panel_bundle_dir=bundle_dir,
            log_mlflow=True,
            tracking_uri=mlruns_dir.resolve().as_uri(),
            device="cpu",
        )

        bundle_csv = bundle_dir / DEFAULT_MODULE_A_FILENAME
        assert bundle_csv.is_file()
        multiclass_csv = output_dir / "test_predictions_multiclass.csv"
        ordinal_csv = output_dir / "test_predictions_ordinal.csv"
        assert bundle_csv.read_bytes() == multiclass_csv.read_bytes()
        assert bundle_csv.read_bytes() != ordinal_csv.read_bytes()

        bundle_manifest = json.loads(
            (bundle_dir / BUNDLE_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
        assert bundle_manifest["schema_version"] == SCHEMA_VERSION
        assert bundle_manifest["module_b"] == existing_module_b_entry

        mod_a = bundle_manifest["module_a"]
        assert mod_a["model_name"] == "multiclass"
        assert mod_a["checkpoint_path"] == str(multiclass_ckpt)
        assert mod_a["checkpoint_sha256"] == _sha256_file(multiclass_ckpt)
        assert mod_a["predictions_filename"] == DEFAULT_MODULE_A_FILENAME
        assert mod_a["predictions_sha256"] == _sha256_file(bundle_csv)
        assert mod_a["mlflow_run_id"]

    def test_panel_bundle_loads_in_simulated_day_with_real_fbsi_test_split(
        self, tmp_path: Path
    ) -> None:
        fbsi_test_df = load_fbsi_test_split(REAL_SPLITS_DIR)
        cvb_test_df = load_cvb_test_split(REAL_SPLITS_DIR)

        fbsi_dir = tmp_path / "fbsi_real_layout"
        for _, row in fbsi_test_df.iterrows():
            img_path = fbsi_dir / Path(str(row["image_path"]))
            img_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (48, 48), color=(90, 90, 90)).save(img_path)

        multiclass_ckpt, ordinal_ckpt = _create_synthetic_checkpoints(tmp_path, image_size=48)
        output_dir = tmp_path / "real_eval_out"
        bundle_dir = tmp_path / "panel_test_bundle"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        _create_synthetic_module_b_parquet(bundle_dir, cvb_test_df)

        evaluate_test_modulo_a(
            multiclass_checkpoint=multiclass_ckpt,
            ordinal_checkpoint=ordinal_ckpt,
            images_dir=fbsi_dir,
            splits_dir=REAL_SPLITS_DIR,
            output_dir=output_dir,
            panel_bundle_dir=bundle_dir,
            batch_size=64,
            device="cpu",
        )

        day = load_simulated_day(
            splits_dir=REAL_SPLITS_DIR,
            bundle_dir=bundle_dir,
            seed=42,
        )
        assert day.schema_version == SCHEMA_VERSION
        assert day.data_origin == "frozen_test_predictions"
        assert day.metadata["fbsi_test_pool_size"] == len(fbsi_test_df)
        assert len(day.lots) == 4


def test_cli_arg_parser_defaults(tmp_path: Path) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(
        [
            "--multiclass-checkpoint",
            str(tmp_path / "mc.pt"),
            "--ordinal-checkpoint",
            str(tmp_path / "ord.pt"),
            "--images-dir",
            str(tmp_path / "fbsi"),
        ]
    )
    assert args.split == "test"
    assert args.seed == 42
    assert args.batch_size == 32
    assert args.num_workers == 0
    assert args.device == "auto"
    assert args.force is False
    assert args.log_mlflow is False
    assert args.panel_bundle_dir is None


# ---------------------------------------------------------------------------
# Módulo B — Testes TDD em CPU da avaliação final somente-teste (RNF02)
# ---------------------------------------------------------------------------


def _create_synthetic_cvb_test_artifacts(
    tmp_path: Path,
    *,
    clip_behaviors: list[tuple[str, str, int]] | None = None,
    feature_dim: int = 16,
    extraction_mode: str = "bytetrack",
    frames_per_clip: int = 9,
    write_split_csv: bool = True,
    split_col_value: str = "test",
) -> tuple[Path, Path, pd.DataFrame]:
    """Cria `cvb_test.csv`, `test_features.npy` e `test_tracks.parquet` sintéticos."""
    features_dir = tmp_path / "cvb_features"
    splits_dir = tmp_path / "cvb_splits"
    features_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    # Por padrão omite 'running' para validar f1_macro_present != f1_macro_all
    if clip_behaviors is None:
        clip_behaviors = [
            ("cvb_test_clip_01", "grazing", 1),
            ("cvb_test_clip_02", "drinking", 1),
            ("cvb_test_clip_03", "ruminating-lying", 1),
            ("cvb_test_clip_04", "walking", -1),
        ]

    rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    row_idx = 0
    for c_idx, (clip_id, behavior, track_id) in enumerate(clip_behaviors):
        split_rows.append(
            {
                "clip_id": clip_id,
                "beh_code": f"beh{(c_idx % 9) + 1}",
                "dominant_behavior": behavior if behavior in CANONICAL_BEHAVIORS else "grazing",
                "num_frames": frames_per_clip * 6,
                "recording_prefix": f"rec_{c_idx:02d}",
                "split": "test",
            }
        )
        for frame_pos in range(frames_per_clip):
            cx = 0.2 + 0.05 * c_idx + 0.01 * frame_pos
            cy = 0.3 + 0.03 * c_idx
            w = 0.2
            h = 0.3
            rows.append(
                {
                    "clip_id": clip_id,
                    "split": split_col_value,
                    "frame_idx": np.int32(frame_pos * 6),
                    "frame_stem": f"img_{frame_pos * 6 + 1:05d}",
                    "track_id": np.int32(track_id),
                    "x1_norm": np.float32(cx - w / 2.0),
                    "y1_norm": np.float32(cy - h / 2.0),
                    "x2_norm": np.float32(cx + w / 2.0),
                    "y2_norm": np.float32(cy + h / 2.0),
                    "cx": np.float32(cx),
                    "cy": np.float32(cy),
                    "w": np.float32(w),
                    "h": np.float32(h),
                    "conf": np.float32(0.92),
                    "feature_row_idx": np.int64(row_idx),
                    "gt_track_id": np.int32(track_id),
                    "gt_behavior": behavior,
                    "match_iou": np.float32(0.85),
                    "extraction_mode": extraction_mode,
                }
            )
            row_idx += 1

    tracks_df = pd.DataFrame(rows, columns=list(TRACKS_PARQUET_COLUMNS))
    rng = np.random.default_rng(777)
    features = rng.normal(loc=0.0, scale=0.5, size=(len(tracks_df), feature_dim)).astype(np.float16)

    np.save(features_dir / "test_features.npy", features)
    tracks_df.to_parquet(features_dir / "test_tracks.parquet", index=False)
    manifest = {
        "schema_version": "1.0",
        "extraction_mode": extraction_mode,
        "feature_dim": feature_dim,
        "feature_dtype": "float16",
    }
    (features_dir / "extraction_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    split_df = pd.DataFrame(split_rows, columns=list(CVB_COLUMNS))
    if write_split_csv:
        split_df.to_csv(splits_dir / "cvb_test.csv", index=False, lineterminator="\n")

    return features_dir, splits_dir, split_df


def _create_synthetic_temporal_checkpoints(
    tmp_path: Path,
    *,
    archs: tuple[str, ...] = VALID_TEMPORAL_ARCHS,
    feature_dim: int = 16,
    use_kinematics: bool = True,
    kinematics_mean: tuple[float, ...] | None = None,
    kinematics_std: tuple[float, ...] | None = None,
    window_size: int = 6,
    window_stride: int = 3,
    min_valid_frames: int = 3,
    fps: float = 5.0,
    extraction_mode: str = "bytetrack",
) -> dict[str, Path]:
    """Salva checkpoints temporais sintéticos congelados em CPU para GRU/LSTM/Transformer."""
    ckpt_dir = tmp_path / "temporal_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    mean_vals = (
        tuple(0.1 * i for i in range(len(KINEMATICS_COLUMNS)))
        if kinematics_mean is None
        else kinematics_mean
    )
    std_vals = (
        tuple(1.0 + 0.05 * i for i in range(len(KINEMATICS_COLUMNS)))
        if kinematics_std is None
        else kinematics_std
    )
    input_dim = feature_dim + (len(KINEMATICS_COLUMNS) if use_kinematics else 0)

    paths: dict[str, Path] = {}
    for idx, arch in enumerate(archs):
        torch.manual_seed(300 + idx)
        kwargs: dict[str, Any] = (
            {"d_model": 16, "hidden_size": 8, "num_layers": 1, "dropout": 0.0}
            if arch in ("gru", "lstm")
            else {"d_model": 16, "nhead": 4, "dim_feedforward": 32, "num_layers": 1, "dropout": 0.0}
        )
        model = build_temporal_model(arch, input_dim=input_dim, **kwargs)
        ckpt_path = ckpt_dir / f"behavior_{arch}_seed42_best.pt"
        save_temporal_checkpoint(
            ckpt_path,
            model,
            feature_dim=feature_dim,
            use_kinematics=use_kinematics,
            kinematics_cols=KINEMATICS_COLUMNS,
            kinematics_mean=list(mean_vals) if use_kinematics else None,
            kinematics_std=list(std_vals) if use_kinematics else None,
            window_size=window_size,
            window_stride=window_stride,
            min_valid_frames=min_valid_frames,
            fps=fps,
            class_names=CANONICAL_BEHAVIORS,
            extraction_mode=extraction_mode,
            seed=42,
            best_epoch=5 + idx,
            val_metrics={"f1_macro": 0.70 + 0.05 * idx, "accuracy": 0.75 + 0.04 * idx},
        )
        paths[arch] = ckpt_path
    return paths


def _create_synthetic_yolo_artifacts(tmp_path: Path) -> tuple[Path, Path]:
    """Cria pesos YOLO sintéticos e data.yaml mínimo para validação test-only."""
    yolo_dir = tmp_path / "yolo_artifacts"
    yolo_dir.mkdir(parents=True, exist_ok=True)
    weights_path = yolo_dir / "yolo_cvb_yolo11n_seed42_best.pt"
    weights_path.write_bytes(b"frozen-yolo-detector-weights-v1")
    data_yaml = yolo_dir / "data.yaml"
    data_yaml.write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: cow\n",
        encoding="utf-8",
    )
    return weights_path, data_yaml


class TestModuloBSplitIsolationAndPrechecks:
    @pytest.mark.parametrize("bad_split", ["train", "val", "dev", "", None])
    def test_modulo_b_validate_test_split_rejects_non_test(self, bad_split: object) -> None:
        from train.evaluate_test_modulo_b import validate_test_split as validate_mod_b_split

        with pytest.raises(ValueError, match="RNF02|test"):
            validate_mod_b_split(bad_split)  # type: ignore[arg-type]

    def test_modulo_b_rejects_non_test_split_before_io_or_mlflow(self, tmp_path: Path) -> None:
        from train.evaluate_test_modulo_b import evaluate_test_modulo_b
        from train.evaluate_test_modulo_b import main as main_b

        output_dir = tmp_path / "out_b"
        mlruns_dir = tmp_path / "mlruns_b"
        missing_ckpt = tmp_path / "missing.pt"

        with pytest.raises(ValueError, match="RNF02|test"):
            evaluate_test_modulo_b(
                features_dir=tmp_path / "missing_feats",
                splits_dir=tmp_path / "missing_splits",
                output_dir=output_dir,
                lstm_checkpoint=missing_ckpt,
                split="val",
                log_mlflow=True,
                tracking_uri=mlruns_dir.resolve().as_uri(),
            )
        assert not output_dir.exists()
        assert not mlruns_dir.exists()

        with pytest.raises(ValueError, match="RNF02|test"):
            main_b(
                [
                    "--features-dir",
                    str(tmp_path / "missing_feats"),
                    "--splits-dir",
                    str(tmp_path / "missing_splits"),
                    "--output-dir",
                    str(output_dir),
                    "--lstm-checkpoint",
                    str(missing_ckpt),
                    "--split",
                    "train",
                ]
            )
        assert not output_dir.exists()

    def test_modulo_b_validates_yolo_pair_and_required_inputs_before_outputs(
        self, tmp_path: Path
    ) -> None:
        from train.evaluate_test_modulo_b import evaluate_test_modulo_b

        features_dir, splits_dir, _ = _create_synthetic_cvb_test_artifacts(tmp_path)
        ckpts = _create_synthetic_temporal_checkpoints(tmp_path)
        weights_path, data_yaml = _create_synthetic_yolo_artifacts(tmp_path)
        output_dir = tmp_path / "out_b"
        mlruns_dir = tmp_path / "mlruns_b"

        # Nenhum modelo fornecido
        with pytest.raises(ValueError):
            evaluate_test_modulo_b(
                features_dir=features_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                log_mlflow=True,
                tracking_uri=mlruns_dir.resolve().as_uri(),
            )
        assert not output_dir.exists()
        assert not mlruns_dir.exists()

        # Apenas --yolo-weights sem --yolo-data-yaml
        with pytest.raises(ValueError, match="yolo"):
            evaluate_test_modulo_b(
                features_dir=features_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                lstm_checkpoint=ckpts["lstm"],
                yolo_weights=weights_path,
            )
        assert not output_dir.exists()

        # Apenas --yolo-data-yaml sem --yolo-weights
        with pytest.raises(ValueError, match="yolo"):
            evaluate_test_modulo_b(
                features_dir=features_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                lstm_checkpoint=ckpts["lstm"],
                yolo_data_yaml=data_yaml,
            )
        assert not output_dir.exists()

        # Checkpoint temporal sem features_dir
        with pytest.raises(ValueError, match="features_dir"):
            evaluate_test_modulo_b(
                features_dir=None,
                splits_dir=splits_dir,
                output_dir=output_dir,
                lstm_checkpoint=ckpts["lstm"],
            )
        assert not output_dir.exists()

        # panel_bundle_dir sem o vencedor da validação ('lstm') avaliado
        bundle_dir = tmp_path / "bundle_no_winner"
        with pytest.raises(ValueError, match="lstm|validation_winner"):
            evaluate_test_modulo_b(
                features_dir=features_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                gru_checkpoint=ckpts["gru"],
                panel_bundle_dir=bundle_dir,
                device="cpu",
            )
        assert not output_dir.exists()
        assert not bundle_dir.exists()

    def test_modulo_b_missing_corrupt_or_mismatched_checkpoints_raise_before_outputs(
        self, tmp_path: Path
    ) -> None:
        from train.evaluate_test_modulo_b import evaluate_test_modulo_b

        features_dir, splits_dir, _ = _create_synthetic_cvb_test_artifacts(tmp_path)
        ckpts = _create_synthetic_temporal_checkpoints(tmp_path)
        output_dir = tmp_path / "out_b"
        mlruns_dir = tmp_path / "mlruns_b"

        # Checkpoint ausente -> FileNotFoundError
        with pytest.raises(FileNotFoundError):
            evaluate_test_modulo_b(
                features_dir=features_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                lstm_checkpoint=tmp_path / "nao_existe.pt",
                log_mlflow=True,
                tracking_uri=mlruns_dir.resolve().as_uri(),
                device="cpu",
            )
        assert not output_dir.exists()
        assert not mlruns_dir.exists()

        # Checkpoint corrompido -> ValueError
        corrupt_ckpt = tmp_path / "corrupt_temporal.pt"
        corrupt_ckpt.write_bytes(b"corrupt temporal checkpoint")
        with pytest.raises(ValueError):
            evaluate_test_modulo_b(
                features_dir=features_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                lstm_checkpoint=corrupt_ckpt,
                device="cpu",
            )
        assert not output_dir.exists()

        # Troca de arquitetura (GRU passado como LSTM) -> ValueError
        with pytest.raises(ValueError, match="arch|lstm|gru"):
            evaluate_test_modulo_b(
                features_dir=features_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                lstm_checkpoint=ckpts["gru"],
                device="cpu",
            )
        assert not output_dir.exists()

        # Checkpoint sem kinematics_mean/std quando use_kinematics=True -> ValueError
        payload = torch.load(ckpts["lstm"], map_location="cpu", weights_only=False)
        payload["kinematics_mean"] = None
        missing_kin_ckpt = tmp_path / "missing_kin.pt"
        torch.save(payload, missing_kin_ckpt)
        with pytest.raises(ValueError, match="kinematics"):
            evaluate_test_modulo_b(
                features_dir=features_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                lstm_checkpoint=missing_kin_ckpt,
                device="cpu",
            )
        assert not output_dir.exists()

        # feature_dim incompatível entre checkpoint e test_features.npy -> ValueError
        mismatch_ckpts = _create_synthetic_temporal_checkpoints(
            tmp_path / "mismatch_dim",
            archs=("lstm",),
            feature_dim=32,
        )
        with pytest.raises(ValueError, match="feature_dim"):
            evaluate_test_modulo_b(
                features_dir=features_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                lstm_checkpoint=mismatch_ckpts["lstm"],
                device="cpu",
            )
        assert not output_dir.exists()

    def test_modulo_b_rejects_unauthorized_clip_id_corrupt_artifacts_and_bad_bundle_manifest(
        self, tmp_path: Path
    ) -> None:
        from train.evaluate_test_modulo_b import evaluate_test_modulo_b

        features_dir, splits_dir, _ = _create_synthetic_cvb_test_artifacts(tmp_path)
        ckpts = _create_synthetic_temporal_checkpoints(tmp_path)
        output_dir = tmp_path / "out_b"
        mlruns_dir = tmp_path / "mlruns_b"

        # bundle_manifest.json corrompido pré-validado antes de escrever saídas/MLflow
        bad_bundle = tmp_path / "bad_bundle"
        bad_bundle.mkdir()
        (bad_bundle / BUNDLE_MANIFEST_FILENAME).write_text("{json invalido", encoding="utf-8")
        with pytest.raises(ValueError, match="bundle_manifest"):
            evaluate_test_modulo_b(
                features_dir=features_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                lstm_checkpoint=ckpts["lstm"],
                panel_bundle_dir=bad_bundle,
                log_mlflow=True,
                tracking_uri=mlruns_dir.resolve().as_uri(),
                device="cpu",
            )
        assert not output_dir.exists()
        assert not mlruns_dir.exists()

        # clip_id não pertencente a cvb_test.csv -> ValueError antes de outputs/MLflow
        leak_dir = tmp_path / "leak_case"
        leak_feats, leak_splits, _ = _create_synthetic_cvb_test_artifacts(
            leak_dir,
            clip_behaviors=[
                ("cvb_test_clip_01", "grazing", 1),
                ("clip_vazado_de_train", "drinking", 1),
            ],
        )
        # Remove clip_vazado_de_train do cvb_test.csv congelado
        csv_df = pd.read_csv(leak_splits / "cvb_test.csv")
        csv_df = csv_df[csv_df["clip_id"] != "clip_vazado_de_train"]
        csv_df.to_csv(leak_splits / "cvb_test.csv", index=False, lineterminator="\n")

        with pytest.raises(ValueError, match="clip_id|Vazamento|cvb_test"):
            evaluate_test_modulo_b(
                features_dir=leak_feats,
                splits_dir=leak_splits,
                output_dir=output_dir,
                lstm_checkpoint=ckpts["lstm"],
                log_mlflow=True,
                tracking_uri=mlruns_dir.resolve().as_uri(),
                device="cpu",
            )
        assert not output_dir.exists()
        assert not mlruns_dir.exists()

        # test_features.npy corrompido -> ValueError
        corrupt_dir = tmp_path / "corrupt_case"
        corrupt_feats, corrupt_splits, _ = _create_synthetic_cvb_test_artifacts(corrupt_dir)
        (corrupt_feats / "test_features.npy").write_bytes(b"not a npy file")
        with pytest.raises(ValueError):
            evaluate_test_modulo_b(
                features_dir=corrupt_feats,
                splits_dir=corrupt_splits,
                output_dir=output_dir,
                lstm_checkpoint=ckpts["lstm"],
                device="cpu",
            )
        assert not output_dir.exists()

        # test_features.npy ausente -> FileNotFoundError
        missing_dir = tmp_path / "missing_case"
        missing_feats, missing_splits, _ = _create_synthetic_cvb_test_artifacts(missing_dir)
        (missing_feats / "test_features.npy").unlink()
        with pytest.raises(FileNotFoundError):
            evaluate_test_modulo_b(
                features_dir=missing_feats,
                splits_dir=missing_splits,
                output_dir=output_dir,
                lstm_checkpoint=ckpts["lstm"],
                device="cpu",
            )
        assert not output_dir.exists()


class TestModuloBKinematicsLockAndReproducibility:
    def test_modulo_b_reuses_checkpoint_kinematics_without_fitting_on_test(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import data.cvb_temporal_dataset as ds_mod
        import train.evaluate_test_modulo_b as eval_b

        features_dir, splits_dir, _ = _create_synthetic_cvb_test_artifacts(tmp_path)
        custom_mean = tuple(10.0 + i for i in range(len(KINEMATICS_COLUMNS)))
        custom_std = tuple(2.0 + 0.25 * i for i in range(len(KINEMATICS_COLUMNS)))
        ckpts = _create_synthetic_temporal_checkpoints(
            tmp_path,
            archs=("lstm",),
            kinematics_mean=custom_mean,
            kinematics_std=custom_std,
            window_size=5,
            window_stride=2,
            min_valid_frames=3,
        )

        # Garante que fit_kinematics_stats nunca seja chamado durante avaliação test-only
        def _forbid_fit(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("fit_kinematics_stats não deve ser chamado sobre split='test'")

        monkeypatch.setattr(ds_mod, "fit_kinematics_stats", _forbid_fit)

        observed_stats: list[Any] = []
        observed_window_sizes: list[int] = []
        real_dataset_cls = eval_b.CVBTemporalWindowDataset

        class _SpyDataset(real_dataset_cls):
            def __init__(self, windows: Any, features: Any, **kwargs: Any) -> None:
                observed_stats.append(kwargs.get("kinematics_stats"))
                observed_window_sizes.append(int(kwargs.get("window_size", 0)))
                super().__init__(windows, features, **kwargs)

        monkeypatch.setattr(eval_b, "CVBTemporalWindowDataset", _SpyDataset)

        out_dir = tmp_path / "kin_out"
        evaluate_test_modulo_b = eval_b.evaluate_test_modulo_b
        evaluate_test_modulo_b(
            features_dir=features_dir,
            splits_dir=splits_dir,
            output_dir=out_dir,
            lstm_checkpoint=ckpts["lstm"],
            device="cpu",
        )

        assert len(observed_stats) == 1
        assert observed_window_sizes == [5]
        assert observed_stats[0] is not None
        assert observed_stats[0].mean == pytest.approx(custom_mean)
        assert observed_stats[0].std == pytest.approx(custom_std)

    def test_modulo_b_anti_reexecution_lock_requires_force_and_preserves_outputs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from train.evaluate_test_modulo_b import MANIFEST_FILENAME as MANIFEST_B
        from train.evaluate_test_modulo_b import evaluate_test_modulo_b
        from train.evaluate_test_modulo_b import main as main_b

        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        features_dir, splits_dir, _ = _create_synthetic_cvb_test_artifacts(tmp_path)
        ckpts = _create_synthetic_temporal_checkpoints(tmp_path, archs=("gru", "lstm"))
        output_dir = tmp_path / "eval_out_b"
        mlruns_dir = tmp_path / "mlruns_b"
        tracking_uri = mlruns_dir.resolve().as_uri()

        evaluate_test_modulo_b(
            features_dir=features_dir,
            splits_dir=splits_dir,
            output_dir=output_dir,
            gru_checkpoint=ckpts["gru"],
            lstm_checkpoint=ckpts["lstm"],
            log_mlflow=True,
            tracking_uri=tracking_uri,
            device="cpu",
        )

        manifest_path = output_dir / MANIFEST_B
        comparison_path = output_dir / "test_comparison_modulo_b.json"
        original_manifest = manifest_path.read_text(encoding="utf-8")
        original_comparison = comparison_path.read_text(encoding="utf-8")

        mlflow.set_tracking_uri(tracking_uri)
        assert len(mlflow.search_runs(experiment_names=[EXPERIMENT_MODULO_B])) == 2

        with pytest.raises(FileExistsError, match="RNF02"):
            evaluate_test_modulo_b(
                features_dir=features_dir,
                splits_dir=splits_dir,
                output_dir=output_dir,
                gru_checkpoint=ckpts["gru"],
                lstm_checkpoint=ckpts["lstm"],
                log_mlflow=True,
                tracking_uri=tracking_uri,
                device="cpu",
                force=False,
            )

        assert manifest_path.read_text(encoding="utf-8") == original_manifest
        assert comparison_path.read_text(encoding="utf-8") == original_comparison
        assert len(mlflow.search_runs(experiment_names=[EXPERIMENT_MODULO_B])) == 2

        rc = main_b(
            [
                "--features-dir",
                str(features_dir),
                "--splits-dir",
                str(splits_dir),
                "--output-dir",
                str(output_dir),
                "--gru-checkpoint",
                str(ckpts["gru"]),
                "--lstm-checkpoint",
                str(ckpts["lstm"]),
                "--device",
                "cpu",
                "--force",
            ]
        )
        assert rc == 0
        assert manifest_path.is_file()

    def test_modulo_b_deterministic_outputs_across_repeated_seeded_runs(
        self, tmp_path: Path
    ) -> None:
        from train.evaluate_test_modulo_b import evaluate_test_modulo_b

        features_dir, splits_dir, _ = _create_synthetic_cvb_test_artifacts(tmp_path)
        ckpts = _create_synthetic_temporal_checkpoints(tmp_path)

        out_a = tmp_path / "run_a_b"
        out_b = tmp_path / "run_b_b"
        for out_dir in (out_a, out_b):
            evaluate_test_modulo_b(
                features_dir=features_dir,
                splits_dir=splits_dir,
                output_dir=out_dir,
                gru_checkpoint=ckpts["gru"],
                lstm_checkpoint=ckpts["lstm"],
                transformer_checkpoint=ckpts["transformer"],
                seed=42,
                device="cpu",
            )

        for arch in VALID_TEMPORAL_ARCHS:
            df_a = pd.read_parquet(out_a / f"test_predictions_{arch}_seed42.parquet")
            df_b = pd.read_parquet(out_b / f"test_predictions_{arch}_seed42.parquet")
            pd.testing.assert_frame_equal(df_a, df_b)


class TestModuloBYoloTemporalComparisonAndMlflow:
    def test_modulo_b_yolo_test_eval_disables_mlflow_callback_and_logs_metrics(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from contextlib import contextmanager

        import train.evaluate_test_modulo_b as eval_b

        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        weights_path, data_yaml = _create_synthetic_yolo_artifacts(tmp_path)
        output_dir = tmp_path / "yolo_only_out"
        mlruns_dir = tmp_path / "mlruns_yolo"
        tracking_uri = mlruns_dir.resolve().as_uri()

        callback_disabled = {"entered": False, "exited": False}
        real_disable_cm = eval_b._disable_ultralytics_mlflow_callback

        @contextmanager
        def _spy_disable_callback() -> Any:
            callback_disabled["entered"] = True
            with real_disable_cm():
                yield
            callback_disabled["exited"] = True

        monkeypatch.setattr(eval_b, "_disable_ultralytics_mlflow_callback", _spy_disable_callback)

        recorded_val_kwargs: dict[str, Any] = {}

        class _FakeYOLOVal:
            def __init__(self, weights: str) -> None:
                self.weights = weights

            def val(self, **kwargs: Any) -> Any:
                assert callback_disabled["entered"] is True
                assert callback_disabled["exited"] is False
                recorded_val_kwargs.update(kwargs)
                return SimpleNamespace(
                    results_dict={
                        "metrics/mAP50(B)": 0.891,
                        "metrics/mAP50-95(B)": 0.642,
                        "metrics/precision(B)": 0.875,
                        "metrics/recall(B)": 0.840,
                    }
                )

        result = eval_b.evaluate_test_modulo_b(
            output_dir=output_dir,
            yolo_weights=weights_path,
            yolo_data_yaml=data_yaml,
            yolo_imgsz=640,
            yolo_batch=16,
            seed=42,
            num_workers=0,
            device="cpu",
            log_mlflow=True,
            tracking_uri=tracking_uri,
            yolo_model_factory=_FakeYOLOVal,
        )

        assert callback_disabled == {"entered": True, "exited": True}
        assert recorded_val_kwargs["data"] == str(data_yaml)
        assert recorded_val_kwargs["split"] == "test"
        assert recorded_val_kwargs["imgsz"] == 640
        assert recorded_val_kwargs["batch"] == 16
        assert recorded_val_kwargs["device"] == "cpu"
        assert recorded_val_kwargs["workers"] == 0
        assert recorded_val_kwargs["plots"] is False
        assert recorded_val_kwargs["save"] is False
        assert recorded_val_kwargs["verbose"] is False

        yolo_manifest = result["manifest"]["yolo"]
        assert yolo_manifest["weights_path"] == str(weights_path)
        assert yolo_manifest["sha256"] == _sha256_file(weights_path)
        assert yolo_manifest["data_yaml"] == str(data_yaml)
        assert yolo_manifest["metrics"]["test_mAP50"] == pytest.approx(0.891)
        assert yolo_manifest["metrics"]["test_mAP50_95"] == pytest.approx(0.642)
        assert yolo_manifest["metrics"]["test_precision"] == pytest.approx(0.875)
        assert yolo_manifest["metrics"]["test_recall"] == pytest.approx(0.840)

        assert list(mlruns_dir.rglob("*.pt")) == []
        mlflow.set_tracking_uri(tracking_uri)
        runs_df = mlflow.search_runs(experiment_names=[EXPERIMENT_MODULO_B])
        assert len(runs_df) == 1
        row = runs_df.iloc[0]
        assert row["tags.split"] == "test"
        assert str(row["params.seed"]) == "42"
        assert str(row["params.selected_on_val"]) == "True"
        assert str(row["params.checkpoint_sha256"]) == _sha256_file(weights_path)
        assert row["tags.stage"] == "yolo_detector"
        assert float(row["metrics.test_mAP50"]) == pytest.approx(0.891)
        assert float(row["metrics.test_mAP50_95"]) == pytest.approx(0.642)
        assert float(row["metrics.test_precision"]) == pytest.approx(0.875)
        assert float(row["metrics.test_recall"]) == pytest.approx(0.840)

    def test_modulo_b_end_to_end_cpu_all_archs_metrics_parquet_comparison_and_manifest(
        self, tmp_path: Path
    ) -> None:
        from train.evaluate_test_modulo_b import (
            COMPARISON_JSON_FILENAME as COMPARISON_JSON_B,
        )
        from train.evaluate_test_modulo_b import (
            COMPARISON_MD_FILENAME as COMPARISON_MD_B,
        )
        from train.evaluate_test_modulo_b import (
            MANIFEST_FILENAME as MANIFEST_B,
        )
        from train.evaluate_test_modulo_b import evaluate_test_modulo_b

        features_dir, splits_dir, cvb_test_df = _create_synthetic_cvb_test_artifacts(tmp_path)
        ckpts = _create_synthetic_temporal_checkpoints(tmp_path)
        weights_path, data_yaml = _create_synthetic_yolo_artifacts(tmp_path)
        output_dir = tmp_path / "eval_all_b"

        class _FakeYOLOBox:
            def __init__(self, weights: str) -> None:
                self.weights = weights

            def val(self, **kwargs: Any) -> Any:
                return SimpleNamespace(box=SimpleNamespace(map50=0.88, map=0.61, mp=0.86, mr=0.83))

        result = evaluate_test_modulo_b(
            features_dir=features_dir,
            splits_dir=splits_dir,
            output_dir=output_dir,
            gru_checkpoint=ckpts["gru"],
            lstm_checkpoint=ckpts["lstm"],
            transformer_checkpoint=ckpts["transformer"],
            yolo_weights=weights_path,
            yolo_data_yaml=data_yaml,
            seed=42,
            device="cpu",
            yolo_model_factory=_FakeYOLOBox,
        )

        comp_json_path = output_dir / COMPARISON_JSON_B
        comp_md_path = output_dir / COMPARISON_MD_B
        manifest_path = output_dir / MANIFEST_B
        assert comp_json_path.is_file()
        assert comp_md_path.is_file()
        assert manifest_path.is_file()

        comparison = json.loads(comp_json_path.read_text(encoding="utf-8"))
        assert comparison["schema_version"] == SCHEMA_VERSION
        assert comparison["module"] == "modulo_b"
        assert comparison["split"] == "test"
        assert comparison["seed"] == 42
        assert comparison["num_clips"] == len(cvb_test_df)
        assert comparison["selected_on_val"] == "lstm"
        assert comparison["post_test_reselection_allowed"] is False
        assert comparison["yolo"]["test_mAP50"] == pytest.approx(0.88)

        allowed_clips = set(cvb_test_df["clip_id"].tolist())
        behavior_to_idx = {beh: idx for idx, beh in enumerate(CANONICAL_BEHAVIORS)}

        for arch in VALID_TEMPORAL_ARCHS:
            parquet_path = output_dir / f"test_predictions_{arch}_seed42.parquet"
            assert parquet_path.is_file()
            pred_df = pd.read_parquet(parquet_path)
            assert tuple(pred_df.columns) == MODULE_B_REQUIRED_COLUMNS
            assert len(pred_df) > 0
            assert set(pred_df["clip_id"].astype(str)).issubset(allowed_clips)

            prob_cols = [f"prob_{beh}" for beh in CANONICAL_BEHAVIORS]
            prob_sums = pred_df[prob_cols].sum(axis=1).to_numpy(dtype=np.float32)
            np.testing.assert_allclose(prob_sums, np.ones_like(prob_sums), atol=1e-5)
            assert bool(((pred_df["confidence"] >= 0.0) & (pred_df["confidence"] <= 1.0)).all())

            y_true = [behavior_to_idx[b] for b in pred_df["true_behavior"].tolist()]
            y_pred = [behavior_to_idx[b] for b in pred_df["pred_behavior"].tolist()]
            expected = compute_behavior_metrics(y_true, y_pred, class_names=CANONICAL_BEHAVIORS)

            entry = comparison["models"][arch]
            assert entry["architecture"] == arch
            assert entry["selected_on_val"] is (arch == "lstm")
            assert entry["checkpoint_sha256"] == _sha256_file(ckpts[arch])
            assert entry["predictions_sha256"] == _sha256_file(parquet_path)
            assert entry["f1_macro_present"] == pytest.approx(expected["f1_macro_present"])
            assert entry["f1_macro_all"] == pytest.approx(expected["f1_macro_all_classes"])
            assert entry["accuracy"] == pytest.approx(expected["accuracy"])
            assert entry["f1_weighted"] == pytest.approx(expected["f1_weighted"])
            assert entry["f1_per_class"] == expected["f1_per_class"]
            assert entry["support_per_class"] == expected["support_per_class"]
            assert entry["confusion_matrix"] == expected["confusion_matrix"]
            assert entry["support_per_class"]["running"] == 0

        md_text = comp_md_path.read_text(encoding="utf-8")
        md_text.encode("cp1252")  # Garante compatibilidade com stdout Windows cp1252
        for token in ("gru", "lstm", "transformer", "YOLO", "RNF02", "ADR-0012"):
            assert token in md_text

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["schema_version"] == SCHEMA_VERSION
        assert manifest["module"] == "modulo_b"
        assert manifest["split"] == "test"
        assert manifest["seed"] == 42
        assert manifest["num_clips"] == len(cvb_test_df)
        assert manifest["num_windows"] > 0
        assert manifest["validation_winner"] == "lstm"
        assert manifest["status"] == "completed"
        assert manifest["mlflow_run_ids"] == {}
        assert manifest["yolo"]["sha256"] == _sha256_file(weights_path)
        for arch in VALID_TEMPORAL_ARCHS:
            assert manifest["checkpoints"][arch]["sha256"] == _sha256_file(ckpts[arch])
            assert manifest["checkpoints"][arch]["architecture"] == arch
        assert isinstance(manifest["git_commit"], str) and len(manifest["git_commit"]) > 0
        assert isinstance(manifest["timestamp_utc"], str) and len(manifest["timestamp_utc"]) > 0
        assert result["manifest"]["status"] == "completed"

    def test_modulo_b_mlflow_logging_without_binary_artifacts_and_lazy_import(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from train.evaluate_test_modulo_b import MANIFEST_FILENAME as MANIFEST_B
        from train.evaluate_test_modulo_b import main as main_b

        # Verifica que importar train.evaluate_test_modulo_b não carrega mlflow
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, train.evaluate_test_modulo_b; print('mlflow' in sys.modules)",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == "False"

        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        features_dir, splits_dir, _ = _create_synthetic_cvb_test_artifacts(tmp_path)
        ckpts = _create_synthetic_temporal_checkpoints(tmp_path)
        output_dir = tmp_path / "mlflow_out_b"
        mlruns_dir = tmp_path / "mlruns_all_b"
        tracking_uri = mlruns_dir.resolve().as_uri()

        rc = main_b(
            [
                "--features-dir",
                str(features_dir),
                "--splits-dir",
                str(splits_dir),
                "--output-dir",
                str(output_dir),
                "--gru-checkpoint",
                str(ckpts["gru"]),
                "--lstm-checkpoint",
                str(ckpts["lstm"]),
                "--transformer-checkpoint",
                str(ckpts["transformer"]),
                "--seed",
                "42",
                "--device",
                "cpu",
                "--log-mlflow",
                "--tracking-uri",
                tracking_uri,
            ]
        )
        assert rc == 0

        forbidden_files = (
            list(mlruns_dir.rglob("*.pt"))
            + list(mlruns_dir.rglob("*.pth"))
            + list(mlruns_dir.rglob("*.npy"))
            + list(mlruns_dir.rglob("*.parquet"))
        )
        assert forbidden_files == []

        mlflow.set_tracking_uri(tracking_uri)
        runs_df = mlflow.search_runs(experiment_names=[EXPERIMENT_MODULO_B])
        assert len(runs_df) == 3
        assert set(runs_df["tags.split"].tolist()) == {"test"}
        assert set(runs_df["params.arch"].tolist()) == {"gru", "lstm", "transformer"}

        for arch, expected_selected in (
            ("gru", "False"),
            ("lstm", "True"),
            ("transformer", "False"),
        ):
            row = runs_df.loc[runs_df["params.arch"] == arch].iloc[0]
            assert str(row["params.seed"]) == "42"
            assert str(row["params.selected_on_val"]) == expected_selected
            assert str(row["params.checkpoint_sha256"]) == _sha256_file(ckpts[arch])
            for metric_col in (
                "metrics.test_f1_macro_present",
                "metrics.test_f1_macro_all",
                "metrics.test_accuracy",
                "metrics.test_f1_weighted",
            ):
                assert pd.notna(row[metric_col])

        manifest = json.loads((output_dir / MANIFEST_B).read_text(encoding="utf-8"))
        assert set(manifest["mlflow_run_ids"].keys()) == {"gru", "lstm", "transformer"}
        assert set(manifest["mlflow_run_ids"].values()) == set(runs_df["run_id"].tolist())


class TestModuloBPanelBundleAndEndToEndSimulatedDay:
    def test_modulo_b_panel_bundle_exports_only_lstm_and_preserves_module_a(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from train.evaluate_test_modulo_b import evaluate_test_modulo_b

        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        features_dir, splits_dir, _ = _create_synthetic_cvb_test_artifacts(tmp_path)
        ckpts = _create_synthetic_temporal_checkpoints(tmp_path)
        weights_path, data_yaml = _create_synthetic_yolo_artifacts(tmp_path)
        output_dir = tmp_path / "eval_out_b"
        bundle_dir = tmp_path / "panel_test_bundle"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        mlruns_dir = tmp_path / "mlruns_bundle_b"

        existing_module_a_entry = {
            "model_name": "multiclass",
            "mode": "multiclass",
            "checkpoint_sha256": "deadbeef",
            "predictions_filename": DEFAULT_MODULE_A_FILENAME,
            "predictions_sha256": "cafebabe",
        }
        (bundle_dir / BUNDLE_MANIFEST_FILENAME).write_text(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "module_a": existing_module_a_entry,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        class _FakeYOLO:
            def __init__(self, weights: str) -> None:
                self.weights = weights

            def val(self, **kwargs: Any) -> Any:
                return SimpleNamespace(
                    results_dict={
                        "metrics/mAP50(B)": 0.90,
                        "metrics/mAP50-95(B)": 0.65,
                        "metrics/precision(B)": 0.88,
                        "metrics/recall(B)": 0.85,
                    }
                )

        evaluate_test_modulo_b(
            features_dir=features_dir,
            splits_dir=splits_dir,
            output_dir=output_dir,
            gru_checkpoint=ckpts["gru"],
            lstm_checkpoint=ckpts["lstm"],
            transformer_checkpoint=ckpts["transformer"],
            yolo_weights=weights_path,
            yolo_data_yaml=data_yaml,
            panel_bundle_dir=bundle_dir,
            log_mlflow=True,
            tracking_uri=mlruns_dir.resolve().as_uri(),
            device="cpu",
            yolo_model_factory=_FakeYOLO,
        )

        bundle_parquet = bundle_dir / DEFAULT_MODULE_B_FILENAME
        assert bundle_parquet.is_file()
        lstm_parquet = output_dir / "test_predictions_lstm_seed42.parquet"
        gru_parquet = output_dir / "test_predictions_gru_seed42.parquet"
        assert bundle_parquet.read_bytes() == lstm_parquet.read_bytes()
        assert bundle_parquet.read_bytes() != gru_parquet.read_bytes()

        bundle_manifest = json.loads(
            (bundle_dir / BUNDLE_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
        assert bundle_manifest["schema_version"] == SCHEMA_VERSION
        assert bundle_manifest["module_a"] == existing_module_a_entry

        mod_b = bundle_manifest["module_b"]
        assert mod_b["model_name"] == "lstm"
        assert mod_b["checkpoint_path"] == str(ckpts["lstm"])
        assert mod_b["checkpoint_sha256"] == _sha256_file(ckpts["lstm"])
        assert mod_b["predictions_filename"] == DEFAULT_MODULE_B_FILENAME
        assert mod_b["predictions_sha256"] == _sha256_file(bundle_parquet)
        assert mod_b["mlflow_run_id"]
        assert mod_b["yolo"]["checkpoint_sha256"] == _sha256_file(weights_path)
        assert mod_b["yolo"]["mlflow_run_id"]

    def test_end_to_end_modulo_a_and_modulo_b_bundles_load_in_simulated_day(
        self, tmp_path: Path
    ) -> None:
        from train.evaluate_test_modulo_b import evaluate_test_modulo_b

        fbsi_test_df = load_fbsi_test_split(REAL_SPLITS_DIR)
        cvb_test_df = load_cvb_test_split(REAL_SPLITS_DIR)

        # 1. Módulo A: avalia todos os 227 itens reais do fbsi_test.csv em imagens sintéticas
        fbsi_dir = tmp_path / "fbsi_real_layout"
        for _, row in fbsi_test_df.iterrows():
            img_path = fbsi_dir / Path(str(row["image_path"]))
            img_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (48, 48), color=(90, 90, 90)).save(img_path)

        multiclass_ckpt, ordinal_ckpt = _create_synthetic_checkpoints(tmp_path, image_size=48)
        bundle_dir = tmp_path / "panel_test_bundle"
        evaluate_test_modulo_a(
            multiclass_checkpoint=multiclass_ckpt,
            ordinal_checkpoint=ordinal_ckpt,
            images_dir=fbsi_dir,
            splits_dir=REAL_SPLITS_DIR,
            output_dir=tmp_path / "out_a",
            panel_bundle_dir=bundle_dir,
            batch_size=64,
            device="cpu",
        )

        # 2. Módulo B: avalia todos os 76 clipes reais do cvb_test.csv com features sintéticas
        clip_specs = [
            (
                str(row["clip_id"]),
                str(row["dominant_behavior"])
                if str(row["dominant_behavior"]) in CANONICAL_BEHAVIORS
                else "other",
                -1 if idx % 5 == 0 else 1,
            )
            for idx, row in cvb_test_df.iterrows()
        ]
        features_dir, _, _ = _create_synthetic_cvb_test_artifacts(
            tmp_path,
            clip_behaviors=clip_specs,
            write_split_csv=False,
        )
        ckpts_b = _create_synthetic_temporal_checkpoints(tmp_path)
        evaluate_test_modulo_b(
            features_dir=features_dir,
            splits_dir=REAL_SPLITS_DIR,
            output_dir=tmp_path / "out_b",
            gru_checkpoint=ckpts_b["gru"],
            lstm_checkpoint=ckpts_b["lstm"],
            transformer_checkpoint=ckpts_b["transformer"],
            panel_bundle_dir=bundle_dir,
            device="cpu",
        )

        # 3. Valida bundle_manifest.json combinado + load_simulated_day end-to-end
        bundle_manifest = json.loads(
            (bundle_dir / BUNDLE_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
        assert bundle_manifest["schema_version"] == SCHEMA_VERSION
        assert bundle_manifest["module_a"]["model_name"] == "multiclass"
        assert bundle_manifest["module_b"]["model_name"] == "lstm"

        day = load_simulated_day(
            splits_dir=REAL_SPLITS_DIR,
            bundle_dir=bundle_dir,
            seed=42,
        )
        assert day.schema_version == SCHEMA_VERSION
        assert day.data_origin == "frozen_test_predictions"
        assert day.metadata["fbsi_test_pool_size"] == len(fbsi_test_df)
        assert day.metadata["cvb_test_pool_size"] == len(cvb_test_df)
        assert len(day.lots) == 4

        allowed_name_ids = set(fbsi_test_df["name_id"].astype(str))
        allowed_clip_ids = set(cvb_test_df["clip_id"].astype(str))
        for lot in day.lots:
            assert {r.name_id for r in lot.bunk_readings}.issubset(allowed_name_ids)
            assert {cid for h in lot.hourly_activities for cid in h.clip_ids}.issubset(
                allowed_clip_ids
            )


def test_modulo_b_cli_arg_parser_defaults(tmp_path: Path) -> None:
    from train.evaluate_test_modulo_b import _build_arg_parser as build_arg_parser_b

    parser = build_arg_parser_b()
    args = parser.parse_args(
        [
            "--features-dir",
            str(tmp_path / "feats"),
            "--lstm-checkpoint",
            str(tmp_path / "lstm.pt"),
        ]
    )
    assert args.split == "test"
    assert args.seed == 42
    assert args.batch_size == 64
    assert args.num_workers == 0
    assert args.device == "auto"
    assert args.yolo_imgsz == 640
    assert args.yolo_batch == 16
    assert args.validation_winner == "lstm"
    assert args.force is False
    assert args.log_mlflow is False
    assert args.panel_bundle_dir is None
