"""Testes TDD em CPU da avaliação final somente-teste (Módulo A / RNF02)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import pytest
import torch
from PIL import Image

from app.simulated_day import (
    CANONICAL_BEHAVIORS,
    DEFAULT_MODULE_A_FILENAME,
    DEFAULT_MODULE_B_FILENAME,
    MODULE_A_REQUIRED_COLUMNS,
    SCHEMA_VERSION,
    load_cvb_test_split,
    load_fbsi_test_split,
    load_simulated_day,
)
from data.fbsi_dataset import IMAGENET_MEAN, IMAGENET_STD, SDSU_SCORES, score_to_index
from data.splits import FBSI_COLUMNS
from models.bunk_action import compute_action_impact
from models.bunk_score import BunkScoreModel, save_bunk_score_checkpoint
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
from train.tracking import EXPERIMENT_MODULO_A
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
