"""Testes unitários do módulo de rastreamento MLflow (train/tracking.py)."""

from __future__ import annotations

import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from train import tracking


class TestTrackingUriResolution(unittest.TestCase):
    """Testa a prioridade de resolução da URI de tracking."""

    def test_env_var_has_highest_priority(self) -> None:
        custom_uri = "file:///tmp/custom_mlruns"
        with patch.dict(os.environ, {"MLFLOW_TRACKING_URI": custom_uri}, clear=False):
            uri = tracking.resolve_tracking_uri()
        self.assertEqual(uri, custom_uri)

    def test_uses_google_drive_when_mounted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_drive = Path(tmp) / "MyDrive"
            fake_drive.mkdir()
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                uri = tracking.resolve_tracking_uri(
                    drive_mount=fake_drive,
                    project_dirname="painel-confinamento",
                )

            expected = (fake_drive / "painel-confinamento" / "mlflow" / "mlruns").resolve().as_uri()
            self.assertEqual(uri, expected)

    def test_falls_back_to_local_dir_when_drive_not_mounted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_drive = Path(tmp) / "nao_existe"
            local_dir = Path(tmp) / "mlruns_local"
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                uri = tracking.resolve_tracking_uri(
                    drive_mount=missing_drive,
                    local_dir=local_dir,
                )

            self.assertEqual(uri, local_dir.resolve().as_uri())


class TestDriveWorkspace(unittest.TestCase):
    """Testa o provisionamento de diretórios do workspace no Google Drive."""

    def test_ensure_drive_workspace_creates_expected_dirs_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_drive = Path(tmp) / "MyDrive"
            fake_drive.mkdir()

            paths_first = tracking.ensure_drive_workspace(
                drive_mount=fake_drive,
                project_dirname="painel-confinamento",
            )
            paths_second = tracking.ensure_drive_workspace(
                drive_mount=fake_drive,
                project_dirname="painel-confinamento",
            )

            expected_root = fake_drive / "painel-confinamento"
            expected = {
                "root": expected_root,
                "dados": expected_root / "dados",
                "checkpoints": expected_root / "checkpoints",
                "mlruns": expected_root / "mlflow" / "mlruns",
            }

            self.assertEqual(set(paths_first.keys()), {"root", "dados", "checkpoints", "mlruns"})
            self.assertEqual(paths_first, expected)
            self.assertEqual(paths_second, expected)
            for path in paths_first.values():
                self.assertTrue(path.is_dir())

    def test_ensure_drive_workspace_allows_missing_drive_when_not_required(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            custom_root = Path(tmp) / "custom_drive"
            paths = tracking.ensure_drive_workspace(
                drive_mount=custom_root,
                project_dirname="painel-confinamento",
                require_drive=False,
            )

            for path in paths.values():
                self.assertTrue(path.is_dir())

    def test_ensure_drive_workspace_raises_when_drive_required_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_drive = Path(tmp) / "nao_montado"
            with self.assertRaises(FileNotFoundError) as ctx:
                tracking.ensure_drive_workspace(
                    drive_mount=missing_drive,
                    require_drive=True,
                )

            self.assertIn(str(missing_drive), str(ctx.exception))
            self.assertFalse(missing_drive.exists())


class TestMlflowConfiguration(unittest.TestCase):
    """Testa a configuração de MLflow, Ultralytics e o context manager de runs."""

    def test_configure_mlflow_resolves_uri_creates_dir_and_sets_experiment(self) -> None:
        fake_mlflow = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            fake_drive = Path(tmp) / "MyDrive"
            fake_drive.mkdir()
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.object(tracking, "_get_mlflow", return_value=fake_mlflow),
            ):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                uri = tracking.configure_mlflow(
                    experiment_name=tracking.EXPERIMENT_MODULO_A,
                    drive_mount=fake_drive,
                )

            expected_dir = fake_drive / "painel-confinamento" / "mlflow" / "mlruns"
            self.assertEqual(uri, expected_dir.resolve().as_uri())
            self.assertTrue(expected_dir.is_dir())
            fake_mlflow.set_tracking_uri.assert_called_once_with(uri)
            fake_mlflow.set_experiment.assert_called_once_with(tracking.EXPERIMENT_MODULO_A)

    def test_load_runs_dataframe_configures_mlflow_and_searches_runs(self) -> None:
        fake_mlflow = MagicMock()
        sentinel_df = MagicMock(name="runs_df")
        fake_mlflow.search_runs.return_value = sentinel_df

        with tempfile.TemporaryDirectory() as tmp:
            fake_drive = Path(tmp) / "MyDrive"
            fake_drive.mkdir()
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.object(tracking, "_get_mlflow", return_value=fake_mlflow),
                patch.object(
                    tracking,
                    "configure_mlflow",
                    wraps=tracking.configure_mlflow,
                ) as mock_configure,
            ):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                result = tracking.load_runs_dataframe(
                    experiment_name=tracking.EXPERIMENT_MODULO_B,
                    drive_mount=fake_drive,
                )

            self.assertIs(result, sentinel_df)
            mock_configure.assert_called_once_with(
                experiment_name=tracking.EXPERIMENT_MODULO_B,
                tracking_uri=None,
                drive_mount=fake_drive,
                project_dirname=tracking.DEFAULT_PROJECT_DIRNAME,
                local_dir=tracking.DEFAULT_LOCAL_MLRUNS,
            )
            fake_mlflow.search_runs.assert_called_once_with(
                experiment_names=[tracking.EXPERIMENT_MODULO_B]
            )

    def test_configure_ultralytics_sets_env_and_creates_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_drive = Path(tmp) / "MyDrive"
            fake_drive.mkdir()
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                os.environ.pop("MLFLOW_EXPERIMENT_NAME", None)
                uri = tracking.configure_ultralytics_mlflow(
                    experiment_name=tracking.EXPERIMENT_MODULO_B,
                    drive_mount=fake_drive,
                )

                self.assertEqual(os.environ["MLFLOW_TRACKING_URI"], uri)
                self.assertEqual(
                    os.environ["MLFLOW_EXPERIMENT_NAME"],
                    tracking.EXPERIMENT_MODULO_B,
                )
                self.assertEqual(os.environ["MLFLOW_ALLOW_FILE_STORE"], "true")
                expected_dir = fake_drive / "painel-confinamento" / "mlflow" / "mlruns"
                self.assertTrue(expected_dir.is_dir())

    def test_start_experiment_run_rejects_invalid_split(self) -> None:
        with self.assertRaises(ValueError):
            with tracking.start_experiment_run(
                tracking.EXPERIMENT_MODULO_A,
                split="train",
            ):
                pass

    def test_start_experiment_run_logs_default_tags_and_params(self) -> None:
        fake_mlflow = MagicMock()
        fake_run = MagicMock(name="run")

        @contextmanager
        def _fake_start_run(run_name: str | None = None):
            yield fake_run

        fake_mlflow.start_run.side_effect = _fake_start_run

        with tempfile.TemporaryDirectory() as tmp:
            fake_drive = Path(tmp) / "MyDrive"
            fake_drive.mkdir()

            with (
                patch.dict(os.environ, {}, clear=False),
                patch.object(tracking, "_get_mlflow", return_value=fake_mlflow),
                patch.object(tracking, "get_git_commit", return_value="abc1234"),
            ):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                with tracking.start_experiment_run(
                    tracking.EXPERIMENT_MODULO_A,
                    run_name="resnet50-ordinal",
                    seed=42,
                    split="val",
                    params={"model": "resnet50", "lr": 1e-4},
                    tags={"loss": "ordinal"},
                    drive_mount=fake_drive,
                ) as run:
                    self.assertIs(run, fake_run)

            fake_mlflow.set_tracking_uri.assert_called_once()
            fake_mlflow.set_experiment.assert_called_once_with(tracking.EXPERIMENT_MODULO_A)
            fake_mlflow.start_run.assert_called_once_with(run_name="resnet50-ordinal")
            fake_mlflow.set_tags.assert_called_once_with(
                {
                    "seed": "42",
                    "split": "val",
                    "git_commit": "abc1234",
                    "environment": "colab",
                    "loss": "ordinal",
                }
            )
            fake_mlflow.log_params.assert_called_once_with({"model": "resnet50", "lr": 1e-4})


def test_real_mlflow_file_store_roundtrip(tmp_path: Path) -> None:
    """Teste de integração real com MLflow em modo file:// (executado no CI e no Colab)."""
    mlflow = pytest.importorskip("mlflow")

    missing_drive = tmp_path / "drive_nao_montado"
    local_mlruns = tmp_path / "mlruns_real"

    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("MLFLOW_TRACKING_URI", None)
        os.environ.pop("MLFLOW_ALLOW_FILE_STORE", None)

        with tracking.start_experiment_run(
            "ci-integration-smoke",
            run_name="real-file-store-roundtrip",
            seed=42,
            split="val",
            params={"source": "ci"},
            drive_mount=missing_drive,
            local_dir=local_mlruns,
        ) as run:
            mlflow.log_metrics({"smoke_ok": 1.0}, step=1)
            run_id = run.info.run_id

        df = tracking.load_runs_dataframe(
            "ci-integration-smoke",
            drive_mount=missing_drive,
            local_dir=local_mlruns,
        )
        assert os.environ.get("MLFLOW_ALLOW_FILE_STORE") == "true"

    assert local_mlruns.is_dir()
    assert run_id in set(df["run_id"])
    row = df.loc[df["run_id"] == run_id].iloc[0]
    assert row["tags.seed"] == "42"
    assert row["tags.split"] == "val"
    assert row["tags.environment"] == "local"
    assert float(row["metrics.smoke_ok"]) == 1.0


if __name__ == "__main__":
    unittest.main()
