"""Testes unitários do script de validação do ambiente Colab (train/validate_colab_env.py)."""

from __future__ import annotations

import importlib.metadata
import io
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from train import tracking, validate_colab_env


class _FakeRunsFrame:
    """DataFrame mínimo para simular o retorno de `mlflow.search_runs` sem exigir pandas."""

    def __init__(self, columns: dict[str, list[str]]) -> None:
        self._columns = columns

    def __len__(self) -> int:
        if not self._columns:
            return 0
        first_col = next(iter(self._columns.values()))
        return len(first_col)

    def __contains__(self, key: object) -> bool:
        return key in self._columns

    def __getitem__(self, key: str) -> list[str]:
        return self._columns[key]


def _make_fake_mlflow(
    run_id: str = "run-smoke-123",
    run_name: str = "colab-env-smoke-test",
) -> MagicMock:
    """Cria um mock do módulo mlflow compatível com o smoke test."""
    fake_mlflow = MagicMock(name="mlflow")
    fake_run = SimpleNamespace(info=SimpleNamespace(run_id=run_id))

    @contextmanager
    def _fake_start_run(run_name: str | None = None):
        yield fake_run

    fake_mlflow.start_run.side_effect = _fake_start_run
    fake_mlflow.search_runs.return_value = _FakeRunsFrame(
        {
            "run_id": [run_id],
            "tags.mlflow.runName": [run_name],
        }
    )
    return fake_mlflow


def _make_fake_ultralytics(mlflow_enabled: bool) -> types.ModuleType:
    """Cria um módulo fake `ultralytics` com `SETTINGS['mlflow']` configurável."""
    mod = types.ModuleType("ultralytics")
    mod.SETTINGS = {"mlflow": mlflow_enabled}  # type: ignore[attr-defined]
    return mod


class TestCheckGpu(unittest.TestCase):
    """Testa a inspeção de disponibilidade e especificações da GPU CUDA."""

    def test_check_gpu_when_cuda_available(self) -> None:
        props = SimpleNamespace(total_memory=24 * (1024**3))
        with (
            patch.object(validate_colab_env.torch.cuda, "is_available", return_value=True),
            patch.object(validate_colab_env.torch.cuda, "device_count", return_value=1),
            patch.object(
                validate_colab_env.torch.cuda,
                "get_device_name",
                return_value="NVIDIA L4",
            ),
            patch.object(
                validate_colab_env.torch.cuda,
                "get_device_properties",
                return_value=props,
            ),
            patch.object(validate_colab_env.torch.version, "cuda", "12.4"),
        ):
            result = validate_colab_env.check_gpu()

        self.assertTrue(result["cuda_available"])
        self.assertEqual(result["device_name"], "NVIDIA L4")
        self.assertEqual(result["device_count"], 1)
        self.assertEqual(result["vram_gb"], 24.0)
        self.assertEqual(result["cuda_version"], "12.4")
        self.assertEqual(result["torch_version"], str(validate_colab_env.torch.__version__))

    def test_check_gpu_when_cuda_unavailable(self) -> None:
        with patch.object(validate_colab_env.torch.cuda, "is_available", return_value=False):
            result = validate_colab_env.check_gpu()

        self.assertFalse(result["cuda_available"])
        self.assertIsNone(result["device_name"])
        self.assertEqual(result["device_count"], 0)
        self.assertIsNone(result["vram_gb"])


class TestDependencies(unittest.TestCase):
    """Testa o parsing de requirements.txt e a verificação de pacotes instalados."""

    def test_parse_requirements_strips_comments_extras_and_version_specifiers(self) -> None:
        sample = "\n".join(
            [
                "# Comentário inicial",
                "",
                "torch",
                "ruff==0.17.6  # linter",
                "scikit-learn>=1.4,<2.0",
                "uvicorn[standard]~=0.30.0",
                "pandas!=2.0.0; python_version >= '3.11'",
                "-r base.txt",
                "pillow<=11.0.0",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            req_file = Path(tmp) / "requirements.txt"
            req_file.write_text(sample, encoding="utf-8")
            pkgs = validate_colab_env.parse_requirements(req_file)

        self.assertEqual(
            pkgs,
            ["torch", "ruff", "scikit-learn", "uvicorn", "pandas", "pillow"],
        )

    def test_check_dependencies_all_installed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            req_file = Path(tmp) / "requirements.txt"
            req_file.write_text("torch\nmlflow>=2.10\n", encoding="utf-8")
            with patch.object(
                importlib.metadata,
                "version",
                side_effect=lambda name: {"torch": "2.5.0", "mlflow": "2.18.0"}[name],
            ):
                result = validate_colab_env.check_dependencies(req_file)

        self.assertTrue(result["ok"])
        self.assertEqual(result["installed"], {"torch": "2.5.0", "mlflow": "2.18.0"})
        self.assertEqual(result["missing"], [])

    def test_check_dependencies_reports_missing_packages(self) -> None:
        def _fake_version(name: str) -> str:
            if name == "torch":
                return "2.5.0"
            raise importlib.metadata.PackageNotFoundError(name)

        with tempfile.TemporaryDirectory() as tmp:
            req_file = Path(tmp) / "requirements.txt"
            req_file.write_text("torch\nultralytics\nmlflow\n", encoding="utf-8")
            with patch.object(importlib.metadata, "version", side_effect=_fake_version):
                result = validate_colab_env.check_dependencies(req_file)

        self.assertFalse(result["ok"])
        self.assertEqual(result["installed"], {"torch": "2.5.0"})
        self.assertEqual(result["missing"], ["ultralytics", "mlflow"])

    def test_project_requirements_includes_pyarrow(self) -> None:
        pkgs = validate_colab_env.parse_requirements(Path("requirements.txt"))
        self.assertIn("pyarrow", pkgs)
        expected = {"ultralytics", "timm", "pandas", "numpy", "pillow", "pyarrow", "mlflow"}
        self.assertTrue(expected.issubset(set(pkgs)))

    def test_pandas_parquet_roundtrip_with_pyarrow(self) -> None:
        import pandas as pd

        df = pd.DataFrame(
            {
                "clip_id": ["clip_001", "clip_002"],
                "frame_idx": [0, 1],
                "score": [1.5, 2.0],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            parquet_path = Path(tmp) / "sample.parquet"
            df.to_parquet(parquet_path, engine="pyarrow", index=False)
            self.assertTrue(parquet_path.is_file())
            loaded = pd.read_parquet(parquet_path, engine="pyarrow")

        pd.testing.assert_frame_equal(loaded, df)


class TestMlflowAndUltralyticsChecks(unittest.TestCase):
    """Testa o smoke test de MLflow e a validação da integração Ultralytics + MLflow."""

    def test_run_mlflow_smoke_test_logs_epoch_metric_and_verifies_readback(self) -> None:
        fake_mlflow = _make_fake_mlflow(run_id="run-abc", run_name="colab-env-smoke-test")
        with tempfile.TemporaryDirectory() as tmp:
            local_dir = Path(tmp) / "mlruns"
            missing_drive = Path(tmp) / "no_drive"
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.object(tracking, "_get_mlflow", return_value=fake_mlflow),
                patch.object(tracking, "get_git_commit", return_value="deadbee"),
            ):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                result = validate_colab_env.run_mlflow_smoke_test(
                    seed=7,
                    drive_mount=missing_drive,
                    local_dir=local_dir,
                )

        self.assertTrue(result["ok"])
        self.assertEqual(result["experiment_name"], tracking.EXPERIMENT_MODULO_A)
        self.assertEqual(result["run_id"], "run-abc")
        self.assertEqual(result["runs_found"], 1)
        self.assertEqual(result["tracking_uri"], local_dir.resolve().as_uri())

        fake_mlflow.set_tags.assert_called_once_with(
            {
                "seed": "7",
                "split": "val",
                "git_commit": "deadbee",
                "environment": "local",
                "purpose": "env_validation",
            }
        )
        fake_mlflow.log_params.assert_called_once_with({"check": "colab_env_smoke_test", "seed": 7})
        fake_mlflow.log_metrics.assert_called_once_with({"smoke_ok": 1.0}, step=1)
        fake_mlflow.search_runs.assert_called_once_with(
            experiment_names=[tracking.EXPERIMENT_MODULO_A]
        )
        fake_mlflow.log_artifact.assert_not_called()
        fake_mlflow.log_artifacts.assert_not_called()

    def test_check_ultralytics_mlflow_when_installed_and_enabled(self) -> None:
        fake_ultralytics = _make_fake_ultralytics(True)
        with tempfile.TemporaryDirectory() as tmp:
            local_dir = Path(tmp) / "mlruns"
            missing_drive = Path(tmp) / "no_drive"
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.dict(sys.modules, {"ultralytics": fake_ultralytics}),
            ):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                os.environ.pop("MLFLOW_EXPERIMENT_NAME", None)
                result = validate_colab_env.check_ultralytics_mlflow(
                    drive_mount=missing_drive,
                    local_dir=local_dir,
                )
                self.assertEqual(os.environ["MLFLOW_TRACKING_URI"], result["tracking_uri"])
                self.assertEqual(
                    os.environ["MLFLOW_EXPERIMENT_NAME"],
                    tracking.EXPERIMENT_MODULO_B,
                )

        self.assertTrue(result["ok"])
        self.assertTrue(result["ultralytics_installed"])
        self.assertTrue(result["ultralytics_mlflow_setting"])

    def test_check_ultralytics_mlflow_fails_when_setting_disabled(self) -> None:
        fake_ultralytics = _make_fake_ultralytics(False)
        with tempfile.TemporaryDirectory() as tmp:
            local_dir = Path(tmp) / "mlruns"
            missing_drive = Path(tmp) / "no_drive"
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.dict(sys.modules, {"ultralytics": fake_ultralytics}),
            ):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                os.environ.pop("MLFLOW_EXPERIMENT_NAME", None)
                result = validate_colab_env.check_ultralytics_mlflow(
                    drive_mount=missing_drive,
                    local_dir=local_dir,
                )

        self.assertFalse(result["ok"])
        self.assertTrue(result["ultralytics_installed"])
        self.assertFalse(result["ultralytics_mlflow_setting"])

    def test_check_ultralytics_mlflow_when_not_installed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local_dir = Path(tmp) / "mlruns"
            missing_drive = Path(tmp) / "no_drive"
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.dict(sys.modules, {"ultralytics": None}),
            ):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                os.environ.pop("MLFLOW_EXPERIMENT_NAME", None)
                result = validate_colab_env.check_ultralytics_mlflow(
                    drive_mount=missing_drive,
                    local_dir=local_dir,
                )

        self.assertTrue(result["ok"])
        self.assertFalse(result["ultralytics_installed"])
        self.assertIsNone(result["ultralytics_mlflow_setting"])


class TestValidateEnvironmentAndCli(unittest.TestCase):
    """Testa a orquestração ponta a ponta e a interface CLI (`main`)."""

    def test_main_fails_when_gpu_unavailable_and_allow_cpu_not_set(self) -> None:
        fake_mlflow = _make_fake_mlflow()
        with tempfile.TemporaryDirectory() as tmp:
            fake_drive = Path(tmp) / "MyDrive"
            fake_drive.mkdir()
            req_file = Path(tmp) / "requirements.txt"
            req_file.write_text("torch\n", encoding="utf-8")

            stdout = io.StringIO()
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.dict(sys.modules, {"ultralytics": _make_fake_ultralytics(True)}),
                patch.object(validate_colab_env.torch.cuda, "is_available", return_value=False),
                patch.object(importlib.metadata, "version", return_value="2.5.0"),
                patch.object(tracking, "_get_mlflow", return_value=fake_mlflow),
                redirect_stdout(stdout),
            ):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                exit_code = validate_colab_env.main(
                    [
                        "--drive-mount",
                        str(fake_drive),
                        "--requirements",
                        str(req_file),
                    ]
                )

            payload = json.loads(stdout.getvalue())
            self.assertEqual(exit_code, 1)
            self.assertFalse(payload["ok"])
            self.assertFalse(payload["gpu"]["ok"])

    def test_main_fails_in_strict_mode_when_drive_not_mounted(self) -> None:
        fake_mlflow = _make_fake_mlflow()
        props = SimpleNamespace(total_memory=24 * (1024**3))
        with tempfile.TemporaryDirectory() as tmp:
            missing_drive = Path(tmp) / "nao_montado"
            local_dir = Path(tmp) / "mlruns_local"
            req_file = Path(tmp) / "requirements.txt"
            req_file.write_text("torch\n", encoding="utf-8")

            stdout = io.StringIO()
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.dict(sys.modules, {"ultralytics": _make_fake_ultralytics(True)}),
                patch.object(validate_colab_env.torch.cuda, "is_available", return_value=True),
                patch.object(validate_colab_env.torch.cuda, "device_count", return_value=1),
                patch.object(
                    validate_colab_env.torch.cuda,
                    "get_device_name",
                    return_value="NVIDIA L4",
                ),
                patch.object(
                    validate_colab_env.torch.cuda,
                    "get_device_properties",
                    return_value=props,
                ),
                patch.object(importlib.metadata, "version", return_value="2.5.0"),
                patch.object(tracking, "_get_mlflow", return_value=fake_mlflow),
                redirect_stdout(stdout),
            ):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                exit_code = validate_colab_env.main(
                    [
                        "--drive-mount",
                        str(missing_drive),
                        "--local-dir",
                        str(local_dir),
                        "--requirements",
                        str(req_file),
                    ]
                )

            payload = json.loads(stdout.getvalue())
            self.assertEqual(exit_code, 1)
            self.assertFalse(payload["ok"])
            self.assertTrue(payload["gpu"]["ok"])
            self.assertFalse(payload["workspace"]["ok"])
            self.assertIn("error", payload["workspace"])
            self.assertFalse(payload["mlflow_smoke"]["ok"])
            self.assertEqual(
                payload["mlflow_smoke"]["error"],
                "Workspace no Google Drive indisponível em modo estrito.",
            )
            self.assertFalse(payload["ultralytics_mlflow"]["ok"])
            self.assertEqual(
                payload["ultralytics_mlflow"]["error"],
                "Workspace no Google Drive indisponível em modo estrito.",
            )
            self.assertFalse(local_dir.exists())
            fake_mlflow.start_run.assert_not_called()

            rendered_md = validate_colab_env.format_markdown_report(payload)
            self.assertIn("Workspace no Google Drive indisponível em modo estrito.", rendered_md)

    def test_main_succeeds_with_allow_cpu_and_writes_json_and_markdown_reports(self) -> None:
        fake_mlflow = _make_fake_mlflow()
        with tempfile.TemporaryDirectory() as tmp:
            missing_drive = Path(tmp) / "nao_montado"
            local_dir = Path(tmp) / "mlruns_local"
            req_file = Path(tmp) / "requirements.txt"
            req_file.write_text("torch\nmlflow\n", encoding="utf-8")
            json_out = Path(tmp) / "out" / "report.json"
            report_out = Path(tmp) / "out" / "report.md"

            stdout = io.StringIO()
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.dict(sys.modules, {"ultralytics": None}),
                patch.object(validate_colab_env.torch.cuda, "is_available", return_value=False),
                patch.object(importlib.metadata, "version", return_value="1.0.0"),
                patch.object(tracking, "_get_mlflow", return_value=fake_mlflow),
                redirect_stdout(stdout),
            ):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                exit_code = validate_colab_env.main(
                    [
                        "--allow-cpu",
                        "--seed",
                        "123",
                        "--drive-mount",
                        str(missing_drive),
                        "--local-dir",
                        str(local_dir),
                        "--requirements",
                        str(req_file),
                        "--json-out",
                        str(json_out),
                        "--report-out",
                        str(report_out),
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertTrue(json_out.is_file())
            self.assertTrue(report_out.is_file())

            saved_json = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(saved_json["ok"])
            self.assertEqual(saved_json["seed"], 123)
            self.assertTrue(saved_json["allow_cpu"])
            self.assertEqual(saved_json["workspace"]["mode"], "local")

            saved_md = report_out.read_text(encoding="utf-8")
            self.assertIn("# Relatório de Validação do Ambiente Colab GPU e MLflow", saved_md)
            self.assertIn("APROVADO", saved_md)
            self.assertIn("## 4. Smoke Test MLflow", saved_md)

    def test_main_succeeds_in_strict_colab_mode_and_creates_drive_workspace(self) -> None:
        fake_mlflow = _make_fake_mlflow()
        props = SimpleNamespace(total_memory=40 * (1024**3))
        with tempfile.TemporaryDirectory() as tmp:
            fake_drive = Path(tmp) / "MyDrive"
            fake_drive.mkdir()
            req_file = Path(tmp) / "requirements.txt"
            req_file.write_text("torch\ntimm\nultralytics\nmlflow\n", encoding="utf-8")

            stdout = io.StringIO()
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.dict(sys.modules, {"ultralytics": _make_fake_ultralytics(True)}),
                patch.object(validate_colab_env.torch.cuda, "is_available", return_value=True),
                patch.object(validate_colab_env.torch.cuda, "device_count", return_value=1),
                patch.object(
                    validate_colab_env.torch.cuda,
                    "get_device_name",
                    return_value="NVIDIA A100-SXM4-40GB",
                ),
                patch.object(
                    validate_colab_env.torch.cuda,
                    "get_device_properties",
                    return_value=props,
                ),
                patch.object(importlib.metadata, "version", return_value="1.0.0"),
                patch.object(tracking, "_get_mlflow", return_value=fake_mlflow),
                redirect_stdout(stdout),
            ):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                exit_code = validate_colab_env.main(
                    [
                        "--drive-mount",
                        str(fake_drive),
                        "--project-dirname",
                        "painel-confinamento",
                        "--requirements",
                        str(req_file),
                    ]
                )

            payload = json.loads(stdout.getvalue())
            self.assertEqual(exit_code, 0)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["gpu"]["device_name"], "NVIDIA A100-SXM4-40GB")
            self.assertEqual(payload["gpu"]["vram_gb"], 40.0)

            project_root = fake_drive / "painel-confinamento"
            self.assertTrue((project_root / "dados").is_dir())
            self.assertTrue((project_root / "checkpoints").is_dir())
            self.assertTrue((project_root / "mlflow" / "mlruns").is_dir())

    def test_validate_environment_catches_mlflow_import_error_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_drive = Path(tmp) / "nao_montado"
            local_dir = Path(tmp) / "mlruns_local"
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.dict(sys.modules, {"ultralytics": None}),
                patch.object(validate_colab_env.torch.cuda, "is_available", return_value=False),
                patch.object(
                    tracking,
                    "_get_mlflow",
                    side_effect=ImportError("No module named 'mlflow'"),
                ),
            ):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                report = validate_colab_env.validate_environment(
                    allow_cpu=True,
                    drive_mount=missing_drive,
                    local_dir=local_dir,
                    skip_deps=True,
                )

        self.assertFalse(report["ok"])
        self.assertFalse(report["mlflow_smoke"]["ok"])
        self.assertIn("mlflow", report["mlflow_smoke"]["error"])

    def test_main_handles_missing_requirements_file_without_raising(self) -> None:
        fake_mlflow = _make_fake_mlflow()
        with tempfile.TemporaryDirectory() as tmp:
            missing_drive = Path(tmp) / "nao_montado"
            local_dir = Path(tmp) / "mlruns_local"
            missing_req = Path(tmp) / "nao_existe_requirements.txt"
            json_out = Path(tmp) / "out" / "report.json"
            report_out = Path(tmp) / "out" / "report.md"

            stdout = io.StringIO()
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.dict(sys.modules, {"ultralytics": None}),
                patch.object(validate_colab_env.torch.cuda, "is_available", return_value=False),
                patch.object(tracking, "_get_mlflow", return_value=fake_mlflow),
                redirect_stdout(stdout),
            ):
                os.environ.pop("MLFLOW_TRACKING_URI", None)
                exit_code = validate_colab_env.main(
                    [
                        "--allow-cpu",
                        "--drive-mount",
                        str(missing_drive),
                        "--local-dir",
                        str(local_dir),
                        "--requirements",
                        str(missing_req),
                        "--json-out",
                        str(json_out),
                        "--report-out",
                        str(report_out),
                    ]
                )

            payload = json.loads(stdout.getvalue())
            self.assertEqual(exit_code, 1)
            self.assertFalse(payload["ok"])
            self.assertFalse(payload["dependencies"]["ok"])
            self.assertEqual(payload["dependencies"]["installed"], {})
            self.assertEqual(payload["dependencies"]["missing"], [])
            self.assertIn("error", payload["dependencies"])
            self.assertIn(missing_req.name, payload["dependencies"]["error"])

            saved_json = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(saved_json["dependencies"], payload["dependencies"])

            saved_md = report_out.read_text(encoding="utf-8")
            self.assertIn("REPROVADO", saved_md)
            self.assertIn("- **Erro:**", saved_md)
            self.assertIn(missing_req.name, saved_md)


if __name__ == "__main__":
    unittest.main()
