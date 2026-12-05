"""Script de validação ponta a ponta do ambiente Colab GPU, Drive e MLflow."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
from pathlib import Path
from typing import Any

import torch

from train import tracking
from train.seed import set_seed
from train.tracking import (
    DEFAULT_DRIVE_MOUNT,
    DEFAULT_LOCAL_MLRUNS,
    DEFAULT_PROJECT_DIRNAME,
    EXPERIMENT_MODULO_A,
    EXPERIMENT_MODULO_B,
    configure_ultralytics_mlflow,
    ensure_drive_workspace,
    is_colab_drive_mounted,
    load_runs_dataframe,
    resolve_tracking_uri,
    start_experiment_run,
)

_VERSION_SPLIT_RE = re.compile(r"===|==|>=|<=|~=|!=|<|>")
_EXTRAS_RE = re.compile(r"\[.*\]")


def check_gpu() -> dict[str, Any]:
    """Coleta informações de PyTorch e disponibilidade de GPU CUDA."""
    cuda_available = bool(torch.cuda.is_available())
    device_name: str | None = None
    device_count = 0
    vram_gb: float | None = None

    if cuda_available:
        device_count = int(torch.cuda.device_count())
        device_name = str(torch.cuda.get_device_name(0))
        total_memory = torch.cuda.get_device_properties(0).total_memory
        vram_gb = round(total_memory / (1024**3), 2)

    return {
        "cuda_available": cuda_available,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "device_name": device_name,
        "device_count": device_count,
        "vram_gb": vram_gb,
    }


def parse_requirements(requirements_path: Path = Path("requirements.txt")) -> list[str]:
    """Extrai nomes de pacotes a partir de um arquivo requirements.txt."""
    packages: list[str] = []
    content = requirements_path.read_text(encoding="utf-8")
    for raw_line in content.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        line = line.split(";", 1)[0].strip()
        pkg = _VERSION_SPLIT_RE.split(line, maxsplit=1)[0].strip()
        pkg = _EXTRAS_RE.sub("", pkg).strip()
        if pkg:
            packages.append(pkg)
    return packages


def check_dependencies(requirements_path: Path = Path("requirements.txt")) -> dict[str, Any]:
    """Verifica se todos os pacotes listados em requirements.txt estão instalados."""
    packages = parse_requirements(requirements_path)
    installed: dict[str, str] = {}
    missing: list[str] = []

    for pkg in packages:
        try:
            installed[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            missing.append(pkg)

    return {
        "ok": len(missing) == 0,
        "installed": installed,
        "missing": missing,
    }


def run_mlflow_smoke_test(
    *,
    experiment_name: str = EXPERIMENT_MODULO_A,
    seed: int = 42,
    run_name: str = "colab-env-smoke-test",
    drive_mount: Path = DEFAULT_DRIVE_MOUNT,
    project_dirname: str = DEFAULT_PROJECT_DIRNAME,
    local_dir: Path = DEFAULT_LOCAL_MLRUNS,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Executa um smoke test de escrita e leitura no file store do MLflow."""
    resolved_uri = tracking_uri or resolve_tracking_uri(
        drive_mount=drive_mount,
        project_dirname=project_dirname,
        local_dir=local_dir,
    )

    with start_experiment_run(
        experiment_name,
        run_name=run_name,
        seed=seed,
        split="val",
        params={"check": "colab_env_smoke_test", "seed": seed},
        tags={"purpose": "env_validation"},
        tracking_uri=tracking_uri,
        drive_mount=drive_mount,
        project_dirname=project_dirname,
        local_dir=local_dir,
    ) as run:
        mlflow = tracking._get_mlflow()
        mlflow.log_metrics({"smoke_ok": 1.0}, step=1)
        run_id: str | None = getattr(getattr(run, "info", None), "run_id", None)

    runs_df = load_runs_dataframe(
        experiment_name,
        tracking_uri=tracking_uri,
        drive_mount=drive_mount,
        project_dirname=project_dirname,
        local_dir=local_dir,
    )

    runs_found = len(runs_df) if runs_df is not None else 0
    run_verified = False
    if runs_df is not None and runs_found > 0:
        if run_id is not None and "run_id" in runs_df and run_id in set(runs_df["run_id"]):
            run_verified = True
        elif "tags.mlflow.runName" in runs_df and run_name in set(runs_df["tags.mlflow.runName"]):
            run_verified = True

    return {
        "ok": run_verified,
        "tracking_uri": resolved_uri,
        "experiment_name": experiment_name,
        "run_id": run_id,
        "runs_found": runs_found,
    }


def check_ultralytics_mlflow(
    *,
    experiment_name: str = EXPERIMENT_MODULO_B,
    drive_mount: Path = DEFAULT_DRIVE_MOUNT,
    project_dirname: str = DEFAULT_PROJECT_DIRNAME,
    local_dir: Path = DEFAULT_LOCAL_MLRUNS,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Valida variáveis de ambiente e configuração do callback MLflow do Ultralytics."""
    uri = configure_ultralytics_mlflow(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        drive_mount=drive_mount,
        project_dirname=project_dirname,
        local_dir=local_dir,
    )
    env_ok = (
        os.environ.get("MLFLOW_TRACKING_URI") == uri
        and os.environ.get("MLFLOW_EXPERIMENT_NAME") == experiment_name
    )

    ultralytics_installed = False
    ultralytics_mlflow_setting: bool | None = None
    try:
        from ultralytics import SETTINGS

        ultralytics_installed = True
        ultralytics_mlflow_setting = bool(SETTINGS.get("mlflow", False))
    except ImportError:
        pass

    ok = env_ok and (ultralytics_mlflow_setting is True if ultralytics_installed else True)
    return {
        "ok": ok,
        "tracking_uri": uri,
        "experiment_name": experiment_name,
        "ultralytics_installed": ultralytics_installed,
        "ultralytics_mlflow_setting": ultralytics_mlflow_setting,
    }


def validate_environment(
    *,
    seed: int = 42,
    allow_cpu: bool = False,
    drive_mount: Path = DEFAULT_DRIVE_MOUNT,
    project_dirname: str = DEFAULT_PROJECT_DIRNAME,
    local_dir: Path = DEFAULT_LOCAL_MLRUNS,
    requirements_path: Path = Path("requirements.txt"),
    skip_deps: bool = False,
) -> dict[str, Any]:
    """Executa a validação completa do ambiente Colab/local e retorna relatório estruturado."""
    set_seed(seed)

    gpu_info = check_gpu()
    gpu_report: dict[str, Any] = {
        **gpu_info,
        "ok": bool(gpu_info["cuda_available"] or allow_cpu),
    }

    if skip_deps:
        deps_report: dict[str, Any] = {
            "ok": True,
            "skipped": True,
            "installed": {},
            "missing": [],
        }
    else:
        try:
            deps_report = check_dependencies(requirements_path)
        except OSError as exc:
            deps_report = {
                "ok": False,
                "installed": {},
                "missing": [],
                "error": str(exc),
            }

    if not allow_cpu:
        try:
            paths = ensure_drive_workspace(
                drive_mount=drive_mount,
                project_dirname=project_dirname,
                require_drive=True,
            )
            workspace_report: dict[str, Any] = {
                "ok": True,
                "mode": "drive",
                "paths": {name: str(path) for name, path in paths.items()},
            }
        except FileNotFoundError as exc:
            workspace_report = {
                "ok": False,
                "mode": "drive",
                "error": str(exc),
            }
    elif is_colab_drive_mounted(drive_mount):
        paths = ensure_drive_workspace(
            drive_mount=drive_mount,
            project_dirname=project_dirname,
            require_drive=False,
        )
        workspace_report = {
            "ok": True,
            "mode": "drive",
            "paths": {name: str(path) for name, path in paths.items()},
        }
    else:
        local_dir.mkdir(parents=True, exist_ok=True)
        workspace_report = {
            "ok": True,
            "mode": "local",
            "paths": {"mlruns": str(local_dir.resolve())},
        }

    if not allow_cpu and not workspace_report["ok"]:
        strict_error = "Workspace no Google Drive indisponível em modo estrito."
        mlflow_report: dict[str, Any] = {"ok": False, "error": strict_error}
        ultralytics_report: dict[str, Any] = {"ok": False, "error": strict_error}
    else:
        try:
            mlflow_report = run_mlflow_smoke_test(
                seed=seed,
                drive_mount=drive_mount,
                project_dirname=project_dirname,
                local_dir=local_dir,
            )
        except Exception as exc:  # noqa: BLE001
            mlflow_report = {"ok": False, "error": str(exc)}

        try:
            ultralytics_report = check_ultralytics_mlflow(
                drive_mount=drive_mount,
                project_dirname=project_dirname,
                local_dir=local_dir,
            )
        except Exception as exc:  # noqa: BLE001
            ultralytics_report = {"ok": False, "error": str(exc)}

    overall_ok = all(
        (
            gpu_report["ok"],
            deps_report["ok"],
            workspace_report["ok"],
            mlflow_report["ok"],
            ultralytics_report["ok"],
        )
    )

    return {
        "ok": overall_ok,
        "seed": seed,
        "allow_cpu": allow_cpu,
        "gpu": gpu_report,
        "dependencies": deps_report,
        "workspace": workspace_report,
        "mlflow_smoke": mlflow_report,
        "ultralytics_mlflow": ultralytics_report,
    }


def _status_badge(ok: bool) -> str:
    """Retorna rótulo textual padronizado de status para o relatório Markdown."""
    return "OK" if ok else "FALHA"


def format_markdown_report(report: dict[str, Any]) -> str:
    """Formata o relatório estruturado de validação em Markdown PT-BR."""
    gpu = report.get("gpu", {})
    deps = report.get("dependencies", {})
    workspace = report.get("workspace", {})
    mlflow_smoke = report.get("mlflow_smoke", {})
    ultralytics_mlflow = report.get("ultralytics_mlflow", {})

    lines = [
        "# Relatório de Validação do Ambiente Colab GPU e MLflow",
        "",
        f"- **Status geral:** {'APROVADO' if report.get('ok') else 'REPROVADO'}",
        f"- **Seed:** `{report.get('seed')}`",
        f"- **Modo CPU permitido (`--allow-cpu`):** `{report.get('allow_cpu')}`",
        "",
        "## 1. GPU e PyTorch",
        "",
        f"- **Status:** {_status_badge(bool(gpu.get('ok')))}",
        f"- **PyTorch:** `{gpu.get('torch_version')}`",
        f"- **CUDA disponível:** `{gpu.get('cuda_available')}`",
        f"- **Versão CUDA:** `{gpu.get('cuda_version')}`",
        f"- **GPU:** `{gpu.get('device_name')}`",
        f"- **VRAM (GB):** `{gpu.get('vram_gb')}`",
        "",
        "## 2. Dependências (`requirements.txt`)",
        "",
        f"- **Status:** {_status_badge(bool(deps.get('ok')))}",
    ]

    if deps.get("skipped"):
        lines.append("- **Verificação ignorada:** `True` (`--skip-deps`)")
    elif "error" in deps:
        lines.append(f"- **Erro:** {deps['error']}")
    else:
        installed = deps.get("installed", {})
        missing = deps.get("missing", [])
        lines.append(f"- **Instaladas:** {len(installed)}")
        lines.append(
            f"- **Ausentes:** {', '.join(f'`{pkg}`' for pkg in missing) if missing else 'nenhuma'}"
        )

    lines.extend(
        [
            "",
            "## 3. Workspace (Google Drive / Local)",
            "",
            f"- **Status:** {_status_badge(bool(workspace.get('ok')))}",
            f"- **Modo:** `{workspace.get('mode', 'desconhecido')}`",
        ]
    )
    if "error" in workspace:
        lines.append(f"- **Erro:** {workspace['error']}")
    else:
        for name, path in workspace.get("paths", {}).items():
            lines.append(f"- **{name}:** `{path}`")

    lines.extend(
        [
            "",
            "## 4. Smoke Test MLflow",
            "",
            f"- **Status:** {_status_badge(bool(mlflow_smoke.get('ok')))}",
        ]
    )
    if "error" in mlflow_smoke:
        lines.append(f"- **Erro:** {mlflow_smoke['error']}")
    else:
        lines.extend(
            [
                f"- **Experimento:** `{mlflow_smoke.get('experiment_name')}`",
                f"- **Tracking URI:** `{mlflow_smoke.get('tracking_uri')}`",
                f"- **Run ID:** `{mlflow_smoke.get('run_id')}`",
                f"- **Runs encontradas:** `{mlflow_smoke.get('runs_found')}`",
            ]
        )

    lines.extend(
        [
            "",
            "## 5. Integração Ultralytics + MLflow",
            "",
            f"- **Status:** {_status_badge(bool(ultralytics_mlflow.get('ok')))}",
        ]
    )
    if "error" in ultralytics_mlflow:
        lines.append(f"- **Erro:** {ultralytics_mlflow['error']}")
    else:
        lines.extend(
            [
                f"- **Experimento:** `{ultralytics_mlflow.get('experiment_name')}`",
                f"- **Tracking URI:** `{ultralytics_mlflow.get('tracking_uri')}`",
                f"- **Ultralytics instalado:** `{ultralytics_mlflow.get('ultralytics_installed')}`",
                (
                    "- **Callback MLflow ativo (`SETTINGS['mlflow']`):** "
                    f"`{ultralytics_mlflow.get('ultralytics_mlflow_setting')}`"
                ),
            ]
        )

    lines.append("")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    """Constrói o parser CLI para validação do ambiente."""
    parser = argparse.ArgumentParser(
        description="Valida GPU CUDA, dependências, Google Drive e MLflow para o Colab.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed de reprodutibilidade (RNF01).")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        default=False,
        help="Permite execução sem GPU CUDA e sem Google Drive montado (modo local/CI).",
    )
    parser.add_argument(
        "--drive-mount",
        type=Path,
        default=DEFAULT_DRIVE_MOUNT,
        help="Caminho de montagem do Google Drive.",
    )
    parser.add_argument(
        "--project-dirname",
        type=str,
        default=DEFAULT_PROJECT_DIRNAME,
        help="Nome do diretório do projeto no Google Drive.",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=DEFAULT_LOCAL_MLRUNS,
        help="Diretório local de fallback do MLflow quando fora do Colab.",
    )
    parser.add_argument(
        "--requirements",
        type=Path,
        default=Path("requirements.txt"),
        help="Caminho para o arquivo requirements.txt.",
    )
    parser.add_argument(
        "--skip-deps",
        action="store_true",
        default=False,
        help="Ignora a checagem de pacotes instalados do requirements.txt.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Caminho opcional para salvar o relatório em JSON.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Caminho opcional para salvar o relatório em Markdown.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI do script de validação do ambiente."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    report = validate_environment(
        seed=args.seed,
        allow_cpu=args.allow_cpu,
        drive_mount=args.drive_mount,
        project_dirname=args.project_dirname,
        local_dir=args.local_dir,
        requirements_path=args.requirements,
        skip_deps=args.skip_deps,
    )

    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    print(serialized)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(serialized + "\n", encoding="utf-8")

    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(format_markdown_report(report), encoding="utf-8")

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
