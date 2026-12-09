"""Fine-tuning reprodutível do detector YOLO de classe única (0: cow) no CVB (Módulo B).

Treina o detector via ``ultralytics`` sobre o derivado do CVB descompactado
(``data.yaml``), registra hiperparâmetros e métricas de validação no MLflow
(``EXPERIMENT_MODULO_B``, ``split="val"``) sem artefatos ``.pt`` em ``mlruns/``
(ADR-0008), e copia o melhor checkpoint exclusivamente para
``<checkpoints_dir>/modulo_b/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from train.seed import set_seed
from train.tracking import (
    DEFAULT_DRIVE_MOUNT,
    DEFAULT_LOCAL_MLRUNS,
    EXPERIMENT_MODULO_B,
    _get_mlflow,
    resolve_tracking_uri,
    start_experiment_run,
)

DEFAULT_YOLO_MODEL: str = "yolo11n.pt"
DEFAULT_IMGSZ: int = 640
DEFAULT_EPOCHS: int = 25
DEFAULT_PATIENCE: int = 8
DEFAULT_BATCH: int = 16
DEFAULT_SEED: int = 42
DEFAULT_WORKERS: int = 2
DEFAULT_PROJECT_DIR: Path = Path("/content/runs/yolo_cvb")
DEFAULT_CHECKPOINTS_DIR: Path = Path("checkpoints")
DEFAULT_CHECKPOINTS_SUBDIR: Path = Path("modulo_b")


def _ensure_val_eval_split(eval_split: str) -> None:
    """Bloqueia qualquer ``eval_split`` diferente de ``'val'`` (RNF02)."""
    if eval_split == "test":
        raise ValueError(
            "eval_split='test' é estritamente proibido durante treino/seleção do detector YOLO "
            "(RNF02). Utilize exclusivamente eval_split='val'."
        )
    if eval_split != "val":
        raise ValueError(
            f"eval_split inválido: {eval_split!r}. Apenas 'val' é permitido durante o treino "
            "(RNF02)."
        )


def _file_uri_to_path(tracking_uri: str) -> Path | None:
    """Converte uma URI ``file://`` para ``Path`` local (compatível com Windows e POSIX)."""
    parsed = urlparse(tracking_uri)
    if parsed.scheme != "file":
        return None
    raw_path = unquote(parsed.path)
    if len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":":
        raw_path = raw_path[1:]
    return Path(raw_path)


def _ensure_checkpoints_outside_mlruns(checkpoints_dir: Path, tracking_uri: str) -> None:
    """Garante que ``checkpoints_dir`` não esteja dentro de ``mlruns/`` (ADR-0008)."""
    mlruns_path = _file_uri_to_path(tracking_uri)
    if mlruns_path is None:
        return

    resolved_mlruns = mlruns_path.resolve()
    resolved_checkpoints = checkpoints_dir.resolve()
    if resolved_checkpoints == resolved_mlruns or resolved_checkpoints.is_relative_to(
        resolved_mlruns
    ):
        raise ValueError(
            f"checkpoints_dir ({resolved_checkpoints}) não pode estar dentro do diretório "
            f"mlruns ({resolved_mlruns}) — ADR-0008 exige isolamento de pesos .pt fora do MLflow."
        )


def _compute_sha256(path: Path) -> str:
    """Calcula o hash SHA-256 hexadecimal de um arquivo."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_yolo_class() -> Any:
    """Importa ``ultralytics.YOLO`` sob demanda para evitar acoplamento em ambientes sem treino."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "O pacote 'ultralytics' é necessário para executar o treino YOLO real. "
            "Instale-o no ambiente de treino (ex.: pip install ultralytics)."
        ) from exc
    return YOLO


@contextmanager
def _disable_ultralytics_mlflow_callback() -> Iterator[None]:
    """Desabilita temporariamente o callback nativo de MLflow do Ultralytics (ADR-0008).

    Garante que o Ultralytics não salve arquivos ``.pt`` dentro de ``mlflow/mlruns/``.
    Caso ``ultralytics`` não esteja instalado (ex.: testes com ``model_factory``), é no-op.
    """
    settings_obj: Any = None
    previous_value: Any = None
    had_mlflow_key = False
    try:
        from ultralytics import SETTINGS as _ultralytics_settings

        settings_obj = _ultralytics_settings
    except ImportError:
        settings_obj = None

    if settings_obj is not None:
        had_mlflow_key = "mlflow" in settings_obj
        previous_value = settings_obj.get("mlflow")
        settings_obj["mlflow"] = False

    try:
        yield
    finally:
        if settings_obj is not None:
            if had_mlflow_key:
                settings_obj["mlflow"] = previous_value
            else:
                settings_obj.pop("mlflow", None)


def _coerce_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _extract_yolo_metrics(results: Any) -> dict[str, float | int | None]:
    """Extrai métricas de validação de objetos de resultado do Ultralytics.

    Suporta ``results.results_dict`` (chaves ``metrics/mAP50(B)``, ``metrics/mAP50-95(B)``,
    ``metrics/precision(B)``, ``metrics/recall(B)``) e fallback via ``results.box``
    (``map50``, ``map``, ``mp``, ``mr``).
    """
    results_dict: Mapping[str, Any] = {}
    if isinstance(results, Mapping):
        results_dict = results
    elif results is not None:
        raw_dict = getattr(results, "results_dict", None)
        if isinstance(raw_dict, Mapping):
            results_dict = raw_dict

    def _from_dict(*keys: str) -> float | None:
        for key in keys:
            if key in results_dict and results_dict[key] is not None:
                parsed = _coerce_optional_float(results_dict[key])
                if parsed is not None:
                    return parsed
        return None

    val_map50 = _from_dict("metrics/mAP50(B)", "metrics/mAP50", "val_mAP50")
    val_map50_95 = _from_dict("metrics/mAP50-95(B)", "metrics/mAP50-95", "val_mAP50_95")
    val_precision = _from_dict("metrics/precision(B)", "metrics/precision", "val_precision")
    val_recall = _from_dict("metrics/recall(B)", "metrics/recall", "val_recall")

    box = getattr(results, "box", None) if results is not None else None
    if box is not None:
        if val_map50 is None:
            val_map50 = _coerce_optional_float(getattr(box, "map50", None))
        if val_map50_95 is None:
            val_map50_95 = _coerce_optional_float(getattr(box, "map", None))
        if val_precision is None:
            val_precision = _coerce_optional_float(getattr(box, "mp", None))
        if val_recall is None:
            val_recall = _coerce_optional_float(getattr(box, "mr", None))

    best_epoch = _coerce_optional_int(
        getattr(results, "best_epoch", None) if results is not None else None
    )
    if best_epoch is None and "best_epoch" in results_dict:
        best_epoch = _coerce_optional_int(results_dict["best_epoch"])

    return {
        "val_mAP50": val_map50,
        "val_mAP50_95": val_map50_95,
        "val_precision": val_precision,
        "val_recall": val_recall,
        "best_epoch": best_epoch,
    }


def _resolve_run_dir(results: Any, project_dir: Path, run_name: str) -> Path:
    """Resolve o diretório local da run do Ultralytics (``results.save_dir`` ou fallback)."""
    save_dir = getattr(results, "save_dir", None) if results is not None else None
    if save_dir:
        return Path(save_dir)
    return project_dir / run_name


def _sanitize_model_stem(model: str) -> str:
    """Extrai o nome base limpo do modelo (ex.: ``'yolo11n.pt'`` -> ``'yolo11n'``)."""
    stem = Path(model).stem.strip()
    return stem or "yolo"


def train_yolo_cvb(
    data_yaml: Path | str,
    *,
    model: str = DEFAULT_YOLO_MODEL,
    epochs: int = DEFAULT_EPOCHS,
    imgsz: int = DEFAULT_IMGSZ,
    batch: int = DEFAULT_BATCH,
    patience: int = DEFAULT_PATIENCE,
    rect: bool = True,
    seed: int = DEFAULT_SEED,
    device: str | None = None,
    workers: int = DEFAULT_WORKERS,
    eval_split: str = "val",
    project_dir: Path | str = DEFAULT_PROJECT_DIR,
    run_name: str | None = None,
    checkpoints_dir: Path | str = DEFAULT_CHECKPOINTS_DIR,
    local_mlruns_dir: Path | str = DEFAULT_LOCAL_MLRUNS,
    tracking_uri: str | None = None,
    summary_out: Path | str | None = None,
    save_last: bool = False,
    model_factory: Callable[[str], Any] | None = None,
    drive_mount: Path = DEFAULT_DRIVE_MOUNT,
) -> dict[str, Any]:
    """Executa fine-tuning reprodutível de detector YOLO no CVB e registra em MLflow.

    Rejeita explicitamente ``eval_split != 'val'`` (RNF02), isola pesos ``.pt``
    em ``<checkpoints_dir>/modulo_b/`` fora de ``mlruns/`` (ADR-0008), e retorna
    um dicionário estruturado também salvo em JSON.
    """
    _ensure_val_eval_split(eval_split)

    if epochs < 1:
        raise ValueError(f"epochs deve ser >= 1; recebido {epochs}.")
    if imgsz < 32:
        raise ValueError(f"imgsz deve ser >= 32; recebido {imgsz}.")
    if batch < 1:
        raise ValueError(f"batch deve ser >= 1; recebido {batch}.")
    if patience < 0:
        raise ValueError(f"patience deve ser >= 0; recebido {patience}.")
    if workers < 0:
        raise ValueError(f"workers deve ser >= 0; recebido {workers}.")

    data_yaml_path = Path(data_yaml)
    if not data_yaml_path.is_file():
        raise FileNotFoundError(f"Arquivo data.yaml não encontrado: {data_yaml_path}")

    local_mlruns_path = Path(local_mlruns_dir)
    resolved_tracking_uri = tracking_uri or resolve_tracking_uri(
        drive_mount=drive_mount,
        local_dir=local_mlruns_path,
    )

    checkpoints_root = Path(checkpoints_dir)
    checkpoints_modulo_b = checkpoints_root / DEFAULT_CHECKPOINTS_SUBDIR
    _ensure_checkpoints_outside_mlruns(checkpoints_root, resolved_tracking_uri)
    _ensure_checkpoints_outside_mlruns(checkpoints_modulo_b, resolved_tracking_uri)

    # Reprodutibilidade global (RNF01)
    set_seed(seed)

    model_stem = _sanitize_model_stem(model)
    effective_run_name = run_name or f"yolo_cvb_{model_stem}_seed{seed}"
    project_path = Path(project_dir)

    factory = model_factory or _load_yolo_class()
    yolo_model = factory(model)

    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml_path),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "patience": patience,
        "rect": rect,
        "seed": seed,
        "workers": workers,
        "project": str(project_path),
        "name": effective_run_name,
        "exist_ok": True,
    }
    if device is not None:
        train_kwargs["device"] = device

    start_time = time.perf_counter()
    with _disable_ultralytics_mlflow_callback():
        results = yolo_model.train(**train_kwargs)
    elapsed_seconds = round(time.perf_counter() - start_time, 4)

    run_dir = _resolve_run_dir(results, project_path, effective_run_name)
    best_src = run_dir / "weights" / "best.pt"
    if not best_src.is_file():
        raise FileNotFoundError(f"Checkpoint best.pt não encontrado após o treino em: {best_src}")

    checkpoints_modulo_b.mkdir(parents=True, exist_ok=True)
    best_dst = checkpoints_modulo_b / f"yolo_cvb_{model_stem}_seed{seed}_best.pt"
    shutil.copy2(best_src, best_dst)
    best_sha256 = _compute_sha256(best_dst)

    if save_last:
        last_src = run_dir / "weights" / "last.pt"
        if last_src.is_file():
            last_dst = checkpoints_modulo_b / f"yolo_cvb_{model_stem}_seed{seed}_last.pt"
            shutil.copy2(last_src, last_dst)

    metrics = _extract_yolo_metrics(results)

    run_params: dict[str, Any] = {
        "model": model,
        "imgsz": imgsz,
        "epochs": epochs,
        "patience": patience,
        "batch": batch,
        "rect": rect,
        "seed": seed,
        "data_yaml": str(data_yaml_path),
        "eval_split": eval_split,
        "best_checkpoint_path": str(best_dst),
        "best_checkpoint_sha256": best_sha256,
    }
    run_tags: dict[str, str] = {
        "module": "modulo_b",
        "task": "cow_detection",
        "best_checkpoint_path": str(best_dst),
        "best_checkpoint_sha256": best_sha256,
    }

    mlflow_metrics: dict[str, float] = {}
    for metric_key in ("val_mAP50", "val_mAP50_95", "val_precision", "val_recall"):
        value = metrics[metric_key]
        if value is not None:
            mlflow_metrics[metric_key] = float(value)
    if metrics["best_epoch"] is not None:
        mlflow_metrics["best_epoch"] = float(metrics["best_epoch"])
    mlflow_metrics["elapsed_seconds"] = float(elapsed_seconds)

    with start_experiment_run(
        EXPERIMENT_MODULO_B,
        run_name=effective_run_name,
        seed=seed,
        split="val",
        params=run_params,
        tags=run_tags,
        tracking_uri=resolved_tracking_uri,
        drive_mount=drive_mount,
        local_dir=local_mlruns_path,
    ) as run:
        mlflow = _get_mlflow()
        if mlflow_metrics:
            mlflow.log_metrics(mlflow_metrics)
        mlflow_run_id = str(run.info.run_id)

    summary: dict[str, Any] = {
        "model": model,
        "seed": seed,
        "eval_split": eval_split,
        "imgsz": imgsz,
        "epochs": epochs,
        "patience": patience,
        "batch": batch,
        "rect": rect,
        "data_yaml": str(data_yaml_path),
        "best_checkpoint_path": str(best_dst),
        "best_checkpoint_sha256": best_sha256,
        "val_mAP50": metrics["val_mAP50"],
        "val_mAP50_95": metrics["val_mAP50_95"],
        "val_precision": metrics["val_precision"],
        "val_recall": metrics["val_recall"],
        "best_epoch": metrics["best_epoch"],
        "elapsed_seconds": elapsed_seconds,
        "mlflow_tracking_uri": resolved_tracking_uri,
        "mlflow_experiment": EXPERIMENT_MODULO_B,
        "mlflow_run_id": mlflow_run_id,
    }

    summary_path = (
        Path(summary_out)
        if summary_out is not None
        else checkpoints_modulo_b / f"yolo_cvb_{model_stem}_seed{seed}_summary.json"
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tuning reprodutível do detector YOLO (0: cow) no CVB com rastreamento MLflow."
        )
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        required=True,
        help="Caminho para o arquivo data.yaml do derivado CVB descompactado.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_YOLO_MODEL,
        help=f"Pesos base do detector YOLO (padrão: {DEFAULT_YOLO_MODEL}).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Número de épocas de treino (padrão: {DEFAULT_EPOCHS}).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help=f"Resolução máxima de entrada (padrão: {DEFAULT_IMGSZ}).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH,
        help=f"Tamanho do batch (padrão: {DEFAULT_BATCH}).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
        help=f"Paciência de early stopping (padrão: {DEFAULT_PATIENCE}).",
    )
    parser.add_argument(
        "--no-rect",
        action="store_true",
        help="Desativa batches retangulares (rect=True por padrão para 640x360).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed global de reprodutibilidade (padrão: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Dispositivo de execução opcional (ex.: '0', 'cuda:0', 'cpu').",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Número de workers do DataLoader (padrão: {DEFAULT_WORKERS}).",
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        default="val",
        help="Split de avaliação durante o treino (apenas 'val' é permitido; RNF02).",
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=DEFAULT_PROJECT_DIR,
        help=f"Diretório local para saídas do Ultralytics (padrão: {DEFAULT_PROJECT_DIR}).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Nome opcional da run no Ultralytics e no MLflow.",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=DEFAULT_CHECKPOINTS_DIR,
        help="Diretório raiz para salvar checkpoints .pt fora do MLflow.",
    )
    parser.add_argument(
        "--local-mlruns-dir",
        type=Path,
        default=DEFAULT_LOCAL_MLRUNS,
        help="Diretório local de fallback do MLflow quando fora do Colab.",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="Tracking URI opcional do MLflow.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Caminho opcional para salvar o resumo JSON da execução.",
    )
    parser.add_argument(
        "--save-last",
        action="store_true",
        help="Também copia last.pt além de best.pt para checkpoints/modulo_b/.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI (`python -m train.train_yolo_cvb`)."""
    args = _build_arg_parser().parse_args(argv)
    summary = train_yolo_cvb(
        data_yaml=args.data_yaml,
        model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        rect=not args.no_rect,
        seed=args.seed,
        device=args.device,
        workers=args.workers,
        eval_split=args.eval_split,
        project_dir=args.project_dir,
        run_name=args.run_name,
        checkpoints_dir=args.checkpoints_dir,
        local_mlruns_dir=args.local_mlruns_dir,
        tracking_uri=args.tracking_uri,
        summary_out=args.summary_out,
        save_last=args.save_last,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
