"""Avaliação de impacto operacional sobre predições congeladas da validação (Módulo A)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from data.splits import DEFAULT_SPLITS_DIR, load_fbsi_split
from models.bunk_action import compute_action_impact, score_to_action
from train.seed import set_seed
from train.tracking import EXPERIMENT_MODULO_A, start_experiment_run

ALLOWED_SPLIT = "val"
REQUIRED_PREDICTION_COLUMNS: tuple[str, ...] = (
    "name_id",
    "farm",
    "true_score",
    "pred_score",
)
SCALAR_MLFLOW_METRICS: tuple[str, ...] = (
    "total_samples",
    "score_errors",
    "action_errors",
    "harmless_score_errors",
    "opposite_direction_errors",
    "score_error_rate",
    "action_change_rate_among_errors",
    "action_error_rate",
    "action_accuracy",
)
DEFAULT_OUTPUT_DIR = Path("outputs/modulo_a/action_impact")
DEFAULT_SEED = 42


def validate_eval_split(split: str) -> str:
    """Garante isolamento estrito do split de teste (RNF02), aceitando apenas ``'val'``."""
    if not isinstance(split, str) or split != ALLOWED_SPLIT:
        raise ValueError(
            f"Split inválido para avaliação da Issue #6: {split!r}. "
            f"Apenas '{ALLOWED_SPLIT}' é permitido; o conjunto 'test' (fbsi_test.csv) "
            "é estritamente bloqueado nesta etapa (RNF02)."
        )
    return split


def parse_predictions_arg(items: Sequence[str]) -> dict[str, Path]:
    """Faz o parsing de argumentos ``<abordagem>=<caminho.csv>`` rejeitando duplicatas."""
    if not items:
        raise ValueError("Informe ao menos um par <abordagem>=<caminho.csv> em --predictions.")

    parsed: dict[str, Path] = {}
    for raw_item in items:
        if "=" not in raw_item:
            raise ValueError(
                f"Formato inválido em --predictions: {raw_item!r}. "
                "Esperado <abordagem>=<caminho.csv>."
            )
        raw_mode, raw_path = raw_item.split("=", 1)
        mode = raw_mode.strip()
        path_str = raw_path.strip()
        if not mode or not path_str:
            raise ValueError(
                f"Formato inválido em --predictions: {raw_item!r}. "
                "Abordagem e caminho não podem estar vazios."
            )
        if mode in parsed:
            raise ValueError(f"Abordagem duplicada em --predictions: {mode!r}.")
        parsed[mode] = Path(path_str)

    return parsed


def _parse_and_validate_sdsu_column(series: pd.Series, column_name: str) -> list[float]:
    """Valida todos os valores de uma coluna como escores canônicos da escala SDSU."""
    validated: list[float] = []
    for row_idx, raw_value in enumerate(series.tolist()):
        if isinstance(raw_value, bool):
            raise ValueError(
                f"Valor inválido na coluna '{column_name}' (linha {row_idx}): {raw_value!r}."
            )
        try:
            numeric_value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Valor não numérico na coluna '{column_name}' (linha {row_idx}): {raw_value!r}."
            ) from exc

        try:
            score_to_action(numeric_value)
        except ValueError as exc:
            raise ValueError(
                f"Escore SDSU inválido na coluna '{column_name}' (linha {row_idx}): {raw_value!r}."
            ) from exc

        validated.append(numeric_value)
    return validated


def _normalize_farm_value(value: Any) -> int | str:
    """Normaliza identificador de fazenda para comparação estável com ``fbsi_val.csv``."""
    if isinstance(value, bool):
        raise ValueError(f"Valor inválido na coluna 'farm': {value!r}.")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        raise ValueError(f"Valor não inteiro na coluna 'farm': {value!r}.")
    text = str(value).strip()
    if not text:
        raise ValueError("Valor vazio encontrado na coluna 'farm'.")
    try:
        return int(text)
    except ValueError:
        return text


def _verify_against_fbsi_val(pred_df: pd.DataFrame, splits_dir: Path | str) -> None:
    """Cruza ``name_id``, ``farm`` e ``true_score`` com o split congelado ``fbsi_val.csv``."""
    val_df = load_fbsi_split("val", splits_dir=splits_dir)

    pred_ids = set(pred_df["name_id"].tolist())
    val_ids = set(val_df["name_id"].tolist())
    if pred_ids != val_ids:
        missing_ids = sorted(val_ids - pred_ids)
        extra_ids = sorted(pred_ids - val_ids)
        raise ValueError(
            "Desalinhamento de name_id entre o CSV de predições e fbsi_val.csv: "
            f"esperado={len(val_ids)}, recebido={len(pred_ids)}, "
            f"faltando={missing_ids[:5]}, extras={extra_ids[:5]}."
        )

    aligned_pred = pred_df.set_index("name_id").loc[val_df["name_id"].tolist()]
    expected_farms = val_df["farm"].tolist()
    observed_farms = aligned_pred["farm"].tolist()
    farm_mismatches = [
        name_id
        for name_id, obs, exp in zip(
            val_df["name_id"].tolist(), observed_farms, expected_farms, strict=True
        )
        if obs != exp
    ]
    if farm_mismatches:
        raise ValueError(
            "Divergência na coluna 'farm' entre o CSV de predições e fbsi_val.csv "
            f"em {len(farm_mismatches)} amostra(s): {farm_mismatches[:5]}."
        )

    expected_scores = val_df["score"].astype(float).tolist()
    observed_scores = aligned_pred["true_score"].astype(float).tolist()
    score_mismatches = [
        name_id
        for name_id, obs, exp in zip(
            val_df["name_id"].tolist(), observed_scores, expected_scores, strict=True
        )
        if obs != exp
    ]
    if score_mismatches:
        raise ValueError(
            "Divergência na coluna 'true_score' entre o CSV de predições e fbsi_val.csv "
            f"em {len(score_mismatches)} amostra(s): {score_mismatches[:5]}."
        )


def load_validation_predictions(
    csv_path: Path | str,
    *,
    split: str = ALLOWED_SPLIT,
    verify_split: bool = True,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
) -> pd.DataFrame:
    """Carrega e valida um CSV congelado no contrato ``ADR-0007`` para o split de validação."""
    validate_eval_split(split)

    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo CSV de predições não encontrado: {path}")

    try:
        df = pd.read_csv(path, dtype={"name_id": str})
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV de predições está vazio: {path}") from exc

    missing_cols = sorted(set(REQUIRED_PREDICTION_COLUMNS) - set(df.columns))
    if missing_cols:
        raise ValueError(f"Colunas obrigatórias ausentes em {path}: {', '.join(missing_cols)}.")

    if df.empty:
        raise ValueError(f"CSV de predições está vazio (sem amostras): {path}")

    null_cols = [col for col in REQUIRED_PREDICTION_COLUMNS if df[col].isna().any()]
    if null_cols:
        raise ValueError(
            f"Valores nulos/NaN encontrados nas colunas obrigatórias de {path}: "
            f"{', '.join(null_cols)}."
        )

    cleaned = df.copy()
    cleaned["name_id"] = cleaned["name_id"].astype(str).str.strip()
    if (cleaned["name_id"] == "").any():
        raise ValueError(f"Valores vazios encontrados na coluna 'name_id' em {path}.")

    id_counts = Counter(cleaned["name_id"].tolist())
    duplicate_ids = sorted(nid for nid, count in id_counts.items() if count > 1)
    if duplicate_ids:
        raise ValueError(
            f"Identificadores 'name_id' duplicados em {path}: {', '.join(duplicate_ids[:5])}."
        )

    cleaned["farm"] = [_normalize_farm_value(val) for val in cleaned["farm"].tolist()]
    cleaned["true_score"] = _parse_and_validate_sdsu_column(cleaned["true_score"], "true_score")
    cleaned["pred_score"] = _parse_and_validate_sdsu_column(cleaned["pred_score"], "pred_score")

    if verify_split:
        _verify_against_fbsi_val(cleaned, splits_dir=splits_dir)

    extra_cols = [col for col in cleaned.columns if col not in REQUIRED_PREDICTION_COLUMNS]
    ordered_cols = [*REQUIRED_PREDICTION_COLUMNS, *extra_cols]
    return cleaned.loc[:, ordered_cols].reset_index(drop=True)


def _log_approach_to_mlflow(
    approach: str,
    predictions_path: Path,
    metrics: dict[str, Any],
    *,
    seed: int,
    verify_split: bool,
    tracking_uri: str | None,
) -> str:
    """Registra métricas escalares de impacto operacional no MLflow (ADR-0008)."""
    import mlflow

    scalar_metrics = {name: float(metrics[name]) for name in SCALAR_MLFLOW_METRICS}
    params = {
        "approach": approach,
        "predictions_file": predictions_path.name,
        "verify_split": str(verify_split),
    }
    tags = {
        "task": "bunk_action_eval",
        "approach": approach,
    }
    with start_experiment_run(
        EXPERIMENT_MODULO_A,
        run_name=f"bunk-action-eval-{approach}",
        seed=seed,
        split=ALLOWED_SPLIT,
        params=params,
        tags=tags,
        tracking_uri=tracking_uri,
    ) as run:
        mlflow.log_metrics(scalar_metrics)
        return str(run.info.run_id)


def _build_comparison_summary(approaches: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Constrói resumo comparativo quando há múltiplas abordagens avaliadas."""
    if len(approaches) <= 1:
        return None

    names = list(approaches.keys())
    best_by_action_error = min(
        names,
        key=lambda name: (
            approaches[name]["metrics"]["action_error_rate"],
            approaches[name]["metrics"]["opposite_direction_errors"],
            name,
        ),
    )
    best_by_conditional = min(
        names,
        key=lambda name: (
            approaches[name]["metrics"]["action_change_rate_among_errors"],
            approaches[name]["metrics"]["action_error_rate"],
            name,
        ),
    )
    best_by_opposite = min(
        names,
        key=lambda name: (
            approaches[name]["metrics"]["opposite_direction_errors"],
            approaches[name]["metrics"]["action_error_rate"],
            name,
        ),
    )

    return {
        "best_by_action_error_rate": best_by_action_error,
        "best_by_action_change_rate_among_errors": best_by_conditional,
        "best_by_opposite_direction_errors": best_by_opposite,
        "summary": {
            name: {metric: approaches[name]["metrics"][metric] for metric in SCALAR_MLFLOW_METRICS}
            for name in names
        },
    }


def _format_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def render_action_impact_markdown(report: Mapping[str, Any]) -> str:
    """Renderiza o relatório comparativo em Markdown PT-BR para a validação do Módulo A."""
    approaches: Mapping[str, Mapping[str, Any]] = report["approaches"]
    verify_label = "sim" if report.get("verify_split", True) else "não"
    lines: list[str] = [
        "# Avaliação de Impacto Operacional — Validação (Módulo A)",
        "",
        (
            f"- **Split avaliado:** `{report['split']}` "
            "(isolamento estrito: `fbsi_test.csv` não foi acessado nem utilizado — `RNF02`)."
        ),
        f"- **Seed:** `{report['seed']}` (`RNF01`).",
        f"- **Verificação cruzada com `fbsi_val.csv`:** `{verify_label}`.",
        "",
        "## Resumo Comparativo",
        "",
        (
            "| Abordagem | Amostras | Erros de Escore | Erros de Ação (entre erros) "
            "| Taxa entre Erros | Erros de Ação (global) | Taxa Global de Erro de Ação "
            "| Acurácia de Ação | Direção Oposta (`aumentar ↔ reduzir`) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for approach, payload in approaches.items():
        m = payload["metrics"]
        lines.append(
            f"| `{approach}` "
            f"| {m['total_samples']} "
            f"| {m['score_errors']} ({_format_pct(m['score_error_rate'])}) "
            f"| {m['action_errors']} / {m['score_errors']} "
            f"| {_format_pct(m['action_change_rate_among_errors'])} "
            f"| {m['action_errors']} / {m['total_samples']} "
            f"| {_format_pct(m['action_error_rate'])} "
            f"| {_format_pct(m['action_accuracy'])} "
            f"| {m['opposite_direction_errors']} |"
        )

    comparison = report.get("comparison")
    if isinstance(comparison, Mapping):
        best_global = comparison["best_by_action_error_rate"]
        best_cond = comparison["best_by_action_change_rate_among_errors"]
        best_opp = comparison["best_by_opposite_direction_errors"]
        lines.extend(
            [
                "",
                "### Destaques Comparativos",
                "",
                f"- **Menor taxa global de erro de ação:** `{best_global}`",
                f"- **Menor taxa condicional entre erros de escore:** `{best_cond}`",
                f"- **Menor número de erros graves (`aumentar ↔ reduzir`):** `{best_opp}`",
            ]
        )

    for approach, payload in approaches.items():
        m = payload["metrics"]
        labels = list(m["action_labels"])
        cm = m["action_confusion_matrix"]
        lines.extend(
            [
                "",
                f"## Abordagem: `{approach}`",
                "",
                f"- **Arquivo de predições:** `{payload['predictions_path']}`",
                f"- **Erros inofensivos de escore (mesma ação):** `{m['harmless_score_errors']}`",
            ]
        )
        if payload.get("mlflow_run_id"):
            lines.append(f"- **MLflow Run ID:** `{payload['mlflow_run_id']}`")

        lines.extend(
            [
                "",
                "### Matriz de Confusão de Ações (`3 × 3`)",
                "",
                "| Real \\ Predito | " + " | ".join(f"`{label}`" for label in labels) + " |",
                "| --- | " + " | ".join("---:" for _ in labels) + " |",
            ]
        )
        for label, row in zip(labels, cm, strict=True):
            lines.append(f"| `{label}` | " + " | ".join(str(cell) for cell in row) + " |")

        transitions = m.get("transition_counts", {})
        if transitions:
            lines.extend(["", "### Transições com Erro de Ação", ""])
            for transition, count in transitions.items():
                lines.append(f"- `{transition}`: {count}")

        per_farm = m.get("per_farm")
        if isinstance(per_farm, Mapping) and per_farm:
            lines.extend(
                [
                    "",
                    "### Quebra por Fazenda (`ADR-0001`)",
                    "",
                    (
                        "| Fazenda | Amostras | Erros de Escore | Erros de Ação "
                        "| Taxa entre Erros | Taxa Global | Acurácia de Ação | Direção Oposta |"
                    ),
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for farm_id, fm in per_farm.items():
                lines.append(
                    f"| `{farm_id}` "
                    f"| {fm['count']} "
                    f"| {fm['score_errors']} "
                    f"| {fm['action_errors']} "
                    f"| {_format_pct(fm['action_change_rate_among_errors'])} "
                    f"| {_format_pct(fm['action_error_rate'])} "
                    f"| {_format_pct(fm['action_accuracy'])} "
                    f"| {fm['opposite_direction_errors']} |"
                )

    lines.extend(
        [
            "",
            "## Nota Metodológica (`ADR-0001` / `RNF06` / `RNF02`)",
            "",
            (
                "- Conforme `ADR-0001` e `RNF06`, os splits do FBSI foram gerados com "
                "estratificação por escore SDSU sem agrupamento por fazenda (`farm`); "
                "portanto, as métricas acima refletem o desempenho na validação estratificada "
                "e **não garantem generalização para fazendas não vistas**."
            ),
            (
                "- Em estrita conformidade com `RNF02`, o conjunto de teste (`fbsi_test.csv`) "
                "**não foi lido nem utilizado** nesta avaliação, permanecendo reservado "
                "exclusivamente para a avaliação final única do projeto."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def evaluate_action_impact(
    predictions_by_approach: Mapping[str, Path | str],
    *,
    output_dir: Path | str | None = None,
    split: str = ALLOWED_SPLIT,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    verify_split: bool = True,
    log_mlflow: bool = False,
    tracking_uri: str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Avalia o impacto operacional das predições congeladas de validação e exporta relatórios."""
    validate_eval_split(split)

    if not predictions_by_approach:
        raise ValueError("Informe ao menos uma abordagem em predictions_by_approach.")

    set_seed(seed)

    prepared_approaches: list[tuple[str, Path, dict[str, Any]]] = []
    for approach, raw_path in predictions_by_approach.items():
        csv_path = Path(raw_path)
        pred_df = load_validation_predictions(
            csv_path,
            split=split,
            verify_split=verify_split,
            splits_dir=splits_dir,
        )
        metrics = compute_action_impact(
            true_scores=pred_df["true_score"].tolist(),
            pred_scores=pred_df["pred_score"].tolist(),
            farms=pred_df["farm"].tolist(),
        )
        prepared_approaches.append((approach, csv_path, metrics))

    approaches_report: dict[str, dict[str, Any]] = {}
    for approach, csv_path, metrics in prepared_approaches:
        mlflow_run_id: str | None = None
        if log_mlflow:
            mlflow_run_id = _log_approach_to_mlflow(
                approach=approach,
                predictions_path=csv_path,
                metrics=metrics,
                seed=seed,
                verify_split=verify_split,
                tracking_uri=tracking_uri,
            )

        approaches_report[approach] = {
            "predictions_path": str(csv_path),
            "metrics": metrics,
            "mlflow_run_id": mlflow_run_id,
        }

    report: dict[str, Any] = {
        "split": ALLOWED_SPLIT,
        "seed": int(seed),
        "verify_split": bool(verify_split),
        "approaches": approaches_report,
        "comparison": _build_comparison_summary(approaches_report),
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        json_path = out_path / "action_impact_validation.json"
        json_payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        json_path.write_text(json_payload, encoding="utf-8")

        md_path = out_path / "action_impact_validation.md"
        md_path.write_text(render_action_impact_markdown(report), encoding="utf-8")

    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Avalia o impacto operacional sobre predições congeladas da validação "
            "(ADR-0007) do Módulo A."
        ),
    )
    parser.add_argument(
        "--predictions",
        action="extend",
        nargs="+",
        required=True,
        metavar="MODE=CSV",
        help="Pares <abordagem>=<caminho.csv> (ex.: multiclass=a.csv ordinal=b.csv).",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help=f"Diretório dos splits salvos do FBSI (padrão: {DEFAULT_SPLITS_DIR}).",
    )
    parser.add_argument(
        "--no-verify-split",
        action="store_true",
        default=False,
        help="Desabilita o cruzamento com fbsi_val.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Diretório de saída para JSON e Markdown (padrão: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=ALLOWED_SPLIT,
        help="Split a avaliar (somente 'val' é permitido; 'test' é bloqueado por RNF02).",
    )
    parser.add_argument(
        "--log-mlflow",
        action="store_true",
        default=False,
        help="Registra métricas escalares no MLflow sob modulo-a-cocho (ADR-0008).",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="URI opcional de tracking do MLflow.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed determinística passada para set_seed() (padrão: {DEFAULT_SEED}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI (`python -m train.evaluate_bunk_action`)."""
    args = _build_arg_parser().parse_args(argv)
    validate_eval_split(args.split)
    predictions = parse_predictions_arg(args.predictions)
    evaluate_action_impact(
        predictions,
        output_dir=args.output_dir,
        split=args.split,
        splits_dir=args.splits_dir,
        verify_split=not args.no_verify_split,
        log_mlflow=args.log_mlflow,
        tracking_uri=args.tracking_uri,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
