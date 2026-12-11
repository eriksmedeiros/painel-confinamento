"""Painel Gradio leve em CPU para o dia simulado do confinamento (RF08/RNF06)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import gradio as gr
import pandas as pd

from app.alerts import DEFAULT_THRESHOLDS, AlertSeverity, AlertThresholds, ManagementAlert
from app.simulated_day import (
    DEFAULT_BUNDLE_DIR,
    DEFAULT_SEED,
    DEFAULT_SPLITS_DIR,
    SimulatedDay,
    SimulatedLot,
    load_simulated_day,
)
from models.bunk_action import ManagementAction

SIMULATION_AND_DOMAIN_NOTICE: str = (
    "**Aviso Obrigatório (`RNF06`) — Dia Simulado e Domínios Distintos:** "
    "Este painel apresenta um **dia simulado** montado exclusivamente a partir de amostras "
    "reservadas do split de **teste** (`RF08`), extrapolando clipes de **15 s** linearmente "
    "para **min/h** (`fração × 60.0`) como convenção acadêmica de simulação. "
    "Os módulos combinam **domínios distintos**: fotos de leitura de cocho de **confinamento "
    "de bovinos de corte no Brasil** (**FBSI** — UFMG/UFJF) e vídeos de **bovinos Angus em "
    "pastejo na Austrália** (**CVB** — CSIRO)."
)

SIMULATION_NOTICE_SHORT: str = (
    "Dia simulado para demonstração: combina fotos de cocho de confinamentos no Brasil "
    "com vídeos de bovinos a pasto na Austrália."
)

_ORIGIN_DESCRIPTIONS: dict[str, str] = {
    "demo_test_metadata": (
        "demonstração pré-avaliação do contrato a partir dos metadados dos splits de teste "
        "(nenhum checkpoint `.pt` foi executado sobre o split de teste)"
    ),
    "frozen_test_predictions": (
        "predições congeladas dos modelos treinados sobre o split de teste (Issue #11)"
    ),
}

_SEVERITY_LABELS: dict[AlertSeverity, str] = {
    AlertSeverity.ALTA: "ALTA",
    AlertSeverity.MEDIA: "MÉDIA",
}


_STATUS_LABELS: dict[AlertSeverity, str] = {
    AlertSeverity.ALTA: "Crítico",
    AlertSeverity.MEDIA: "Atenção",
}

_ACTION_LABELS: dict[str, str] = {
    ManagementAction.AUMENTAR.value: "Aumentar oferta",
    ManagementAction.MANTER.value: "Manter oferta",
    ManagementAction.REDUZIR.value: "Reduzir oferta",
}


def lot_status_label(severity: AlertSeverity | None) -> str:
    """Traduz a maior severidade do lote em status para o produtor."""
    if severity is None:
        return "Tudo certo"
    return _STATUS_LABELS[AlertSeverity(severity)]


def action_label(action: ManagementAction | str) -> str:
    """Traduz a ação de manejo em rótulo legível."""
    return _ACTION_LABELS[str(action)]


def format_number_ptbr(value: float, digits: int = 1) -> str:
    """Formata número com vírgula decimal."""
    return f"{value:.{digits}f}".replace(".", ",")


def format_notice_banner(simulated_day: SimulatedDay) -> str:
    """Formata o banner permanente de aviso obrigatório RNF06 com a origem ativa dos dados."""
    origin_desc = _ORIGIN_DESCRIPTIONS.get(
        simulated_day.data_origin,
        simulated_day.data_origin,
    )
    return (
        f"> {SIMULATION_AND_DOMAIN_NOTICE}\n>\n"
        f"> **Origem ativa dos dados:** `{simulated_day.data_origin}` — {origin_desc}. "
        f"(`schema_version={simulated_day.schema_version}`, `seed={simulated_day.seed}`)"
    )


def _format_severity_label(severity: AlertSeverity | None) -> str:
    if severity is None:
        return "Nenhum"
    return _SEVERITY_LABELS.get(severity, str(severity).upper())


def format_lots_overview_table(simulated_day: SimulatedDay) -> pd.DataFrame:
    """Formata a tabela consolidada entre todos os lotes do dia simulado."""
    rows: list[dict[str, object]] = []
    for lot in simulated_day.lots:
        rows.append(
            {
                "Lote": lot.lot_id,
                "Perfil Simulado": lot.profile_label,
                "Escore Médio SDSU": round(lot.mean_bunk_score, 2),
                "Ação Predominante": str(lot.predominant_action),
                "Atividade Alimentar Média (min/h)": round(lot.avg_feeding_minutes, 1),
                "Água (min/h)": round(lot.avg_drinking_minutes, 1),
                "Ruminação (min/h)": round(lot.avg_ruminating_minutes, 1),
                "Total de Alertas": len(lot.alerts),
                "Maior Severidade": _format_severity_label(lot.highest_severity),
            }
        )
    return pd.DataFrame(rows)


def format_lot_summary_markdown(lot: SimulatedLot) -> str:
    """Formata o cabeçalho resumido com indicadores do lote selecionado."""
    return (
        f"### {lot.lot_id} · {lot.profile_label}\n\n"
        f"Status: {lot_status_label(lot.highest_severity)} · "
        f"Ação do dia: {action_label(lot.predominant_action)}\n\n"
        f"Escore de cocho {format_number_ptbr(lot.mean_bunk_score, 2)} · "
        f"Atividade alimentar {format_number_ptbr(lot.avg_feeding_minutes)} min/h"
    )


def _format_single_alert_card(alert: ManagementAlert) -> str:
    return (
        f"#### {lot_status_label(alert.severity)}: {alert.title}\n\n"
        f"{alert.message}\n\n"
        f"Recomendação: {alert.recommendation}"
    )


def format_lot_alerts_markdown(lot: SimulatedLot) -> str:
    """Formata os cartões de alerta de manejo ou estado sem alertas do lote."""
    if not lot.alerts:
        return "### Alertas\n\nNenhum alerta ativo para este lote."

    cards = "\n\n".join(_format_single_alert_card(alert) for alert in lot.alerts)
    return f"### Alertas\n\n{cards}"


def format_bunk_readings_table(lot: SimulatedLot) -> pd.DataFrame:
    """Formata a tabela de leituras diárias de cocho (Módulo A / FBSI) do lote."""
    rows: list[dict[str, object]] = []
    for reading in lot.bunk_readings:
        rows.append(
            {
                "Horário": reading.feeding_time,
                "Amostra FBSI (name_id)": reading.name_id if reading.name_id is not None else "—",
                "Fazenda": str(reading.farm) if reading.farm is not None else "—",
                "Escore SDSU": round(reading.score, 1),
                "Confiança": f"{reading.confidence:.2f}" if reading.confidence is not None else "—",
                "Ação Recomendada": str(reading.action),
            }
        )
    return pd.DataFrame(rows)


def format_hourly_activity_table(lot: SimulatedLot) -> pd.DataFrame:
    """Formata a linha do tempo horária de comportamentos com rastreabilidade de clipes CVB."""
    rows: list[dict[str, object]] = []
    for activity in lot.hourly_activities:
        rows.append(
            {
                "Hora": activity.hour_label,
                "Atividade Alimentar — Grazing (min/h)": round(activity.feeding_minutes, 1),
                "Água — Drinking (min/h)": round(activity.drinking_minutes, 1),
                "Ruminação — Ruminating (min/h)": round(activity.ruminating_minutes, 1),
                "Clipes CVB": ", ".join(activity.clip_ids) if activity.clip_ids else "—",
            }
        )
    return pd.DataFrame(rows)


def format_hourly_chart_dataframe(lot: SimulatedLot) -> pd.DataFrame:
    """Formata DataFrame enxuto para o gráfico nativo gr.BarPlot de atividade alimentar."""
    return pd.DataFrame(
        [
            {
                "hora": activity.hour_label,
                "atividade_alimentar_min_h": round(activity.feeding_minutes, 1),
            }
            for activity in lot.hourly_activities
        ]
    )


def render_lot_detail(
    simulated_day: SimulatedDay,
    lot_id: str,
) -> tuple[str, str, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Retorna os artefatos formatados para o lote selecionado no painel."""
    for lot in simulated_day.lots:
        if lot.lot_id == lot_id:
            return (
                format_lot_summary_markdown(lot),
                format_lot_alerts_markdown(lot),
                format_bunk_readings_table(lot),
                format_hourly_chart_dataframe(lot),
                format_hourly_activity_table(lot),
            )
    raise ValueError(f"Lote não encontrado no dia simulado: {lot_id!r}.")


def build_dashboard(
    simulated_day: SimulatedDay | None = None,
    *,
    module_a_csv: Path | str | None = None,
    module_b_parquet: Path | str | None = None,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    bundle_dir: Path | str = DEFAULT_BUNDLE_DIR,
    seed: int = DEFAULT_SEED,
    thresholds: AlertThresholds = DEFAULT_THRESHOLDS,
) -> gr.Blocks:
    """Constrói o painel Gradio leve em CPU com aviso permanente RNF06 e 4 lotes."""
    day = (
        simulated_day
        if simulated_day is not None
        else load_simulated_day(
            module_a_csv=module_a_csv,
            module_b_parquet=module_b_parquet,
            splits_dir=splits_dir,
            bundle_dir=bundle_dir,
            seed=seed,
            thresholds=thresholds,
        )
    )
    if not day.lots:
        raise ValueError("simulated_day deve conter ao menos um lote para renderizar o painel.")

    lot_choices: list[tuple[str, str]] = [(lot.lot_name, lot.lot_id) for lot in day.lots]
    default_lot_id = day.lots[0].lot_id
    (
        initial_summary,
        initial_alerts,
        initial_bunk_df,
        initial_chart_df,
        initial_hourly_df,
    ) = render_lot_detail(day, default_lot_id)

    def _on_lot_change(
        selected_lot_id: str,
    ) -> tuple[str, str, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        return render_lot_detail(day, selected_lot_id)

    with gr.Blocks(title="Painel Diário do Confinamento") as demo:
        gr.Markdown("# Painel Diário do Confinamento")
        gr.Markdown(value=format_notice_banner(day), elem_id="rnf06-notice-banner")

        gr.Markdown("## Visão Geral dos Lotes")
        gr.Dataframe(
            value=format_lots_overview_table(day),
            interactive=False,
            label="Resumo Consolidado dos Lotes",
        )

        gr.Markdown("## Detalhamento por Lote")
        lot_selector = gr.Dropdown(
            choices=lot_choices,
            value=default_lot_id,
            label="Selecionar Lote",
        )
        lot_summary_md = gr.Markdown(value=initial_summary)
        lot_alerts_md = gr.Markdown(value=initial_alerts)

        bunk_table = gr.Dataframe(
            value=initial_bunk_df,
            interactive=False,
            label="Leituras Diárias de Cocho (FBSI — Escala SDSU)",
        )
        hourly_chart = gr.BarPlot(
            value=initial_chart_df,
            x="hora",
            y="atividade_alimentar_min_h",
            x_title="Hora Simulada",
            y_title="Atividade Alimentar — Grazing (min/h)",
            title="Atividade Alimentar Horária (Grazing)",
            y_lim=[0, 60],
        )
        hourly_table = gr.Dataframe(
            value=initial_hourly_df,
            interactive=False,
            label="Atividade Horária, Contexto Auxiliar e Rastreabilidade CVB",
        )

        lot_selector.change(
            fn=_on_lot_change,
            inputs=[lot_selector],
            outputs=[lot_summary_md, lot_alerts_md, bunk_table, hourly_chart, hourly_table],
        )

    return demo


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Executa o Painel Diário do Confinamento (Gradio leve em CPU)."
    )
    parser.add_argument(
        "--module-a-csv",
        type=Path,
        default=None,
        help="Caminho opcional para predições congeladas do Módulo A (CSV ADR-0007).",
    )
    parser.add_argument(
        "--module-b-parquet",
        type=Path,
        default=None,
        help="Caminho opcional para predições congeladas do Módulo B (Parquet ADR-0013).",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help="Diretório dos CSVs de split (padrão: data/splits).",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=DEFAULT_BUNDLE_DIR,
        help="Diretório padrão do pacote congelado de teste (padrão: outputs/panel_test_bundle).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Semente determinística da simulação (padrão: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Endereço de bind do servidor Gradio (padrão: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Porta HTTP do servidor Gradio (padrão: 7860).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Constrói o painel em memória para verificação e sai com código 0 sem subir servidor.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint CLI para execução local ou verificação (--check-only) do painel."""
    args = _build_arg_parser().parse_args(argv)
    demo = build_dashboard(
        module_a_csv=args.module_a_csv,
        module_b_parquet=args.module_b_parquet,
        splits_dir=args.splits_dir,
        bundle_dir=args.bundle_dir,
        seed=args.seed,
    )
    if args.check_only:
        return 0
    demo.launch(server_name=args.host, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
