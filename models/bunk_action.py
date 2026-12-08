"""Domínio canônico de tradução de escore SDSU para ação de manejo (Módulo A)."""

from __future__ import annotations

import math
from collections.abc import Iterable
from enum import StrEnum
from numbers import Real
from types import MappingProxyType
from typing import Any

SDSU_SCORES: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)


class ManagementAction(StrEnum):
    """Ações canônicas de manejo alimentar em PT-BR."""

    AUMENTAR = "aumentar"
    MANTER = "manter"
    REDUZIR = "reduzir"


ACTION_ORDER: tuple[ManagementAction, ...] = (
    ManagementAction.AUMENTAR,
    ManagementAction.MANTER,
    ManagementAction.REDUZIR,
)

SDSU_SCORE_TO_ACTION: MappingProxyType[float, ManagementAction] = MappingProxyType(
    {
        0.0: ManagementAction.AUMENTAR,
        0.5: ManagementAction.AUMENTAR,
        1.0: ManagementAction.MANTER,
        2.0: ManagementAction.REDUZIR,
        3.0: ManagementAction.REDUZIR,
        4.0: ManagementAction.REDUZIR,
    }
)

ACTION_TO_FBSI_ADJUSTMENT: MappingProxyType[ManagementAction, str] = MappingProxyType(
    {
        ManagementAction.AUMENTAR: "increase",
        ManagementAction.MANTER: "maintenance",
        ManagementAction.REDUZIR: "decrease",
    }
)

FBSI_ADJUSTMENT_TO_ACTION: MappingProxyType[str, ManagementAction] = MappingProxyType(
    {adjustment: action for action, adjustment in ACTION_TO_FBSI_ADJUSTMENT.items()}
)


def score_to_action(score: float | int) -> ManagementAction:
    """Traduz um escore canônico da escala SDSU para a ação de manejo recomendada."""
    if isinstance(score, bool) or not isinstance(score, Real):
        raise ValueError(f"Escore SDSU inválido: {score!r}. Valores aceitos: {SDSU_SCORES}.")

    try:
        value = float(score)
    except OverflowError as exc:
        raise ValueError(
            f"Escore SDSU inválido: {score!r}. Valores aceitos: {SDSU_SCORES}."
        ) from exc
    if not math.isfinite(value) or value not in SDSU_SCORE_TO_ACTION:
        raise ValueError(f"Escore SDSU inválido: {score!r}. Valores aceitos: {SDSU_SCORES}.")

    return SDSU_SCORE_TO_ACTION[value]


def action_to_fbsi_adjustment(action: ManagementAction | str) -> str:
    """Converte ação canônica em PT-BR para o rótulo oficial ``adjustment`` do FBSI."""
    if not isinstance(action, str) or action not in ACTION_TO_FBSI_ADJUSTMENT:
        valid_actions = tuple(str(item) for item in ACTION_ORDER)
        raise ValueError(f"Ação de manejo inválida: {action!r}. Valores aceitos: {valid_actions}.")

    return ACTION_TO_FBSI_ADJUSTMENT[ManagementAction(action)]


def fbsi_adjustment_to_action(adjustment: str) -> ManagementAction:
    """Converte rótulo oficial ``adjustment`` do FBSI para ``ManagementAction``."""
    if not isinstance(adjustment, str) or adjustment not in FBSI_ADJUSTMENT_TO_ACTION:
        valid_adjustments = tuple(FBSI_ADJUSTMENT_TO_ACTION.keys())
        raise ValueError(
            f"Ajuste FBSI inválido: {adjustment!r}. Valores aceitos: {valid_adjustments}."
        )

    return FBSI_ADJUSTMENT_TO_ACTION[adjustment]


_ACTION_INDEX: MappingProxyType[ManagementAction, int] = MappingProxyType(
    {action: idx for idx, action in enumerate(ACTION_ORDER)}
)
_OPPOSITE_DIRECTION_PAIRS: frozenset[tuple[ManagementAction, ManagementAction]] = frozenset(
    {
        (ManagementAction.AUMENTAR, ManagementAction.REDUZIR),
        (ManagementAction.REDUZIR, ManagementAction.AUMENTAR),
    }
)


def _compute_action_rates(
    total: int,
    score_errors: int,
    action_errors: int,
) -> tuple[int, float, float, float]:
    """Calcula erros inofensivos e taxas operacionais sem divisão por zero."""
    harmless_score_errors = score_errors - action_errors
    action_change_rate_among_errors = action_errors / score_errors if score_errors > 0 else 0.0
    action_error_rate = action_errors / total
    action_accuracy = 1.0 - action_error_rate
    return (
        harmless_score_errors,
        action_change_rate_among_errors,
        action_error_rate,
        action_accuracy,
    )


def compute_action_impact(
    true_scores: Iterable[float | int],
    pred_scores: Iterable[float | int],
    farms: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Calcula métricas determinísticas de impacto operacional dos erros de escore SDSU."""
    true_list = list(true_scores)
    pred_list = list(pred_scores)

    if not true_list or not pred_list:
        raise ValueError("true_scores e pred_scores não podem estar vazios.")
    if len(true_list) != len(pred_list):
        raise ValueError(
            f"Comprimentos divergentes entre true_scores ({len(true_list)}) "
            f"e pred_scores ({len(pred_list)})."
        )

    farm_list: list[Any] | None = None
    if farms is not None:
        farm_list = list(farms)
        if len(farm_list) != len(true_list):
            raise ValueError(
                f"Comprimentos divergentes entre farms ({len(farm_list)}) "
                f"e true_scores ({len(true_list)})."
            )

    total_samples = len(true_list)
    score_errors = 0
    action_errors = 0
    opposite_direction_errors = 0
    confusion_matrix = [[0, 0, 0] for _ in ACTION_ORDER]
    farm_counters: dict[Any, list[int]] = {}

    for idx, (raw_true, raw_pred) in enumerate(zip(true_list, pred_list, strict=True)):
        true_action = score_to_action(raw_true)
        pred_action = score_to_action(raw_pred)

        is_score_error = int(float(raw_true) != float(raw_pred))
        is_action_error = int(true_action != pred_action)
        is_opposite = int((true_action, pred_action) in _OPPOSITE_DIRECTION_PAIRS)

        score_errors += is_score_error
        action_errors += is_action_error
        opposite_direction_errors += is_opposite

        true_idx = _ACTION_INDEX[true_action]
        pred_idx = _ACTION_INDEX[pred_action]
        confusion_matrix[true_idx][pred_idx] += 1

        if farm_list is not None:
            farm_id = farm_list[idx]
            counts = farm_counters.get(farm_id)
            if counts is None:
                counts = [0, 0, 0, 0]
                farm_counters[farm_id] = counts
            counts[0] += 1
            counts[1] += is_score_error
            counts[2] += is_action_error
            counts[3] += is_opposite

    (
        harmless_score_errors,
        action_change_rate_among_errors,
        action_error_rate,
        action_accuracy,
    ) = _compute_action_rates(total_samples, score_errors, action_errors)

    transition_counts: dict[str, int] = {}
    for true_idx, true_action in enumerate(ACTION_ORDER):
        for pred_idx, pred_action in enumerate(ACTION_ORDER):
            if true_idx == pred_idx:
                continue
            count = confusion_matrix[true_idx][pred_idx]
            if count > 0:
                transition_counts[f"{true_action.value}->{pred_action.value}"] = count

    per_farm: dict[Any, dict[str, Any]] | None = None
    if farm_list is not None:
        try:
            sorted_farm_ids = sorted(farm_counters.keys())
        except TypeError:
            sorted_farm_ids = sorted(farm_counters.keys(), key=str)

        per_farm = {}
        for farm_id in sorted_farm_ids:
            f_count, f_score_err, f_action_err, f_opposite = farm_counters[farm_id]
            f_harmless, f_change_rate, f_error_rate, f_acc = _compute_action_rates(
                f_count, f_score_err, f_action_err
            )
            per_farm[farm_id] = {
                "count": f_count,
                "score_errors": f_score_err,
                "action_errors": f_action_err,
                "harmless_score_errors": f_harmless,
                "opposite_direction_errors": f_opposite,
                "action_change_rate_among_errors": f_change_rate,
                "action_error_rate": f_error_rate,
                "action_accuracy": f_acc,
            }

    return {
        "total_samples": total_samples,
        "score_errors": score_errors,
        "action_errors": action_errors,
        "harmless_score_errors": harmless_score_errors,
        "opposite_direction_errors": opposite_direction_errors,
        "score_error_rate": score_errors / total_samples,
        "action_change_rate_among_errors": action_change_rate_among_errors,
        "action_error_rate": action_error_rate,
        "action_accuracy": action_accuracy,
        "action_labels": tuple(action.value for action in ACTION_ORDER),
        "action_confusion_matrix": confusion_matrix,
        "transition_counts": transition_counts,
        "per_farm": per_farm,
    }
