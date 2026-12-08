"""Domínio canônico de tradução de escore SDSU para ação de manejo (Módulo A)."""

from __future__ import annotations

import math
from enum import StrEnum
from numbers import Real
from types import MappingProxyType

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

    value = float(score)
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
