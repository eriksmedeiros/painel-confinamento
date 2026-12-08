"""Testes unitários do domínio canônico SDSU → Ação de Manejo (Módulo A)."""

from __future__ import annotations

import subprocess
import sys
from types import MappingProxyType

import pytest

from models.bunk_action import (
    ACTION_ORDER,
    ACTION_TO_FBSI_ADJUSTMENT,
    FBSI_ADJUSTMENT_TO_ACTION,
    SDSU_SCORE_TO_ACTION,
    SDSU_SCORES,
    ManagementAction,
    action_to_fbsi_adjustment,
    fbsi_adjustment_to_action,
    score_to_action,
)


def test_canonical_constants_and_enum() -> None:
    """Valida constantes canônicas SDSU, Enum PT-BR e mapas oficiais."""
    assert SDSU_SCORES == (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)

    assert ManagementAction.AUMENTAR == "aumentar"
    assert ManagementAction.MANTER == "manter"
    assert ManagementAction.REDUZIR == "reduzir"

    assert ACTION_ORDER == (
        ManagementAction.AUMENTAR,
        ManagementAction.MANTER,
        ManagementAction.REDUZIR,
    )
    assert tuple(str(action) for action in ACTION_ORDER) == ("aumentar", "manter", "reduzir")

    assert dict(SDSU_SCORE_TO_ACTION) == {
        0.0: ManagementAction.AUMENTAR,
        0.5: ManagementAction.AUMENTAR,
        1.0: ManagementAction.MANTER,
        2.0: ManagementAction.REDUZIR,
        3.0: ManagementAction.REDUZIR,
        4.0: ManagementAction.REDUZIR,
    }
    assert dict(ACTION_TO_FBSI_ADJUSTMENT) == {
        ManagementAction.AUMENTAR: "increase",
        ManagementAction.MANTER: "maintenance",
        ManagementAction.REDUZIR: "decrease",
    }
    assert dict(FBSI_ADJUSTMENT_TO_ACTION) == {
        "increase": ManagementAction.AUMENTAR,
        "maintenance": ManagementAction.MANTER,
        "decrease": ManagementAction.REDUZIR,
    }


def test_canonical_mappings_are_immutable() -> None:
    """Garante que os dicionários canônicos são somente leitura."""
    for mapping in (SDSU_SCORE_TO_ACTION, ACTION_TO_FBSI_ADJUSTMENT, FBSI_ADJUSTMENT_TO_ACTION):
        assert isinstance(mapping, MappingProxyType)

    with pytest.raises(TypeError):
        SDSU_SCORE_TO_ACTION[0.0] = ManagementAction.REDUZIR  # type: ignore[index]

    with pytest.raises(TypeError):
        ACTION_TO_FBSI_ADJUSTMENT[ManagementAction.AUMENTAR] = "other"  # type: ignore[index]

    with pytest.raises(TypeError):
        FBSI_ADJUSTMENT_TO_ACTION["increase"] = ManagementAction.MANTER  # type: ignore[index]


@pytest.mark.parametrize(
    ("score", "expected_action"),
    [
        (0.0, ManagementAction.AUMENTAR),
        (0, ManagementAction.AUMENTAR),
        (0.5, ManagementAction.AUMENTAR),
        (1.0, ManagementAction.MANTER),
        (1, ManagementAction.MANTER),
        (2.0, ManagementAction.REDUZIR),
        (2, ManagementAction.REDUZIR),
        (3.0, ManagementAction.REDUZIR),
        (3, ManagementAction.REDUZIR),
        (4.0, ManagementAction.REDUZIR),
        (4, ManagementAction.REDUZIR),
    ],
)
def test_score_to_action_valid_scores(
    score: float | int, expected_action: ManagementAction
) -> None:
    """Aceita os 6 escores SDSU em float e seus equivalentes exatos em int."""
    action = score_to_action(score)
    assert isinstance(action, ManagementAction)
    assert action == expected_action


@pytest.mark.parametrize(
    "invalid_score",
    [
        -1,
        -0.5,
        0.25,
        1.5,
        2.5,
        4.5,
        5.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        None,
        "1.0",
        "aumentar",
        [1.0],
        {1.0: "manter"},
        (1.0,),
        object(),
    ],
)
def test_score_to_action_rejects_invalid_inputs(invalid_score: object) -> None:
    """Rejeita valores fora da escala, não finitos, booleanos e tipos inválidos."""
    with pytest.raises(ValueError) as exc_info:
        score_to_action(invalid_score)  # type: ignore[arg-type]

    message = str(exc_info.value)
    for valid_score in SDSU_SCORES:
        assert str(valid_score) in message


@pytest.mark.parametrize(
    ("action", "expected_adjustment"),
    [
        (ManagementAction.AUMENTAR, "increase"),
        (ManagementAction.MANTER, "maintenance"),
        (ManagementAction.REDUZIR, "decrease"),
        ("aumentar", "increase"),
        ("manter", "maintenance"),
        ("reduzir", "decrease"),
    ],
)
def test_action_to_fbsi_adjustment_valid(
    action: ManagementAction | str, expected_adjustment: str
) -> None:
    """Converte ManagementAction ou string PT-BR canônica para coluna adjustment do FBSI."""
    assert action_to_fbsi_adjustment(action) == expected_adjustment


@pytest.mark.parametrize(
    "invalid_action",
    [
        "increase",
        "AUMENTAR",
        "manter ",
        "",
        "desconhecida",
        None,
        1,
        True,
        ["aumentar"],
        {"action": "aumentar"},
    ],
)
def test_action_to_fbsi_adjustment_rejects_invalid_inputs(invalid_action: object) -> None:
    """Rejeita ações desconhecidas ou tipos inválidos ao converter para FBSI."""
    with pytest.raises(ValueError):
        action_to_fbsi_adjustment(invalid_action)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("adjustment", "expected_action"),
    [
        ("increase", ManagementAction.AUMENTAR),
        ("maintenance", ManagementAction.MANTER),
        ("decrease", ManagementAction.REDUZIR),
    ],
)
def test_fbsi_adjustment_to_action_valid(
    adjustment: str, expected_action: ManagementAction
) -> None:
    """Converte valores oficiais da coluna adjustment do FBSI para ManagementAction."""
    action = fbsi_adjustment_to_action(adjustment)
    assert isinstance(action, ManagementAction)
    assert action == expected_action


@pytest.mark.parametrize(
    "invalid_adjustment",
    [
        "aumentar",
        "INCREASE",
        "increase ",
        "",
        "maintain",
        None,
        0,
        False,
        ["increase"],
        {"adjustment": "increase"},
    ],
)
def test_fbsi_adjustment_to_action_rejects_invalid_inputs(invalid_adjustment: object) -> None:
    """Rejeita strings FBSI desconhecidas ou tipos inválidos."""
    with pytest.raises(ValueError):
        fbsi_adjustment_to_action(invalid_adjustment)  # type: ignore[arg-type]


def test_fbsi_bidirectional_roundtrip() -> None:
    """Garante ida e volta exata entre ManagementAction e FBSI adjustment."""
    for action in ACTION_ORDER:
        adjustment = action_to_fbsi_adjustment(action)
        assert fbsi_adjustment_to_action(adjustment) == action


def test_sdsu_scores_parity_with_fbsi_dataset() -> None:
    """Garante paridade exata entre SDSU_SCORES de bunk_action e data.fbsi_dataset."""
    from data.fbsi_dataset import SDSU_SCORES as DATASET_SDSU_SCORES

    assert SDSU_SCORES == DATASET_SDSU_SCORES


def test_pure_python_no_ml_imports_in_subprocess() -> None:
    """Verifica em subprocesso limpo que models.bunk_action não carrega libs pesadas."""
    script = (
        "import sys; "
        "from models.bunk_action import ("
        "ACTION_ORDER, ACTION_TO_FBSI_ADJUSTMENT, FBSI_ADJUSTMENT_TO_ACTION, "
        "SDSU_SCORE_TO_ACTION, SDSU_SCORES, ManagementAction, "
        "action_to_fbsi_adjustment, fbsi_adjustment_to_action, score_to_action); "
        "assert SDSU_SCORES == (0.0, 0.5, 1.0, 2.0, 3.0, 4.0); "
        "assert len(ACTION_ORDER) == 3; "
        "assert len(SDSU_SCORE_TO_ACTION) == 6; "
        "assert score_to_action(0.5) == ManagementAction.AUMENTAR; "
        "assert fbsi_adjustment_to_action(action_to_fbsi_adjustment('manter')) == 'manter'; "
        "forbidden = {'torch', 'torchvision', 'timm'}; "
        "loaded = forbidden & set(sys.modules); "
        "assert not loaded, f'Dependências pesadas carregadas: {loaded}'"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}\nstdout: {result.stdout}"
