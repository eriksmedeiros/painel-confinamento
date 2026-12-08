"""Testes unitários do domínio canônico SDSU → Ação de Manejo (Módulo A)."""

from __future__ import annotations

import json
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
    compute_action_impact,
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


def test_compute_action_impact_mixed_scenario() -> None:
    """Valida cenário misto canônico com erros inofensivos, troca de ação e direção oposta."""
    result = compute_action_impact(
        true_scores=[0.0, 1.0, 2.0, 3.0, 4.0],
        pred_scores=[0.5, 2.0, 0.5, 4.0, 4.0],
    )

    assert result["total_samples"] == 5
    assert result["score_errors"] == 4
    assert result["action_errors"] == 2
    assert result["harmless_score_errors"] == 2
    assert result["opposite_direction_errors"] == 1
    assert result["score_error_rate"] == pytest.approx(0.8)
    assert result["action_change_rate_among_errors"] == pytest.approx(0.5)
    assert result["action_error_rate"] == pytest.approx(0.4)
    assert result["action_accuracy"] == pytest.approx(0.6)
    assert result["action_labels"] == ("aumentar", "manter", "reduzir")
    assert result["action_confusion_matrix"] == [
        [1, 0, 0],
        [0, 0, 1],
        [1, 0, 2],
    ]
    assert result["transition_counts"] == {
        "manter->reduzir": 1,
        "reduzir->aumentar": 1,
    }
    assert result["per_farm"] is None
    json.dumps(result)


def test_compute_action_impact_zero_score_errors() -> None:
    """Garante ausência de divisão por zero quando não há erros de escore."""
    result = compute_action_impact(
        true_scores=[0, 0.5, 1, 2.0, 3, 4.0],
        pred_scores=[0.0, 0.5, 1.0, 2, 3.0, 4],
    )

    assert result["total_samples"] == 6
    assert result["score_errors"] == 0
    assert result["action_errors"] == 0
    assert result["harmless_score_errors"] == 0
    assert result["opposite_direction_errors"] == 0
    assert result["score_error_rate"] == 0.0
    assert result["action_change_rate_among_errors"] == 0.0
    assert result["action_error_rate"] == 0.0
    assert result["action_accuracy"] == 1.0
    assert result["action_confusion_matrix"] == [
        [2, 0, 0],
        [0, 1, 0],
        [0, 0, 3],
    ]
    assert result["transition_counts"] == {}
    assert result["per_farm"] is None


def test_compute_action_impact_opposite_directions_both_ways() -> None:
    """Conta erros graves em direção oposta nos dois sentidos (aumentar <-> reduzir)."""
    result = compute_action_impact(
        true_scores=[0.0, 4.0, 1.0],
        pred_scores=[3.0, 0.0, 0.5],
    )

    assert result["score_errors"] == 3
    assert result["action_errors"] == 3
    assert result["harmless_score_errors"] == 0
    assert result["opposite_direction_errors"] == 2
    assert result["transition_counts"] == {
        "aumentar->reduzir": 1,
        "manter->aumentar": 1,
        "reduzir->aumentar": 1,
    }
    assert list(result["transition_counts"].keys()) == [
        "aumentar->reduzir",
        "manter->aumentar",
        "reduzir->aumentar",
    ]


def test_compute_action_impact_per_farm_breakdown() -> None:
    """Quebra métricas operacionais por fazenda ordenadas pelo identificador."""
    result = compute_action_impact(
        true_scores=[0.0, 1.0, 2.0, 0.0, 4.0],
        pred_scores=[0.5, 2.0, 0.5, 0.0, 4.0],
        farms=["farm_b", "farm_a", "farm_b", "farm_a", "farm_c"],
    )

    per_farm = result["per_farm"]
    assert per_farm is not None
    assert list(per_farm.keys()) == ["farm_a", "farm_b", "farm_c"]

    assert per_farm["farm_a"] == {
        "count": 2,
        "score_errors": 1,
        "action_errors": 1,
        "harmless_score_errors": 0,
        "opposite_direction_errors": 0,
        "action_change_rate_among_errors": pytest.approx(1.0),
        "action_error_rate": pytest.approx(0.5),
        "action_accuracy": pytest.approx(0.5),
    }
    assert per_farm["farm_b"] == {
        "count": 2,
        "score_errors": 2,
        "action_errors": 1,
        "harmless_score_errors": 1,
        "opposite_direction_errors": 1,
        "action_change_rate_among_errors": pytest.approx(0.5),
        "action_error_rate": pytest.approx(0.5),
        "action_accuracy": pytest.approx(0.5),
    }
    assert per_farm["farm_c"] == {
        "count": 1,
        "score_errors": 0,
        "action_errors": 0,
        "harmless_score_errors": 0,
        "opposite_direction_errors": 0,
        "action_change_rate_among_errors": 0.0,
        "action_error_rate": 0.0,
        "action_accuracy": 1.0,
    }


def test_compute_action_impact_accepts_iterables() -> None:
    """Aceita geradores/iteráveis para true_scores, pred_scores e farms."""
    result = compute_action_impact(
        true_scores=(s for s in [0.0, 1.0]),
        pred_scores=(s for s in [0.5, 1.0]),
        farms=(f for f in ["fazenda_1", "fazenda_1"]),
    )
    assert result["total_samples"] == 2
    assert result["score_errors"] == 1
    assert result["action_errors"] == 0
    assert result["per_farm"] is not None
    assert result["per_farm"]["fazenda_1"]["count"] == 2


@pytest.mark.parametrize(
    ("true_scores", "pred_scores", "farms"),
    [
        ([], [], None),
        ([], [0.0], None),
        ([0.0], [], None),
        ([0.0, 1.0], [0.0], None),
        ([0.0], [0.0, 1.0], None),
        ([0.0, 1.0], [0.0, 1.0], ["f1"]),
        ([0.0, 1.0], [0.0, 1.0], ["f1", "f2", "f3"]),
        ([0.0, 1.0], [0.0, 1.0], []),
        ([1.5], [1.0], None),
        ([1.0], [1.5], None),
        ([True], [1.0], None),
        ([1.0], [False], None),
        ([None], [1.0], None),
        ([float("nan")], [1.0], None),
        ([1.0], [float("inf")], None),
        (["1.0"], [1.0], None),
    ],
)
def test_compute_action_impact_rejects_invalid_inputs(
    true_scores: list[object],
    pred_scores: list[object],
    farms: list[object] | None,
) -> None:
    """Rejeita listas vazias, comprimentos divergentes e escores fora da escala SDSU."""
    with pytest.raises(ValueError):
        compute_action_impact(true_scores, pred_scores, farms=farms)  # type: ignore[arg-type]


def test_pure_python_no_ml_imports_in_subprocess() -> None:
    """Verifica em subprocesso limpo que models.bunk_action não carrega libs pesadas."""
    script = (
        "import sys; "
        "from models.bunk_action import ("
        "ACTION_ORDER, ACTION_TO_FBSI_ADJUSTMENT, FBSI_ADJUSTMENT_TO_ACTION, "
        "SDSU_SCORE_TO_ACTION, SDSU_SCORES, ManagementAction, "
        "action_to_fbsi_adjustment, compute_action_impact, "
        "fbsi_adjustment_to_action, score_to_action); "
        "assert SDSU_SCORES == (0.0, 0.5, 1.0, 2.0, 3.0, 4.0); "
        "assert len(ACTION_ORDER) == 3; "
        "assert len(SDSU_SCORE_TO_ACTION) == 6; "
        "assert score_to_action(0.5) == ManagementAction.AUMENTAR; "
        "assert fbsi_adjustment_to_action(action_to_fbsi_adjustment('manter')) == 'manter'; "
        "impact = compute_action_impact([0.0, 1.0], [0.5, 2.0], farms=['f1', 'f2']); "
        "assert impact['action_errors'] == 1 and impact['per_farm']['f1']['count'] == 1; "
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
