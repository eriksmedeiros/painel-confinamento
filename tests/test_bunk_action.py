"""Testes unitários do domínio canônico SDSU → Ação de Manejo (Módulo A)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import pandas as pd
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
from train.evaluate_bunk_action import (
    SCALAR_MLFLOW_METRICS,
    evaluate_action_impact,
    load_validation_predictions,
    parse_predictions_arg,
)
from train.evaluate_bunk_action import (
    main as evaluate_bunk_action_main,
)
from train.tracking import EXPERIMENT_MODULO_A, load_runs_dataframe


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
        10**400,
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
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}\nstdout: {result.stdout}"


# ---------------------------------------------------------------------------
# Testes de train/evaluate_bunk_action.py (avaliação sobre predições congeladas)
# ---------------------------------------------------------------------------


def _build_synthetic_validation_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Cria fbsi_val.csv e CSVs congelados ADR-0007 para multiclass e ordinal."""
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    val_rows = [
        {
            "name_id": "img_001",
            "image_path": "dataset/0/img_001.jpg",
            "score": 0.0,
            "farm": 1,
            "adjustment": "increase",
            "split": "val",
        },
        {
            "name_id": "img_002",
            "image_path": "dataset/1/img_002.jpg",
            "score": 1.0,
            "farm": 1,
            "adjustment": "maintenance",
            "split": "val",
        },
        {
            "name_id": "img_003",
            "image_path": "dataset/2/img_003.jpg",
            "score": 2.0,
            "farm": 2,
            "adjustment": "decrease",
            "split": "val",
        },
        {
            "name_id": "img_004",
            "image_path": "dataset/3/img_004.jpg",
            "score": 3.0,
            "farm": 2,
            "adjustment": "decrease",
            "split": "val",
        },
        {
            "name_id": "img_005",
            "image_path": "dataset/4/img_005.jpg",
            "score": 4.0,
            "farm": 3,
            "adjustment": "decrease",
            "split": "val",
        },
    ]
    pd.DataFrame(val_rows).to_csv(splits_dir / "fbsi_val.csv", index=False)

    # multiclass (ordem propositalmente diferente de fbsi_val.csv):
    # - img_001: 0.0 -> 0.5 (erro inofensivo, mesma ação aumentar)
    # - img_002: 1.0 -> 2.0 (erro de ação manter->reduzir)
    # - img_003: 2.0 -> 2.0 (acerto)
    # - img_004: 3.0 -> 4.0 (erro inofensivo, mesma ação reduzir)
    # - img_005: 4.0 -> 4.0 (acerto)
    # Totais: 5 amostras, 3 score_errors, 1 action_error, 2 harmless, 0 opposite
    mc_rows = [
        {"name_id": "img_005", "farm": 3, "true_score": 4.0, "pred_score": 4.0, "confidence": 0.95},
        {"name_id": "img_001", "farm": 1, "true_score": 0.0, "pred_score": 0.5, "confidence": 0.80},
        {"name_id": "img_004", "farm": 2, "true_score": 3.0, "pred_score": 4.0, "confidence": 0.70},
        {"name_id": "img_002", "farm": 1, "true_score": 1.0, "pred_score": 2.0, "confidence": 0.65},
        {"name_id": "img_003", "farm": 2, "true_score": 2.0, "pred_score": 2.0, "confidence": 0.90},
    ]
    mc_path = tmp_path / "val_predictions_multiclass.csv"
    pd.DataFrame(mc_rows).to_csv(mc_path, index=False)

    # ordinal:
    # - img_001: 0.0 -> 0.5 (erro inofensivo)
    # - img_002: 1.0 -> 2.0 (erro de ação manter->reduzir)
    # - img_003: 2.0 -> 0.5 (erro grave de direção oposta reduzir->aumentar)
    # - img_004: 3.0 -> 4.0 (erro inofensivo)
    # - img_005: 4.0 -> 4.0 (acerto)
    # Totais: 5 amostras, 4 score_errors, 2 action_errors, 2 harmless, 1 opposite
    ord_rows = [
        {"name_id": "img_001", "farm": 1, "true_score": 0.0, "pred_score": 0.5, "confidence": 0.72},
        {"name_id": "img_002", "farm": 1, "true_score": 1.0, "pred_score": 2.0, "confidence": 0.60},
        {"name_id": "img_003", "farm": 2, "true_score": 2.0, "pred_score": 0.5, "confidence": 0.55},
        {"name_id": "img_004", "farm": 2, "true_score": 3.0, "pred_score": 4.0, "confidence": 0.68},
        {"name_id": "img_005", "farm": 3, "true_score": 4.0, "pred_score": 4.0, "confidence": 0.91},
    ]
    ord_path = tmp_path / "val_predictions_ordinal.csv"
    pd.DataFrame(ord_rows).to_csv(ord_path, index=False)

    return splits_dir, mc_path, ord_path


@pytest.mark.parametrize("invalid_split", ["test", "train", "VAL", "", "holdout"])
def test_evaluate_action_impact_blocks_non_val_splits_before_io(
    tmp_path: Path, invalid_split: str
) -> None:
    """RNF02: bloqueia split != 'val' (incluindo 'test') ANTES de ler arquivos ou iniciar MLflow."""
    missing_csv = tmp_path / "nao_existe.csv"
    out_dir = tmp_path / "out"
    mlruns_dir = tmp_path / "mlruns"

    with pytest.raises(ValueError, match="val"):
        evaluate_action_impact(
            {"multiclass": missing_csv},
            output_dir=out_dir,
            split=invalid_split,
            splits_dir=tmp_path / "splits_inexistente",
            verify_split=True,
            log_mlflow=True,
            tracking_uri=mlruns_dir.as_uri(),
        )

    assert not out_dir.exists()
    assert not mlruns_dir.exists()


@pytest.mark.parametrize("invalid_split", ["test", "train", "all"])
def test_load_validation_predictions_blocks_non_val_split_before_io(
    tmp_path: Path, invalid_split: str
) -> None:
    """load_validation_predictions bloqueia split != 'val' antes de tentar abrir o CSV."""
    with pytest.raises(ValueError, match="val"):
        load_validation_predictions(
            tmp_path / "nao_existe.csv",
            split=invalid_split,
            verify_split=True,
            splits_dir=tmp_path / "splits_inexistente",
        )


def test_load_validation_predictions_valid_and_crosschecked(tmp_path: Path) -> None:
    """Carrega CSV ADR-0007 válido e cruza com fbsi_val.csv independentemente da ordem."""
    splits_dir, mc_path, _ = _build_synthetic_validation_fixture(tmp_path)

    df = load_validation_predictions(mc_path, split="val", verify_split=True, splits_dir=splits_dir)

    assert len(df) == 5
    assert set(df["name_id"]) == {"img_001", "img_002", "img_003", "img_004", "img_005"}
    assert list(df.columns[:4]) == ["name_id", "farm", "true_score", "pred_score"]


def test_load_validation_predictions_rejects_malformed_csvs(tmp_path: Path) -> None:
    """Rejeita CSV vazio, colunas ausentes, NaN, escore SDSU inválido e name_id duplicado."""
    # 1) Coluna obrigatória ausente
    missing_col = tmp_path / "missing_col.csv"
    pd.DataFrame([{"name_id": "img_001", "farm": 1, "true_score": 0.0}]).to_csv(
        missing_col, index=False
    )
    with pytest.raises(ValueError, match="pred_score"):
        load_validation_predictions(missing_col, verify_split=False)

    # 2) CSV vazio (somente cabeçalho)
    empty_rows = tmp_path / "empty_rows.csv"
    empty_rows.write_text("name_id,farm,true_score,pred_score\n", encoding="utf-8")
    with pytest.raises(ValueError, match="vazio"):
        load_validation_predictions(empty_rows, verify_split=False)

    # 3) CSV completamente vazio (0 bytes)
    zero_bytes = tmp_path / "zero_bytes.csv"
    zero_bytes.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="vazio"):
        load_validation_predictions(zero_bytes, verify_split=False)

    # 4) Valor NaN/nulo em coluna obrigatória
    with_nan = tmp_path / "with_nan.csv"
    with_nan.write_text(
        "name_id,farm,true_score,pred_score\nimg_001,1,0.0,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="nulo|NaN|ausente"):
        load_validation_predictions(with_nan, verify_split=False)

    # 5) Escore SDSU inválido em pred_score
    bad_score = tmp_path / "bad_score.csv"
    pd.DataFrame([{"name_id": "img_001", "farm": 1, "true_score": 0.0, "pred_score": 1.5}]).to_csv(
        bad_score, index=False
    )
    with pytest.raises(ValueError, match="SDSU|inválido"):
        load_validation_predictions(bad_score, verify_split=False)

    # 6) Escore não numérico em true_score
    non_numeric = tmp_path / "non_numeric.csv"
    non_numeric.write_text(
        "name_id,farm,true_score,pred_score\nimg_001,1,alto,1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SDSU|numéric|inválido"):
        load_validation_predictions(non_numeric, verify_split=False)

    # 7) name_id duplicado
    dup_id = tmp_path / "dup_id.csv"
    pd.DataFrame(
        [
            {"name_id": "img_001", "farm": 1, "true_score": 0.0, "pred_score": 0.0},
            {"name_id": "img_001", "farm": 1, "true_score": 0.0, "pred_score": 0.5},
        ]
    ).to_csv(dup_id, index=False)
    with pytest.raises(ValueError, match="duplicad"):
        load_validation_predictions(dup_id, verify_split=False)


def test_load_validation_predictions_rejects_misaligned_with_fbsi_val(tmp_path: Path) -> None:
    """Rejeita desalinhamento de name_id, farm ou true_score contra fbsi_val.csv."""
    splits_dir, mc_path, _ = _build_synthetic_validation_fixture(tmp_path)
    base_df = pd.read_csv(mc_path)

    # 1) name_id diferente (ex.: amostra do teste ou faltante)
    wrong_id_df = base_df.copy()
    wrong_id_df.loc[0, "name_id"] = "img_999"
    wrong_id_path = tmp_path / "wrong_id.csv"
    wrong_id_df.to_csv(wrong_id_path, index=False)
    with pytest.raises(ValueError, match="name_id"):
        load_validation_predictions(wrong_id_path, verify_split=True, splits_dir=splits_dir)

    # 2) farm divergente para um name_id
    wrong_farm_df = base_df.copy()
    wrong_farm_df.loc[wrong_farm_df["name_id"] == "img_001", "farm"] = 99
    wrong_farm_path = tmp_path / "wrong_farm.csv"
    wrong_farm_df.to_csv(wrong_farm_path, index=False)
    with pytest.raises(ValueError, match="farm"):
        load_validation_predictions(wrong_farm_path, verify_split=True, splits_dir=splits_dir)

    # 3) true_score divergente do score oficial de fbsi_val.csv
    wrong_score_df = base_df.copy()
    wrong_score_df.loc[wrong_score_df["name_id"] == "img_002", "true_score"] = 0.5
    wrong_score_path = tmp_path / "wrong_score.csv"
    wrong_score_df.to_csv(wrong_score_path, index=False)
    with pytest.raises(ValueError, match="true_score"):
        load_validation_predictions(wrong_score_path, verify_split=True, splits_dir=splits_dir)


def test_evaluate_action_impact_exports_json_and_markdown(tmp_path: Path) -> None:
    """Consolida multiclass vs. ordinal e exporta JSON e Markdown PT-BR completos."""
    splits_dir, mc_path, ord_path = _build_synthetic_validation_fixture(tmp_path)
    out_dir = tmp_path / "report_out"

    report = evaluate_action_impact(
        {"multiclass": mc_path, "ordinal": ord_path},
        output_dir=out_dir,
        split="val",
        splits_dir=splits_dir,
        verify_split=True,
        log_mlflow=False,
        seed=42,
    )

    json_path = out_dir / "action_impact_validation.json"
    md_path = out_dir / "action_impact_validation.md"
    assert json_path.is_file()
    assert md_path.is_file()

    saved_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved_json["split"] == "val"
    assert saved_json["seed"] == 42
    assert set(saved_json["approaches"].keys()) == {"multiclass", "ordinal"}

    mc_metrics = saved_json["approaches"]["multiclass"]["metrics"]
    assert mc_metrics["total_samples"] == 5
    assert mc_metrics["score_errors"] == 3
    assert mc_metrics["action_errors"] == 1
    assert mc_metrics["harmless_score_errors"] == 2
    assert mc_metrics["opposite_direction_errors"] == 0
    assert mc_metrics["action_change_rate_among_errors"] == pytest.approx(1 / 3)
    assert mc_metrics["action_error_rate"] == pytest.approx(0.2)
    assert mc_metrics["action_accuracy"] == pytest.approx(0.8)

    ord_metrics = saved_json["approaches"]["ordinal"]["metrics"]
    assert ord_metrics["total_samples"] == 5
    assert ord_metrics["score_errors"] == 4
    assert ord_metrics["action_errors"] == 2
    assert ord_metrics["harmless_score_errors"] == 2
    assert ord_metrics["opposite_direction_errors"] == 1
    assert ord_metrics["action_change_rate_among_errors"] == pytest.approx(0.5)
    assert ord_metrics["action_error_rate"] == pytest.approx(0.4)
    assert ord_metrics["action_accuracy"] == pytest.approx(0.6)

    assert saved_json["comparison"] is not None
    assert saved_json["comparison"]["best_by_action_error_rate"] == "multiclass"
    assert saved_json["comparison"]["best_by_action_change_rate_among_errors"] == "multiclass"
    assert saved_json["comparison"]["best_by_opposite_direction_errors"] == "multiclass"
    assert report["split"] == "val"

    md_text = md_path.read_text(encoding="utf-8")
    assert "multiclass" in md_text
    assert "ordinal" in md_text
    assert "1 / 3" in md_text
    assert "2 / 4" in md_text
    assert "1 / 5" in md_text
    assert "2 / 5" in md_text
    assert "aumentar" in md_text
    assert "manter" in md_text
    assert "reduzir" in md_text
    assert "ADR-0001" in md_text
    assert "RNF06" in md_text
    assert "fbsi_test.csv" in md_text
    assert "RNF02" in md_text


def test_evaluate_action_impact_logs_to_mlflow_file_store(tmp_path: Path) -> None:
    """Registra métricas escalares no MLflow sob modulo-a-cocho com split='val'."""
    pytest.importorskip("mlflow")
    splits_dir, mc_path, ord_path = _build_synthetic_validation_fixture(tmp_path)
    out_dir = tmp_path / "mlflow_out"
    mlruns_dir = tmp_path / "mlruns_local"
    tracking_uri = mlruns_dir.resolve().as_uri()

    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("MLFLOW_TRACKING_URI", None)
        report = evaluate_action_impact(
            {"multiclass": mc_path, "ordinal": ord_path},
            output_dir=out_dir,
            split="val",
            splits_dir=splits_dir,
            verify_split=True,
            log_mlflow=True,
            tracking_uri=tracking_uri,
            seed=42,
        )

        runs_df = load_runs_dataframe(EXPERIMENT_MODULO_A, tracking_uri=tracking_uri)

    mc_run_id = report["approaches"]["multiclass"]["mlflow_run_id"]
    ord_run_id = report["approaches"]["ordinal"]["mlflow_run_id"]
    assert isinstance(mc_run_id, str) and mc_run_id
    assert isinstance(ord_run_id, str) and ord_run_id
    assert mc_run_id != ord_run_id

    saved_json = json.loads((out_dir / "action_impact_validation.json").read_text(encoding="utf-8"))
    assert saved_json["approaches"]["multiclass"]["mlflow_run_id"] == mc_run_id
    assert saved_json["approaches"]["ordinal"]["mlflow_run_id"] == ord_run_id

    assert set(runs_df["run_id"]) >= {mc_run_id, ord_run_id}
    mc_row = runs_df.loc[runs_df["run_id"] == mc_run_id].iloc[0]
    assert mc_row["tags.split"] == "val"
    assert mc_row["tags.seed"] == "42"
    assert mc_row["params.approach"] == "multiclass"
    assert mc_row["params.verify_split"] == "True"
    for metric_name in SCALAR_MLFLOW_METRICS:
        assert f"metrics.{metric_name}" in runs_df.columns
    assert float(mc_row["metrics.action_errors"]) == 1.0
    assert float(mc_row["metrics.action_error_rate"]) == pytest.approx(0.2)
    assert float(mc_row["metrics.action_accuracy"]) == pytest.approx(0.8)

    # Garante que nenhum artefato .pt/.pth foi salvo no file store do MLflow
    weight_files = list(mlruns_dir.rglob("*.pt")) + list(mlruns_dir.rglob("*.pth"))
    assert weight_files == []


@pytest.mark.parametrize(
    ("second_case", "expected_exc"),
    [
        ("invalid_csv", ValueError),
        ("missing_csv", FileNotFoundError),
    ],
)
def test_evaluate_action_impact_is_atomic_for_mlflow_on_second_approach_failure(
    tmp_path: Path,
    second_case: str,
    expected_exc: type[Exception],
) -> None:
    """Não registra runs no MLflow se qualquer abordagem falhar na validação."""
    pytest.importorskip("mlflow")
    splits_dir, mc_path, _ = _build_synthetic_validation_fixture(tmp_path)
    out_dir = tmp_path / "atomic_out"
    mlruns_dir = tmp_path / "mlruns_atomic"
    tracking_uri = mlruns_dir.resolve().as_uri()

    if second_case == "invalid_csv":
        second_path = tmp_path / "invalid_second.csv"
        pd.DataFrame(
            [{"name_id": "img_001", "farm": 1, "true_score": 0.0, "pred_score": 1.5}]
        ).to_csv(second_path, index=False)
    else:
        second_path = tmp_path / "missing_second.csv"

    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("MLFLOW_TRACKING_URI", None)
        with pytest.raises(expected_exc):
            evaluate_action_impact(
                {"multiclass": mc_path, "ordinal": second_path},
                output_dir=out_dir,
                split="val",
                splits_dir=splits_dir,
                verify_split=True,
                log_mlflow=True,
                tracking_uri=tracking_uri,
                seed=42,
            )

        assert not out_dir.exists()
        assert not mlruns_dir.exists()
        runs_df = load_runs_dataframe(EXPERIMENT_MODULO_A, tracking_uri=tracking_uri)
        assert runs_df.empty


def test_parse_predictions_arg_valid_and_invalid() -> None:
    """Valida parsing de pares <mode>=<path.csv> e rejeita formatos inválidos ou duplicados."""
    parsed = parse_predictions_arg(["multiclass=a/mc.csv", "ordinal=b/ord.csv"])
    assert parsed == {"multiclass": Path("a/mc.csv"), "ordinal": Path("b/ord.csv")}

    for bad_args in (
        [],
        ["sem_igual.csv"],
        ["=caminho.csv"],
        ["multiclass="],
        ["  =caminho.csv"],
        ["multiclass=a.csv", "multiclass=b.csv"],
    ):
        with pytest.raises(ValueError):
            parse_predictions_arg(bad_args)


def test_cli_main_end_to_end_and_blocks_test_split(tmp_path: Path) -> None:
    """Testa CLI main([...]) em fluxo feliz, --no-verify-split e bloqueio de --split test."""
    splits_dir, mc_path, ord_path = _build_synthetic_validation_fixture(tmp_path)
    out_dir = tmp_path / "cli_out"

    rc = evaluate_bunk_action_main(
        [
            "--predictions",
            f"multiclass={mc_path}",
            f"ordinal={ord_path}",
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(out_dir),
            "--split",
            "val",
            "--seed",
            "7",
        ]
    )
    assert rc == 0
    saved = json.loads((out_dir / "action_impact_validation.json").read_text(encoding="utf-8"))
    assert saved["seed"] == 7
    assert (out_dir / "action_impact_validation.md").is_file()

    # --no-verify-split funciona sem fbsi_val.csv presente
    out_no_verify = tmp_path / "cli_no_verify"
    rc_no_verify = evaluate_bunk_action_main(
        [
            "--predictions",
            f"multiclass={mc_path}",
            "--splits-dir",
            str(tmp_path / "dir_vazio"),
            "--no-verify-split",
            "--output-dir",
            str(out_no_verify),
        ]
    )
    assert rc_no_verify == 0
    assert (out_no_verify / "action_impact_validation.json").is_file()

    # --split test deve falhar com ValueError antes de criar saída
    out_blocked = tmp_path / "cli_blocked"
    with pytest.raises(ValueError, match="val"):
        evaluate_bunk_action_main(
            [
                "--predictions",
                f"multiclass={tmp_path / 'nao_existe.csv'}",
                "--split",
                "test",
                "--output-dir",
                str(out_blocked),
            ]
        )
    assert not out_blocked.exists()
