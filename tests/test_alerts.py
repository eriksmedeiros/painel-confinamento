"""Testes unitários do motor determinístico de alertas de manejo (app/alerts.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from app.alerts import (
    AlertRuleId,
    AlertSeverity,
    AlertThresholds,
    BunkReading,
    HourlyActivity,
    ManagementAlert,
    evaluate_lot_alerts,
)
from models.bunk_action import ManagementAction


def _make_readings(scores: list[float]) -> list[BunkReading]:
    times = ("07:00", "13:00", "18:00", "21:00")
    return [
        BunkReading(
            feeding_time=times[idx] if idx < len(times) else f"{idx:02d}:00",
            score=score,
            name_id=f"img_{idx:03d}",
            farm=0,
            confidence=0.95,
        )
        for idx, score in enumerate(scores)
    ]


def _make_hours(feeding_values: list[float]) -> list[HourlyActivity]:
    return [
        HourlyActivity(
            hour_label=f"{6 + idx:02d}:00",
            feeding_minutes=val,
            drinking_minutes=2.0,
            ruminating_minutes=10.0,
            clip_ids=(f"clip_{idx:03d}",),
        )
        for idx, val in enumerate(feeding_values)
    ]


def test_import_isolation_no_heavy_dependencies() -> None:
    """Importar app.alerts em processo limpo não deve carregar torch/timm/ultralytics/gradio."""
    repo_root = Path(__file__).resolve().parent.parent
    code = (
        "import json, sys; "
        "import app.alerts; "
        "heavy = ('torch', 'timm', 'ultralytics', 'gradio'); "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "print(json.dumps(loaded))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    loaded = json.loads(result.stdout.strip())
    assert loaded == []


def test_enums_defaults_and_immutability() -> None:
    """Valida enums canônicos, valores padrão exatos de AlertThresholds e imutabilidade."""
    assert AlertRuleId.HIGH_LEFTOVER_LOW_FEEDING == "HIGH_LEFTOVER_LOW_FEEDING"
    assert AlertRuleId.CLEAN_BUNK_HIGH_FEEDING == "CLEAN_BUNK_HIGH_FEEDING"
    assert AlertRuleId.CRITICAL_RECURRENT_LEFTOVER == "CRITICAL_RECURRENT_LEFTOVER"

    assert AlertSeverity.ALTA == "alta"
    assert AlertSeverity.MEDIA == "media"

    thresholds = AlertThresholds()
    assert thresholds.high_leftover_score == 2.0
    assert thresholds.clean_bunk_score == 0.5
    assert thresholds.critical_leftover_score == 3.0
    assert thresholds.low_feeding_min_per_hour == 15.0
    assert thresholds.high_feeding_min_per_hour == 30.0
    assert thresholds.min_consecutive_critical_feedings == 2

    reading = BunkReading(feeding_time="07:00", score=2.0)
    assert reading.action == ManagementAction.REDUZIR

    hour = HourlyActivity(hour_label="06:00", feeding_minutes=20.0)
    assert hour.drinking_minutes == 0.0
    assert hour.ruminating_minutes == 0.0
    assert hour.clip_ids == ()

    with pytest.raises(FrozenInstanceError):
        thresholds.low_feeding_min_per_hour = 10.0  # type: ignore[misc]

    with pytest.raises(FrozenInstanceError):
        reading.score = 1.0  # type: ignore[misc]

    with pytest.raises(FrozenInstanceError):
        hour.feeding_minutes = 15.0  # type: ignore[misc]


def test_healthy_lot_returns_no_alerts() -> None:
    """Lote saudável (escore 1.0 e 22.0 min/h) não dispara nenhum alerta."""
    alerts = evaluate_lot_alerts(
        lot_id="Lote 01",
        bunk_readings=_make_readings([1.0, 1.0, 1.0]),
        hourly_activities=_make_hours([20.0, 24.0]),
    )
    assert alerts == []


def test_high_leftover_low_feeding_triggers() -> None:
    """Sobra alta (>= 2.0) com atividade alimentar média < 15.0 min/h dispara alerta ALTA."""
    alerts = evaluate_lot_alerts(
        lot_id="Lote 02",
        bunk_readings=_make_readings([1.0, 2.0, 1.0]),
        hourly_activities=_make_hours([6.0, 10.0]),  # mean = 8.0
    )
    assert len(alerts) == 1
    alert = alerts[0]
    assert isinstance(alert, ManagementAlert)
    assert alert.lot_id == "Lote 02"
    assert alert.rule_id == AlertRuleId.HIGH_LEFTOVER_LOW_FEEDING
    assert alert.severity == AlertSeverity.ALTA
    assert alert.message == (
        "Sobra alta no trato das 13:00, com atividade alimentar média de 8,0 min/h "
        "(esperado acima de 15,0 min/h)."
    )
    assert "reduz" in alert.recommendation.lower()
    assert alert.evidence["avg_feeding_minutes"] == pytest.approx(8.0)
    assert alert.evidence["threshold"] == pytest.approx(15.0)
    assert len(alert.evidence["trigger_feedings"]) == 1


@pytest.mark.parametrize(
    ("scores", "feeding_values"),
    [
        ([1.0, 2.0, 1.0], [15.0, 15.0]),  # boundary: avg == 15.0 (not strictly below)
        ([1.0, 2.0, 1.0], [24.0, 24.0]),  # normal feeding
        ([0.0, 0.5, 1.0], [10.0, 10.0]),  # low feeding but all scores < 2.0
    ],
)
def test_high_leftover_low_feeding_non_triggers(
    scores: list[float], feeding_values: list[float]
) -> None:
    """Não dispara HIGH_LEFTOVER_LOW_FEEDING na fronteira ou sem ambas as condições."""
    alerts = evaluate_lot_alerts(
        lot_id="Lote 02",
        bunk_readings=_make_readings(scores),
        hourly_activities=_make_hours(feeding_values),
    )
    assert all(a.rule_id != AlertRuleId.HIGH_LEFTOVER_LOW_FEEDING for a in alerts)


@pytest.mark.parametrize("avg_feeding", [30.0, 36.5])
def test_clean_bunk_high_feeding_triggers(avg_feeding: float) -> None:
    """Cocho limpo (<= 0.5) com atividade alimentar média >= 30.0 min/h dispara alerta MEDIA."""
    alerts = evaluate_lot_alerts(
        lot_id="Lote 03",
        bunk_readings=_make_readings([0.5, 1.0, 1.0]),
        hourly_activities=_make_hours([avg_feeding, avg_feeding]),
    )
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert.lot_id == "Lote 03"
    assert alert.rule_id == AlertRuleId.CLEAN_BUNK_HIGH_FEEDING
    assert alert.severity == AlertSeverity.MEDIA
    assert "aument" in alert.recommendation.lower()
    assert alert.evidence["avg_feeding_minutes"] == pytest.approx(avg_feeding)
    assert alert.evidence["threshold"] == pytest.approx(30.0)
    assert len(alert.evidence["trigger_feedings"]) == 1


def test_alert_messages_are_plain_language() -> None:
    """Mensagens sem prefixo do lote, colchetes, operadores ou ponto decimal."""
    high = evaluate_lot_alerts("Lote 02", _make_readings([2.0, 3.0, 2.0]), _make_hours([3.8]))
    assert high[0].message.startswith("Sobra alta nos tratos das 07:00, 13:00 e 18:00,")

    clean = evaluate_lot_alerts("Lote 03", _make_readings([0.0, 0.5, 1.0]), _make_hours([42.1]))
    assert clean[0].message == (
        "Cocho limpo nos tratos das 07:00 e 13:00, com atividade alimentar média de "
        "42,1 min/h (acima de 30,0 min/h). Pode estar faltando ração."
    )

    critical = evaluate_lot_alerts("Lote 04", _make_readings([3.0, 4.0, 1.0]), _make_hours([20.0]))
    assert critical[0].message == (
        "Sobra crítica (escore 3,0 ou mais) nos tratos das 07:00 e 13:00: "
        "2 de 3 tratos do dia, 2 seguidos."
    )

    for alert in [*high, *clean, *critical]:
        for smell in ("Lote", "[", "]", ">=", "—", "(s)"):
            assert smell not in alert.message
            assert smell not in alert.title
            assert smell not in alert.recommendation
        assert "/" not in alert.title
        assert "/" not in alert.recommendation


@pytest.mark.parametrize(
    ("scores", "feeding_values"),
    [
        ([0.5, 1.0, 1.0], [22.0, 22.0]),
        ([0.0, 1.0, 1.0], [29.99, 29.99]),  # strictly below 30.0
        ([1.0, 2.0, 1.0], [35.0, 35.0]),  # high feeding without clean bunk
    ],
)
def test_clean_bunk_high_feeding_non_triggers(
    scores: list[float], feeding_values: list[float]
) -> None:
    """Não dispara CLEAN_BUNK_HIGH_FEEDING abaixo de 30.0 min/h ou sem cocho limpo."""
    alerts = evaluate_lot_alerts(
        lot_id="Lote 03",
        bunk_readings=_make_readings(scores),
        hourly_activities=_make_hours(feeding_values),
    )
    assert all(a.rule_id != AlertRuleId.CLEAN_BUNK_HIGH_FEEDING for a in alerts)


@pytest.mark.parametrize(
    "scores",
    [
        [3.0, 4.0, 1.0],  # consecutive (>= 2)
        [3.0, 4.0, 1.0, 1.0],  # consecutive (2 of 4, not majority, still triggers)
        [3.0, 1.0, 3.0],  # majority (2 of 3 > 1.5), non-consecutive
    ],
)
def test_critical_recurrent_leftover_triggers(scores: list[float]) -> None:
    """Sobra crítica (>= 3.0) consecutiva ou majoritária dispara mesmo com atividade normal."""
    alerts = evaluate_lot_alerts(
        lot_id="Lote 04",
        bunk_readings=_make_readings(scores),
        hourly_activities=_make_hours([20.0, 20.0]),
    )
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert.lot_id == "Lote 04"
    assert alert.rule_id == AlertRuleId.CRITICAL_RECURRENT_LEFTOVER
    assert alert.severity == AlertSeverity.MEDIA
    assert "dieta" in alert.recommendation.lower() or "redu" in alert.recommendation.lower()
    assert len(alert.evidence["critical_feedings"]) == 2


@pytest.mark.parametrize(
    "scores",
    [
        [1.0, 3.0, 1.0],  # isolated 1 of 3
        [3.0, 1.0],  # boundary len=2: 1 of 2 is NOT strictly > 1.0
    ],
)
def test_critical_recurrent_leftover_non_triggers(scores: list[float]) -> None:
    """Sobra crítica isolada sem recorrência nem maioria não dispara alerta."""
    alerts = evaluate_lot_alerts(
        lot_id="Lote 04",
        bunk_readings=_make_readings(scores),
        hourly_activities=_make_hours([22.0, 22.0]),
    )
    assert alerts == []


def test_multi_alert_combination_and_deterministic_ordering() -> None:
    """Múltiplas regras ordenam por severidade (ALTA -> MEDIA) e depois ordem canônica."""
    readings = _make_readings([3.0, 4.0])
    hours = _make_hours([7.5, 7.5])

    first = evaluate_lot_alerts("Lote 02", readings, hours)
    second = evaluate_lot_alerts("Lote 02", readings, hours)

    assert first == second
    assert [a.rule_id for a in first] == [
        AlertRuleId.HIGH_LEFTOVER_LOW_FEEDING,
        AlertRuleId.CRITICAL_RECURRENT_LEFTOVER,
    ]
    assert [a.severity for a in first] == [AlertSeverity.ALTA, AlertSeverity.MEDIA]

    # Equal severity (MEDIA): CLEAN_BUNK_HIGH_FEEDING precedes CRITICAL_RECURRENT_LEFTOVER
    media_alerts = evaluate_lot_alerts(
        "Lote Misto",
        _make_readings([0.0, 3.0, 4.0]),
        _make_hours([32.0, 32.0]),
    )
    assert [a.rule_id for a in media_alerts] == [
        AlertRuleId.CLEAN_BUNK_HIGH_FEEDING,
        AlertRuleId.CRITICAL_RECURRENT_LEFTOVER,
    ]


def test_custom_thresholds_override() -> None:
    """Limiares customizados em AlertThresholds alteram o comportamento das regras."""
    custom = AlertThresholds(
        high_leftover_score=2.0,
        clean_bunk_score=0.0,
        critical_leftover_score=4.0,
        low_feeding_min_per_hour=20.0,
        high_feeding_min_per_hour=25.0,
        min_consecutive_critical_feedings=3,
    )
    # Score 0.5 does NOT trigger clean bunk when clean_bunk_score=0.0
    # Score 3.0, 3.0 does NOT trigger critical when critical_leftover_score=4.0
    # Score 2.0 + feeding 18.0 triggers HIGH_LEFTOVER_LOW_FEEDING because low=20.0
    alerts = evaluate_lot_alerts(
        lot_id="Lote Custom",
        bunk_readings=_make_readings([0.5, 3.0, 3.0, 2.0]),
        hourly_activities=_make_hours([18.0, 18.0]),
        thresholds=custom,
    )
    assert [a.rule_id for a in alerts] == [AlertRuleId.HIGH_LEFTOVER_LOW_FEEDING]


@pytest.mark.parametrize("bad_score", [1.5, -1.0, float("nan"), float("inf"), True, "2.0"])
def test_invalid_bunk_reading_score_raises_value_error(bad_score: object) -> None:
    """Escores SDSU inválidos são rejeitados via score_to_action()."""
    with pytest.raises(ValueError):
        BunkReading(feeding_time="07:00", score=bad_score)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_minutes",
    [-0.1, 60.1, float("nan"), float("inf"), float("-inf"), True, "15"],
)
@pytest.mark.parametrize(
    "field",
    ["feeding_minutes", "drinking_minutes", "ruminating_minutes"],
)
def test_invalid_hourly_activity_minutes_raises_value_error(
    field: str, bad_minutes: object
) -> None:
    """Minutos negativos, > 60, não finitos, bool ou não reais levantam ValueError."""
    kwargs: dict[str, object] = {"hour_label": "06:00", "feeding_minutes": 10.0}
    kwargs[field] = bad_minutes
    with pytest.raises(ValueError):
        HourlyActivity(**kwargs)  # type: ignore[arg-type]


def test_evaluate_lot_alerts_rejects_empty_inputs() -> None:
    """lot_id vazio, leituras vazias ou horas vazias levantam ValueError."""
    valid_readings = _make_readings([1.0])
    valid_hours = _make_hours([20.0])

    with pytest.raises(ValueError):
        evaluate_lot_alerts("   ", valid_readings, valid_hours)

    with pytest.raises(ValueError):
        evaluate_lot_alerts("Lote 01", [], valid_hours)

    with pytest.raises(ValueError):
        evaluate_lot_alerts("Lote 01", valid_readings, [])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"low_feeding_min_per_hour": 30.0, "high_feeding_min_per_hour": 30.0},
        {"low_feeding_min_per_hour": 35.0, "high_feeding_min_per_hour": 30.0},
        {"low_feeding_min_per_hour": -1.0},
        {"high_feeding_min_per_hour": 61.0},
        {"low_feeding_min_per_hour": float("nan")},
        {"high_feeding_min_per_hour": True},
        {"high_leftover_score": 1.5},
        {"clean_bunk_score": 2.0, "high_leftover_score": 2.0},
        {"clean_bunk_score": 3.0, "high_leftover_score": 2.0},
        {"critical_leftover_score": 1.0, "high_leftover_score": 2.0},
        {"min_consecutive_critical_feedings": 0},
        {"min_consecutive_critical_feedings": True},
    ],
)
def test_invalid_thresholds_raises_value_error(kwargs: dict[str, object]) -> None:
    """Limiares incoerentes ou fora de domínio levantam ValueError."""
    with pytest.raises(ValueError):
        AlertThresholds(**kwargs)  # type: ignore[arg-type]
