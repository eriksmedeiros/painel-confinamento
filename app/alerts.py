"""Motor determinístico de regras de alerta de manejo em Python puro."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from numbers import Real
from typing import Any

from models.bunk_action import ManagementAction, score_to_action


class AlertRuleId(StrEnum):
    """Identificadores canônicos das regras determinísticas de alerta."""

    HIGH_LEFTOVER_LOW_FEEDING = "HIGH_LEFTOVER_LOW_FEEDING"
    CLEAN_BUNK_HIGH_FEEDING = "CLEAN_BUNK_HIGH_FEEDING"
    CRITICAL_RECURRENT_LEFTOVER = "CRITICAL_RECURRENT_LEFTOVER"


class AlertSeverity(StrEnum):
    """Níveis canônicos de severidade dos alertas de manejo."""

    ALTA = "alta"
    MEDIA = "media"


_SEVERITY_ORDER: dict[AlertSeverity, int] = {
    AlertSeverity.ALTA: 0,
    AlertSeverity.MEDIA: 1,
}

_RULE_ORDER: dict[AlertRuleId, int] = {
    AlertRuleId.HIGH_LEFTOVER_LOW_FEEDING: 0,
    AlertRuleId.CLEAN_BUNK_HIGH_FEEDING: 1,
    AlertRuleId.CRITICAL_RECURRENT_LEFTOVER: 2,
}


def _validate_non_blank_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} deve ser uma string não vazia.")
    return value


def _validate_minutes(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(
            f"{field_name} inválido: {value!r}. Deve ser número real finito em [0.0, 60.0]."
        )
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"{field_name} inválido: {value!r}. Deve ser número real finito em [0.0, 60.0]."
        ) from exc
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 60.0:
        raise ValueError(f"{field_name} inválido: {value!r}. Deve estar no intervalo [0.0, 60.0].")
    return numeric


def _validate_sdsu_threshold(value: object, field_name: str) -> float:
    try:
        score_to_action(value)  # type: ignore[arg-type]
    except ValueError as exc:
        raise ValueError(f"Limiar {field_name} inválido: {exc}") from exc
    return float(value)  # type: ignore[arg-type]


@dataclass(frozen=True)
class AlertThresholds:
    """Limiares configuráveis das regras de alerta do painel."""

    high_leftover_score: float = 2.0
    clean_bunk_score: float = 0.5
    critical_leftover_score: float = 3.0
    low_feeding_min_per_hour: float = 15.0
    high_feeding_min_per_hour: float = 30.0
    min_consecutive_critical_feedings: int = 2

    def __post_init__(self) -> None:
        high_leftover = _validate_sdsu_threshold(self.high_leftover_score, "high_leftover_score")
        clean_bunk = _validate_sdsu_threshold(self.clean_bunk_score, "clean_bunk_score")
        critical_leftover = _validate_sdsu_threshold(
            self.critical_leftover_score, "critical_leftover_score"
        )

        if clean_bunk >= high_leftover:
            raise ValueError(
                f"Limiares incoerentes: clean_bunk_score ({clean_bunk}) deve ser menor que "
                f"high_leftover_score ({high_leftover})."
            )
        if critical_leftover < high_leftover:
            raise ValueError(
                f"Limiares incoerentes: critical_leftover_score ({critical_leftover}) deve ser "
                f"maior ou igual a high_leftover_score ({high_leftover})."
            )

        low_feeding = _validate_minutes(self.low_feeding_min_per_hour, "low_feeding_min_per_hour")
        high_feeding = _validate_minutes(
            self.high_feeding_min_per_hour, "high_feeding_min_per_hour"
        )
        if low_feeding >= high_feeding:
            raise ValueError(
                f"Limiares incoerentes: low_feeding_min_per_hour ({low_feeding}) deve ser menor "
                f"que high_feeding_min_per_hour ({high_feeding})."
            )

        min_consecutive = self.min_consecutive_critical_feedings
        if isinstance(min_consecutive, bool) or not isinstance(min_consecutive, int):
            raise ValueError(
                "min_consecutive_critical_feedings deve ser inteiro >= 1; "
                f"recebido {min_consecutive!r}."
            )
        if min_consecutive < 1:
            raise ValueError(
                f"min_consecutive_critical_feedings deve ser >= 1; recebido {min_consecutive}."
            )

        object.__setattr__(self, "high_leftover_score", high_leftover)
        object.__setattr__(self, "clean_bunk_score", clean_bunk)
        object.__setattr__(self, "critical_leftover_score", critical_leftover)
        object.__setattr__(self, "low_feeding_min_per_hour", low_feeding)
        object.__setattr__(self, "high_feeding_min_per_hour", high_feeding)


DEFAULT_THRESHOLDS = AlertThresholds()


@dataclass(frozen=True)
class BunkReading:
    """Leitura diária de cocho para um trato de determinado lote."""

    feeding_time: str
    score: float
    name_id: str | None = None
    farm: int | str | None = None
    confidence: float | None = None

    def __post_init__(self) -> None:
        _validate_non_blank_str(self.feeding_time, "feeding_time")
        score_to_action(self.score)
        object.__setattr__(self, "score", float(self.score))

    @property
    def action(self) -> ManagementAction:
        """Ação canônica de manejo derivada do escore SDSU."""
        return score_to_action(self.score)


@dataclass(frozen=True)
class HourlyActivity:
    """Resumo de atividade comportamental em uma hora simulada (em min/h)."""

    hour_label: str
    feeding_minutes: float
    drinking_minutes: float = 0.0
    ruminating_minutes: float = 0.0
    clip_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_non_blank_str(self.hour_label, "hour_label")
        object.__setattr__(
            self, "feeding_minutes", _validate_minutes(self.feeding_minutes, "feeding_minutes")
        )
        object.__setattr__(
            self,
            "drinking_minutes",
            _validate_minutes(self.drinking_minutes, "drinking_minutes"),
        )
        object.__setattr__(
            self,
            "ruminating_minutes",
            _validate_minutes(self.ruminating_minutes, "ruminating_minutes"),
        )
        object.__setattr__(self, "clip_ids", tuple(self.clip_ids))


@dataclass(frozen=True)
class ManagementAlert:
    """Alerta determinístico gerado para um lote."""

    lot_id: str
    rule_id: AlertRuleId
    severity: AlertSeverity
    title: str
    message: str
    recommendation: str
    evidence: dict[str, Any]


def _serialize_reading(reading: BunkReading) -> dict[str, Any]:
    return {
        "feeding_time": reading.feeding_time,
        "score": reading.score,
        "action": str(reading.action),
        "name_id": reading.name_id,
    }


def _format_number(value: float) -> str:
    return f"{value:.1f}".replace(".", ",")


def _format_trigger_summary(readings: Sequence[BunkReading]) -> str:
    times = [r.feeding_time for r in readings]
    if len(times) == 1:
        return f"no trato das {times[0]}"
    return f"nos tratos das {', '.join(times[:-1])} e {times[-1]}"


def _max_consecutive_critical(readings: Sequence[BunkReading], critical_score: float) -> int:
    best = 0
    current = 0
    for reading in readings:
        if reading.score >= critical_score:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def evaluate_lot_alerts(
    lot_id: str,
    bunk_readings: Sequence[BunkReading],
    hourly_activities: Sequence[HourlyActivity],
    thresholds: AlertThresholds = DEFAULT_THRESHOLDS,
) -> list[ManagementAlert]:
    """Avalia deterministicamente as 3 regras de alerta para um lote."""
    _validate_non_blank_str(lot_id, "lot_id")

    if isinstance(bunk_readings, (str, bytes)) or not isinstance(bunk_readings, Sequence):
        raise ValueError("bunk_readings deve ser uma sequência não vazia de BunkReading.")
    if len(bunk_readings) == 0:
        raise ValueError("bunk_readings não pode estar vazio.")
    for reading in bunk_readings:
        if not isinstance(reading, BunkReading):
            raise ValueError(f"Elemento inválido em bunk_readings: {reading!r}.")
        score_to_action(reading.score)

    if isinstance(hourly_activities, (str, bytes)) or not isinstance(hourly_activities, Sequence):
        raise ValueError("hourly_activities deve ser uma sequência não vazia de HourlyActivity.")
    if len(hourly_activities) == 0:
        raise ValueError("hourly_activities não pode estar vazio.")
    for activity in hourly_activities:
        if not isinstance(activity, HourlyActivity):
            raise ValueError(f"Elemento inválido em hourly_activities: {activity!r}.")

    if not isinstance(thresholds, AlertThresholds):
        raise ValueError(f"thresholds inválido: {thresholds!r}.")

    avg_feeding_minutes = sum(h.feeding_minutes for h in hourly_activities) / len(hourly_activities)
    alerts: list[ManagementAlert] = []

    # Regra 1: Sobra alta associada a baixa atividade alimentar (severidade ALTA)
    high_leftover_readings = [r for r in bunk_readings if r.score >= thresholds.high_leftover_score]
    if high_leftover_readings and avg_feeding_minutes < thresholds.low_feeding_min_per_hour:
        trigger_summary = _format_trigger_summary(high_leftover_readings)
        alerts.append(
            ManagementAlert(
                lot_id=lot_id,
                rule_id=AlertRuleId.HIGH_LEFTOVER_LOW_FEEDING,
                severity=AlertSeverity.ALTA,
                title="Sobra alta com baixa atividade alimentar",
                message=(
                    f"Sobra alta {trigger_summary}, com atividade alimentar média de "
                    f"{_format_number(avg_feeding_minutes)} min/h (esperado acima de "
                    f"{_format_number(thresholds.low_feeding_min_per_hour)} min/h)."
                ),
                recommendation=(
                    "Investigar possíveis causas de recusa alimentar (sanidade, qualidade da "
                    "dieta ou conforto térmico) e reduzir a oferta de ração no próximo trato."
                ),
                evidence={
                    "lot_id": lot_id,
                    "trigger_feedings": [_serialize_reading(r) for r in high_leftover_readings],
                    "avg_feeding_minutes": round(avg_feeding_minutes, 4),
                    "threshold": thresholds.low_feeding_min_per_hour,
                    "score_threshold": thresholds.high_leftover_score,
                },
            )
        )

    # Regra 2: Cocho limpo com alta atividade alimentar (severidade MEDIA)
    clean_bunk_readings = [r for r in bunk_readings if r.score <= thresholds.clean_bunk_score]
    if clean_bunk_readings and avg_feeding_minutes >= thresholds.high_feeding_min_per_hour:
        trigger_summary = _format_trigger_summary(clean_bunk_readings)
        alerts.append(
            ManagementAlert(
                lot_id=lot_id,
                rule_id=AlertRuleId.CLEAN_BUNK_HIGH_FEEDING,
                severity=AlertSeverity.MEDIA,
                title="Cocho limpo com alta atividade alimentar",
                message=(
                    f"Cocho limpo {trigger_summary}, com atividade alimentar média de "
                    f"{_format_number(avg_feeding_minutes)} min/h (acima de "
                    f"{_format_number(thresholds.high_feeding_min_per_hour)} min/h). "
                    "Pode estar faltando ração."
                ),
                recommendation=(
                    "Avaliar aumento gradual da oferta de ração conforme protocolo de leitura "
                    "de cocho e acompanhar consumo nos próximos tratos."
                ),
                evidence={
                    "lot_id": lot_id,
                    "trigger_feedings": [_serialize_reading(r) for r in clean_bunk_readings],
                    "avg_feeding_minutes": round(avg_feeding_minutes, 4),
                    "threshold": thresholds.high_feeding_min_per_hour,
                    "score_threshold": thresholds.clean_bunk_score,
                },
            )
        )

    # Regra 3: Sobra crítica persistente ou majoritária (severidade MEDIA)
    critical_readings = [r for r in bunk_readings if r.score >= thresholds.critical_leftover_score]
    max_consecutive = _max_consecutive_critical(bunk_readings, thresholds.critical_leftover_score)
    has_consecutive = max_consecutive >= thresholds.min_consecutive_critical_feedings
    has_majority = len(critical_readings) * 2 > len(bunk_readings)

    if has_consecutive or has_majority:
        critical_summary = _format_trigger_summary(critical_readings)
        alerts.append(
            ManagementAlert(
                lot_id=lot_id,
                rule_id=AlertRuleId.CRITICAL_RECURRENT_LEFTOVER,
                severity=AlertSeverity.MEDIA,
                title="Sobra crítica recorrente no cocho",
                message=(
                    f"Sobra crítica (escore {_format_number(thresholds.critical_leftover_score)} "
                    f"ou mais) {critical_summary}: {len(critical_readings)} de "
                    f"{len(bunk_readings)} tratos do dia, {max_consecutive} "
                    f"{'seguido' if max_consecutive == 1 else 'seguidos'}."
                ),
                recommendation=(
                    "Revisar a formulação e a mistura da dieta e o manejo de fornecimento, e "
                    "reduzir o volume do trato para evitar desperdício e acidose."
                ),
                evidence={
                    "lot_id": lot_id,
                    "critical_feedings": [_serialize_reading(r) for r in critical_readings],
                    "max_consecutive_critical": max_consecutive,
                    "min_consecutive_required": thresholds.min_consecutive_critical_feedings,
                    "total_feedings": len(bunk_readings),
                    "critical_count": len(critical_readings),
                    "triggered_by_consecutive": has_consecutive,
                    "triggered_by_majority": has_majority,
                    "score_threshold": thresholds.critical_leftover_score,
                },
            )
        )

    alerts.sort(key=lambda alert: (_SEVERITY_ORDER[alert.severity], _RULE_ORDER[alert.rule_id]))
    return alerts
