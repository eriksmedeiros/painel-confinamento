"""Agregação temporal sem dupla contagem e montagem de dia simulado test-only (RF08/RNF02)."""

from __future__ import annotations

import math
import os
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.alerts import (
    DEFAULT_THRESHOLDS,
    AlertSeverity,
    AlertThresholds,
    BunkReading,
    HourlyActivity,
    ManagementAlert,
    evaluate_lot_alerts,
)
from models.bunk_action import ACTION_ORDER, ManagementAction, score_to_action

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent
SCHEMA_VERSION: str = "1.0"
DEFAULT_SPLITS_DIR: Path = _REPO_ROOT / "data" / "splits"
DEFAULT_BUNDLE_DIR: Path = _REPO_ROOT / "outputs" / "panel_test_bundle"
DEFAULT_MODULE_A_FILENAME: str = "test_predictions_module_a.csv"
DEFAULT_MODULE_B_FILENAME: str = "test_predictions_module_b.parquet"
ENV_MODULE_A_TEST_CSV: str = "PAINEL_MODULE_A_TEST_CSV"
ENV_MODULE_B_TEST_PARQUET: str = "PAINEL_MODULE_B_TEST_PARQUET"

CANONICAL_BEHAVIORS: tuple[str, ...] = (
    "drinking",
    "grazing",
    "grooming",
    "other",
    "resting-lying",
    "resting-standing",
    "ruminating-lying",
    "ruminating-standing",
    "running",
    "walking",
)
DEFAULT_FRAME_STEP: int = 6
DEFAULT_SEED: int = 42

FEEDING_TIMES: tuple[str, ...] = ("07:00", "13:00", "18:00")
SIMULATED_HOURS: tuple[str, ...] = (
    "07:00",
    "08:00",
    "09:00",
    "10:00",
    "11:00",
    "12:00",
    "13:00",
    "14:00",
)

FBSI_COLUMNS: tuple[str, ...] = ("name_id", "image_path", "score", "farm", "adjustment", "split")
CVB_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "beh_code",
    "dominant_behavior",
    "num_frames",
    "recording_prefix",
    "split",
)
_FBSI_DTYPES: dict[str, Any] = {
    "name_id": str,
    "image_path": str,
    "score": float,
    "farm": int,
    "adjustment": str,
    "split": str,
}
_CVB_DTYPES: dict[str, Any] = {
    "clip_id": str,
    "beh_code": str,
    "dominant_behavior": str,
    "num_frames": int,
    "recording_prefix": str,
    "split": str,
}

MODULE_A_REQUIRED_COLUMNS: tuple[str, ...] = (
    "name_id",
    "farm",
    "true_score",
    "pred_score",
    "confidence",
    "prob_0.0",
    "prob_0.5",
    "prob_1.0",
    "prob_2.0",
    "prob_3.0",
    "prob_4.0",
)
MODULE_B_BASE_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "track_id",
    "window_idx",
    "start_frame_idx",
    "end_frame_idx",
    "valid_frames",
    "true_behavior",
    "pred_behavior",
    "confidence",
)
MODULE_B_PROB_COLUMNS: tuple[str, ...] = tuple(
    f"prob_{behavior}" for behavior in CANONICAL_BEHAVIORS
)
MODULE_B_REQUIRED_COLUMNS: tuple[str, ...] = MODULE_B_BASE_COLUMNS + MODULE_B_PROB_COLUMNS

DataOrigin = Literal["frozen_test_predictions", "demo_test_metadata"]


@dataclass(frozen=True)
class ClipBehaviorSummary:
    """Resumo comportamental agregado por clipe em min/h sem dupla contagem."""

    clip_id: str
    unique_slots: int
    feeding_minutes: float
    drinking_minutes: float
    ruminating_minutes: float
    behavior_fractions: Mapping[str, float]


@dataclass(frozen=True)
class _BunkCandidate:
    """Registro interno normalizado de leitura de cocho para montagem dos lotes."""

    name_id: str
    score: float
    farm: int
    confidence: float | None


@dataclass(frozen=True)
class _LotBlueprint:
    """Perfil determinístico de um lote do dia simulado."""

    lot_id: str
    profile_label: str
    target_scores: tuple[float, float, float]
    hour_regimes: tuple[Literal["high", "low"], ...]

    @property
    def lot_name(self) -> str:
        return f"{self.lot_id} — {self.profile_label}"


_LOT_BLUEPRINTS: tuple[_LotBlueprint, ...] = (
    _LotBlueprint(
        lot_id="Lote 01",
        profile_label="Equilíbrio esperado",
        target_scores=(1.0, 1.0, 1.0),
        hour_regimes=("high", "low", "low", "high", "low", "low", "high", "low"),
    ),
    _LotBlueprint(
        lot_id="Lote 02",
        profile_label="Sobra alta e baixa atividade",
        target_scores=(2.0, 3.0, 2.0),
        hour_regimes=("low", "low", "low", "low", "low", "low", "low", "low"),
    ),
    _LotBlueprint(
        lot_id="Lote 03",
        profile_label="Cocho limpo e alta atividade",
        target_scores=(0.0, 0.5, 0.5),
        hour_regimes=("high", "high", "high", "low", "high", "high", "high", "high"),
    ),
    _LotBlueprint(
        lot_id="Lote 04",
        profile_label="Sobra crítica recorrente",
        target_scores=(3.0, 4.0, 3.0),
        hour_regimes=("high", "low", "low", "high", "low", "low", "high", "low"),
    ),
)

_DEMO_BEHAVIOR_PROFILES: dict[str, dict[str, float]] = {
    "grazing": {
        "grazing": 0.72,
        "drinking": 0.05,
        "ruminating-standing": 0.08,
        "walking": 0.08,
        "resting-standing": 0.07,
    },
    "drinking": {
        "grazing": 0.12,
        "drinking": 0.50,
        "resting-standing": 0.20,
        "walking": 0.18,
    },
    "ruminating-lying": {
        "grazing": 0.10,
        "drinking": 0.02,
        "ruminating-lying": 0.68,
        "resting-lying": 0.20,
    },
    "ruminating-standing": {
        "grazing": 0.12,
        "drinking": 0.04,
        "ruminating-standing": 0.62,
        "resting-standing": 0.22,
    },
    "resting-lying": {
        "grazing": 0.10,
        "drinking": 0.02,
        "ruminating-lying": 0.20,
        "resting-lying": 0.68,
    },
    "resting-standing": {
        "grazing": 0.15,
        "drinking": 0.05,
        "ruminating-standing": 0.15,
        "resting-standing": 0.65,
    },
    "walking": {
        "grazing": 0.18,
        "drinking": 0.07,
        "walking": 0.60,
        "resting-standing": 0.15,
    },
    "grooming": {
        "grazing": 0.14,
        "drinking": 0.04,
        "grooming": 0.62,
        "resting-standing": 0.20,
    },
    "running": {
        "grazing": 0.10,
        "drinking": 0.05,
        "running": 0.65,
        "walking": 0.20,
    },
    "other": {
        "grazing": 0.15,
        "drinking": 0.03,
        "ruminating-lying": 0.12,
        "other": 0.70,
    },
}


@dataclass(frozen=True)
class SimulatedLot:
    """Lote simulado contendo leituras de cocho, atividade horária e alertas avaliados."""

    lot_id: str
    lot_name: str
    profile_label: str
    bunk_readings: tuple[BunkReading, ...]
    hourly_activities: tuple[HourlyActivity, ...]
    alerts: tuple[ManagementAlert, ...]

    @property
    def avg_feeding_minutes(self) -> float:
        """Média diária de atividade alimentar (grazing) em min/h."""
        return sum(h.feeding_minutes for h in self.hourly_activities) / len(self.hourly_activities)

    @property
    def avg_drinking_minutes(self) -> float:
        """Média diária de atividade de bebida em min/h."""
        return sum(h.drinking_minutes for h in self.hourly_activities) / len(self.hourly_activities)

    @property
    def avg_ruminating_minutes(self) -> float:
        """Média diária de ruminação (lying + standing) em min/h."""
        return sum(h.ruminating_minutes for h in self.hourly_activities) / len(
            self.hourly_activities
        )

    @property
    def mean_bunk_score(self) -> float:
        """Média aritmética dos escores SDSU registrados no dia."""
        return sum(r.score for r in self.bunk_readings) / len(self.bunk_readings)

    @property
    def predominant_action(self) -> ManagementAction:
        """Ação de manejo predominante do lote com desempate determinístico."""
        counts = Counter(r.action for r in self.bunk_readings)
        order_idx = {action: idx for idx, action in enumerate(ACTION_ORDER)}
        return max(counts.keys(), key=lambda act: (counts[act], -order_idx[act]))

    @property
    def highest_severity(self) -> AlertSeverity | None:
        """Maior severidade entre os alertas ativos do lote (ou None se sem alertas)."""
        if not self.alerts:
            return None
        return self.alerts[0].severity


@dataclass(frozen=True)
class SimulatedDay:
    """Snapshot determinístico de um dia simulado (schema_version='1.0')."""

    schema_version: str
    data_origin: DataOrigin
    seed: int
    thresholds: AlertThresholds
    lots: tuple[SimulatedLot, ...]
    metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# 2.1 Leitor leve de splits test-only e validador estrito (RF08 / RNF02)
# ---------------------------------------------------------------------------


def _load_test_split_csv(
    dataset_name: str,
    splits_dir: Path | str,
    columns: tuple[str, ...],
    dtypes: dict[str, Any],
) -> pd.DataFrame:
    csv_path = Path(splits_dir) / f"{dataset_name}_test.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Arquivo de split test não encontrado: {csv_path}")

    df = pd.read_csv(
        csv_path,
        usecols=list(columns),
        dtype=dtypes,
        keep_default_na=False,
    )
    df = df.loc[:, list(columns)]
    for col, col_dtype in dtypes.items():
        df[col] = df[col].astype(col_dtype)
    return df


def load_fbsi_test_split(splits_dir: Path | str = DEFAULT_SPLITS_DIR) -> pd.DataFrame:
    """Carrega ``fbsi_test.csv`` em modo leve com paridade exata a ``data.splits``."""
    return _load_test_split_csv("fbsi", splits_dir, FBSI_COLUMNS, _FBSI_DTYPES)


def load_cvb_test_split(splits_dir: Path | str = DEFAULT_SPLITS_DIR) -> pd.DataFrame:
    """Carrega ``cvb_test.csv`` em modo leve com paridade exata a ``data.splits``."""
    return _load_test_split_csv("cvb", splits_dir, CVB_COLUMNS, _CVB_DTYPES)


def validate_test_only_ids(
    fbsi_name_ids: Iterable[str],
    cvb_clip_ids: Iterable[str],
    fbsi_test_df: pd.DataFrame,
    cvb_test_df: pd.DataFrame,
) -> None:
    """Valida pertencimento estrito de 100% dos IDs aos splits test-only (RF08/RNF02)."""
    fbsi_list = [str(item) for item in fbsi_name_ids]
    cvb_list = [str(item) for item in cvb_clip_ids]

    if not fbsi_list:
        raise ValueError(
            "Violação de isolamento test-only (RF08/RNF02): "
            "lista de name_id do Módulo A está vazia."
        )
    if not cvb_list:
        raise ValueError(
            "Violação de isolamento test-only (RF08/RNF02): "
            "lista de clip_id do Módulo B está vazia."
        )

    allowed_fbsi = set(fbsi_test_df["name_id"].astype(str).tolist())
    invalid_fbsi = sorted(set(fbsi_list) - allowed_fbsi)
    if invalid_fbsi:
        sample = ", ".join(invalid_fbsi[:5])
        raise ValueError(
            "Violação de isolamento test-only (RF08/RNF02): encontrados "
            f"{len(invalid_fbsi)} name_id(s) fora de fbsi_test.csv (ex.: {sample})."
        )

    allowed_cvb = set(cvb_test_df["clip_id"].astype(str).tolist())
    invalid_cvb = sorted(set(cvb_list) - allowed_cvb)
    if invalid_cvb:
        sample = ", ".join(invalid_cvb[:5])
        raise ValueError(
            "Violação de isolamento test-only (RF08/RNF02): encontrados "
            f"{len(invalid_cvb)} clip_id(s) fora de cvb_test.csv (ex.: {sample})."
        )


# ---------------------------------------------------------------------------
# 2.2 Agregação temporal sem dupla contagem (ADR-0012 / ADR-0013 / ADR-0014)
# ---------------------------------------------------------------------------


def _validate_module_b_df(
    predictions_df: pd.DataFrame,
    *,
    source_label: str = "predictions_df",
) -> None:
    if not isinstance(predictions_df, pd.DataFrame) or predictions_df.empty:
        raise ValueError(f"{source_label} deve ser um DataFrame não vazio conforme ADR-0013.")

    missing_cols = sorted(set(MODULE_B_REQUIRED_COLUMNS) - set(predictions_df.columns))
    if missing_cols:
        raise ValueError(
            f"Colunas obrigatórias ausentes em {source_label} (ADR-0013): "
            + ", ".join(missing_cols)
        )


def aggregate_clip_behavior_minutes(
    predictions_df: pd.DataFrame,
    *,
    frame_step: int = DEFAULT_FRAME_STEP,
) -> dict[str, ClipBehaviorSummary]:
    """Agrega predições por janela do Módulo B em min/h sem dupla contagem de slots."""
    if isinstance(frame_step, bool) or not isinstance(frame_step, int) or frame_step < 1:
        raise ValueError(f"frame_step deve ser inteiro >= 1; recebido {frame_step!r}.")

    _validate_module_b_df(predictions_df, source_label="predictions_df")

    prob_matrix = predictions_df.loc[:, list(MODULE_B_PROB_COLUMNS)].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(prob_matrix)):
        raise ValueError("Probabilidades inválidas (NaN/Inf) encontradas em predictions_df.")

    clip_ids = predictions_df["clip_id"].astype(str).tolist()
    track_ids = predictions_df["track_id"].astype(int).tolist()
    starts = predictions_df["start_frame_idx"].astype(int).tolist()
    ends = predictions_df["end_frame_idx"].astype(int).tolist()

    num_classes = len(CANONICAL_BEHAVIORS)
    slot_prob_sums: dict[tuple[str, int, int], np.ndarray] = {}
    slot_counts: dict[tuple[str, int, int], int] = {}

    for row_idx in range(len(predictions_df)):
        start_idx = starts[row_idx]
        end_idx = ends[row_idx]
        if end_idx < start_idx:
            raise ValueError(
                f"Intervalo de frames inválido na linha {row_idx}: "
                f"end_frame_idx ({end_idx}) < start_frame_idx ({start_idx})."
            )

        slots = list(range(start_idx, end_idx + 1, frame_step))
        if slots[-1] != end_idx:
            slots.append(end_idx)

        clip_id = clip_ids[row_idx]
        track_id = track_ids[row_idx]
        probs = prob_matrix[row_idx]

        for frame_idx in slots:
            key = (clip_id, track_id, frame_idx)
            acc = slot_prob_sums.get(key)
            if acc is None:
                slot_prob_sums[key] = probs.copy()
                slot_counts[key] = 1
            else:
                acc += probs
                slot_counts[key] += 1

    clip_class_counts: dict[str, list[int]] = {}
    for key, prob_sum in slot_prob_sums.items():
        clip_id = key[0]
        mean_probs = prob_sum / slot_counts[key]
        # np.argmax retorna o primeiro índice em caso de empate; CANONICAL_BEHAVIORS é alfabética.
        reconciled_idx = int(np.argmax(mean_probs))
        counts = clip_class_counts.get(clip_id)
        if counts is None:
            counts = [0] * num_classes
            clip_class_counts[clip_id] = counts
        counts[reconciled_idx] += 1

    summaries: dict[str, ClipBehaviorSummary] = {}
    for clip_id in sorted(clip_class_counts.keys()):
        counts = clip_class_counts[clip_id]
        total_slots = sum(counts)
        fractions = {
            behavior: counts[idx] / total_slots for idx, behavior in enumerate(CANONICAL_BEHAVIORS)
        }
        feeding_minutes = float(np.clip(fractions["grazing"] * 60.0, 0.0, 60.0))
        drinking_minutes = float(np.clip(fractions["drinking"] * 60.0, 0.0, 60.0))
        ruminating_minutes = float(
            np.clip(
                (fractions["ruminating-lying"] + fractions["ruminating-standing"]) * 60.0,
                0.0,
                60.0,
            )
        )
        summaries[clip_id] = ClipBehaviorSummary(
            clip_id=clip_id,
            unique_slots=total_slots,
            feeding_minutes=feeding_minutes,
            drinking_minutes=drinking_minutes,
            ruminating_minutes=ruminating_minutes,
            behavior_fractions=fractions,
        )

    return summaries


# ---------------------------------------------------------------------------
# 2.3 Carregador versionado de contrato (schema_version = "1.0", ADR-0015)
# ---------------------------------------------------------------------------


def _validate_module_a_df(df: pd.DataFrame, *, source_label: str = "module_a_df") -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError(f"Predições do Módulo A estão vazias: {source_label}")

    missing_cols = sorted(set(MODULE_A_REQUIRED_COLUMNS) - set(df.columns))
    if missing_cols:
        raise ValueError(
            "Colunas obrigatórias ausentes nas predições do Módulo A (ADR-0007): "
            + ", ".join(missing_cols)
        )

    validated = df.copy()
    validated["name_id"] = validated["name_id"].astype(str)
    validated["farm"] = validated["farm"].astype(int)
    validated["true_score"] = validated["true_score"].astype(float)
    validated["pred_score"] = validated["pred_score"].astype(float)
    validated["confidence"] = validated["confidence"].astype(float)

    for score in validated["true_score"].tolist():
        score_to_action(score)
    for score in validated["pred_score"].tolist():
        score_to_action(score)
    for conf in validated["confidence"].tolist():
        if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
            raise ValueError(f"Confiança inválida nas predições do Módulo A: {conf!r}.")

    return validated


def _load_and_validate_module_a_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Arquivo de predições do Módulo A não encontrado: {csv_path}")

    df = pd.read_csv(csv_path, dtype={"name_id": str}, keep_default_na=False)
    return _validate_module_a_df(df, source_label=str(csv_path))


def _build_demo_clip_summaries(
    cvb_test_df: pd.DataFrame,
    *,
    frame_step: int = DEFAULT_FRAME_STEP,
) -> dict[str, ClipBehaviorSummary]:
    summaries: dict[str, ClipBehaviorSummary] = {}
    for _, row in cvb_test_df.iterrows():
        clip_id = str(row["clip_id"])
        dominant = str(row["dominant_behavior"])
        num_frames = max(1, int(row["num_frames"]))
        unique_slots = max(1, (num_frames + frame_step - 1) // frame_step)

        profile = _DEMO_BEHAVIOR_PROFILES.get(dominant, _DEMO_BEHAVIOR_PROFILES["other"])
        fractions = {
            behavior: float(profile.get(behavior, 0.0)) for behavior in CANONICAL_BEHAVIORS
        }
        feeding_minutes = float(np.clip(fractions["grazing"] * 60.0, 0.0, 60.0))
        drinking_minutes = float(np.clip(fractions["drinking"] * 60.0, 0.0, 60.0))
        ruminating_minutes = float(
            np.clip(
                (fractions["ruminating-lying"] + fractions["ruminating-standing"]) * 60.0,
                0.0,
                60.0,
            )
        )
        summaries[clip_id] = ClipBehaviorSummary(
            clip_id=clip_id,
            unique_slots=unique_slots,
            feeding_minutes=feeding_minutes,
            drinking_minutes=drinking_minutes,
            ruminating_minutes=ruminating_minutes,
            behavior_fractions=fractions,
        )
    return summaries


def _resolve_bundle_paths(
    *,
    module_a_csv: Path | str | None,
    module_b_parquet: Path | str | None,
    bundle_dir: Path | str = DEFAULT_BUNDLE_DIR,
) -> tuple[DataOrigin, Path | None, Path | None]:
    # 1. Argumentos explícitos têm prioridade máxima
    if module_a_csv is not None or module_b_parquet is not None:
        if module_a_csv is None or module_b_parquet is None:
            raise ValueError(
                "Pacote parcial de predições congeladas: forneça ambos module_a_csv e "
                "module_b_parquet."
            )
        return "frozen_test_predictions", Path(module_a_csv), Path(module_b_parquet)

    # 2. Variáveis de ambiente
    env_a = os.environ.get(ENV_MODULE_A_TEST_CSV, "").strip()
    env_b = os.environ.get(ENV_MODULE_B_TEST_PARQUET, "").strip()
    if env_a or env_b:
        if not env_a or not env_b:
            raise ValueError(
                "Pacote parcial via variáveis de ambiente: defina ambas "
                f"{ENV_MODULE_A_TEST_CSV} e {ENV_MODULE_B_TEST_PARQUET}."
            )
        return "frozen_test_predictions", Path(env_a), Path(env_b)

    # 3. Diretório padrão do pacote congelado
    base_dir = Path(bundle_dir)
    default_a = base_dir / DEFAULT_MODULE_A_FILENAME
    default_b = base_dir / DEFAULT_MODULE_B_FILENAME
    has_a = default_a.is_file()
    has_b = default_b.is_file()
    if has_a or has_b:
        if not (has_a and has_b):
            raise ValueError(
                f"Pacote parcial encontrado em {base_dir}: esperado ambos "
                f"{DEFAULT_MODULE_A_FILENAME} e {DEFAULT_MODULE_B_FILENAME}."
            )
        return "frozen_test_predictions", default_a, default_b

    return "demo_test_metadata", None, None


# ---------------------------------------------------------------------------
# 2.4 Montagem determinística dos 4 lotes do dia simulado
# ---------------------------------------------------------------------------


def _select_bunk_candidate(
    candidates: Sequence[_BunkCandidate],
    target_score: float,
    used_name_ids: set[str],
    rng: random.Random,
) -> _BunkCandidate:
    unused = [item for item in candidates if item.name_id not in used_name_ids]
    pool = unused if unused else list(candidates)

    exact = [item for item in pool if item.score == target_score]
    if exact:
        exact_sorted = sorted(exact, key=lambda item: item.name_id)
        chosen = exact_sorted[rng.randrange(len(exact_sorted))]
    else:
        chosen = min(pool, key=lambda item: (abs(item.score - target_score), item.name_id))

    used_name_ids.add(chosen.name_id)
    return chosen


def _select_clip_summary(
    summaries: Sequence[ClipBehaviorSummary],
    regime: Literal["high", "low"],
    thresholds: AlertThresholds,
    used_clip_ids: set[str],
    rng: random.Random,
) -> ClipBehaviorSummary:
    unused = [item for item in summaries if item.clip_id not in used_clip_ids]
    pool = unused if unused else list(summaries)

    if regime == "high":
        matching = [
            item for item in pool if item.feeding_minutes >= thresholds.high_feeding_min_per_hour
        ]
        if matching:
            ordered = sorted(matching, key=lambda item: item.clip_id)
            chosen = ordered[rng.randrange(len(ordered))]
        else:
            chosen = min(pool, key=lambda item: (-item.feeding_minutes, item.clip_id))
    else:
        matching = [
            item for item in pool if item.feeding_minutes < thresholds.low_feeding_min_per_hour
        ]
        if matching:
            ordered = sorted(matching, key=lambda item: item.clip_id)
            chosen = ordered[rng.randrange(len(ordered))]
        else:
            chosen = min(pool, key=lambda item: (item.feeding_minutes, item.clip_id))

    used_clip_ids.add(chosen.clip_id)
    return chosen


def build_simulated_day(
    *,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    module_a_df: pd.DataFrame | None = None,
    module_b_df: pd.DataFrame | None = None,
    seed: int = DEFAULT_SEED,
    thresholds: AlertThresholds = DEFAULT_THRESHOLDS,
    frame_step: int = DEFAULT_FRAME_STEP,
    source_metadata: Mapping[str, Any] | None = None,
) -> SimulatedDay:
    """Constrói deterministicamente o dia simulado com 4 lotes contrastantes (test-only)."""
    fbsi_test_df = load_fbsi_test_split(splits_dir=splits_dir)
    cvb_test_df = load_cvb_test_split(splits_dir=splits_dir)

    if (module_a_df is None) != (module_b_df is None):
        raise ValueError(
            "Pacote parcial: forneça ambos module_a_df e module_b_df ou omita ambos para "
            "demo_test_metadata."
        )

    if module_a_df is not None and module_b_df is not None:
        data_origin: DataOrigin = "frozen_test_predictions"
        validated_a = _validate_module_a_df(module_a_df)
        _validate_module_b_df(module_b_df, source_label="module_b_df")
        validate_test_only_ids(
            validated_a["name_id"].tolist(),
            module_b_df["clip_id"].astype(str).tolist(),
            fbsi_test_df,
            cvb_test_df,
        )
        bunk_candidates = [
            _BunkCandidate(
                name_id=str(row["name_id"]),
                score=float(row["pred_score"]),
                farm=int(row["farm"]),
                confidence=float(row["confidence"]),
            )
            for _, row in validated_a.sort_values("name_id", kind="mergesort").iterrows()
        ]
        clip_summaries_map = aggregate_clip_behavior_minutes(module_b_df, frame_step=frame_step)
    else:
        data_origin = "demo_test_metadata"
        validate_test_only_ids(
            fbsi_test_df["name_id"].astype(str).tolist(),
            cvb_test_df["clip_id"].astype(str).tolist(),
            fbsi_test_df,
            cvb_test_df,
        )
        bunk_candidates = [
            _BunkCandidate(
                name_id=str(row["name_id"]),
                score=float(row["score"]),
                farm=int(row["farm"]),
                confidence=None,
            )
            for _, row in fbsi_test_df.sort_values("name_id", kind="mergesort").iterrows()
        ]
        clip_summaries_map = _build_demo_clip_summaries(cvb_test_df, frame_step=frame_step)

    clip_summaries = [clip_summaries_map[cid] for cid in sorted(clip_summaries_map.keys())]
    rng = random.Random(seed)
    used_name_ids: set[str] = set()
    used_clip_ids: set[str] = set()
    lots: list[SimulatedLot] = []

    for blueprint in _LOT_BLUEPRINTS:
        readings: list[BunkReading] = []
        for feeding_time, target_score in zip(FEEDING_TIMES, blueprint.target_scores, strict=True):
            candidate = _select_bunk_candidate(bunk_candidates, target_score, used_name_ids, rng)
            readings.append(
                BunkReading(
                    feeding_time=feeding_time,
                    score=candidate.score,
                    name_id=candidate.name_id,
                    farm=candidate.farm,
                    confidence=candidate.confidence,
                )
            )

        hourly_activities: list[HourlyActivity] = []
        for hour_label, regime in zip(SIMULATED_HOURS, blueprint.hour_regimes, strict=True):
            clip_summary = _select_clip_summary(
                clip_summaries, regime, thresholds, used_clip_ids, rng
            )
            hourly_activities.append(
                HourlyActivity(
                    hour_label=hour_label,
                    feeding_minutes=clip_summary.feeding_minutes,
                    drinking_minutes=clip_summary.drinking_minutes,
                    ruminating_minutes=clip_summary.ruminating_minutes,
                    clip_ids=(clip_summary.clip_id,),
                )
            )

        alerts = tuple(
            evaluate_lot_alerts(
                lot_id=blueprint.lot_id,
                bunk_readings=readings,
                hourly_activities=hourly_activities,
                thresholds=thresholds,
            )
        )
        lots.append(
            SimulatedLot(
                lot_id=blueprint.lot_id,
                lot_name=blueprint.lot_name,
                profile_label=blueprint.profile_label,
                bunk_readings=tuple(readings),
                hourly_activities=tuple(hourly_activities),
                alerts=alerts,
            )
        )

    metadata: dict[str, Any] = {
        "splits_dir": str(Path(splits_dir)),
        "fbsi_test_pool_size": len(bunk_candidates),
        "cvb_test_pool_size": len(clip_summaries),
        "unique_name_ids_used": len(used_name_ids),
        "unique_clip_ids_used": len(used_clip_ids),
        "frame_step": frame_step,
    }
    if source_metadata:
        metadata.update(source_metadata)

    return SimulatedDay(
        schema_version=SCHEMA_VERSION,
        data_origin=data_origin,
        seed=seed,
        thresholds=thresholds,
        lots=tuple(lots),
        metadata=metadata,
    )


def load_simulated_day(
    *,
    module_a_csv: Path | str | None = None,
    module_b_parquet: Path | str | None = None,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    bundle_dir: Path | str = DEFAULT_BUNDLE_DIR,
    seed: int = DEFAULT_SEED,
    thresholds: AlertThresholds = DEFAULT_THRESHOLDS,
    frame_step: int = DEFAULT_FRAME_STEP,
) -> SimulatedDay:
    """Resolve a origem dos dados (congelado ou demo test-only) e monta o dia simulado."""
    origin, resolved_a, resolved_b = _resolve_bundle_paths(
        module_a_csv=module_a_csv,
        module_b_parquet=module_b_parquet,
        bundle_dir=bundle_dir,
    )

    if origin == "frozen_test_predictions":
        assert resolved_a is not None and resolved_b is not None
        if not resolved_b.is_file():
            raise FileNotFoundError(
                f"Arquivo de predições do Módulo B não encontrado: {resolved_b}"
            )
        module_a_df = _load_and_validate_module_a_csv(resolved_a)
        module_b_df = pd.read_parquet(resolved_b)
        return build_simulated_day(
            splits_dir=splits_dir,
            module_a_df=module_a_df,
            module_b_df=module_b_df,
            seed=seed,
            thresholds=thresholds,
            frame_step=frame_step,
            source_metadata={
                "module_a_csv": str(resolved_a),
                "module_b_parquet": str(resolved_b),
            },
        )

    return build_simulated_day(
        splits_dir=splits_dir,
        seed=seed,
        thresholds=thresholds,
        frame_step=frame_step,
    )
