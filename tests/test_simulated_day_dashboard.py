"""Testes unitários de agregação temporal e dia simulado test-only (app/simulated_day.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from app.alerts import DEFAULT_THRESHOLDS, AlertRuleId, AlertSeverity, AlertThresholds
from app.simulated_day import (
    CANONICAL_BEHAVIORS,
    DEFAULT_FRAME_STEP,
    DEFAULT_SEED,
    ENV_MODULE_A_TEST_CSV,
    ENV_MODULE_B_TEST_PARQUET,
    SCHEMA_VERSION,
    ClipBehaviorSummary,
    SimulatedDay,
    SimulatedLot,
    aggregate_clip_behavior_minutes,
    build_simulated_day,
    load_cvb_test_split,
    load_fbsi_test_split,
    load_simulated_day,
    validate_test_only_ids,
)
from models.bunk_action import ManagementAction

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = REPO_ROOT / "data" / "splits"


def _make_prob_row(
    *,
    clip_id: str,
    track_id: int,
    window_idx: int,
    start_frame_idx: int,
    end_frame_idx: int,
    probs: dict[str, float],
    true_behavior: str = "grazing",
    valid_frames: int = 25,
) -> dict[str, object]:
    """Constrói uma linha válida conforme ADR-0013 para testes de agregação."""
    full_probs = {behavior: float(probs.get(behavior, 0.0)) for behavior in CANONICAL_BEHAVIORS}
    pred_behavior = max(CANONICAL_BEHAVIORS, key=lambda b: full_probs[b])
    confidence = full_probs[pred_behavior]
    row: dict[str, object] = {
        "clip_id": clip_id,
        "track_id": track_id,
        "window_idx": window_idx,
        "start_frame_idx": start_frame_idx,
        "end_frame_idx": end_frame_idx,
        "valid_frames": valid_frames,
        "true_behavior": true_behavior,
        "pred_behavior": pred_behavior,
        "confidence": confidence,
    }
    for behavior in CANONICAL_BEHAVIORS:
        row[f"prob_{behavior}"] = full_probs[behavior]
    return row


def _create_synthetic_frozen_bundle(
    tmp_path: Path,
    *,
    fbsi_test_df: pd.DataFrame,
    cvb_test_df: pd.DataFrame,
) -> tuple[Path, Path]:
    """Cria um par válido (ADR-0007 CSV + ADR-0013 Parquet) estritamente do split test."""
    # Seleciona amostras reais de todos os escores do fbsi_test.csv
    module_a_rows: list[dict[str, object]] = []
    for _, row in fbsi_test_df.iterrows():
        score = float(row["score"])
        prob_cols = {
            f"prob_{s:.1f}": (0.90 if s == score else 0.02) for s in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
        }
        module_a_rows.append(
            {
                "name_id": str(row["name_id"]),
                "farm": int(row["farm"]),
                "true_score": score,
                "pred_score": score,
                "confidence": 0.90,
                **prob_cols,
            }
        )
    module_a_csv = tmp_path / "test_predictions_module_a.csv"
    pd.DataFrame(module_a_rows).to_csv(module_a_csv, index=False)

    # Seleciona clipes reais do cvb_test.csv com janelas sobrepostas (5 fps, step=6)
    module_b_rows: list[dict[str, object]] = []
    for idx, row in cvb_test_df.iterrows():
        clip_id = str(row["clip_id"])
        dominant = str(row["dominant_behavior"])
        if dominant == "grazing":
            probs = {"grazing": 0.85, "drinking": 0.05, "ruminating-standing": 0.10}
        elif dominant in ("ruminating-lying", "ruminating-standing"):
            probs = {dominant: 0.80, "grazing": 0.10, "drinking": 0.10}
        else:
            probs = {"resting-lying": 0.75, "grazing": 0.10, "ruminating-lying": 0.15}
        track_id = -1 if idx % 5 == 0 else 1
        module_b_rows.append(
            _make_prob_row(
                clip_id=clip_id,
                track_id=track_id,
                window_idx=0,
                start_frame_idx=0,
                end_frame_idx=144,
                probs=probs,
                true_behavior=dominant if dominant in CANONICAL_BEHAVIORS else "other",
            )
        )
        module_b_rows.append(
            _make_prob_row(
                clip_id=clip_id,
                track_id=track_id,
                window_idx=1,
                start_frame_idx=60,
                end_frame_idx=204,
                probs=probs,
                true_behavior=dominant if dominant in CANONICAL_BEHAVIORS else "other",
            )
        )

    module_b_parquet = tmp_path / "test_predictions_module_b.parquet"
    pd.DataFrame(module_b_rows).to_parquet(module_b_parquet, index=False)
    return module_a_csv, module_b_parquet


# ---------------------------------------------------------------------------
# 1. Isolamento de imports e paridade de leitura dos splits test-only
# ---------------------------------------------------------------------------


def test_import_isolation_no_heavy_dependencies() -> None:
    """Importar app.simulated_day em subprocesso limpo não carrega torch/timm/ultralytics/gradio."""
    code = (
        "import json, sys; "
        "import app.simulated_day; "
        "heavy = ('torch', 'timm', 'ultralytics', 'gradio', 'data.splits', 'train.seed'); "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    loaded = json.loads(proc.stdout.strip())
    assert loaded == [], f"Dependências pesadas carregadas indevidamente: {loaded}"


def test_lightweight_test_split_readers_match_data_splits_parity() -> None:
    """Leitores leves de app/simulated_day têm paridade exata com data.splits."""
    from data.splits import load_cvb_split, load_fbsi_split

    expected_fbsi = load_fbsi_split("test", splits_dir=SPLITS_DIR)
    actual_fbsi = load_fbsi_test_split(splits_dir=SPLITS_DIR)
    assert len(actual_fbsi) == 227
    pd.testing.assert_frame_equal(actual_fbsi, expected_fbsi)

    expected_cvb = load_cvb_split("test", splits_dir=SPLITS_DIR)
    actual_cvb = load_cvb_test_split(splits_dir=SPLITS_DIR)
    assert len(actual_cvb) == 76
    pd.testing.assert_frame_equal(actual_cvb, expected_cvb)


# ---------------------------------------------------------------------------
# 2. Agregação temporal sem dupla contagem (ADR-0012 / ADR-0013 / ADR-0014)
# ---------------------------------------------------------------------------


def test_aggregate_overlapping_windows_deduplicates_slots_and_breaks_ties() -> None:
    """Janelas sobrepostas (step=6) conciliam slots sem dupla contagem e desempate alfabético."""
    # Janela 0: [0..144] -> 25 slots (0, 6, ..., 144)
    # Janela 1: [60..204] -> 25 slots (60, 66, ..., 204)
    # Sobreposição: [60..144] -> 15 slots; total de slots únicos = 35 (0, 6, ..., 204)
    # Em [0..54] (10 slots): apenas janela 0 -> grazing (0.8)
    # Em [60..144] (15 slots): média de janela 0 (grazing=0.8, drinking=0.2) e janela 1
    #   (grazing=0.2, drinking=0.8) -> empate exato 0.5 vs 0.5 -> desempate alfabético -> drinking!
    # Em [150..204] (10 slots): apenas janela 1 -> drinking (0.8)
    df = pd.DataFrame(
        [
            _make_prob_row(
                clip_id="clip_overlap",
                track_id=1,
                window_idx=0,
                start_frame_idx=0,
                end_frame_idx=144,
                probs={"grazing": 0.8, "drinking": 0.2},
            ),
            _make_prob_row(
                clip_id="clip_overlap",
                track_id=1,
                window_idx=1,
                start_frame_idx=60,
                end_frame_idx=204,
                probs={"grazing": 0.2, "drinking": 0.8},
            ),
        ]
    )

    summaries = aggregate_clip_behavior_minutes(df, frame_step=DEFAULT_FRAME_STEP)
    assert list(summaries.keys()) == ["clip_overlap"]
    summary = summaries["clip_overlap"]
    assert isinstance(summary, ClipBehaviorSummary)
    assert summary.unique_slots == 35
    assert sum(summary.behavior_fractions.values()) == pytest.approx(1.0)
    assert summary.behavior_fractions["grazing"] == pytest.approx(10 / 35)
    assert summary.behavior_fractions["drinking"] == pytest.approx(25 / 35)
    assert summary.feeding_minutes == pytest.approx((10 / 35) * 60.0)
    assert summary.drinking_minutes == pytest.approx((25 / 35) * 60.0)
    assert summary.ruminating_minutes == pytest.approx(0.0)


def test_aggregate_feeding_strictly_grazing_and_auxiliary_minutes() -> None:
    """Atividade alimentar usa só grazing; drinking e ruminating (lying+standing) são auxiliares."""
    # 20 slots únicos (0..114, step=6) distribuídos em 5 janelas disjuntas:
    # 8 grazing (40%), 2 drinking (10%), 3 ruminating-lying + 2 ruminating-standing (25%),
    # 5 resting-lying (25%)
    df = pd.DataFrame(
        [
            _make_prob_row(
                clip_id="clip_mix",
                track_id=-1,  # frame_fallback compatível
                window_idx=0,
                start_frame_idx=0,
                end_frame_idx=42,  # 8 slots: 0,6,12,18,24,30,36,42
                probs={"grazing": 1.0},
            ),
            _make_prob_row(
                clip_id="clip_mix",
                track_id=-1,
                window_idx=1,
                start_frame_idx=48,
                end_frame_idx=54,  # 2 slots: 48, 54
                probs={"drinking": 1.0},
            ),
            _make_prob_row(
                clip_id="clip_mix",
                track_id=-1,
                window_idx=2,
                start_frame_idx=60,
                end_frame_idx=72,  # 3 slots: 60, 66, 72
                probs={"ruminating-lying": 1.0},
            ),
            _make_prob_row(
                clip_id="clip_mix",
                track_id=-1,
                window_idx=3,
                start_frame_idx=78,
                end_frame_idx=84,  # 2 slots: 78, 84
                probs={"ruminating-standing": 1.0},
            ),
            _make_prob_row(
                clip_id="clip_mix",
                track_id=-1,
                window_idx=4,
                start_frame_idx=90,
                end_frame_idx=114,  # 5 slots: 90, 96, 102, 108, 114
                probs={"resting-lying": 1.0},
            ),
        ]
    )

    summary = aggregate_clip_behavior_minutes(df, frame_step=6)["clip_mix"]
    assert summary.unique_slots == 20
    assert sum(summary.behavior_fractions.values()) == pytest.approx(1.0)
    assert summary.feeding_minutes == pytest.approx(24.0)  # 40% * 60
    assert summary.drinking_minutes == pytest.approx(6.0)  # 10% * 60
    assert summary.ruminating_minutes == pytest.approx(15.0)  # 25% * 60
    assert 0.0 <= summary.feeding_minutes <= 60.0
    assert 0.0 <= summary.drinking_minutes <= 60.0
    assert 0.0 <= summary.ruminating_minutes <= 60.0


def test_aggregate_includes_non_aligned_end_frame_idx() -> None:
    """Se (end_frame_idx - start_frame_idx) % frame_step != 0, end_frame_idx é incluído."""
    df = pd.DataFrame(
        [
            _make_prob_row(
                clip_id="clip_tail",
                track_id=2,
                window_idx=0,
                start_frame_idx=0,
                end_frame_idx=15,  # slots: 0, 6, 12, 15 -> 4 slots
                probs={"grazing": 1.0},
            )
        ]
    )
    summary = aggregate_clip_behavior_minutes(df, frame_step=6)["clip_tail"]
    assert summary.unique_slots == 4
    assert summary.feeding_minutes == pytest.approx(60.0)


# ---------------------------------------------------------------------------
# 3. Isolamento estrito test-only (RF08 / RNF02) e validação de contrato
# ---------------------------------------------------------------------------


def test_validate_test_only_ids_rejects_train_val_and_unknown_ids() -> None:
    """IDs de train, val ou desconhecidos devem disparar ValueError citando test-only."""
    fbsi_test = load_fbsi_test_split(SPLITS_DIR)
    cvb_test = load_cvb_test_split(SPLITS_DIR)
    fbsi_train_id = pd.read_csv(SPLITS_DIR / "fbsi_train.csv", dtype=str)["name_id"].iloc[0]
    fbsi_val_id = pd.read_csv(SPLITS_DIR / "fbsi_val.csv", dtype=str)["name_id"].iloc[0]
    cvb_train_id = pd.read_csv(SPLITS_DIR / "cvb_train.csv", dtype=str)["clip_id"].iloc[0]
    cvb_val_id = pd.read_csv(SPLITS_DIR / "cvb_val.csv", dtype=str)["clip_id"].iloc[0]

    valid_fbsi_id = str(fbsi_test["name_id"].iloc[0])
    valid_cvb_id = str(cvb_test["clip_id"].iloc[0])

    # Válido não levanta erro
    validate_test_only_ids([valid_fbsi_id], [valid_cvb_id], fbsi_test, cvb_test)

    for bad_fbsi in (fbsi_train_id, fbsi_val_id, "unknown_name_id_999"):
        with pytest.raises(ValueError, match="test-only"):
            validate_test_only_ids([valid_fbsi_id, bad_fbsi], [valid_cvb_id], fbsi_test, cvb_test)

    for bad_cvb in (cvb_train_id, cvb_val_id, "unknown_clip_id_999"):
        with pytest.raises(ValueError, match="test-only"):
            validate_test_only_ids([valid_fbsi_id], [valid_cvb_id, bad_cvb], fbsi_test, cvb_test)

    with pytest.raises(ValueError, match="test-only"):
        validate_test_only_ids([], [valid_cvb_id], fbsi_test, cvb_test)


def test_frozen_loader_rejects_train_val_leakage_and_partial_bundle(tmp_path: Path) -> None:
    """Carregador congelado rejeita vazamento de train/val e pacote parcial (CSV ou Parquet)."""
    fbsi_test = load_fbsi_test_split(SPLITS_DIR)
    cvb_test = load_cvb_test_split(SPLITS_DIR)
    module_a_csv, module_b_parquet = _create_synthetic_frozen_bundle(
        tmp_path, fbsi_test_df=fbsi_test, cvb_test_df=cvb_test
    )

    # Pacote parcial: apenas CSV ou apenas Parquet -> ValueError
    with pytest.raises(ValueError, match="parcial"):
        load_simulated_day(module_a_csv=module_a_csv, splits_dir=SPLITS_DIR)
    with pytest.raises(ValueError, match="parcial"):
        load_simulated_day(module_b_parquet=module_b_parquet, splits_dir=SPLITS_DIR)

    # Vazamento no Módulo A (name_id de fbsi_train.csv)
    fbsi_train_id = pd.read_csv(SPLITS_DIR / "fbsi_train.csv", dtype=str)["name_id"].iloc[0]
    leaked_a_df = pd.read_csv(module_a_csv, dtype={"name_id": str})
    leaked_a_df.loc[0, "name_id"] = fbsi_train_id
    leaked_a_csv = tmp_path / "leaked_a.csv"
    leaked_a_df.to_csv(leaked_a_csv, index=False)

    with pytest.raises(ValueError, match="test-only"):
        load_simulated_day(
            module_a_csv=leaked_a_csv,
            module_b_parquet=module_b_parquet,
            splits_dir=SPLITS_DIR,
        )

    # Vazamento no Módulo B (clip_id de cvb_val.csv)
    cvb_val_id = pd.read_csv(SPLITS_DIR / "cvb_val.csv", dtype=str)["clip_id"].iloc[0]
    leaked_b_df = pd.read_parquet(module_b_parquet)
    leaked_b_df.loc[0, "clip_id"] = cvb_val_id
    leaked_b_parquet = tmp_path / "leaked_b.parquet"
    leaked_b_df.to_parquet(leaked_b_parquet, index=False)

    with pytest.raises(ValueError, match="test-only"):
        load_simulated_day(
            module_a_csv=module_a_csv,
            module_b_parquet=leaked_b_parquet,
            splits_dir=SPLITS_DIR,
        )


def test_build_simulated_day_validates_module_b_schema_and_emptiness() -> None:
    """build_simulated_day valida DataFrame não vazio e esquema ADR-0013 antes dos IDs."""
    fbsi_test = load_fbsi_test_split(SPLITS_DIR)
    cvb_test = load_cvb_test_split(SPLITS_DIR)
    sample_row = fbsi_test.iloc[0]
    score = float(sample_row["score"])
    valid_a_df = pd.DataFrame(
        [
            {
                "name_id": str(sample_row["name_id"]),
                "farm": int(sample_row["farm"]),
                "true_score": score,
                "pred_score": score,
                "confidence": 0.90,
                **{
                    f"prob_{s:.1f}": (0.90 if s == score else 0.02)
                    for s in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
                },
            }
        ]
    )
    valid_b_row = _make_prob_row(
        clip_id=str(cvb_test.iloc[0]["clip_id"]),
        track_id=1,
        window_idx=0,
        start_frame_idx=0,
        end_frame_idx=24,
        probs={"grazing": 1.0},
    )
    missing_clip_df = pd.DataFrame([valid_b_row]).drop(columns=["clip_id"])

    with pytest.raises(ValueError, match="ADR-0013"):
        build_simulated_day(
            splits_dir=SPLITS_DIR,
            module_a_df=valid_a_df,
            module_b_df=missing_clip_df,
        )

    with pytest.raises(ValueError, match="ADR-0013"):
        build_simulated_day(
            splits_dir=SPLITS_DIR,
            module_a_df=valid_a_df,
            module_b_df=pd.DataFrame(),
        )

    with pytest.raises(ValueError, match="ADR-0013"):
        build_simulated_day(
            splits_dir=SPLITS_DIR,
            module_a_df=valid_a_df,
            module_b_df={"clip_id": [str(cvb_test.iloc[0]["clip_id"])]},  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 4. Reprodutibilidade e montagem determinística do dia simulado
# ---------------------------------------------------------------------------


def test_demo_test_metadata_end_to_end_and_reproducibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Modo demo_test_metadata gera 4 lotes test-only rastreáveis e reprodutíveis com seed=42."""
    monkeypatch.delenv(ENV_MODULE_A_TEST_CSV, raising=False)
    monkeypatch.delenv(ENV_MODULE_B_TEST_PARQUET, raising=False)

    day_a = load_simulated_day(
        splits_dir=SPLITS_DIR,
        bundle_dir=tmp_path / "absent_bundle",
        seed=DEFAULT_SEED,
        thresholds=DEFAULT_THRESHOLDS,
    )
    day_b = build_simulated_day(
        splits_dir=SPLITS_DIR,
        seed=DEFAULT_SEED,
        thresholds=DEFAULT_THRESHOLDS,
    )

    assert isinstance(day_a, SimulatedDay)
    assert day_a.schema_version == SCHEMA_VERSION == "1.0"
    assert day_a.data_origin == "demo_test_metadata"
    assert day_a.seed == DEFAULT_SEED
    assert day_a.lots == day_b.lots

    assert len(day_a.lots) == 4
    fbsi_test_ids = set(load_fbsi_test_split(SPLITS_DIR)["name_id"].astype(str))
    cvb_test_ids = set(load_cvb_test_split(SPLITS_DIR)["clip_id"].astype(str))

    seen_name_ids: set[str] = set()
    for lot in day_a.lots:
        assert isinstance(lot, SimulatedLot)
        assert len(lot.bunk_readings) == 3
        assert tuple(r.feeding_time for r in lot.bunk_readings) == ("07:00", "13:00", "18:00")
        assert len(lot.hourly_activities) == 8
        assert tuple(h.hour_label for h in lot.hourly_activities) == (
            "07:00",
            "08:00",
            "09:00",
            "10:00",
            "11:00",
            "12:00",
            "13:00",
            "14:00",
        )
        for reading in lot.bunk_readings:
            assert reading.name_id is not None
            assert reading.name_id in fbsi_test_ids
            assert reading.name_id not in seen_name_ids
            seen_name_ids.add(reading.name_id)
            assert reading.confidence is None
        for hour in lot.hourly_activities:
            assert len(hour.clip_ids) >= 1
            for clip_id in hour.clip_ids:
                assert clip_id in cvb_test_ids

    # Contraste esperado entre os 4 lotes:
    lot1, lot2, lot3, lot4 = day_a.lots
    assert lot1.alerts == ()
    assert lot1.highest_severity is None
    assert lot1.predominant_action == ManagementAction.MANTER

    assert any(a.rule_id == AlertRuleId.HIGH_LEFTOVER_LOW_FEEDING for a in lot2.alerts)
    assert lot2.highest_severity == AlertSeverity.ALTA

    assert any(a.rule_id == AlertRuleId.CLEAN_BUNK_HIGH_FEEDING for a in lot3.alerts)
    assert lot3.highest_severity == AlertSeverity.MEDIA

    assert any(a.rule_id == AlertRuleId.CRITICAL_RECURRENT_LEFTOVER for a in lot4.alerts)
    assert lot4.highest_severity == AlertSeverity.MEDIA


def test_frozen_test_predictions_end_to_end_and_env_var_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Modo frozen_test_predictions funciona via argumentos explícitos e variáveis de ambiente."""
    fbsi_test = load_fbsi_test_split(SPLITS_DIR)
    cvb_test = load_cvb_test_split(SPLITS_DIR)
    module_a_csv, module_b_parquet = _create_synthetic_frozen_bundle(
        tmp_path, fbsi_test_df=fbsi_test, cvb_test_df=cvb_test
    )

    day_explicit = load_simulated_day(
        module_a_csv=module_a_csv,
        module_b_parquet=module_b_parquet,
        splits_dir=SPLITS_DIR,
        seed=42,
        thresholds=AlertThresholds(),
    )

    monkeypatch.setenv(ENV_MODULE_A_TEST_CSV, str(module_a_csv))
    monkeypatch.setenv(ENV_MODULE_B_TEST_PARQUET, str(module_b_parquet))
    day_env = load_simulated_day(splits_dir=SPLITS_DIR, seed=42)

    assert day_explicit.schema_version == "1.0"
    assert day_explicit.data_origin == "frozen_test_predictions"
    assert day_env.data_origin == "frozen_test_predictions"
    assert day_explicit.lots == day_env.lots

    # Em frozen_test_predictions, confidence é preservada (float não-nulo)
    for lot in day_explicit.lots:
        for reading in lot.bunk_readings:
            assert reading.confidence == pytest.approx(0.90)

    # Pelo menos um lote sem alertas e lotes com alertas disparados dinamicamente
    assert any(len(lot.alerts) == 0 for lot in day_explicit.lots)
    assert any(len(lot.alerts) > 0 for lot in day_explicit.lots)

    # Propriedades de conveniência de SimulatedLot
    for lot in day_explicit.lots:
        assert 0.0 <= lot.avg_feeding_minutes <= 60.0
        assert 0.0 <= lot.avg_drinking_minutes <= 60.0
        assert 0.0 <= lot.avg_ruminating_minutes <= 60.0
        assert 0.0 <= lot.mean_bunk_score <= 4.0
        assert isinstance(lot.predominant_action, ManagementAction)


def test_aggregate_multi_track_clip_keeps_trajectories_separate() -> None:
    """Mesmo frame_idx em track_id distintos conta um slot por trajetória (frações == 1.0)."""
    df = pd.DataFrame(
        [
            _make_prob_row(
                clip_id="clip_two_tracks",
                track_id=1,
                window_idx=0,
                start_frame_idx=0,
                end_frame_idx=24,  # 5 slots: 0,6,12,18,24 -> grazing
                probs={"grazing": 1.0},
            ),
            _make_prob_row(
                clip_id="clip_two_tracks",
                track_id=2,
                window_idx=0,
                start_frame_idx=0,
                end_frame_idx=24,  # 5 slots: 0,6,12,18,24 -> resting-lying
                probs={"resting-lying": 1.0},
            ),
        ]
    )
    summary = aggregate_clip_behavior_minutes(df, frame_step=6)["clip_two_tracks"]
    assert summary.unique_slots == 10
    assert sum(summary.behavior_fractions.values()) == pytest.approx(1.0)
    assert summary.feeding_minutes == pytest.approx(30.0)


def test_frozen_bundle_default_dir_discovery_and_sparse_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Descobre pacote em bundle_dir padrão e aplica fallback determinístico em baldes esparsos."""
    monkeypatch.delenv(ENV_MODULE_A_TEST_CSV, raising=False)
    monkeypatch.delenv(ENV_MODULE_B_TEST_PARQUET, raising=False)

    fbsi_test = load_fbsi_test_split(SPLITS_DIR)
    cvb_test = load_cvb_test_split(SPLITS_DIR)

    # Cria pacote esparso com apenas 12 amostras FBSI de escore 1.0 e 4 clipes CVB
    sparse_fbsi = fbsi_test[fbsi_test["score"] == 1.0].head(12)
    sparse_cvb = cvb_test.head(4)
    bundle_dir = tmp_path / "panel_test_bundle"
    bundle_dir.mkdir()
    _create_synthetic_frozen_bundle(bundle_dir, fbsi_test_df=sparse_fbsi, cvb_test_df=sparse_cvb)

    day = load_simulated_day(splits_dir=SPLITS_DIR, bundle_dir=bundle_dir, seed=42)
    assert day.data_origin == "frozen_test_predictions"
    assert len(day.lots) == 4
    # Todos os 12 name_ids usados continuam distintos e todos têm escore 1.0 -> 0 alertas
    used_ids = [r.name_id for lot in day.lots for r in lot.bunk_readings]
    assert len(set(used_ids)) == 12
    assert all(lot.alerts == () for lot in day.lots)

    # Remover o parquet deixa pacote parcial no diretório padrão -> ValueError
    (bundle_dir / "test_predictions_module_b.parquet").unlink()
    with pytest.raises(ValueError, match="Pacote parcial"):
        load_simulated_day(splits_dir=SPLITS_DIR, bundle_dir=bundle_dir, seed=42)


# ---------------------------------------------------------------------------
# 5. Parte B: Painel Gradio leve em CPU e aviso obrigatório RNF06
# ---------------------------------------------------------------------------


def test_rnf06_notice_constant_and_banner_both_origins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SIMULATION_AND_DOMAIN_NOTICE e format_notice_banner declaram simulação, domínios e origem."""
    from app.dashboard import SIMULATION_AND_DOMAIN_NOTICE, format_notice_banner

    notice_lower = SIMULATION_AND_DOMAIN_NOTICE.lower()
    assert "simulado" in notice_lower
    assert "teste" in notice_lower or "test" in notice_lower
    assert "15 s" in notice_lower or "15s" in notice_lower
    assert "min/h" in notice_lower
    assert "brasil" in notice_lower
    assert "confinamento" in notice_lower
    assert "fbsi" in notice_lower
    assert "austrália" in notice_lower or "australia" in notice_lower
    assert "pastejo" in notice_lower or "pasto" in notice_lower
    assert "cvb" in notice_lower

    monkeypatch.delenv(ENV_MODULE_A_TEST_CSV, raising=False)
    monkeypatch.delenv(ENV_MODULE_B_TEST_PARQUET, raising=False)
    demo_day = load_simulated_day(
        splits_dir=SPLITS_DIR,
        bundle_dir=tmp_path / "absent_bundle",
        seed=DEFAULT_SEED,
    )
    demo_banner = format_notice_banner(demo_day)
    assert SIMULATION_AND_DOMAIN_NOTICE in demo_banner
    assert "demo_test_metadata" in demo_banner
    assert SCHEMA_VERSION in demo_banner

    fbsi_test = load_fbsi_test_split(SPLITS_DIR)
    cvb_test = load_cvb_test_split(SPLITS_DIR)
    module_a_csv, module_b_parquet = _create_synthetic_frozen_bundle(
        tmp_path, fbsi_test_df=fbsi_test, cvb_test_df=cvb_test
    )
    frozen_day = load_simulated_day(
        module_a_csv=module_a_csv,
        module_b_parquet=module_b_parquet,
        splits_dir=SPLITS_DIR,
        seed=DEFAULT_SEED,
    )
    frozen_banner = format_notice_banner(frozen_day)
    assert SIMULATION_AND_DOMAIN_NOTICE in frozen_banner
    assert "frozen_test_predictions" in frozen_banner
    assert SCHEMA_VERSION in frozen_banner


def test_lot_status_label_maps_severity_to_plain_language() -> None:
    """Severidade vira status em linguagem do produtor."""
    from app.dashboard import lot_status_label

    assert lot_status_label(None) == "Tudo certo"
    assert lot_status_label(AlertSeverity.MEDIA) == "Atenção"
    assert lot_status_label(AlertSeverity.ALTA) == "Crítico"


def test_action_label_accepts_enum_and_string() -> None:
    """Ação de manejo vira rótulo legível."""
    from app.dashboard import action_label

    assert action_label(ManagementAction.MANTER) == "Manter oferta"
    assert action_label(ManagementAction.REDUZIR) == "Reduzir oferta"
    assert action_label("aumentar") == "Aumentar oferta"


def test_format_number_ptbr_uses_comma_decimal() -> None:
    """Números exibidos usam vírgula decimal."""
    from app.dashboard import format_number_ptbr

    assert format_number_ptbr(3.84) == "3,8"
    assert format_number_ptbr(2.333, 2) == "2,33"
    assert format_number_ptbr(15) == "15,0"


def test_short_notice_is_plain_and_mentions_domains() -> None:
    """Aviso curto da faixa cobre simulação e domínios sem jargão."""
    from app.dashboard import SIMULATION_NOTICE_SHORT

    lower = SIMULATION_NOTICE_SHORT.lower()
    assert "dia simulado" in lower
    assert "brasil" in lower
    assert "austrália" in lower
    for jargon in ("RNF", "FBSI", "CVB", "`", "**"):
        assert jargon not in SIMULATION_NOTICE_SHORT


def test_pure_formatters_overview_bunk_hourly_chart_and_alerts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Formatadores puros do painel produzem tabelas, gráficos e alertas consistentes."""
    from app.dashboard import (
        format_bunk_readings_table,
        format_hourly_activity_table,
        format_hourly_chart_dataframe,
        format_lot_alerts_markdown,
        format_lot_summary_markdown,
        format_lots_overview_table,
        format_number_ptbr,
        render_lot_detail,
    )

    monkeypatch.delenv(ENV_MODULE_A_TEST_CSV, raising=False)
    monkeypatch.delenv(ENV_MODULE_B_TEST_PARQUET, raising=False)
    demo_day = load_simulated_day(
        splits_dir=SPLITS_DIR,
        bundle_dir=tmp_path / "absent_bundle",
        seed=DEFAULT_SEED,
    )

    overview_df = format_lots_overview_table(demo_day)
    assert isinstance(overview_df, pd.DataFrame)
    assert len(overview_df) == 4
    assert list(overview_df["Lote"]) == [lot.lot_id for lot in demo_day.lots]
    assert int(overview_df.loc[0, "Total de Alertas"]) == 0
    assert overview_df.loc[1, "Maior Severidade"] == "ALTA"

    # Lote sem alerta vs lote com alerta ALTA
    lot1, lot2 = demo_day.lots[0], demo_day.lots[1]
    lot1_alerts_md = format_lot_alerts_markdown(lot1)
    assert "nenhum alerta ativo" in lot1_alerts_md.lower()

    lot2_alerts_md = format_lot_alerts_markdown(lot2)
    assert "Crítico" in lot2_alerts_md
    assert AlertRuleId.HIGH_LEFTOVER_LOW_FEEDING.value not in lot2_alerts_md
    assert "`" not in lot2_alerts_md
    assert "=" not in lot2_alerts_md
    assert lot2.alerts[0].title in lot2_alerts_md
    assert lot2.alerts[0].recommendation in lot2_alerts_md

    lot1_summary_md = format_lot_summary_markdown(lot1)
    assert lot1.lot_id in lot1_summary_md
    assert "Manter oferta" in lot1_summary_md
    assert "Tudo certo" in lot1_summary_md
    assert "`" not in lot1_summary_md
    assert "SDSU" not in lot1_summary_md
    lot2_summary_md = format_lot_summary_markdown(lot2)
    assert "Crítico" in lot2_summary_md
    assert format_number_ptbr(lot2.avg_feeding_minutes) in lot2_summary_md

    bunk_df = format_bunk_readings_table(lot1)
    assert len(bunk_df) == 3
    assert all(val == "—" for val in bunk_df["Confiança"])

    hourly_df = format_hourly_activity_table(lot1)
    assert len(hourly_df) == 8
    assert list(hourly_df["Hora"]) == [h.hour_label for h in lot1.hourly_activities]
    assert all(bool(val) for val in hourly_df["Clipes CVB"])

    chart_df = format_hourly_chart_dataframe(lot1)
    assert len(chart_df) == 8
    assert list(chart_df.columns) == ["hora", "atividade_alimentar_min_h"]

    # render_lot_detail para todos os lotes e erro para lote inexistente
    for lot in demo_day.lots:
        summary_md, alerts_md, b_df, c_df, h_df = render_lot_detail(demo_day, lot.lot_id)
        assert lot.lot_id in summary_md
        assert isinstance(alerts_md, str)
        assert len(b_df) == 3
        assert len(c_df) == 8
        assert len(h_df) == 8
        if lot.alerts:
            assert lot.alerts[0].rule_id.value not in alerts_md
            assert lot.alerts[0].title in alerts_md
        else:
            assert "nenhum alerta ativo" in alerts_md.lower()

    with pytest.raises(ValueError, match="Lote"):
        render_lot_detail(demo_day, "Lote 99")

    # Confiança formatada quando data_origin == frozen_test_predictions
    fbsi_test = load_fbsi_test_split(SPLITS_DIR)
    cvb_test = load_cvb_test_split(SPLITS_DIR)
    module_a_csv, module_b_parquet = _create_synthetic_frozen_bundle(
        tmp_path, fbsi_test_df=fbsi_test, cvb_test_df=cvb_test
    )
    frozen_day = load_simulated_day(
        module_a_csv=module_a_csv,
        module_b_parquet=module_b_parquet,
        splits_dir=SPLITS_DIR,
        seed=DEFAULT_SEED,
    )
    frozen_bunk_df = format_bunk_readings_table(frozen_day.lots[0])
    assert all(val == "0.90" for val in frozen_bunk_df["Confiança"])


def test_build_dashboard_cpu_smoke_demo_and_frozen_zero_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """build_dashboard constrói gr.Blocks em CPU sem warnings e com aviso RNF06 e 4 lotes."""
    import warnings

    import gradio as gr

    from app.dashboard import SIMULATION_AND_DOMAIN_NOTICE, build_dashboard

    monkeypatch.delenv(ENV_MODULE_A_TEST_CSV, raising=False)
    monkeypatch.delenv(ENV_MODULE_B_TEST_PARQUET, raising=False)

    demo_day = load_simulated_day(
        splits_dir=SPLITS_DIR,
        bundle_dir=tmp_path / "absent_bundle",
        seed=DEFAULT_SEED,
    )
    fbsi_test = load_fbsi_test_split(SPLITS_DIR)
    cvb_test = load_cvb_test_split(SPLITS_DIR)
    module_a_csv, module_b_parquet = _create_synthetic_frozen_bundle(
        tmp_path, fbsi_test_df=fbsi_test, cvb_test_df=cvb_test
    )
    frozen_day = load_simulated_day(
        module_a_csv=module_a_csv,
        module_b_parquet=module_b_parquet,
        splits_dir=SPLITS_DIR,
        seed=DEFAULT_SEED,
    )

    for day, expected_origin in (
        (demo_day, "demo_test_metadata"),
        (frozen_day, "frozen_test_predictions"),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            blocks = build_dashboard(day)

        gradio_warnings = [
            w
            for w in caught
            if "gradio" in str(w.filename).lower() or "gradio" in str(w.message).lower()
        ]
        assert gradio_warnings == [], f"Warnings do Gradio encontrados: {gradio_warnings}"
        assert isinstance(blocks, gr.Blocks)

        components = list(blocks.blocks.values())
        markdown_values = [
            str(comp.value) for comp in components if isinstance(comp, gr.Markdown) and comp.value
        ]
        assert any(
            SIMULATION_AND_DOMAIN_NOTICE in text and expected_origin in text
            for text in markdown_values
        ), f"Aviso RNF06 com origem {expected_origin} não encontrado nos componentes Markdown."

        dropdowns = [comp for comp in components if isinstance(comp, gr.Dropdown)]
        assert len(dropdowns) == 1
        choice_values = [c[1] if isinstance(c, tuple) else c for c in dropdowns[0].choices]
        assert choice_values == [lot.lot_id for lot in day.lots]

        bar_plots = [comp for comp in components if isinstance(comp, gr.BarPlot)]
        assert len(bar_plots) == 1


def test_dashboard_and_app_import_isolation_no_heavy_dependencies() -> None:
    """Importar app.dashboard e app.app não carrega torch/timm/ultralytics/matplotlib/plotly."""
    code = (
        "import json, sys; "
        "import gradio as gr; "
        "import app.dashboard; "
        "import app.app; "
        "assert isinstance(app.app.demo, gr.Blocks); "
        "heavy = ('torch', 'timm', 'ultralytics', 'matplotlib', 'plotly'); "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    loaded = json.loads(proc.stdout.strip())
    assert loaded == [], f"Dependências pesadas carregadas indevidamente: {loaded}"


def test_dashboard_cli_check_only_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI de app.dashboard suporta --check-only retornando 0 sem subir servidor."""
    from app.dashboard import main

    monkeypatch.delenv(ENV_MODULE_A_TEST_CSV, raising=False)
    monkeypatch.delenv(ENV_MODULE_B_TEST_PARQUET, raising=False)

    exit_code = main(
        [
            "--check-only",
            "--splits-dir",
            str(SPLITS_DIR),
            "--bundle-dir",
            str(tmp_path / "absent_bundle"),
            "--seed",
            str(DEFAULT_SEED),
        ]
    )
    assert exit_code == 0


def test_app_entrypoint_imports_cleanly_from_app_subdir_cwd() -> None:
    """Importar app.app com cwd=app/ constrói demo sem FileNotFoundError."""
    code = (
        f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "import gradio as gr; "
        "import app.app; "
        "assert isinstance(app.app.demo, gr.Blocks)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT / "app"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Falha ao importar app.app com cwd=app/:\n{proc.stderr}"
