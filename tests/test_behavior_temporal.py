"""Testes unitários do dataset temporal, janelamento por trajetória e taxonomia do CVB."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from data.cvb_temporal_dataset import (
    CANONICAL_BEHAVIORS,
    DEFAULT_FPS,
    DEFAULT_FRAME_STEP,
    DEFAULT_MIN_VALID_FRAMES,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_WINDOW_STRIDE,
    IGNORED_BEHAVIORS,
    KINEMATICS_COLUMNS,
    NUM_BEHAVIOR_CLASSES,
    CVBTemporalWindowDataset,
    KinematicsStats,
    SplitFeatureArtifacts,
    TemporalWindow,
    behavior_to_index,
    build_temporal_windows,
    compute_behavior_class_weights,
    fit_kinematics_stats,
    index_to_behavior,
    load_split_feature_artifacts,
    transform_kinematics,
)


def _make_tracks_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Cria DataFrame sintético compatível com o contrato `<split>_tracks.parquet`."""
    defaults = {
        "clip_id": "clip_a",
        "split": "train",
        "frame_idx": 0,
        "frame_stem": "frame_000000",
        "track_id": 1,
        "x1_norm": 0.1,
        "y1_norm": 0.1,
        "x2_norm": 0.3,
        "y2_norm": 0.4,
        "cx": 0.2,
        "cy": 0.25,
        "w": 0.2,
        "h": 0.3,
        "conf": 0.9,
        "feature_row_idx": 0,
        "gt_track_id": 1,
        "gt_behavior": "grazing",
        "match_iou": 0.85,
        "extraction_mode": "bytetrack",
    }
    normalized_rows = [{**defaults, **row} for row in rows]
    return pd.DataFrame(normalized_rows)


def _write_synthetic_split_artifacts(
    tmp_path: Path,
    *,
    split: str = "train",
    clip_ids_in_csv: list[str] | None = None,
    tracks_df: pd.DataFrame | None = None,
    features: np.ndarray | None = None,
    schema_version: str = "1.0",
    extraction_mode: str = "bytetrack",
) -> tuple[Path, Path]:
    """Cria diretório sintético de splits congelados e artefatos `.npy`/`.parquet`/manifesto."""
    splits_dir = tmp_path / "splits"
    features_dir = tmp_path / "features"
    splits_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)

    if tracks_df is None:
        rows = [
            {
                "clip_id": "clip_001",
                "split": split,
                "frame_idx": i * 6,
                "frame_stem": f"frame_{i * 6:06d}",
                "track_id": 1,
                "cx": 0.2 + 0.01 * i,
                "cy": 0.3 + 0.005 * i,
                "w": 0.2,
                "h": 0.3,
                "conf": 0.9,
                "feature_row_idx": i,
                "gt_behavior": "grazing",
                "extraction_mode": extraction_mode,
            }
            for i in range(6)
        ]
        tracks_df = _make_tracks_df(rows)

    if clip_ids_in_csv is None:
        clip_ids_in_csv = sorted(tracks_df["clip_id"].astype(str).unique().tolist())

    split_csv_df = pd.DataFrame(
        [
            {
                "clip_id": cid,
                "beh_code": "beh1",
                "dominant_behavior": "grazing",
                "num_frames": 30,
                "recording_prefix": "rec1",
                "split": split,
            }
            for cid in clip_ids_in_csv
        ]
    )
    split_csv_df.to_csv(splits_dir / f"cvb_{split}.csv", index=False)

    if features is None:
        rng = np.random.default_rng(42)
        features = rng.normal(size=(len(tracks_df), 512)).astype(np.float16)

    np.save(features_dir / f"{split}_features.npy", features)
    tracks_df.to_parquet(features_dir / f"{split}_tracks.parquet", index=False)

    manifest = {
        "schema_version": schema_version,
        "extraction_mode": extraction_mode,
        "feature_dim": int(features.shape[1]) if features.ndim == 2 else 0,
        "feature_dtype": str(features.dtype),
    }
    (features_dir / "extraction_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return features_dir, splits_dir


class TestTaxonomyAndConstants:
    def test_canonical_taxonomy_and_defaults(self) -> None:
        expected = (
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
        assert CANONICAL_BEHAVIORS == expected
        assert list(CANONICAL_BEHAVIORS) == sorted(CANONICAL_BEHAVIORS)
        assert NUM_BEHAVIOR_CLASSES == 10
        assert IGNORED_BEHAVIORS == frozenset({"hidden", "none"})
        assert KINEMATICS_COLUMNS == (
            "cx",
            "cy",
            "w",
            "h",
            "conf",
            "dcx",
            "dcy",
            "dw",
            "dh",
        )
        assert DEFAULT_WINDOW_SIZE == 25
        assert DEFAULT_WINDOW_STRIDE == 10
        assert DEFAULT_MIN_VALID_FRAMES == 5
        assert DEFAULT_FPS == 5.0
        assert DEFAULT_FRAME_STEP == 6

    def test_behavior_index_roundtrip_and_invalid_inputs(self) -> None:
        for idx, name in enumerate(CANONICAL_BEHAVIORS):
            assert behavior_to_index(name) == idx
            assert index_to_behavior(idx) == name

        for invalid in ("hidden", "none", "unknown", "", None):
            with pytest.raises(ValueError):
                behavior_to_index(invalid)  # type: ignore[arg-type]

        for bad_idx in (-1, 10, 99, True, False):
            with pytest.raises(ValueError):
                index_to_behavior(bad_idx)


class TestLoadSplitFeatureArtifacts:
    def test_load_valid_split_uses_memmap(self, tmp_path: Path) -> None:
        features_dir, splits_dir = _write_synthetic_split_artifacts(tmp_path, split="train")
        artifacts = load_split_feature_artifacts(
            features_dir,
            "train",
            splits_dir=splits_dir,
        )
        assert isinstance(artifacts, SplitFeatureArtifacts)
        assert artifacts.split == "train"
        assert isinstance(artifacts.features, np.memmap)
        assert artifacts.features.dtype == np.float16
        assert artifacts.features.shape == (6, 512)
        assert artifacts.feature_dim == 512
        assert artifacts.extraction_mode == "bytetrack"
        assert len(artifacts.tracks) == 6
        assert artifacts.manifest["schema_version"] == "1.0"

    def test_rejects_parity_mismatch(self, tmp_path: Path) -> None:
        bad_features = np.zeros((4, 512), dtype=np.float16)
        features_dir, splits_dir = _write_synthetic_split_artifacts(
            tmp_path,
            split="train",
            features=bad_features,
        )
        with pytest.raises(ValueError, match="paridade|linhas|shape"):
            load_split_feature_artifacts(features_dir, "train", splits_dir=splits_dir)

    def test_rejects_non_finite_features(self, tmp_path: Path) -> None:
        bad_features = np.zeros((6, 512), dtype=np.float16)
        bad_features[2, 10] = np.float16("nan")
        features_dir, splits_dir = _write_synthetic_split_artifacts(
            tmp_path,
            split="val",
            features=bad_features,
        )
        with pytest.raises(ValueError, match="finit|NaN|Inf"):
            load_split_feature_artifacts(features_dir, "val", splits_dir=splits_dir)

    def test_rejects_clip_id_leakage_not_in_frozen_split(self, tmp_path: Path) -> None:
        features_dir, splits_dir = _write_synthetic_split_artifacts(
            tmp_path,
            split="val",
            clip_ids_in_csv=["clip_allowed_only"],
        )
        with pytest.raises(ValueError, match="clip_id|vazamento|split"):
            load_split_feature_artifacts(features_dir, "val", splits_dir=splits_dir)


class TestTrajectoryIsolationAndKinematics:
    def test_trajectory_isolation_sorting_zero_initial_deltas_and_gap_normalization(self) -> None:
        # Entrada embaralhada com duas trajetórias e um gap de 2 passos (frame_idx 0 -> 12)
        rows = [
            {
                "clip_id": "clip_b",
                "track_id": 2,
                "frame_idx": 12,
                "cx": 0.50,
                "cy": 0.50,
                "w": 0.20,
                "h": 0.20,
                "conf": 0.80,
                "feature_row_idx": 10,
                "gt_behavior": "walking",
            },
            {
                "clip_id": "clip_a",
                "track_id": 1,
                "frame_idx": 18,
                "cx": 0.50,
                "cy": 0.40,
                "w": 0.30,
                "h": 0.40,
                "conf": 0.90,
                "feature_row_idx": 2,
                "gt_behavior": "grazing",
            },
            {
                "clip_id": "clip_a",
                "track_id": 1,
                "frame_idx": 0,
                "cx": 0.10,
                "cy": 0.20,
                "w": 0.20,
                "h": 0.30,
                "conf": 0.95,
                "feature_row_idx": 0,
                "gt_behavior": "grazing",
            },
            {
                "clip_id": "clip_a",
                "track_id": 1,
                "frame_idx": 12,
                "cx": 0.30,
                "cy": 0.30,
                "w": 0.24,
                "h": 0.34,
                "conf": 0.92,
                "feature_row_idx": 1,
                "gt_behavior": "grazing",
            },
            {
                "clip_id": "clip_b",
                "track_id": 2,
                "frame_idx": 6,
                "cx": 0.40,
                "cy": 0.40,
                "w": 0.20,
                "h": 0.20,
                "conf": 0.80,
                "feature_row_idx": 9,
                "gt_behavior": "walking",
            },
        ]
        # Adiciona mais frames para satisfazer min_valid_frames=2
        df = _make_tracks_df(rows)
        windows = build_temporal_windows(
            df,
            window_size=10,
            window_stride=5,
            min_valid_frames=2,
        )
        assert len(windows) == 2

        win_a, win_b = windows
        assert (win_a.clip_id, win_a.track_id) == ("clip_a", 1)
        assert (win_b.clip_id, win_b.track_id) == ("clip_b", 2)

        # Ordem crescente de frame_idx preservada
        assert win_a.feature_row_indices.tolist() == [0, 1, 2]
        assert win_a.start_frame_idx == 0
        assert win_a.end_frame_idx == 18

        # t=0 de cada trajetória tem deltas estritamente zerados
        np.testing.assert_allclose(
            win_a.kinematics[0, 5:], np.zeros(4, dtype=np.float32), atol=1e-7
        )
        np.testing.assert_allclose(
            win_b.kinematics[0, 5:], np.zeros(4, dtype=np.float32), atol=1e-7
        )

        # Gap de 12 frames (2 passos de 6): (0.30 - 0.10) / 2.0 = 0.10
        np.testing.assert_allclose(
            win_a.kinematics[1, 5:],
            np.array([0.10, 0.05, 0.02, 0.02], dtype=np.float32),
            atol=1e-6,
        )
        # Passo normal de 6 frames (1 passo): (0.50 - 0.30) / 1.0 = 0.20
        np.testing.assert_allclose(
            win_a.kinematics[2, 5:],
            np.array([0.20, 0.10, 0.06, 0.06], dtype=np.float32),
            atol=1e-6,
        )

    def test_train_only_kinematics_standardization_and_zero_variance_safety(self) -> None:
        train_rows = [
            {
                "clip_id": "train_clip",
                "track_id": 1,
                "frame_idx": i * 6,
                "cx": 0.5,  # variância zero
                "cy": 0.1 * i,
                "w": 1.0,  # variância zero
                "h": 1.0,  # variância zero
                "conf": 1.0,  # variância zero
                "feature_row_idx": i,
                "gt_behavior": "grazing",
            }
            for i in range(6)
        ]
        val_rows = [
            {
                "clip_id": "val_clip",
                "track_id": 1,
                "frame_idx": i * 6,
                "cx": 0.5,
                "cy": 10.0 + 0.1 * i,  # deslocado em val
                "w": 1.0,
                "h": 1.0,
                "conf": 1.0,
                "feature_row_idx": i,
                "gt_behavior": "grazing",
            }
            for i in range(6)
        ]
        train_df = _make_tracks_df(train_rows)
        val_df = _make_tracks_df(val_rows)

        stats = fit_kinematics_stats(train_df)
        assert isinstance(stats, KinematicsStats)
        assert len(stats.mean) == 9
        assert len(stats.std) == 9

        # Roundtrip de serialização para checkpoint
        restored = KinematicsStats.from_dict(stats.to_dict())
        assert restored == stats

        val_windows = build_temporal_windows(val_df, window_size=6, min_valid_frames=5)
        norm_val = transform_kinematics(val_windows[0].kinematics, stats)
        assert norm_val.dtype == np.float32
        assert np.isfinite(norm_val).all()

        # Colunas constantes (cx=0, w=2, h=3, conf=4, dcx=5, dw=7, dh=8) devem virar 0.0 exato
        for const_col in (0, 2, 3, 4, 5, 7, 8):
            np.testing.assert_allclose(norm_val[:, const_col], 0.0, atol=1e-6)

        # Val NÃO é recentrado em zero (prova que stats de val não foram usados)
        assert float(norm_val[:, 1].mean()) > 10.0


class TestWindowSlicingAndLabelVoting:
    def test_short_trajectory_skipped_and_padded_and_long_tail_window(self) -> None:
        # Trajetória 1: L=4 (< min_valid_frames=5) -> descartada
        short_skip = [
            {"clip_id": "c1", "track_id": 1, "frame_idx": i * 6, "feature_row_idx": i}
            for i in range(4)
        ]
        # Trajetória 2: L=7 (5 <= L < 10) -> 1 janela com valid_frames=7
        short_pad = [
            {"clip_id": "c1", "track_id": 2, "frame_idx": i * 6, "feature_row_idx": 10 + i}
            for i in range(7)
        ]
        # Trajetória 3: L=20, window_size=10, stride=6 -> [0,10), [6,16), resto=4 (<5) -> sem cauda
        long_no_tail = [
            {"clip_id": "c2", "track_id": 1, "frame_idx": i * 6, "feature_row_idx": 100 + i}
            for i in range(20)
        ]
        # Trajetória 4: L=21, window_size=10, stride=6 -> [0,10), [6,16), resto=5 (>=5) -> +[11,21)
        long_with_tail = [
            {"clip_id": "c2", "track_id": 2, "frame_idx": i * 6, "feature_row_idx": 200 + i}
            for i in range(21)
        ]

        df = _make_tracks_df(short_skip + short_pad + long_no_tail + long_with_tail)
        windows = build_temporal_windows(
            df,
            window_size=10,
            window_stride=6,
            min_valid_frames=5,
        )

        by_traj: dict[tuple[str, int], list[TemporalWindow]] = {}
        for w in windows:
            by_traj.setdefault((w.clip_id, w.track_id), []).append(w)

        assert ("c1", 1) not in by_traj
        assert len(by_traj[("c1", 2)]) == 1
        assert by_traj[("c1", 2)][0].valid_frames == 7
        assert by_traj[("c1", 2)][0].window_idx == 0

        assert len(by_traj[("c2", 1)]) == 2
        assert [w.start_frame_idx for w in by_traj[("c2", 1)]] == [0, 36]

        assert len(by_traj[("c2", 2)]) == 3
        assert [w.start_frame_idx for w in by_traj[("c2", 2)]] == [0, 36, 66]
        assert by_traj[("c2", 2)][2].end_frame_idx == 120
        assert by_traj[("c2", 2)][2].valid_frames == 10
        assert [w.window_idx for w in by_traj[("c2", 2)]] == [0, 1, 2]

    def test_ignored_labels_retained_in_sequence_and_supervised_only_flag(self) -> None:
        # Janela 1: mistura de None, NaN, "hidden", "none" e apenas 1 frame canônico ("drinking")
        mixed_rows = [
            {
                "clip_id": "c1",
                "track_id": 1,
                "frame_idx": i * 6,
                "feature_row_idx": i,
                "gt_behavior": beh,
            }
            for i, beh in enumerate([None, np.nan, "hidden", "none", "drinking", "hidden"])
        ]
        # Janela 2: zero rótulos canônicos
        unlabeled_rows = [
            {
                "clip_id": "c1",
                "track_id": 2,
                "frame_idx": i * 6,
                "feature_row_idx": 10 + i,
                "gt_behavior": beh,
            }
            for i, beh in enumerate([None, "hidden", "none", np.nan, "hidden"])
        ]
        df = _make_tracks_df(mixed_rows + unlabeled_rows)

        sup_windows = build_temporal_windows(
            df,
            window_size=10,
            min_valid_frames=5,
            supervised_only=True,
        )
        assert len(sup_windows) == 1
        assert sup_windows[0].track_id == 1
        assert sup_windows[0].valid_frames == 6  # todos os frames retidos na sequência
        assert sup_windows[0].num_labeled_frames == 1
        assert sup_windows[0].true_behavior == "drinking"
        assert sup_windows[0].target_idx == behavior_to_index("drinking")

        all_windows = build_temporal_windows(
            df,
            window_size=10,
            min_valid_frames=5,
            supervised_only=False,
        )
        assert len(all_windows) == 2
        unlabeled = [w for w in all_windows if w.track_id == 2][0]
        assert unlabeled.true_behavior is None
        assert unlabeled.target_idx == -1
        assert unlabeled.num_labeled_frames == 0

    def test_deterministic_tie_breaking_center_then_lexicographical(self) -> None:
        # Caso 1: empate de contagem (2 vs 2) -> vence o mais próximo do centro (idx 2 em L=5)
        center_tie_rows = [
            {
                "clip_id": "tie_center",
                "track_id": 1,
                "frame_idx": i * 6,
                "feature_row_idx": i,
                "gt_behavior": beh,
            }
            for i, beh in enumerate(["walking", "grazing", "walking", "hidden", "grazing"])
        ]
        # Caso 2: empate de contagem (2 vs 2) E equidistante do centro (centro = 2.5 em L=6)
        # walking em [1, 2] (distâncias 1.5, 0.5 -> min 0.5)
        # drinking em [3, 4] (distâncias 0.5, 1.5 -> min 0.5) -> desempate lexicográfico: "drinking"
        lex_tie_rows = [
            {
                "clip_id": "tie_lex",
                "track_id": 1,
                "frame_idx": i * 6,
                "feature_row_idx": 10 + i,
                "gt_behavior": beh,
            }
            for i, beh in enumerate(
                ["hidden", "walking", "walking", "drinking", "drinking", "none"]
            )
        ]

        df = _make_tracks_df(center_tie_rows + lex_tie_rows)
        windows = build_temporal_windows(df, window_size=10, min_valid_frames=5)
        by_clip = {w.clip_id: w for w in windows}

        assert by_clip["tie_center"].true_behavior == "walking"
        assert by_clip["tie_lex"].true_behavior == "drinking"


class TestDatasetAndClassWeights:
    def test_dataset_with_and_without_kinematics_and_padding(self) -> None:
        rows = [
            {
                "clip_id": "c1",
                "track_id": 1,
                "frame_idx": i * 6,
                "cx": 0.2 + 0.05 * i,
                "cy": 0.3,
                "w": 0.2,
                "h": 0.3,
                "conf": 0.9,
                "feature_row_idx": i,
                "gt_behavior": "grazing",
            }
            for i in range(6)
        ]
        df = _make_tracks_df(rows)
        features = np.ones((6, 512), dtype=np.float16) * np.float16(2.0)
        stats = fit_kinematics_stats(df)
        windows = build_temporal_windows(df, window_size=10, min_valid_frames=5)

        with pytest.raises(ValueError, match="kinematics_stats"):
            CVBTemporalWindowDataset(
                windows,
                features,
                window_size=10,
                use_kinematics=True,
                kinematics_stats=None,
            )

        ds_kin = CVBTemporalWindowDataset(
            windows,
            features,
            window_size=10,
            use_kinematics=True,
            kinematics_stats=stats,
        )
        assert len(ds_kin) == 1
        assert ds_kin.feature_dim == 512
        assert ds_kin.input_dim == 521

        x, mask, target, meta_idx = ds_kin[0]
        assert x.dtype == torch.float32
        assert x.shape == (10, 521)
        assert mask.dtype == torch.bool
        assert mask.shape == (10,)
        assert mask[:6].all()
        assert (~mask[6:]).all()
        assert torch.all(x[6:] == 0.0)
        assert target.dtype == torch.long
        assert int(target.item()) == behavior_to_index("grazing")
        assert meta_idx.dtype == torch.long
        assert int(meta_idx.item()) == 0

        ds_vis_only = CVBTemporalWindowDataset(
            windows,
            features,
            window_size=10,
            use_kinematics=False,
        )
        assert ds_vis_only.input_dim == 512
        x_vis, mask_vis, _, _ = ds_vis_only[0]
        assert x_vis.shape == (10, 512)
        assert x_vis.dtype == torch.float32
        assert torch.all(x_vis[:6] == 2.0)
        assert torch.all(x_vis[6:] == 0.0)
        assert mask_vis[:6].all() and (~mask_vis[6:]).all()

    def test_frame_fallback_transparent_compatibility(self) -> None:
        rows = [
            {
                "clip_id": "clip_fb",
                "track_id": -1,
                "frame_idx": i * 6,
                "x1_norm": 0.0,
                "y1_norm": 0.0,
                "x2_norm": 1.0,
                "y2_norm": 1.0,
                "cx": 0.5,
                "cy": 0.5,
                "w": 1.0,
                "h": 1.0,
                "conf": 1.0,
                "feature_row_idx": i,
                "gt_behavior": "resting-lying",
                "extraction_mode": "frame_fallback",
            }
            for i in range(7)
        ]
        df = _make_tracks_df(rows)
        features = np.full((7, 512), 0.5, dtype=np.float16)
        stats = fit_kinematics_stats(df)
        windows = build_temporal_windows(df, window_size=10, min_valid_frames=5)
        assert len(windows) == 1
        assert windows[0].track_id == -1

        ds = CVBTemporalWindowDataset(
            windows,
            features,
            window_size=10,
            use_kinematics=True,
            kinematics_stats=stats,
        )
        x, mask, target, _ = ds[0]
        assert torch.isfinite(x).all()
        assert x.shape == (10, 521)
        assert int(mask.sum().item()) == 7
        assert int(target.item()) == behavior_to_index("resting-lying")

    def test_compute_behavior_class_weights_modes_and_validation(self) -> None:
        targets = [0, 0, 0, 0, 1]  # N=5, n0=4, n1=1, demais=0

        w_none = compute_behavior_class_weights(targets, mode="none")
        assert w_none.dtype == torch.float32
        assert w_none.shape == (NUM_BEHAVIOR_CLASSES,)
        assert torch.allclose(w_none, torch.ones(NUM_BEHAVIOR_CLASSES, dtype=torch.float32))

        w_sqrt = compute_behavior_class_weights(targets, mode="sqrt_inv")
        assert w_sqrt.dtype == torch.float32
        assert w_sqrt.shape == (NUM_BEHAVIOR_CLASSES,)
        assert torch.isfinite(w_sqrt).all()
        assert float(w_sqrt[1]) > float(w_sqrt[0]) > 0.0
        assert float(w_sqrt[1] / w_sqrt[0]) == pytest.approx(2.0, rel=1e-5)
        assert float(w_sqrt[[0, 1]].mean()) == pytest.approx(1.0, rel=1e-5)
        assert torch.all(w_sqrt[2:] == 0.0)

        w_bal = compute_behavior_class_weights(targets, mode="balanced")
        assert w_bal.dtype == torch.float32
        assert w_bal.shape == (NUM_BEHAVIOR_CLASSES,)
        assert float(w_bal[1] / w_bal[0]) == pytest.approx(4.0, rel=1e-5)
        assert float(w_bal[[0, 1]].mean()) == pytest.approx(1.0, rel=1e-5)
        assert torch.all(w_bal[2:] == 0.0)

        with pytest.raises(ValueError, match="(?i)mode|modo"):
            compute_behavior_class_weights(targets, mode="invalid")

        with pytest.raises(ValueError, match="vazi|empty"):
            compute_behavior_class_weights([], mode="sqrt_inv")


class TestTemporalBehaviorModels:
    @pytest.mark.parametrize("arch", ["gru", "lstm", "transformer"])
    def test_build_forward_shape_finitude_and_param_budget(self, arch: str) -> None:
        from models.behavior_temporal import (
            VALID_TEMPORAL_ARCHS,
            build_temporal_model,
            count_trainable_parameters,
        )

        assert arch in VALID_TEMPORAL_ARCHS
        torch.manual_seed(42)
        model = build_temporal_model(arch, input_dim=521)
        model.eval()

        n_params = count_trainable_parameters(model)
        assert 500_000 <= n_params <= 1_600_000

        x = torch.randn(4, DEFAULT_WINDOW_SIZE, 521, dtype=torch.float32)
        valid_mask = torch.zeros((4, DEFAULT_WINDOW_SIZE), dtype=torch.bool)
        valid_mask[0, :25] = True
        valid_mask[1, :15] = True
        valid_mask[2, :5] = True
        valid_mask[3, :1] = True

        with torch.no_grad():
            logits = model(x, valid_mask)

        assert logits.shape == (4, NUM_BEHAVIOR_CLASSES)
        assert logits.dtype == torch.float32
        assert torch.isfinite(logits).all()

    def test_build_temporal_model_rejects_invalid_arch(self) -> None:
        from models.behavior_temporal import build_temporal_model

        with pytest.raises(ValueError, match="(?i)arch|arquitetura"):
            build_temporal_model("cnn", input_dim=521)

    @pytest.mark.parametrize("arch", ["gru", "lstm", "transformer"])
    def test_strict_padding_invariance(self, arch: str) -> None:
        from models.behavior_temporal import build_temporal_model

        torch.manual_seed(7)
        model = build_temporal_model(
            arch,
            input_dim=32,
            d_model=32,
            num_layers=2,
            dropout=0.1,
            **(
                {"hidden_size": 16}
                if arch in ("gru", "lstm")
                else {"nhead": 4, "dim_feedforward": 64}
            ),
        )
        model.eval()

        x_base = torch.randn(3, 12, 32, dtype=torch.float32)
        valid_mask = torch.zeros((3, 12), dtype=torch.bool)
        valid_mask[0, :12] = True
        valid_mask[1, :7] = True
        valid_mask[2, :3] = True

        x_zero_pad = x_base.clone()
        x_zero_pad[~valid_mask] = 0.0

        x_extreme_pad = x_base.clone()
        x_extreme_pad[1, 7:] = 1e4
        x_extreme_pad[2, 3:8] = -1e4
        x_extreme_pad[2, 8:] = float("nan")

        with torch.no_grad():
            logits_zero = model(x_zero_pad, valid_mask)
            logits_extreme = model(x_extreme_pad, valid_mask)

        assert torch.isfinite(logits_zero).all()
        assert torch.isfinite(logits_extreme).all()
        assert torch.allclose(logits_zero, logits_extreme, atol=1e-5)

    @pytest.mark.parametrize("arch", ["gru", "lstm", "transformer"])
    def test_rejects_all_false_valid_mask_and_invalid_shapes(self, arch: str) -> None:
        from models.behavior_temporal import build_temporal_model

        model = build_temporal_model(
            arch,
            input_dim=16,
            d_model=16,
            num_layers=1,
            **(
                {"hidden_size": 8}
                if arch in ("gru", "lstm")
                else {"nhead": 4, "dim_feedforward": 32}
            ),
        )
        model.eval()

        x = torch.randn(2, 8, 16, dtype=torch.float32)
        bad_mask = torch.zeros((2, 8), dtype=torch.bool)
        bad_mask[0, :4] = True
        # Amostra 1 tem zero frames válidos

        with pytest.raises(ValueError, match="(?i)valid_mask|v[aá]lid"):
            model(x, bad_mask)

        with pytest.raises(ValueError):
            model(x, torch.ones((2, 6), dtype=torch.bool))

    def test_predict_temporal_batch_contract(self) -> None:
        from models.behavior_temporal import build_temporal_model, predict_temporal_batch

        torch.manual_seed(123)
        model = build_temporal_model("gru", input_dim=16, d_model=16, hidden_size=8, num_layers=1)
        model.train()  # garante que predict_temporal_batch usa eval() e restaura estado

        x = torch.randn(3, 6, 16, dtype=torch.float32)
        valid_mask = torch.ones((3, 6), dtype=torch.bool)
        valid_mask[2, 4:] = False

        out = predict_temporal_batch(model, x, valid_mask, class_names=CANONICAL_BEHAVIORS)
        assert model.training is True

        assert out["logits"].shape == (3, NUM_BEHAVIOR_CLASSES)
        assert out["probs"].shape == (3, NUM_BEHAVIOR_CLASSES)
        assert out["pred_indices"].shape == (3,)
        assert out["confidences"].shape == (3,)
        assert len(out["pred_behaviors"]) == 3

        assert torch.allclose(out["probs"].sum(dim=-1), torch.ones(3), atol=1e-5)
        assert torch.all((out["confidences"] >= 0.0) & (out["confidences"] <= 1.0))
        for idx, beh in zip(out["pred_indices"].tolist(), out["pred_behaviors"], strict=True):
            assert beh == CANONICAL_BEHAVIORS[idx]

    @pytest.mark.parametrize("arch", ["gru", "lstm", "transformer"])
    def test_cpu_checkpoint_roundtrip_all_architectures(self, tmp_path: Path, arch: str) -> None:
        from models.behavior_temporal import (
            CHECKPOINT_SCHEMA_VERSION,
            build_temporal_model,
            load_temporal_checkpoint,
            save_temporal_checkpoint,
        )

        torch.manual_seed(99)
        extra_kwargs: dict[str, Any] = (
            {
                "d_model": 32,
                "hidden_size": 16,
                "num_layers": 2,
                "dropout": 0.15,
                "bidirectional": True,
            }
            if arch in ("gru", "lstm")
            else {
                "d_model": 32,
                "nhead": 4,
                "dim_feedforward": 64,
                "num_layers": 2,
                "dropout": 0.15,
            }
        )
        model = build_temporal_model(arch, input_dim=25, **extra_kwargs)
        model.eval()

        x = torch.randn(2, 10, 25, dtype=torch.float32)
        valid_mask = torch.ones((2, 10), dtype=torch.bool)
        valid_mask[1, 6:] = False

        with torch.no_grad():
            expected_logits = model(x, valid_mask)

        ckpt_path = tmp_path / "nested" / f"{arch}_best.pt"
        kin_mean = [0.1 * i for i in range(len(KINEMATICS_COLUMNS))]
        kin_std = [1.0 + 0.05 * i for i in range(len(KINEMATICS_COLUMNS))]
        val_metrics = {"f1_macro": 0.72, "accuracy": 0.81}

        saved_path = save_temporal_checkpoint(
            ckpt_path,
            model,
            feature_dim=16,
            use_kinematics=True,
            kinematics_cols=KINEMATICS_COLUMNS,
            kinematics_mean=kin_mean,
            kinematics_std=kin_std,
            window_size=DEFAULT_WINDOW_SIZE,
            window_stride=DEFAULT_WINDOW_STRIDE,
            min_valid_frames=DEFAULT_MIN_VALID_FRAMES,
            fps=DEFAULT_FPS,
            class_names=CANONICAL_BEHAVIORS,
            extraction_mode="bytetrack",
            seed=42,
            best_epoch=7,
            val_metrics=val_metrics,
        )
        assert saved_path == ckpt_path
        assert ckpt_path.is_file()

        loaded_model, metadata = load_temporal_checkpoint(ckpt_path, device="cpu")
        assert loaded_model.training is False

        required_metadata_keys = {
            "schema_version",
            "arch",
            "input_dim",
            "feature_dim",
            "use_kinematics",
            "kinematics_cols",
            "kinematics_mean",
            "kinematics_std",
            "window_size",
            "window_stride",
            "min_valid_frames",
            "fps",
            "class_names",
            "model_kwargs",
            "extraction_mode",
            "seed",
            "best_epoch",
            "val_metrics",
        }
        assert required_metadata_keys.issubset(metadata.keys())
        assert metadata["schema_version"] == CHECKPOINT_SCHEMA_VERSION
        assert metadata["arch"] == arch
        assert metadata["input_dim"] == 25
        assert metadata["feature_dim"] == 16
        assert metadata["use_kinematics"] is True
        assert tuple(metadata["kinematics_cols"]) == KINEMATICS_COLUMNS
        assert metadata["kinematics_mean"] == pytest.approx(kin_mean)
        assert metadata["kinematics_std"] == pytest.approx(kin_std)
        assert metadata["window_size"] == DEFAULT_WINDOW_SIZE
        assert metadata["window_stride"] == DEFAULT_WINDOW_STRIDE
        assert metadata["min_valid_frames"] == DEFAULT_MIN_VALID_FRAMES
        assert metadata["fps"] == DEFAULT_FPS
        assert tuple(metadata["class_names"]) == CANONICAL_BEHAVIORS
        assert metadata["extraction_mode"] == "bytetrack"
        assert metadata["seed"] == 42
        assert metadata["best_epoch"] == 7
        assert metadata["val_metrics"] == val_metrics

        with torch.no_grad():
            reloaded_logits = loaded_model(x, valid_mask)
        assert torch.allclose(expected_logits, reloaded_logits, atol=1e-5)


def _write_synthetic_train_val_artifacts(
    tmp_path: Path,
    *,
    feature_dim: int = 16,
    overlap_clip_id: str | None = None,
) -> tuple[Path, Path]:
    """Cria artefatos sintéticos completos de `train` e `val` (sem `running` em `val`)."""
    splits_dir = tmp_path / "splits"
    features_dir = tmp_path / "features"
    splits_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(1234)
    train_behaviors = ["grazing", "walking", "resting-lying", "ruminating-standing", "running"]
    val_behaviors = ["grazing", "walking", "resting-lying", "ruminating-standing"]

    for split, behaviors in (("train", train_behaviors), ("val", val_behaviors)):
        rows: list[dict[str, Any]] = []
        clip_ids: list[str] = []
        row_idx = 0
        for b_idx, behavior in enumerate(behaviors):
            clip_id = (
                overlap_clip_id
                if (overlap_clip_id is not None and b_idx == 0)
                else f"{split}_clip_{b_idx:02d}"
            )
            clip_ids.append(clip_id)
            for frame_pos in range(9):
                rows.append(
                    {
                        "clip_id": clip_id,
                        "split": split,
                        "frame_idx": frame_pos * 6,
                        "frame_stem": f"frame_{frame_pos * 6:06d}",
                        "track_id": 1,
                        "cx": 0.2 + 0.05 * b_idx + 0.01 * frame_pos,
                        "cy": 0.3 + 0.02 * b_idx,
                        "w": 0.2,
                        "h": 0.3,
                        "conf": 0.9,
                        "feature_row_idx": row_idx,
                        "gt_behavior": behavior,
                        "extraction_mode": "bytetrack",
                    }
                )
                row_idx += 1

        tracks_df = _make_tracks_df(rows)
        features = rng.normal(loc=0.0, scale=0.5, size=(len(tracks_df), feature_dim)).astype(
            np.float16
        )
        np.save(features_dir / f"{split}_features.npy", features)
        tracks_df.to_parquet(features_dir / f"{split}_tracks.parquet", index=False)

        split_csv_df = pd.DataFrame(
            [
                {
                    "clip_id": cid,
                    "beh_code": "beh1",
                    "dominant_behavior": "grazing",
                    "num_frames": 9,
                    "recording_prefix": f"rec_{split}",
                    "split": split,
                }
                for cid in sorted(set(clip_ids))
            ]
        )
        split_csv_df.to_csv(splits_dir / f"cvb_{split}.csv", index=False)

    manifest = {
        "schema_version": "1.0",
        "extraction_mode": "bytetrack",
        "feature_dim": feature_dim,
        "feature_dtype": "float16",
    }
    (features_dir / "extraction_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return features_dir, splits_dir


class TestBehaviorMetrics:
    def test_compute_behavior_metrics_excludes_zero_support_class_from_primary_f1_macro(
        self,
    ) -> None:
        from train.train_behavior_temporal import compute_behavior_metrics

        # 9 classes presentes com predição perfeita, exceto "running" (support=0)
        present_indices = [
            behavior_to_index(beh) for beh in CANONICAL_BEHAVIORS if beh != "running"
        ]
        y_true = np.array(present_indices, dtype=np.int64)
        y_pred = np.array(present_indices, dtype=np.int64)

        metrics = compute_behavior_metrics(y_true, y_pred, class_names=CANONICAL_BEHAVIORS)

        assert metrics["support_per_class"]["running"] == 0
        assert metrics["f1_per_class"]["running"] == 0.0
        assert metrics["num_present_classes"] == 9
        assert metrics["zero_support_classes"] == ["running"]
        assert "running" not in metrics["present_classes"]
        assert len(metrics["present_classes"]) == 9

        # F1-macro primário: média apenas sobre classes presentes (9/9 = 1.0)
        assert metrics["f1_macro"] == pytest.approx(1.0, abs=1e-6)
        assert metrics["f1_macro_present"] == pytest.approx(1.0, abs=1e-6)
        # F1-macro sobre todas as 10 classes inclui running=0.0 -> 0.9
        assert metrics["f1_macro_all_classes"] == pytest.approx(0.9, abs=1e-6)
        assert metrics["accuracy"] == pytest.approx(1.0, abs=1e-6)
        assert metrics["f1_weighted"] == pytest.approx(1.0, abs=1e-6)

        cm = np.asarray(metrics["confusion_matrix"])
        assert cm.shape == (NUM_BEHAVIOR_CLASSES, NUM_BEHAVIOR_CLASSES)
        assert int(cm.sum()) == len(y_true)

    def test_compute_behavior_metrics_rejects_empty_and_mismatched_inputs(self) -> None:
        from train.train_behavior_temporal import compute_behavior_metrics

        with pytest.raises(ValueError):
            compute_behavior_metrics([], [])
        with pytest.raises(ValueError):
            compute_behavior_metrics([0, 1], [0])


class TestTrainSplitGuardAndLeakage:
    def test_ensure_no_test_split_blocks_test_and_invalid_splits(self) -> None:
        from train.train_behavior_temporal import _ensure_no_test_split

        _ensure_no_test_split("train", "val")

        for train_s, val_s in (
            ("train", "test"),
            ("test", "val"),
            ("test", "test"),
            ("val", "val"),
            ("train", "train"),
            ("other", "val"),
        ):
            with pytest.raises(ValueError, match="(?i)test|split|rnf02"):
                _ensure_no_test_split(train_s, val_s)

    def test_train_and_compare_reject_test_split_before_touching_files_or_mlflow(
        self, tmp_path: Path
    ) -> None:
        from train.train_behavior_temporal import (
            compare_temporal_models,
            train_temporal_model,
        )

        missing_features = tmp_path / "does_not_exist"
        mlruns_dir = tmp_path / "mlruns"

        with pytest.raises(ValueError, match="(?i)test|split|rnf02"):
            train_temporal_model(
                features_dir=missing_features,
                train_split="train",
                val_split="test",
                log_mlflow=True,
                tracking_uri=mlruns_dir.resolve().as_uri(),
            )
        assert not mlruns_dir.exists()

        with pytest.raises(ValueError, match="(?i)test|split|rnf02"):
            compare_temporal_models(
                features_dir=missing_features,
                train_split="test",
                val_split="val",
                log_mlflow=True,
                tracking_uri=mlruns_dir.resolve().as_uri(),
            )
        assert not mlruns_dir.exists()

    def test_clip_id_overlap_between_train_and_val_raises_value_error(self, tmp_path: Path) -> None:
        from train.train_behavior_temporal import train_temporal_model

        features_dir, splits_dir = _write_synthetic_train_val_artifacts(
            tmp_path,
            feature_dim=16,
            overlap_clip_id="shared_leak_clip",
        )
        with pytest.raises(ValueError, match="(?i)clip_id|overlap|interse|vazamento"):
            train_temporal_model(
                features_dir=features_dir,
                splits_dir=splits_dir,
                checkpoints_dir=tmp_path / "checkpoints",
                outputs_dir=tmp_path / "outputs",
                window_size=6,
                window_stride=3,
                min_valid_frames=3,
                epochs=1,
            )


class TestTemporalTrainingComparisonAndMLflow:
    def test_compare_temporal_models_end_to_end_with_mlflow(self, tmp_path: Path) -> None:
        from models.behavior_temporal import load_temporal_checkpoint
        from train.tracking import EXPERIMENT_MODULO_B, load_runs_dataframe
        from train.train_behavior_temporal import compare_temporal_models

        features_dir, splits_dir = _write_synthetic_train_val_artifacts(tmp_path, feature_dim=16)
        checkpoints_dir = tmp_path / "checkpoints"
        outputs_dir = tmp_path / "outputs"
        mlruns_dir = tmp_path / "mlruns"
        tracking_uri = mlruns_dir.resolve().as_uri()

        comparison = compare_temporal_models(
            features_dir=features_dir,
            splits_dir=splits_dir,
            checkpoints_dir=checkpoints_dir,
            outputs_dir=outputs_dir,
            archs=("gru", "transformer"),
            window_size=6,
            window_stride=3,
            min_valid_frames=3,
            fps=5.0,
            use_kinematics=True,
            class_weights_mode="sqrt_inv",
            label_smoothing=0.05,
            epochs=2,
            batch_size=4,
            patience=5,
            seed=42,
            log_mlflow=True,
            tracking_uri=tracking_uri,
            experiment_name=EXPERIMENT_MODULO_B,
            device="cpu",
        )

        assert set(comparison["models"].keys()) == {"gru", "transformer"}

        # Zero arquivos .pt dentro de mlruns/ (ADR-0008)
        pt_in_mlruns = list(mlruns_dir.rglob("*.pt"))
        assert pt_in_mlruns == []

        expected_pred_columns = [
            "clip_id",
            "track_id",
            "window_idx",
            "start_frame_idx",
            "end_frame_idx",
            "valid_frames",
            "true_behavior",
            "pred_behavior",
            "confidence",
            *[f"prob_{beh}" for beh in CANONICAL_BEHAVIORS],
        ]

        for arch in ("gru", "transformer"):
            ckpt_path = checkpoints_dir / f"behavior_{arch}_seed42_best.pt"
            assert ckpt_path.is_file()

            # Checkpoint recarrega em CPU
            reloaded_model, meta = load_temporal_checkpoint(ckpt_path, device="cpu")
            assert meta["arch"] == arch
            assert meta["seed"] == 42
            assert meta["window_size"] == 6
            dummy_x = torch.randn(2, 6, meta["input_dim"], dtype=torch.float32)
            dummy_mask = torch.ones((2, 6), dtype=torch.bool)
            with torch.no_grad():
                logits = reloaded_model(dummy_x, dummy_mask)
            assert logits.shape == (2, NUM_BEHAVIOR_CLASSES)
            assert torch.isfinite(logits).all()

            # Parquet de predições em val
            pred_path = outputs_dir / f"val_predictions_{arch}_seed42.parquet"
            assert pred_path.is_file()
            pred_df = pd.read_parquet(pred_path)
            assert list(pred_df.columns) == expected_pred_columns
            assert len(pred_df) > 0
            prob_cols = [f"prob_{beh}" for beh in CANONICAL_BEHAVIORS]
            prob_sums = pred_df[prob_cols].sum(axis=1).to_numpy(dtype=np.float32)
            np.testing.assert_allclose(prob_sums, np.ones_like(prob_sums), atol=1e-5)

        # Relatórios JSON e Markdown
        summary_json_path = outputs_dir / "comparison_val_summary.json"
        summary_md_path = outputs_dir / "comparison_val_table.md"
        assert summary_json_path.is_file()
        assert summary_md_path.is_file()

        loaded_summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
        assert set(loaded_summary["models"].keys()) == {"gru", "transformer"}
        assert loaded_summary["config"]["seed"] == 42
        assert loaded_summary["config"]["window_size"] == 6

        md_text = summary_md_path.read_text(encoding="utf-8")
        assert "gru" in md_text
        assert "transformer" in md_text
        assert "running" in md_text
        assert "grazing" in md_text

        # MLflow registrou 2 runs em EXPERIMENT_MODULO_B com tag split="val"
        runs_df = load_runs_dataframe(
            experiment_name=EXPERIMENT_MODULO_B,
            tracking_uri=tracking_uri,
        )
        assert len(runs_df) == 2
        assert set(runs_df["tags.split"].tolist()) == {"val"}
        assert set(runs_df["tags.arch"].tolist()) == {"gru", "transformer"}
        assert set(runs_df["tags.stage"].tolist()) == {"temporal_behavior"}

    def test_cli_main_compare_and_test_split_rejection(self, tmp_path: Path) -> None:
        from train.train_behavior_temporal import main

        features_dir, splits_dir = _write_synthetic_train_val_artifacts(tmp_path, feature_dim=16)
        checkpoints_dir = tmp_path / "cli_ckpts"
        outputs_dir = tmp_path / "cli_outputs"

        rc = main(
            [
                "--features-dir",
                str(features_dir),
                "--splits-dir",
                str(splits_dir),
                "--checkpoints-dir",
                str(checkpoints_dir),
                "--outputs-dir",
                str(outputs_dir),
                "--compare",
                "--archs",
                "gru",
                "transformer",
                "--window-size",
                "6",
                "--window-stride",
                "3",
                "--min-valid-frames",
                "3",
                "--epochs",
                "1",
                "--batch-size",
                "4",
                "--seed",
                "42",
            ]
        )
        assert rc == 0
        assert (outputs_dir / "comparison_val_summary.json").is_file()
        assert (outputs_dir / "comparison_val_table.md").is_file()

        with pytest.raises(ValueError, match="(?i)test|split|rnf02"):
            main(
                [
                    "--features-dir",
                    str(features_dir),
                    "--splits-dir",
                    str(splits_dir),
                    "--val-split",
                    "test",
                ]
            )
