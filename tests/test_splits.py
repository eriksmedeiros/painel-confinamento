import json
from pathlib import Path

import pandas as pd
import pytest

from data.splits import (
    CVB_COLUMNS,
    DEFAULT_SEED,
    FBSI_COLUMNS,
    FBSI_EXPECTED_SCORES,
    VALID_SPLITS,
    generate_cvb_splits,
    generate_fbsi_splits,
)

SCORE_DIR_NAMES = {
    0.0: ("Score 0", "score-0"),
    0.5: ("Score 1-2", "score-05"),
    1.0: ("Score 1", "score-1"),
    2.0: ("Score 2", "score-2"),
    3.0: ("Score 3", "score-3"),
    4.0: ("Score 4", "score-4"),
}


def _create_synthetic_fbsi(
    root: Path,
    counts_per_score: dict[float, int] | None = None,
    reverse_csv_order: bool = False,
) -> tuple[Path, int]:
    """Cria um dataset FBSI sintético com imagens e annotations.csv."""
    if counts_per_score is None:
        counts_per_score = {
            0.0: 40,
            0.5: 20,
            1.0: 35,
            2.0: 25,
            3.0: 15,
            4.0: 15,
        }

    fbsi_dir = root / "fbsi"
    dataset_dir = fbsi_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    farms = [1, 2, 3, 4]
    adjustments = ["keep", "increase", "decrease"]

    idx = 0
    for score, count in counts_per_score.items():
        subdir_name, prefix = SCORE_DIR_NAMES[score]
        subdir = dataset_dir / subdir_name
        subdir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            name_id = f"{prefix}_{idx:04d}"
            ext = ".png" if i % 5 == 0 else ".jpg"
            img_path = subdir / f"{name_id}{ext}"
            img_path.write_bytes(b"fake-image-bytes")
            rows.append(
                {
                    "name_id": name_id,
                    "farm": farms[idx % len(farms)],
                    "diet_composition": "corn_silage",
                    "feed_bunk_background": "concrete",
                    "feed_bunk_format": "j-bunk",
                    "adjustment": adjustments[idx % len(adjustments)],
                    "score": score,
                }
            )
            idx += 1

    if reverse_csv_order:
        rows = list(reversed(rows))

    df = pd.DataFrame(rows)
    df.to_csv(fbsi_dir / "annotations.csv", index=False)
    return fbsi_dir, len(rows)


def test_constants_match_contract() -> None:
    assert VALID_SPLITS == ("train", "val", "test")
    assert FBSI_COLUMNS == ("name_id", "image_path", "score", "farm", "adjustment", "split")
    assert CVB_COLUMNS == (
        "clip_id",
        "beh_code",
        "dominant_behavior",
        "num_frames",
        "recording_prefix",
        "split",
    )
    assert FBSI_EXPECTED_SCORES == (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
    assert DEFAULT_SEED == 42


def test_generate_fbsi_splits_schema_and_types(tmp_path: Path) -> None:
    fbsi_dir, total = _create_synthetic_fbsi(tmp_path)

    splits = generate_fbsi_splits(fbsi_dir, seed=42)

    assert set(splits.keys()) == {"train", "val", "test"}
    assert sum(len(df) for df in splits.values()) == total

    for split_name, df in splits.items():
        assert list(df.columns) == list(FBSI_COLUMNS)
        assert list(df.index) == list(range(len(df)))
        assert df["name_id"].is_monotonic_increasing
        assert set(df["split"].unique()) == {split_name}
        assert pd.api.types.is_float_dtype(df["score"])
        assert pd.api.types.is_integer_dtype(df["farm"])
        assert all(isinstance(v, str) for v in df["name_id"])
        assert all(isinstance(v, str) for v in df["image_path"])
        assert all(isinstance(v, str) for v in df["adjustment"])
        assert all(isinstance(v, str) for v in df["split"])


def test_generate_fbsi_splits_proportions_and_stratification(tmp_path: Path) -> None:
    counts_per_score = {
        0.0: 40,
        0.5: 20,
        1.0: 35,
        2.0: 25,
        3.0: 15,
        4.0: 15,
    }
    fbsi_dir, total = _create_synthetic_fbsi(tmp_path, counts_per_score=counts_per_score)

    splits = generate_fbsi_splits(fbsi_dir, seed=42)

    assert len(splits["train"]) / total == pytest.approx(0.70, abs=0.02)
    assert len(splits["val"]) / total == pytest.approx(0.15, abs=0.02)
    assert len(splits["test"]) / total == pytest.approx(0.15, abs=0.02)

    for split_name in ("train", "val", "test"):
        split_df = splits[split_name]
        assert set(split_df["score"].unique()) == set(FBSI_EXPECTED_SCORES)

    for split_name in ("val", "test"):
        split_df = splits[split_name]
        split_counts = split_df["score"].value_counts().to_dict()
        for score, global_count in counts_per_score.items():
            expected = (global_count / total) * len(split_df)
            assert abs(split_counts.get(score, 0) - expected) <= 1.0 + 1e-9


def test_generate_fbsi_splits_no_overlap_or_duplicates(tmp_path: Path) -> None:
    fbsi_dir, total = _create_synthetic_fbsi(tmp_path)

    splits = generate_fbsi_splits(fbsi_dir, seed=42)

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()

    for df in splits.values():
        assert df["name_id"].is_unique
        assert df["image_path"].is_unique
        ids = set(df["name_id"])
        paths = set(df["image_path"])
        assert seen_ids.isdisjoint(ids)
        assert seen_paths.isdisjoint(paths)
        seen_ids.update(ids)
        seen_paths.update(paths)

    assert len(seen_ids) == total
    assert len(seen_paths) == total


def test_generate_fbsi_splits_posix_relative_image_paths(tmp_path: Path) -> None:
    fbsi_dir, _ = _create_synthetic_fbsi(tmp_path)

    splits = generate_fbsi_splits(fbsi_dir, seed=42)

    for df in splits.values():
        for rel_path in df["image_path"]:
            assert "\\" not in rel_path
            assert not Path(rel_path).is_absolute()
            assert rel_path.startswith("dataset/")
            assert (fbsi_dir / rel_path).is_file()


def test_generate_fbsi_splits_determinism_and_seed_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import data.splits as splits_module

    fbsi_dir_a, _ = _create_synthetic_fbsi(tmp_path / "run_a", reverse_csv_order=False)
    fbsi_dir_b, _ = _create_synthetic_fbsi(tmp_path / "run_b", reverse_csv_order=True)

    called_seeds: list[int] = []
    real_set_seed = splits_module.set_seed

    def spy_set_seed(seed: int = 42) -> None:
        called_seeds.append(seed)
        real_set_seed(seed)

    monkeypatch.setattr(splits_module, "set_seed", spy_set_seed)

    first = generate_fbsi_splits(fbsi_dir_a, seed=42)
    second = generate_fbsi_splits(fbsi_dir_b, seed=42)

    assert called_seeds == [42, 42]
    for split_name in VALID_SPLITS:
        pd.testing.assert_frame_equal(first[split_name], second[split_name])


def test_generate_fbsi_splits_missing_annotations_raises_file_not_found(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_fbsi"
    empty_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        generate_fbsi_splits(empty_dir, seed=42)


def test_generate_fbsi_splits_missing_image_raises_value_error(tmp_path: Path) -> None:
    fbsi_dir, _ = _create_synthetic_fbsi(tmp_path)
    missing_img = next((fbsi_dir / "dataset").rglob("score-0_0000.*"))
    missing_stem = missing_img.stem
    missing_img.unlink()

    with pytest.raises(ValueError, match=missing_stem):
        generate_fbsi_splits(fbsi_dir, seed=42)


def test_generate_fbsi_splits_duplicate_name_id_in_csv_raises_value_error(tmp_path: Path) -> None:
    fbsi_dir, _ = _create_synthetic_fbsi(tmp_path)
    csv_path = fbsi_dir / "annotations.csv"
    df = pd.read_csv(csv_path, dtype={"name_id": str})
    dup_row = df.iloc[[0]].copy()
    dup_id = str(dup_row.iloc[0]["name_id"])
    df_with_dup = pd.concat([df, dup_row], ignore_index=True)
    df_with_dup.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match=dup_id):
        generate_fbsi_splits(fbsi_dir, seed=42)


def test_generate_fbsi_splits_duplicate_image_stem_raises_value_error(tmp_path: Path) -> None:
    fbsi_dir, _ = _create_synthetic_fbsi(tmp_path)
    first_img = next((fbsi_dir / "dataset").rglob("score-0_0000.*"))
    dup_stem = first_img.stem
    extra_copy = fbsi_dir / "dataset" / "Score 1" / f"{dup_stem}.png"
    extra_copy.write_bytes(b"duplicate-stem")

    with pytest.raises(ValueError, match=dup_stem):
        generate_fbsi_splits(fbsi_dir, seed=42)


def _write_cvb_clip(
    cvb_dir: Path,
    clip_id: str,
    num_frames: int,
    behaviors: list[str],
) -> None:
    """Cria um clipe CVB sintético com instances_default.json."""
    clip_ann_dir = cvb_dir / "annotations" / clip_id / "annotations"
    clip_ann_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "images": [
            {"id": i + 1, "file_name": f"frame_{i:04d}.jpg", "width": 1280, "height": 720}
            for i in range(num_frames)
        ],
        "annotations": [
            {"id": i + 1, "image_id": 1, "attributes": {"behavior": beh}}
            for i, beh in enumerate(behaviors)
        ],
    }
    (clip_ann_dir / "instances_default.json").write_text(json.dumps(payload), encoding="utf-8")


def _create_synthetic_cvb(
    root: Path,
    counts_per_beh_code: dict[str, int] | None = None,
) -> tuple[Path, int]:
    """Cria um dataset CVB sintético estratificado por beh_code."""
    if counts_per_beh_code is None:
        counts_per_beh_code = {
            "beh1": 40,
            "beh2": 30,
            "beh3": 25,
            "beh4": 20,
            "beh9": 7,
        }

    cvb_dir = root / "cvb"
    behavior_by_code = {
        "beh1": ["none", "walking", "walking"],
        "beh2": ["standing", "none"],
        "beh3": ["eating", "eating", "none"],
        "beh4": ["drinking"],
        "beh9": ["none", "none"],
    }

    total = 0
    for beh_code, count in counts_per_beh_code.items():
        behaviors = behavior_by_code.get(beh_code, ["standing"])
        for i in range(count):
            prefix = f"cam{(i % 3) + 1}_2024010{(i % 5) + 1}"
            clip_id = f"{prefix}_{beh_code}_{i:03d}"
            num_frames = 30 + (i % 4) * 5
            _write_cvb_clip(cvb_dir, clip_id, num_frames=num_frames, behaviors=behaviors)
            total += 1

    return cvb_dir, total


def test_generate_cvb_splits_schema_and_types(tmp_path: Path) -> None:
    cvb_dir, total = _create_synthetic_cvb(tmp_path)

    splits = generate_cvb_splits(cvb_dir, seed=42)

    assert set(splits.keys()) == {"train", "val", "test"}
    assert sum(len(df) for df in splits.values()) == total

    for split_name, df in splits.items():
        assert list(df.columns) == list(CVB_COLUMNS)
        assert list(df.index) == list(range(len(df)))
        assert df["clip_id"].is_monotonic_increasing
        assert set(df["split"].unique()) == {split_name}
        assert pd.api.types.is_integer_dtype(df["num_frames"])
        assert all(isinstance(v, str) for v in df["clip_id"])
        assert all(isinstance(v, str) for v in df["beh_code"])
        assert all(isinstance(v, str) for v in df["dominant_behavior"])
        assert all(isinstance(v, str) for v in df["recording_prefix"])
        assert all(isinstance(v, str) for v in df["split"])


def test_generate_cvb_splits_proportions_and_stratification(tmp_path: Path) -> None:
    counts_per_beh_code = {
        "beh1": 40,
        "beh2": 30,
        "beh3": 25,
        "beh4": 20,
        "beh9": 7,
    }
    cvb_dir, total = _create_synthetic_cvb(tmp_path, counts_per_beh_code=counts_per_beh_code)

    splits = generate_cvb_splits(cvb_dir, seed=42)

    assert len(splits["train"]) / total == pytest.approx(0.70, abs=0.02)
    assert len(splits["val"]) / total == pytest.approx(0.15, abs=0.02)
    assert len(splits["test"]) / total == pytest.approx(0.15, abs=0.02)

    for split_name in VALID_SPLITS:
        split_df = splits[split_name]
        assert set(split_df["beh_code"].unique()) == set(counts_per_beh_code.keys())

    for split_name in ("val", "test"):
        split_df = splits[split_name]
        split_counts = split_df["beh_code"].value_counts().to_dict()
        for beh_code, global_count in counts_per_beh_code.items():
            expected = (global_count / total) * len(split_df)
            assert abs(split_counts.get(beh_code, 0) - expected) <= 1.0 + 1e-9


def test_generate_cvb_splits_no_overlap_or_duplicates(tmp_path: Path) -> None:
    cvb_dir, total = _create_synthetic_cvb(tmp_path)

    splits = generate_cvb_splits(cvb_dir, seed=42)

    seen_clips: set[str] = set()
    for df in splits.values():
        assert df["clip_id"].is_unique
        clip_ids = set(df["clip_id"])
        assert seen_clips.isdisjoint(clip_ids)
        seen_clips.update(clip_ids)

    assert len(seen_clips) == total


def test_generate_cvb_splits_dominant_behavior_prefix_and_frames(tmp_path: Path) -> None:
    cvb_dir = tmp_path / "cvb_behaviors"
    clip_specs = [
        # (clip_id, num_frames, behaviors, expected_dominant, expected_prefix)
        ("recA_01_beh1_000", 12, ["none", "none", "walking"], "walking", "recA_01"),
        ("recA_02_beh1_001", 15, ["standing", "lying", "none"], "lying", "recA_02"),
        ("recB_01_beh1_002", 20, ["none", "none"], "none", "recB_01"),
        ("recB_02_beh1_003", 18, [], "none", "recB_02"),
        ("recC_01_beh1_004", 25, ["eating", "eating", "standing"], "eating", "recC_01"),
        ("recC_02_beh1_005", 30, ["drinking", "none"], "drinking", "recC_02"),
        ("recD_01_beh1_006", 35, ["grazing"], "grazing", "recD_01"),
    ]
    for clip_id, num_frames, behaviors, _, _ in clip_specs:
        _write_cvb_clip(cvb_dir, clip_id, num_frames=num_frames, behaviors=behaviors)

    splits = generate_cvb_splits(cvb_dir, seed=42)
    combined = pd.concat(splits.values(), ignore_index=True).set_index("clip_id")

    for clip_id, num_frames, _, expected_dominant, expected_prefix in clip_specs:
        row = combined.loc[clip_id]
        assert row["beh_code"] == "beh1"
        assert row["dominant_behavior"] == expected_dominant
        assert int(row["num_frames"]) == num_frames
        assert row["recording_prefix"] == expected_prefix


def test_generate_cvb_splits_determinism_and_seed_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import data.splits as splits_module

    cvb_dir_a, _ = _create_synthetic_cvb(tmp_path / "cvb_a")
    cvb_dir_b, _ = _create_synthetic_cvb(tmp_path / "cvb_b")

    called_seeds: list[int] = []
    real_set_seed = splits_module.set_seed

    def spy_set_seed(seed: int = 42) -> None:
        called_seeds.append(seed)
        real_set_seed(seed)

    monkeypatch.setattr(splits_module, "set_seed", spy_set_seed)

    first = generate_cvb_splits(cvb_dir_a, seed=42)
    second = generate_cvb_splits(cvb_dir_b, seed=42)

    assert called_seeds == [42, 42]
    for split_name in VALID_SPLITS:
        pd.testing.assert_frame_equal(first[split_name], second[split_name])


def test_generate_cvb_splits_missing_annotations_dir_raises_file_not_found(
    tmp_path: Path,
) -> None:
    empty_dir = tmp_path / "empty_cvb"
    empty_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        generate_cvb_splits(empty_dir, seed=42)


def test_generate_cvb_splits_missing_json_raises_value_error(tmp_path: Path) -> None:
    cvb_dir, _ = _create_synthetic_cvb(tmp_path, counts_per_beh_code={"beh1": 7})
    broken_clip_dir = cvb_dir / "annotations" / "cam1_beh1_broken"
    broken_clip_dir.mkdir(parents=True)

    with pytest.raises(ValueError, match="cam1_beh1_broken"):
        generate_cvb_splits(cvb_dir, seed=42)


def test_generate_cvb_splits_invalid_json_raises_value_error(tmp_path: Path) -> None:
    cvb_dir, _ = _create_synthetic_cvb(tmp_path, counts_per_beh_code={"beh1": 7})
    ann_file = (
        cvb_dir
        / "annotations"
        / "cam1_20240101_beh1_000"
        / "annotations"
        / "instances_default.json"
    )
    ann_file.write_text("{not-valid-json", encoding="utf-8")

    with pytest.raises(ValueError, match="cam1_20240101_beh1_000"):
        generate_cvb_splits(cvb_dir, seed=42)


def test_generate_cvb_splits_unparseable_beh_code_raises_value_error(tmp_path: Path) -> None:
    cvb_dir, _ = _create_synthetic_cvb(tmp_path, counts_per_beh_code={"beh1": 7})
    _write_cvb_clip(cvb_dir, "clip_sem_codigo", num_frames=10, behaviors=["walking"])

    with pytest.raises(ValueError, match="clip_sem_codigo"):
        generate_cvb_splits(cvb_dir, seed=42)


def test_generate_cvb_splits_empty_annotations_raises_value_error(tmp_path: Path) -> None:
    cvb_dir = tmp_path / "cvb_empty"
    (cvb_dir / "annotations").mkdir(parents=True)

    with pytest.raises(ValueError):
        generate_cvb_splits(cvb_dir, seed=42)
