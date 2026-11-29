import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from data.splits import (
    CVB_COLUMNS,
    DEFAULT_SEED,
    DEFAULT_SPLITS_DIR,
    FBSI_COLUMNS,
    FBSI_EXPECTED_SCORES,
    VALID_SPLITS,
    generate_cvb_splits,
    generate_fbsi_splits,
    load_cvb_split,
    load_fbsi_split,
    main,
    save_splits,
    validate_cvb_splits,
    validate_fbsi_splits,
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


def test_default_splits_dir_points_to_data_splits() -> None:
    import data.splits as splits_module

    expected = Path(splits_module.__file__).resolve().parent / "splits"
    assert DEFAULT_SPLITS_DIR == expected


def test_save_splits_writes_lf_utf8_no_bom_sorted_csvs_and_metadata(tmp_path: Path) -> None:
    fbsi_dir, fbsi_total = _create_synthetic_fbsi(tmp_path)
    cvb_dir, cvb_total = _create_synthetic_cvb(tmp_path)
    fbsi_splits = generate_fbsi_splits(fbsi_dir, seed=42)
    cvb_splits = generate_cvb_splits(cvb_dir, seed=42)

    # Desordena propositalmente para confirmar que save_splits garante ordenação determinística
    unsorted_fbsi = {k: v.iloc[::-1].reset_index(drop=True) for k, v in fbsi_splits.items()}
    unsorted_cvb = {k: v.iloc[::-1].reset_index(drop=True) for k, v in cvb_splits.items()}

    out_dir = tmp_path / "saved_splits"
    metadata = save_splits(unsorted_fbsi, unsorted_cvb, output_dir=out_dir, seed=42)

    expected_files = {
        "fbsi_train.csv",
        "fbsi_val.csv",
        "fbsi_test.csv",
        "cvb_train.csv",
        "cvb_val.csv",
        "cvb_test.csv",
        "splits_metadata.json",
    }
    assert {p.name for p in out_dir.iterdir()} == expected_files

    for filename in expected_files:
        raw = (out_dir / filename).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM encontrado em {filename}"
        assert b"\r\n" not in raw, f"CRLF encontrado em {filename}"
        assert raw.endswith(b"\n"), f"Sem newline final em {filename}"
        raw.decode("utf-8")

    meta_path = out_dir / "splits_metadata.json"
    meta_on_disk = json.loads(meta_path.read_text(encoding="utf-8"))
    assert metadata == meta_on_disk
    assert meta_on_disk["seed"] == 42
    assert meta_on_disk["target_ratios"] == {"train": 0.70, "val": 0.15, "test": 0.15}

    forbidden_timestamp_keys = {"timestamp", "created_at", "generated_at", "date", "datetime"}
    assert forbidden_timestamp_keys.isdisjoint(meta_on_disk.keys())

    fbsi_meta = meta_on_disk["datasets"]["fbsi"]
    assert fbsi_meta["total"] == fbsi_total
    assert fbsi_meta["stratify_by"] == "score"
    for split_name in VALID_SPLITS:
        split_info = fbsi_meta["splits"][split_name]
        csv_name = f"fbsi_{split_name}.csv"
        csv_path = out_dir / csv_name
        assert split_info["file"] == csv_name
        assert split_info["count"] == len(fbsi_splits[split_name])
        assert split_info["sha256"] == hashlib.sha256(csv_path.read_bytes()).hexdigest()
        expected_class_counts = {
            str(score): int(cnt)
            for score, cnt in fbsi_splits[split_name]["score"].value_counts().items()
        }
        assert split_info["class_counts"] == expected_class_counts
        saved_df = pd.read_csv(csv_path, dtype={"name_id": str})
        assert list(saved_df.columns) == list(FBSI_COLUMNS)
        assert saved_df["name_id"].is_monotonic_increasing

    cvb_meta = meta_on_disk["datasets"]["cvb"]
    assert cvb_meta["total"] == cvb_total
    assert cvb_meta["stratify_by"] == "beh_code"
    for split_name in VALID_SPLITS:
        split_info = cvb_meta["splits"][split_name]
        csv_name = f"cvb_{split_name}.csv"
        csv_path = out_dir / csv_name
        assert split_info["file"] == csv_name
        assert split_info["count"] == len(cvb_splits[split_name])
        assert split_info["sha256"] == hashlib.sha256(csv_path.read_bytes()).hexdigest()
        expected_class_counts = {
            str(beh): int(cnt)
            for beh, cnt in cvb_splits[split_name]["beh_code"].value_counts().items()
        }
        assert split_info["class_counts"] == expected_class_counts
        saved_df = pd.read_csv(csv_path, dtype={"clip_id": str})
        assert list(saved_df.columns) == list(CVB_COLUMNS)
        assert saved_df["clip_id"].is_monotonic_increasing


def test_save_splits_invalid_split_keys_raises_value_error(tmp_path: Path) -> None:
    fbsi_dir, _ = _create_synthetic_fbsi(tmp_path)
    cvb_dir, _ = _create_synthetic_cvb(tmp_path)
    fbsi_splits = generate_fbsi_splits(fbsi_dir, seed=42)
    cvb_splits = generate_cvb_splits(cvb_dir, seed=42)

    missing_key_fbsi = {"train": fbsi_splits["train"], "val": fbsi_splits["val"]}
    with pytest.raises(ValueError):
        save_splits(missing_key_fbsi, cvb_splits, output_dir=tmp_path / "out1", seed=42)

    extra_key_cvb = {**cvb_splits, "dev": cvb_splits["val"]}
    with pytest.raises(ValueError):
        save_splits(fbsi_splits, extra_key_cvb, output_dir=tmp_path / "out2", seed=42)


def test_save_splits_rerun_is_byte_identical(tmp_path: Path) -> None:
    fbsi_dir, _ = _create_synthetic_fbsi(tmp_path)
    cvb_dir, _ = _create_synthetic_cvb(tmp_path)
    fbsi_splits = generate_fbsi_splits(fbsi_dir, seed=42)
    cvb_splits = generate_cvb_splits(cvb_dir, seed=42)

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    save_splits(fbsi_splits, cvb_splits, output_dir=out_a, seed=42)
    save_splits(fbsi_splits, cvb_splits, output_dir=out_b, seed=42)

    for filename in (
        "fbsi_train.csv",
        "fbsi_val.csv",
        "fbsi_test.csv",
        "cvb_train.csv",
        "cvb_val.csv",
        "cvb_test.csv",
        "splits_metadata.json",
    ):
        assert (out_a / filename).read_bytes() == (out_b / filename).read_bytes()


def test_load_fbsi_and_cvb_split_roundtrip_and_dtypes(tmp_path: Path) -> None:
    fbsi_dir, _ = _create_synthetic_fbsi(tmp_path)
    cvb_dir, _ = _create_synthetic_cvb(tmp_path)
    fbsi_splits = generate_fbsi_splits(fbsi_dir, seed=42)
    cvb_splits = generate_cvb_splits(cvb_dir, seed=42)

    out_dir = tmp_path / "splits"
    save_splits(fbsi_splits, cvb_splits, output_dir=out_dir, seed=42)

    for split_name in VALID_SPLITS:
        loaded_fbsi = load_fbsi_split(split_name, splits_dir=out_dir)
        assert list(loaded_fbsi.columns) == list(FBSI_COLUMNS)
        assert pd.api.types.is_float_dtype(loaded_fbsi["score"])
        assert pd.api.types.is_integer_dtype(loaded_fbsi["farm"])
        for col in ("name_id", "image_path", "adjustment", "split"):
            assert all(isinstance(v, str) for v in loaded_fbsi[col])
        pd.testing.assert_frame_equal(loaded_fbsi, fbsi_splits[split_name])

        loaded_cvb = load_cvb_split(split_name, splits_dir=out_dir)
        assert list(loaded_cvb.columns) == list(CVB_COLUMNS)
        assert pd.api.types.is_integer_dtype(loaded_cvb["num_frames"])
        for col in ("clip_id", "beh_code", "dominant_behavior", "recording_prefix", "split"):
            assert all(isinstance(v, str) for v in loaded_cvb[col])
        pd.testing.assert_frame_equal(loaded_cvb, cvb_splits[split_name])


@pytest.mark.parametrize("bad_split", ["dev", "all", "", "TRAIN"])
def test_load_splits_invalid_split_name_raises_value_error(tmp_path: Path, bad_split: str) -> None:
    with pytest.raises(ValueError):
        load_fbsi_split(bad_split, splits_dir=tmp_path)
    with pytest.raises(ValueError):
        load_cvb_split(bad_split, splits_dir=tmp_path)


def test_load_splits_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    empty_dir = tmp_path / "missing_splits"
    empty_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        load_fbsi_split("train", splits_dir=empty_dir)
    with pytest.raises(FileNotFoundError):
        load_cvb_split("test", splits_dir=empty_dir)


def test_cli_main_generates_byte_identical_outputs(tmp_path: Path) -> None:
    fbsi_dir, _ = _create_synthetic_fbsi(tmp_path)
    cvb_dir, _ = _create_synthetic_cvb(tmp_path)
    out_a = tmp_path / "cli_a"
    out_b = tmp_path / "cli_b"

    rc_a = main(
        [
            "--fbsi-dir",
            str(fbsi_dir),
            "--cvb-dir",
            str(cvb_dir),
            "--output-dir",
            str(out_a),
            "--seed",
            "42",
        ]
    )
    rc_b = main(
        [
            "--fbsi-dir",
            str(fbsi_dir),
            "--cvb-dir",
            str(cvb_dir),
            "--output-dir",
            str(out_b),
            "--seed",
            "42",
        ]
    )

    assert rc_a == 0
    assert rc_b == 0

    for filename in (
        "fbsi_train.csv",
        "fbsi_val.csv",
        "fbsi_test.csv",
        "cvb_train.csv",
        "cvb_val.csv",
        "cvb_test.csv",
        "splits_metadata.json",
    ):
        assert (out_a / filename).is_file()
        assert (out_a / filename).read_bytes() == (out_b / filename).read_bytes()


def _build_valid_fbsi_splits(
    counts: dict[str, int] | None = None,
) -> dict[str, pd.DataFrame]:
    """Constrói splits sintéticos válidos do FBSI em memória."""
    if counts is None:
        counts = {"train": 70, "val": 15, "test": 15}

    splits: dict[str, pd.DataFrame] = {}
    for split_name, count in counts.items():
        rows = [
            {
                "name_id": f"{split_name}_fbsi_{i:04d}",
                "image_path": f"dataset/Score 0/{split_name}_fbsi_{i:04d}.jpg",
                "score": FBSI_EXPECTED_SCORES[i % len(FBSI_EXPECTED_SCORES)],
                "farm": (i % 4) + 1,
                "adjustment": "keep",
                "split": split_name,
            }
            for i in range(count)
        ]
        splits[split_name] = pd.DataFrame(rows, columns=list(FBSI_COLUMNS))
    return splits


def _build_valid_cvb_splits(
    counts: dict[str, int] | None = None,
) -> dict[str, pd.DataFrame]:
    """Constrói splits sintéticos válidos do CVB em memória."""
    if counts is None:
        counts = {"train": 70, "val": 15, "test": 15}

    beh_codes = ("beh1", "beh2", "beh3", "beh4", "beh9")
    splits: dict[str, pd.DataFrame] = {}
    for split_name, count in counts.items():
        rows = [
            {
                "clip_id": f"cam1_20240101_{beh_codes[i % len(beh_codes)]}_{split_name}_{i:04d}",
                "beh_code": beh_codes[i % len(beh_codes)],
                "dominant_behavior": "walking",
                "num_frames": 30,
                "recording_prefix": "cam1_20240101",
                "split": split_name,
            }
            for i in range(count)
        ]
        splits[split_name] = pd.DataFrame(rows, columns=list(CVB_COLUMNS))
    return splits


def test_validate_fbsi_splits_accepts_valid_and_generated_splits(tmp_path: Path) -> None:
    valid_splits = _build_valid_fbsi_splits()
    validate_fbsi_splits(valid_splits, expected_total=100)

    fbsi_dir, total = _create_synthetic_fbsi(tmp_path)
    generated = generate_fbsi_splits(fbsi_dir, seed=42)
    validate_fbsi_splits(generated, expected_total=total)


@pytest.mark.parametrize(
    ("source_split", "target_split"),
    [("train", "val"), ("train", "test"), ("val", "test")],
)
def test_validate_fbsi_splits_detects_name_id_overlap(
    source_split: str,
    target_split: str,
) -> None:
    splits = _build_valid_fbsi_splits()
    leaked_id = str(splits[source_split].iloc[0]["name_id"])
    splits[target_split].loc[0, "name_id"] = leaked_id

    with pytest.raises(ValueError, match=leaked_id):
        validate_fbsi_splits(splits, expected_total=100)


def test_validate_fbsi_splits_detects_image_path_overlap() -> None:
    splits = _build_valid_fbsi_splits()
    leaked_path = str(splits["train"].iloc[0]["image_path"])
    splits["test"].loc[0, "name_id"] = "distinct_name_id_999"
    splits["test"].loc[0, "image_path"] = leaked_path

    with pytest.raises(ValueError, match=leaked_path):
        validate_fbsi_splits(splits, expected_total=100)


def test_validate_fbsi_splits_detects_within_split_duplicates() -> None:
    splits_dup_id = _build_valid_fbsi_splits()
    dup_id = str(splits_dup_id["train"].iloc[0]["name_id"])
    splits_dup_id["train"].loc[1, "name_id"] = dup_id

    with pytest.raises(ValueError, match=dup_id):
        validate_fbsi_splits(splits_dup_id, expected_total=100)

    splits_dup_path = _build_valid_fbsi_splits()
    dup_path = str(splits_dup_path["val"].iloc[0]["image_path"])
    splits_dup_path["val"].loc[1, "image_path"] = dup_path

    with pytest.raises(ValueError, match=dup_path):
        validate_fbsi_splits(splits_dup_path, expected_total=100)


@pytest.mark.parametrize(
    "bad_path",
    [
        r"dataset\Score 0\train_fbsi_0000.jpg",
        "/dataset/Score 0/train_fbsi_0000.jpg",
        "C:/dataset/Score 0/train_fbsi_0000.jpg",
    ],
)
def test_validate_fbsi_splits_detects_non_posix_image_paths(bad_path: str) -> None:
    splits = _build_valid_fbsi_splits()
    splits["train"].loc[0, "image_path"] = bad_path

    with pytest.raises(ValueError) as exc_info:
        validate_fbsi_splits(splits, expected_total=100)

    assert bad_path in str(exc_info.value)


def test_validate_fbsi_splits_detects_wrong_expected_total() -> None:
    splits = _build_valid_fbsi_splits()

    with pytest.raises(ValueError, match="101"):
        validate_fbsi_splits(splits, expected_total=101)


def test_validate_fbsi_splits_detects_skewed_proportions() -> None:
    skewed_splits = _build_valid_fbsi_splits({"train": 180, "val": 10, "test": 10})

    with pytest.raises(ValueError):
        validate_fbsi_splits(skewed_splits, expected_total=200)


def test_validate_fbsi_splits_detects_missing_score_stratum_in_test() -> None:
    splits = _build_valid_fbsi_splits()
    splits["test"].loc[splits["test"]["score"] == 4.0, "score"] = 0.0

    with pytest.raises(ValueError, match="4.0"):
        validate_fbsi_splits(splits, expected_total=100)

    # Também valida quando expected_scores=None (união dos scores observados)
    with pytest.raises(ValueError, match="4.0"):
        validate_fbsi_splits(splits, expected_total=100, expected_scores=None)


def test_validate_fbsi_splits_detects_structural_and_split_column_errors() -> None:
    splits_missing_key = _build_valid_fbsi_splits()
    del splits_missing_key["test"]
    with pytest.raises(ValueError):
        validate_fbsi_splits(splits_missing_key)

    splits_empty = _build_valid_fbsi_splits()
    splits_empty["val"] = splits_empty["val"].iloc[0:0]
    with pytest.raises(ValueError):
        validate_fbsi_splits(splits_empty)

    splits_missing_col = _build_valid_fbsi_splits()
    splits_missing_col["train"] = splits_missing_col["train"].drop(columns=["image_path"])
    with pytest.raises(ValueError):
        validate_fbsi_splits(splits_missing_col)

    splits_bad_label = _build_valid_fbsi_splits()
    splits_bad_label["train"].loc[0, "split"] = "val"
    with pytest.raises(ValueError):
        validate_fbsi_splits(splits_bad_label)


def test_validate_cvb_splits_accepts_valid_and_generated_splits(tmp_path: Path) -> None:
    valid_splits = _build_valid_cvb_splits()
    validate_cvb_splits(valid_splits, expected_total=100)

    cvb_dir, total = _create_synthetic_cvb(tmp_path)
    generated = generate_cvb_splits(cvb_dir, seed=42)
    validate_cvb_splits(generated, expected_total=total)


@pytest.mark.parametrize(
    ("source_split", "target_split"),
    [("train", "val"), ("train", "test"), ("val", "test")],
)
def test_validate_cvb_splits_detects_clip_id_overlap(
    source_split: str,
    target_split: str,
) -> None:
    splits = _build_valid_cvb_splits()
    leaked_clip = str(splits[source_split].iloc[0]["clip_id"])
    splits[target_split].loc[0, "clip_id"] = leaked_clip

    with pytest.raises(ValueError, match=leaked_clip):
        validate_cvb_splits(splits, expected_total=100)


def test_validate_cvb_splits_detects_within_split_duplicate_clip_id() -> None:
    splits = _build_valid_cvb_splits()
    dup_clip = str(splits["train"].iloc[0]["clip_id"])
    splits["train"].loc[1, "clip_id"] = dup_clip

    with pytest.raises(ValueError, match=dup_clip):
        validate_cvb_splits(splits, expected_total=100)


def test_validate_cvb_splits_detects_wrong_expected_total() -> None:
    splits = _build_valid_cvb_splits()

    with pytest.raises(ValueError, match="99"):
        validate_cvb_splits(splits, expected_total=99)


def test_validate_cvb_splits_detects_skewed_proportions() -> None:
    skewed_splits = _build_valid_cvb_splits({"train": 180, "val": 10, "test": 10})

    with pytest.raises(ValueError):
        validate_cvb_splits(skewed_splits, expected_total=200)


@pytest.mark.parametrize("target_split", ["val", "test"])
def test_validate_cvb_splits_detects_missing_beh_code_stratum(target_split: str) -> None:
    splits = _build_valid_cvb_splits()
    splits[target_split].loc[splits[target_split]["beh_code"] == "beh9", "beh_code"] = "beh1"

    with pytest.raises(ValueError, match="beh9"):
        validate_cvb_splits(splits, expected_total=100)

    with pytest.raises(ValueError, match="beh10"):
        validate_cvb_splits(
            _build_valid_cvb_splits(),
            expected_total=100,
            expected_beh_codes=("beh1", "beh2", "beh3", "beh4", "beh9", "beh10"),
        )


def test_validate_cvb_splits_detects_structural_and_split_column_errors() -> None:
    splits_missing_key = _build_valid_cvb_splits()
    del splits_missing_key["val"]
    with pytest.raises(ValueError):
        validate_cvb_splits(splits_missing_key)

    splits_empty = _build_valid_cvb_splits()
    splits_empty["test"] = splits_empty["test"].iloc[0:0]
    with pytest.raises(ValueError):
        validate_cvb_splits(splits_empty)

    splits_missing_col = _build_valid_cvb_splits()
    splits_missing_col["train"] = splits_missing_col["train"].drop(columns=["beh_code"])
    with pytest.raises(ValueError):
        validate_cvb_splits(splits_missing_col)

    splits_bad_label = _build_valid_cvb_splits()
    splits_bad_label["val"].loc[0, "split"] = "test"
    with pytest.raises(ValueError):
        validate_cvb_splits(splits_bad_label)


def test_cli_main_validates_before_saving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import data.splits as splits_module

    fbsi_dir, _ = _create_synthetic_fbsi(tmp_path)
    cvb_dir, _ = _create_synthetic_cvb(tmp_path)
    out_dir = tmp_path / "cli_invalid"

    broken_fbsi = _build_valid_fbsi_splits()
    leaked_id = str(broken_fbsi["train"].iloc[0]["name_id"])
    broken_fbsi["test"].loc[0, "name_id"] = leaked_id

    monkeypatch.setattr(
        splits_module, "generate_fbsi_splits", lambda *_args, **_kwargs: broken_fbsi
    )

    with pytest.raises(ValueError, match=leaked_id):
        main(
            [
                "--fbsi-dir",
                str(fbsi_dir),
                "--cvb-dir",
                str(cvb_dir),
                "--output-dir",
                str(out_dir),
                "--seed",
                "42",
            ]
        )

    assert not out_dir.exists()


def test_cli_subprocess_smoke_on_synthetic_fixtures(tmp_path: Path) -> None:
    fbsi_dir, fbsi_total = _create_synthetic_fbsi(tmp_path)
    cvb_dir, cvb_total = _create_synthetic_cvb(tmp_path)
    out_dir = tmp_path / "subprocess_splits"
    repo_root = Path(__file__).resolve().parent.parent

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "data.splits",
            "--fbsi-dir",
            str(fbsi_dir),
            "--cvb-dir",
            str(cvb_dir),
            "--output-dir",
            str(out_dir),
            "--seed",
            "42",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert result.returncode == 0, f"stderr={result.stderr}\nstdout={result.stdout}"

    expected_files = (
        "fbsi_train.csv",
        "fbsi_val.csv",
        "fbsi_test.csv",
        "cvb_train.csv",
        "cvb_val.csv",
        "cvb_test.csv",
        "splits_metadata.json",
    )
    for filename in expected_files:
        assert (out_dir / filename).is_file()

    fbsi_splits = {split: load_fbsi_split(split, splits_dir=out_dir) for split in VALID_SPLITS}
    cvb_splits = {split: load_cvb_split(split, splits_dir=out_dir) for split in VALID_SPLITS}
    validate_fbsi_splits(fbsi_splits, expected_total=fbsi_total)
    validate_cvb_splits(cvb_splits, expected_total=cvb_total)

    meta = json.loads((out_dir / "splits_metadata.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 42
    assert meta["datasets"]["fbsi"]["total"] == fbsi_total
    assert meta["datasets"]["cvb"]["total"] == cvb_total


def test_versioned_fbsi_splits_valid_and_stratified() -> None:
    fbsi_splits = {split: load_fbsi_split(split) for split in VALID_SPLITS}
    validate_fbsi_splits(fbsi_splits, expected_total=1511)

    global_counts = (
        pd.concat(fbsi_splits.values(), ignore_index=True)["score"].value_counts().to_dict()
    )
    total = sum(len(df) for df in fbsi_splits.values())
    assert total == 1511

    for split_name in VALID_SPLITS:
        split_df = fbsi_splits[split_name]
        assert set(split_df["score"].unique()) == set(FBSI_EXPECTED_SCORES)
        for rel_path in split_df["image_path"]:
            assert "\\" not in rel_path
            assert not Path(rel_path).is_absolute()
            assert rel_path.startswith("dataset/")

    for split_name in ("val", "test"):
        split_df = fbsi_splits[split_name]
        split_counts = split_df["score"].value_counts().to_dict()
        for score in FBSI_EXPECTED_SCORES:
            expected = (global_counts[score] / total) * len(split_df)
            assert abs(split_counts.get(score, 0) - expected) <= 1.0 + 1e-9


def test_versioned_cvb_splits_valid_and_all_strata_present() -> None:
    expected_beh_codes = [f"beh{i}" for i in range(1, 10)]
    cvb_splits = {split: load_cvb_split(split) for split in VALID_SPLITS}
    validate_cvb_splits(
        cvb_splits,
        expected_total=502,
        expected_beh_codes=expected_beh_codes,
    )

    for split_name in VALID_SPLITS:
        assert set(cvb_splits[split_name]["beh_code"].unique()) == set(expected_beh_codes)


def test_versioned_splits_metadata_and_file_encoding() -> None:
    versioned_files = (
        "fbsi_train.csv",
        "fbsi_val.csv",
        "fbsi_test.csv",
        "cvb_train.csv",
        "cvb_val.csv",
        "cvb_test.csv",
        "splits_metadata.json",
    )

    for filename in versioned_files:
        file_path = DEFAULT_SPLITS_DIR / filename
        assert file_path.is_file(), f"Arquivo versionado ausente: {file_path}"
        raw = file_path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM encontrado em {filename}"
        assert b"\r\n" not in raw, f"CRLF encontrado em {filename}"
        assert raw.endswith(b"\n"), f"Sem newline final em {filename}"
        raw.decode("utf-8")

    meta_path = DEFAULT_SPLITS_DIR / "splits_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["seed"] == 42
    assert meta["datasets"]["fbsi"]["total"] == 1511
    assert meta["datasets"]["cvb"]["total"] == 502

    for dataset_name in ("fbsi", "cvb"):
        splits_meta = meta["datasets"][dataset_name]["splits"]
        assert set(splits_meta.keys()) == set(VALID_SPLITS)
        for split_name in VALID_SPLITS:
            split_info = splits_meta[split_name]
            expected_csv_name = f"{dataset_name}_{split_name}.csv"
            assert split_info["file"] == expected_csv_name
            csv_bytes = (DEFAULT_SPLITS_DIR / expected_csv_name).read_bytes()
            actual_sha256 = hashlib.sha256(csv_bytes).hexdigest()
            assert split_info["sha256"] == actual_sha256
