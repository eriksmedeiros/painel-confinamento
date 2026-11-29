from pathlib import Path

import pandas as pd
import pytest

from data.splits import (
    DEFAULT_SEED,
    FBSI_COLUMNS,
    FBSI_EXPECTED_SCORES,
    VALID_SPLITS,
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
