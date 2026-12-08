from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from data.cvb_gt_index import (
    DEFAULT_GT_INDEX_PATH,
    GT_INDEX_COLUMNS,
    build_cvb_gt_index,
    clamp_coco_bbox_xyxy,
    export_cvb_gt_index,
    main,
    validate_cvb_gt_index,
)
from data.splits import CVB_COLUMNS, VALID_SPLITS, load_cvb_split


def _snapshot_tree(root: Path) -> dict[str, str]:
    """Retorna mapa determinístico caminho_relativo -> sha256 de todos os arquivos sob ``root``."""
    snapshot: dict[str, str] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        snapshot[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return snapshot


def _write_cvb_splits(
    splits_dir: Path,
    clips_by_split: dict[str, list[tuple[str, str]]],
) -> None:
    """Grava CSVs sintéticos ``cvb_{train,val,test}.csv`` no formato oficial."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split_name in VALID_SPLITS:
        rows = [
            {
                "clip_id": clip_id,
                "beh_code": beh_code,
                "dominant_behavior": "standing",
                "num_frames": 13,
                "recording_prefix": clip_id.split("_")[0],
                "split": split_name,
            }
            for clip_id, beh_code in clips_by_split[split_name]
        ]
        df = pd.DataFrame(rows, columns=list(CVB_COLUMNS))
        df.to_csv(splits_dir / f"cvb_{split_name}.csv", index=False, lineterminator="\n")


def _write_clip_coco(
    cvb_dir: Path,
    clip_id: str,
    images: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    categories: list[dict[str, Any]] | None = None,
) -> Path:
    """Grava ``annotations/<clip_id>/annotations/instances_default.json`` sintético."""
    if categories is None:
        categories = [
            {"id": 1, "name": "cow"},
            {"id": 2, "name": "person"},
        ]
    json_path = cvb_dir / "annotations" / clip_id / "annotations" / "instances_default.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return json_path


def _make_synthetic_cvb_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Cria dataset CVB sintético completo (train/val/test) e splits congelados em ``tmp_path``."""
    cvb_dir = tmp_path / "cvb_raw"
    splits_dir = tmp_path / "splits"

    clips_by_split = {
        "train": [("clip_train_b", "beh1"), ("clip_train_a", "beh2")],
        "val": [("clip_val_a", "beh1")],
        "test": [("clip_test_a", "beh2")],
    }
    _write_cvb_splits(splits_dir, clips_by_split)

    # 13 frames per clip -> stride=6 selects original 0-based indices 0, 6, 12
    # (img_00001, img_00007, img_00013).
    def _images_unsorted() -> list[dict[str, Any]]:
        imgs = [
            {
                "id": idx,
                "file_name": f"nested/img_{idx:05d}.jpg",
                "width": 1000,
                "height": 500,
            }
            for idx in range(1, 14)
        ]
        # Reverse order to verify deterministic sorting before stride selection.
        return list(reversed(imgs))

    # clip_train_a: normal box, hidden behavior, occluded=True, missing animal id,
    # non-cow category (must be ignored), clamping box, and degenerate box (must be dropped).
    _write_clip_coco(
        cvb_dir,
        "clip_train_a",
        _images_unsorted(),
        [
            {
                "id": 102,
                "image_id": 1,
                "category_id": 1,
                "bbox": [100.0, 50.0, 200.0, 100.0],
                "attributes": {
                    "track_id": 7,
                    "id": "cow_07",
                    "behavior": "eating",
                    "occluded": False,
                },
            },
            {
                "id": 101,
                "image_id": 1,
                "category_id": 1,
                "bbox": [-20.0, 450.0, 120.0, 100.0],  # clamped to [0, 450, 100, 500]
                "attributes": {
                    "track_id": 3,
                    "behavior": "hidden",
                    "occluded": True,
                },
            },
            {
                "id": 103,
                "image_id": 1,
                "category_id": 2,  # non-cow category -> ignored
                "bbox": [10.0, 10.0, 50.0, 50.0],
                "attributes": {
                    "track_id": 99,
                    "id": "person_1",
                    "behavior": "walking",
                    "occluded": False,
                },
            },
            {
                "id": 104,
                "image_id": 7,
                "category_id": 1,
                "bbox": [200.0, 100.0, 0.0, 80.0],  # degenerate w=0 -> dropped
                "attributes": {
                    "track_id": 4,
                    "id": "cow_04",
                    "behavior": "standing",
                    "occluded": False,
                },
            },
            {
                "id": 105,
                "image_id": 7,
                "category_id": 1,
                "bbox": [1100.0, 100.0, 50.0, 50.0],  # fully outside -> x2 <= x1 -> dropped
                "attributes": {
                    "track_id": 5,
                    "id": "cow_05",
                    "behavior": "standing",
                    "occluded": False,
                },
            },
            {
                "id": 106,
                "image_id": 13,
                "category_id": 1,
                "bbox": [300.0, 100.0, 400.0, 200.0],
                "attributes": {
                    "track_id": 7,
                    "id": "cow_07",
                    "behavior": "lying",
                    "occluded": False,
                },
            },
            {
                # Frame index 2 (image_id=3) is not selected when stride=6 -> must not appear
                "id": 107,
                "image_id": 3,
                "category_id": 1,
                "bbox": [100.0, 100.0, 100.0, 100.0],
                "attributes": {
                    "track_id": 7,
                    "id": "cow_07",
                    "behavior": "standing",
                    "occluded": False,
                },
            },
        ],
    )

    _write_clip_coco(
        cvb_dir,
        "clip_train_b",
        _images_unsorted(),
        [
            {
                "id": 201,
                "image_id": 1,
                "category_id": 1,
                "bbox": [50.0, 25.0, 150.0, 75.0],
                "attributes": {
                    "track_id": 1,
                    "id": "cow_01",
                    "behavior": "standing",
                    "occluded": False,
                },
            },
        ],
    )

    _write_clip_coco(
        cvb_dir,
        "clip_val_a",
        _images_unsorted(),
        [
            {
                "id": 301,
                "image_id": 7,
                "category_id": 1,
                "bbox": [0.0, 0.0, 500.0, 250.0],
                "attributes": {
                    "track_id": 2,
                    "id": "cow_02",
                    "behavior": "drinking",
                    "occluded": False,
                },
            },
        ],
    )

    _write_clip_coco(
        cvb_dir,
        "clip_test_a",
        _images_unsorted(),
        [
            {
                "id": 401,
                "image_id": 13,
                "category_id": 1,
                "bbox": [500.0, 250.0, 500.0, 250.0],
                "attributes": {
                    "track_id": 8,
                    "id": "cow_08",
                    "behavior": "walking",
                    "occluded": True,
                },
            },
        ],
    )

    return cvb_dir, splits_dir


def test_public_constants_match_contract() -> None:
    assert GT_INDEX_COLUMNS == (
        "clip_id",
        "split",
        "frame_idx",
        "frame_stem",
        "ann_id",
        "gt_track_id",
        "gt_animal_id",
        "behavior",
        "occluded",
        "x1_norm",
        "y1_norm",
        "x2_norm",
        "y2_norm",
    )
    assert len(GT_INDEX_COLUMNS) == 13
    assert DEFAULT_GT_INDEX_PATH == Path("dados/derived/cvb_gt_5fps.parquet")


def test_clamp_coco_bbox_xyxy_handles_valid_clamped_and_degenerate_boxes() -> None:
    # In-bounds box
    coords = clamp_coco_bbox_xyxy([100.0, 50.0, 200.0, 100.0], 1000, 500)
    assert coords == pytest.approx((0.1, 0.1, 0.3, 0.3))

    # Extrapolating all borders: x < 0, y < 0, x + w > width, y + h > height
    clamped_coords = clamp_coco_bbox_xyxy([-50.0, -10.0, 1200.0, 600.0], 1000, 500)
    assert clamped_coords == pytest.approx((0.0, 0.0, 1.0, 1.0))

    # Extrapolating left and bottom edges
    partial_clamped = clamp_coco_bbox_xyxy([-20.0, 450.0, 120.0, 100.0], 1000, 500)
    assert partial_clamped == pytest.approx((0.0, 0.9, 0.1, 1.0))

    # Degenerate boxes -> None
    assert clamp_coco_bbox_xyxy([10.0, 10.0, 0.0, 50.0], 1000, 500) is None
    assert clamp_coco_bbox_xyxy([10.0, 10.0, 50.0, -5.0], 1000, 500) is None
    assert clamp_coco_bbox_xyxy([1050.0, 10.0, 50.0, 50.0], 1000, 500) is None
    assert clamp_coco_bbox_xyxy([-100.0, 10.0, 50.0, 50.0], 1000, 500) is None

    # Invalid inputs -> ValueError
    with pytest.raises(ValueError):
        clamp_coco_bbox_xyxy([1.0, 2.0, 3.0], 1000, 500)
    with pytest.raises(ValueError):
        clamp_coco_bbox_xyxy([float("nan"), 0.0, 10.0, 10.0], 1000, 500)
    with pytest.raises(ValueError):
        clamp_coco_bbox_xyxy([0.0, 0.0, 10.0, 10.0], 0, 500)


def test_export_cvb_gt_index_schema_hidden_order_parity_and_readonly(tmp_path: Path) -> None:
    cvb_dir, splits_dir = _make_synthetic_cvb_fixture(tmp_path)
    output_path = tmp_path / "derived" / "cvb_gt_5fps.parquet"
    before_snapshot = _snapshot_tree(cvb_dir)

    summary = export_cvb_gt_index(cvb_dir, output_path, splits_dir=splits_dir, stride=6)

    assert output_path.is_file()
    assert _snapshot_tree(cvb_dir) == before_snapshot

    df = pd.read_parquet(output_path)
    assert tuple(df.columns) == GT_INDEX_COLUMNS
    assert len(df) == 6
    assert list(df.index) == list(range(len(df)))

    # Deterministic dtypes
    assert df["frame_idx"].dtype == np.int32
    assert df["ann_id"].dtype == np.int64
    assert df["gt_track_id"].dtype == np.int32
    assert df["occluded"].dtype == np.bool_
    for col in ("x1_norm", "y1_norm", "x2_norm", "y2_norm"):
        assert df[col].dtype == np.float32
    for col in ("clip_id", "split", "frame_stem", "gt_animal_id", "behavior"):
        assert pd.api.types.is_string_dtype(df[col])

    # Deterministic ordering: split (train, val, test), clip_id, frame_idx, ann_id
    observed_keys = list(
        zip(
            df["split"].tolist(),
            df["clip_id"].tolist(),
            df["frame_idx"].tolist(),
            df["ann_id"].tolist(),
            strict=True,
        )
    )
    assert observed_keys == [
        ("train", "clip_train_a", 0, 101),
        ("train", "clip_train_a", 0, 102),
        ("train", "clip_train_a", 12, 106),
        ("train", "clip_train_b", 0, 201),
        ("val", "clip_val_a", 6, 301),
        ("test", "clip_test_a", 12, 401),
    ]

    # Hidden behavior, clamping, occluded, and missing gt_animal_id preserved on row 0 (ann_id=101)
    hidden_row = df.iloc[0]
    assert hidden_row["behavior"] == "hidden"
    assert bool(hidden_row["occluded"]) is True
    assert hidden_row["gt_animal_id"] == ""
    assert hidden_row["frame_stem"] == "img_00001"
    assert hidden_row["x1_norm"] == pytest.approx(0.0)
    assert hidden_row["y1_norm"] == pytest.approx(0.9)
    assert hidden_row["x2_norm"] == pytest.approx(0.1)
    assert hidden_row["y2_norm"] == pytest.approx(1.0)

    # Parity with load_cvb_split()
    for split_name in VALID_SPLITS:
        expected_clips = set(load_cvb_split(split_name, splits_dir=splits_dir)["clip_id"])
        observed_clips = set(df.loc[df["split"] == split_name, "clip_id"])
        assert observed_clips == expected_clips

    assert summary["total_rows"] == 6
    assert summary["clips_by_split"] == {"train": 2, "val": 1, "test": 1}
    assert summary["behaviors"]["hidden"] == 1


def test_export_cvb_gt_index_rejects_output_inside_cvb_dir(tmp_path: Path) -> None:
    cvb_dir, splits_dir = _make_synthetic_cvb_fixture(tmp_path)

    with pytest.raises(ValueError, match="cvb_dir"):
        export_cvb_gt_index(
            cvb_dir,
            cvb_dir / "cvb_gt_5fps.parquet",
            splits_dir=splits_dir,
        )


def test_validate_cvb_gt_index_accepts_valid_and_rejects_violations(tmp_path: Path) -> None:
    cvb_dir, splits_dir = _make_synthetic_cvb_fixture(tmp_path)
    df = build_cvb_gt_index(cvb_dir, splits_dir=splits_dir, stride=6)

    # Valid DataFrame passes
    summary = validate_cvb_gt_index(df, splits_dir=splits_dir)
    assert summary["total_rows"] == 6
    assert summary["clips_by_split"] == {"train": 2, "val": 1, "test": 1}

    # Valid Parquet path passes
    pq_path = tmp_path / "valid.parquet"
    df.to_parquet(pq_path, index=False, engine="pyarrow")
    assert validate_cvb_gt_index(pq_path, splits_dir=splits_dir)["total_rows"] == 6

    # 1. Missing required column
    with pytest.raises(ValueError, match="colunas"):
        validate_cvb_gt_index(df.drop(columns=["behavior"]), splits_dir=splits_dir)

    # 2. clip_id leakage across splits
    leaked = df.copy()
    extra_row = leaked.iloc[[0]].copy()
    extra_row["split"] = "val"
    leaked = pd.concat([leaked, extra_row], ignore_index=True)
    with pytest.raises(ValueError, match="vazamento|split"):
        validate_cvb_gt_index(leaked, splits_dir=splits_dir)

    # 3. Coordinate outside [0, 1]
    out_of_bounds = df.copy()
    out_of_bounds.loc[0, "x2_norm"] = np.float32(1.05)
    with pytest.raises(ValueError, match="x2_norm|coordenadas|\\[0"):
        validate_cvb_gt_index(out_of_bounds, splits_dir=splits_dir)

    # 4. Degenerate coordinate x2_norm <= x1_norm
    inverted = df.copy()
    inverted.loc[0, "x1_norm"] = np.float32(0.5)
    inverted.loc[0, "x2_norm"] = np.float32(0.5)
    with pytest.raises(ValueError, match="x2_norm|x1_norm"):
        validate_cvb_gt_index(inverted, splits_dir=splits_dir)

    # 5. Empty or null behavior
    empty_beh = df.copy()
    empty_beh.loc[0, "behavior"] = "   "
    with pytest.raises(ValueError, match="behavior"):
        validate_cvb_gt_index(empty_beh, splits_dir=splits_dir)

    null_beh = df.copy()
    null_beh["behavior"] = null_beh["behavior"].astype(object)
    null_beh.loc[0, "behavior"] = None
    with pytest.raises(ValueError, match="behavior"):
        validate_cvb_gt_index(null_beh, splits_dir=splits_dir)

    # 6. Null gt_track_id
    null_track = df.copy()
    null_track["gt_track_id"] = null_track["gt_track_id"].astype(object)
    null_track.loc[0, "gt_track_id"] = None
    with pytest.raises(ValueError, match="gt_track_id"):
        validate_cvb_gt_index(null_track, splits_dir=splits_dir)


def test_cli_main_generates_parquet_and_returns_zero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cvb_dir, splits_dir = _make_synthetic_cvb_fixture(tmp_path)
    output_path = tmp_path / "out" / "cvb_gt_5fps.parquet"
    summary_path = tmp_path / "out" / "summary.json"

    exit_code = main(
        [
            "--cvb-dir",
            str(cvb_dir),
            "--splits-dir",
            str(splits_dir),
            "--output",
            str(output_path),
            "--stride",
            "6",
            "--summary-out",
            str(summary_path),
        ]
    )

    assert exit_code == 0
    assert output_path.is_file()
    assert summary_path.is_file()

    captured = capsys.readouterr()
    stdout_payload = json.loads(captured.out)
    file_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert stdout_payload["total_rows"] == 6
    assert validate_cvb_gt_index(output_path, splits_dir=splits_dir)["total_rows"] == 6
