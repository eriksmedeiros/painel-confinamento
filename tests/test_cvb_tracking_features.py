from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from PIL import Image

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
from models.cattle_tracker import (
    DEFAULT_CROP_PADDING,
    DEFAULT_FEATURE_BACKBONE,
    DEFAULT_IMAGE_SIZE,
    TRACKS_PARQUET_COLUMNS,
    VALID_EXTRACTION_MODES,
    CattleFeatureExtractor,
    FrameRecord,
    GtMatch,
    TrackedDetection,
    UltralyticsClipTracker,
    compute_iou_matrix,
    crop_with_padding,
    evaluate_track_consistency,
    group_frames_by_clip,
    match_detections_to_gt,
    parse_flat_frame_stem,
    render_track_consistency_samples,
    reset_tracker_state,
    select_dominant_behavior,
    track_clip,
    track_clip_bytetrack,
    track_clip_frame_fallback,
    track_clip_native,
)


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


# ---------------------------------------------------------------------------
# Task 3 — models/cattle_tracker.py (Parte 1: 3.1 & 3.2)
# ---------------------------------------------------------------------------


def test_parse_flat_frame_stem_valid_and_invalid() -> None:
    assert parse_flat_frame_stem("clip_a__img_00001.jpg") == ("clip_a", "img_00001")
    assert parse_flat_frame_stem(Path("images/val/clip_b__img_00007.jpeg")) == (
        "clip_b",
        "img_00007",
    )
    # Multiple "__" in clip_id: rsplit on last "__"
    assert parse_flat_frame_stem("rec_1__sub__img_00013.png") == (
        "rec_1__sub",
        "img_00013",
    )

    for bad_name in (
        "no_separator.jpg",
        "__img_00001.jpg",
        "clip_a__.jpg",
        "   __img_00001.jpg",
        "clip_a__   .jpg",
        "",
    ):
        with pytest.raises(ValueError):
            parse_flat_frame_stem(bad_name)


def test_group_frames_by_clip_from_sequence_directory_and_duplicates(tmp_path: Path) -> None:
    # Sequence input in scrambled order across multiple clips
    paths = [
        Path("images/val/clip_b__img_00013.jpg"),
        Path("images/val/clip_a__img_00445.png"),
        Path("images/val/clip_a__img_00001.jpg"),
        Path("images/val/clip_b__img_00001.jpeg"),
        Path("images/val/clip_a__img_00007.jpg"),
    ]
    grouped = group_frames_by_clip(paths)

    assert list(grouped.keys()) == ["clip_a", "clip_b"]
    assert grouped["clip_a"] == [
        FrameRecord(
            clip_id="clip_a",
            frame_stem="img_00001",
            image_path=Path("images/val/clip_a__img_00001.jpg"),
            seq_idx=0,
        ),
        FrameRecord(
            clip_id="clip_a",
            frame_stem="img_00007",
            image_path=Path("images/val/clip_a__img_00007.jpg"),
            seq_idx=1,
        ),
        FrameRecord(
            clip_id="clip_a",
            frame_stem="img_00445",
            image_path=Path("images/val/clip_a__img_00445.png"),
            seq_idx=2,
        ),
    ]
    assert [r.frame_stem for r in grouped["clip_b"]] == ["img_00001", "img_00013"]
    assert [r.seq_idx for r in grouped["clip_b"]] == [0, 1]

    # Directory input: ignores non-image files
    val_dir = tmp_path / "images" / "val"
    val_dir.mkdir(parents=True)
    (val_dir / "clip_z__img_00007.jpg").write_bytes(b"fake")
    (val_dir / "clip_z__img_00001.JPG").write_bytes(b"fake")
    (val_dir / "clip_a__img_00001.png").write_bytes(b"fake")
    (val_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    grouped_dir = group_frames_by_clip(val_dir)
    assert list(grouped_dir.keys()) == ["clip_a", "clip_z"]
    assert [r.frame_stem for r in grouped_dir["clip_z"]] == ["img_00001", "img_00007"]
    assert [r.seq_idx for r in grouped_dir["clip_z"]] == [0, 1]

    # Duplicate frame_stem inside same clip -> ValueError
    with pytest.raises(ValueError, match="duplicado"):
        group_frames_by_clip(
            [
                Path("images/val/clip_a__img_00001.jpg"),
                Path("images/val/clip_a__img_00001.png"),
            ]
        )


def test_compute_iou_matrix_exact_partial_degenerate_and_empty() -> None:
    boxes_a = np.array(
        [
            [0.0, 0.0, 0.5, 0.5],  # valid
            [0.6, 0.6, 0.9, 0.9],  # disjoint from box 0
            [0.2, 0.2, 0.2, 0.5],  # degenerate (zero width)
        ],
        dtype=np.float64,
    )
    boxes_b = np.array(
        [
            [0.0, 0.0, 0.5, 0.5],  # identical to a[0]
            [0.25, 0.25, 0.75, 0.75],  # overlap a[0]: inter=0.0625, union=0.4375 -> 1/7
            [0.5, 0.5, 0.3, 0.8],  # degenerate (x2 < x1)
        ],
        dtype=np.float64,
    )

    iou = compute_iou_matrix(boxes_a, boxes_b)
    assert iou.shape == (3, 3)
    assert iou.dtype == np.float64
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(1.0 / 7.0)
    assert iou[0, 2] == pytest.approx(0.0)
    assert iou[1, 0] == pytest.approx(0.0)
    assert iou[2, 0] == pytest.approx(0.0)
    assert iou[2, 1] == pytest.approx(0.0)
    assert iou[2, 2] == pytest.approx(0.0)

    # Empty inputs
    empty = np.empty((0, 4), dtype=np.float64)
    assert compute_iou_matrix(empty, boxes_b).shape == (0, 3)
    assert compute_iou_matrix(boxes_a, empty).shape == (3, 0)
    assert compute_iou_matrix(empty, empty).shape == (0, 0)

    # Invalid shape
    with pytest.raises(ValueError):
        compute_iou_matrix(np.zeros((2, 3)), boxes_b)


def test_match_detections_to_gt_greedy_one_to_one_ties_and_unmatched() -> None:
    gt_df = pd.DataFrame(
        [
            {
                "gt_track_id": 10,
                "behavior": "eating",
                "x1_norm": 0.0,
                "y1_norm": 0.0,
                "x2_norm": 0.4,
                "y2_norm": 0.4,
            },
            {
                "gt_track_id": 20,
                "behavior": "lying",
                "x1_norm": 0.5,
                "y1_norm": 0.5,
                "x2_norm": 0.9,
                "y2_norm": 0.9,
            },
        ]
    )

    # det 0 overlaps gt 0 with IoU < det 1; det 1 matches gt 0 perfectly;
    # det 2 is far away (IoU = 0.0)
    det_boxes = np.array(
        [
            [0.05, 0.0, 0.45, 0.4],  # overlaps gt 0 (~0.78), loses to det 1 (1.0)
            [0.0, 0.0, 0.4, 0.4],  # exact match to gt 0 (IoU = 1.0)
            [0.92, 0.92, 1.0, 1.0],  # no overlap
            [0.5, 0.5, 0.85, 0.85],  # overlaps gt 1: area=0.1225 / 0.16 = 0.765625
        ],
        dtype=np.float64,
    )

    matches = match_detections_to_gt(det_boxes, gt_df, iou_threshold=0.50)
    assert len(matches) == 4
    # det 0 lost gt 0 to det 1 and cannot reuse gt 0
    assert matches[0] == GtMatch(gt_track_id=-1, gt_behavior=None, match_iou=0.0, gt_row_idx=None)
    assert matches[1].gt_track_id == 10
    assert matches[1].gt_behavior == "eating"
    assert matches[1].match_iou == pytest.approx(1.0)
    assert matches[1].gt_row_idx == 0
    assert matches[2] == GtMatch(gt_track_id=-1, gt_behavior=None, match_iou=0.0, gt_row_idx=None)
    assert matches[3].gt_track_id == 20
    assert matches[3].gt_behavior == "lying"
    assert matches[3].match_iou == pytest.approx(0.1225 / 0.16)
    assert matches[3].gt_row_idx == 1

    # Deterministic tie-breaking: identical boxes -> (0 -> 0), (1 -> 1)
    tied_gt = pd.DataFrame(
        [
            {
                "gt_track_id": 100,
                "behavior": "standing",
                "x1_norm": 0.1,
                "y1_norm": 0.1,
                "x2_norm": 0.5,
                "y2_norm": 0.5,
            },
            {
                "gt_track_id": 200,
                "behavior": "walking",
                "x1_norm": 0.1,
                "y1_norm": 0.1,
                "x2_norm": 0.5,
                "y2_norm": 0.5,
            },
        ]
    )
    tied_dets = np.array([[0.1, 0.1, 0.5, 0.5], [0.1, 0.1, 0.5, 0.5]])
    tied_matches = match_detections_to_gt(tied_dets, tied_gt, iou_threshold=0.50)
    assert [m.gt_track_id for m in tied_matches] == [100, 200]
    assert [m.gt_row_idx for m in tied_matches] == [0, 1]

    # Empty dets / empty gt
    assert match_detections_to_gt([], gt_df) == []
    empty_gt = gt_df.iloc[0:0]
    assert match_detections_to_gt(det_boxes[:2], empty_gt) == [
        GtMatch(gt_track_id=-1, gt_behavior=None, match_iou=0.0, gt_row_idx=None),
        GtMatch(gt_track_id=-1, gt_behavior=None, match_iou=0.0, gt_row_idx=None),
    ]

    # Invalid iou_threshold
    for bad_thr in (0.0, -0.5, 1.01):
        with pytest.raises(ValueError):
            match_detections_to_gt(det_boxes, gt_df, iou_threshold=bad_thr)


def test_evaluate_track_consistency_metrics_and_edge_cases() -> None:
    # Scenario on val split:
    # clip_1:
    #   track 1: frames 0, 6 -> gt 10, gt 10 (length 2, majority=2)
    #   track 2: frames 12, 18, 24 -> gt 10, gt 20, gt 20 (length 3, majority=2)
    #   unmatched det on track 3: frame 0 -> gt -1, match_iou 0.0 (length 1)
    #   invalid track_id -1: frame 6 -> ignored from track metrics
    #
    # For gt 10 in clip_1: frames 0 (t1), 6 (t1), 12 (t2) -> 2 distinct tracks, 1 ID switch
    # For gt 20 in clip_1: frames 18 (t2), 24 (t2) -> 1 distinct track, 0 ID switches
    tracks_df = pd.DataFrame(
        [
            {
                "clip_id": "clip_1",
                "split": "val",
                "frame_idx": 0,
                "frame_stem": "img_00001",
                "track_id": 1,
                "gt_track_id": 10,
                "match_iou": 0.85,
            },
            {
                "clip_id": "clip_1",
                "split": "val",
                "frame_idx": 6,
                "frame_stem": "img_00007",
                "track_id": 1,
                "gt_track_id": 10,
                "match_iou": 0.80,
            },
            {
                "clip_id": "clip_1",
                "split": "val",
                "frame_idx": 12,
                "frame_stem": "img_00013",
                "track_id": 2,
                "gt_track_id": 10,
                "match_iou": 0.75,
            },
            {
                "clip_id": "clip_1",
                "split": "val",
                "frame_idx": 18,
                "frame_stem": "img_00019",
                "track_id": 2,
                "gt_track_id": 20,
                "match_iou": 0.90,
            },
            {
                "clip_id": "clip_1",
                "split": "val",
                "frame_idx": 24,
                "frame_stem": "img_00025",
                "track_id": 2,
                "gt_track_id": 20,
                "match_iou": 0.88,
            },
            {
                "clip_id": "clip_1",
                "split": "val",
                "frame_idx": 0,
                "frame_stem": "img_00001",
                "track_id": 3,
                "gt_track_id": -1,
                "match_iou": 0.0,
            },
            {
                "clip_id": "clip_1",
                "split": "val",
                "frame_idx": 6,
                "frame_stem": "img_00007",
                "track_id": -1,
                "gt_track_id": -1,
                "match_iou": 0.0,
            },
        ]
    )

    gt_df = pd.DataFrame(
        [
            {"clip_id": "clip_1", "split": "val", "frame_stem": "img_00001", "gt_track_id": 10},
            {"clip_id": "clip_1", "split": "val", "frame_stem": "img_00007", "gt_track_id": 10},
            {"clip_id": "clip_1", "split": "val", "frame_stem": "img_00013", "gt_track_id": 10},
            {"clip_id": "clip_1", "split": "val", "frame_stem": "img_00019", "gt_track_id": 20},
            {"clip_id": "clip_1", "split": "val", "frame_stem": "img_00025", "gt_track_id": 20},
            # One missed GT row -> coverage = 5 / 6
            {"clip_id": "clip_1", "split": "val", "frame_stem": "img_00031", "gt_track_id": 20},
        ]
    )

    metrics = evaluate_track_consistency(tracks_df, gt_df=gt_df)
    assert metrics["num_clips"] == 1
    assert metrics["num_detections"] == 7
    assert metrics["num_tracks"] == 3  # tracks 1, 2, 3 (track -1 ignored)
    assert metrics["track_length_mean"] == pytest.approx(2.0)  # (2 + 3 + 1) / 3
    assert metrics["track_length_median"] == pytest.approx(2.0)
    assert metrics["track_length_min"] == 1
    assert metrics["track_length_max"] == 3
    assert metrics["gt_match_rate"] == pytest.approx(5.0 / 7.0)
    assert metrics["track_purity"] == pytest.approx((2 + 2) / 5.0)  # 0.8
    assert metrics["fragmentation"] == pytest.approx((2 + 1) / 2.0)  # 1.5
    assert metrics["id_switches"] == 1
    assert metrics["gt_coverage_rate"] == pytest.approx(5.0 / 6.0)

    # Without gt_df -> gt_coverage_rate is None
    metrics_no_gt = evaluate_track_consistency(tracks_df, gt_df=None)
    assert metrics_no_gt["gt_coverage_rate"] is None

    # Empty tracks_df -> safe zero values
    empty_metrics = evaluate_track_consistency(tracks_df.iloc[0:0], gt_df=None)
    assert empty_metrics == {
        "num_clips": 0,
        "num_detections": 0,
        "num_tracks": 0,
        "track_length_mean": 0.0,
        "track_length_median": 0.0,
        "track_length_min": 0,
        "track_length_max": 0,
        "gt_match_rate": 0.0,
        "track_purity": 0.0,
        "fragmentation": 0.0,
        "id_switches": 0,
        "gt_coverage_rate": None,
    }

    # Multi-clip isolation: identical track_id/gt_track_id across different clips stay separate
    multi_clip = pd.DataFrame(
        [
            {
                "clip_id": "clip_a",
                "split": "val",
                "frame_idx": 0,
                "frame_stem": "img_00001",
                "track_id": 1,
                "gt_track_id": 10,
                "match_iou": 0.9,
            },
            {
                "clip_id": "clip_b",
                "split": "val",
                "frame_idx": 0,
                "frame_stem": "img_00001",
                "track_id": 1,
                "gt_track_id": 10,
                "match_iou": 0.9,
            },
        ]
    )
    multi_metrics = evaluate_track_consistency(multi_clip, gt_df=None)
    assert multi_metrics["num_clips"] == 2
    assert multi_metrics["num_tracks"] == 2
    assert multi_metrics["track_length_mean"] == pytest.approx(1.0)
    assert multi_metrics["track_purity"] == pytest.approx(1.0)
    assert multi_metrics["fragmentation"] == pytest.approx(1.0)
    assert multi_metrics["id_switches"] == 0


def test_evaluate_track_consistency_enforces_rnf02_split_guard() -> None:
    base_track = pd.DataFrame(
        [
            {
                "clip_id": "clip_1",
                "split": "val",
                "frame_idx": 0,
                "frame_stem": "img_00001",
                "track_id": 1,
                "gt_track_id": 10,
                "match_iou": 0.9,
            }
        ]
    )
    test_track = base_track.assign(split="test")
    train_track = base_track.assign(split="train")
    test_gt = pd.DataFrame(
        [{"clip_id": "clip_1", "split": "test", "frame_stem": "img_00001", "gt_track_id": 10}]
    )

    # split == "test" in tracks_df -> ValueError
    with pytest.raises(ValueError, match="test|split|RNF02"):
        evaluate_track_consistency(test_track)

    # split == "train" outside default allowed_splits=("val",) -> ValueError
    with pytest.raises(ValueError, match="split"):
        evaluate_track_consistency(train_track)

    # split == "test" in gt_df -> ValueError
    with pytest.raises(ValueError, match="test|split|RNF02"):
        evaluate_track_consistency(base_track, gt_df=test_gt)

    # Even if someone passes "test" in allowed_splits, RNF02 forbids test split here
    with pytest.raises(ValueError, match="test|RNF02"):
        evaluate_track_consistency(test_track, allowed_splits=("val", "test"))


# ---------------------------------------------------------------------------
# Task 4 — models/cattle_tracker.py (Parte 2: 3.3, 3.4 & 3.5)
# ---------------------------------------------------------------------------


def _make_rgb_image(
    width: int = 160, height: int = 120, color: tuple[int, int, int] = (80, 120, 60)
) -> Image.Image:
    """Cria imagem RGB sintética determinística para testes em CPU."""
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    arr[:10, :10] = np.array(color, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_task4_public_constants_match_contract() -> None:
    assert VALID_EXTRACTION_MODES == ("bytetrack", "native", "frame_fallback")
    assert TRACKS_PARQUET_COLUMNS == (
        "clip_id",
        "split",
        "frame_idx",
        "frame_stem",
        "track_id",
        "x1_norm",
        "y1_norm",
        "x2_norm",
        "y2_norm",
        "cx",
        "cy",
        "w",
        "h",
        "conf",
        "feature_row_idx",
        "gt_track_id",
        "gt_behavior",
        "match_iou",
        "extraction_mode",
    )
    assert DEFAULT_FEATURE_BACKBONE == "resnet18"
    assert DEFAULT_CROP_PADDING == pytest.approx(0.10)
    assert DEFAULT_IMAGE_SIZE == 224


def test_crop_with_padding_clamping_and_non_empty() -> None:
    image = _make_rgb_image(width=100, height=80)

    # Interior box: [20, 20, 60, 40] -> w=40, h=20 -> pad_x=4, pad_y=2 -> [16, 18, 64, 42] => 48x24
    interior = crop_with_padding(image, (0.2, 0.25, 0.6, 0.5), padding=0.10)
    assert interior.mode == "RGB"
    assert interior.size == (48, 24)

    # Edge box touching borders: must clamp strictly to [0, W] x [0, H]
    border = crop_with_padding(image, (0.0, 0.0, 0.5, 0.5), padding=0.25)
    assert border.size[0] <= 100
    assert border.size[1] <= 80
    assert border.size == (63, 50)

    # Degenerate zero-area box at far corner -> still returns >= 1x1 crop
    tiny = crop_with_padding(image, (1.0, 1.0, 1.0, 1.0), padding=0.10)
    assert tiny.size[0] >= 1
    assert tiny.size[1] >= 1


def test_cattle_feature_extractor_crops_and_full_frame_contract() -> None:
    extractor = CattleFeatureExtractor(
        model_name="resnet18",
        pretrained=False,
        device="cpu",
        crop_padding=0.10,
        image_size=224,
        batch_size=2,
    )
    assert extractor.feature_dim == 512
    assert extractor.model.training is False
    assert all(not param.requires_grad for param in extractor.model.parameters())

    image = _make_rgb_image(width=200, height=150)

    # Empty boxes -> (0, 512) float16
    empty_feats = extractor.extract_crops(image, [])
    assert isinstance(empty_feats, np.ndarray)
    assert empty_feats.shape == (0, 512)
    assert empty_feats.dtype == np.float16

    # Multiple boxes (exceeding batch_size=2 to test batching) including edge box
    boxes = [
        (0.0, 0.0, 0.4, 0.4),
        (0.25, 0.25, 0.75, 0.75),
        (0.8, 0.8, 1.0, 1.0),
    ]
    crop_feats = extractor.extract_crops(image, boxes)
    assert isinstance(crop_feats, np.ndarray)
    assert crop_feats.shape == (3, 512)
    assert crop_feats.dtype == np.float16
    assert np.all(np.isfinite(crop_feats))

    # Full-frame fallback mode -> (1, 512) float16 with identical feature dimension D
    full_feats = extractor.extract_full_frame(image)
    assert isinstance(full_feats, np.ndarray)
    assert full_feats.shape == (1, 512)
    assert full_feats.dtype == np.float16
    assert np.all(np.isfinite(full_feats))
    assert full_feats.shape[1] == crop_feats.shape[1]


def test_select_dominant_behavior_rules() -> None:
    # Prioritizes informative behavior over hidden/none
    assert select_dominant_behavior(["hidden", "hidden", "eating"]) == "eating"
    assert select_dominant_behavior(["none", "None", "standing"]) == "standing"

    # Deterministic lexicographical tie-breaker
    assert select_dominant_behavior(["walking", "eating"]) == "eating"

    # Falls back to hidden/none only if no informative behaviors exist
    assert select_dominant_behavior(["hidden", "hidden"]) == "hidden"

    # Ignores None/empty and uses fallback when nothing remains
    assert select_dominant_behavior([None, "", "   "], fallback="lying") == "lying"
    assert select_dominant_behavior([], fallback=None) is None


class _StubBoxes:
    """Stub compatível com ``ultralytics.engine.results.Boxes``."""

    def __init__(
        self,
        xyxyn: np.ndarray,
        conf: np.ndarray,
        track_ids: np.ndarray,
    ) -> None:
        self.xyxyn = xyxyn
        self.conf = conf
        self.id = track_ids

    def __len__(self) -> int:
        return int(len(self.xyxyn))


class _StubResult:
    """Stub compatível com ``ultralytics.engine.results.Results``."""

    def __init__(self, boxes: _StubBoxes, orig_shape: tuple[int, int] = (120, 160)) -> None:
        self.boxes = boxes
        self.orig_shape = orig_shape


class _StubPredictor:
    """Stub de predictor com lista ``trackers`` para testar reset de estado."""

    def __init__(self) -> None:
        self.trackers: list[dict[str, Any]] = []


class _StubPersistentYoloModel:
    """Stub YOLO que mantém contador persistente de track IDs até ser resetado."""

    def __init__(self) -> None:
        self.predictor: _StubPredictor | None = None
        self.reset_calls: int = 0
        self.track_calls: list[dict[str, Any]] = []
        self._next_id: int = 1
        self._active_clip_ids: list[int] = []

    def reset_tracker(self) -> None:
        self.reset_calls += 1
        self._next_id = 1
        self._active_clip_ids = []
        if self.predictor is not None:
            self.predictor.trackers = []

    def track(
        self,
        source: str,
        *,
        persist: bool = False,
        tracker: str = "bytetrack.yaml",
        conf: float = 0.25,
        imgsz: int = 640,
        device: str | None = None,
        verbose: bool = False,
    ) -> list[_StubResult]:
        self.track_calls.append(
            {
                "source": source,
                "persist": persist,
                "tracker": tracker,
                "conf": conf,
                "imgsz": imgsz,
                "device": device,
                "verbose": verbose,
            }
        )
        if self.predictor is None:
            self.predictor = _StubPredictor()
        if not self.predictor.trackers:
            # First frame after reset: allocate fresh IDs starting from 1
            first_id = self._next_id
            second_id = self._next_id + 1
            self._next_id += 2
            self._active_clip_ids = [first_id, second_id]
            self.predictor.trackers.append({"ids": list(self._active_clip_ids)})
        elif persist:
            # Subsequent frame in same clip: reuse persistent IDs
            self._active_clip_ids = list(self.predictor.trackers[0]["ids"])
        else:
            first_id = self._next_id
            second_id = self._next_id + 1
            self._next_id += 2
            self._active_clip_ids = [first_id, second_id]

        boxes = _StubBoxes(
            xyxyn=np.array(
                [
                    [0.05, 0.10, 0.45, 0.50],
                    [0.55, 0.40, 0.95, 0.90],
                ],
                dtype=np.float32,
            ),
            conf=np.array([0.92, 0.85], dtype=np.float32),
            track_ids=np.array(self._active_clip_ids, dtype=np.float32),
        )
        return [_StubResult(boxes)]


def test_bytetrack_resets_tracker_state_across_clip_boundaries(tmp_path: Path) -> None:
    frames_a = [
        FrameRecord("clip_A", "img_00001", tmp_path / "clip_A__img_00001.jpg", 0),
        FrameRecord("clip_A", "img_00007", tmp_path / "clip_A__img_00007.jpg", 1),
    ]
    frames_b = [
        FrameRecord("clip_B", "img_00001", tmp_path / "clip_B__img_00001.jpg", 0),
        FrameRecord("clip_B", "img_00007", tmp_path / "clip_B__img_00007.jpg", 1),
    ]

    gt_a = pd.DataFrame(
        [
            {
                "clip_id": "clip_A",
                "frame_idx": 0,
                "frame_stem": "img_00001",
                "gt_track_id": 10,
                "behavior": "eating",
                "x1_norm": 0.05,
                "y1_norm": 0.10,
                "x2_norm": 0.45,
                "y2_norm": 0.50,
            },
            {
                "clip_id": "clip_A",
                "frame_idx": 6,
                "frame_stem": "img_00007",
                "gt_track_id": 10,
                "behavior": "eating",
                "x1_norm": 0.05,
                "y1_norm": 0.10,
                "x2_norm": 0.45,
                "y2_norm": 0.50,
            },
        ]
    )

    model = _StubPersistentYoloModel()
    tracker = UltralyticsClipTracker(model, tracker_config="bytetrack.yaml", conf=0.30, imgsz=640)

    dets_a = tracker.track_clip("clip_A", frames_a, clip_gt_df=gt_a)
    assert model.reset_calls == 1
    assert model.predictor is not None
    assert len(model.predictor.trackers) == 1

    # Simulate stale high ID in tracker state before clip_B to prove reset clears it
    model.predictor.trackers[0]["ids"] = [999, 1000]

    dets_b = track_clip(
        "clip_B",
        frames_b,
        mode="bytetrack",
        model=model,
        tracker_config="bytetrack.yaml",
        conf=0.30,
    )
    assert model.reset_calls == 2
    assert len(dets_a) == 4
    assert len(dets_b) == 4

    # All calls used persist=True
    assert all(call["persist"] is True for call in model.track_calls)

    # IDs in clip_B started fresh (1, 2) and did NOT inherit 999/1000 from clip_A
    assert {d.track_id for d in dets_a} == {1, 2}
    assert {d.track_id for d in dets_b} == {1, 2}
    assert all(d.extraction_mode == "bytetrack" for d in dets_a + dets_b)

    # GT matching worked for box 0 in clip_A, unmatched for box 1
    assert dets_a[0].gt_track_id == 10
    assert dets_a[0].gt_behavior == "eating"
    assert dets_a[0].match_iou == pytest.approx(1.0)
    assert dets_a[0].frame_idx == 0
    assert dets_a[1].gt_track_id == -1
    assert dets_a[1].gt_behavior is None
    assert dets_a[1].match_iou == pytest.approx(0.0)
    assert dets_a[2].frame_idx == 6

    # Direct reset_tracker_state clears predictor even on plain object without reset_tracker()
    class _PlainModel:
        def __init__(self) -> None:
            self.predictor = _StubPredictor()
            self.predictor.trackers.append({"state": "stale"})

    plain = _PlainModel()
    reset_tracker_state(plain)
    assert plain.predictor is None

    # Invalid mode rejected
    with pytest.raises(ValueError, match="mode|modo"):
        track_clip("clip_A", frames_a, mode="unknown_mode")

    # Missing model in bytetrack mode rejected
    with pytest.raises(ValueError, match="model"):
        track_clip_bytetrack("clip_A", frames_a, model=None)


def test_track_clip_native_preserves_gt_contract(tmp_path: Path) -> None:
    frames = [
        FrameRecord("clip_val", "img_00001", tmp_path / "clip_val__img_00001.jpg", 0),
        FrameRecord("clip_val", "img_00007", tmp_path / "clip_val__img_00007.jpg", 1),
    ]
    gt_df = pd.DataFrame(
        [
            {
                "clip_id": "clip_val",
                "frame_idx": 0,
                "frame_stem": "img_00001",
                "gt_track_id": 7,
                "behavior": "drinking",
                "x1_norm": 0.1,
                "y1_norm": 0.2,
                "x2_norm": 0.5,
                "y2_norm": 0.8,
            },
            {
                "clip_id": "clip_val",
                "frame_idx": 6,
                "frame_stem": "img_00007",
                "gt_track_id": 7,
                "behavior": "standing",
                "x1_norm": 0.15,
                "y1_norm": 0.25,
                "x2_norm": 0.55,
                "y2_norm": 0.85,
            },
            # Different clip_id row must be ignored
            {
                "clip_id": "other_clip",
                "frame_idx": 0,
                "frame_stem": "img_00001",
                "gt_track_id": 99,
                "behavior": "walking",
                "x1_norm": 0.0,
                "y1_norm": 0.0,
                "x2_norm": 0.5,
                "y2_norm": 0.5,
            },
        ]
    )

    dets = track_clip("clip_val", frames, mode="native", clip_gt_df=gt_df)
    assert len(dets) == 2
    assert dets[0] == TrackedDetection(
        frame_idx=0,
        frame_stem="img_00001",
        track_id=7,
        x1_norm=pytest.approx(0.1),
        y1_norm=pytest.approx(0.2),
        x2_norm=pytest.approx(0.5),
        y2_norm=pytest.approx(0.8),
        conf=1.0,
        gt_track_id=7,
        gt_behavior="drinking",
        match_iou=1.0,
        extraction_mode="native",
    )
    assert dets[1].frame_idx == 6
    assert dets[1].track_id == 7
    assert dets[1].gt_behavior == "standing"
    assert dets[1].extraction_mode == "native"

    with pytest.raises(ValueError, match="clip_gt_df"):
        track_clip_native("clip_val", frames, clip_gt_df=None)  # type: ignore[arg-type]


def test_track_clip_frame_fallback_emits_one_record_per_frame_with_dominant_behavior(
    tmp_path: Path,
) -> None:
    frames = [
        FrameRecord("clip_fb", "img_00001", tmp_path / "clip_fb__img_00001.jpg", 0),
        FrameRecord("clip_fb", "img_00007", tmp_path / "clip_fb__img_00007.jpg", 1),
        FrameRecord("clip_fb", "img_00013", tmp_path / "clip_fb__img_00013.jpg", 2),
    ]
    # img_00001: eating x2, standing x1 -> dominant "eating"
    # img_00007: lying x1, hidden x2 -> dominant "lying" (ignores hidden when informative exists)
    # img_00013: no GT rows -> fallback to clip dominant ("eating", 2 vs lying 1 vs standing 1)
    gt_df = pd.DataFrame(
        [
            {"clip_id": "clip_fb", "frame_idx": 0, "frame_stem": "img_00001", "behavior": "eating"},
            {"clip_id": "clip_fb", "frame_idx": 0, "frame_stem": "img_00001", "behavior": "eating"},
            {
                "clip_id": "clip_fb",
                "frame_idx": 0,
                "frame_stem": "img_00001",
                "behavior": "standing",
            },
            {"clip_id": "clip_fb", "frame_idx": 6, "frame_stem": "img_00007", "behavior": "hidden"},
            {"clip_id": "clip_fb", "frame_idx": 6, "frame_stem": "img_00007", "behavior": "hidden"},
            {"clip_id": "clip_fb", "frame_idx": 6, "frame_stem": "img_00007", "behavior": "lying"},
        ]
    )

    dets = track_clip("clip_fb", frames, mode="frame_fallback", clip_gt_df=gt_df)
    assert len(dets) == 3
    for det in dets:
        assert det.track_id == -1
        assert (det.x1_norm, det.y1_norm, det.x2_norm, det.y2_norm) == (0.0, 0.0, 1.0, 1.0)
        assert det.conf == 1.0
        assert det.gt_track_id == -1
        assert det.match_iou == 1.0
        assert det.extraction_mode == "frame_fallback"

    assert [d.gt_behavior for d in dets] == ["eating", "lying", "eating"]
    assert [d.frame_idx for d in dets] == [0, 6, 12]

    # Without any GT -> gt_behavior=None, match_iou=0.0
    dets_no_gt = track_clip_frame_fallback("clip_fb", frames, clip_gt_df=None)
    assert len(dets_no_gt) == 3
    assert all(d.gt_behavior is None and d.match_iou == 0.0 for d in dets_no_gt)


def test_frame_idx_monotonic_and_collision_free_on_empty_gt_frames(
    tmp_path: Path,
) -> None:
    # 8 frames with stride 6 (seq_idx 0..7); GT only on seq_idx=0 (0) and seq_idx=1 (6).
    # seq_idx=2..7 have no GT — notably seq_idx=6 must NOT collide with frame_idx=6.
    frames = [
        FrameRecord(
            "clip_gap",
            f"img_{1 + idx * 6:05d}",
            tmp_path / f"clip_gap__img_{1 + idx * 6:05d}.jpg",
            idx,
        )
        for idx in range(8)
    ]
    gt_df = pd.DataFrame(
        [
            {
                "clip_id": "clip_gap",
                "frame_idx": 0,
                "frame_stem": "img_00001",
                "gt_track_id": 1,
                "behavior": "eating",
                "x1_norm": 0.05,
                "y1_norm": 0.10,
                "x2_norm": 0.45,
                "y2_norm": 0.50,
            },
            {
                "clip_id": "clip_gap",
                "frame_idx": 6,
                "frame_stem": "img_00007",
                "gt_track_id": 1,
                "behavior": "standing",
                "x1_norm": 0.05,
                "y1_norm": 0.10,
                "x2_norm": 0.45,
                "y2_norm": 0.50,
            },
        ]
    )
    expected_indices = [0, 6, 12, 18, 24, 30, 36, 42]

    # 1) frame_fallback
    fb_dets = track_clip("clip_gap", frames, mode="frame_fallback", clip_gt_df=gt_df)
    fb_indices = [d.frame_idx for d in fb_dets]
    assert fb_indices == expected_indices
    assert len(set(fb_indices)) == len(expected_indices)
    assert all(fb_indices[i] < fb_indices[i + 1] for i in range(len(fb_indices) - 1))

    # 2) bytetrack (2 detections per frame -> per-frame unique frame_idx strictly increasing)
    bt_dets = track_clip(
        "clip_gap",
        frames,
        mode="bytetrack",
        clip_gt_df=gt_df,
        model=_StubPersistentYoloModel(),
    )
    assert len(bt_dets) == 16
    bt_per_frame = [bt_dets[2 * i].frame_idx for i in range(len(frames))]
    assert bt_per_frame == expected_indices
    assert all(bt_dets[2 * i].frame_idx == bt_dets[2 * i + 1].frame_idx for i in range(len(frames)))

    # 3) Single non-zero GT frame (seq_idx=0 empty, seq_idx=1 has frame_idx=6)
    gt_single_nonzero = gt_df.loc[gt_df["frame_stem"] == "img_00007"].copy()
    fb_single = track_clip(
        "clip_gap", frames[:4], mode="frame_fallback", clip_gt_df=gt_single_nonzero
    )
    assert [d.frame_idx for d in fb_single] == [0, 6, 12, 18]

    # 4) Offset GT clip (seq_idx=0 -> 10, seq_idx=2 -> 22; empty at seq_idx=1 and seq_idx=3)
    gt_offset = pd.DataFrame(
        [
            {
                "clip_id": "clip_gap",
                "frame_idx": 10,
                "frame_stem": "img_00001",
                "behavior": "eating",
            },
            {
                "clip_id": "clip_gap",
                "frame_idx": 22,
                "frame_stem": "img_00013",
                "behavior": "eating",
            },
        ]
    )
    fb_offset = track_clip("clip_gap", frames[:4], mode="frame_fallback", clip_gt_df=gt_offset)
    assert [d.frame_idx for d in fb_offset] == [10, 16, 22, 28]


def test_render_track_consistency_samples_generates_jpegs_and_guards_test_split(
    tmp_path: Path,
) -> None:
    images_dir = tmp_path / "images" / "val"
    output_dir = tmp_path / "samples"
    images_dir.mkdir(parents=True)

    rows: list[dict[str, Any]] = []
    for clip_id in ("clip_val_1", "clip_val_2"):
        for idx in range(6):
            stem = f"img_{idx + 1:05d}"
            img = _make_rgb_image(width=160, height=120, color=(20 * idx, 100, 180))
            img.save(images_dir / f"{clip_id}__{stem}.jpg", format="JPEG")
            rows.append(
                {
                    "clip_id": clip_id,
                    "split": "val",
                    "frame_idx": idx * 6,
                    "frame_stem": stem,
                    "track_id": 1,
                    "x1_norm": 0.1,
                    "y1_norm": 0.15,
                    "x2_norm": 0.45,
                    "y2_norm": 0.75,
                }
            )
            rows.append(
                {
                    "clip_id": clip_id,
                    "split": "val",
                    "frame_idx": idx * 6,
                    "frame_stem": stem,
                    "track_id": 2,
                    "x1_norm": 0.55,
                    "y1_norm": 0.2,
                    "x2_norm": 0.9,
                    "y2_norm": 0.85,
                }
            )

    tracks_df = pd.DataFrame(rows)
    generated = render_track_consistency_samples(
        tracks_df,
        images_dir,
        output_dir,
        max_clips=2,
        frames_per_clip=4,
    )

    assert len(generated) == 2
    assert [p.name for p in generated] == [
        "clip_val_1_tracking_sample.jpg",
        "clip_val_2_tracking_sample.jpg",
    ]
    for sample_path in generated:
        assert sample_path.is_file()
        assert sample_path.stat().st_size > 0
        with Image.open(sample_path) as sheet:
            assert sheet.format == "JPEG"
            # 2x2 grid of 160x120 tiles -> 320x240
            assert sheet.size == (320, 240)

    # RNF02 guard: reject split == "test"
    test_tracks = tracks_df.assign(split="test")
    with pytest.raises(ValueError, match="test|RNF02|split"):
        render_track_consistency_samples(test_tracks, images_dir, output_dir)

    # Reject split outside allowed_splits
    train_tracks = tracks_df.assign(split="train")
    with pytest.raises(ValueError, match="split"):
        render_track_consistency_samples(train_tracks, images_dir, output_dir)

    # Reject "test" even if passed in allowed_splits
    with pytest.raises(ValueError, match="test|RNF02"):
        render_track_consistency_samples(
            test_tracks,
            images_dir,
            output_dir,
            allowed_splits=("val", "test"),
        )


# ---------------------------------------------------------------------------
# Task 5 — train/train_yolo_cvb.py (4.1: Fine-tuning reprodutível YOLO no CVB)
# ---------------------------------------------------------------------------


def test_train_yolo_cvb_rejects_test_split_function_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from train.train_yolo_cvb import main as yolo_cli_main
    from train.train_yolo_cvb import train_yolo_cvb

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: cow\n", encoding="utf-8"
    )
    mlruns_dir = tmp_path / "mlruns"
    checkpoints_dir = tmp_path / "checkpoints"

    factory_called = False

    def _forbid_factory(model_name: str) -> Any:
        nonlocal factory_called
        factory_called = True
        raise AssertionError(f"model_factory não deveria ser chamado ({model_name})")

    with pytest.raises(ValueError, match="test|RNF02|val"):
        train_yolo_cvb(
            data_yaml,
            eval_split="test",
            project_dir=tmp_path / "runs",
            checkpoints_dir=checkpoints_dir,
            local_mlruns_dir=mlruns_dir,
            drive_mount=tmp_path / "no_drive",
            model_factory=_forbid_factory,
        )

    assert not factory_called
    assert not mlruns_dir.exists()

    with pytest.raises(ValueError, match="val|RNF02"):
        train_yolo_cvb(
            data_yaml,
            eval_split="train",
            project_dir=tmp_path / "runs",
            checkpoints_dir=checkpoints_dir,
            local_mlruns_dir=mlruns_dir,
            drive_mount=tmp_path / "no_drive",
            model_factory=_forbid_factory,
        )

    assert not factory_called
    assert not mlruns_dir.exists()

    with pytest.raises(ValueError, match="test|RNF02|val"):
        yolo_cli_main(
            [
                "--data-yaml",
                str(data_yaml),
                "--eval-split",
                "test",
                "--project-dir",
                str(tmp_path / "runs"),
                "--checkpoints-dir",
                str(checkpoints_dir),
                "--local-mlruns-dir",
                str(mlruns_dir),
            ]
        )

    assert not mlruns_dir.exists()


def test_train_yolo_cvb_end_to_end_mlflow_checkpoints_and_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("mlflow")
    from types import SimpleNamespace

    from train.tracking import EXPERIMENT_MODULO_B, load_runs_dataframe
    from train.train_yolo_cvb import (
        DEFAULT_CHECKPOINTS_SUBDIR,
        train_yolo_cvb,
    )

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    data_yaml = tmp_path / "cvb_yolo" / "data.yaml"
    data_yaml.parent.mkdir(parents=True)
    data_yaml.write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: cow\n",
        encoding="utf-8",
    )

    project_dir = tmp_path / "local_runs"
    checkpoints_dir = tmp_path / "checkpoints"
    mlruns_dir = tmp_path / "mlflow" / "mlruns"
    missing_drive = tmp_path / "drive_nao_montado"

    fake_best_bytes = b"fake-yolo-best-weights-v1"
    fake_last_bytes = b"fake-yolo-last-weights-v1"
    expected_sha256 = hashlib.sha256(fake_best_bytes).hexdigest()
    recorded_train_kwargs: dict[str, Any] = {}

    class _FakeYOLO:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def train(self, **kwargs: Any) -> Any:
            recorded_train_kwargs.update(kwargs)
            run_dir = Path(kwargs["project"]) / str(kwargs["name"])
            weights_dir = run_dir / "weights"
            weights_dir.mkdir(parents=True, exist_ok=True)
            (weights_dir / "best.pt").write_bytes(fake_best_bytes)
            (weights_dir / "last.pt").write_bytes(fake_last_bytes)
            return SimpleNamespace(
                save_dir=run_dir,
                results_dict={
                    "metrics/mAP50(B)": 0.9125,
                    "metrics/mAP50-95(B)": 0.684,
                    "metrics/precision(B)": 0.895,
                    "metrics/recall(B)": 0.871,
                },
                best_epoch=14,
            )

    summary = train_yolo_cvb(
        data_yaml,
        model="yolo11n.pt",
        epochs=3,
        imgsz=640,
        batch=8,
        patience=2,
        rect=True,
        seed=42,
        workers=0,
        eval_split="val",
        project_dir=project_dir,
        checkpoints_dir=checkpoints_dir,
        local_mlruns_dir=mlruns_dir,
        drive_mount=missing_drive,
        save_last=True,
        model_factory=_FakeYOLO,
    )

    # Verifica parâmetros repassados ao Ultralytics
    assert recorded_train_kwargs["data"] == str(data_yaml)
    assert recorded_train_kwargs["epochs"] == 3
    assert recorded_train_kwargs["imgsz"] == 640
    assert recorded_train_kwargs["batch"] == 8
    assert recorded_train_kwargs["patience"] == 2
    assert recorded_train_kwargs["rect"] is True
    assert recorded_train_kwargs["seed"] == 42

    # Verifica checkpoint copiado exclusivamente em checkpoints/modulo_b/
    expected_best = checkpoints_dir / DEFAULT_CHECKPOINTS_SUBDIR / "yolo_cvb_yolo11n_seed42_best.pt"
    expected_last = checkpoints_dir / DEFAULT_CHECKPOINTS_SUBDIR / "yolo_cvb_yolo11n_seed42_last.pt"
    expected_summary_path = (
        checkpoints_dir / DEFAULT_CHECKPOINTS_SUBDIR / "yolo_cvb_yolo11n_seed42_summary.json"
    )
    assert expected_best.is_file()
    assert expected_best.read_bytes() == fake_best_bytes
    assert expected_last.is_file()
    assert expected_last.read_bytes() == fake_last_bytes
    assert expected_summary_path.is_file()

    # Verifica resumo estruturado JSON (retorno e arquivo)
    required_keys = {
        "model",
        "seed",
        "eval_split",
        "imgsz",
        "epochs",
        "patience",
        "batch",
        "rect",
        "data_yaml",
        "best_checkpoint_path",
        "best_checkpoint_sha256",
        "val_mAP50",
        "val_mAP50_95",
        "val_precision",
        "val_recall",
        "best_epoch",
        "elapsed_seconds",
        "mlflow_tracking_uri",
        "mlflow_experiment",
        "mlflow_run_id",
    }
    assert required_keys.issubset(summary.keys())
    saved_summary = json.loads(expected_summary_path.read_text(encoding="utf-8"))
    assert saved_summary == summary
    assert summary["model"] == "yolo11n.pt"
    assert summary["seed"] == 42
    assert summary["eval_split"] == "val"
    assert summary["best_checkpoint_path"] == str(expected_best)
    assert summary["best_checkpoint_sha256"] == expected_sha256
    assert summary["val_mAP50"] == pytest.approx(0.9125)
    assert summary["val_mAP50_95"] == pytest.approx(0.684)
    assert summary["val_precision"] == pytest.approx(0.895)
    assert summary["val_recall"] == pytest.approx(0.871)
    assert summary["best_epoch"] == 14
    assert summary["mlflow_experiment"] == EXPERIMENT_MODULO_B
    assert summary["mlflow_run_id"]

    # Verifica run registrada no MLflow file store real
    runs_df = load_runs_dataframe(
        EXPERIMENT_MODULO_B,
        drive_mount=missing_drive,
        local_dir=mlruns_dir,
    )
    assert summary["mlflow_run_id"] in set(runs_df["run_id"])
    row = runs_df.loc[runs_df["run_id"] == summary["mlflow_run_id"]].iloc[0]
    assert row["tags.split"] == "val"
    assert row["tags.seed"] == "42"
    assert row["tags.best_checkpoint_sha256"] == expected_sha256
    assert float(row["metrics.val_mAP50"]) == pytest.approx(0.9125)
    assert float(row["metrics.val_mAP50_95"]) == pytest.approx(0.684)
    assert float(row["metrics.val_precision"]) == pytest.approx(0.895)
    assert float(row["metrics.val_recall"]) == pytest.approx(0.871)

    # ADR-0008: zero arquivos .pt em qualquer subdiretório de mlruns/
    pt_files_in_mlruns = list(mlruns_dir.rglob("*.pt"))
    assert pt_files_in_mlruns == []

    # Também suporta extração de métricas via results.box (sem results_dict)
    class _FakeYOLOBoxOnly:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def train(self, **kwargs: Any) -> Any:
            run_dir = Path(kwargs["project"]) / str(kwargs["name"])
            (run_dir / "weights").mkdir(parents=True, exist_ok=True)
            (run_dir / "weights" / "best.pt").write_bytes(b"box-only-weights")
            return SimpleNamespace(
                box=SimpleNamespace(map50=0.81, map=0.55, mp=0.84, mr=0.79),
            )

    custom_summary_out = tmp_path / "custom_summary.json"
    summary_box = train_yolo_cvb(
        data_yaml,
        model="yolo11s.pt",
        epochs=2,
        seed=7,
        project_dir=project_dir,
        checkpoints_dir=checkpoints_dir,
        local_mlruns_dir=mlruns_dir,
        drive_mount=missing_drive,
        summary_out=custom_summary_out,
        model_factory=_FakeYOLOBoxOnly,
    )
    assert summary_box["val_mAP50"] == pytest.approx(0.81)
    assert summary_box["val_mAP50_95"] == pytest.approx(0.55)
    assert summary_box["val_precision"] == pytest.approx(0.84)
    assert summary_box["val_recall"] == pytest.approx(0.79)
    assert custom_summary_out.is_file()
    assert list(mlruns_dir.rglob("*.pt")) == []


def test_train_yolo_cvb_rejects_missing_data_yaml_and_checkpoints_inside_mlruns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from train.train_yolo_cvb import train_yolo_cvb

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    missing_yaml = tmp_path / "nao_existe" / "data.yaml"
    mlruns_dir = tmp_path / "mlruns"

    with pytest.raises(FileNotFoundError, match="data.yaml|nao_existe"):
        train_yolo_cvb(
            missing_yaml,
            project_dir=tmp_path / "runs",
            checkpoints_dir=tmp_path / "checkpoints",
            local_mlruns_dir=mlruns_dir,
            drive_mount=tmp_path / "no_drive",
            model_factory=lambda _: None,
        )

    valid_yaml = tmp_path / "data.yaml"
    valid_yaml.write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: cow\n", encoding="utf-8"
    )

    # checkpoints_dir dentro de mlruns/ -> ValueError (ADR-0008)
    with pytest.raises(ValueError, match="mlruns|ADR-0008|checkpoints"):
        train_yolo_cvb(
            valid_yaml,
            project_dir=tmp_path / "runs",
            checkpoints_dir=mlruns_dir / "checkpoints",
            local_mlruns_dir=mlruns_dir,
            drive_mount=tmp_path / "no_drive",
            model_factory=lambda _: None,
        )

    # checkpoints_dir igual a mlruns/ -> ValueError (ADR-0008)
    with pytest.raises(ValueError, match="mlruns|ADR-0008|checkpoints"):
        train_yolo_cvb(
            valid_yaml,
            project_dir=tmp_path / "runs",
            checkpoints_dir=mlruns_dir,
            local_mlruns_dir=mlruns_dir,
            drive_mount=tmp_path / "no_drive",
            model_factory=lambda _: None,
        )


# ---------------------------------------------------------------------------
# Task 6 — train/extract_cvb_features.py (4.2 & 4.3: Extração e Validador)
# ---------------------------------------------------------------------------


def _make_synthetic_extraction_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Cria derivado YOLO sintético (images/{train,val,test}), splits e gt_index."""
    dataset_dir = tmp_path / "cvb_yolo_5fps"
    splits_dir = tmp_path / "splits"
    gt_index_path = tmp_path / "cvb_gt_5fps.parquet"

    clips_by_split: dict[str, list[tuple[str, str]]] = {
        "train": [("clip_train_1", "beh1"), ("clip_train_2", "beh2")],
        "val": [("clip_val_1", "beh1")],
        "test": [("clip_test_1", "beh2")],
    }
    _write_cvb_splits(splits_dir, clips_by_split)

    gt_rows: list[dict[str, Any]] = []
    ann_id = 1
    for split_name, clip_entries in clips_by_split.items():
        split_img_dir = dataset_dir / "images" / split_name
        split_img_dir.mkdir(parents=True, exist_ok=True)
        for clip_idx, (clip_id, _) in enumerate(clip_entries):
            for frame_pos in range(3):
                frame_idx = frame_pos * 6
                frame_stem = f"img_{frame_idx + 1:05d}"
                img = _make_rgb_image(
                    width=160,
                    height=120,
                    color=(40 + 25 * frame_pos, 80 + 30 * clip_idx, 160),
                )
                img.save(split_img_dir / f"{clip_id}__{frame_stem}.jpg", format="JPEG")

                gt_rows.append(
                    {
                        "clip_id": clip_id,
                        "split": split_name,
                        "frame_idx": np.int32(frame_idx),
                        "frame_stem": frame_stem,
                        "ann_id": np.int64(ann_id),
                        "gt_track_id": np.int32(10 + clip_idx),
                        "gt_animal_id": f"cow_{10 + clip_idx}",
                        "behavior": "eating",
                        "occluded": False,
                        "x1_norm": np.float32(0.05),
                        "y1_norm": np.float32(0.10),
                        "x2_norm": np.float32(0.45),
                        "y2_norm": np.float32(0.50),
                    }
                )
                ann_id += 1
                gt_rows.append(
                    {
                        "clip_id": clip_id,
                        "split": split_name,
                        "frame_idx": np.int32(frame_idx),
                        "frame_stem": frame_stem,
                        "ann_id": np.int64(ann_id),
                        "gt_track_id": np.int32(20 + clip_idx),
                        "gt_animal_id": f"cow_{20 + clip_idx}",
                        "behavior": "standing",
                        "occluded": False,
                        "x1_norm": np.float32(0.55),
                        "y1_norm": np.float32(0.40),
                        "x2_norm": np.float32(0.95),
                        "y2_norm": np.float32(0.90),
                    }
                )
                ann_id += 1

    gt_df = pd.DataFrame(gt_rows, columns=list(GT_INDEX_COLUMNS))
    gt_df.to_parquet(gt_index_path, engine="pyarrow", index=False)
    return dataset_dir, splits_dir, gt_index_path


def test_extract_cvb_features_bytetrack_end_to_end_and_blind_test(tmp_path: Path) -> None:
    from train.extract_cvb_features import (
        EXPECTED_SPLITS,
        MANIFEST_FILENAME,
        SCHEMA_VERSION,
        VAL_CONSISTENCY_FILENAME,
        extract_cvb_features,
        validate_extracted_features,
    )

    dataset_dir, splits_dir, gt_index_path = _make_synthetic_extraction_dataset(tmp_path)
    output_dir = tmp_path / "features_bytetrack"
    fake_weights = tmp_path / "yolo11n_best.pt"
    fake_weights.write_bytes(b"fake-detector-weights-sha")

    stub_yolo = _StubPersistentYoloModel()
    extractor = CattleFeatureExtractor(
        DEFAULT_FEATURE_BACKBONE,
        pretrained=False,
        device="cpu",
        image_size=64,
        batch_size=16,
    )

    manifest = extract_cvb_features(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        gt_index_path=gt_index_path,
        mode="bytetrack",
        detector_weights=fake_weights,
        detector_model=stub_yolo,
        tracker_name="bytetrack.yaml",
        conf=0.25,
        iou_threshold=0.50,
        imgsz=640,
        feature_extractor=extractor,
        splits_dir=splits_dir,
        seed=42,
        device="cpu",
        render_samples=True,
        max_sample_clips=4,
        frames_per_clip=3,
    )

    # 7 artefatos obrigatórios existem
    manifest_path = output_dir / MANIFEST_FILENAME
    assert manifest_path.is_file()
    for split_name in EXPECTED_SPLITS:
        assert (output_dir / f"{split_name}_features.npy").is_file()
        assert (output_dir / f"{split_name}_tracks.parquet").is_file()

    # Reset obrigatório por clipe (2 train + 1 val + 1 test = 4 clipes)
    assert stub_yolo.reset_calls == 4

    # Manifesto conforme contrato
    assert manifest["schema_version"] == SCHEMA_VERSION == "1.0"
    assert manifest["extraction_mode"] == "bytetrack"
    assert manifest["contingency_applied"] is False
    assert manifest["detector_sha256"] == hashlib.sha256(b"fake-detector-weights-sha").hexdigest()
    assert manifest["tracker_name"] == "bytetrack.yaml"
    assert manifest["feature_dim"] == 512
    assert manifest["feature_dtype"] == "float16"
    assert manifest["split_overlap_clips"] == 0
    assert manifest["val_consistency_file"] == VAL_CONSISTENCY_FILENAME

    # Auditoria apenas em val (val_track_consistency.json + contact sheets de val)
    val_consistency_path = output_dir / VAL_CONSISTENCY_FILENAME
    assert val_consistency_path.is_file()
    val_consistency = json.loads(val_consistency_path.read_text(encoding="utf-8"))
    assert val_consistency["num_clips"] == 1
    assert val_consistency["num_tracks"] == 2
    assert val_consistency["gt_match_rate"] == pytest.approx(1.0)
    assert val_consistency["track_purity"] == pytest.approx(1.0)
    assert val_consistency["id_switches"] == 0

    assert len(manifest["val_sample_files"]) == 1
    assert "clip_val_1" in manifest["val_sample_files"][0]
    assert all("clip_test_1" not in p for p in manifest["val_sample_files"])
    assert list(output_dir.rglob("*clip_test_1*.jpg")) == []

    # Bloco de test no manifesto contém apenas metadados estruturais (zero métricas de avaliação)
    test_block = manifest["splits"]["test"]
    assert set(test_block.keys()) == {
        "clips",
        "frames",
        "rows",
        "features_file",
        "features_shape",
        "features_sha256",
        "tracks_file",
        "tracks_sha256",
    }
    assert test_block["clips"] == 1
    assert test_block["frames"] == 3
    assert test_block["rows"] == 6
    assert test_block["features_shape"] == [6, 512]

    # Schema de 19 colunas e embeddings float16
    for split_name, expected_rows in (("train", 12), ("val", 6), ("test", 6)):
        feats = np.load(output_dir / f"{split_name}_features.npy", allow_pickle=False)
        tracks = pd.read_parquet(output_dir / f"{split_name}_tracks.parquet")
        assert feats.dtype == np.float16
        assert feats.shape == (expected_rows, 512)
        assert np.isfinite(feats).all()
        assert tuple(tracks.columns) == TRACKS_PARQUET_COLUMNS
        assert len(tracks) == expected_rows
        assert tracks["feature_row_idx"].tolist() == list(range(expected_rows))
        assert set(tracks["split"].unique()) == {split_name}
        assert set(tracks["extraction_mode"].unique()) == {"bytetrack"}
        assert np.allclose(tracks["cx"], (tracks["x1_norm"] + tracks["x2_norm"]) / 2.0, atol=1e-5)
        assert np.allclose(tracks["w"], tracks["x2_norm"] - tracks["x1_norm"], atol=1e-5)

    # Validador aprova
    validation = validate_extracted_features(output_dir, splits_dir=splits_dir)
    assert validation["ok"] is True
    assert validation["split_overlap_clips"] == 0
    assert validation["feature_dim"] == 512
    assert validation["extraction_mode"] == "bytetrack"


def test_extract_cvb_features_frame_fallback_mode_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from train.extract_cvb_features import (
        MANIFEST_FILENAME,
        VAL_CONSISTENCY_FILENAME,
        validate_extracted_features,
    )
    from train.extract_cvb_features import (
        main as extract_cli_main,
    )

    dataset_dir, splits_dir, gt_index_path = _make_synthetic_extraction_dataset(tmp_path)
    output_dir = tmp_path / "features_fallback"

    exit_code = extract_cli_main(
        [
            "--dataset-dir",
            str(dataset_dir),
            "--output-dir",
            str(output_dir),
            "--gt-index",
            str(gt_index_path),
            "--mode",
            "frame-fallback",
            "--no-pretrained",
            "--image-size",
            "64",
            "--batch-size",
            "16",
            "--splits-dir",
            str(splits_dir),
            "--seed",
            "42",
            "--device",
            "cpu",
            "--no-samples",
        ]
    )
    assert exit_code == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    manifest = json.loads((output_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert stdout_payload == manifest

    assert manifest["extraction_mode"] == "frame_fallback"
    assert manifest["contingency_applied"] is True
    assert manifest["tracker_name"] is None
    assert manifest["feature_dim"] == 512

    val_consistency = json.loads(
        (output_dir / VAL_CONSISTENCY_FILENAME).read_text(encoding="utf-8")
    )
    assert val_consistency["num_tracks"] == 0

    for split_name, expected_frames in (("train", 6), ("val", 3), ("test", 3)):
        feats = np.load(output_dir / f"{split_name}_features.npy", allow_pickle=False)
        tracks = pd.read_parquet(output_dir / f"{split_name}_tracks.parquet")
        assert feats.shape == (expected_frames, 512)
        assert feats.dtype == np.float16
        assert len(tracks) == expected_frames
        assert (tracks["track_id"] == -1).all()
        assert (tracks["extraction_mode"] == "frame_fallback").all()
        assert np.allclose(tracks["x1_norm"], 0.0)
        assert np.allclose(tracks["y1_norm"], 0.0)
        assert np.allclose(tracks["x2_norm"], 1.0)
        assert np.allclose(tracks["y2_norm"], 1.0)

    validation = validate_extracted_features(output_dir, splits_dir=splits_dir)
    assert validation["ok"] is True
    assert validation["extraction_mode"] == "frame_fallback"

    # --validate-only via CLI
    validate_exit = extract_cli_main(
        [
            "--output-dir",
            str(output_dir),
            "--splits-dir",
            str(splits_dir),
            "--validate-only",
        ]
    )
    assert validate_exit == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["ok"] is True


def test_extract_cvb_features_native_mode_preserves_gt_track_id(tmp_path: Path) -> None:
    from train.extract_cvb_features import extract_cvb_features, validate_extracted_features

    dataset_dir, splits_dir, gt_index_path = _make_synthetic_extraction_dataset(tmp_path)
    output_dir = tmp_path / "features_native"

    extractor = CattleFeatureExtractor(
        DEFAULT_FEATURE_BACKBONE,
        pretrained=False,
        device="cpu",
        image_size=64,
        batch_size=16,
    )

    manifest = extract_cvb_features(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        gt_index_path=gt_index_path,
        mode="native",
        feature_extractor=extractor,
        splits_dir=splits_dir,
        seed=42,
        device="cpu",
        render_samples=False,
    )

    assert manifest["extraction_mode"] == "native"
    assert manifest["contingency_applied"] is False
    assert manifest["tracker_name"] is None

    for split_name in ("train", "val", "test"):
        tracks = pd.read_parquet(output_dir / f"{split_name}_tracks.parquet")
        assert (tracks["track_id"] == tracks["gt_track_id"]).all()
        assert (tracks["extraction_mode"] == "native").all()
        assert np.allclose(tracks["match_iou"], 1.0)
        assert np.allclose(tracks["conf"], 1.0)

    validation = validate_extracted_features(output_dir, splits_dir=splits_dir)
    assert validation["ok"] is True
    assert validation["extraction_mode"] == "native"


def test_validate_extracted_features_rejects_all_contract_violations(tmp_path: Path) -> None:
    import shutil

    from train.extract_cvb_features import (
        MANIFEST_FILENAME,
        extract_cvb_features,
        validate_extracted_features,
    )

    dataset_dir, splits_dir, gt_index_path = _make_synthetic_extraction_dataset(tmp_path)
    base_dir = tmp_path / "valid_base"
    extractor = CattleFeatureExtractor(
        DEFAULT_FEATURE_BACKBONE,
        pretrained=False,
        device="cpu",
        image_size=64,
        batch_size=16,
    )
    extract_cvb_features(
        dataset_dir=dataset_dir,
        output_dir=base_dir,
        gt_index_path=gt_index_path,
        mode="native",
        feature_extractor=extractor,
        splits_dir=splits_dir,
        seed=42,
        device="cpu",
        render_samples=False,
    )

    def _clone(name: str) -> Path:
        dst = tmp_path / name
        shutil.copytree(base_dir, dst)
        return dst

    def _rehash_manifest(target_dir: Path) -> None:
        m_path = target_dir / MANIFEST_FILENAME
        payload = json.loads(m_path.read_text(encoding="utf-8"))
        for split_name in ("train", "val", "test"):
            f_path = target_dir / f"{split_name}_features.npy"
            t_path = target_dir / f"{split_name}_tracks.parquet"
            feats = np.load(f_path, allow_pickle=False)
            tracks = pd.read_parquet(t_path)
            payload["splits"][split_name]["features_sha256"] = hashlib.sha256(
                f_path.read_bytes()
            ).hexdigest()
            payload["splits"][split_name]["tracks_sha256"] = hashlib.sha256(
                t_path.read_bytes()
            ).hexdigest()
            payload["splits"][split_name]["features_shape"] = list(feats.shape)
            payload["splits"][split_name]["rows"] = int(len(tracks))
        m_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 1. Arquivo ausente -> FileNotFoundError
    missing_dir = _clone("case_missing")
    (missing_dir / "test_features.npy").unlink()
    with pytest.raises(FileNotFoundError, match="test_features.npy"):
        validate_extracted_features(missing_dir, splits_dir=splits_dir)

    # 2. SHA-256 corrompido no manifesto -> ValueError
    bad_sha_dir = _clone("case_bad_sha")
    m_path = bad_sha_dir / MANIFEST_FILENAME
    bad_manifest = json.loads(m_path.read_text(encoding="utf-8"))
    bad_manifest["splits"]["val"]["features_sha256"] = "0" * 64
    m_path.write_text(json.dumps(bad_manifest, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256|sha256"):
        validate_extracted_features(bad_sha_dir, splits_dir=splits_dir)

    # 3. Divergência features.shape[0] != len(tracks) -> ValueError
    mismatch_dir = _clone("case_row_mismatch")
    val_feats = np.load(mismatch_dir / "val_features.npy", allow_pickle=False)
    np.save(mismatch_dir / "val_features.npy", val_feats[:-1])
    _rehash_manifest(mismatch_dir)
    with pytest.raises(ValueError, match="shape|linhas|tracks"):
        validate_extracted_features(mismatch_dir, splits_dir=splits_dir)

    # 4. feature_row_idx fora de 0..N-1 -> ValueError
    bad_idx_dir = _clone("case_bad_row_idx")
    val_tracks = pd.read_parquet(bad_idx_dir / "val_tracks.parquet")
    val_tracks["feature_row_idx"] = val_tracks["feature_row_idx"] + 1
    val_tracks.to_parquet(bad_idx_dir / "val_tracks.parquet", engine="pyarrow", index=False)
    _rehash_manifest(bad_idx_dir)
    with pytest.raises(ValueError, match="feature_row_idx"):
        validate_extracted_features(bad_idx_dir, splits_dir=splits_dir)

    # 5. Embedding contendo NaN -> ValueError
    nan_dir = _clone("case_nan")
    train_feats = np.load(nan_dir / "train_features.npy", allow_pickle=False).copy()
    train_feats[0, 0] = np.float16("nan")
    np.save(nan_dir / "train_features.npy", train_feats)
    _rehash_manifest(nan_dir)
    with pytest.raises(ValueError, match="NaN|Inf|finit"):
        validate_extracted_features(nan_dir, splits_dir=splits_dir)

    # 6. Caixa fora de [0, 1] -> ValueError
    box_dir = _clone("case_bad_box")
    test_tracks = pd.read_parquet(box_dir / "test_tracks.parquet")
    test_tracks.loc[0, "x2_norm"] = np.float32(1.25)
    test_tracks.to_parquet(box_dir / "test_tracks.parquet", engine="pyarrow", index=False)
    _rehash_manifest(box_dir)
    with pytest.raises(ValueError, match="caixa|x2_norm|\\[0"):
        validate_extracted_features(box_dir, splits_dir=splits_dir)

    # 7. Vazamento de clip_id entre train e test -> ValueError
    leak_dir = _clone("case_leak")
    leaked_test = pd.read_parquet(leak_dir / "test_tracks.parquet")
    leaked_test.loc[0, "clip_id"] = "clip_train_1"
    leaked_test.to_parquet(leak_dir / "test_tracks.parquet", engine="pyarrow", index=False)
    _rehash_manifest(leak_dir)
    with pytest.raises(ValueError, match="vazamento|interse|clip_id"):
        validate_extracted_features(leak_dir)
