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
from models.cattle_tracker import (
    FrameRecord,
    GtMatch,
    compute_iou_matrix,
    evaluate_track_consistency,
    group_frames_by_clip,
    match_detections_to_gt,
    parse_flat_frame_stem,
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
