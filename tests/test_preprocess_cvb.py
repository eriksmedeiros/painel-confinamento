from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import zipfile
from decimal import Decimal
from pathlib import Path, PurePosixPath

import pandas as pd
import pytest
from PIL import Image

from data.preprocess_cvb import (
    DATA_YAML_CONTENT,
    DEFAULT_ARCHIVE_PATH,
    DEFAULT_CONTINGENCY_CLIPS,
    DEFAULT_CVB_DIR,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_ARCHIVE_BYTES,
    DEFAULT_MAX_SIDE,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_STRIDE,
    YOLO_CLASS_ID,
    YOLO_CLASS_NAME,
    YoloBoxConversion,
    _build_arg_parser,
    _format_cli_summary,
    _is_clean_posix_member_path,
    _resolve_filtered_optional_count,
    coco_bbox_to_yolo,
    convert_frame_annotations_to_yolo,
    main,
    package_yolo_dataset,
    preprocess_cvb_dataset,
    resize_frame,
    select_stratified_clip_subset,
    select_subsampled_frames,
    validate_yolo_dataset,
    validate_yolo_label_line,
    write_data_yaml,
)
from data.splits import CVB_COLUMNS, DEFAULT_SEED, DEFAULT_SPLITS_DIR, VALID_SPLITS, load_cvb_split


def _make_coco_images(num_frames: int, prefix: str = "") -> list[dict[str, object]]:
    """Cria registros de imagem no formato COCO para testes sintéticos."""
    return [
        {
            "id": idx,
            "file_name": f"{prefix}img_{idx:05d}.jpg",
            "width": 1920,
            "height": 1080,
        }
        for idx in range(1, num_frames + 1)
    ]


def test_constants_match_contract() -> None:
    assert DEFAULT_STRIDE == 6
    assert DEFAULT_MAX_SIDE == 640
    assert DEFAULT_JPEG_QUALITY == 85
    assert DEFAULT_MAX_ARCHIVE_BYTES == 15_000_000_000
    assert DEFAULT_CONTINGENCY_CLIPS == 250
    assert YOLO_CLASS_ID == 0
    assert YOLO_CLASS_NAME == "cow"


def test_select_subsampled_frames_standard_450_clip() -> None:
    images = _make_coco_images(450)

    selected = select_subsampled_frames(images)

    assert len(selected) == 75
    assert selected[0]["file_name"] == "img_00001.jpg"
    assert selected[1]["file_name"] == "img_00007.jpg"
    assert selected[-1]["file_name"] == "img_00445.jpg"
    expected_names = [f"img_{i:05d}.jpg" for i in range(1, 451, 6)]
    assert [item["file_name"] for item in selected] == expected_names


@pytest.mark.parametrize("num_frames", [411, 434, 443, 449])
def test_select_subsampled_frames_shorter_clips(num_frames: int) -> None:
    images = _make_coco_images(num_frames)

    selected = select_subsampled_frames(images)

    expected_count = math.ceil(num_frames / DEFAULT_STRIDE)
    expected_names = [f"img_{i:05d}.jpg" for i in range(1, num_frames + 1, DEFAULT_STRIDE)]
    assert len(selected) == expected_count
    assert [item["file_name"] for item in selected] == expected_names


def test_select_subsampled_frames_sorts_unsorted_nested_and_windows_paths() -> None:
    images = [
        {
            "id": 12,
            "file_name": r"cattle\raw_frames_15sec_subset1\clip_a\img_00013.jpg",
        },
        {
            "id": 2,
            "file_name": "cattle/raw_frames_15sec_subset1/clip_a/img_00002.jpg",
        },
        {
            "id": 7,
            "file_name": "cattle/raw_frames_15sec_subset1/clip_a/img_00007.jpg",
        },
        {
            "id": 1,
            "file_name": "cattle/raw_frames_15sec_subset1/clip_a/img_00001.jpg",
        },
        {
            "id": 6,
            "file_name": "cattle/raw_frames_15sec_subset1/clip_a/img_00006.jpg",
        },
        {
            "id": 5,
            "file_name": "cattle/raw_frames_15sec_subset1/clip_a/img_00005.jpg",
        },
        {
            "id": 3,
            "file_name": "cattle/raw_frames_15sec_subset1/clip_a/img_00003.jpg",
        },
        {
            "id": 4,
            "file_name": "cattle/raw_frames_15sec_subset1/clip_a/img_00004.jpg",
        },
    ]

    selected = select_subsampled_frames(images)

    assert [item["id"] for item in selected] == [1, 7]


def test_select_subsampled_frames_tie_breaks_deterministically() -> None:
    images = [
        {"id": 20, "file_name": "sub_b/img_00001.jpg"},
        {"id": 10, "file_name": "sub_a/img_00001.jpg"},
        {"id": 5, "file_name": "sub_a/img_00001.jpg"},
    ]

    selected = select_subsampled_frames(images, stride=1)

    assert [item["id"] for item in selected] == [5, 10, 20]


def test_select_subsampled_frames_empty_input() -> None:
    assert select_subsampled_frames([]) == []


def test_select_subsampled_frames_does_not_mutate_input() -> None:
    images = list(reversed(_make_coco_images(12)))
    snapshot = copy.deepcopy(images)

    selected = select_subsampled_frames(images)

    assert images == snapshot
    assert [item["file_name"] for item in selected] == ["img_00001.jpg", "img_00007.jpg"]


@pytest.mark.parametrize("bad_stride", [0, -1, -6, False, True])
def test_select_subsampled_frames_invalid_stride_raises(bad_stride: int) -> None:
    images = _make_coco_images(6)

    with pytest.raises(ValueError, match="stride"):
        select_subsampled_frames(images, stride=bad_stride)


@pytest.mark.parametrize(
    "bad_record",
    [
        {"id": 1},
        {"id": 1, "file_name": ""},
        {"id": 1, "file_name": "   "},
        {"id": 1, "file_name": None},
        {"id": 1, "file_name": "/"},
    ],
)
def test_select_subsampled_frames_invalid_file_name_raises(bad_record: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="file_name"):
        select_subsampled_frames([bad_record])


def _assert_valid_yolo_line_invariants(line: str, expected_class_id: int = 0) -> None:
    parts = line.split()
    assert len(parts) == 5
    assert int(parts[0]) == expected_class_id
    for coord_str in parts[1:]:
        assert len(coord_str.split(".")[1]) == 6

    cx, cy, w, h = (Decimal(p) for p in parts[1:])
    half = Decimal("2")
    assert Decimal("0") <= cx <= Decimal("1")
    assert Decimal("0") <= cy <= Decimal("1")
    assert Decimal("0") < w <= Decimal("1")
    assert Decimal("0") < h <= Decimal("1")
    assert Decimal("0") <= cx - w / half
    assert cx + w / half <= Decimal("1")
    assert Decimal("0") <= cy - h / half
    assert cy + h / half <= Decimal("1")


def test_coco_bbox_to_yolo_exact_spec_and_resize_invariance() -> None:
    conv_1080p = coco_bbox_to_yolo([192.0, 108.0, 384.0, 216.0], 1920, 1080)
    conv_360p = coco_bbox_to_yolo([64.0, 36.0, 128.0, 72.0], 640, 360)

    expected = YoloBoxConversion(
        line="0 0.200000 0.200000 0.200000 0.200000",
        clamped=False,
        dropped=False,
    )
    assert conv_1080p == expected
    assert conv_360p == expected
    assert conv_1080p.line is not None
    _assert_valid_yolo_line_invariants(conv_1080p.line)


@pytest.mark.parametrize(
    "bbox",
    [
        [-6.0, 100.0, 56.0, 68.0],
        [500.0, 1000.0, 100.0, 89.65],
        [1880.0, 200.0, 60.0, 80.0],
        [200.0, -5.5, 80.0, 45.5],
    ],
)
def test_coco_bbox_to_yolo_border_clamping_cases(bbox: list[float]) -> None:
    conv = coco_bbox_to_yolo(bbox, 1920, 1080)

    assert conv.clamped is True
    assert conv.dropped is False
    assert conv.line is not None
    _assert_valid_yolo_line_invariants(conv.line)


@pytest.mark.parametrize(
    "bbox",
    [
        [0.0, 0.0, 1.0, 1.0],
        [1919.0, 1079.0, 1.0, 1.0],
        [0.0, 0.0, 0.0015, 1.0],
        [1919.9985, 1079.0, 0.0015, 1.0],
    ],
)
def test_coco_bbox_to_yolo_6_decimal_boundary_edge_invariant(bbox: list[float]) -> None:
    conv = coco_bbox_to_yolo(bbox, 1920, 1080)

    assert conv.clamped is False
    assert conv.dropped is False
    assert conv.line is not None
    _assert_valid_yolo_line_invariants(conv.line)


def test_coco_bbox_to_yolo_full_frame_box() -> None:
    conv = coco_bbox_to_yolo([0, 0, 1920, 1080], 1920, 1080)

    assert conv == YoloBoxConversion(
        line="0 0.500000 0.500000 1.000000 1.000000",
        clamped=False,
        dropped=False,
    )


@pytest.mark.parametrize(
    ("bbox", "expected_clamped"),
    [
        ([10.0, 20.0, 0.0, 50.0], False),
        ([10.0, 20.0, -5.0, 50.0], False),
        ([10.0, 20.0, 50.0, 0.0], False),
        ([10.0, 20.0, 50.0, -2.0], False),
        ([-50.0, 10.0, 40.0, 20.0], True),
        ([1920.0, 10.0, 20.0, 20.0], True),
        ([10.0, -30.0, 20.0, 30.0], True),
        ([10.0, 1085.0, 20.0, 20.0], True),
        ([100.0, 100.0, 0.0001, 10.0], False),
        ([100.0, 100.0, 10.0, 0.0001], False),
    ],
)
def test_coco_bbox_to_yolo_degenerate_boxes_dropped(
    bbox: list[float], expected_clamped: bool
) -> None:
    conv = coco_bbox_to_yolo(bbox, 1920, 1080)

    assert conv == YoloBoxConversion(
        line=None,
        clamped=expected_clamped,
        dropped=True,
    )


@pytest.mark.parametrize(
    ("bbox", "width", "height"),
    [
        ([0.0, 0.0, 10.0, 10.0], 0, 1080),
        ([0.0, 0.0, 10.0, 10.0], 1920, -1080),
        ([0.0, 0.0, 10.0, 10.0], float("nan"), 1080),
        ([0.0, 0.0, 10.0, 10.0], 1920, float("inf")),
        ([0.0, 0.0, 10.0, 10.0], True, 1080),
        ([0.0, 0.0, 10.0, 10.0], 1920, False),
        ([0.0, 0.0, 10.0], 1920, 1080),
        ([0.0, 0.0, 10.0, 10.0, 1.0], 1920, 1080),
        ([float("nan"), 0.0, 10.0, 10.0], 1920, 1080),
        ([0.0, float("inf"), 10.0, 10.0], 1920, 1080),
        ([0.0, 0.0, float("-inf"), 10.0], 1920, 1080),
        ([True, 0.0, 10.0, 10.0], 1920, 1080),
        ([0.0, 0.0, False, 10.0], 1920, 1080),
        (["0", 0.0, 10.0, 10.0], 1920, 1080),
    ],
)
def test_coco_bbox_to_yolo_invalid_inputs_raise(
    bbox: list[object], width: object, height: object
) -> None:
    with pytest.raises(ValueError):
        coco_bbox_to_yolo(bbox, width, height)  # type: ignore[arg-type]


def test_convert_frame_annotations_preserves_hidden_and_counts_clamped_and_dropped() -> None:
    annotations = [
        {
            "id": 1,
            "category_id": 1,
            "bbox": [192.0, 108.0, 384.0, 216.0],
            "attributes": {"behavior": "standing"},
        },
        {
            "id": 2,
            "category_id": 1,
            "bbox": [-6.0, 100.0, 56.0, 68.0],
            "attributes": {"behavior": "hidden"},
        },
        {
            "id": 3,
            "category_id": 1,
            "bbox": [1925.0, 100.0, 20.0, 20.0],
            "attributes": {"behavior": "hidden"},
        },
        {
            "id": 4,
            "category_id": 1,
            "bbox": [100.0, 100.0, 0.0, 50.0],
            "attributes": {"behavior": "lying"},
        },
    ]

    lines, clamped_boxes, dropped_degenerate_boxes = convert_frame_annotations_to_yolo(
        annotations, 1920, 1080
    )

    assert len(lines) == 2
    assert lines[0] == "0 0.200000 0.200000 0.200000 0.200000"
    _assert_valid_yolo_line_invariants(lines[1])
    assert clamped_boxes == 2
    assert dropped_degenerate_boxes == 2


def test_convert_frame_annotations_filters_by_cow_category_ids() -> None:
    annotations = [
        {"id": 1, "category_id": 1, "bbox": [192.0, 108.0, 384.0, 216.0]},
        {"id": 2, "category_id": 2, "bbox": [-6.0, 100.0, 56.0, 68.0]},
        {"id": 3, "category_id": 99, "bbox": [10.0, 10.0, 0.0, 10.0]},
    ]

    lines, clamped_boxes, dropped_degenerate_boxes = convert_frame_annotations_to_yolo(
        annotations, 1920, 1080, cow_category_ids={1}
    )

    assert lines == ["0 0.200000 0.200000 0.200000 0.200000"]
    assert clamped_boxes == 0
    assert dropped_degenerate_boxes == 0


def test_convert_frame_annotations_background_frame_returns_empty() -> None:
    lines, clamped_boxes, dropped_degenerate_boxes = convert_frame_annotations_to_yolo(
        [], 1920, 1080
    )

    assert lines == []
    assert clamped_boxes == 0
    assert dropped_degenerate_boxes == 0


def test_convert_frame_annotations_missing_bbox_raises() -> None:
    with pytest.raises(ValueError, match="bbox"):
        convert_frame_annotations_to_yolo([{"id": 1, "category_id": 1}], 1920, 1080)


def test_convert_frame_annotations_none_bbox_and_non_dict_entry_raise() -> None:
    with pytest.raises(ValueError, match="bbox"):
        convert_frame_annotations_to_yolo(
            [{"id": 1, "category_id": 1, "bbox": None}],
            1920,
            1080,
        )

    with pytest.raises(ValueError, match="dict"):
        convert_frame_annotations_to_yolo(
            ["not_a_dict"],  # type: ignore[list-item]
            1920,
            1080,
            cow_category_ids={1},
        )


def _make_rich_rgb_image(width: int, height: int) -> Image.Image:
    """Cria imagem RGB sintética com gradientes e ruído para compressão realista."""
    r = Image.linear_gradient("L").resize((width, height))
    g = Image.radial_gradient("L").resize((width, height))
    b = Image.effect_noise((width, height), 40.0)
    return Image.merge("RGB", (r, g, b))


def test_resize_frame_full_hd_landscape_and_read_only_source(tmp_path: Path) -> None:
    source_path = tmp_path / "source_1080p.jpg"
    dest_path = tmp_path / "dest_360p.jpg"
    _make_rich_rgb_image(1920, 1080).save(source_path, format="JPEG", quality=95)
    source_bytes_before = source_path.read_bytes()

    result = resize_frame(source_path, dest_path)

    assert result == (640, 360)
    assert dest_path.exists()
    assert source_path.read_bytes() == source_bytes_before
    assert dest_path.stat().st_size < len(source_bytes_before) * 0.4

    with Image.open(dest_path) as out_img:
        assert out_img.format == "JPEG"
        assert out_img.mode == "RGB"
        assert out_img.size == (640, 360)


def test_resize_frame_portrait_1080x1920(tmp_path: Path) -> None:
    source_path = tmp_path / "portrait.jpg"
    dest_path = tmp_path / "portrait_out.jpg"
    _make_rich_rgb_image(1080, 1920).save(source_path, format="JPEG", quality=90)

    result = resize_frame(str(source_path), str(dest_path))

    assert result == (360, 640)
    with Image.open(dest_path) as out_img:
        assert out_img.format == "JPEG"
        assert out_img.size == (360, 640)


@pytest.mark.parametrize("dimensions", [(480, 270), (640, 360)])
def test_resize_frame_does_not_upscale_at_or_below_max_side(
    tmp_path: Path, dimensions: tuple[int, int]
) -> None:
    source_path = tmp_path / f"small_{dimensions[0]}x{dimensions[1]}.png"
    dest_path = tmp_path / f"out_{dimensions[0]}x{dimensions[1]}.jpg"
    _make_rich_rgb_image(*dimensions).save(source_path, format="PNG")

    result = resize_frame(source_path, dest_path)

    assert result == dimensions
    with Image.open(dest_path) as out_img:
        assert out_img.format == "JPEG"
        assert out_img.size == dimensions


@pytest.mark.parametrize(
    ("mode", "color"),
    [
        ("RGBA", (120, 180, 220, 128)),
        ("L", 140),
    ],
)
def test_resize_frame_converts_non_rgb_inputs_to_rgb_jpeg(
    tmp_path: Path, mode: str, color: object
) -> None:
    source_path = tmp_path / f"input_{mode}.png"
    dest_path = tmp_path / f"output_{mode}.jpg"
    Image.new(mode, (800, 400), color=color).save(source_path, format="PNG")

    result = resize_frame(source_path, dest_path)

    assert result == (640, 320)
    with Image.open(dest_path) as out_img:
        assert out_img.format == "JPEG"
        assert out_img.mode == "RGB"
        assert out_img.size == (640, 320)


def test_resize_frame_creates_nested_destination_parent_dirs(tmp_path: Path) -> None:
    source_path = tmp_path / "src.jpg"
    dest_path = tmp_path / "nested" / "sub" / "clip_01" / "img_00001.jpg"
    Image.new("RGB", (640, 360), color=(50, 100, 150)).save(source_path, format="JPEG")

    result = resize_frame(source_path, dest_path)

    assert result == (640, 360)
    assert dest_path.is_file()


@pytest.mark.parametrize("bad_max_side", [0, -1, True])
def test_resize_frame_invalid_max_side_raises(tmp_path: Path, bad_max_side: int) -> None:
    source_path = tmp_path / "src.jpg"
    dest_path = tmp_path / "dst.jpg"
    Image.new("RGB", (100, 100)).save(source_path, format="JPEG")

    with pytest.raises(ValueError, match="max_side"):
        resize_frame(source_path, dest_path, max_side=bad_max_side)


@pytest.mark.parametrize("bad_quality", [0, 101, False])
def test_resize_frame_invalid_jpeg_quality_raises(tmp_path: Path, bad_quality: int) -> None:
    source_path = tmp_path / "src.jpg"
    dest_path = tmp_path / "dst.jpg"
    Image.new("RGB", (100, 100)).save(source_path, format="JPEG")

    with pytest.raises(ValueError, match="jpeg_quality"):
        resize_frame(source_path, dest_path, jpeg_quality=bad_quality)


def test_resize_frame_missing_source_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resize_frame(tmp_path / "does_not_exist.jpg", tmp_path / "out.jpg")


def test_resize_frame_directory_source_raises_file_not_found(tmp_path: Path) -> None:
    source_dir = tmp_path / "not_a_file"
    source_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        resize_frame(source_dir, tmp_path / "out.jpg")


def test_resize_frame_custom_max_side_and_jpeg_quality(tmp_path: Path) -> None:
    src_1080p = tmp_path / "src_1080p.png"
    _make_rich_rgb_image(1920, 1080).save(src_1080p, format="PNG")

    dst_320 = tmp_path / "dst_320.jpg"
    assert resize_frame(src_1080p, dst_320, max_side=320) == (320, 180)
    with Image.open(dst_320) as out_320:
        assert out_320.format == "JPEG"
        assert out_320.size == (320, 180)

    src_rich = tmp_path / "src_rich.png"
    _make_rich_rgb_image(640, 360).save(src_rich, format="PNG")
    dst_q30 = tmp_path / "dst_q30.jpg"
    dst_q95 = tmp_path / "dst_q95.jpg"
    resize_frame(src_rich, dst_q30, jpeg_quality=30)
    resize_frame(src_rich, dst_q95, jpeg_quality=95)
    assert dst_q30.stat().st_size < dst_q95.stat().st_size


def _write_synthetic_cvb_splits(
    splits_dir: Path,
    rows_by_split: dict[str, list[dict[str, object]]],
) -> Path:
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split_name in VALID_SPLITS:
        rows = rows_by_split.get(split_name, [])
        df = pd.DataFrame(rows, columns=list(CVB_COLUMNS))
        csv_path = splits_dir / f"cvb_{split_name}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            df.to_csv(fh, index=False, lineterminator="\n")
    return splits_dir


def _build_synthetic_cvb_clip(
    cvb_dir: Path,
    clip_id: str,
    *,
    num_frames: int,
    width: int = 1920,
    height: int = 1080,
    file_name_prefix: str = "",
    annotations: list[dict[str, object]] | None = None,
    categories: list[dict[str, object]] | None = None,
    omit_raw_frames: set[int] | None = None,
) -> None:
    ann_dir = cvb_dir / "annotations" / clip_id / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = cvb_dir / "raw_frames" / clip_id
    frames_dir.mkdir(parents=True, exist_ok=True)

    images = [
        {
            "id": idx,
            "file_name": f"{file_name_prefix}img_{idx:05d}.jpg",
            "width": width,
            "height": height,
        }
        for idx in range(1, num_frames + 1)
    ]

    for idx in range(1, num_frames + 1):
        if omit_raw_frames and idx in omit_raw_frames:
            continue
        color = ((idx * 17) % 256, (idx * 43) % 256, (idx * 71) % 256)
        Image.new("RGB", (width, height), color=color).save(
            frames_dir / f"img_{idx:05d}.jpg",
            format="JPEG",
            quality=90,
        )

    payload = {
        "categories": (
            categories
            if categories is not None
            else [{"id": 1, "name": "cow", "supercategory": ""}]
        ),
        "images": images,
        "annotations": annotations if annotations is not None else [],
    }
    (ann_dir / "instances_default.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def _snapshot_tree_sha256(root: Path) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for entry in sorted(root.rglob("*"), key=lambda p: p.as_posix()):
        rel = entry.relative_to(root).as_posix()
        if entry.is_dir():
            snapshot[rel] = "<DIR>"
        else:
            snapshot[rel] = hashlib.sha256(entry.read_bytes()).hexdigest()
    return snapshot


def _make_split_row(
    clip_id: str,
    beh_code: str,
    num_frames: int,
    split_name: str,
) -> dict[str, object]:
    return {
        "clip_id": clip_id,
        "beh_code": beh_code,
        "dominant_behavior": "grazing",
        "num_frames": num_frames,
        "recording_prefix": clip_id.split("_beh")[0],
        "split": split_name,
    }


def _create_end_to_end_fixture(
    root: Path,
) -> tuple[Path, Path, dict[str, list[str]]]:
    cvb_dir = root / "cvb_raw"
    splits_dir = root / "splits"

    clip_t1 = "0001_cam1_20200322_000001_beh1_ani1_ins1_cut_1"
    clip_t2 = "0002_cam1_20200322_000002_beh7_ani2_ins1_cut_1"
    clip_v1 = "0003_cam2_20200322_000003_beh2_ani1_ins1_cut_1"
    clip_te1 = "0004_cam3_20200322_000004_beh3_ani1_ins1_cut_1"

    _build_synthetic_cvb_clip(
        cvb_dir,
        clip_t1,
        num_frames=12,
        file_name_prefix=f"cattle/raw_frames_15sec_subset1/{clip_t1}/",
        categories=[
            {"id": 1, "name": "cow", "supercategory": ""},
            {"id": 2, "name": "person", "supercategory": ""},
        ],
        annotations=[
            {
                "id": 101,
                "image_id": 1,
                "category_id": 1,
                "bbox": [192.0, 108.0, 384.0, 216.0],
                "attributes": {"behavior": "standing"},
            },
            {
                "id": 102,
                "image_id": 1,
                "category_id": 1,
                "bbox": [960.0, 540.0, 192.0, 108.0],
                "attributes": {"behavior": "hidden"},
            },
            {
                "id": 103,
                "image_id": 1,
                "category_id": 1,
                "bbox": [-6.0, 100.0, 56.0, 68.0],
                "attributes": {"behavior": "grazing"},
            },
            {
                "id": 104,
                "image_id": 1,
                "category_id": 1,
                "bbox": [100.0, 100.0, 0.0, 50.0],
                "attributes": {"behavior": "lying"},
            },
            {
                "id": 105,
                "image_id": 1,
                "category_id": 2,
                "bbox": [10.0, 10.0, 100.0, 100.0],
            },
            {
                "id": 106,
                "image_id": 2,
                "category_id": 1,
                "bbox": [10.0, 10.0, 20.0, 20.0],
            },
        ],
    )
    _build_synthetic_cvb_clip(
        cvb_dir,
        clip_t2,
        num_frames=7,
        file_name_prefix=f"cattle\\raw_frames_15sec_subset1\\{clip_t2}\\",
        annotations=[
            {
                "id": 201,
                "image_id": 1,
                "category_id": 1,
                "bbox": [500.0, 1000.0, 100.0, 89.65],
                "attributes": {"behavior": "standing"},
            },
            {
                "id": 202,
                "image_id": 7,
                "category_id": 1,
                "bbox": [1925.0, 100.0, 20.0, 20.0],
                "attributes": {"behavior": "hidden"},
            },
        ],
    )
    _build_synthetic_cvb_clip(
        cvb_dir,
        clip_v1,
        num_frames=6,
        file_name_prefix="",
        annotations=[
            {
                "id": 301,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0.0, 0.0, 1920.0, 1080.0],
                "attributes": {"behavior": "grazing"},
            },
        ],
    )
    _build_synthetic_cvb_clip(
        cvb_dir,
        clip_te1,
        num_frames=8,
        width=480,
        height=270,
        file_name_prefix=f"cattle/raw_frames_15sec_subset1/{clip_te1}/",
        annotations=[
            {
                "id": 401,
                "image_id": 1,
                "category_id": 1,
                "bbox": [48.0, 27.0, 96.0, 54.0],
                "attributes": {"behavior": "lying"},
            },
        ],
    )

    _write_synthetic_cvb_splits(
        splits_dir,
        {
            "train": [
                _make_split_row(clip_t1, "beh1", 12, "train"),
                _make_split_row(clip_t2, "beh7", 7, "train"),
            ],
            "val": [_make_split_row(clip_v1, "beh2", 6, "val")],
            "test": [_make_split_row(clip_te1, "beh3", 8, "test")],
        },
    )
    return (
        cvb_dir,
        splits_dir,
        {"train": [clip_t1, clip_t2], "val": [clip_v1], "test": [clip_te1]},
    )


def test_write_data_yaml_creates_exact_utf8_lf_file(tmp_path: Path) -> None:
    out_dir = tmp_path / "derived"
    yaml_path = write_data_yaml(out_dir)

    assert yaml_path == out_dir / "data.yaml"
    raw = yaml_path.read_bytes()
    assert b"\r\n" not in raw
    expected = (
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: cow\n"
    )
    assert DATA_YAML_CONTENT == expected
    assert raw.decode("utf-8") == expected


def test_preprocess_cvb_dataset_end_to_end(tmp_path: Path) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_end_to_end_fixture(tmp_path)
    output_dir = tmp_path / "derived_yolo"
    clip_t1, clip_t2 = clips_by_split["train"]
    clip_v1 = clips_by_split["val"][0]
    clip_te1 = clips_by_split["test"][0]

    manifest = preprocess_cvb_dataset(cvb_dir, output_dir, splits_dir=splits_dir)

    expected_stems = {
        "train": {
            f"{clip_t1}__img_00001",
            f"{clip_t1}__img_00007",
            f"{clip_t2}__img_00001",
            f"{clip_t2}__img_00007",
        },
        "val": {f"{clip_v1}__img_00001"},
        "test": {f"{clip_te1}__img_00001", f"{clip_te1}__img_00007"},
    }

    clips_seen_by_split: dict[str, set[str]] = {}
    for split_name in VALID_SPLITS:
        img_files = sorted((output_dir / "images" / split_name).iterdir())
        lbl_files = sorted((output_dir / "labels" / split_name).iterdir())
        assert [p.suffix for p in img_files] == [".jpg"] * len(img_files)
        assert [p.suffix for p in lbl_files] == [".txt"] * len(lbl_files)
        assert {p.stem for p in img_files} == expected_stems[split_name]
        assert {p.stem for p in lbl_files} == expected_stems[split_name]
        clips_seen_by_split[split_name] = {p.stem.rsplit("__", 1)[0] for p in img_files}

    assert clips_seen_by_split["train"].isdisjoint(clips_seen_by_split["val"])
    assert clips_seen_by_split["train"].isdisjoint(clips_seen_by_split["test"])
    assert clips_seen_by_split["val"].isdisjoint(clips_seen_by_split["test"])

    with Image.open(output_dir / "images" / "train" / f"{clip_t1}__img_00001.jpg") as im:
        assert im.format == "JPEG"
        assert im.mode == "RGB"
        assert im.size == (640, 360)

    with Image.open(output_dir / "images" / "test" / f"{clip_te1}__img_00001.jpg") as im:
        assert im.format == "JPEG"
        assert im.size == (480, 270)

    t1_f1_lines = (
        (output_dir / "labels" / "train" / f"{clip_t1}__img_00001.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(t1_f1_lines) == 3
    assert t1_f1_lines[0] == "0 0.200000 0.200000 0.200000 0.200000"
    assert t1_f1_lines[1] == "0 0.550000 0.550000 0.100000 0.100000"
    for line in t1_f1_lines:
        _assert_valid_yolo_line_invariants(line)

    t2_f1_lines = (
        (output_dir / "labels" / "train" / f"{clip_t2}__img_00001.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(t2_f1_lines) == 1
    _assert_valid_yolo_line_invariants(t2_f1_lines[0])

    assert (output_dir / "labels" / "train" / f"{clip_t1}__img_00007.txt").read_bytes() == b""
    assert (output_dir / "labels" / "train" / f"{clip_t2}__img_00007.txt").read_bytes() == b""
    assert (output_dir / "labels" / "test" / f"{clip_te1}__img_00007.txt").read_bytes() == b""

    assert (output_dir / "labels" / "val" / f"{clip_v1}__img_00001.txt").read_text(
        encoding="utf-8"
    ) == "0 0.500000 0.500000 1.000000 1.000000\n"
    assert (output_dir / "labels" / "test" / f"{clip_te1}__img_00001.txt").read_text(
        encoding="utf-8"
    ) == "0 0.200000 0.200000 0.200000 0.200000\n"

    data_yaml_bytes = (output_dir / "data.yaml").read_bytes()
    assert b"\r\n" not in data_yaml_bytes
    assert data_yaml_bytes.decode("utf-8") == DATA_YAML_CONTENT

    manifest_path = output_dir / "preprocessing_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    assert b"\r\n" not in manifest_bytes
    assert manifest_bytes.decode("utf-8") == (
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )

    assert manifest["archive_path"] is None
    assert manifest["archive_sha256"] is None
    assert manifest["archive_size_bytes"] is None
    assert manifest["contingency_applied"] is False
    assert manifest["contingency_note"] is None
    assert manifest["data_yaml"] == "data.yaml"
    assert manifest["jpeg_quality"] == 85
    assert manifest["max_side"] == 640
    assert manifest["seed"] == 42
    assert manifest["stride"] == 6
    assert manifest["yolo_class_id"] == 0
    assert manifest["yolo_class_name"] == "cow"
    assert manifest["selected_clips_by_split"] == {
        "train": [clip_t1, clip_t2],
        "val": [clip_v1],
        "test": [clip_te1],
    }

    assert manifest["splits"]["train"] == {
        "beh_code_counts": {"beh1": 1, "beh7": 1},
        "boxes": 4,
        "clamped_boxes": 3,
        "clip_ids": [clip_t1, clip_t2],
        "clips": 2,
        "dropped_degenerate_boxes": 2,
        "empty_label_frames": 2,
        "raw_frames": 19,
        "sampled_frames": 4,
    }
    assert manifest["splits"]["val"] == {
        "beh_code_counts": {"beh2": 1},
        "boxes": 1,
        "clamped_boxes": 0,
        "clip_ids": [clip_v1],
        "clips": 1,
        "dropped_degenerate_boxes": 0,
        "empty_label_frames": 0,
        "raw_frames": 6,
        "sampled_frames": 1,
    }
    assert manifest["splits"]["test"] == {
        "beh_code_counts": {"beh3": 1},
        "boxes": 1,
        "clamped_boxes": 0,
        "clip_ids": [clip_te1],
        "clips": 1,
        "dropped_degenerate_boxes": 0,
        "empty_label_frames": 1,
        "raw_frames": 8,
        "sampled_frames": 2,
    }
    assert manifest["totals"] == {
        "boxes": 6,
        "clamped_boxes": 3,
        "clips": 4,
        "dropped_degenerate_boxes": 2,
        "empty_label_frames": 3,
        "raw_frames": 33,
        "sampled_frames": 7,
    }


def test_preprocess_cvb_dataset_read_only_and_output_inside_cvb_guard(tmp_path: Path) -> None:
    cvb_dir, splits_dir, _ = _create_end_to_end_fixture(tmp_path)
    before = _snapshot_tree_sha256(cvb_dir)

    with pytest.raises(ValueError, match="output_dir"):
        preprocess_cvb_dataset(cvb_dir, cvb_dir, splits_dir=splits_dir)
    with pytest.raises(ValueError, match="output_dir"):
        preprocess_cvb_dataset(cvb_dir, cvb_dir / "nested_derived", splits_dir=splits_dir)

    assert _snapshot_tree_sha256(cvb_dir) == before

    preprocess_cvb_dataset(cvb_dir, tmp_path / "outside_derived", splits_dir=splits_dir)
    assert _snapshot_tree_sha256(cvb_dir) == before


def test_preprocess_cvb_dataset_single_pass_ignores_unselected_frame_files(tmp_path: Path) -> None:
    cvb_dir = tmp_path / "cvb_raw"
    splits_dir = tmp_path / "splits"
    clip_id = "0005_cam1_20200322_000005_beh1_ani1_ins1_cut_1"
    _build_synthetic_cvb_clip(
        cvb_dir,
        clip_id,
        num_frames=8,
        omit_raw_frames={2, 3, 4, 5, 6, 8},
        annotations=[
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [192.0, 108.0, 384.0, 216.0],
            }
        ],
    )
    _write_synthetic_cvb_splits(
        splits_dir,
        {
            "train": [_make_split_row(clip_id, "beh1", 8, "train")],
            "val": [],
            "test": [],
        },
    )

    output_dir = tmp_path / "derived"
    manifest = preprocess_cvb_dataset(cvb_dir, output_dir, splits_dir=splits_dir)

    assert manifest["totals"]["raw_frames"] == 8
    assert manifest["totals"]["sampled_frames"] == 2
    assert sorted(p.name for p in (output_dir / "images" / "train").iterdir()) == [
        f"{clip_id}__img_00001.jpg",
        f"{clip_id}__img_00007.jpg",
    ]


def test_preprocess_cvb_dataset_selected_clips_by_split_filtering_and_isolation(
    tmp_path: Path,
) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_end_to_end_fixture(tmp_path)
    clip_t1, clip_t2 = clips_by_split["train"]
    clip_v1 = clips_by_split["val"][0]
    output_dir = tmp_path / "derived_filtered"

    manifest = preprocess_cvb_dataset(
        cvb_dir,
        output_dir,
        splits_dir=splits_dir,
        selected_clips_by_split={"train": [clip_t2], "val": [clip_v1], "test": []},
        contingency_applied=True,
        contingency_note="Subconjunto estratificado de teste.",
    )

    assert manifest["contingency_applied"] is True
    assert manifest["contingency_note"] == "Subconjunto estratificado de teste."
    assert manifest["selected_clips_by_split"] == {
        "train": [clip_t2],
        "val": [clip_v1],
        "test": [],
    }
    assert manifest["splits"]["train"]["beh_code_counts"] == {"beh7": 1}
    assert manifest["splits"]["train"]["clips"] == 1
    assert manifest["splits"]["test"]["clips"] == 0
    assert (output_dir / "images" / "test").is_dir()
    assert list((output_dir / "images" / "test").iterdir()) == []
    assert list((output_dir / "labels" / "test").iterdir()) == []

    sorted_manifest = preprocess_cvb_dataset(
        cvb_dir,
        tmp_path / "derived_sorted",
        splits_dir=splits_dir,
        selected_clips_by_split={"train": [clip_t2, clip_t1]},
    )
    assert sorted_manifest["selected_clips_by_split"] == {
        "train": [clip_t1, clip_t2],
        "val": [],
        "test": [],
    }
    assert sorted_manifest["splits"]["train"]["clip_ids"] == [clip_t1, clip_t2]

    with pytest.raises(ValueError, match="split"):
        preprocess_cvb_dataset(
            cvb_dir,
            tmp_path / "bad_cross_split",
            splits_dir=splits_dir,
            selected_clips_by_split={"train": [], "val": [clip_t1], "test": []},
        )

    with pytest.raises(ValueError):
        preprocess_cvb_dataset(
            cvb_dir,
            tmp_path / "bad_unknown_clip",
            splits_dir=splits_dir,
            selected_clips_by_split={"train": ["unknown_clip"], "val": [], "test": []},
        )

    with pytest.raises(ValueError):
        preprocess_cvb_dataset(
            cvb_dir,
            tmp_path / "bad_split_name",
            splits_dir=splits_dir,
            selected_clips_by_split={"dev": [clip_t1]},
        )


def test_preprocess_cvb_dataset_overlapping_clips_across_splits_raises(tmp_path: Path) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_end_to_end_fixture(tmp_path)
    shared_clip = clips_by_split["train"][0]
    _write_synthetic_cvb_splits(
        splits_dir,
        {
            "train": [_make_split_row(shared_clip, "beh1", 12, "train")],
            "val": [_make_split_row(shared_clip, "beh1", 12, "val")],
            "test": [_make_split_row(clips_by_split["test"][0], "beh3", 8, "test")],
        },
    )

    with pytest.raises(ValueError, match="train.*val|sobrepos|vazamento"):
        preprocess_cvb_dataset(cvb_dir, tmp_path / "out", splits_dir=splits_dir)


def test_preprocess_cvb_dataset_duplicate_clip_within_split_raises(tmp_path: Path) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_end_to_end_fixture(tmp_path)
    dup_clip = clips_by_split["train"][0]
    _write_synthetic_cvb_splits(
        splits_dir,
        {
            "train": [
                _make_split_row(dup_clip, "beh1", 12, "train"),
                _make_split_row(dup_clip, "beh1", 12, "train"),
            ],
            "val": [_make_split_row(clips_by_split["val"][0], "beh2", 6, "val")],
            "test": [_make_split_row(clips_by_split["test"][0], "beh3", 8, "test")],
        },
    )

    with pytest.raises(ValueError, match="duplic"):
        preprocess_cvb_dataset(cvb_dir, tmp_path / "out", splits_dir=splits_dir)


def test_preprocess_cvb_dataset_missing_annotations_json_raises(tmp_path: Path) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_end_to_end_fixture(tmp_path)
    missing_clip = clips_by_split["val"][0]
    (cvb_dir / "annotations" / missing_clip / "annotations" / "instances_default.json").unlink()

    with pytest.raises(FileNotFoundError, match="instances_default.json"):
        preprocess_cvb_dataset(cvb_dir, tmp_path / "out", splits_dir=splits_dir)


def test_preprocess_cvb_dataset_missing_selected_raw_frame_raises(tmp_path: Path) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_end_to_end_fixture(tmp_path)
    clip_v1 = clips_by_split["val"][0]
    (cvb_dir / "raw_frames" / clip_v1 / "img_00001.jpg").unlink()

    with pytest.raises(FileNotFoundError):
        preprocess_cvb_dataset(cvb_dir, tmp_path / "out", splits_dir=splits_dir)


def test_preprocess_cvb_dataset_missing_cow_category_raises(tmp_path: Path) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_end_to_end_fixture(tmp_path)
    clip_v1 = clips_by_split["val"][0]
    json_path = cvb_dir / "annotations" / clip_v1 / "annotations" / "instances_default.json"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    payload["categories"] = [{"id": 1, "name": "horse", "supercategory": ""}]
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="cow"):
        preprocess_cvb_dataset(cvb_dir, tmp_path / "out", splits_dir=splits_dir)


def test_preprocess_cvb_dataset_invalid_json_raises(tmp_path: Path) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_end_to_end_fixture(tmp_path)
    clip_v1 = clips_by_split["val"][0]
    json_path = cvb_dir / "annotations" / clip_v1 / "annotations" / "instances_default.json"
    json_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="JSON"):
        preprocess_cvb_dataset(cvb_dir, tmp_path / "out", splits_dir=splits_dir)


def test_preprocess_cvb_dataset_reads_dimensions_from_image_when_coco_dims_none(
    tmp_path: Path,
) -> None:
    cvb_dir = tmp_path / "cvb_raw"
    splits_dir = tmp_path / "splits"
    clip_id = "0006_cam1_20200322_000006_beh1_ani1_ins1_cut_1"
    _build_synthetic_cvb_clip(
        cvb_dir,
        clip_id,
        num_frames=6,
        width=800,
        height=400,
        annotations=[
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [80.0, 40.0, 160.0, 80.0],
            }
        ],
    )
    json_path = cvb_dir / "annotations" / clip_id / "annotations" / "instances_default.json"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    for img in payload["images"]:
        img["width"] = None
        img["height"] = None
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    _write_synthetic_cvb_splits(
        splits_dir,
        {
            "train": [_make_split_row(clip_id, "beh1", 6, "train")],
            "val": [],
            "test": [],
        },
    )

    output_dir = tmp_path / "derived_fallback_dims"
    manifest = preprocess_cvb_dataset(cvb_dir, output_dir, splits_dir=splits_dir)

    assert manifest["totals"]["boxes"] == 1
    assert (output_dir / "labels" / "train" / f"{clip_id}__img_00001.txt").read_text(
        encoding="utf-8"
    ) == "0 0.200000 0.200000 0.200000 0.200000\n"


def test_preprocess_cvb_dataset_invalid_seed_and_contingency_params_raise(
    tmp_path: Path,
) -> None:
    cvb_dir, splits_dir, _ = _create_end_to_end_fixture(tmp_path)

    for bad_seed in (-1, True):
        with pytest.raises(ValueError, match="seed"):
            preprocess_cvb_dataset(
                cvb_dir,
                tmp_path / "out_bad_seed",
                splits_dir=splits_dir,
                seed=bad_seed,  # type: ignore[arg-type]
            )

    for bad_flag in (1, "true", None):
        with pytest.raises(ValueError, match="contingency_applied"):
            preprocess_cvb_dataset(
                cvb_dir,
                tmp_path / "out_bad_flag",
                splits_dir=splits_dir,
                contingency_applied=bad_flag,  # type: ignore[arg-type]
            )

    for bad_note in (123, ["nota"]):
        with pytest.raises(ValueError, match="contingency_note"):
            preprocess_cvb_dataset(
                cvb_dir,
                tmp_path / "out_bad_note",
                splits_dir=splits_dir,
                contingency_note=bad_note,  # type: ignore[arg-type]
            )


def _make_synthetic_split_dfs(
    spec: dict[str, dict[str, int]],
) -> dict[str, pd.DataFrame]:
    """Cria DataFrames sintéticos de splits CVB a partir de contagens {split: {beh_code: n}}."""
    counter = 1
    result: dict[str, pd.DataFrame] = {}
    for split_name, beh_counts in spec.items():
        rows: list[dict[str, object]] = []
        for beh_code, count in beh_counts.items():
            for _ in range(count):
                clip_id = f"{counter:04d}_cam1_20200322_000001_{beh_code}_ani1_ins1_cut_1"
                rows.append(_make_split_row(clip_id, beh_code, 450, split_name))
                counter += 1
        result[split_name] = pd.DataFrame(rows, columns=list(CVB_COLUMNS))
    return result


def test_select_stratified_clip_subset_real_cvb_splits_reproducibility_and_strata() -> None:
    splits = {split_name: load_cvb_split(split_name) for split_name in VALID_SPLITS}

    first = select_stratified_clip_subset(
        splits,
        target_total=DEFAULT_CONTINGENCY_CLIPS,
        seed=42,
    )
    second = select_stratified_clip_subset(
        splits,
        target_total=DEFAULT_CONTINGENCY_CLIPS,
        seed=42,
    )

    assert first == second
    assert tuple(first.keys()) == VALID_SPLITS
    assert {split_name: len(first[split_name]) for split_name in VALID_SPLITS} == {
        "train": 175,
        "val": 37,
        "test": 38,
    }
    assert sum(len(clips) for clips in first.values()) == 250

    train_set = set(first["train"])
    val_set = set(first["val"])
    test_set = set(first["test"])
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    expected_strata = {f"beh{idx}" for idx in range(1, 10)}
    for split_name in VALID_SPLITS:
        selected = first[split_name]
        assert selected == sorted(selected)
        split_df = splits[split_name]
        original_clips = set(split_df["clip_id"].astype(str))
        assert set(selected).issubset(original_clips)

        beh_map = dict(
            zip(
                split_df["clip_id"].astype(str),
                split_df["beh_code"].astype(str),
                strict=True,
            )
        )
        selected_beh_counts: dict[str, int] = {}
        for clip_id in selected:
            beh = beh_map[clip_id]
            selected_beh_counts[beh] = selected_beh_counts.get(beh, 0) + 1

        assert set(selected_beh_counts.keys()) == expected_strata
        assert all(count >= 1 for count in selected_beh_counts.values())
        if split_name in ("val", "test"):
            assert selected_beh_counts["beh9"] == 1


def test_select_stratified_clip_subset_different_seeds_distinct_selections() -> None:
    splits = _make_synthetic_split_dfs(
        {
            "train": {"beh1": 10, "beh2": 10},
            "val": {"beh1": 5, "beh2": 5},
            "test": {"beh1": 5, "beh2": 5},
        }
    )

    sel_42_a = select_stratified_clip_subset(splits, target_total=16, seed=42)
    sel_42_b = select_stratified_clip_subset(splits, target_total=16, seed=42)
    sel_99 = select_stratified_clip_subset(splits, target_total=16, seed=99)

    assert sel_42_a == sel_42_b
    assert sel_42_a != sel_99
    for selection in (sel_42_a, sel_99):
        assert {s: len(selection[s]) for s in VALID_SPLITS} == {"train": 8, "val": 4, "test": 4}


@pytest.mark.parametrize("target_total", [10, 50])
def test_select_stratified_clip_subset_target_ge_total_returns_all_sorted(
    target_total: int,
) -> None:
    splits = _make_synthetic_split_dfs(
        {
            "train": {"beh1": 3, "beh2": 3},
            "val": {"beh1": 2},
            "test": {"beh2": 2},
        }
    )
    unsorted_splits = {
        split_name: df.iloc[::-1].reset_index(drop=True) for split_name, df in splits.items()
    }

    selected = select_stratified_clip_subset(unsorted_splits, target_total=target_total, seed=42)

    for split_name in VALID_SPLITS:
        expected = sorted(splits[split_name]["clip_id"].astype(str).tolist())
        assert selected[split_name] == expected


def test_select_stratified_clip_subset_target_below_minimum_strata_raises() -> None:
    splits = _make_synthetic_split_dfs(
        {
            "train": {"beh1": 4, "beh2": 4},
            "val": {"beh1": 3, "beh2": 3},
            "test": {"beh1": 2},
        }
    )
    # Minimum feasible clips: train=2 + val=2 + test=1 = 5
    with pytest.raises(ValueError, match="target_total|mínimo|minimo"):
        select_stratified_clip_subset(splits, target_total=4, seed=42)


def test_select_stratified_clip_subset_trimming_when_min_floor_exceeds_target() -> None:
    splits = _make_synthetic_split_dfs(
        {
            "train": {"beh1": 40, "beh2": 1, "beh3": 1, "beh4": 1},
            "val": {"beh1": 1, "beh2": 1},
            "test": {"beh1": 1, "beh2": 1},
        }
    )

    selected = select_stratified_clip_subset(splits, target_total=9, seed=42)

    assert {s: len(selected[s]) for s in VALID_SPLITS} == {"train": 5, "val": 2, "test": 2}
    train_beh_map = dict(
        zip(
            splits["train"]["clip_id"].astype(str),
            splits["train"]["beh_code"].astype(str),
            strict=True,
        )
    )
    train_counts: dict[str, int] = {}
    for clip_id in selected["train"]:
        beh = train_beh_map[clip_id]
        train_counts[beh] = train_counts.get(beh, 0) + 1
    assert train_counts == {"beh1": 2, "beh2": 1, "beh3": 1, "beh4": 1}

    tied_splits = _make_synthetic_split_dfs(
        {
            "train": {"beh1": 25, "beh2": 1, "beh3": 1},
            "val": {"beh1": 25, "beh2": 1, "beh3": 1},
            "test": {"beh1": 1, "beh2": 1},
        }
    )
    tied_selected = select_stratified_clip_subset(tied_splits, target_total=9, seed=42)
    assert sum(len(v) for v in tied_selected.values()) == 9
    assert {s: len(tied_selected[s]) for s in VALID_SPLITS} == {"train": 4, "val": 3, "test": 2}


def test_select_stratified_clip_subset_invalid_inputs_raise() -> None:
    base_splits = _make_synthetic_split_dfs(
        {
            "train": {"beh1": 3},
            "val": {"beh1": 2},
            "test": {"beh1": 2},
        }
    )

    with pytest.raises(ValueError):
        select_stratified_clip_subset({"train": base_splits["train"], "val": base_splits["val"]})

    with pytest.raises(ValueError):
        select_stratified_clip_subset({**base_splits, "dev": base_splits["val"]})

    with pytest.raises(ValueError):
        select_stratified_clip_subset(["not", "a", "mapping"])  # type: ignore[arg-type]

    empty_val = dict(base_splits)
    empty_val["val"] = base_splits["val"].iloc[0:0].copy()
    with pytest.raises(ValueError):
        select_stratified_clip_subset(empty_val)

    missing_col = dict(base_splits)
    missing_col["test"] = base_splits["test"].drop(columns=["beh_code"])
    with pytest.raises(ValueError):
        select_stratified_clip_subset(missing_col)

    blank_clip = dict(base_splits)
    blank_clip["train"] = base_splits["train"].copy()
    blank_clip["train"].loc[0, "clip_id"] = "   "
    with pytest.raises(ValueError):
        select_stratified_clip_subset(blank_clip)

    nan_beh = dict(base_splits)
    nan_beh["train"] = base_splits["train"].copy()
    nan_beh["train"].loc[0, "beh_code"] = None
    with pytest.raises(ValueError):
        select_stratified_clip_subset(nan_beh)

    overlap = {
        "train": base_splits["train"].copy(),
        "val": base_splits["val"].copy(),
        "test": base_splits["test"].copy(),
    }
    overlap["val"].loc[0, "clip_id"] = overlap["train"].loc[0, "clip_id"]
    with pytest.raises(ValueError, match="sobrepos|vazamento|overlap"):
        select_stratified_clip_subset(overlap)

    dup = {
        "train": pd.concat(
            [base_splits["train"], base_splits["train"].iloc[[0]]], ignore_index=True
        ),
        "val": base_splits["val"].copy(),
        "test": base_splits["test"].copy(),
    }
    with pytest.raises(ValueError, match="duplic"):
        select_stratified_clip_subset(dup)

    for bad_target in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="target_total"):
            select_stratified_clip_subset(base_splits, target_total=bad_target)  # type: ignore[arg-type]

    for bad_seed in (-1, False, "42"):
        with pytest.raises(ValueError, match="seed"):
            select_stratified_clip_subset(base_splits, target_total=5, seed=bad_seed)  # type: ignore[arg-type]


def _build_rich_cvb_clip(
    cvb_dir: Path,
    clip_id: str,
    *,
    num_frames: int,
    annotations: list[dict[str, object]],
) -> None:
    """Cria clipe sintético com quadros RGB ricos (apenas índices subamostrados 1 e 7)."""
    ann_dir = cvb_dir / "annotations" / clip_id / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = cvb_dir / "raw_frames" / clip_id
    frames_dir.mkdir(parents=True, exist_ok=True)

    images = [
        {
            "id": idx,
            "file_name": f"cattle/raw_frames_15sec_subset1/{clip_id}/img_{idx:05d}.jpg",
            "width": 640,
            "height": 360,
        }
        for idx in range(1, num_frames + 1)
    ]

    for idx in range(1, num_frames + 1, DEFAULT_STRIDE):
        _make_rich_rgb_image(640, 360).save(
            frames_dir / f"img_{idx:05d}.jpg",
            format="JPEG",
            quality=90,
        )

    payload = {
        "categories": [{"id": 1, "name": "cow", "supercategory": ""}],
        "images": images,
        "annotations": annotations,
    }
    (ann_dir / "instances_default.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def _create_multi_clip_raw_fixture(
    root: Path,
) -> tuple[Path, Path, dict[str, list[str]]]:
    """Cria CVB bruto sintético com 12 clipes (train=6, val=3, test=3) e 2 beh_codes/split."""
    cvb_dir = root / "cvb_raw"
    splits_dir = root / "splits"

    clip_specs = [
        # (split, idx, beh_code, num_frames, frame1_boxes, frame7_boxes)
        ("train", 1, "beh1", 7, 2, 0),
        ("train", 2, "beh1", 8, 1, 1),
        ("train", 3, "beh1", 9, 0, 0),
        ("train", 4, "beh2", 10, 3, 1),
        ("train", 5, "beh2", 11, 0, 2),
        ("train", 6, "beh2", 12, 1, 0),
        ("val", 7, "beh1", 7, 2, 0),
        ("val", 8, "beh1", 8, 0, 1),
        ("val", 9, "beh2", 9, 1, 1),
        ("test", 10, "beh1", 10, 0, 0),
        ("test", 11, "beh2", 11, 2, 1),
        ("test", 12, "beh2", 12, 1, 0),
    ]

    rows_by_split: dict[str, list[dict[str, object]]] = {s: [] for s in VALID_SPLITS}
    clips_by_split: dict[str, list[str]] = {s: [] for s in VALID_SPLITS}

    ann_counter = 1
    for split_name, idx, beh_code, num_frames, f1_boxes, f7_boxes in clip_specs:
        clip_id = f"{idx:04d}_cam1_20200322_{idx:06d}_{beh_code}_ani1_ins1_cut_1"
        annotations: list[dict[str, object]] = []
        for box_idx in range(f1_boxes):
            annotations.append(
                {
                    "id": ann_counter,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [32.0 + box_idx * 40.0, 36.0, 64.0, 72.0],
                }
            )
            ann_counter += 1
        for box_idx in range(f7_boxes):
            annotations.append(
                {
                    "id": ann_counter,
                    "image_id": 7,
                    "category_id": 1,
                    "bbox": [64.0 + box_idx * 40.0, 72.0, 96.0, 54.0],
                }
            )
            ann_counter += 1

        _build_rich_cvb_clip(cvb_dir, clip_id, num_frames=num_frames, annotations=annotations)
        rows_by_split[split_name].append(_make_split_row(clip_id, beh_code, num_frames, split_name))
        clips_by_split[split_name].append(clip_id)

    _write_synthetic_cvb_splits(splits_dir, rows_by_split)
    return cvb_dir, splits_dir, clips_by_split


def _create_multi_clip_packaging_fixture(
    root: Path,
) -> tuple[Path, Path, Path, dict[str, list[str]]]:
    """Cria dataset derivado com 12 clipes (train=6, val=3, test=3) e 2 beh_codes por split."""
    cvb_dir, splits_dir, clips_by_split = _create_multi_clip_raw_fixture(root)
    derived_dir = root / "derived_yolo"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir, seed=42)
    return cvb_dir, splits_dir, derived_dir, clips_by_split


def _compute_expected_stats_from_disk(
    dataset_dir: Path,
    splits_dir: Path,
    expected_clips_by_split: dict[str, list[str]],
) -> tuple[dict[str, dict[str, object]], dict[str, int]]:
    """Calcula contagens esperadas a partir dos CSVs congelados e arquivos restantes em disco."""
    split_dfs = {s: load_cvb_split(s, splits_dir=splits_dir) for s in VALID_SPLITS}
    per_split: dict[str, dict[str, object]] = {}
    totals = {
        "boxes": 0,
        "clips": 0,
        "empty_label_frames": 0,
        "raw_frames": 0,
        "sampled_frames": 0,
    }

    for split_name in VALID_SPLITS:
        selected = sorted(expected_clips_by_split[split_name])
        df = split_dfs[split_name]
        df_sub = df[df["clip_id"].astype(str).isin(selected)]
        beh_counts: dict[str, int] = {}
        for beh in sorted(df_sub["beh_code"].astype(str).tolist()):
            beh_counts[beh] = beh_counts.get(beh, 0) + 1
        raw_frames = int(df_sub["num_frames"].astype(int).sum())

        lbl_files = sorted((dataset_dir / "labels" / split_name).glob("*.txt"))
        boxes = 0
        empty_frames = 0
        for lbl in lbl_files:
            lines = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                boxes += len(lines)
            else:
                empty_frames += 1

        split_entry: dict[str, object] = {
            "beh_code_counts": beh_counts,
            "boxes": boxes,
            "clip_ids": selected,
            "clips": len(selected),
            "empty_label_frames": empty_frames,
            "raw_frames": raw_frames,
            "sampled_frames": len(lbl_files),
        }
        per_split[split_name] = split_entry
        totals["boxes"] += boxes
        totals["clips"] += len(selected)
        totals["empty_label_frames"] += empty_frames
        totals["raw_frames"] += raw_frames
        totals["sampled_frames"] += len(lbl_files)

    return per_split, totals


def test_package_yolo_dataset_normal_hybrid_zip_and_extraction_parity(tmp_path: Path) -> None:
    cvb_dir, splits_dir, _ = _create_end_to_end_fixture(tmp_path)
    derived_dir = tmp_path / "derived_yolo"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir)
    shutil.rmtree(cvb_dir)

    archive_path = tmp_path / "packages" / "cvb_yolo_5fps_640.zip"
    expected_before_files = {
        p.relative_to(derived_dir).as_posix(): p.read_bytes()
        for p in derived_dir.rglob("*")
        if p.is_file() and p.name != "preprocessing_manifest.json"
    }

    manifest = package_yolo_dataset(
        derived_dir,
        archive_path,
        splits_dir=splits_dir,
    )

    assert archive_path.is_file()
    actual_size = archive_path.stat().st_size
    actual_sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()

    assert manifest["contingency_applied"] is False
    assert manifest["contingency_note"] is None
    assert manifest["archive_size_bytes"] == actual_size
    assert manifest["archive_sha256"] == actual_sha256
    assert manifest["archive_path"] == "packages/cvb_yolo_5fps_640.zip"

    on_disk_bytes = (derived_dir / "preprocessing_manifest.json").read_bytes()
    assert b"\r\n" not in on_disk_bytes
    assert on_disk_bytes.decode("utf-8") == (
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )

    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = zf.infolist()
        names = [info.filename for info in infos]
        assert names == sorted(names)
        assert "data.yaml" in names
        assert "preprocessing_manifest.json" in names

        for info in infos:
            assert "\\" not in info.filename
            assert not info.filename.startswith("/")
            assert ":" not in info.filename
            suffix = Path(info.filename).suffix.lower()
            if suffix in {".jpg", ".jpeg"}:
                assert info.compress_type == zipfile.ZIP_STORED
            else:
                assert info.compress_type == zipfile.ZIP_DEFLATED

        zip_manifest = json.loads(zf.read("preprocessing_manifest.json").decode("utf-8"))
        assert zip_manifest["contingency_applied"] is False
        assert zip_manifest["archive_path"] is None
        assert zip_manifest["archive_size_bytes"] is None
        assert zip_manifest["archive_sha256"] is None

        extracted_dir = tmp_path / "extracted"
        zf.extractall(extracted_dir)

    extracted_files = {
        p.relative_to(extracted_dir).as_posix(): p.read_bytes()
        for p in extracted_dir.rglob("*")
        if p.is_file() and p.name != "preprocessing_manifest.json"
    }
    assert extracted_files == expected_before_files

    for split_name in VALID_SPLITS:
        img_stems = {p.stem for p in (extracted_dir / "images" / split_name).glob("*.jpg")}
        lbl_stems = {p.stem for p in (extracted_dir / "labels" / split_name).glob("*.txt")}
        assert img_stems == lbl_stems
        assert len(img_stems) > 0


def test_package_yolo_dataset_outside_parent_uses_archive_filename(tmp_path: Path) -> None:
    cvb_dir, splits_dir, _ = _create_end_to_end_fixture(tmp_path)
    derived_dir = tmp_path / "nested" / "derived_yolo"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir)

    archive_path = tmp_path / "external_out" / "cvb_yolo.zip"
    manifest = package_yolo_dataset(derived_dir, archive_path, splits_dir=splits_dir)

    assert manifest["archive_path"] == "cvb_yolo.zip"
    assert manifest["archive_size_bytes"] == archive_path.stat().st_size


def test_package_yolo_dataset_auto_contingency_without_raw_data(tmp_path: Path) -> None:
    cvb_dir, splits_dir, derived_dir, _ = _create_multi_clip_packaging_fixture(tmp_path)
    shutil.rmtree(cvb_dir)

    splits_dfs = {s: load_cvb_split(s, splits_dir=splits_dir) for s in VALID_SPLITS}
    expected_subset = select_stratified_clip_subset(splits_dfs, target_total=8, seed=42)

    total_jpg_bytes = sum(p.stat().st_size for p in derived_dir.glob("images/*/*.jpg"))
    ceiling_bytes = int(total_jpg_bytes * 0.85)
    archive_path = tmp_path / "cvb_contingency.zip"

    manifest = package_yolo_dataset(
        derived_dir,
        archive_path,
        max_archive_bytes=ceiling_bytes,
        splits_dir=splits_dir,
        contingency_clips=8,
        seed=42,
    )

    assert archive_path.is_file()
    actual_size = archive_path.stat().st_size
    actual_sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    assert actual_size <= ceiling_bytes

    assert manifest["contingency_applied"] is True
    assert isinstance(manifest["contingency_note"], str)
    assert manifest["contingency_note"].strip() != ""
    assert str(ceiling_bytes) in manifest["contingency_note"]
    assert "seed=42" in manifest["contingency_note"]
    assert "8" in manifest["contingency_note"]
    assert manifest["selected_clips_by_split"] == expected_subset
    assert manifest["archive_size_bytes"] == actual_size
    assert manifest["archive_sha256"] == actual_sha256
    assert manifest["archive_path"] == "cvb_contingency.zip"

    on_disk_manifest = json.loads(
        (derived_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
    )
    assert on_disk_manifest == manifest

    with zipfile.ZipFile(archive_path, "r") as zf:
        zip_manifest = json.loads(zf.read("preprocessing_manifest.json").decode("utf-8"))
        assert zip_manifest["contingency_applied"] is True
        assert zip_manifest["contingency_note"] == manifest["contingency_note"]
        assert zip_manifest["selected_clips_by_split"] == expected_subset
        assert zip_manifest["archive_path"] is None
        assert zip_manifest["archive_size_bytes"] is None
        assert zip_manifest["archive_sha256"] is None

        zip_names = set(zf.namelist())
        for split_name in VALID_SPLITS:
            expected_clips = set(expected_subset[split_name])
            zip_imgs = {
                PurePosixPath(n).stem for n in zip_names if n.startswith(f"images/{split_name}/")
            }
            zip_lbls = {
                PurePosixPath(n).stem for n in zip_names if n.startswith(f"labels/{split_name}/")
            }
            assert zip_imgs == zip_lbls
            assert {s.rsplit("__", 1)[0] for s in zip_imgs} == expected_clips

    seen_clips_by_split: dict[str, set[str]] = {}
    for split_name in VALID_SPLITS:
        disk_imgs = {p.stem for p in (derived_dir / "images" / split_name).glob("*.jpg")}
        disk_lbls = {p.stem for p in (derived_dir / "labels" / split_name).glob("*.txt")}
        assert disk_imgs == disk_lbls
        seen_clips = {stem.rsplit("__", 1)[0] for stem in disk_imgs}
        assert seen_clips == set(expected_subset[split_name])
        seen_clips_by_split[split_name] = seen_clips

        split_df = splits_dfs[split_name]
        beh_lookup = dict(
            zip(split_df["clip_id"].astype(str), split_df["beh_code"].astype(str), strict=True)
        )
        assert {beh_lookup[cid] for cid in seen_clips} == {"beh1", "beh2"}

    assert seen_clips_by_split["train"].isdisjoint(seen_clips_by_split["val"])
    assert seen_clips_by_split["train"].isdisjoint(seen_clips_by_split["test"])
    assert seen_clips_by_split["val"].isdisjoint(seen_clips_by_split["test"])

    expected_splits, expected_totals = _compute_expected_stats_from_disk(
        derived_dir, splits_dir, expected_subset
    )
    for split_name in VALID_SPLITS:
        for key, expected_val in expected_splits[split_name].items():
            assert manifest["splits"][split_name][key] == expected_val
            assert zip_manifest["splits"][split_name][key] == expected_val
    for key, expected_val in expected_totals.items():
        assert manifest["totals"][key] == expected_val
        assert zip_manifest["totals"][key] == expected_val


def test_package_yolo_dataset_proactive_max_clips_trigger(tmp_path: Path) -> None:
    cvb_dir, splits_dir, derived_dir, _ = _create_multi_clip_packaging_fixture(tmp_path)
    shutil.rmtree(cvb_dir)

    splits_dfs = {s: load_cvb_split(s, splits_dir=splits_dir) for s in VALID_SPLITS}
    expected_subset = select_stratified_clip_subset(splits_dfs, target_total=8, seed=77)
    archive_path = tmp_path / "proactive.zip"

    manifest = package_yolo_dataset(
        derived_dir,
        archive_path,
        max_archive_bytes=10_000_000_000,
        splits_dir=splits_dir,
        max_clips=8,
        seed=77,
    )

    assert manifest["contingency_applied"] is True
    assert isinstance(manifest["contingency_note"], str)
    assert manifest["contingency_note"].strip() != ""
    assert "seed=77" in manifest["contingency_note"]
    assert "8" in manifest["contingency_note"]
    assert manifest["selected_clips_by_split"] == expected_subset
    assert manifest["totals"]["clips"] == 8

    with zipfile.ZipFile(archive_path, "r") as zf:
        zip_manifest = json.loads(zf.read("preprocessing_manifest.json").decode("utf-8"))
        assert zip_manifest["contingency_applied"] is True
        assert zip_manifest["selected_clips_by_split"] == expected_subset

    for split_name in VALID_SPLITS:
        disk_clips = {
            p.stem.rsplit("__", 1)[0] for p in (derived_dir / "images" / split_name).glob("*.jpg")
        }
        assert disk_clips == set(expected_subset[split_name])


def test_package_yolo_dataset_max_clips_ge_total_does_not_trigger_contingency(
    tmp_path: Path,
) -> None:
    cvb_dir, splits_dir, _ = _create_end_to_end_fixture(tmp_path)
    derived_dir = tmp_path / "derived_yolo"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir)

    archive_path = tmp_path / "full.zip"
    manifest = package_yolo_dataset(
        derived_dir,
        archive_path,
        splits_dir=splits_dir,
        max_clips=10,
    )

    assert manifest["contingency_applied"] is False
    assert manifest["contingency_note"] is None
    assert manifest["totals"]["clips"] == 4


def test_package_yolo_dataset_proactive_restricts_to_present_subset_clips(tmp_path: Path) -> None:
    cvb_dir, splits_dir, derived_dir, clips_by_split = _create_multi_clip_packaging_fixture(
        tmp_path
    )
    shutil.rmtree(cvb_dir)

    # Remove 2 train clips manually via an earlier proactive call (12 -> 10 clips)
    first_zip = tmp_path / "first_10.zip"
    package_yolo_dataset(derived_dir, first_zip, splits_dir=splits_dir, max_clips=10, seed=42)
    # Reset contingency flag to simulate an already-subsetted derived dir packaged further to 8
    manifest_path = derived_dir / "preprocessing_manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["contingency_applied"] = False
    manifest_data["contingency_note"] = None
    manifest_path.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")

    present_clips = {
        s: sorted({p.stem.rsplit("__", 1)[0] for p in (derived_dir / "images" / s).glob("*.jpg")})
        for s in VALID_SPLITS
    }
    assert sum(len(v) for v in present_clips.values()) == 10
    assert set(present_clips["train"]).issubset(set(clips_by_split["train"]))

    second_zip = tmp_path / "second_8.zip"
    manifest = package_yolo_dataset(
        derived_dir, second_zip, splits_dir=splits_dir, max_clips=8, seed=99
    )

    assert manifest["contingency_applied"] is True
    assert manifest["totals"]["clips"] == 8
    for s in VALID_SPLITS:
        assert set(manifest["selected_clips_by_split"][s]).issubset(set(present_clips[s]))


def test_package_yolo_dataset_still_exceeds_ceiling_raises(tmp_path: Path) -> None:
    cvb_dir, splits_dir, derived_dir, _ = _create_multi_clip_packaging_fixture(tmp_path)
    shutil.rmtree(cvb_dir)

    archive_path = tmp_path / "too_small.zip"
    with pytest.raises(ValueError, match="max_archive_bytes|100"):
        package_yolo_dataset(
            derived_dir,
            archive_path,
            max_archive_bytes=100,
            splits_dir=splits_dir,
            contingency_clips=8,
            seed=42,
        )

    # Also raises when current_total_clips <= contingency_clips and still exceeds ceiling
    cvb_dir2, splits_dir2, _ = _create_end_to_end_fixture(tmp_path / "case2")
    derived2 = tmp_path / "case2" / "derived"
    preprocess_cvb_dataset(cvb_dir2, derived2, splits_dir=splits_dir2)
    with pytest.raises(ValueError, match="max_archive_bytes|50"):
        package_yolo_dataset(
            derived2,
            tmp_path / "case2" / "too_small2.zip",
            max_archive_bytes=50,
            splits_dir=splits_dir2,
            contingency_clips=10,
        )


def test_package_yolo_dataset_guards_and_validation_errors(tmp_path: Path) -> None:
    cvb_dir, splits_dir, _ = _create_end_to_end_fixture(tmp_path)
    derived_dir = tmp_path / "derived_yolo"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir)

    with pytest.raises(ValueError, match="archive_path"):
        package_yolo_dataset(derived_dir, derived_dir / "inside.zip", splits_dir=splits_dir)

    with pytest.raises(ValueError, match="archive_path"):
        package_yolo_dataset(
            derived_dir, derived_dir / "images" / "inside.zip", splits_dir=splits_dir
        )

    with pytest.raises(ValueError, match="archive_path"):
        package_yolo_dataset(derived_dir, derived_dir, splits_dir=splits_dir)

    existing_dir_target = tmp_path / "existing_dir"
    existing_dir_target.mkdir()
    with pytest.raises(ValueError, match="archive_path"):
        package_yolo_dataset(derived_dir, existing_dir_target, splits_dir=splits_dir)

    with pytest.raises(FileNotFoundError):
        package_yolo_dataset(
            tmp_path / "missing_derived", tmp_path / "out.zip", splits_dir=splits_dir
        )

    no_yaml = tmp_path / "no_yaml"
    shutil.copytree(derived_dir, no_yaml)
    (no_yaml / "data.yaml").unlink()
    with pytest.raises(FileNotFoundError, match="data.yaml"):
        package_yolo_dataset(no_yaml, tmp_path / "no_yaml.zip", splits_dir=splits_dir)

    no_manifest = tmp_path / "no_manifest"
    shutil.copytree(derived_dir, no_manifest)
    (no_manifest / "preprocessing_manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="preprocessing_manifest.json"):
        package_yolo_dataset(no_manifest, tmp_path / "no_manifest.zip", splits_dir=splits_dir)

    bad_manifest = tmp_path / "bad_manifest"
    shutil.copytree(derived_dir, bad_manifest)
    (bad_manifest / "preprocessing_manifest.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="preprocessing_manifest.json"):
        package_yolo_dataset(bad_manifest, tmp_path / "bad_manifest.zip", splits_dir=splits_dir)

    missing_split_dir = tmp_path / "missing_split"
    shutil.copytree(derived_dir, missing_split_dir)
    shutil.rmtree(missing_split_dir / "labels" / "val")
    with pytest.raises(FileNotFoundError):
        package_yolo_dataset(
            missing_split_dir, tmp_path / "missing_split.zip", splits_dir=splits_dir
        )

    out_zip = tmp_path / "valid_out.zip"
    for bad_max_bytes in (0, -10, True):
        with pytest.raises(ValueError, match="max_archive_bytes"):
            package_yolo_dataset(
                derived_dir,
                out_zip,
                max_archive_bytes=bad_max_bytes,  # type: ignore[arg-type]
                splits_dir=splits_dir,
            )

    for bad_cont in (0, -1, False):
        with pytest.raises(ValueError, match="contingency_clips"):
            package_yolo_dataset(
                derived_dir,
                out_zip,
                contingency_clips=bad_cont,  # type: ignore[arg-type]
                splits_dir=splits_dir,
            )

    for bad_max_clips in (0, -3, True):
        with pytest.raises(ValueError, match="max_clips"):
            package_yolo_dataset(
                derived_dir,
                out_zip,
                max_clips=bad_max_clips,  # type: ignore[arg-type]
                splits_dir=splits_dir,
            )

    for bad_seed in (-1, False):
        with pytest.raises(ValueError, match="seed"):
            package_yolo_dataset(
                derived_dir,
                out_zip,
                seed=bad_seed,  # type: ignore[arg-type]
                splits_dir=splits_dir,
            )


def test_package_yolo_dataset_repackaging_clears_zip_archive_fields_and_respects_prior_contingency(
    tmp_path: Path,
) -> None:
    cvb_dir, splits_dir, derived_dir, _ = _create_multi_clip_packaging_fixture(tmp_path)
    shutil.rmtree(cvb_dir)

    first_zip = tmp_path / "first.zip"
    first_manifest = package_yolo_dataset(
        derived_dir,
        first_zip,
        splits_dir=splits_dir,
        max_clips=10,
        seed=42,
    )
    assert first_manifest["archive_path"] == "first.zip"
    assert first_manifest["contingency_applied"] is True

    # Re-packaging keeps contingency_applied=True and archive_* null inside second zip
    second_zip = tmp_path / "second.zip"
    second_manifest = package_yolo_dataset(
        derived_dir,
        second_zip,
        splits_dir=splits_dir,
    )
    assert second_manifest["archive_path"] == "second.zip"
    assert second_manifest["contingency_applied"] is True
    assert second_manifest["archive_sha256"] == hashlib.sha256(second_zip.read_bytes()).hexdigest()

    with zipfile.ZipFile(second_zip, "r") as zf:
        zip_manifest = json.loads(zf.read("preprocessing_manifest.json").decode("utf-8"))
        assert zip_manifest["archive_path"] is None
        assert zip_manifest["archive_size_bytes"] is None
        assert zip_manifest["archive_sha256"] is None
        assert zip_manifest["contingency_applied"] is True

    # Already-applied contingency cannot trigger automatic reduction again if ceiling is too small
    with pytest.raises(ValueError, match="max_archive_bytes"):
        package_yolo_dataset(
            derived_dir,
            tmp_path / "too_small_after_contingency.zip",
            max_archive_bytes=100,
            splits_dir=splits_dir,
            contingency_clips=8,
        )


def test_package_yolo_dataset_post_hoc_contingency_nulls_pruned_optional_counts(
    tmp_path: Path,
) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_multi_clip_raw_fixture(tmp_path)

    # Keep 6 train, 1 val, 2 test (test has 2 strata so min=2): max_clips=6 prunes
    # train (6->3) while leaving val (1->1) and test (2->2) unchanged.
    train_clips = clips_by_split["train"]
    val_keep = clips_by_split["val"][0]
    test_clips = clips_by_split["test"][:2]

    kept_rows = {
        "train": [
            _make_split_row(cid, "beh1" if idx < 3 else "beh2", 7 + idx, "train")
            for idx, cid in enumerate(train_clips)
        ],
        "val": [_make_split_row(val_keep, "beh1", 7, "val")],
        "test": [
            _make_split_row(test_clips[0], "beh1", 10, "test"),
            _make_split_row(test_clips[1], "beh2", 11, "test"),
        ],
    }
    _write_synthetic_cvb_splits(splits_dir, kept_rows)

    # Add 1 clamped + 1 degenerate box to train_clips[0] and 1 clamped box to val_keep
    for cid, anns in (
        (
            train_clips[0],
            [
                {"id": 9001, "image_id": 1, "category_id": 1, "bbox": [-6.0, 20.0, 40.0, 40.0]},
                {"id": 9002, "image_id": 1, "category_id": 1, "bbox": [10.0, 10.0, 0.0, 20.0]},
            ],
        ),
        (
            val_keep,
            [
                {"id": 9003, "image_id": 1, "category_id": 1, "bbox": [-4.0, 20.0, 40.0, 40.0]},
            ],
        ),
    ):
        json_path = cvb_dir / "annotations" / cid / "annotations" / "instances_default.json"
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        payload["annotations"].extend(anns)
        json_path.write_text(json.dumps(payload), encoding="utf-8")

    derived_dir = tmp_path / "derived_pruned_counts"
    initial_manifest = preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir, seed=42)
    assert initial_manifest["splits"]["train"]["clamped_boxes"] == 1
    assert initial_manifest["splits"]["train"]["dropped_degenerate_boxes"] == 1
    assert initial_manifest["splits"]["val"]["clamped_boxes"] == 1
    assert initial_manifest["splits"]["test"]["clamped_boxes"] == 0

    archive_path = tmp_path / "pruned_counts.zip"
    packaged = package_yolo_dataset(
        derived_dir,
        archive_path,
        splits_dir=splits_dir,
        max_clips=6,
        seed=42,
    )

    assert packaged["splits"]["train"]["clips"] == 3
    assert packaged["splits"]["val"]["clips"] == 1
    assert packaged["splits"]["test"]["clips"] == 2
    assert packaged["splits"]["train"]["clamped_boxes"] is None
    assert packaged["splits"]["train"]["dropped_degenerate_boxes"] is None
    assert packaged["splits"]["val"]["clamped_boxes"] == 1
    assert packaged["splits"]["val"]["dropped_degenerate_boxes"] == 0
    assert packaged["splits"]["test"]["clamped_boxes"] == 0
    assert packaged["totals"]["clamped_boxes"] is None
    assert packaged["totals"]["dropped_degenerate_boxes"] is None


def test_package_yolo_dataset_stores_jpeg_extension_with_zip_stored(tmp_path: Path) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_end_to_end_fixture(tmp_path)
    derived_dir = tmp_path / "derived_jpeg"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir)

    clip_v1 = clips_by_split["val"][0]
    jpg_path = derived_dir / "images" / "val" / f"{clip_v1}__img_00001.jpg"
    jpeg_path = derived_dir / "images" / "val" / f"{clip_v1}__img_00001.jpeg"
    jpg_path.rename(jpeg_path)

    archive_path = tmp_path / "with_jpeg.zip"
    package_yolo_dataset(derived_dir, archive_path, splits_dir=splits_dir)

    with zipfile.ZipFile(archive_path, "r") as zf:
        jpeg_info = zf.getinfo(f"images/val/{clip_v1}__img_00001.jpeg")
        assert jpeg_info.compress_type == zipfile.ZIP_STORED

    summary = validate_yolo_dataset(derived_dir, archive_path=archive_path)
    assert summary["valid"] is True


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("0 0.200000 0.200000 0.200000 0.200000", (0, 0.2, 0.2, 0.2, 0.2)),
        ("0 0.500000 0.500000 1.000000 1.000000", (0, 0.5, 0.5, 1.0, 1.0)),
        ("0 0.100000 0.900000 0.200000 0.200000", (0, 0.1, 0.9, 0.2, 0.2)),
        ("0 0.000500 0.999500 0.001000 0.001000", (0, 0.0005, 0.9995, 0.001, 0.001)),
    ],
)
def test_validate_yolo_label_line_accepts_valid_lines(
    line: str,
    expected: tuple[int, float, float, float, float],
) -> None:
    assert validate_yolo_label_line(line) == expected


def test_validate_yolo_label_line_supports_allowed_class_ids_and_edge_epsilon() -> None:
    assert validate_yolo_label_line("2 0.5 0.5 0.25 0.25", allowed_class_ids={0, 2}) == (
        2,
        0.5,
        0.5,
        0.25,
        0.25,
    )
    # Within default 1e-9 epsilon (0.1 - 0.2000000005 / 2 = -2.5e-10)
    parsed = validate_yolo_label_line("0 0.1 0.5 0.2000000005 0.2")
    assert parsed[0] == 0
    with pytest.raises(ValueError, match="borda|cx - w/2"):
        validate_yolo_label_line(
            "0 0.1 0.5 0.2000000005 0.2",
            file_path="labels/train/eps.txt",
            line_number=4,
            edge_epsilon=0.0,
        )


@pytest.mark.parametrize(
    ("bad_line", "reason_pattern"),
    [
        ("", "5 tokens"),
        ("0 0.5 0.5 0.2", "5 tokens"),
        ("0 0.5 0.5 0.2 0.2 0.9", "5 tokens"),
        ("1 0.5 0.5 0.2 0.2", "class_id"),
        ("0.0 0.5 0.5 0.2 0.2", "class_id"),
        ("cow 0.5 0.5 0.2 0.2", "class_id"),
        ("0 -0.01 0.5 0.1 0.1", "cx"),
        ("0 1.01 0.5 0.1 0.1", "cx"),
        ("0 0.5 -0.01 0.1 0.1", "cy"),
        ("0 0.5 1.01 0.1 0.1", "cy"),
        ("0 0.5 0.5 0.0 0.1", "w"),
        ("0 0.5 0.5 -0.1 0.1", "w"),
        ("0 0.5 0.5 0.1 0.0", "h"),
        ("0 0.5 0.5 0.1 -0.1", "h"),
        ("0 0.5 0.5 1.01 0.1", "w"),
        ("0 0.5 0.5 0.1 1.01", "h"),
        ("0 0.05 0.5 0.2 0.2", "cx - w/2"),
        ("0 0.95 0.5 0.2 0.2", r"cx \+ w/2"),
        ("0 0.5 0.05 0.2 0.2", "cy - h/2"),
        ("0 0.5 0.95 0.2 0.2", r"cy \+ h/2"),
        ("0 nan 0.5 0.2 0.2", "finito"),
        ("0 0.5 inf 0.2 0.2", "finito"),
        ("0 0.5 0.5 -inf 0.2", "finito"),
        ("0 0.5 0.5 0.2 abc", "finito"),
    ],
)
def test_validate_yolo_label_line_rejects_invalid_lines_with_location_and_reason(
    bad_line: str,
    reason_pattern: str,
) -> None:
    fake_file = "labels/train/clip_01__img_00001.txt"
    with pytest.raises(ValueError) as exc_info:
        validate_yolo_label_line(bad_line, file_path=fake_file, line_number=7)

    msg = str(exc_info.value)
    assert fake_file in msg
    assert "7" in msg
    assert re.search(reason_pattern, msg, flags=re.IGNORECASE), msg


def _rewrite_zip_with_overrides(
    src_zip: Path,
    dst_zip: Path,
    *,
    drop_members: set[str] | None = None,
    rename_members: dict[str, str] | None = None,
    compress_overrides: dict[str, int] | None = None,
    content_overrides: dict[str, bytes] | None = None,
    extra_members: list[tuple[str, bytes, int]] | None = None,
) -> None:
    drop = drop_members or set()
    rename = rename_members or {}
    comp_map = compress_overrides or {}
    data_map = content_overrides or {}
    with (
        zipfile.ZipFile(src_zip, "r") as zin,
        zipfile.ZipFile(dst_zip, "w", allowZip64=True) as zout,
    ):
        for info in zin.infolist():
            if info.filename in drop:
                continue
            target_name = rename.get(info.filename, info.filename)
            payload = data_map.get(info.filename, zin.read(info.filename))
            compress_type = comp_map.get(info.filename, info.compress_type)
            zi = zipfile.ZipInfo(target_name)
            zi.filename = target_name
            zout.writestr(zi, payload, compress_type=compress_type)
        for name, payload, compress_type in extra_members or []:
            zi = zipfile.ZipInfo(name)
            zi.filename = name
            zout.writestr(zi, payload, compress_type=compress_type)


def test_validate_yolo_dataset_valid_directory_and_archive(tmp_path: Path) -> None:
    cvb_dir, splits_dir, _ = _create_end_to_end_fixture(tmp_path)
    derived_dir = tmp_path / "derived_yolo"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir)

    dir_summary = validate_yolo_dataset(derived_dir)
    assert dir_summary == {
        "valid": True,
        "splits": {
            "train": {"clips": 2, "sampled_frames": 4, "boxes": 4, "empty_label_frames": 2},
            "val": {"clips": 1, "sampled_frames": 1, "boxes": 1, "empty_label_frames": 0},
            "test": {"clips": 1, "sampled_frames": 2, "boxes": 1, "empty_label_frames": 1},
        },
        "totals": {"clips": 4, "sampled_frames": 7, "boxes": 6, "empty_label_frames": 3},
        "archive_checked": False,
        "archive_size_bytes": None,
        "archive_sha256": None,
    }

    archive_path = tmp_path / "cvb_yolo.zip"
    manifest = package_yolo_dataset(derived_dir, archive_path, splits_dir=splits_dir)

    full_summary = validate_yolo_dataset(
        derived_dir,
        archive_path=archive_path,
        max_archive_bytes=manifest["archive_size_bytes"],
    )
    assert full_summary == {
        "valid": True,
        "splits": dir_summary["splits"],
        "totals": dir_summary["totals"],
        "archive_checked": True,
        "archive_size_bytes": manifest["archive_size_bytes"],
        "archive_sha256": manifest["archive_sha256"],
    }


def test_validate_yolo_dataset_rejects_corrupted_label_line_with_file_line_and_reason(
    tmp_path: Path,
) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_end_to_end_fixture(tmp_path)
    derived_dir = tmp_path / "derived_yolo"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir)

    clip_t1 = clips_by_split["train"][0]
    target_label = derived_dir / "labels" / "train" / f"{clip_t1}__img_00001.txt"
    lines = target_label.read_text(encoding="utf-8").splitlines()
    lines[1] = "0 0.950000 0.500000 0.200000 0.100000"
    target_label.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        validate_yolo_dataset(derived_dir)

    msg = str(exc_info.value)
    assert f"{clip_t1}__img_00001.txt" in msg
    assert "2" in msg
    assert "cx + w/2" in msg

    # Blank line inside non-empty label file must also be rejected
    lines[1] = ""
    target_label.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError) as blank_exc:
        validate_yolo_dataset(derived_dir)
    assert f"{clip_t1}__img_00001.txt" in str(blank_exc.value)
    assert "2" in str(blank_exc.value)


def test_validate_yolo_dataset_rejects_parity_stem_and_extension_violations(
    tmp_path: Path,
) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_end_to_end_fixture(tmp_path)
    derived_dir = tmp_path / "derived_yolo"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir)
    clip_t1 = clips_by_split["train"][0]

    # Missing label file
    missing_lbl_dir = tmp_path / "missing_lbl"
    shutil.copytree(derived_dir, missing_lbl_dir)
    (missing_lbl_dir / "labels" / "train" / f"{clip_t1}__img_00007.txt").unlink()
    with pytest.raises(ValueError, match="paridade|ausente"):
        validate_yolo_dataset(missing_lbl_dir)

    # Orphan label file
    orphan_lbl_dir = tmp_path / "orphan_lbl"
    shutil.copytree(derived_dir, orphan_lbl_dir)
    (orphan_lbl_dir / "labels" / "val" / "orphan_clip__img_00001.txt").write_text(
        "", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="paridade|órfã|orfa"):
        validate_yolo_dataset(orphan_lbl_dir)

    # Bad stem without '__'
    bad_stem_dir = tmp_path / "bad_stem"
    shutil.copytree(derived_dir, bad_stem_dir)
    shutil.copy2(
        bad_stem_dir / "images" / "val" / f"{clips_by_split['val'][0]}__img_00001.jpg",
        bad_stem_dir / "images" / "val" / "flatname.jpg",
    )
    (bad_stem_dir / "labels" / "val" / "flatname.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="stem|<clip_id>__<frame_stem>"):
        validate_yolo_dataset(bad_stem_dir)

    # Unexpected extension in images/
    bad_ext_dir = tmp_path / "bad_ext"
    shutil.copytree(derived_dir, bad_ext_dir)
    (bad_ext_dir / "images" / "train" / f"{clip_t1}__extra.png").write_bytes(b"png")
    with pytest.raises(ValueError, match="extensão|extensao|inesperad"):
        validate_yolo_dataset(bad_ext_dir)

    # Empty clip_id around '__' (e.g., '__img_00001.jpg')
    empty_clip_dir = tmp_path / "empty_clip_id"
    shutil.copytree(derived_dir, empty_clip_dir)
    shutil.copy2(
        empty_clip_dir / "images" / "val" / f"{clips_by_split['val'][0]}__img_00001.jpg",
        empty_clip_dir / "images" / "val" / "__img_00001.jpg",
    )
    (empty_clip_dir / "labels" / "val" / "__img_00001.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="clip_id ou frame_stem vazio"):
        validate_yolo_dataset(empty_clip_dir)

    # Empty frame_stem around '__' (e.g., 'clip_01__.jpg')
    empty_frame_dir = tmp_path / "empty_frame_stem"
    shutil.copytree(derived_dir, empty_frame_dir)
    shutil.copy2(
        empty_frame_dir / "images" / "val" / f"{clips_by_split['val'][0]}__img_00001.jpg",
        empty_frame_dir / "images" / "val" / "clip_01__.jpg",
    )
    (empty_frame_dir / "labels" / "val" / "clip_01__.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="clip_id ou frame_stem vazio"):
        validate_yolo_dataset(empty_frame_dir)


def test_validate_yolo_dataset_rejects_corrupt_manifest_json(tmp_path: Path) -> None:
    cvb_dir, splits_dir, _ = _create_end_to_end_fixture(tmp_path)
    derived_dir = tmp_path / "derived_yolo"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir)
    (derived_dir / "preprocessing_manifest.json").write_text("{corrupt json", encoding="utf-8")

    with pytest.raises(ValueError, match="preprocessing_manifest\\.json"):
        validate_yolo_dataset(derived_dir)


def test_validate_yolo_dataset_rejects_split_clip_overlap(tmp_path: Path) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_end_to_end_fixture(tmp_path)
    derived_dir = tmp_path / "derived_yolo"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir)

    clip_t1 = clips_by_split["train"][0]
    shutil.copy2(
        derived_dir / "images" / "train" / f"{clip_t1}__img_00001.jpg",
        derived_dir / "images" / "val" / f"{clip_t1}__img_00001.jpg",
    )
    shutil.copy2(
        derived_dir / "labels" / "train" / f"{clip_t1}__img_00001.txt",
        derived_dir / "labels" / "val" / f"{clip_t1}__img_00001.txt",
    )

    with pytest.raises(ValueError, match=f"{clip_t1}"):
        validate_yolo_dataset(derived_dir)


@pytest.mark.parametrize(
    "bad_yaml_bytes",
    [
        (
            b"path: /abs/path\ntrain: images/train\nval: images/val\n"
            b"test: images/test\nnames:\n  0: cow\n"
        ),
        (
            b"path: .\r\ntrain: images/train\r\nval: images/val\r\n"
            b"test: images/test\r\nnames:\r\n  0: cow\r\n"
        ),
        b"path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: person\n",
        b"path: .\ntrain: images\\train\nval: images/val\ntest: images/test\nnames:\n  0: cow\n",
    ],
)
def test_validate_yolo_dataset_rejects_invalid_data_yaml(
    tmp_path: Path,
    bad_yaml_bytes: bytes,
) -> None:
    cvb_dir, splits_dir, _ = _create_end_to_end_fixture(tmp_path)
    derived_dir = tmp_path / "derived_yolo"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir)
    (derived_dir / "data.yaml").write_bytes(bad_yaml_bytes)

    with pytest.raises(ValueError, match="data.yaml"):
        validate_yolo_dataset(derived_dir)


def test_validate_yolo_dataset_rejects_zip_contract_violations(tmp_path: Path) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_end_to_end_fixture(tmp_path)
    derived_dir = tmp_path / "derived_yolo"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir)
    archive_path = tmp_path / "valid.zip"
    manifest = package_yolo_dataset(derived_dir, archive_path, splits_dir=splits_dir)

    clip_t1 = clips_by_split["train"][0]
    jpg_member = f"images/train/{clip_t1}__img_00001.jpg"
    txt_member = f"labels/train/{clip_t1}__img_00001.txt"

    # 5. Exceeding max_archive_bytes
    with pytest.raises(ValueError, match="max_archive_bytes"):
        validate_yolo_dataset(
            derived_dir,
            archive_path=archive_path,
            max_archive_bytes=manifest["archive_size_bytes"] - 1,
        )

    # 6. SHA-256 mismatch against manifest
    tampered_dir = tmp_path / "tampered_manifest"
    shutil.copytree(derived_dir, tampered_dir)
    tampered_manifest = json.loads(
        (tampered_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
    )
    tampered_manifest["archive_sha256"] = "0" * 64
    (tampered_dir / "preprocessing_manifest.json").write_text(
        json.dumps(tampered_manifest, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA-256|sha256"):
        validate_yolo_dataset(tampered_dir, archive_path=archive_path)

    # Clear archive_* metadata on derived_dir so zip contract tests isolate each violation
    manifest_path = derived_dir / "preprocessing_manifest.json"
    unlinked_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    unlinked_manifest["archive_path"] = None
    unlinked_manifest["archive_size_bytes"] = None
    unlinked_manifest["archive_sha256"] = None
    manifest_path.write_text(json.dumps(unlinked_manifest, indent=2) + "\n", encoding="utf-8")

    # 1. ZIP_DEFLATED on .jpg
    bad_jpg_comp = tmp_path / "bad_jpg_comp.zip"
    _rewrite_zip_with_overrides(
        archive_path,
        bad_jpg_comp,
        compress_overrides={jpg_member: zipfile.ZIP_DEFLATED},
    )
    with pytest.raises(ValueError, match="ZIP_STORED"):
        validate_yolo_dataset(derived_dir, archive_path=bad_jpg_comp)

    # 2. ZIP_STORED on .txt
    bad_txt_comp = tmp_path / "bad_txt_comp.zip"
    _rewrite_zip_with_overrides(
        archive_path,
        bad_txt_comp,
        compress_overrides={txt_member: zipfile.ZIP_STORED},
    )
    with pytest.raises(ValueError, match="ZIP_DEFLATED"):
        validate_yolo_dataset(derived_dir, archive_path=bad_txt_comp)

    # 3. Non-POSIX backslash path
    bad_path_zip = tmp_path / "bad_path.zip"
    _rewrite_zip_with_overrides(
        archive_path,
        bad_path_zip,
        rename_members={jpg_member: jpg_member.replace("/", "\\")},
    )
    with pytest.raises(ValueError, match="POSIX"):
        validate_yolo_dataset(derived_dir, archive_path=bad_path_zip)

    # 4. Missing member parity inside zip
    missing_member_zip = tmp_path / "missing_member.zip"
    _rewrite_zip_with_overrides(archive_path, missing_member_zip, drop_members={txt_member})
    with pytest.raises(ValueError, match="membro|paridade|ausente"):
        validate_yolo_dataset(derived_dir, archive_path=missing_member_zip)

    # 7. data.yaml mismatch inside zip
    mismatched_yaml_zip = tmp_path / "mismatched_yaml.zip"
    _rewrite_zip_with_overrides(
        archive_path,
        mismatched_yaml_zip,
        content_overrides={"data.yaml": b"path: .\ntrain: images/train\n"},
    )
    with pytest.raises(ValueError, match="data.yaml"):
        validate_yolo_dataset(derived_dir, archive_path=mismatched_yaml_zip)

    # 8. CRC-corrupted .zip member caught by testzip()
    corrupt_crc_zip = tmp_path / "corrupt_crc.zip"
    img_payload = (derived_dir / jpg_member).read_bytes()
    zip_bytes = bytearray(archive_path.read_bytes())
    payload_offset = zip_bytes.find(img_payload)
    assert payload_offset != -1
    zip_bytes[payload_offset + len(img_payload) // 2] ^= 0xFF
    corrupt_crc_zip.write_bytes(bytes(zip_bytes))
    with pytest.raises(ValueError, match=f"Membro corrompido.*{re.escape(jpg_member)}"):
        validate_yolo_dataset(derived_dir, archive_path=corrupt_crc_zip)


def test_cli_arg_parser_defaults() -> None:
    assert DEFAULT_CVB_DIR == Path("dados/CVB_dataset")
    assert DEFAULT_OUTPUT_DIR == Path("dados/derived/cvb_yolo_5fps_640")
    assert DEFAULT_ARCHIVE_PATH == Path("dados/derived/cvb_yolo_5fps_640.zip")

    args = _build_arg_parser().parse_args([])
    assert args.cvb_dir == Path("dados/CVB_dataset")
    assert args.splits_dir == DEFAULT_SPLITS_DIR
    assert args.output_dir == Path("dados/derived/cvb_yolo_5fps_640")
    assert args.archive_path == Path("dados/derived/cvb_yolo_5fps_640.zip")
    assert args.stride == DEFAULT_STRIDE
    assert args.max_side == DEFAULT_MAX_SIDE
    assert args.jpeg_quality == DEFAULT_JPEG_QUALITY
    assert args.max_archive_bytes == DEFAULT_MAX_ARCHIVE_BYTES
    assert args.max_clips is None
    assert args.seed == DEFAULT_SEED


def test_cli_main_end_to_end_synthetic_dataset(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cvb_dir, splits_dir, _ = _create_end_to_end_fixture(tmp_path)
    output_dir = tmp_path / "derived_cli"
    archive_path = tmp_path / "cvb_cli.zip"

    exit_code = main(
        [
            "--cvb-dir",
            str(cvb_dir),
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(output_dir),
            "--archive-path",
            str(archive_path),
            "--stride",
            "6",
            "--max-side",
            "640",
            "--jpeg-quality",
            "85",
            "--max-archive-bytes",
            str(DEFAULT_MAX_ARCHIVE_BYTES),
            "--seed",
            "42",
        ]
    )

    assert exit_code == 0
    summary = validate_yolo_dataset(
        output_dir,
        archive_path=archive_path,
        max_archive_bytes=DEFAULT_MAX_ARCHIVE_BYTES,
    )
    assert summary["valid"] is True

    manifest = json.loads((output_dir / "preprocessing_manifest.json").read_text(encoding="utf-8"))
    assert manifest["contingency_applied"] is False
    assert manifest["contingency_note"] is None
    assert manifest["totals"] == {
        "boxes": 6,
        "clamped_boxes": 3,
        "clips": 4,
        "dropped_degenerate_boxes": 2,
        "empty_label_frames": 3,
        "raw_frames": 33,
        "sampled_frames": 7,
    }

    stdout = capsys.readouterr().out
    stdout_lines = stdout.splitlines()
    assert "  - train: clipes=2, quadros=4, caixas=4, quadros_vazios=2" in stdout_lines
    assert "  - val: clipes=1, quadros=1, caixas=1, quadros_vazios=0" in stdout_lines
    assert "  - test: clipes=1, quadros=2, caixas=1, quadros_vazios=1" in stdout_lines
    assert "  - clipes: 4" in stdout_lines
    assert "  - quadros_brutos: 33" in stdout_lines
    assert "  - quadros_amostrados: 7" in stdout_lines
    assert "  - caixas: 6" in stdout_lines
    assert "  - caixas_clampadas: 3" in stdout_lines
    assert "  - caixas_degeneradas_descartadas: 2" in stdout_lines
    assert "  - quadros_vazios: 3" in stdout_lines
    assert f"  - arquivo: {manifest['archive_path']}" in stdout_lines
    assert f"  - tamanho: {manifest['archive_size_bytes']} bytes (" in stdout
    assert f"  - sha256: {manifest['archive_sha256']}" in stdout_lines
    assert "  - contingencia_ativa (contingency_applied): False" in stdout_lines


def test_cli_main_with_max_clips_proactive_contingency(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cvb_dir, splits_dir, _ = _create_multi_clip_raw_fixture(tmp_path)
    output_dir = tmp_path / "derived_max_clips"
    archive_path = tmp_path / "cvb_max_clips.zip"

    split_dfs = {s: load_cvb_split(s, splits_dir=splits_dir) for s in VALID_SPLITS}
    expected_selected = select_stratified_clip_subset(split_dfs, target_total=8, seed=7)

    exit_code = main(
        [
            "--cvb-dir",
            str(cvb_dir),
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(output_dir),
            "--archive-path",
            str(archive_path),
            "--max-clips",
            "8",
            "--seed",
            "7",
        ]
    )

    assert exit_code == 0
    validate_yolo_dataset(output_dir, archive_path=archive_path)

    manifest = json.loads((output_dir / "preprocessing_manifest.json").read_text(encoding="utf-8"))
    assert manifest["contingency_applied"] is True
    assert manifest["contingency_note"] is not None
    assert "max-clips" in manifest["contingency_note"]
    assert "seed=7" in manifest["contingency_note"]
    assert manifest["totals"]["clips"] == 8
    assert manifest["selected_clips_by_split"] == expected_selected

    with zipfile.ZipFile(archive_path, "r") as zf:
        zip_manifest = json.loads(zf.read("preprocessing_manifest.json").decode("utf-8"))
        assert zip_manifest["contingency_applied"] is True
        assert zip_manifest["totals"]["clips"] == 8
        assert zip_manifest["selected_clips_by_split"] == expected_selected

    stdout = capsys.readouterr().out
    stdout_lines = stdout.splitlines()
    assert "  - clipes: 8" in stdout_lines
    assert f"  - tamanho: {manifest['archive_size_bytes']} bytes (" in stdout
    assert f"  - sha256: {manifest['archive_sha256']}" in stdout_lines
    assert "  - contingencia_ativa (contingency_applied): True" in stdout_lines
    assert f"  - nota_contingencia: {manifest['contingency_note']}" in stdout_lines


def test_cli_subprocess_help_lists_all_required_flags() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "data.preprocess_cvb", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0
    required_flags = (
        "--cvb-dir",
        "--splits-dir",
        "--output-dir",
        "--archive-path",
        "--stride",
        "--max-side",
        "--jpeg-quality",
        "--max-archive-bytes",
        "--max-clips",
        "--seed",
    )
    for flag in required_flags:
        assert flag in proc.stdout


def test_cli_main_invalid_flags_raise_value_error(tmp_path: Path) -> None:
    cvb_dir, splits_dir, _ = _create_end_to_end_fixture(tmp_path)

    with pytest.raises(ValueError, match="max_clips"):
        main(
            [
                "--cvb-dir",
                str(cvb_dir),
                "--splits-dir",
                str(splits_dir),
                "--output-dir",
                str(tmp_path / "out_bad_clips"),
                "--archive-path",
                str(tmp_path / "bad_clips.zip"),
                "--max-clips",
                "0",
            ]
        )

    with pytest.raises(ValueError, match="max_archive_bytes"):
        main(
            [
                "--cvb-dir",
                str(cvb_dir),
                "--splits-dir",
                str(splits_dir),
                "--output-dir",
                str(tmp_path / "out_bad_bytes"),
                "--archive-path",
                str(tmp_path / "bad_bytes.zip"),
                "--max-archive-bytes",
                "50",
            ]
        )

    with pytest.raises(ValueError, match="max_archive_bytes"):
        main(
            [
                "--cvb-dir",
                str(cvb_dir),
                "--splits-dir",
                str(splits_dir),
                "--output-dir",
                str(tmp_path / "out_zero_bytes"),
                "--archive-path",
                str(tmp_path / "zero_bytes.zip"),
                "--max-archive-bytes",
                "0",
            ]
        )


def test_preprocess_cvb_dataset_rerun_cleans_stale_files_and_preserves_on_invalid_input(
    tmp_path: Path,
) -> None:
    cvb_dir, splits_dir, clips_by_split = _create_end_to_end_fixture(tmp_path)
    output_dir = tmp_path / "derived_yolo"
    clip_t1 = clips_by_split["train"][0]
    clip_te1 = clips_by_split["test"][0]

    preprocess_cvb_dataset(cvb_dir, output_dir, splits_dir=splits_dir, stride=6)
    snapshot_valid = _snapshot_tree_sha256(output_dir)

    with pytest.raises(ValueError, match="stride"):
        preprocess_cvb_dataset(cvb_dir, output_dir, splits_dir=splits_dir, stride=0)
    assert _snapshot_tree_sha256(output_dir) == snapshot_valid

    with pytest.raises(ValueError):
        preprocess_cvb_dataset(
            cvb_dir,
            output_dir,
            splits_dir=splits_dir,
            selected_clips_by_split={"train": ["missing_clip"], "val": [], "test": []},
        )
    assert _snapshot_tree_sha256(output_dir) == snapshot_valid

    with pytest.raises(FileNotFoundError):
        preprocess_cvb_dataset(tmp_path / "missing_cvb", output_dir, splits_dir=splits_dir)
    assert _snapshot_tree_sha256(output_dir) == snapshot_valid

    manifest = preprocess_cvb_dataset(
        cvb_dir,
        output_dir,
        splits_dir=splits_dir,
        stride=12,
        selected_clips_by_split={"train": [clip_t1], "val": [], "test": [clip_te1]},
    )

    assert sorted(p.stem for p in (output_dir / "images" / "train").iterdir()) == [
        f"{clip_t1}__img_00001"
    ]
    assert sorted(p.stem for p in (output_dir / "labels" / "train").iterdir()) == [
        f"{clip_t1}__img_00001"
    ]
    assert list((output_dir / "images" / "val").iterdir()) == []
    assert list((output_dir / "labels" / "val").iterdir()) == []
    assert sorted(p.stem for p in (output_dir / "images" / "test").iterdir()) == [
        f"{clip_te1}__img_00001"
    ]
    assert sorted(p.stem for p in (output_dir / "labels" / "test").iterdir()) == [
        f"{clip_te1}__img_00001"
    ]
    assert manifest["totals"]["clips"] == 2
    assert manifest["totals"]["sampled_frames"] == 2
    assert validate_yolo_dataset(output_dir)["valid"] is True


def test_validate_yolo_dataset_rejects_manifest_vs_disk_mismatches(tmp_path: Path) -> None:
    cvb_dir, splits_dir, _ = _create_end_to_end_fixture(tmp_path)
    base_dir = tmp_path / "derived_base"
    preprocess_cvb_dataset(cvb_dir, base_dir, splits_dir=splits_dir)
    base_manifest = json.loads(
        (base_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
    )

    def _assert_tampered_manifest_rejected(
        case_name: str,
        mutator: object,
        pattern: str,
    ) -> None:
        case_dir = tmp_path / f"tamper_{case_name}"
        shutil.copytree(base_dir, case_dir)
        tampered = copy.deepcopy(base_manifest)
        mutator(tampered)  # type: ignore[operator]
        (case_dir / "preprocessing_manifest.json").write_text(
            json.dumps(tampered, indent=2) + "\n", encoding="utf-8"
        )
        with pytest.raises(ValueError, match=pattern):
            validate_yolo_dataset(case_dir)

    _assert_tampered_manifest_rejected(
        "split_boxes",
        lambda m: m["splits"]["train"].__setitem__("boxes", 999),
        r"splits\.train\.boxes",
    )
    _assert_tampered_manifest_rejected(
        "split_clips_bool",
        lambda m: m["splits"]["val"].__setitem__("clips", True),
        r"splits\.val\.clips",
    )
    _assert_tampered_manifest_rejected(
        "split_clip_ids",
        lambda m: m["splits"]["test"].__setitem__("clip_ids", ["wrong_clip"]),
        r"splits\.test\.clip_ids",
    )
    _assert_tampered_manifest_rejected(
        "totals_sampled",
        lambda m: m["totals"].__setitem__("sampled_frames", 999),
        r"totals\.sampled_frames",
    )
    _assert_tampered_manifest_rejected(
        "selected_clips",
        lambda m: m["selected_clips_by_split"].__setitem__("val", []),
        r"selected_clips_by_split\.val",
    )


def test_validate_yolo_dataset_rejects_zip_manifest_mismatches_and_corrupt_streams(
    tmp_path: Path,
) -> None:
    cvb_dir, splits_dir, _ = _create_end_to_end_fixture(tmp_path)
    derived_dir = tmp_path / "derived_yolo"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir)
    archive_path = tmp_path / "valid.zip"
    package_yolo_dataset(derived_dir, archive_path, splits_dir=splits_dir)

    manifest_path = derived_dir / "preprocessing_manifest.json"
    disk_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    disk_manifest["archive_path"] = None
    disk_manifest["archive_size_bytes"] = None
    disk_manifest["archive_sha256"] = None
    manifest_path.write_text(json.dumps(disk_manifest, indent=2) + "\n", encoding="utf-8")

    # 1. Non-null archive_sha256 inside zipped manifest
    non_null_zip = tmp_path / "non_null_zip_manifest.zip"
    bad_zip_m1 = copy.deepcopy(disk_manifest)
    bad_zip_m1["archive_sha256"] = "a" * 64
    _rewrite_zip_with_overrides(
        archive_path,
        non_null_zip,
        content_overrides={"preprocessing_manifest.json": json.dumps(bad_zip_m1).encode("utf-8")},
    )
    with pytest.raises(ValueError, match="archive_sha256"):
        validate_yolo_dataset(derived_dir, archive_path=non_null_zip)

    # 2. Divergent non-archive field inside zipped manifest
    divergent_zip = tmp_path / "divergent_zip_manifest.zip"
    bad_zip_m2 = copy.deepcopy(disk_manifest)
    bad_zip_m2["stride"] = 99
    _rewrite_zip_with_overrides(
        archive_path,
        divergent_zip,
        content_overrides={"preprocessing_manifest.json": json.dumps(bad_zip_m2).encode("utf-8")},
    )
    with pytest.raises(ValueError, match="stride"):
        validate_yolo_dataset(derived_dir, archive_path=divergent_zip)

    # 3. Corrupt JSON inside zipped manifest
    corrupt_json_zip = tmp_path / "corrupt_zip_manifest.zip"
    _rewrite_zip_with_overrides(
        archive_path,
        corrupt_json_zip,
        content_overrides={"preprocessing_manifest.json": b"{corrupt json"},
    )
    with pytest.raises(ValueError, match="preprocessing_manifest\\.json"):
        validate_yolo_dataset(derived_dir, archive_path=corrupt_json_zip)

    # 4. Corrupt deflate stream yields structured ValueError (never uncaught zlib.error/EOFError)
    corrupt_deflate_zip = tmp_path / "corrupt_deflate.zip"
    raw_zip = bytearray(archive_path.read_bytes())
    with zipfile.ZipFile(archive_path, "r") as zf:
        yaml_info = zf.getinfo("data.yaml")
        header_offset = yaml_info.header_offset
        # Local header layout: 30 fixed bytes + filename_len + extra_len before compressed payload
        fname_len = int.from_bytes(raw_zip[header_offset + 26 : header_offset + 28], "little")
        extra_len = int.from_bytes(raw_zip[header_offset + 28 : header_offset + 30], "little")
        payload_start = header_offset + 30 + fname_len + extra_len
        for idx in range(payload_start, payload_start + min(8, yaml_info.compress_size)):
            raw_zip[idx] ^= 0xFF
    corrupt_deflate_zip.write_bytes(bytes(raw_zip))
    with pytest.raises(ValueError, match="zip|data\\.yaml|corromp|ileg"):
        validate_yolo_dataset(derived_dir, archive_path=corrupt_deflate_zip)


def test_package_yolo_dataset_unlinks_oversized_zip_on_value_error(tmp_path: Path) -> None:
    cvb_dir1, splits_dir1, _ = _create_end_to_end_fixture(tmp_path / "case1")
    derived1 = tmp_path / "case1" / "derived"
    preprocess_cvb_dataset(cvb_dir1, derived1, splits_dir=splits_dir1)
    archive1 = tmp_path / "case1" / "oversized_direct.zip"

    with pytest.raises(ValueError, match="max_archive_bytes"):
        package_yolo_dataset(
            derived1,
            archive1,
            max_archive_bytes=50,
            splits_dir=splits_dir1,
            contingency_clips=10,
        )
    assert not archive1.exists()

    _, splits_dir2, derived2, _ = _create_multi_clip_packaging_fixture(tmp_path / "case2")
    archive2 = tmp_path / "case2" / "oversized_post_contingency.zip"

    with pytest.raises(ValueError, match="max_archive_bytes"):
        package_yolo_dataset(
            derived2,
            archive2,
            max_archive_bytes=100,
            splits_dir=splits_dir2,
            contingency_clips=8,
            seed=42,
        )
    assert not archive2.exists()


def test_is_clean_posix_member_path_rejects_dot_and_empty_segments(tmp_path: Path) -> None:
    assert _is_clean_posix_member_path("./data.yaml") is False
    assert _is_clean_posix_member_path("a/./b") is False
    assert _is_clean_posix_member_path("a//b") is False
    assert _is_clean_posix_member_path("a/../b") is False
    assert _is_clean_posix_member_path("images/train/clip__img.jpg/") is False
    assert _is_clean_posix_member_path("images/train/clip__img.jpg") is True

    cvb_dir, splits_dir, _ = _create_end_to_end_fixture(tmp_path)
    derived_dir = tmp_path / "derived_yolo"
    preprocess_cvb_dataset(cvb_dir, derived_dir, splits_dir=splits_dir)
    archive_path = tmp_path / "valid.zip"
    package_yolo_dataset(derived_dir, archive_path, splits_dir=splits_dir)

    manifest_path = derived_dir / "preprocessing_manifest.json"
    unlinked = json.loads(manifest_path.read_text(encoding="utf-8"))
    unlinked["archive_path"] = None
    unlinked["archive_size_bytes"] = None
    unlinked["archive_sha256"] = None
    manifest_path.write_text(json.dumps(unlinked, indent=2) + "\n", encoding="utf-8")

    dot_zip = tmp_path / "dot_member.zip"
    _rewrite_zip_with_overrides(
        archive_path,
        dot_zip,
        rename_members={"data.yaml": "./data.yaml"},
    )
    with pytest.raises(ValueError, match="POSIX"):
        validate_yolo_dataset(derived_dir, archive_path=dot_zip)


def test_resolve_filtered_optional_count_rejects_bool_false() -> None:
    assert (
        _resolve_filtered_optional_count(
            {"clamped_boxes": False}, "clamped_boxes", unchanged_split=False
        )
        is None
    )
    assert (
        _resolve_filtered_optional_count(
            {"clamped_boxes": False}, "clamped_boxes", unchanged_split=True
        )
        is None
    )
    assert (
        _resolve_filtered_optional_count(
            {"clamped_boxes": 0}, "clamped_boxes", unchanged_split=False
        )
        == 0
    )
    assert (
        _resolve_filtered_optional_count(
            {"clamped_boxes": 4}, "clamped_boxes", unchanged_split=True
        )
        == 4
    )
    assert (
        _resolve_filtered_optional_count(
            {"clamped_boxes": 4}, "clamped_boxes", unchanged_split=False
        )
        is None
    )


def test_format_cli_summary_renders_na_when_optional_counts_are_none() -> None:
    manifest = {
        "splits": {
            "train": {"clips": 2, "sampled_frames": 4, "boxes": 3, "empty_label_frames": 1},
            "val": {"clips": 1, "sampled_frames": 2, "boxes": 1, "empty_label_frames": 1},
            "test": {"clips": 1, "sampled_frames": 2, "boxes": 1, "empty_label_frames": 1},
        },
        "totals": {
            "clips": 4,
            "raw_frames": 30,
            "sampled_frames": 8,
            "boxes": 5,
            "clamped_boxes": None,
            "dropped_degenerate_boxes": None,
            "empty_label_frames": 3,
        },
        "archive_path": "cvb.zip",
        "archive_size_bytes": 1024,
        "archive_sha256": "deadbeef",
        "contingency_applied": True,
        "contingency_note": "Subconjunto estratificado",
    }

    summary = _format_cli_summary(manifest, max_archive_bytes=2048)
    lines = summary.splitlines()

    assert "  - caixas_clampadas: N/A" in lines
    assert "  - caixas_degeneradas_descartadas: N/A" in lines
    assert "  - caixas_clampadas: None" not in lines
    assert "  - caixas_degeneradas_descartadas: None" not in lines
