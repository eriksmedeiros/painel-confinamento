from __future__ import annotations

import copy
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from data.preprocess_cvb import (
    DATA_YAML_CONTENT,
    DEFAULT_CONTINGENCY_CLIPS,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_ARCHIVE_BYTES,
    DEFAULT_MAX_SIDE,
    DEFAULT_STRIDE,
    YOLO_CLASS_ID,
    YOLO_CLASS_NAME,
    YoloBoxConversion,
    coco_bbox_to_yolo,
    convert_frame_annotations_to_yolo,
    preprocess_cvb_dataset,
    resize_frame,
    select_stratified_clip_subset,
    select_subsampled_frames,
    write_data_yaml,
)
from data.splits import CVB_COLUMNS, VALID_SPLITS, load_cvb_split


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


@pytest.mark.parametrize("bad_stride", [0, -1, -6, False])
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
