from __future__ import annotations

import copy
import math
from decimal import Decimal
from pathlib import Path

import pytest
from PIL import Image

from data.preprocess_cvb import (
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
    resize_frame,
    select_subsampled_frames,
)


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
