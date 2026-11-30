from __future__ import annotations

import copy
import math

import pytest

from data.preprocess_cvb import (
    DEFAULT_CONTINGENCY_CLIPS,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_ARCHIVE_BYTES,
    DEFAULT_MAX_SIDE,
    DEFAULT_STRIDE,
    YOLO_CLASS_ID,
    YOLO_CLASS_NAME,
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
