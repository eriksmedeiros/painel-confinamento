import json
import subprocess
import sys
from pathlib import Path

import pytest

from data.audit import (
    audit_cvb,
    audit_fbsi,
    main,
    parse_cvb_beh_code,
    parse_cvb_recording_prefix,
    render_audit_report,
    write_audit_report,
)

SDSU_SCORES = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]
SCORE_DIR_NAMES = {
    "0": ("Score 0", "score_0"),
    "0.5": ("Score 1-2", "score_1-2"),
    "1": ("Score 1", "score_1"),
    "2": ("Score 2", "score_2"),
    "3": ("Score 3", "score_3"),
    "4": ("Score 4", "score_4"),
}


def _write_xml(path: Path, row: dict[str, str], original_name: str = "orig.jpg") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    xml_content = (
        "<annotation>\n"
        f"  <original_name>{original_name}</original_name>\n"
        f"  <name_id>{row['name_id']}</name_id>\n"
        f"  <farm>{row['farm']}</farm>\n"
        f"  <diet_composition>{row['diet_composition']}</diet_composition>\n"
        f"  <feed_bunk_background>{row['feed_bunk_background']}</feed_bunk_background>\n"
        f"  <feed_bunk_format>{row['feed_bunk_format']}</feed_bunk_format>\n"
        f"  <adjustment>{row['adjustment']}</adjustment>\n"
        f"  <score>{row['score']}</score>\n"
        "</annotation>\n"
    )
    path.write_text(xml_content, encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, str]], extra_col: str | None = None) -> None:
    cols = [
        "name_id",
        "farm",
        "diet_composition",
        "feed_bunk_background",
        "feed_bunk_format",
        "adjustment",
        "score",
    ]
    if extra_col:
        cols.append(extra_col)
    lines = [",".join(cols)]
    for row in rows:
        lines.append(",".join(str(row[c]) for c in cols))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _snapshot_tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _build_valid_fbsi(root: Path) -> list[dict[str, str]]:
    rows = [
        {
            "name_id": "score-0_0",
            "farm": "0",
            "diet_composition": "corn",
            "feed_bunk_background": "concrete",
            "feed_bunk_format": "U",
            "adjustment": "increase",
            "score": "0",
        },
        {
            "name_id": "score-0_1",
            "farm": "1",
            "diet_composition": "silage",
            "feed_bunk_background": "soil",
            "feed_bunk_format": "J",
            "adjustment": "increase",
            "score": "0",
        },
        {
            "name_id": "score-0.5_0",
            "farm": "0",
            "diet_composition": "corn",
            "feed_bunk_background": "concrete",
            "feed_bunk_format": "U",
            "adjustment": "maintenance",
            "score": "0.5",
        },
        {
            "name_id": "score-1_0",
            "farm": "1",
            "diet_composition": "silage",
            "feed_bunk_background": "concrete",
            "feed_bunk_format": "U",
            "adjustment": "maintenance",
            "score": "1",
        },
        {
            "name_id": "score-2_0",
            "farm": "2",
            "diet_composition": "hay",
            "feed_bunk_background": "soil",
            "feed_bunk_format": "J",
            "adjustment": "decrease",
            "score": "2",
        },
        {
            "name_id": "score-3_0",
            "farm": "2",
            "diet_composition": "hay",
            "feed_bunk_background": "concrete",
            "feed_bunk_format": "U",
            "adjustment": "decrease",
            "score": "3",
        },
        {
            "name_id": "score-4_0",
            "farm": "0",
            "diet_composition": "corn",
            "feed_bunk_background": "soil",
            "feed_bunk_format": "J",
            "adjustment": "decrease",
            "score": "4",
        },
    ]
    _write_csv(root / "annotations.csv", rows)

    for row in rows:
        img_dir, xml_dir = SCORE_DIR_NAMES[row["score"]]
        img_path = root / "dataset" / img_dir / f"{row['name_id']}.jpg"
        img_path.parent.mkdir(parents=True, exist_ok=True)
        img_path.write_bytes(b"\xff\xd8\xff\xd9")

        xml_path = root / "xml" / xml_dir / f"{row['name_id']}.xml"
        _write_xml(xml_path, row)

    return rows


def test_audit_fbsi_valid_complete_dataset(tmp_path: Path) -> None:
    _build_valid_fbsi(tmp_path)
    before = _snapshot_tree(tmp_path)

    result = audit_fbsi(tmp_path)
    after = _snapshot_tree(tmp_path)

    assert before == after
    assert result["dataset"] == "FBSI"
    assert result["total_rows"] == 7
    assert result["unique_name_ids"] == 7
    assert result["duplicate_name_ids"] == []
    assert result["total_images"] == 7
    assert result["total_xmls"] == 7
    assert result["columns"] == [
        "name_id",
        "farm",
        "diet_composition",
        "feed_bunk_background",
        "feed_bunk_format",
        "adjustment",
        "score",
    ]
    assert result["xml_extra_tags"] == ["original_name"]
    assert result["has_farm_metadata"] is True
    assert result["has_date_metadata"] is False
    assert result["farms"] == [0, 1, 2]
    assert result["farm_counts"] == {0: 3, 1: 2, 2: 2}
    assert list(result["score_distribution"].keys()) == SDSU_SCORES
    assert result["score_distribution"] == {
        0.0: 2,
        0.5: 1,
        1.0: 1,
        2.0: 1,
        3.0: 1,
        4.0: 1,
    }
    assert result["farm_x_score"] == {
        0: {0.0: 1, 0.5: 1, 4.0: 1},
        1: {0.0: 1, 1.0: 1},
        2: {2.0: 1, 3.0: 1},
    }
    assert result["score_x_adjustment"] == {
        0.0: {"increase": 2},
        0.5: {"maintenance": 1},
        1.0: {"maintenance": 1},
        2.0: {"decrease": 1},
        3.0: {"decrease": 1},
        4.0: {"decrease": 1},
    }
    assert result["image_folders"] == [
        "Score 0",
        "Score 1",
        "Score 1-2",
        "Score 2",
        "Score 3",
        "Score 4",
    ]
    assert result["one_to_one_images"] is True
    assert result["one_to_one_xmls"] is True
    assert result["integrity"] == {
        "ok": True,
        "missing_images": [],
        "extra_images": [],
        "duplicate_image_stems": [],
        "missing_xmls": [],
        "extra_xmls": [],
        "duplicate_xml_stems": [],
    }
    assert (
        result["license"]
        == "Pendente de confirmação no Mendeley (https://data.mendeley.com/datasets/p9cr67s6jp)"
    )

    serialized = json.dumps(result, sort_keys=True)
    assert isinstance(serialized, str)
    assert audit_fbsi(tmp_path) == result


def test_audit_fbsi_integrity_divergences(tmp_path: Path) -> None:
    rows = [
        {
            "name_id": "row_ok",
            "farm": "0",
            "diet_composition": "corn",
            "feed_bunk_background": "concrete",
            "feed_bunk_format": "U",
            "adjustment": "increase",
            "score": "0",
        },
        {
            "name_id": "dup_id",
            "farm": "0",
            "diet_composition": "corn",
            "feed_bunk_background": "concrete",
            "feed_bunk_format": "U",
            "adjustment": "increase",
            "score": "0",
        },
        {
            "name_id": "dup_id",
            "farm": "1",
            "diet_composition": "corn",
            "feed_bunk_background": "concrete",
            "feed_bunk_format": "U",
            "adjustment": "maintenance",
            "score": "1",
        },
        {
            "name_id": "missing_img",
            "farm": "1",
            "diet_composition": "hay",
            "feed_bunk_background": "soil",
            "feed_bunk_format": "J",
            "adjustment": "decrease",
            "score": "2",
        },
        {
            "name_id": "missing_xml",
            "farm": "2",
            "diet_composition": "hay",
            "feed_bunk_background": "soil",
            "feed_bunk_format": "J",
            "adjustment": "decrease",
            "score": "3",
        },
    ]
    _write_csv(tmp_path / "annotations.csv", rows)

    for stem, folder in [
        ("row_ok", "Score 0"),
        ("dup_id", "Score 0"),
        ("dup_id", "Score 1"),
        ("missing_xml", "Score 3"),
        ("orphan_img", "Score 4"),
    ]:
        img_path = tmp_path / "dataset" / folder / f"{stem}.jpg"
        img_path.parent.mkdir(parents=True, exist_ok=True)
        img_path.write_bytes(b"\xff\xd8\xff\xd9")

    for row, folder in [
        (rows[0], "score_0"),
        (rows[1], "score_0"),
        (rows[1], "score_1"),
        (rows[3], "score_2"),
    ]:
        _write_xml(tmp_path / "xml" / folder / f"{row['name_id']}.xml", row)

    _write_xml(
        tmp_path / "xml" / "score_4" / "orphan_xml.xml",
        {**rows[0], "name_id": "orphan_xml"},
    )

    result = audit_fbsi(tmp_path)

    assert result["total_rows"] == 5
    assert result["unique_name_ids"] == 4
    assert result["duplicate_name_ids"] == ["dup_id"]
    assert result["total_images"] == 5
    assert result["total_xmls"] == 5
    assert result["one_to_one_images"] is False
    assert result["one_to_one_xmls"] is False
    assert result["integrity"] == {
        "ok": False,
        "missing_images": ["missing_img"],
        "extra_images": ["dataset/Score 4/orphan_img.jpg"],
        "duplicate_image_stems": ["dup_id"],
        "missing_xmls": ["missing_xml"],
        "extra_xmls": ["xml/score_4/orphan_xml.xml"],
        "duplicate_xml_stems": ["dup_id"],
    }


def test_audit_fbsi_missing_annotations_csv_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        audit_fbsi(tmp_path)


def test_audit_fbsi_missing_dataset_and_xml_dirs(tmp_path: Path) -> None:
    rows = [
        {
            "name_id": "item_1",
            "farm": "0",
            "diet_composition": "corn",
            "feed_bunk_background": "concrete",
            "feed_bunk_format": "U",
            "adjustment": "increase",
            "score": "0",
        }
    ]
    _write_csv(tmp_path / "annotations.csv", rows)

    result = audit_fbsi(tmp_path)

    assert result["total_images"] == 0
    assert result["total_xmls"] == 0
    assert result["image_folders"] == []
    assert result["xml_extra_tags"] == []
    assert result["one_to_one_images"] is False
    assert result["one_to_one_xmls"] is False
    assert result["integrity"]["ok"] is False
    assert result["integrity"]["missing_images"] == ["item_1"]
    assert result["integrity"]["missing_xmls"] == ["item_1"]


def test_audit_fbsi_accepts_str_path_and_detects_date_column(tmp_path: Path) -> None:
    rows = [
        {
            "name_id": "item_1",
            "farm": "0",
            "diet_composition": "corn",
            "feed_bunk_background": "concrete",
            "feed_bunk_format": "U",
            "adjustment": "increase",
            "score": "0",
            "captured_at": "2026-01-01",
        }
    ]
    _write_csv(tmp_path / "annotations.csv", rows, extra_col="captured_at")
    img_path = tmp_path / "dataset" / "Score 0" / "item_1.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(b"png")
    _write_xml(tmp_path / "xml" / "score_0" / "item_1.xml", rows[0])

    result = audit_fbsi(str(tmp_path))

    assert result["has_date_metadata"] is True
    assert result["integrity"]["ok"] is True


def test_audit_fbsi_detects_camelcase_date_column_and_xml_date_tag(tmp_path: Path) -> None:
    csv_camel_dir = tmp_path / "csv_camel"
    csv_camel_dir.mkdir()
    rows = [
        {
            "name_id": "item_1",
            "farm": "0",
            "diet_composition": "corn",
            "feed_bunk_background": "concrete",
            "feed_bunk_format": "U",
            "adjustment": "increase",
            "score": "0",
            "capturedAt": "2026-01-01T10:00:00",
        }
    ]
    _write_csv(csv_camel_dir / "annotations.csv", rows, extra_col="capturedAt")
    img_path = csv_camel_dir / "dataset" / "Score 0" / "item_1.jpg"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(b"\xff\xd8\xff\xd9")
    _write_xml(csv_camel_dir / "xml" / "score_0" / "item_1.xml", rows[0])

    result_csv = audit_fbsi(csv_camel_dir)
    assert result_csv["has_date_metadata"] is True

    xml_date_dir = tmp_path / "xml_date"
    xml_date_dir.mkdir()
    _write_csv(xml_date_dir / "annotations.csv", rows)
    img_path_2 = xml_date_dir / "dataset" / "Score 0" / "item_1.jpg"
    img_path_2.parent.mkdir(parents=True, exist_ok=True)
    img_path_2.write_bytes(b"\xff\xd8\xff\xd9")
    xml_path_2 = xml_date_dir / "xml" / "score_0" / "item_1.xml"
    xml_path_2.parent.mkdir(parents=True, exist_ok=True)
    xml_path_2.write_text(
        "<annotation>\n"
        "  <name_id>item_1</name_id>\n"
        "  <createdDate>2026-01-01</createdDate>\n"
        "</annotation>\n",
        encoding="utf-8",
    )

    result_xml = audit_fbsi(xml_date_dir)
    assert result_xml["has_date_metadata"] is True
    assert "createdDate" in result_xml["xml_extra_tags"]


def _write_cvb_clip(
    cvb_root: Path,
    clip_id: str,
    images: list[dict[str, object]],
    annotations: list[dict[str, object]],
    *,
    raw_frame_count: int | None = None,
    write_json: bool = True,
    categories: list[dict[str, object]] | None = None,
) -> None:
    if write_json:
        json_path = cvb_root / "annotations" / clip_id / "annotations" / "instances_default.json"
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "licenses": [{"name": "", "id": 0, "url": ""}],
            "info": {"contributor": "", "date_created": "", "description": ""},
            "categories": categories
            if categories is not None
            else [{"id": 1, "name": "cow", "supercategory": ""}],
            "images": images,
            "annotations": annotations,
        }
        json_path.write_text(json.dumps(payload), encoding="utf-8")
    else:
        (cvb_root / "annotations" / clip_id / "annotations").mkdir(parents=True, exist_ok=True)

    if raw_frame_count is not None:
        raw_dir = cvb_root / "raw_frames" / clip_id
        raw_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(1, raw_frame_count + 1):
            (raw_dir / f"img_{idx:05d}.jpg").write_bytes(b"\xff\xd8\xff\xd9")


def _make_coco_images(count: int, width: int = 1920, height: int = 1080) -> list[dict[str, object]]:
    return [
        {"id": idx, "width": width, "height": height, "file_name": f"img_{idx:05d}.jpg"}
        for idx in range(1, count + 1)
    ]


def _make_coco_ann(
    ann_id: int,
    image_id: int,
    *,
    bbox: list[float],
    behavior: str,
    animal_id: str | None = "cow_1",
    track_id: int | None = 0,
) -> dict[str, object]:
    attrs: dict[str, object] = {
        "behavior": behavior,
        "occluded": False,
        "rotation": 0.0,
        "keyframe": True,
    }
    if animal_id is not None:
        attrs["id"] = animal_id
    if track_id is not None:
        attrs["track_id"] = track_id
    return {
        "id": ann_id,
        "image_id": image_id,
        "category_id": 1,
        "segmentation": [],
        "area": bbox[2] * bbox[3],
        "bbox": bbox,
        "iscrowd": 0,
        "attributes": attrs,
    }


def test_parse_cvb_helpers() -> None:
    clip = "0002_arm01_gopro1_20200322_222554_beh7_ani1_ins1_cut_1"
    assert parse_cvb_beh_code(clip) == "beh7"
    assert parse_cvb_recording_prefix(clip) == "0002_arm01_gopro1_20200322_222554"

    unmatched = "custom_clip_without_code"
    assert parse_cvb_beh_code(unmatched) is None
    assert parse_cvb_recording_prefix(unmatched) == unmatched


def test_audit_cvb_valid_complete_dataset(tmp_path: Path) -> None:
    clip_a = "0001_arm01_gopro1_20200322_100000_beh1_ani1_ins1_cut_1"
    clip_b = "0001_arm01_gopro1_20200322_100000_beh7_ani2_ins1_cut_2"
    clip_c = "0002_arm01_gopro2_20200323_110000_beh2_ani1_ins1_cut_1"

    # clip_a: 2 frames (1920x1080), 3 annotations: grazing x2, none x1 (dominant: grazing)
    _write_cvb_clip(
        tmp_path,
        clip_a,
        images=_make_coco_images(2, width=1920, height=1080),
        annotations=[
            _make_coco_ann(
                1,
                1,
                bbox=[100.0, 200.0, 50.0, 60.0],
                behavior="grazing",
                animal_id="cow_1",
                track_id=0,
            ),
            _make_coco_ann(
                2,
                2,
                bbox=[110.0, 210.0, 55.0, 65.0],
                behavior="grazing",
                animal_id="unknown",
                track_id=1,
            ),
            _make_coco_ann(
                3,
                2,
                bbox=[300.0, 400.0, 70.0, 80.0],
                behavior="none",
                animal_id="cow_2",
                track_id=2,
            ),
        ],
        raw_frame_count=2,
    )

    # clip_b: 3 frames (1920x1080), 2 annotations: all "none" (dominant fallback: "none")
    _write_cvb_clip(
        tmp_path,
        clip_b,
        images=_make_coco_images(3, width=1920, height=1080),
        annotations=[
            _make_coco_ann(
                1,
                1,
                bbox=[50.0, 60.0, 40.0, 50.0],
                behavior="none",
                animal_id="unknown",
                track_id=0,
            ),
            _make_coco_ann(
                2,
                2,
                bbox=[52.0, 62.0, 40.0, 50.0],
                behavior="none",
                animal_id="cow_3",
                track_id=None,
            ),
        ],
        raw_frame_count=3,
    )

    # clip_c: 2 frames (1280x720), tie between "walking" (1) and "drinking" (1) -> "drinking"
    _write_cvb_clip(
        tmp_path,
        clip_c,
        images=_make_coco_images(2, width=1280, height=720),
        annotations=[
            _make_coco_ann(
                1, 1, bbox=[10.0, 20.0, 30.0, 40.0], behavior="walking", animal_id=None, track_id=5
            ),
            _make_coco_ann(
                2,
                2,
                bbox=[15.0, 25.0, 35.0, 45.0],
                behavior="drinking",
                animal_id="cow_4",
                track_id=6,
            ),
        ],
        raw_frame_count=2,
    )

    ava_dir = tmp_path / "cvb_in_ava_format"
    ava_dir.mkdir(parents=True, exist_ok=True)
    for fname in ["ava_train_set.csv", "ava_val_set.csv", "behaviour_list.pbtx"]:
        (ava_dir / fname).write_text("dummy\n", encoding="utf-8")

    before = _snapshot_tree(tmp_path)
    result = audit_cvb(tmp_path)
    after = _snapshot_tree(tmp_path)

    assert before == after
    assert result["dataset"] == "CVB"
    assert result["license"] == "CC BY-NC-SA 4.0"
    assert result["annotation_clip_count"] == 3
    assert result["raw_frame_clip_count"] == 3
    assert result["valid_json_clip_count"] == 3
    assert result["clips_matched"] is True
    assert result["total_frames_annotated"] == 7
    assert result["total_raw_frame_files"] == 7
    assert result["frames_per_clip"] == {"min": 2, "max": 3, "distribution": {2: 2, 3: 1}}
    assert result["resolutions"] == {"1280x720": 2, "1920x1080": 5}
    assert result["coco_schema"] == {
        "top_level_keys": ["annotations", "categories", "images", "info", "licenses"],
        "categories": ["cow"],
        "bbox_format": "pixels [x, y, w, h]",
        "bbox_normalized_detected": False,
        "bbox_max_value": 400.0,
        "annotation_attribute_keys": [
            "behavior",
            "id",
            "keyframe",
            "occluded",
            "rotation",
            "track_id",
        ],
    }
    assert result["total_annotations"] == 7
    assert result["track_id_coverage"] == {
        "present": 6,
        "missing": 1,
        "pct": round(6 / 7 * 100.0, 4),
    }
    assert result["animal_id_coverage"] == {
        "known": 4,
        "unknown": 2,
        "missing": 1,
        "known_pct": round(4 / 7 * 100.0, 4),
        "unknown_pct": round(2 / 7 * 100.0, 4),
    }
    assert result["behavior_annotation_counts"] == {
        "drinking": 1,
        "grazing": 2,
        "none": 3,
        "walking": 1,
    }
    assert result["behavior_clip_counts"] == {
        "drinking": 1,
        "grazing": 1,
        "none": 2,
        "walking": 1,
    }
    assert result["dominant_behavior_clip_counts"] == {
        "drinking": 1,
        "grazing": 1,
        "none": 1,
    }
    assert result["beh_code_distribution"] == {"beh1": 1, "beh2": 1, "beh7": 1}
    assert result["recording_prefixes"] == {
        "total_distinct": 2,
        "shared_prefix_count": 1,
        "clips_in_shared_prefixes": 2,
        "max_clips_per_prefix": 2,
    }
    assert result["ava_format_dir"] == {
        "exists": True,
        "files": ["ava_train_set.csv", "ava_val_set.csv", "behaviour_list.pbtx"],
    }
    assert result["integrity"] == {
        "ok": True,
        "missing_json_clips": [],
        "invalid_json_clips": [],
        "missing_raw_frame_clips": [],
        "extra_raw_frame_clips": [],
        "frame_count_mismatches": [],
    }

    serialized = json.dumps(result, sort_keys=True)
    assert isinstance(serialized, str)
    assert audit_cvb(str(tmp_path)) == result


def test_audit_cvb_integrity_inconsistencies_continue_valid_clips(tmp_path: Path) -> None:
    clip_valid = "0001_arm01_gopro1_20200322_100000_beh1_ani1_ins1_cut_1"
    clip_missing_json = "0001_arm01_gopro1_20200322_100000_beh2_ani1_ins1_cut_2"
    clip_invalid_json = "0001_arm01_gopro1_20200322_100000_beh3_ani1_ins1_cut_3"
    clip_missing_raw = "0002_arm01_gopro2_20200323_110000_beh4_ani1_ins1_cut_1"
    clip_extra_raw = "0003_arm01_gopro3_20200324_120000_beh5_ani1_ins1_cut_1"

    _write_cvb_clip(
        tmp_path,
        clip_valid,
        images=_make_coco_images(2),
        annotations=[
            _make_coco_ann(
                1,
                1,
                bbox=[10.0, 20.0, 30.0, 40.0],
                behavior="grazing",
                animal_id="cow_1",
                track_id=0,
            )
        ],
        raw_frame_count=2,
    )
    _write_cvb_clip(
        tmp_path,
        clip_missing_json,
        images=[],
        annotations=[],
        raw_frame_count=1,
        write_json=False,
    )
    _write_cvb_clip(
        tmp_path,
        clip_invalid_json,
        images=[],
        annotations=[],
        raw_frame_count=1,
        write_json=False,
    )
    (
        tmp_path / "annotations" / clip_invalid_json / "annotations" / "instances_default.json"
    ).write_text("{not valid json", encoding="utf-8")

    _write_cvb_clip(
        tmp_path,
        clip_missing_raw,
        images=_make_coco_images(3),
        annotations=[
            _make_coco_ann(
                1,
                1,
                bbox=[10.0, 20.0, 30.0, 40.0],
                behavior="standing",
                animal_id="cow_2",
                track_id=1,
            )
        ],
        raw_frame_count=None,
    )

    extra_raw_dir = tmp_path / "raw_frames" / clip_extra_raw
    extra_raw_dir.mkdir(parents=True, exist_ok=True)
    (extra_raw_dir / "img_00001.jpg").write_bytes(b"\xff\xd8\xff\xd9")

    result = audit_cvb(tmp_path)

    assert result["annotation_clip_count"] == 4
    assert result["raw_frame_clip_count"] == 4
    assert result["valid_json_clip_count"] == 2
    assert result["clips_matched"] is False
    assert result["total_frames_annotated"] == 5
    assert result["total_raw_frame_files"] == 5
    assert result["total_annotations"] == 2
    assert result["ava_format_dir"] == {"exists": False, "files": []}
    assert result["integrity"] == {
        "ok": False,
        "missing_json_clips": [clip_missing_json],
        "invalid_json_clips": [clip_invalid_json],
        "missing_raw_frame_clips": [clip_missing_raw],
        "extra_raw_frame_clips": [clip_extra_raw],
        "frame_count_mismatches": [],
    }


def test_audit_cvb_frame_count_mismatch(tmp_path: Path) -> None:
    clip = "0001_arm01_gopro1_20200322_100000_beh1_ani1_ins1_cut_1"
    _write_cvb_clip(
        tmp_path,
        clip,
        images=_make_coco_images(4),
        annotations=[
            _make_coco_ann(
                1,
                1,
                bbox=[10.0, 20.0, 30.0, 40.0],
                behavior="grazing",
                animal_id="cow_1",
                track_id=0,
            )
        ],
        raw_frame_count=3,
    )

    result = audit_cvb(tmp_path)

    assert result["clips_matched"] is True
    assert result["total_frames_annotated"] == 4
    assert result["total_raw_frame_files"] == 3
    assert result["integrity"]["ok"] is False
    assert result["integrity"]["frame_count_mismatches"] == [
        {"clip_id": clip, "json_frames": 4, "raw_frames": 3}
    ]


def test_audit_cvb_missing_annotations_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        audit_cvb(tmp_path)


def test_audit_cvb_detects_normalized_bbox_and_renders_sim(tmp_path: Path) -> None:
    fbsi_dir = tmp_path / "fbsi"
    cvb_dir = tmp_path / "cvb"
    fbsi_dir.mkdir()
    cvb_dir.mkdir()
    _build_valid_fbsi(fbsi_dir)

    clip = "0001_arm01_gopro1_20200322_100000_beh1_ani1_ins1_cut_1"
    _write_cvb_clip(
        cvb_dir,
        clip,
        images=_make_coco_images(1),
        annotations=[
            _make_coco_ann(
                1,
                1,
                bbox=[0.1, 0.2, 0.3, 0.4],
                behavior="grazing",
                animal_id="cow_1",
                track_id=0,
            )
        ],
        raw_frame_count=1,
    )

    cvb_result = audit_cvb(cvb_dir)
    assert cvb_result["coco_schema"]["bbox_normalized_detected"] is True
    assert cvb_result["coco_schema"]["bbox_max_value"] == 0.4

    report = render_audit_report(audit_fbsi(fbsi_dir), cvb_result)
    assert "| Normalização detectada (`<= 1.0`) | Sim |" in report


def test_audit_cvb_missing_raw_frames_dir_audits_valid_clips(tmp_path: Path) -> None:
    clip_a = "0001_arm01_gopro1_20200322_100000_beh1_ani1_ins1_cut_1"
    clip_b = "0002_arm01_gopro2_20200323_110000_beh2_ani1_ins1_cut_1"

    _write_cvb_clip(
        tmp_path,
        clip_a,
        images=_make_coco_images(2),
        annotations=[
            _make_coco_ann(
                1,
                1,
                bbox=[10.0, 20.0, 30.0, 40.0],
                behavior="grazing",
                animal_id="cow_1",
                track_id=0,
            )
        ],
        raw_frame_count=None,
    )
    _write_cvb_clip(
        tmp_path,
        clip_b,
        images=_make_coco_images(3),
        annotations=[
            _make_coco_ann(
                1,
                1,
                bbox=[15.0, 25.0, 35.0, 45.0],
                behavior="drinking",
                animal_id="cow_2",
                track_id=1,
            )
        ],
        raw_frame_count=None,
    )
    assert not (tmp_path / "raw_frames").exists()

    result = audit_cvb(tmp_path)

    assert result["annotation_clip_count"] == 2
    assert result["raw_frame_clip_count"] == 0
    assert result["valid_json_clip_count"] == 2
    assert result["clips_matched"] is False
    assert result["total_frames_annotated"] == 5
    assert result["total_raw_frame_files"] == 0
    assert result["total_annotations"] == 2
    assert result["behavior_annotation_counts"] == {"drinking": 1, "grazing": 1}
    assert result["integrity"] == {
        "ok": False,
        "missing_json_clips": [],
        "invalid_json_clips": [],
        "missing_raw_frame_clips": [clip_a, clip_b],
        "extra_raw_frame_clips": [],
        "frame_count_mismatches": [],
    }


def test_audit_cvb_handles_non_dict_json_and_missing_attributes(tmp_path: Path) -> None:
    clip_list_json = "0001_arm01_gopro1_20200322_100000_beh1_ani1_ins1_cut_1"
    clip_no_attrs = "0002_arm01_gopro2_20200323_110000_beh2_ani1_ins1_cut_1"

    _write_cvb_clip(
        tmp_path,
        clip_list_json,
        images=[],
        annotations=[],
        raw_frame_count=1,
        write_json=False,
    )
    (
        tmp_path / "annotations" / clip_list_json / "annotations" / "instances_default.json"
    ).write_text("[]", encoding="utf-8")

    _write_cvb_clip(
        tmp_path,
        clip_no_attrs,
        images=_make_coco_images(1),
        annotations=[
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "segmentation": [],
                "area": 100.0,
                "bbox": [10.0, 20.0, 10.0, 10.0],
                "iscrowd": 0,
            }
        ],
        raw_frame_count=1,
    )

    result = audit_cvb(tmp_path)

    assert result["valid_json_clip_count"] == 1
    assert result["total_annotations"] == 1
    assert result["track_id_coverage"] == {"present": 0, "missing": 1, "pct": 0.0}
    assert result["animal_id_coverage"] == {
        "known": 0,
        "unknown": 0,
        "missing": 1,
        "known_pct": 0.0,
        "unknown_pct": 0.0,
    }
    assert result["integrity"]["ok"] is False
    assert result["integrity"]["invalid_json_clips"] == [clip_list_json]


def _build_valid_cvb(cvb_root: Path) -> None:
    clip_a = "0001_arm01_gopro1_20200322_100000_beh1_ani1_ins1_cut_1"
    clip_b = "0001_arm01_gopro1_20200322_100000_beh7_ani2_ins1_cut_2"
    clip_c = "0002_arm01_gopro2_20200323_110000_beh2_ani1_ins1_cut_1"

    _write_cvb_clip(
        cvb_root,
        clip_a,
        images=_make_coco_images(2, width=1920, height=1080),
        annotations=[
            _make_coco_ann(
                1,
                1,
                bbox=[100.0, 200.0, 50.0, 60.0],
                behavior="grazing",
                animal_id="cow_1",
                track_id=0,
            ),
            _make_coco_ann(
                2,
                2,
                bbox=[110.0, 210.0, 55.0, 65.0],
                behavior="grazing",
                animal_id="unknown",
                track_id=1,
            ),
            _make_coco_ann(
                3,
                2,
                bbox=[300.0, 400.0, 70.0, 80.0],
                behavior="none",
                animal_id="cow_2",
                track_id=2,
            ),
        ],
        raw_frame_count=2,
    )
    _write_cvb_clip(
        cvb_root,
        clip_b,
        images=_make_coco_images(3, width=1920, height=1080),
        annotations=[
            _make_coco_ann(
                1,
                1,
                bbox=[50.0, 60.0, 40.0, 50.0],
                behavior="none",
                animal_id="unknown",
                track_id=0,
            ),
            _make_coco_ann(
                2,
                2,
                bbox=[52.0, 62.0, 40.0, 50.0],
                behavior="none",
                animal_id="cow_3",
                track_id=None,
            ),
        ],
        raw_frame_count=3,
    )
    _write_cvb_clip(
        cvb_root,
        clip_c,
        images=_make_coco_images(2, width=1280, height=720),
        annotations=[
            _make_coco_ann(
                1,
                1,
                bbox=[10.0, 20.0, 30.0, 40.0],
                behavior="walking",
                animal_id=None,
                track_id=5,
            ),
            _make_coco_ann(
                2,
                2,
                bbox=[15.0, 25.0, 35.0, 45.0],
                behavior="drinking",
                animal_id="cow_4",
                track_id=6,
            ),
        ],
        raw_frame_count=2,
    )

    ava_dir = cvb_root / "cvb_in_ava_format"
    ava_dir.mkdir(parents=True, exist_ok=True)
    for fname in ["ava_train_set.csv", "ava_val_set.csv", "behaviour_list.pbtx"]:
        (ava_dir / fname).write_text("dummy\n", encoding="utf-8")


def test_render_audit_report_contains_required_sections_and_determinism(tmp_path: Path) -> None:
    fbsi_dir = tmp_path / "fbsi"
    cvb_dir = tmp_path / "cvb"
    fbsi_dir.mkdir()
    cvb_dir.mkdir()

    _build_valid_fbsi(fbsi_dir)
    _build_valid_cvb(cvb_dir)

    fbsi_audit = audit_fbsi(fbsi_dir)
    cvb_audit = audit_cvb(cvb_dir)

    report = render_audit_report(fbsi_audit, cvb_audit, fbsi_license="CC BY 4.0")
    report_repeat = render_audit_report(fbsi_audit, cvb_audit, fbsi_license="CC BY 4.0")

    assert report == report_repeat
    assert report.endswith("\n")
    assert not report.endswith("\n\n")
    assert "\r\n" not in report
    assert str(tmp_path) not in report
    assert tmp_path.as_posix() not in report

    # Resumo executivo e respostas às questões em aberto (PRD / Issue #3)
    assert "Issue #3" in report
    assert "ADR-0001" in report
    assert "ADR-0002" in report
    assert "RNF07" in report
    assert "CC BY 4.0" in report
    assert "CC BY-NC-SA 4.0" in report
    assert "pixels [x, y, w, h]" in report

    # Seção FBSI
    assert "original_name" in report
    assert "Score 1-2" in report
    for score_label in ["0.0", "0.5", "1.0", "2.0", "3.0", "4.0"]:
        assert score_label in report
    assert "farm x score" in report.lower()
    assert "score x adjustment" in report.lower()
    assert "US04" in report
    assert "RF02" in report
    assert "0.5 -> increase" in report or "0.5` -> `increase`" in report
    assert "1.0 -> maintenance" in report or "1.0` -> `maintenance`" in report
    assert "E02" in report
    assert "RNF06" in report

    # Seção CVB
    assert "cvb_in_ava_format" in report
    assert "1920x1080" in report
    assert "1280x720" in report
    assert "attributes.track_id" in report
    assert "attributes.id" in report
    assert '"unknown"' in report or "`unknown`" in report
    assert "85.71" in report  # 6/7 * 100 = 85.7143%
    assert "57.14" in report  # 4/7 * 100 = 57.1429%
    assert "28.57" in report  # 2/7 * 100 = 28.5714%
    for beh in ["drinking", "grazing", "none", "walking"]:
        assert beh in report
    for beh_code in ["beh1", "beh2", "beh7"]:
        assert beh_code in report
    assert "recording_prefix" in report

    # Seção Licenças e Governança
    assert "dados/" in report


def test_render_audit_report_fallback_fbsi_license(tmp_path: Path) -> None:
    fbsi_dir = tmp_path / "fbsi"
    cvb_dir = tmp_path / "cvb"
    fbsi_dir.mkdir()
    cvb_dir.mkdir()

    _build_valid_fbsi(fbsi_dir)
    _build_valid_cvb(cvb_dir)

    fbsi_audit = audit_fbsi(fbsi_dir)
    cvb_audit = audit_cvb(cvb_dir)

    report = render_audit_report(fbsi_audit, cvb_audit)
    assert fbsi_audit["license"] in report


def test_render_audit_report_displays_integrity_divergences(tmp_path: Path) -> None:
    fbsi_dir = tmp_path / "fbsi"
    cvb_dir = tmp_path / "cvb"
    fbsi_dir.mkdir()
    cvb_dir.mkdir()

    rows = [
        {
            "name_id": "item_1",
            "farm": "0",
            "diet_composition": "corn",
            "feed_bunk_background": "concrete",
            "feed_bunk_format": "U",
            "adjustment": "increase",
            "score": "0",
        }
    ]
    _write_csv(fbsi_dir / "annotations.csv", rows)

    clip = "0001_arm01_gopro1_20200322_100000_beh1_ani1_ins1_cut_1"
    _write_cvb_clip(
        cvb_dir,
        clip,
        images=_make_coco_images(2),
        annotations=[
            _make_coco_ann(
                1,
                1,
                bbox=[10.0, 20.0, 30.0, 40.0],
                behavior="grazing",
                animal_id="cow_1",
                track_id=0,
            )
        ],
        raw_frame_count=1,
    )

    fbsi_audit = audit_fbsi(fbsi_dir)
    cvb_audit = audit_cvb(cvb_dir)

    report = render_audit_report(fbsi_audit, cvb_audit)
    assert "item_1" in report
    assert clip in report


def test_write_audit_report_and_cli_main(tmp_path: Path) -> None:
    fbsi_dir = tmp_path / "fbsi"
    cvb_dir = tmp_path / "cvb"
    fbsi_dir.mkdir()
    cvb_dir.mkdir()

    _build_valid_fbsi(fbsi_dir)
    _build_valid_cvb(cvb_dir)

    output_path = tmp_path / "nested" / "docs" / "auditoria-dados.md"

    returned_path = write_audit_report(
        fbsi_dir=fbsi_dir,
        cvb_dir=cvb_dir,
        output_path=output_path,
        fbsi_license="CC BY 4.0",
    )
    assert returned_path == output_path
    first_bytes = output_path.read_bytes()

    exit_code = main(
        [
            "--fbsi-dir",
            str(fbsi_dir),
            "--cvb-dir",
            str(cvb_dir),
            "--output",
            str(output_path),
            "--fbsi-license",
            "CC BY 4.0",
        ]
    )
    assert exit_code == 0

    second_bytes = output_path.read_bytes()
    assert first_bytes == second_bytes
    assert b"\r\n" not in second_bytes
    assert second_bytes.endswith(b"\n")

    text = second_bytes.decode("utf-8")
    assert "CC BY 4.0" in text
    assert "CC BY-NC-SA 4.0" in text
    assert str(tmp_path) not in text
    assert tmp_path.as_posix() not in text


def test_cli_subprocess_smoke_on_tmp_path(tmp_path: Path) -> None:
    fbsi_dir = tmp_path / "fbsi"
    cvb_dir = tmp_path / "cvb"
    fbsi_dir.mkdir()
    cvb_dir.mkdir()

    _build_valid_fbsi(fbsi_dir)
    _build_valid_cvb(cvb_dir)

    output_path = tmp_path / "out" / "auditoria-dados.md"
    repo_root = Path(__file__).resolve().parent.parent
    cmd = [
        sys.executable,
        "-m",
        "data.audit",
        "--fbsi-dir",
        str(fbsi_dir),
        "--cvb-dir",
        str(cvb_dir),
        "--output",
        str(output_path),
        "--fbsi-license",
        "CC BY 4.0",
    ]

    first = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=False)
    assert first.returncode == 0, first.stderr
    assert output_path.is_file()
    first_bytes = output_path.read_bytes()

    second = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=False)
    assert second.returncode == 0, second.stderr
    second_bytes = output_path.read_bytes()

    assert first_bytes == second_bytes
    assert b"\r\n" not in first_bytes
    assert first_bytes.endswith(b"\n")
    text = first_bytes.decode("utf-8")
    assert "CC BY 4.0" in text
    assert "CC BY-NC-SA 4.0" in text
    assert str(tmp_path) not in text
    assert tmp_path.as_posix() not in text
