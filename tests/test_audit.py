import json
from pathlib import Path

import pytest

from data.audit import audit_fbsi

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
