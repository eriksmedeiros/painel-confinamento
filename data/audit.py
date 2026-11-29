"""Auditoria somente leitura dos datasets locais (FBSI e CVB)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SDSU_SCORES = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
DATE_INDICATORS = {"date", "data", "timestamp", "datetime", "time", "captured"}
DEFAULT_FBSI_LICENSE = (
    "Pendente de confirmação no Mendeley (https://data.mendeley.com/datasets/p9cr67s6jp)"
)


def _has_date_indicator(names: list[str] | set[str]) -> bool:
    for name in names:
        tokens = {tok for tok in re.split(r"[^a-z0-9]+", name.lower()) if tok}
        if tokens & DATE_INDICATORS:
            return True
    return False


def _inspect_files_by_stem(
    base_dir: Path,
    target_dir: Path,
    extensions: set[str],
    expected_stems: set[str],
) -> tuple[list[Path], list[str], list[str], list[str]]:
    if target_dir.is_dir():
        files = sorted(
            (p for p in target_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions),
            key=lambda p: p.as_posix(),
        )
    else:
        files = []

    stem_counts = Counter(p.stem for p in files)
    duplicate_stems = sorted(stem for stem, count in stem_counts.items() if count > 1)
    missing = sorted(expected_stems - set(stem_counts))
    extra = sorted(
        p.relative_to(base_dir).as_posix() for p in files if p.stem not in expected_stems
    )
    return files, duplicate_stems, missing, extra


def _collect_xml_tags(xml_files: list[Path]) -> set[str]:
    tags: set[str] = set()
    for xml_path in xml_files:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        for elem in root.iter():
            if elem is not root:
                tags.add(elem.tag)
    return tags


def audit_fbsi(fbsi_dir: Path | str) -> dict[str, Any]:
    """Inspeciona o dataset FBSI em modo somente leitura e retorna resumo estruturado."""
    fbsi_path = Path(fbsi_dir)
    csv_path = fbsi_path / "annotations.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Arquivo annotations.csv não encontrado em: {fbsi_path}")

    df = pd.read_csv(csv_path, dtype={"name_id": str})
    columns = [str(col) for col in df.columns]

    name_ids = df["name_id"].astype(str).tolist() if "name_id" in df.columns else []
    name_id_counts = Counter(name_ids)
    csv_name_id_set = set(name_id_counts)
    duplicate_name_ids = sorted(nid for nid, count in name_id_counts.items() if count > 1)

    dataset_dir = fbsi_path / "dataset"
    xml_dir = fbsi_path / "xml"

    image_files, dup_image_stems, missing_images, extra_images = _inspect_files_by_stem(
        fbsi_path, dataset_dir, IMAGE_EXTENSIONS, csv_name_id_set
    )
    xml_files, dup_xml_stems, missing_xmls, extra_xmls = _inspect_files_by_stem(
        fbsi_path, xml_dir, {".xml"}, csv_name_id_set
    )

    xml_tags = _collect_xml_tags(xml_files)
    xml_extra_tags = sorted(xml_tags - set(columns))

    farm_counts_raw: Counter[int] = Counter()
    score_dist_raw: dict[float, int] = {score: 0 for score in SDSU_SCORES}
    farm_x_score_raw: dict[int, Counter[float]] = defaultdict(Counter)
    score_x_adj_raw: dict[float, Counter[str]] = defaultdict(Counter)

    for row in df.to_dict(orient="records"):
        farm = int(row["farm"])
        score = float(row["score"])
        adjustment = str(row["adjustment"])

        farm_counts_raw[farm] += 1
        score_dist_raw[score] = score_dist_raw.get(score, 0) + 1
        farm_x_score_raw[farm][score] += 1
        score_x_adj_raw[score][adjustment] += 1

    farms = sorted(farm_counts_raw)
    farm_counts = {farm: int(farm_counts_raw[farm]) for farm in farms}
    score_distribution = {score: int(score_dist_raw[score]) for score in sorted(score_dist_raw)}
    farm_x_score = {
        farm: {
            score: int(farm_x_score_raw[farm][score]) for score in sorted(farm_x_score_raw[farm])
        }
        for farm in farms
    }
    score_x_adjustment = {
        score: {adj: int(score_x_adj_raw[score][adj]) for adj in sorted(score_x_adj_raw[score])}
        for score in sorted(score_x_adj_raw)
    }

    image_folders = (
        sorted(p.name for p in dataset_dir.iterdir() if p.is_dir()) if dataset_dir.is_dir() else []
    )

    one_to_one_images = (
        not duplicate_name_ids and not dup_image_stems and not missing_images and not extra_images
    )
    one_to_one_xmls = (
        not duplicate_name_ids and not dup_xml_stems and not missing_xmls and not extra_xmls
    )

    return {
        "dataset": "FBSI",
        "total_rows": int(len(df)),
        "unique_name_ids": len(csv_name_id_set),
        "duplicate_name_ids": duplicate_name_ids,
        "total_images": len(image_files),
        "total_xmls": len(xml_files),
        "columns": columns,
        "xml_extra_tags": xml_extra_tags,
        "has_farm_metadata": "farm" in columns,
        "has_date_metadata": _has_date_indicator(set(columns) | xml_tags),
        "farms": farms,
        "farm_counts": farm_counts,
        "score_distribution": score_distribution,
        "farm_x_score": farm_x_score,
        "score_x_adjustment": score_x_adjustment,
        "image_folders": image_folders,
        "one_to_one_images": one_to_one_images,
        "one_to_one_xmls": one_to_one_xmls,
        "integrity": {
            "ok": one_to_one_images and one_to_one_xmls,
            "missing_images": missing_images,
            "extra_images": extra_images,
            "duplicate_image_stems": dup_image_stems,
            "missing_xmls": missing_xmls,
            "extra_xmls": extra_xmls,
            "duplicate_xml_stems": dup_xml_stems,
        },
        "license": DEFAULT_FBSI_LICENSE,
    }
