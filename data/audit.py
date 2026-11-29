"""Auditoria somente leitura dos datasets locais (FBSI e CVB)."""

from __future__ import annotations

import json
import os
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
CVB_LICENSE = "CC BY-NC-SA 4.0"
CVB_BEH_CODE_PATTERN = re.compile(r"_(beh\d+)_")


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


def parse_cvb_beh_code(clip_id: str) -> str | None:
    """Extrai o código comportamental (`behN`) do identificador de clipe CVB."""
    match = CVB_BEH_CODE_PATTERN.search(clip_id)
    return match.group(1) if match else None


def parse_cvb_recording_prefix(clip_id: str) -> str:
    """Extrai o prefixo da gravação de origem anterior a `_behN_` (ou retorna `clip_id`)."""
    match = CVB_BEH_CODE_PATTERN.search(clip_id)
    return clip_id[: match.start()] if match else clip_id


def _list_subdirs(directory: Path) -> list[str]:
    if not directory.is_dir():
        return []
    with os.scandir(directory) as entries:
        return sorted(entry.name for entry in entries if entry.is_dir())


def _count_image_files(directory: Path) -> int:
    count = 0
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_file() and os.path.splitext(entry.name)[1].lower() in IMAGE_EXTENSIONS:
                count += 1
    return count


def _select_dominant_behavior(clip_behaviors: Counter[str]) -> str | None:
    if not clip_behaviors:
        return None
    non_none = {beh: cnt for beh, cnt in clip_behaviors.items() if beh != "none"}
    if non_none:
        return min(non_none.items(), key=lambda item: (-item[1], item[0]))[0]
    return "none" if "none" in clip_behaviors else None


def _pct(part: int, total: int) -> float:
    return round((part / total) * 100.0, 4) if total > 0 else 0.0


def _inspect_ava_dir(ava_dir: Path) -> dict[str, Any]:
    if not ava_dir.is_dir():
        return {"exists": False, "files": []}
    with os.scandir(ava_dir) as entries:
        files = sorted(entry.name for entry in entries if entry.is_file())
    return {"exists": True, "files": files}


def _summarize_recording_prefixes(prefix_counts: Counter[str]) -> dict[str, int]:
    shared = [cnt for cnt in prefix_counts.values() if cnt > 1]
    return {
        "total_distinct": len(prefix_counts),
        "shared_prefix_count": len(shared),
        "clips_in_shared_prefixes": sum(shared),
        "max_clips_per_prefix": max(prefix_counts.values()) if prefix_counts else 0,
    }


def _sorted_counter(counter: Counter[Any]) -> dict[Any, int]:
    return {key: int(counter[key]) for key in sorted(counter)}


def audit_cvb(cvb_dir: Path | str) -> dict[str, Any]:
    """Inspeciona o dataset CVB em modo somente leitura e retorna resumo estruturado."""
    cvb_path = Path(cvb_dir)
    annotations_dir = cvb_path / "annotations"
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"Diretório annotations/ não encontrado em: {cvb_path}")

    raw_frames_dir = cvb_path / "raw_frames"
    annotation_clips = _list_subdirs(annotations_dir)
    raw_frame_clips = _list_subdirs(raw_frames_dir)

    annotation_clip_set = set(annotation_clips)
    raw_frame_clip_set = set(raw_frame_clips)
    missing_raw_frame_clips = sorted(annotation_clip_set - raw_frame_clip_set)
    extra_raw_frame_clips = sorted(raw_frame_clip_set - annotation_clip_set)

    raw_frame_counts = {
        clip_id: _count_image_files(raw_frames_dir / clip_id) for clip_id in raw_frame_clips
    }
    total_raw_frame_files = sum(raw_frame_counts.values())

    valid_json_clip_count = 0
    total_frames_annotated = 0
    total_annotations = 0
    frame_count_dist: Counter[int] = Counter()
    resolution_counts: Counter[str] = Counter()
    top_level_keys: set[str] = set()
    categories: set[str] = set()
    attribute_keys: set[str] = set()
    bbox_max_value: float | None = None

    track_id_present = 0
    track_id_missing = 0
    animal_id_known = 0
    animal_id_unknown = 0
    animal_id_missing = 0

    behavior_annotation_counts: Counter[str] = Counter()
    behavior_clip_counts: Counter[str] = Counter()
    dominant_behavior_clip_counts: Counter[str] = Counter()
    beh_code_counts: Counter[str] = Counter()
    prefix_counts: Counter[str] = Counter()

    missing_json_clips: list[str] = []
    invalid_json_clips: list[str] = []
    frame_count_mismatches: list[dict[str, Any]] = []

    for clip_id in annotation_clips:
        beh_code = parse_cvb_beh_code(clip_id)
        if beh_code is not None:
            beh_code_counts[beh_code] += 1
        prefix_counts[parse_cvb_recording_prefix(clip_id)] += 1

        json_path = annotations_dir / clip_id / "annotations" / "instances_default.json"
        if not json_path.is_file():
            missing_json_clips.append(clip_id)
            continue

        try:
            with json_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            invalid_json_clips.append(clip_id)
            continue

        if not isinstance(data, dict):
            invalid_json_clips.append(clip_id)
            continue

        valid_json_clip_count += 1
        top_level_keys.update(str(k) for k in data.keys())

        raw_cats = data.get("categories", [])
        if isinstance(raw_cats, list):
            for cat in raw_cats:
                if isinstance(cat, dict) and cat.get("name") is not None:
                    categories.add(str(cat["name"]))

        images = data.get("images", [])
        if not isinstance(images, list):
            images = []
        num_images = len(images)
        total_frames_annotated += num_images
        frame_count_dist[num_images] += 1

        if clip_id in raw_frame_counts and raw_frame_counts[clip_id] != num_images:
            frame_count_mismatches.append(
                {
                    "clip_id": clip_id,
                    "json_frames": num_images,
                    "raw_frames": raw_frame_counts[clip_id],
                }
            )

        for img in images:
            if isinstance(img, dict) and "width" in img and "height" in img:
                resolution_counts[f"{int(img['width'])}x{int(img['height'])}"] += 1

        annotations = data.get("annotations", [])
        if not isinstance(annotations, list):
            annotations = []

        clip_behaviors: Counter[str] = Counter()
        for ann in annotations:
            if not isinstance(ann, dict):
                continue
            total_annotations += 1

            bbox = ann.get("bbox")
            if isinstance(bbox, list):
                for coord in bbox:
                    val = float(coord)
                    if bbox_max_value is None or val > bbox_max_value:
                        bbox_max_value = val

            attrs = ann.get("attributes")
            if not isinstance(attrs, dict):
                track_id_missing += 1
                animal_id_missing += 1
                continue

            attribute_keys.update(str(k) for k in attrs.keys())

            track_id = attrs.get("track_id")
            if track_id is not None and track_id != "":
                track_id_present += 1
            else:
                track_id_missing += 1

            animal_id = attrs.get("id")
            if animal_id is None or (isinstance(animal_id, str) and animal_id.strip() == ""):
                animal_id_missing += 1
            elif animal_id == "unknown":
                animal_id_unknown += 1
            else:
                animal_id_known += 1

            behavior = attrs.get("behavior")
            if behavior is not None and str(behavior) != "":
                beh_name = str(behavior)
                behavior_annotation_counts[beh_name] += 1
                clip_behaviors[beh_name] += 1

        for beh_name in clip_behaviors:
            behavior_clip_counts[beh_name] += 1
        dominant = _select_dominant_behavior(clip_behaviors)
        if dominant is not None:
            dominant_behavior_clip_counts[dominant] += 1

    bbox_normalized_detected = bbox_max_value is not None and bbox_max_value <= 1.0
    integrity_ok = (
        not missing_json_clips
        and not invalid_json_clips
        and not missing_raw_frame_clips
        and not extra_raw_frame_clips
        and not frame_count_mismatches
    )

    return {
        "dataset": "CVB",
        "license": CVB_LICENSE,
        "annotation_clip_count": len(annotation_clips),
        "raw_frame_clip_count": len(raw_frame_clips),
        "valid_json_clip_count": valid_json_clip_count,
        "clips_matched": not missing_raw_frame_clips and not extra_raw_frame_clips,
        "total_frames_annotated": total_frames_annotated,
        "total_raw_frame_files": total_raw_frame_files,
        "frames_per_clip": {
            "min": min(frame_count_dist) if frame_count_dist else 0,
            "max": max(frame_count_dist) if frame_count_dist else 0,
            "distribution": _sorted_counter(frame_count_dist),
        },
        "resolutions": _sorted_counter(resolution_counts),
        "coco_schema": {
            "top_level_keys": sorted(top_level_keys),
            "categories": sorted(categories),
            "bbox_format": "pixels [x, y, w, h]",
            "bbox_normalized_detected": bbox_normalized_detected,
            "bbox_max_value": bbox_max_value,
            "annotation_attribute_keys": sorted(attribute_keys),
        },
        "total_annotations": total_annotations,
        "track_id_coverage": {
            "present": track_id_present,
            "missing": track_id_missing,
            "pct": _pct(track_id_present, total_annotations),
        },
        "animal_id_coverage": {
            "known": animal_id_known,
            "unknown": animal_id_unknown,
            "missing": animal_id_missing,
            "known_pct": _pct(animal_id_known, total_annotations),
            "unknown_pct": _pct(animal_id_unknown, total_annotations),
        },
        "behavior_annotation_counts": _sorted_counter(behavior_annotation_counts),
        "behavior_clip_counts": _sorted_counter(behavior_clip_counts),
        "dominant_behavior_clip_counts": _sorted_counter(dominant_behavior_clip_counts),
        "beh_code_distribution": _sorted_counter(beh_code_counts),
        "recording_prefixes": _summarize_recording_prefixes(prefix_counts),
        "ava_format_dir": _inspect_ava_dir(cvb_path / "cvb_in_ava_format"),
        "integrity": {
            "ok": integrity_ok,
            "missing_json_clips": missing_json_clips,
            "invalid_json_clips": invalid_json_clips,
            "missing_raw_frame_clips": missing_raw_frame_clips,
            "extra_raw_frame_clips": extra_raw_frame_clips,
            "frame_count_mismatches": frame_count_mismatches,
        },
    }
