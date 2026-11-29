"""Auditoria somente leitura dos datasets locais (FBSI e CVB)."""

from __future__ import annotations

import argparse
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
        normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
        normalized = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", normalized)
        tokens = {tok for tok in re.split(r"[^a-z0-9]+", normalized.lower()) if tok}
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


def _format_pct_str(part: int, total: int) -> str:
    return f"{(part / total) * 100.0:.2f}%" if total > 0 else "0.00%"


def _format_code_list(items: list[Any], empty_label: str = "Nenhum") -> str:
    if not items:
        return empty_label
    return ", ".join(f"`{item}`" for item in items)


def _format_md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def _format_key_count_map(counts: dict[Any, int], empty_label: str = "Nenhum") -> str:
    if not counts:
        return empty_label
    items = sorted(counts.items(), key=lambda item: str(item[0]))
    return ", ".join(f"`{key}`: {val}" for key, val in items)


def _render_executive_summary(
    fbsi_audit: dict[str, Any],
    cvb_audit: dict[str, Any],
    resolved_fbsi_license: str,
) -> list[str]:
    farms = sorted(fbsi_audit.get("farms", []), key=lambda f: int(f))
    has_farm = bool(fbsi_audit.get("has_farm_metadata"))
    has_date = bool(fbsi_audit.get("has_date_metadata"))
    farm_text = (
        f"`farm` presente ({len(farms)} fazendas: {_format_code_list(farms)})"
        if has_farm
        else "`farm` ausente"
    )
    date_text = "data/timestamp presente" if has_date else "data/timestamp ausente"

    total_ann = int(cvb_audit.get("total_annotations", 0))
    track_cov = cvb_audit.get("track_id_coverage", {})
    animal_cov = cvb_audit.get("animal_id_coverage", {})
    track_pct = float(track_cov.get("pct", 0.0))
    known_pct = float(animal_cov.get("known_pct", 0.0))
    unknown_pct = float(animal_cov.get("unknown_pct", 0.0))
    missing_id_pct = _pct(int(animal_cov.get("missing", 0)), total_ann)

    coco_schema = cvb_audit.get("coco_schema", {})
    bbox_fmt = str(coco_schema.get("bbox_format", "pixels [x, y, w, h]"))
    bbox_max = coco_schema.get("bbox_max_value")
    bbox_max_str = f"{bbox_max:g}" if isinstance(bbox_max, (int, float)) else "N/A"

    frames_info = cvb_audit.get("frames_per_clip", {})
    beh_ann_keys = sorted(cvb_audit.get("behavior_annotation_counts", {}).keys())
    beh_codes = sorted(cvb_audit.get("beh_code_distribution", {}).keys())
    prefixes = cvb_audit.get("recording_prefixes", {})

    rows = [
        [
            "Metadados de fazenda e data no FBSI",
            f"{farm_text}; {date_text}.",
            (
                "Split 70/15/15 estratificado por escore SDSU sem agrupamento "
                "por fazenda (`ADR-0001`)."
            ),
        ],
        [
            "Licença do FBSI (`RNF07`)",
            resolved_fbsi_license,
            "Registrar termos e atribuição exigidos pela fonte Mendeley (`RNF07`).",
        ],
        [
            "IDs persistentes por animal no CVB",
            (
                f"`attributes.track_id` presente em {track_pct:.2f}% das caixas; "
                f"`attributes.id` conhecido em {known_pct:.2f}%, "
                f'`"unknown"` em {unknown_pct:.2f}% e ausente em {missing_id_pct:.2f}%.'
            ),
            "Rastreamento intra-clipe garantido via `track_id`; reidentificação global limitada.",
        ],
        [
            "Formato das caixas no CVB",
            f"COCO em `{bbox_fmt}` (valor máximo observado: {bbox_max_str}).",
            "Converter para YOLO normalizado `[cx, cy, w, h]` no pré-processamento.",
        ],
        [
            "Comportamentos e estrutura de clipes do CVB",
            (
                f"{cvb_audit.get('annotation_clip_count', 0)} clipes "
                f"({frames_info.get('min', 0)}–{frames_info.get('max', 0)} quadros/clipe), "
                f"{len(beh_ann_keys)} comportamentos anotados, "
                f"{len(beh_codes)} códigos `beh_code` e "
                f"{prefixes.get('total_distinct', 0)} prefixos `recording_prefix`."
            ),
            "Split 70/15/15 estrito por `clip_id` estratificado por `beh_code` (`ADR-0002`).",
        ],
        [
            "Licença do CVB (`RNF07`)",
            str(cvb_audit.get("license", CVB_LICENSE)),
            "Uso estritamente não comercial, atribuição obrigatória e ShareAlike (`RNF07`).",
        ],
    ]

    lines = [
        "## Resumo Executivo — Questões em Aberto (PRD / Issue #3)",
        "",
        *_format_md_table(
            ["Questão em Aberto (PRD / Issue #3)", "Evidência Auditada", "Implicação / Referência"],
            rows,
        ),
    ]
    return lines


def _render_fbsi_section(fbsi_audit: dict[str, Any]) -> list[str]:
    total_rows = int(fbsi_audit.get("total_rows", 0))
    integrity = fbsi_audit.get("integrity", {})
    integrity_ok = bool(integrity.get("ok"))
    integrity_label = "Íntegro (OK)" if integrity_ok else "Divergências detectadas"

    summary_rows = [
        ["Total de linhas (`annotations.csv`)", str(total_rows)],
        ["`name_id` únicos", str(fbsi_audit.get("unique_name_ids", 0))],
        ["Total de imagens (`dataset/`)", str(fbsi_audit.get("total_images", 0))],
        ["Total de XMLs (`xml/`)", str(fbsi_audit.get("total_xmls", 0))],
        [
            "Correspondência 1:1 (CSV ↔ imagens)",
            "Sim" if fbsi_audit.get("one_to_one_images") else "Não",
        ],
        [
            "Correspondência 1:1 (CSV ↔ XMLs)",
            "Sim" if fbsi_audit.get("one_to_one_xmls") else "Não",
        ],
        ["Pastas de escore em `dataset/`", _format_code_list(fbsi_audit.get("image_folders", []))],
        ["Colunas do CSV", _format_code_list(fbsi_audit.get("columns", []))],
        ["Tags extras nos XMLs", _format_code_list(fbsi_audit.get("xml_extra_tags", []))],
        [
            "Metadado `farm` / metadado de data",
            (
                f"farm={'Sim' if fbsi_audit.get('has_farm_metadata') else 'Não'}, "
                f"data={'Sim' if fbsi_audit.get('has_date_metadata') else 'Não'}"
            ),
        ],
        ["Status de integridade", integrity_label],
    ]

    lines = [
        "## 1. Dataset FBSI (Módulo A — Leitura de Cocho)",
        "",
        "### Resumo Geral e Integridade",
        "",
        *_format_md_table(["Métrica", "Valor"], summary_rows),
    ]

    dup_ids = fbsi_audit.get("duplicate_name_ids", [])
    div_fields = [
        ("`name_id` duplicados no CSV", dup_ids),
        ("Imagens ausentes", integrity.get("missing_images", [])),
        ("Imagens órfãs/extras", integrity.get("extra_images", [])),
        ("Stems de imagem duplicados", integrity.get("duplicate_image_stems", [])),
        ("XMLs ausentes", integrity.get("missing_xmls", [])),
        ("XMLs órfãos/extras", integrity.get("extra_xmls", [])),
        ("Stems XML duplicados", integrity.get("duplicate_xml_stems", [])),
    ]
    non_empty_divs = [(label, vals) for label, vals in div_fields if vals]
    if non_empty_divs:
        lines.extend(["", "#### Divergências de Integridade Detectadas (FBSI)", ""])
        for label, vals in non_empty_divs:
            lines.append(f"- **{label}:** {_format_code_list(vals)}")

    raw_score_dist = fbsi_audit.get("score_distribution", {})
    score_keys = sorted(
        {float(k) for k in raw_score_dist} | set(SDSU_SCORES),
    )
    score_rows = []
    for score in score_keys:
        cnt = int(raw_score_dist.get(score, raw_score_dist.get(str(score), 0)))
        score_rows.append([f"`{score}`", str(cnt), _format_pct_str(cnt, total_rows)])

    lines.extend(
        [
            "",
            "### Distribuição dos Escores SDSU",
            "",
            *_format_md_table(["Escore SDSU", "Contagem", "Percentual"], score_rows),
        ]
    )

    farm_counts_raw = fbsi_audit.get("farm_counts", {})
    farm_x_score_raw = fbsi_audit.get("farm_x_score", {})
    farms = sorted(
        {int(f) for f in fbsi_audit.get("farms", [])} | {int(f) for f in farm_counts_raw}
    )
    farm_headers = ["Fazenda (`farm`)", "Total", "%"] + [f"`{s}`" for s in score_keys]
    farm_rows: list[list[str]] = []
    for farm in farms:
        f_total = int(farm_counts_raw.get(farm, farm_counts_raw.get(str(farm), 0)))
        f_scores = farm_x_score_raw.get(farm, farm_x_score_raw.get(str(farm), {}))
        row = [f"`{farm}`", str(f_total), _format_pct_str(f_total, total_rows)]
        for score in score_keys:
            s_cnt = int(f_scores.get(score, f_scores.get(str(score), 0)))
            row.append(str(s_cnt))
        farm_rows.append(row)

    lines.extend(
        [
            "",
            "### Distribuição por Fazenda e Tabela Cruzada (`farm x score`)",
            "",
            *_format_md_table(farm_headers, farm_rows),
        ]
    )

    score_x_adj_raw = fbsi_audit.get("score_x_adjustment", {})
    adj_labels = sorted(
        {
            str(adj)
            for adj_map in score_x_adj_raw.values()
            if isinstance(adj_map, dict)
            for adj in adj_map
        }
    )
    adj_headers = ["Escore SDSU"] + [f"`{adj}`" for adj in adj_labels] + ["Total"]
    adj_rows: list[list[str]] = []
    for score in score_keys:
        adj_map = score_x_adj_raw.get(score, score_x_adj_raw.get(str(score), {}))
        row_total = sum(int(v) for v in adj_map.values())
        row = [f"`{score}`"]
        for adj in adj_labels:
            row.append(str(int(adj_map.get(adj, 0))))
        row.append(str(row_total))
        adj_rows.append(row)

    lines.extend(
        [
            "",
            "### Tabela Cruzada (`score x adjustment`) e Divergência com US04 (`RF02`)",
            "",
            *_format_md_table(adj_headers, adj_rows),
            "",
            (
                "> **Nota — Divergência com US04 (`RF02`):** No `annotations.csv` original do FBSI "
                "observa-se `0.5` -> `increase` e `1.0` -> `maintenance` (além de `0.0` -> "
                "`increase` e `2.0..4.0` -> `decrease`), enquanto a regra atual da US04 (`RF02`) "
                "prevê `0.0` -> `aumentar`, `0.5` -> `manter` e `1.0..4.0` -> `reduzir`. "
                "Essa divergência permanece registrada para decisão consciente no E02."
            ),
            "",
            (
                "> **Nota — Limitação Metodológica (`ADR-0001` / `RNF06`):** Devido à ausência de "
                "metadado temporal e ao forte desbalanceamento entre fazendas, os splits 70/15/15 "
                "são estratificados por escore SDSU sem agrupamento por `farm`. Imagens de uma "
                "mesma fazenda podem ocorrer em `train`, `val` e `test`, exigindo análise de erro "
                "por fazenda no E02 e declaração explícita no painel e no relatório acadêmico."
            ),
        ]
    )

    return lines


def _render_cvb_section(cvb_audit: dict[str, Any]) -> list[str]:
    integrity = cvb_audit.get("integrity", {})
    integrity_ok = bool(integrity.get("ok"))
    integrity_label = "Íntegro (OK)" if integrity_ok else "Inconsistências detectadas"

    frames_info = cvb_audit.get("frames_per_clip", {})
    frames_dist = frames_info.get("distribution", {})
    frames_dist_str = ", ".join(
        f"{k} quadros: {v} clipes"
        for k, v in sorted(frames_dist.items(), key=lambda item: int(item[0]))
    )
    if not frames_dist_str:
        frames_dist_str = "N/A"

    ava_dir = cvb_audit.get("ava_format_dir", {})
    ava_status = (
        f"Presente ({_format_code_list(ava_dir.get('files', []))})"
        if ava_dir.get("exists")
        else "Ausente"
    )

    summary_rows = [
        ["Clipes em `annotations/`", str(cvb_audit.get("annotation_clip_count", 0))],
        ["Clipes em `raw_frames/`", str(cvb_audit.get("raw_frame_clip_count", 0))],
        ["Clipes com JSON válido", str(cvb_audit.get("valid_json_clip_count", 0))],
        [
            "Correspondência `annotations/` ↔ `raw_frames/`",
            "Sim" if cvb_audit.get("clips_matched") else "Não",
        ],
        ["Total de quadros anotados (JSON)", str(cvb_audit.get("total_frames_annotated", 0))],
        ["Total de arquivos em `raw_frames/`", str(cvb_audit.get("total_raw_frame_files", 0))],
        [
            "Quadros por clipe (mín–máx)",
            f"{frames_info.get('min', 0)}–{frames_info.get('max', 0)} ({frames_dist_str})",
        ],
        ["Resoluções observadas", _format_key_count_map(cvb_audit.get("resolutions", {}))],
        ["Diretório `cvb_in_ava_format/`", ava_status],
        ["Status de integridade", integrity_label],
    ]

    lines = [
        "## 2. Dataset CVB (Módulo B — Comportamento Bovino)",
        "",
        "### Resumo Geral e Integridade",
        "",
        *_format_md_table(["Métrica", "Valor"], summary_rows),
    ]

    mismatches = integrity.get("frame_count_mismatches", [])
    mismatch_labels = [
        f"{m['clip_id']} (json={m['json_frames']}, raw={m['raw_frames']})"
        for m in sorted(mismatches, key=lambda item: str(item.get("clip_id", "")))
    ]
    cvb_divs = [
        ("Clipes sem JSON", integrity.get("missing_json_clips", [])),
        ("Clipes com JSON inválido", integrity.get("invalid_json_clips", [])),
        ("Clipes ausentes em `raw_frames/`", integrity.get("missing_raw_frame_clips", [])),
        ("Clipes extras em `raw_frames/`", integrity.get("extra_raw_frame_clips", [])),
        ("Divergências de contagem de quadros", mismatch_labels),
    ]
    non_empty_cvb_divs = [(label, vals) for label, vals in cvb_divs if vals]
    if non_empty_cvb_divs:
        lines.extend(["", "#### Inconsistências de Integridade Detectadas (CVB)", ""])
        for label, vals in non_empty_cvb_divs:
            lines.append(f"- **{label}:** {_format_code_list(vals)}")

    coco = cvb_audit.get("coco_schema", {})
    bbox_max = coco.get("bbox_max_value")
    bbox_max_str = f"{bbox_max:g}" if isinstance(bbox_max, (int, float)) else "N/A"
    coco_rows = [
        ["Chaves de topo", _format_code_list(coco.get("top_level_keys", []))],
        ["Categorias", _format_code_list(coco.get("categories", []))],
        ["Formato das caixas (`bbox`)", f"`{coco.get('bbox_format', 'pixels [x, y, w, h]')}`"],
        [
            "Normalização detectada (`<= 1.0`)",
            "Sim" if coco.get("bbox_normalized_detected") else f"Não (máximo={bbox_max_str})",
        ],
        [
            "Atributos das anotações (`attributes`)",
            _format_code_list(coco.get("annotation_attribute_keys", [])),
        ],
    ]

    total_ann = int(cvb_audit.get("total_annotations", 0))
    track_cov = cvb_audit.get("track_id_coverage", {})
    animal_cov = cvb_audit.get("animal_id_coverage", {})
    id_rows = [
        [
            "`attributes.track_id` presente",
            str(track_cov.get("present", 0)),
            f"{float(track_cov.get('pct', 0.0)):.2f}%",
        ],
        [
            "`attributes.track_id` ausente",
            str(track_cov.get("missing", 0)),
            _format_pct_str(int(track_cov.get("missing", 0)), total_ann),
        ],
        [
            "`attributes.id` conhecido",
            str(animal_cov.get("known", 0)),
            f"{float(animal_cov.get('known_pct', 0.0)):.2f}%",
        ],
        [
            '`attributes.id` = `"unknown"`',
            str(animal_cov.get("unknown", 0)),
            f"{float(animal_cov.get('unknown_pct', 0.0)):.2f}%",
        ],
        [
            "`attributes.id` ausente",
            str(animal_cov.get("missing", 0)),
            _format_pct_str(int(animal_cov.get("missing", 0)), total_ann),
        ],
    ]

    lines.extend(
        [
            "",
            "### Schema COCO",
            "",
            *_format_md_table(["Propriedade", "Detalhe"], coco_rows),
            "",
            f"### Cobertura de Identificadores (`total_annotations={total_ann}`)",
            "",
            *_format_md_table(["Identificador", "Anotações", "Percentual"], id_rows),
        ]
    )

    beh_ann = cvb_audit.get("behavior_annotation_counts", {})
    beh_clips = cvb_audit.get("behavior_clip_counts", {})
    beh_dom = cvb_audit.get("dominant_behavior_clip_counts", {})
    all_behaviors = sorted(set(beh_ann) | set(beh_clips) | set(beh_dom))
    beh_rows = []
    for beh in all_behaviors:
        ann_cnt = int(beh_ann.get(beh, 0))
        clip_cnt = int(beh_clips.get(beh, 0))
        dom_cnt = int(beh_dom.get(beh, 0))
        beh_rows.append(
            [
                f"`{beh}`",
                str(ann_cnt),
                _format_pct_str(ann_cnt, total_ann),
                str(clip_cnt),
                str(dom_cnt),
            ]
        )

    lines.extend(
        [
            "",
            "### Distribuição de Comportamentos",
            "",
            *_format_md_table(
                [
                    "Comportamento",
                    "Anotações",
                    "% Anotações",
                    "Clipes com Ocorrência",
                    "Clipes como Dominante",
                ],
                beh_rows,
            ),
        ]
    )

    beh_code_dist = cvb_audit.get("beh_code_distribution", {})
    total_beh_clips = sum(int(v) for v in beh_code_dist.values())
    beh_code_rows = [
        [f"`{code}`", str(cnt), _format_pct_str(int(cnt), total_beh_clips)]
        for code, cnt in sorted(beh_code_dist.items(), key=lambda item: str(item[0]))
    ]

    prefixes = cvb_audit.get("recording_prefixes", {})
    prefix_rows = [
        ["Prefixos distintos (`recording_prefix`)", str(prefixes.get("total_distinct", 0))],
        ["Prefixos compartilhados (> 1 clipe)", str(prefixes.get("shared_prefix_count", 0))],
        ["Clipes em prefixos compartilhados", str(prefixes.get("clips_in_shared_prefixes", 0))],
        ["Máximo de clipes por prefixo", str(prefixes.get("max_clips_per_prefix", 0))],
    ]

    lines.extend(
        [
            "",
            "### Distribuição por `beh_code` e Análise de `recording_prefix` (`ADR-0002`)",
            "",
            *_format_md_table(["`beh_code`", "Clipes", "Percentual"], beh_code_rows),
            "",
            *_format_md_table(["Métrica de `recording_prefix`", "Valor"], prefix_rows),
            "",
            (
                "> **Nota — Estratégia de Split (`ADR-0002`):** A divisão 70/15/15 é feita "
                "estritamente por `clip_id` (eliminando vazamento intra-clipe) e estratificada por "
                "`beh_code`, preservando `recording_prefix` e `dominant_behavior` nos arquivos de "
                "split para rastreabilidade."
            ),
        ]
    )

    return lines


def _render_governance_section(
    fbsi_audit: dict[str, Any],
    cvb_audit: dict[str, Any],
    resolved_fbsi_license: str,
) -> list[str]:
    cvb_license = str(cvb_audit.get("license", CVB_LICENSE))
    versioning_policy = (
        "Dados brutos em `dados/` nunca versionados no Git; versionar apenas metadados e splits."
    )
    rows = [
        [
            "FBSI",
            "Mendeley Data (`https://data.mendeley.com/datasets/p9cr67s6jp`)",
            resolved_fbsi_license,
            "Atribuição acadêmica e verificação dos termos de uso (`RNF07`).",
            versioning_policy,
        ],
        [
            "CVB",
            "Cattle Visual Behavior (`dados/CVB_dataset`)",
            cvb_license,
            (
                "Uso estritamente não comercial, atribuição obrigatória e compartilhamento "
                "pela mesma licença (`RNF07`)."
            ),
            versioning_policy,
        ],
    ]
    return [
        "## 3. Licenças e Governança de Dados (`RNF07`)",
        "",
        *_format_md_table(
            ["Dataset", "Fonte / URL", "Licença", "Restrições", "Política de Versionamento"],
            rows,
        ),
    ]


def render_audit_report(
    fbsi_audit: dict[str, Any],
    cvb_audit: dict[str, Any],
    fbsi_license: str | None = None,
) -> str:
    """Renderiza em Markdown determinístico o relatório de auditoria dos datasets FBSI e CVB."""
    resolved_fbsi_license = (
        fbsi_license
        if fbsi_license is not None
        else str(fbsi_audit.get("license", DEFAULT_FBSI_LICENSE))
    )

    sections = [
        [
            "# Auditoria dos Datasets Locais (FBSI e CVB)",
            "",
            (
                "Relatório determinístico gerado em modo somente leitura a partir de estatísticas "
                "agregadas e inspeção de schema, sem expor imagens brutas ou caminhos locais."
            ),
        ],
        _render_executive_summary(fbsi_audit, cvb_audit, resolved_fbsi_license),
        _render_fbsi_section(fbsi_audit),
        _render_cvb_section(cvb_audit),
        _render_governance_section(fbsi_audit, cvb_audit, resolved_fbsi_license),
    ]

    blocks = ["\n".join(section) for section in sections]
    return "\n\n".join(blocks) + "\n"


def write_audit_report(
    fbsi_dir: Path | str,
    cvb_dir: Path | str,
    output_path: Path | str,
    fbsi_license: str | None = None,
) -> Path:
    """Audita FBSI e CVB em modo somente leitura e grava o relatório Markdown em UTF-8 (LF)."""
    fbsi_audit = audit_fbsi(fbsi_dir)
    cvb_audit = audit_cvb(cvb_dir)
    markdown = render_audit_report(fbsi_audit, cvb_audit, fbsi_license=fbsi_license)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(markdown)
    return out_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gera relatório determinístico de auditoria dos datasets FBSI e CVB.",
    )
    parser.add_argument(
        "--fbsi-dir",
        type=Path,
        default=Path("dados/FBSI_dataset"),
        help="Diretório raiz do dataset FBSI (padrão: dados/FBSI_dataset).",
    )
    parser.add_argument(
        "--cvb-dir",
        type=Path,
        default=Path("dados/CVB_dataset"),
        help="Diretório raiz do dataset CVB (padrão: dados/CVB_dataset).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/auditoria-dados.md"),
        help="Caminho do arquivo Markdown de saída (padrão: docs/auditoria-dados.md).",
    )
    parser.add_argument(
        "--fbsi-license",
        type=str,
        default=None,
        help="Sobrescreve a licença exibida para o dataset FBSI.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para geração do relatório de auditoria (`python -m data.audit`)."""
    args = _build_arg_parser().parse_args(argv)
    write_audit_report(
        fbsi_dir=args.fbsi_dir,
        cvb_dir=args.cvb_dir,
        output_path=args.output,
        fbsi_license=args.fbsi_license,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
