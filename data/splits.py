"""Geração determinística de splits sem vazamento para os datasets do projeto (RNF01/RNF02)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from data.audit import _select_dominant_behavior, parse_cvb_beh_code, parse_cvb_recording_prefix
from train.seed import set_seed

VALID_SPLITS = ("train", "val", "test")
FBSI_COLUMNS = ("name_id", "image_path", "score", "farm", "adjustment", "split")
CVB_COLUMNS = (
    "clip_id",
    "beh_code",
    "dominant_behavior",
    "num_frames",
    "recording_prefix",
    "split",
)
FBSI_EXPECTED_SCORES = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
DEFAULT_SEED = 42

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
_FBSI_REQUIRED_CSV_COLUMNS = {"name_id", "score", "farm", "adjustment"}


def _index_fbsi_images(fbsi_path: Path) -> dict[str, str]:
    """Mapeia cada stem de imagem sob ``dataset/`` ao caminho relativo POSIX."""
    dataset_dir = fbsi_path / "dataset"
    if dataset_dir.is_dir():
        image_files = sorted(
            (
                path
                for path in dataset_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
            ),
            key=lambda path: path.as_posix(),
        )
    else:
        image_files = []

    stem_counts = Counter(path.stem for path in image_files)
    duplicate_stems = sorted(stem for stem, count in stem_counts.items() if count > 1)
    if duplicate_stems:
        raise ValueError(
            "Stems de imagem duplicados encontrados em dataset/: " + ", ".join(duplicate_stems)
        )

    return {path.stem: path.relative_to(fbsi_path).as_posix() for path in image_files}


def _format_fbsi_split(split_df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Padroniza colunas, tipos e ordenação determinística de um split do FBSI."""
    formatted = split_df.copy()
    formatted["split"] = split_name
    formatted = formatted.loc[:, list(FBSI_COLUMNS)]
    formatted["name_id"] = formatted["name_id"].astype(str)
    formatted["image_path"] = formatted["image_path"].astype(str)
    formatted["score"] = formatted["score"].astype(float)
    formatted["farm"] = formatted["farm"].astype(int)
    formatted["adjustment"] = formatted["adjustment"].astype(str)
    formatted["split"] = formatted["split"].astype(str)
    return formatted.sort_values("name_id", kind="mergesort").reset_index(drop=True)


def _stratified_70_15_15(
    records_df: pd.DataFrame,
    stratify_col: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Executa divisão estratificada 70/15/15 em duas passadas."""
    train_df, temp_df = train_test_split(
        records_df,
        test_size=0.30,
        stratify=records_df[stratify_col],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df[stratify_col],
        random_state=seed,
    )
    return train_df, val_df, test_df


def _extract_cvb_clip_record(annotations_dir: Path, clip_id: str) -> dict[str, object]:
    """Lê metadados de um clipe CVB em modo somente leitura."""
    beh_code = parse_cvb_beh_code(clip_id)
    if beh_code is None:
        raise ValueError(f"Código comportamental (beh*) ausente ou inválido em clip_id: {clip_id}")

    json_path = annotations_dir / clip_id / "annotations" / "instances_default.json"
    if not json_path.is_file():
        raise ValueError(f"Arquivo instances_default.json ausente para o clipe: {clip_id}")

    try:
        with json_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"JSON inválido em instances_default.json para o clipe: {clip_id}"
        ) from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Estrutura JSON inválida para o clipe: {clip_id}")

    images = payload.get("images", [])
    if not isinstance(images, list):
        raise ValueError(f"Campo 'images' inválido em instances_default.json para: {clip_id}")

    annotations = payload.get("annotations", [])
    if not isinstance(annotations, list):
        raise ValueError(f"Campo 'annotations' inválido em instances_default.json para: {clip_id}")

    clip_behaviors: Counter[str] = Counter()
    for ann in annotations:
        if not isinstance(ann, dict):
            continue
        attrs = ann.get("attributes")
        if not isinstance(attrs, dict):
            continue
        behavior = attrs.get("behavior")
        if behavior is not None and str(behavior) != "":
            clip_behaviors[str(behavior)] += 1

    dominant_behavior = _select_dominant_behavior(clip_behaviors) or "none"

    return {
        "clip_id": clip_id,
        "beh_code": beh_code,
        "dominant_behavior": dominant_behavior,
        "num_frames": int(len(images)),
        "recording_prefix": parse_cvb_recording_prefix(clip_id),
    }


def _format_cvb_split(split_df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Padroniza colunas, tipos e ordenação determinística de um split do CVB."""
    formatted = split_df.copy()
    formatted["split"] = split_name
    formatted = formatted.loc[:, list(CVB_COLUMNS)]
    for col in ("clip_id", "beh_code", "dominant_behavior", "recording_prefix", "split"):
        formatted[col] = formatted[col].astype(str)
    formatted["num_frames"] = formatted["num_frames"].astype(int)
    return formatted.sort_values("clip_id", kind="mergesort").reset_index(drop=True)


def generate_fbsi_splits(
    fbsi_dir: Path | str,
    seed: int = DEFAULT_SEED,
) -> dict[str, pd.DataFrame]:
    """Gera divisão estratificada 70/15/15 por ``score`` para o dataset FBSI."""
    set_seed(seed)

    fbsi_path = Path(fbsi_dir)
    csv_path = fbsi_path / "annotations.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Arquivo annotations.csv não encontrado em: {fbsi_path}")

    raw_df = pd.read_csv(csv_path, dtype={"name_id": str, "adjustment": str})
    missing_cols = sorted(_FBSI_REQUIRED_CSV_COLUMNS - set(raw_df.columns))
    if missing_cols:
        raise ValueError(
            "Colunas obrigatórias ausentes em annotations.csv: " + ", ".join(missing_cols)
        )

    raw_df["name_id"] = raw_df["name_id"].astype(str)
    name_id_counts = Counter(raw_df["name_id"].tolist())
    duplicate_name_ids = sorted(nid for nid, count in name_id_counts.items() if count > 1)
    if duplicate_name_ids:
        raise ValueError(
            "name_id duplicados encontrados em annotations.csv: " + ", ".join(duplicate_name_ids)
        )

    image_by_stem = _index_fbsi_images(fbsi_path)
    missing_images = sorted(nid for nid in raw_df["name_id"].tolist() if nid not in image_by_stem)
    if missing_images:
        raise ValueError("Imagens ausentes em dataset/ para name_id: " + ", ".join(missing_images))

    records_df = raw_df.loc[:, ["name_id", "score", "farm", "adjustment"]].copy()
    records_df["image_path"] = records_df["name_id"].map(image_by_stem)
    records_df["score"] = records_df["score"].astype(float)
    records_df["farm"] = records_df["farm"].astype(int)
    records_df["adjustment"] = records_df["adjustment"].astype(str)
    records_df = records_df.sort_values("name_id", kind="mergesort").reset_index(drop=True)

    train_df, val_df, test_df = _stratified_70_15_15(records_df, "score", seed)

    return {
        "train": _format_fbsi_split(train_df, "train"),
        "val": _format_fbsi_split(val_df, "val"),
        "test": _format_fbsi_split(test_df, "test"),
    }


def generate_cvb_splits(
    cvb_dir: Path | str,
    seed: int = DEFAULT_SEED,
) -> dict[str, pd.DataFrame]:
    """Gera divisão 70/15/15 estrita por ``clip_id`` e estratificada por ``beh_code``."""
    set_seed(seed)

    cvb_path = Path(cvb_dir)
    annotations_dir = cvb_path / "annotations"
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"Diretório annotations/ não encontrado em: {cvb_path}")

    clip_ids = sorted(entry.name for entry in annotations_dir.iterdir() if entry.is_dir())
    if not clip_ids:
        raise ValueError(f"Nenhum diretório de clipe encontrado em: {annotations_dir}")

    records = [_extract_cvb_clip_record(annotations_dir, clip_id) for clip_id in clip_ids]
    records_df = (
        pd.DataFrame(records).sort_values("clip_id", kind="mergesort").reset_index(drop=True)
    )

    train_df, val_df, test_df = _stratified_70_15_15(records_df, "beh_code", seed)

    return {
        "train": _format_cvb_split(train_df, "train"),
        "val": _format_cvb_split(val_df, "val"),
        "test": _format_cvb_split(test_df, "test"),
    }
