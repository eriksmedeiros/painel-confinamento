"""Geração determinística de splits sem vazamento para os datasets do projeto (RNF01/RNF02)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from train.seed import set_seed

VALID_SPLITS = ("train", "val", "test")
FBSI_COLUMNS = ("name_id", "image_path", "score", "farm", "adjustment", "split")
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

    train_df, temp_df = train_test_split(
        records_df,
        test_size=0.30,
        stratify=records_df["score"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["score"],
        random_state=seed,
    )

    return {
        "train": _format_fbsi_split(train_df, "train"),
        "val": _format_fbsi_split(val_df, "val"),
        "test": _format_fbsi_split(test_df, "test"),
    }
