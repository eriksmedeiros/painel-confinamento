"""Geração determinística de splits sem vazamento para os datasets do projeto (RNF01/RNF02)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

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
TARGET_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
DEFAULT_SEED = 42
DEFAULT_SPLITS_DIR = Path(__file__).resolve().parent / "splits"

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_FBSI_REQUIRED_CSV_COLUMNS = {"name_id", "score", "farm", "adjustment"}
_FBSI_DTYPES: dict[str, Any] = {
    "name_id": str,
    "image_path": str,
    "score": float,
    "farm": int,
    "adjustment": str,
    "split": str,
}
_CVB_DTYPES: dict[str, Any] = {
    "clip_id": str,
    "beh_code": str,
    "dominant_behavior": str,
    "num_frames": int,
    "recording_prefix": str,
    "split": str,
}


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


def _validate_split_keys(splits: dict[str, pd.DataFrame], dataset_name: str) -> None:
    expected = set(VALID_SPLITS)
    actual = set(splits.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"Chaves de split inválidas para {dataset_name}: "
            f"esperado {sorted(expected)}, faltando={missing}, extras={extra}"
        )


def _write_dataset_splits(
    splits: dict[str, pd.DataFrame],
    *,
    dataset_name: str,
    stratify_by: str,
    formatter: Callable[[pd.DataFrame, str], pd.DataFrame],
    out_dir: Path,
) -> dict[str, Any]:
    splits_meta: dict[str, dict[str, Any]] = {}
    total = 0
    for split_name in VALID_SPLITS:
        formatted_df = formatter(splits[split_name], split_name)
        csv_name = f"{dataset_name}_{split_name}.csv"
        csv_path = out_dir / csv_name
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            formatted_df.to_csv(fh, index=False, lineterminator="\n")

        sha256_hex = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        counts = formatted_df[stratify_by].value_counts()
        class_counts = {str(cls_key): int(cnt) for cls_key, cnt in counts.items()}
        count = int(len(formatted_df))
        total += count
        splits_meta[split_name] = {
            "file": csv_name,
            "count": count,
            "sha256": sha256_hex,
            "class_counts": class_counts,
        }

    return {
        "total": total,
        "stratify_by": stratify_by,
        "splits": splits_meta,
    }


def save_splits(
    fbsi_splits: dict[str, pd.DataFrame],
    cvb_splits: dict[str, pd.DataFrame],
    output_dir: Path | str = DEFAULT_SPLITS_DIR,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Persiste os 6 CSVs determinísticos (LF, UTF-8) e ``splits_metadata.json``."""
    _validate_split_keys(fbsi_splits, "fbsi")
    _validate_split_keys(cvb_splits, "cvb")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata: dict[str, Any] = {
        "seed": int(seed),
        "target_ratios": dict(TARGET_RATIOS),
        "datasets": {
            "fbsi": _write_dataset_splits(
                fbsi_splits,
                dataset_name="fbsi",
                stratify_by="score",
                formatter=_format_fbsi_split,
                out_dir=out_dir,
            ),
            "cvb": _write_dataset_splits(
                cvb_splits,
                dataset_name="cvb",
                stratify_by="beh_code",
                formatter=_format_cvb_split,
                out_dir=out_dir,
            ),
        },
    }

    meta_path = out_dir / "splits_metadata.json"
    payload = json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with meta_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(payload)

    return metadata


def _validate_split_frames(
    splits: dict[str, pd.DataFrame],
    dataset_name: str,
    required_columns: tuple[str, ...],
) -> list[str]:
    _validate_split_keys(splits, dataset_name)
    errors: list[str] = []
    can_check_columns = True

    for split_name in VALID_SPLITS:
        df = splits[split_name]
        if not isinstance(df, pd.DataFrame):
            errors.append(f"Split '{split_name}' de {dataset_name} não é um DataFrame.")
            can_check_columns = False
            continue

        if df.empty:
            errors.append(f"Split '{split_name}' de {dataset_name} está vazio.")

        missing_cols = sorted(set(required_columns) - set(df.columns))
        if missing_cols:
            errors.append(
                f"Split '{split_name}' de {dataset_name} sem colunas obrigatórias: "
                + ", ".join(missing_cols)
            )
            can_check_columns = False
            continue

        if not df.empty:
            observed_splits = sorted(set(df["split"].astype(str).tolist()))
            if observed_splits != [split_name]:
                errors.append(
                    f"Coluna 'split' inválida em {dataset_name}/{split_name}: "
                    f"encontrado {observed_splits}, esperado ['{split_name}']."
                )

    if not can_check_columns:
        raise ValueError(
            f"Falha estrutural na validação dos splits {dataset_name}:\n- " + "\n- ".join(errors)
        )

    return errors


def _check_within_split_duplicates(
    splits: dict[str, pd.DataFrame],
    dataset_name: str,
    column: str,
) -> list[str]:
    errors: list[str] = []
    for split_name in VALID_SPLITS:
        counts = Counter(splits[split_name][column].astype(str).tolist())
        duplicates = sorted(val for val, cnt in counts.items() if cnt > 1)
        if duplicates:
            errors.append(
                f"Duplicatas internas em {dataset_name}/{split_name} na coluna '{column}': "
                + ", ".join(duplicates)
            )
    return errors


def _check_cross_split_overlap(
    splits: dict[str, pd.DataFrame],
    dataset_name: str,
    column: str,
) -> list[str]:
    errors: list[str] = []
    split_pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for left, right in split_pairs:
        left_vals = set(splits[left][column].astype(str).tolist())
        right_vals = set(splits[right][column].astype(str).tolist())
        overlap = sorted(left_vals & right_vals)
        if overlap:
            errors.append(
                f"Vazamento entre {left} e {right} em {dataset_name} na coluna '{column}': "
                + ", ".join(overlap)
            )
    return errors


def _check_posix_relative_paths(
    splits: dict[str, pd.DataFrame],
    column: str = "image_path",
) -> list[str]:
    errors: list[str] = []
    for split_name in VALID_SPLITS:
        invalid = sorted(
            {
                path
                for path in splits[split_name][column].astype(str).tolist()
                if not path or "\\" in path or path.startswith("/") or _DRIVE_PREFIX_RE.match(path)
            }
        )
        if invalid:
            errors.append(
                f"Caminhos não-POSIX ou não-relativos em fbsi/{split_name} ('{column}'): "
                + ", ".join(invalid)
            )
    return errors


def _check_coverage_and_ratios(
    splits: dict[str, pd.DataFrame],
    dataset_name: str,
    expected_total: int | None,
    ratio_tolerance: float,
) -> list[str]:
    errors: list[str] = []
    total = sum(len(splits[split_name]) for split_name in VALID_SPLITS)
    if expected_total is not None and total != expected_total:
        errors.append(
            f"Cobertura total divergente para {dataset_name}: obtido {total}, "
            f"esperado {expected_total}."
        )
    if total > 0:
        for split_name in VALID_SPLITS:
            share = len(splits[split_name]) / total
            target = TARGET_RATIOS[split_name]
            if abs(share - target) > ratio_tolerance:
                errors.append(
                    f"Proporção fora da tolerância em {dataset_name}/{split_name}: "
                    f"obtido {share:.4f}, esperado {target:.2f} ± {ratio_tolerance:.4f}."
                )
    return errors


def _check_strata_presence(
    splits: dict[str, pd.DataFrame],
    dataset_name: str,
    column: str,
    expected_values: Iterable[Any] | None,
    normalizer: Callable[[Any], Any],
) -> list[str]:
    if expected_values is not None:
        target_strata = {normalizer(val) for val in expected_values}
    else:
        target_strata = set()
        for split_name in VALID_SPLITS:
            target_strata.update(normalizer(val) for val in splits[split_name][column].tolist())

    errors: list[str] = []
    for split_name in VALID_SPLITS:
        present = {normalizer(val) for val in splits[split_name][column].tolist()}
        missing = sorted(target_strata - present)
        if missing:
            errors.append(
                f"Estratos ausentes em {dataset_name}/{split_name} ('{column}'): "
                + ", ".join(str(val) for val in missing)
            )
    return errors


def validate_fbsi_splits(
    splits: dict[str, pd.DataFrame],
    expected_total: int | None = None,
    expected_scores: Iterable[float] | None = FBSI_EXPECTED_SCORES,
    ratio_tolerance: float = 0.02,
) -> None:
    """Valida integridade, proporções, estratos e ausência de vazamento nos splits FBSI."""
    errors = _validate_split_frames(splits, "fbsi", FBSI_COLUMNS)
    errors.extend(_check_within_split_duplicates(splits, "fbsi", "name_id"))
    errors.extend(_check_within_split_duplicates(splits, "fbsi", "image_path"))
    errors.extend(_check_cross_split_overlap(splits, "fbsi", "name_id"))
    errors.extend(_check_cross_split_overlap(splits, "fbsi", "image_path"))
    errors.extend(_check_posix_relative_paths(splits, "image_path"))
    errors.extend(_check_coverage_and_ratios(splits, "fbsi", expected_total, ratio_tolerance))
    errors.extend(_check_strata_presence(splits, "fbsi", "score", expected_scores, float))

    if errors:
        raise ValueError("Falha na validação dos splits fbsi:\n- " + "\n- ".join(errors))


def validate_cvb_splits(
    splits: dict[str, pd.DataFrame],
    expected_total: int | None = None,
    expected_beh_codes: Iterable[str] | None = None,
    ratio_tolerance: float = 0.02,
) -> None:
    """Valida integridade, proporções, estratos e ausência de vazamento nos splits CVB."""
    errors = _validate_split_frames(splits, "cvb", CVB_COLUMNS)
    errors.extend(_check_within_split_duplicates(splits, "cvb", "clip_id"))
    errors.extend(_check_cross_split_overlap(splits, "cvb", "clip_id"))
    errors.extend(_check_coverage_and_ratios(splits, "cvb", expected_total, ratio_tolerance))
    errors.extend(_check_strata_presence(splits, "cvb", "beh_code", expected_beh_codes, str))

    if errors:
        raise ValueError("Falha na validação dos splits cvb:\n- " + "\n- ".join(errors))


def _load_split_csv(
    dataset_name: str,
    split: str,
    splits_dir: Path | str,
    columns: tuple[str, ...],
    dtypes: dict[str, Any],
) -> pd.DataFrame:
    if not isinstance(split, str) or split not in VALID_SPLITS:
        raise ValueError(f"Nome de split inválido: {split!r}. Valores aceitos: {VALID_SPLITS}.")

    csv_path = Path(splits_dir) / f"{dataset_name}_{split}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Arquivo de split não encontrado: {csv_path}")

    df = pd.read_csv(
        csv_path,
        usecols=list(columns),
        dtype=dtypes,
        keep_default_na=False,
    )
    df = df.loc[:, list(columns)]
    for col, col_dtype in dtypes.items():
        df[col] = df[col].astype(col_dtype)
    return df


def load_fbsi_split(
    split: str,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
) -> pd.DataFrame:
    """Carrega um split salvo (``train``, ``val`` ou ``test``) do dataset FBSI."""
    return _load_split_csv("fbsi", split, splits_dir, FBSI_COLUMNS, _FBSI_DTYPES)


def load_cvb_split(
    split: str,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
) -> pd.DataFrame:
    """Carrega um split salvo (``train``, ``val`` ou ``test``) do dataset CVB."""
    return _load_split_csv("cvb", split, splits_dir, CVB_COLUMNS, _CVB_DTYPES)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gera e persiste splits determinísticos 70/15/15 para FBSI e CVB.",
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
        "--output-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help="Diretório de saída dos splits (padrão: data/splits).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed determinística (padrão: {DEFAULT_SEED}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para geração e persistência dos splits (`python -m data.splits`)."""
    args = _build_arg_parser().parse_args(argv)
    fbsi_splits = generate_fbsi_splits(args.fbsi_dir, seed=args.seed)
    cvb_splits = generate_cvb_splits(args.cvb_dir, seed=args.seed)
    validate_fbsi_splits(fbsi_splits)
    validate_cvb_splits(cvb_splits)
    save_splits(fbsi_splits, cvb_splits, output_dir=args.output_dir, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
