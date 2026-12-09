"""Dataset temporal, janelamento por trajetória e taxonomia do CVB (Módulo B).

Consome os artefatos congelados produzidos por ``train/extract_cvb_features.py``
(``<split>_features.npy``, ``<split>_tracks.parquet`` e ``extraction_manifest.json``),
valida a aderência estrita aos splits congelados em ``data/splits/`` (RNF02/ADR-0002),
computa cinemática intra-trajetória com padronização ajustada exclusivamente no
split ``train`` (ADR-0011/ADR-0012) e gera janelas temporais determinísticas para
treino e avaliação de classificadores sequenciais em PyTorch.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from data.splits import DEFAULT_SPLITS_DIR, VALID_SPLITS, load_cvb_split

CANONICAL_BEHAVIORS: tuple[str, ...] = (
    "drinking",
    "grazing",
    "grooming",
    "other",
    "resting-lying",
    "resting-standing",
    "ruminating-lying",
    "ruminating-standing",
    "running",
    "walking",
)
NUM_BEHAVIOR_CLASSES: int = len(CANONICAL_BEHAVIORS)
IGNORED_BEHAVIORS: frozenset[str] = frozenset({"hidden", "none"})
KINEMATICS_COLUMNS: tuple[str, ...] = (
    "cx",
    "cy",
    "w",
    "h",
    "conf",
    "dcx",
    "dcy",
    "dw",
    "dh",
)

DEFAULT_WINDOW_SIZE: int = 25
DEFAULT_WINDOW_STRIDE: int = 10
DEFAULT_MIN_VALID_FRAMES: int = 5
DEFAULT_FPS: float = 5.0
DEFAULT_FRAME_STEP: int = 6

MANIFEST_FILENAME: str = "extraction_manifest.json"
EXPECTED_SCHEMA_VERSION: str = "1.0"
VALID_CLASS_WEIGHT_MODES: tuple[str, ...] = ("sqrt_inv", "balanced", "none")

_BEHAVIOR_TO_INDEX: dict[str, int] = {
    behavior: idx for idx, behavior in enumerate(CANONICAL_BEHAVIORS)
}
_REQUIRED_TRACK_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "frame_idx",
    "track_id",
    "cx",
    "cy",
    "w",
    "h",
    "conf",
    "feature_row_idx",
    "gt_behavior",
)
_FINITUDE_CHUNK_ROWS: int = 16384


def behavior_to_index(behavior: str) -> int:
    """Mapeia um comportamento canônico (ADR-0012) para seu índice inteiro ``0..9``."""
    if not isinstance(behavior, str) or behavior not in _BEHAVIOR_TO_INDEX:
        raise ValueError(
            f"Comportamento inválido ou ignorado: {behavior!r}. "
            f"Classes canônicas aceitas: {CANONICAL_BEHAVIORS}."
        )
    return _BEHAVIOR_TO_INDEX[behavior]


def index_to_behavior(index: int) -> str:
    """Mapeia um índice inteiro ``0..9`` para o nome do comportamento canônico."""
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise ValueError(
            f"Índice de comportamento deve ser inteiro (não booleano); recebido {index!r}."
        )
    idx = int(index)
    if idx < 0 or idx >= NUM_BEHAVIOR_CLASSES:
        raise ValueError(
            f"Índice de comportamento fora do intervalo [0, {NUM_BEHAVIOR_CLASSES - 1}]: {idx}."
        )
    return CANONICAL_BEHAVIORS[idx]


@dataclass(frozen=True)
class SplitFeatureArtifacts:
    """Artefatos validados de features congeladas de um split do CVB."""

    split: str
    features: np.ndarray
    tracks: pd.DataFrame
    manifest: dict[str, Any]
    feature_dim: int
    extraction_mode: str


@dataclass(frozen=True)
class KinematicsStats:
    """Estatísticas de padronização Z-score (média e desvio-padrão) da cinemática 9-d."""

    mean: tuple[float, ...]
    std: tuple[float, ...]
    columns: tuple[str, ...] = KINEMATICS_COLUMNS

    def __post_init__(self) -> None:
        expected = len(KINEMATICS_COLUMNS)
        if len(self.mean) != expected or len(self.std) != expected:
            raise ValueError(
                f"KinematicsStats requer exatamente {expected} valores em mean e std; "
                f"recebido len(mean)={len(self.mean)}, len(std)={len(self.std)}."
            )
        if tuple(self.columns) != KINEMATICS_COLUMNS:
            raise ValueError(
                f"Colunas de cinemática inválidas: {self.columns!r}. "
                f"Esperado: {KINEMATICS_COLUMNS}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serializa as estatísticas para persistência em checkpoint/manifesto."""
        return {
            "columns": list(self.columns),
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> KinematicsStats:
        """Reconstrói ``KinematicsStats`` a partir de dicionário serializado."""
        columns = tuple(payload.get("columns", KINEMATICS_COLUMNS))
        mean = tuple(float(v) for v in payload["mean"])
        std = tuple(float(v) for v in payload["std"])
        return cls(mean=mean, std=std, columns=columns)


@dataclass(frozen=True)
class TemporalWindow:
    """Janela temporal determinística sobre uma única trajetória ``(clip_id, track_id)``."""

    clip_id: str
    track_id: int
    window_idx: int
    start_frame_idx: int
    end_frame_idx: int
    valid_frames: int
    feature_row_indices: np.ndarray
    kinematics: np.ndarray
    true_behavior: str | None
    target_idx: int
    num_labeled_frames: int


def _validate_features_finitude(features: np.ndarray) -> None:
    """Verifica finitude de ``features`` em blocos para preservar leitura via memmap."""
    n_rows = int(features.shape[0])
    for start in range(0, n_rows, _FINITUDE_CHUNK_ROWS):
        chunk = features[start : start + _FINITUDE_CHUNK_ROWS]
        if not np.isfinite(chunk).all():
            raise ValueError(
                "Features contêm valores não finitos (NaN ou Inf) "
                f"no bloco de linhas [{start}, {min(start + _FINITUDE_CHUNK_ROWS, n_rows)})."
            )


def load_split_feature_artifacts(
    features_dir: Path | str,
    split: str,
    *,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
) -> SplitFeatureArtifacts:
    """Carrega e valida ``<split>_features.npy``, ``<split>_tracks.parquet`` e manifesto.

    Mantém ``features`` mapeado em memória (``mmap_mode="r"``) e valida estritamente
    a pertinência de cada ``clip_id`` ao CSV congelado do split via ``load_cvb_split``.
    """
    if not isinstance(split, str) or split not in VALID_SPLITS:
        raise ValueError(f"Split inválido: {split!r}. Valores aceitos: {VALID_SPLITS}.")

    base_dir = Path(features_dir)
    manifest_path = base_dir / MANIFEST_FILENAME
    features_path = base_dir / f"{split}_features.npy"
    tracks_path = base_dir / f"{split}_tracks.parquet"

    for required_path in (manifest_path, features_path, tracks_path):
        if not required_path.is_file():
            raise FileNotFoundError(f"Artefato obrigatório ausente: {required_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Manifesto JSON inválido em {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError(f"Manifesto deve ser um objeto JSON: {manifest_path}")

    schema_version = manifest.get("schema_version")
    if schema_version != EXPECTED_SCHEMA_VERSION:
        raise ValueError(
            f"schema_version inválido no manifesto: obtido {schema_version!r}, "
            f"esperado {EXPECTED_SCHEMA_VERSION!r}."
        )

    features = np.load(features_path, mmap_mode="r")
    if features.ndim != 2:
        raise ValueError(
            f"Array de features de '{split}' deve ser 2D; obtido shape={features.shape}."
        )

    tracks = pd.read_parquet(tracks_path)
    missing_cols = sorted(set(_REQUIRED_TRACK_COLUMNS) - set(tracks.columns))
    if missing_cols:
        raise ValueError(
            f"Colunas obrigatórias ausentes em {tracks_path.name}: {', '.join(missing_cols)}"
        )

    if int(features.shape[0]) != len(tracks):
        raise ValueError(
            f"Divergência de paridade em '{split}': features possui {features.shape[0]} linhas, "
            f"mas tracks possui {len(tracks)} linhas."
        )

    if len(tracks) > 0:
        row_idx_series = tracks["feature_row_idx"]
        if row_idx_series.isna().any():
            raise ValueError(f"feature_row_idx contém valores nulos em '{split}'.")
        row_idx_vals = row_idx_series.to_numpy(dtype=np.int64)
        if int(row_idx_vals.min()) < 0 or int(row_idx_vals.max()) >= int(features.shape[0]):
            raise ValueError(
                f"feature_row_idx fora do intervalo [0, {features.shape[0] - 1}] em '{split}'."
            )

    _validate_features_finitude(features)

    frozen_split_df = load_cvb_split(split, splits_dir=splits_dir)
    allowed_clips = set(frozen_split_df["clip_id"].astype(str).tolist())
    observed_clips = set(tracks["clip_id"].astype(str).tolist())
    unauthorized_clips = sorted(observed_clips - allowed_clips)
    if unauthorized_clips:
        raise ValueError(
            f"Vazamento detectado no split '{split}': clip_id ausente(s) do CSV congelado: "
            + ", ".join(unauthorized_clips[:10])
        )

    extraction_mode = manifest.get("extraction_mode")
    if not extraction_mode:
        if "extraction_mode" in tracks.columns and len(tracks) > 0:
            extraction_mode = str(tracks["extraction_mode"].iloc[0])
        else:
            extraction_mode = "unknown"

    return SplitFeatureArtifacts(
        split=split,
        features=features,
        tracks=tracks,
        manifest=manifest,
        feature_dim=int(features.shape[1]),
        extraction_mode=str(extraction_mode),
    )


def _compute_trajectory_kinematics(
    traj_df: pd.DataFrame,
    *,
    frame_step: float = DEFAULT_FRAME_STEP,
) -> np.ndarray:
    """Computa cinemática bruta 9-d ``(cx, cy, w, h, conf, dcx, dcy, dw, dh)`` de uma trajetória.

    Assume que ``traj_df`` já está ordenado por ``frame_idx`` crescente.
    """
    n_frames = len(traj_df)
    cx = traj_df["cx"].to_numpy(dtype=np.float64)
    cy = traj_df["cy"].to_numpy(dtype=np.float64)
    w = traj_df["w"].to_numpy(dtype=np.float64)
    h = traj_df["h"].to_numpy(dtype=np.float64)
    conf = traj_df["conf"].to_numpy(dtype=np.float64)

    deltas = np.zeros((n_frames, 4), dtype=np.float64)
    if n_frames > 1:
        frame_idx = traj_df["frame_idx"].to_numpy(dtype=np.float64)
        frame_diffs = frame_idx[1:] - frame_idx[:-1]
        step_scale = np.maximum(1.0, frame_diffs / float(frame_step))
        base_geom = np.column_stack((cx, cy, w, h))
        deltas[1:] = (base_geom[1:] - base_geom[:-1]) / step_scale[:, None]

    kinematics = np.column_stack((cx, cy, w, h, conf, deltas))
    return kinematics.astype(np.float32)


def _iter_sorted_trajectories(
    tracks: pd.DataFrame,
) -> list[tuple[str, int, pd.DataFrame]]:
    """Agrupa ``tracks`` por ``(clip_id, track_id)`` em ordem determinística e ordena por tempo."""
    if tracks.empty:
        return []

    working = tracks.copy()
    working["_clip_id_key"] = working["clip_id"].astype(str)
    working["_track_id_key"] = working["track_id"].astype(np.int64)

    sort_cols = (
        ["frame_idx", "feature_row_idx"] if "feature_row_idx" in working.columns else ["frame_idx"]
    )
    trajectories: list[tuple[str, int, pd.DataFrame]] = []
    for (clip_id_key, track_id_key), group_df in working.groupby(
        ["_clip_id_key", "_track_id_key"],
        sort=True,
    ):
        ordered = group_df.sort_values(sort_cols, kind="mergesort")
        trajectories.append((str(clip_id_key), int(track_id_key), ordered))
    return trajectories


def fit_kinematics_stats(
    tracks: pd.DataFrame,
    *,
    frame_step: float = DEFAULT_FRAME_STEP,
    eps: float = 1e-6,
) -> KinematicsStats:
    """Ajusta média e desvio-padrão da cinemática 9-d exclusivamente sobre o split ``train``."""
    if frame_step <= 0:
        raise ValueError(f"frame_step deve ser positivo; recebido {frame_step}.")
    if eps <= 0:
        raise ValueError(f"eps deve ser positivo; recebido {eps}.")
    if tracks.empty:
        raise ValueError("Não é possível ajustar KinematicsStats em DataFrame vazio.")

    required = {"clip_id", "track_id", "frame_idx", "cx", "cy", "w", "h", "conf"}
    missing = sorted(required - set(tracks.columns))
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes para cinemática: {', '.join(missing)}")

    blocks = [
        _compute_trajectory_kinematics(traj_df, frame_step=frame_step).astype(np.float64)
        for _, _, traj_df in _iter_sorted_trajectories(tracks)
    ]
    all_kin = np.concatenate(blocks, axis=0)
    mean = all_kin.mean(axis=0)
    raw_std = all_kin.std(axis=0)
    safe_std = np.where(raw_std < eps, 1.0, raw_std)

    return KinematicsStats(
        mean=tuple(float(v) for v in mean),
        std=tuple(float(v) for v in safe_std),
        columns=KINEMATICS_COLUMNS,
    )


def transform_kinematics(
    raw_kinematics: np.ndarray,
    stats: KinematicsStats,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """Aplica padronização Z-score ``(x - mean) / max(std, eps)`` retornando ``float32`` finito."""
    arr = np.asarray(raw_kinematics, dtype=np.float32)
    expected_dim = len(KINEMATICS_COLUMNS)
    if arr.ndim < 1 or arr.shape[-1] != expected_dim:
        raise ValueError(
            f"Última dimensão de raw_kinematics deve ser {expected_dim}; obtido shape={arr.shape}."
        )
    mean = np.asarray(stats.mean, dtype=np.float32)
    std = np.maximum(np.asarray(stats.std, dtype=np.float32), np.float32(eps))
    return ((arr - mean) / std).astype(np.float32, copy=False)


def _resolve_window_target(
    window_behaviors: Sequence[Any],
    *,
    valid_frames: int,
    min_labeled_frames: int,
) -> tuple[str | None, int, int]:
    """Calcula voto majoritário determinístico apenas sobre rótulos canônicos da janela.

    Desempate:
    1. Maior contagem entre rótulos canônicos;
    2. Frame rotulado mais próximo do centro da janela ``(valid_frames - 1) / 2.0``;
    3. Ordem lexicográfica crescente do nome do comportamento.
    """
    valid_labeled: list[tuple[int, str]] = []
    for pos, raw_beh in enumerate(window_behaviors):
        if raw_beh is None or pd.isna(raw_beh):
            continue
        beh = str(raw_beh)
        if beh in _BEHAVIOR_TO_INDEX:
            valid_labeled.append((pos, beh))

    num_labeled = len(valid_labeled)
    if num_labeled < min_labeled_frames:
        return None, -1, num_labeled

    counts = Counter(beh for _, beh in valid_labeled)
    max_count = max(counts.values())
    tied_behaviors = [beh for beh, cnt in counts.items() if cnt == max_count]

    if len(tied_behaviors) == 1:
        winner = tied_behaviors[0]
    else:
        center = (valid_frames - 1) / 2.0
        best_key: tuple[float, str] | None = None
        winner = tied_behaviors[0]
        for beh in tied_behaviors:
            min_dist = min(abs(pos - center) for pos, b in valid_labeled if b == beh)
            key = (min_dist, beh)
            if best_key is None or key < best_key:
                best_key = key
                winner = beh

    return winner, _BEHAVIOR_TO_INDEX[winner], num_labeled


def build_temporal_windows(
    tracks: pd.DataFrame,
    *,
    window_size: int = DEFAULT_WINDOW_SIZE,
    window_stride: int = DEFAULT_WINDOW_STRIDE,
    min_valid_frames: int = DEFAULT_MIN_VALID_FRAMES,
    min_labeled_frames: int = 1,
    supervised_only: bool = True,
    frame_step: float = DEFAULT_FRAME_STEP,
) -> list[TemporalWindow]:
    """Constrói janelas temporais determinísticas isoladas por ``(clip_id, track_id)``.

    Funciona de forma idêntica para os modos ``bytetrack``, ``native`` e
    ``frame_fallback`` (``track_id = -1``), sem ramificação por modo.
    """
    if window_size < 1:
        raise ValueError(f"window_size deve ser >= 1; recebido {window_size}.")
    if window_stride < 1:
        raise ValueError(f"window_stride deve ser >= 1; recebido {window_stride}.")
    if min_valid_frames < 1 or min_valid_frames > window_size:
        raise ValueError(
            f"min_valid_frames deve estar em [1, {window_size}]; recebido {min_valid_frames}."
        )
    if min_labeled_frames < 1:
        raise ValueError(f"min_labeled_frames deve ser >= 1; recebido {min_labeled_frames}.")
    if frame_step <= 0:
        raise ValueError(f"frame_step deve ser positivo; recebido {frame_step}.")

    if tracks.empty:
        return []

    missing_cols = sorted(set(_REQUIRED_TRACK_COLUMNS) - set(tracks.columns))
    if missing_cols:
        raise ValueError(f"Colunas obrigatórias ausentes em tracks: {', '.join(missing_cols)}")

    windows: list[TemporalWindow] = []
    for clip_id, track_id, traj_df in _iter_sorted_trajectories(tracks):
        traj_len = len(traj_df)
        if traj_len < min_valid_frames:
            continue

        traj_kin = _compute_trajectory_kinematics(traj_df, frame_step=frame_step)
        frame_indices = traj_df["frame_idx"].to_numpy(dtype=np.int64)
        feature_row_indices = traj_df["feature_row_idx"].to_numpy(dtype=np.int64)
        behaviors = traj_df["gt_behavior"].tolist()

        if traj_len < window_size:
            slice_ranges = [(0, traj_len)]
        else:
            slice_ranges = [
                (start, start + window_size)
                for start in range(0, traj_len - window_size + 1, window_stride)
            ]
            last_end = slice_ranges[-1][1]
            if last_end < traj_len and (traj_len - last_end) >= min_valid_frames:
                slice_ranges.append((traj_len - window_size, traj_len))

        emitted_idx = 0
        for start, end in slice_ranges:
            valid_frames = end - start
            true_behavior, target_idx, num_labeled = _resolve_window_target(
                behaviors[start:end],
                valid_frames=valid_frames,
                min_labeled_frames=min_labeled_frames,
            )
            if true_behavior is None and supervised_only:
                continue

            windows.append(
                TemporalWindow(
                    clip_id=clip_id,
                    track_id=track_id,
                    window_idx=emitted_idx,
                    start_frame_idx=int(frame_indices[start]),
                    end_frame_idx=int(frame_indices[end - 1]),
                    valid_frames=valid_frames,
                    feature_row_indices=feature_row_indices[start:end].copy(),
                    kinematics=traj_kin[start:end].copy(),
                    true_behavior=true_behavior,
                    target_idx=target_idx,
                    num_labeled_frames=num_labeled,
                )
            )
            emitted_idx += 1

    return windows


class CVBTemporalWindowDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
):
    """Dataset PyTorch sobre janelas temporais do CVB com leitura preguiçosa de ``.npy``."""

    def __init__(
        self,
        windows: Sequence[TemporalWindow],
        features: np.ndarray,
        *,
        window_size: int = DEFAULT_WINDOW_SIZE,
        use_kinematics: bool = True,
        kinematics_stats: KinematicsStats | None = None,
    ) -> None:
        if features.ndim != 2:
            raise ValueError(f"features deve ser 2D; obtido shape={features.shape}.")
        if window_size < 1:
            raise ValueError(f"window_size deve ser >= 1; recebido {window_size}.")
        if use_kinematics and kinematics_stats is None:
            raise ValueError("kinematics_stats é obrigatório quando use_kinematics=True.")

        self.windows: list[TemporalWindow] = list(windows)
        self.features: np.ndarray = features
        self.window_size: int = int(window_size)
        self.use_kinematics: bool = bool(use_kinematics)
        self.kinematics_stats: KinematicsStats | None = kinematics_stats
        self.feature_dim: int = int(features.shape[1])

    @property
    def input_dim(self) -> int:
        """Dimensão total de entrada por passo temporal (visual + cinemática opcional)."""
        return self.feature_dim + (len(KINEMATICS_COLUMNS) if self.use_kinematics else 0)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(
        self,
        idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        window = self.windows[idx]
        valid_frames = window.valid_frames
        if valid_frames > self.window_size:
            raise ValueError(
                f"Janela possui valid_frames={valid_frames} > window_size={self.window_size}."
            )

        x = np.zeros((self.window_size, self.input_dim), dtype=np.float32)
        visual = np.asarray(self.features[window.feature_row_indices], dtype=np.float32)
        x[:valid_frames, : self.feature_dim] = visual

        if self.use_kinematics:
            assert self.kinematics_stats is not None
            kin = transform_kinematics(window.kinematics, self.kinematics_stats)
            x[:valid_frames, self.feature_dim :] = kin

        valid_mask = torch.zeros(self.window_size, dtype=torch.bool)
        valid_mask[:valid_frames] = True

        target = torch.tensor(window.target_idx, dtype=torch.long)
        meta_idx = torch.tensor(idx, dtype=torch.long)
        return torch.from_numpy(x), valid_mask, target, meta_idx


def compute_behavior_class_weights(
    targets: Sequence[int] | np.ndarray,
    *,
    mode: str = "sqrt_inv",
    num_classes: int = NUM_BEHAVIOR_CLASSES,
) -> torch.Tensor:
    """Computa pesos de classe determinísticos para ``CrossEntropyLoss``."""
    if mode not in VALID_CLASS_WEIGHT_MODES:
        raise ValueError(
            f"Modo de ponderação de classes inválido: {mode!r}. "
            f"Valores aceitos: {VALID_CLASS_WEIGHT_MODES}."
        )
    if num_classes < 1:
        raise ValueError(f"num_classes deve ser >= 1; recebido {num_classes}.")

    if mode == "none":
        return torch.ones(num_classes, dtype=torch.float32)

    target_arr = np.asarray(targets, dtype=np.int64).reshape(-1)
    if target_arr.size == 0:
        raise ValueError(f"Lista de alvos vazia; não é possível calcular pesos no modo {mode!r}.")
    if int(target_arr.min()) < 0 or int(target_arr.max()) >= num_classes:
        raise ValueError(
            f"Alvos fora do intervalo [0, {num_classes - 1}]: "
            f"min={int(target_arr.min())}, max={int(target_arr.max())}."
        )

    counts = np.bincount(target_arr, minlength=num_classes).astype(np.float64)
    present = counts > 0
    n_total = float(target_arr.size)
    k_present = float(present.sum())

    weights = np.zeros(num_classes, dtype=np.float64)
    if mode == "sqrt_inv":
        weights[present] = np.sqrt(n_total / counts[present])
    else:  # "balanced"
        weights[present] = n_total / (k_present * counts[present])

    weights[present] /= weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32)
