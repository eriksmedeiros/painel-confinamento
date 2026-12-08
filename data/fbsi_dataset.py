"""Pipeline de dados do dataset FBSI e codificação ordinal da escala SDSU (Módulo A)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from data.splits import DEFAULT_SPLITS_DIR, load_fbsi_split

SDSU_SCORES: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
NUM_SDSU_CLASSES = 6
NUM_ORDINAL_THRESHOLDS = 5
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

_SCORE_TO_INDEX: dict[float, int] = {score: idx for idx, score in enumerate(SDSU_SCORES)}


def score_to_index(score: float) -> int:
    """Converte um escore da escala SDSU para o índice ordinal canônico ``0..5``."""
    if isinstance(score, bool) or not isinstance(score, Real):
        raise ValueError(f"Escore SDSU inválido: {score!r}. Valores aceitos: {SDSU_SCORES}.")

    value = float(score)
    if math.isnan(value) or value not in _SCORE_TO_INDEX:
        raise ValueError(f"Escore SDSU inválido: {score!r}. Valores aceitos: {SDSU_SCORES}.")

    return _SCORE_TO_INDEX[value]


def index_to_score(index: int) -> float:
    """Converte um índice ordinal canônico ``0..5`` para o escore SDSU correspondente."""
    if isinstance(index, bool) or not isinstance(index, Integral):
        raise ValueError(
            f"Índice ordinal SDSU inválido: {index!r}. Índices aceitos: 0..{NUM_SDSU_CLASSES - 1}."
        )

    idx = int(index)
    if idx < 0 or idx >= NUM_SDSU_CLASSES:
        raise ValueError(
            f"Índice ordinal SDSU inválido: {index!r}. Índices aceitos: 0..{NUM_SDSU_CLASSES - 1}."
        )

    return SDSU_SCORES[idx]


def index_to_ordinal_targets(targets: torch.Tensor | int) -> torch.Tensor:
    """Codifica índices ``0..5`` em alvos binários cumulativos ``t_k = I(y > k)`` (``float32``)."""
    if isinstance(targets, torch.Tensor):
        if targets.dtype == torch.bool or targets.is_floating_point() or targets.is_complex():
            raise ValueError(
                f"Tensor de alvos deve ter dtype inteiro; recebido dtype={targets.dtype}."
            )
        if targets.ndim not in (0, 1):
            raise ValueError(
                "Tensor de alvos deve ser escalar (0D) ou 1D; "
                f"recebido shape={tuple(targets.shape)}."
            )
        if targets.numel() > 0 and (
            bool((targets < 0).any()) or bool((targets >= NUM_SDSU_CLASSES).any())
        ):
            raise ValueError(
                f"Índices ordinais fora do intervalo aceito 0..{NUM_SDSU_CLASSES - 1}."
            )

        thresholds = torch.arange(NUM_ORDINAL_THRESHOLDS, device=targets.device)
        if targets.ndim == 0:
            return (targets > thresholds).to(torch.float32)
        return (targets.unsqueeze(1) > thresholds.unsqueeze(0)).to(torch.float32)

    if isinstance(targets, bool) or not isinstance(targets, Integral):
        raise ValueError(
            f"Índice ordinal SDSU inválido: {targets!r}. "
            f"Índices aceitos: 0..{NUM_SDSU_CLASSES - 1}."
        )

    idx = int(targets)
    if idx < 0 or idx >= NUM_SDSU_CLASSES:
        raise ValueError(
            f"Índice ordinal SDSU inválido: {targets!r}. "
            f"Índices aceitos: 0..{NUM_SDSU_CLASSES - 1}."
        )

    thresholds = torch.arange(NUM_ORDINAL_THRESHOLDS)
    return (idx > thresholds).to(torch.float32)


def build_fbsi_transforms(
    image_size: int = 224,
    is_train: bool = False,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Constrói pipeline de pré-processamento e *augmentation* de campo para imagens FBSI."""
    if isinstance(image_size, bool) or not isinstance(image_size, Integral) or int(image_size) <= 0:
        raise ValueError(f"image_size deve ser inteiro positivo; recebido {image_size!r}.")

    size = int(image_size)
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(size, scale=(0.80, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.03),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class FBSIDataset(Dataset):
    """Dataset PyTorch para o FBSI consumindo exclusivamente os splits salvos (ADR-0003/RNF02)."""

    def __init__(
        self,
        fbsi_dir: Path | str,
        split: str,
        splits_dir: Path | str = DEFAULT_SPLITS_DIR,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        allow_test: bool = False,
        image_size: int = 224,
    ) -> None:
        if split == "test" and not allow_test:
            raise ValueError(
                "Acesso ao split 'test' bloqueado por padrão (RNF02). "
                "Informe allow_test=True apenas na avaliação final."
            )

        self.fbsi_dir = Path(fbsi_dir)
        self.split = split
        self.df = load_fbsi_split(split, splits_dir=splits_dir)
        self.targets: list[int] = [score_to_index(score) for score in self.df["score"].tolist()]
        self.transform = (
            transform
            if transform is not None
            else build_fbsi_transforms(image_size=image_size, is_train=(split == "train"))
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        image_path = self.fbsi_dir / Path(str(row["image_path"]))
        if not image_path.is_file():
            raise FileNotFoundError(f"Imagem FBSI não encontrada: {image_path}")

        with Image.open(image_path) as img:
            rgb_image = img.convert("RGB")

        tensor = self.transform(rgb_image)
        return {
            "image": tensor,
            "target": int(self.targets[idx]),
            "score": float(row["score"]),
            "name_id": str(row["name_id"]),
            "farm": int(row["farm"]),
        }


def compute_class_weights(
    targets: Sequence[int] | torch.Tensor,
    num_classes: int = NUM_SDSU_CLASSES,
) -> torch.Tensor:
    """Calcula pesos balanceados por classe normalizados para média 1,0 sobre as amostras."""
    if (
        isinstance(num_classes, bool)
        or not isinstance(num_classes, Integral)
        or int(num_classes) <= 0
    ):
        raise ValueError(f"num_classes deve ser inteiro positivo; recebido {num_classes!r}.")

    n_classes = int(num_classes)

    if isinstance(targets, torch.Tensor):
        if targets.dtype == torch.bool or targets.is_floating_point() or targets.is_complex():
            raise ValueError(
                f"Tensor de alvos deve ter dtype inteiro; recebido dtype={targets.dtype}."
            )
        if targets.ndim != 1:
            raise ValueError(f"Tensor de alvos deve ser 1D; recebido shape={tuple(targets.shape)}.")
        target_tensor = targets.to(dtype=torch.long)
    else:
        validated: list[int] = []
        for item in targets:
            if isinstance(item, bool) or not isinstance(item, Integral):
                raise ValueError(f"Índice de classe inválido em targets: {item!r}.")
            validated.append(int(item))
        target_tensor = torch.tensor(validated, dtype=torch.long)

    if target_tensor.numel() == 0:
        raise ValueError("targets não pode ser vazio ao calcular pesos de classe.")

    if bool((target_tensor < 0).any()) or bool((target_tensor >= n_classes).any()):
        raise ValueError(f"Índices de classe fora do intervalo aceito 0..{n_classes - 1}.")

    counts = torch.bincount(target_tensor, minlength=n_classes)
    present_mask = counts > 0
    k_present = int(present_mask.sum().item())
    n_total = target_tensor.numel()

    weights = torch.zeros(n_classes, dtype=torch.float32)
    weights[present_mask] = n_total / (k_present * counts[present_mask].to(torch.float32))
    return weights
