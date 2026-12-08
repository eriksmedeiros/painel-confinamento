"""Modelagem CNN (timm), cabeça ordinal CORAL e inferência em CPU para o Módulo A (SDSU)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from data.fbsi_dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_ORDINAL_THRESHOLDS,
    NUM_SDSU_CLASSES,
    SDSU_SCORES,
    build_fbsi_transforms,
    index_to_ordinal_targets,
    index_to_score,
)

VALID_MODES: tuple[str, ...] = ("multiclass", "ordinal")
DEFAULT_BACKBONE: str = "resnet50"
CHECKPOINT_SCHEMA_VERSION: str = "1.0"
_MONOTONIC_EPS: float = 1e-6


def _validate_mode(mode: str) -> None:
    if mode not in VALID_MODES:
        raise ValueError(f"Modo inválido: {mode!r}. Modos suportados: {', '.join(VALID_MODES)}.")


class CoralOrdinalHead(nn.Module):
    """Cabeça CORAL com projeção escalar compartilhada e vieses estritamente decrescentes."""

    def __init__(
        self,
        in_features: int,
        num_classes: int = NUM_SDSU_CLASSES,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if (
            isinstance(num_classes, bool)
            or not isinstance(num_classes, Integral)
            or num_classes < 2
        ):
            raise ValueError(f"num_classes deve ser inteiro >= 2; recebido {num_classes!r}.")

        self.in_features = int(in_features)
        self.num_classes = int(num_classes)
        self.num_thresholds = self.num_classes - 1

        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc = nn.Linear(self.in_features, 1, bias=False)

        init_bias_0 = (self.num_thresholds - 1) / 2.0
        self.bias_0 = nn.Parameter(torch.tensor([init_bias_0], dtype=torch.float32))
        init_raw_delta = math.log(math.expm1(1.0))
        self.raw_deltas = nn.Parameter(
            torch.full((self.num_thresholds - 1,), init_raw_delta, dtype=torch.float32)
        )

    @property
    def biases(self) -> torch.Tensor:
        """Retorna os K-1 vieses ordinais estritamente decrescentes (ADR-0006)."""
        if self.num_thresholds == 1:
            return self.bias_0
        deltas = F.softplus(self.raw_deltas) + _MONOTONIC_EPS
        return torch.cat([self.bias_0, self.bias_0 - torch.cumsum(deltas, dim=0)], dim=0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        z = self.fc(self.dropout(features))
        return z + self.biases


class BunkScoreModel(nn.Module):
    """Classificador de escore de cocho SDSU sobre backbone ``timm`` (multiclasse ou CORAL)."""

    def __init__(
        self,
        backbone: str = DEFAULT_BACKBONE,
        mode: str = "multiclass",
        pretrained: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        _validate_mode(mode)

        self.backbone_name = backbone
        self.mode = mode
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.num_features = int(self.backbone.num_features)

        if mode == "multiclass":
            self.head: nn.Module = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(self.num_features, NUM_SDSU_CLASSES),
            )
        else:
            self.head = CoralOrdinalHead(
                in_features=self.num_features,
                num_classes=NUM_SDSU_CLASSES,
                dropout=dropout,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


def compute_bunk_score_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mode: str,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Calcula a perda multiclasse (CE) ou ordinal CORAL (BCE somada nos 5 limiares)."""
    _validate_mode(mode)

    target_indices = targets.to(device=logits.device, dtype=torch.long)
    sample_weights = (
        class_weights.to(device=logits.device, dtype=logits.dtype)[target_indices]
        if class_weights is not None
        else None
    )

    if mode == "multiclass":
        per_sample = F.cross_entropy(logits, target_indices, reduction="none")
    else:
        ordinal_targets = index_to_ordinal_targets(target_indices).to(
            device=logits.device, dtype=logits.dtype
        )
        per_sample = F.binary_cross_entropy_with_logits(
            logits, ordinal_targets, reduction="none"
        ).sum(dim=-1)

    if sample_weights is not None:
        return (per_sample * sample_weights).mean()
    return per_sample.mean()


def logits_to_probabilities(logits: torch.Tensor, mode: str) -> torch.Tensor:
    """Converte logits (6 multiclasse ou 5 CORAL) em distribuição de 6 probabilidades."""
    _validate_mode(mode)

    if mode == "multiclass":
        return torch.softmax(logits, dim=-1)

    cum_probs = torch.sigmoid(logits)
    p_first = 1.0 - cum_probs[..., :1]
    p_middle = cum_probs[..., :-1] - cum_probs[..., 1:]
    p_last = cum_probs[..., -1:]
    probs = torch.cat([p_first, p_middle, p_last], dim=-1)
    return probs.clamp(min=0.0)


def decode_predictions(
    logits: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decodifica logits em ``(pred_indices, confidences, probs)`` nos dois modos."""
    _validate_mode(mode)

    probs = logits_to_probabilities(logits, mode=mode)
    if mode == "multiclass":
        pred_indices = probs.argmax(dim=-1).to(dtype=torch.long)
    else:
        pred_indices = (torch.sigmoid(logits) > 0.5).sum(dim=-1).to(dtype=torch.long)

    confidences = probs.gather(dim=-1, index=pred_indices.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)
    return pred_indices, confidences, probs


@dataclass(frozen=True)
class BunkScorePrediction:
    """Contrato estruturado de predição de escore SDSU para consumo pelo painel (ADR-0007)."""

    predicted_score: float
    predicted_index: int
    confidence: float
    probabilities: dict[float, float]


def predict_batch(
    model: BunkScoreModel,
    images: torch.Tensor,
    device: str | torch.device | None = None,
) -> list[BunkScorePrediction]:
    """Executa inferência em lote sobre tensor ``(B, 3, H, W)`` ou ``(3, H, W)``."""
    if images.ndim == 3:
        batch = images.unsqueeze(0)
    elif images.ndim == 4:
        batch = images
    else:
        raise ValueError(
            f"Tensor de imagens deve ter 3 ou 4 dimensões; recebido shape={tuple(images.shape)}."
        )

    model_device = next(model.parameters()).device
    target_device = torch.device(device) if device is not None else model_device
    if device is not None and model_device != target_device:
        model.to(target_device)

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            logits = model(batch.to(device=target_device))
            pred_indices, confidences, probs = decode_predictions(logits, mode=model.mode)
    finally:
        model.train(was_training)

    pred_indices_cpu = pred_indices.detach().cpu().tolist()
    confidences_cpu = confidences.detach().cpu().tolist()
    probs_cpu = probs.detach().cpu().tolist()

    results: list[BunkScorePrediction] = []
    for idx, conf, prob_row in zip(pred_indices_cpu, confidences_cpu, probs_cpu, strict=True):
        pred_idx = int(idx)
        results.append(
            BunkScorePrediction(
                predicted_score=index_to_score(pred_idx),
                predicted_index=pred_idx,
                confidence=float(conf),
                probabilities={
                    score: float(prob) for score, prob in zip(SDSU_SCORES, prob_row, strict=True)
                },
            )
        )
    return results


def predict_image(
    model: BunkScoreModel,
    image: Image.Image | Path | str | torch.Tensor,
    *,
    image_size: int = 224,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    device: str | torch.device | None = None,
) -> BunkScorePrediction:
    """Executa inferência em imagem única (caminho, PIL ou tensor pré-processado)."""
    if isinstance(image, torch.Tensor):
        tensor = image
    elif isinstance(image, Path | str):
        img_path = Path(image)
        if not img_path.is_file():
            raise FileNotFoundError(f"Imagem não encontrada: {img_path}")
        with Image.open(img_path) as img:
            rgb_image = img.convert("RGB")
        transform = build_fbsi_transforms(image_size=image_size, is_train=False, mean=mean, std=std)
        tensor = transform(rgb_image)
    elif isinstance(image, Image.Image):
        rgb_image = image.convert("RGB")
        transform = build_fbsi_transforms(image_size=image_size, is_train=False, mean=mean, std=std)
        tensor = transform(rgb_image)
    else:
        raise TypeError(
            "image deve ser PIL.Image.Image, Path, str ou torch.Tensor; "
            f"recebido {type(image).__name__}."
        )

    predictions = predict_batch(model, tensor, device=device)
    if len(predictions) != 1:
        raise ValueError(
            f"predict_image espera uma única imagem; recebido lote de tamanho {len(predictions)}."
        )
    return predictions[0]


def save_bunk_score_checkpoint(
    path: Path | str,
    model: BunkScoreModel,
    *,
    image_size: int,
    seed: int,
    best_epoch: int,
    val_metrics: dict[str, Any],
    normalize_mean: tuple[float, float, float] = IMAGENET_MEAN,
    normalize_std: tuple[float, float, float] = IMAGENET_STD,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Salva checkpoint autodescritivo do Módulo A com metadados obrigatórios (ADR-0007)."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    required_payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "backbone": model.backbone_name,
        "mode": model.mode,
        "image_size": int(image_size),
        "sdsu_scores": list(SDSU_SCORES),
        "normalize_mean": list(normalize_mean),
        "normalize_std": list(normalize_std),
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "val_metrics": dict(val_metrics),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }

    payload: dict[str, Any] = {}
    if extra_metadata is not None:
        payload.update(extra_metadata)
    payload.update(required_payload)

    torch.save(payload, ckpt_path)
    return ckpt_path


def load_bunk_score_checkpoint(
    path: Path | str,
    device: str | torch.device = "cpu",
) -> tuple[BunkScoreModel, dict[str, Any]]:
    """Carrega checkpoint autodescritivo em CPU/GPU sem acesso à rede (``pretrained=False``)."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint não encontrado: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = BunkScoreModel(
        backbone=str(payload["backbone"]),
        mode=str(payload["mode"]),
        pretrained=False,
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()

    metadata = {k: v for k, v in payload.items() if k != "state_dict"}
    return model, metadata


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "DEFAULT_BACKBONE",
    "NUM_ORDINAL_THRESHOLDS",
    "NUM_SDSU_CLASSES",
    "SDSU_SCORES",
    "VALID_MODES",
    "BunkScoreModel",
    "BunkScorePrediction",
    "CoralOrdinalHead",
    "compute_bunk_score_loss",
    "decode_predictions",
    "load_bunk_score_checkpoint",
    "logits_to_probabilities",
    "predict_batch",
    "predict_image",
    "save_bunk_score_checkpoint",
]
