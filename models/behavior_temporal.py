"""Arquiteturas temporais (GRU, LSTM e Transformer) e checkpoint CPU do Módulo B.

Implementa a interface unificada ``forward(x, valid_mask)`` (ADR-0013) usando apenas
primitivas nativas de ``torch.nn``, com invariância estrita ao *padding* e checkpoints
``.pt`` autodescritivos reconstruíveis offline em CPU (ADR-0007 / ADR-0013 / RNF05).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from data.cvb_temporal_dataset import CANONICAL_BEHAVIORS, NUM_BEHAVIOR_CLASSES

VALID_TEMPORAL_ARCHS: tuple[str, ...] = ("gru", "lstm", "transformer")
CHECKPOINT_SCHEMA_VERSION: str = "1.0"

_RECURRENT_ARCHS: tuple[str, ...] = ("gru", "lstm")
_REQUIRED_CHECKPOINT_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "arch",
        "input_dim",
        "feature_dim",
        "use_kinematics",
        "kinematics_cols",
        "kinematics_mean",
        "kinematics_std",
        "window_size",
        "window_stride",
        "min_valid_frames",
        "fps",
        "class_names",
        "model_kwargs",
        "extraction_mode",
        "seed",
        "best_epoch",
        "val_metrics",
        "state_dict",
    }
)


def _validate_inputs(
    x: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    expected_input_dim: int | None = None,
) -> torch.Tensor:
    """Valida tensores ``x`` ``(B, T, D)`` e ``valid_mask`` ``(B, T)`` booleano."""
    if x.ndim != 3:
        raise ValueError(f"Entrada x deve ser 3D (B, T, input_dim); obtido shape={tuple(x.shape)}.")
    if valid_mask.ndim != 2:
        raise ValueError(f"valid_mask deve ser 2D (B, T); obtido shape={tuple(valid_mask.shape)}.")
    if x.shape[:2] != valid_mask.shape:
        raise ValueError(
            f"Dimensões (B, T) incompatíveis: x={tuple(x.shape[:2])}, "
            f"valid_mask={tuple(valid_mask.shape)}."
        )
    if x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError(
            f"Lote e comprimento temporal devem ser >= 1; obtido shape={tuple(x.shape)}."
        )
    if expected_input_dim is not None and x.shape[2] != expected_input_dim:
        raise ValueError(
            f"Dimensão de entrada incompatível: esperado {expected_input_dim}, obtido {x.shape[2]}."
        )

    mask_bool = valid_mask if valid_mask.dtype == torch.bool else valid_mask.to(dtype=torch.bool)
    if not bool(mask_bool.any(dim=1).all().item()):
        raise ValueError(
            "Toda amostra do lote em valid_mask deve conter pelo menos 1 quadro válido."
        )
    return mask_bool


def _build_input_projection(input_dim: int, d_model: int, dropout: float) -> nn.Sequential:
    """Bloco compartilhado de projeção de entrada ``(D -> d_model)``."""
    return nn.Sequential(
        nn.Linear(input_dim, d_model),
        nn.LayerNorm(d_model),
        nn.GELU(),
        nn.Dropout(dropout),
    )


def _build_classification_head(in_dim: int, num_classes: int, dropout: float) -> nn.Sequential:
    """Cabeça compartilhada de classificação sobre o vetor agregado da janela."""
    return nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Dropout(dropout),
        nn.Linear(in_dim, num_classes),
    )


def masked_mean_pool(seq: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Computa *masked mean pooling* determinístico ignorando posições de *padding*."""
    if seq.ndim != 3:
        raise ValueError(f"seq deve ser 3D (B, T, D); obtido shape={tuple(seq.shape)}.")
    if valid_mask.ndim != 2 or seq.shape[:2] != valid_mask.shape:
        raise ValueError(
            f"valid_mask incompatível com seq: seq={tuple(seq.shape)}, "
            f"valid_mask={tuple(valid_mask.shape)}."
        )
    mask_bool = valid_mask if valid_mask.dtype == torch.bool else valid_mask.to(dtype=torch.bool)
    clean_seq = torch.where(mask_bool.unsqueeze(-1), seq, torch.zeros_like(seq))
    denom = mask_bool.sum(dim=1, keepdim=True).clamp(min=1).to(dtype=seq.dtype)
    return clean_seq.sum(dim=1) / denom


class SinusoidalPositionalEncoding(nn.Module):
    """Codificação posicional sinusoidal determinística para comprimentos arbitrários."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError(f"d_model deve ser >= 1; recebido {d_model}.")
        self.d_model = int(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        position = torch.arange(seq_len, device=x.device, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, device=x.device, dtype=torch.float32)
            * (-math.log(10000.0) / self.d_model)
        )
        pe = torch.zeros((seq_len, self.d_model), device=x.device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        if self.d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[: self.d_model // 2])
        return x + pe.unsqueeze(0).to(dtype=x.dtype)


class RecurrentBehaviorClassifier(nn.Module):
    """Classificador temporal recorrente (GRU ou LSTM) com *pack_padded_sequence* (RF05)."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int = NUM_BEHAVIOR_CLASSES,
        arch: str = "gru",
        d_model: int = 256,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        if arch not in _RECURRENT_ARCHS:
            raise ValueError(
                f"Arquitetura recorrente inválida: {arch!r}. Aceitas: {_RECURRENT_ARCHS}."
            )
        if input_dim < 1 or num_classes < 1 or d_model < 1 or hidden_size < 1 or num_layers < 1:
            raise ValueError("Dimensões do modelo e num_layers devem ser >= 1.")

        self.arch: str = arch
        self.input_dim: int = int(input_dim)
        self.num_classes: int = int(num_classes)
        self.model_kwargs: dict[str, Any] = {
            "d_model": int(d_model),
            "hidden_size": int(hidden_size),
            "num_layers": int(num_layers),
            "dropout": float(dropout),
            "bidirectional": bool(bidirectional),
        }

        self.input_proj = _build_input_projection(self.input_dim, int(d_model), float(dropout))
        rnn_cls = nn.GRU if arch == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=int(d_model),
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=float(dropout) if num_layers > 1 else 0.0,
            bidirectional=bool(bidirectional),
        )
        rnn_out_dim = int(hidden_size) * (2 if bidirectional else 1)
        self.head = _build_classification_head(rnn_out_dim, self.num_classes, float(dropout))

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        mask_bool = _validate_inputs(x, valid_mask, expected_input_dim=self.input_dim)
        seq_len = x.shape[1]
        mask_3d = mask_bool.unsqueeze(-1)

        x_float = x.to(dtype=torch.float32)
        x_clean = torch.where(mask_3d, x_float, torch.zeros_like(x_float))
        proj = self.input_proj(x_clean)
        proj = torch.where(mask_3d, proj, torch.zeros_like(proj))

        lengths = mask_bool.sum(dim=1).to(dtype=torch.int64, device="cpu")
        packed = nn.utils.rnn.pack_padded_sequence(
            proj,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.rnn(packed)
        rnn_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=seq_len,
        )
        pooled = masked_mean_pool(rnn_out, mask_bool)
        return self.head(pooled)


class TransformerBehaviorClassifier(nn.Module):
    """Classificador temporal baseado em ``nn.TransformerEncoder`` Pre-LN (RF06)."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int = NUM_BEHAVIOR_CLASSES,
        d_model: int = 256,
        nhead: int = 4,
        dim_feedforward: int = 512,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if (
            input_dim < 1
            or num_classes < 1
            or d_model < 1
            or nhead < 1
            or dim_feedforward < 1
            or num_layers < 1
        ):
            raise ValueError("Dimensões do Transformer, nhead e num_layers devem ser >= 1.")

        self.arch: str = "transformer"
        self.input_dim: int = int(input_dim)
        self.num_classes: int = int(num_classes)
        self.model_kwargs: dict[str, Any] = {
            "d_model": int(d_model),
            "nhead": int(nhead),
            "dim_feedforward": int(dim_feedforward),
            "num_layers": int(num_layers),
            "dropout": float(dropout),
        }

        self.input_proj = _build_input_projection(self.input_dim, int(d_model), float(dropout))
        self.pos_encoder = SinusoidalPositionalEncoding(int(d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=int(d_model),
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=int(num_layers),
            enable_nested_tensor=False,
        )
        self.head = _build_classification_head(int(d_model), self.num_classes, float(dropout))

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        mask_bool = _validate_inputs(x, valid_mask, expected_input_dim=self.input_dim)
        mask_3d = mask_bool.unsqueeze(-1)

        x_float = x.to(dtype=torch.float32)
        x_clean = torch.where(mask_3d, x_float, torch.zeros_like(x_float))
        h = self.input_proj(x_clean)
        h = self.pos_encoder(h)
        h = torch.where(mask_3d, h, torch.zeros_like(h))

        encoded = self.encoder(h, src_key_padding_mask=~mask_bool)
        pooled = masked_mean_pool(encoded, mask_bool)
        return self.head(pooled)


def build_temporal_model(
    arch: str,
    *,
    input_dim: int,
    num_classes: int = NUM_BEHAVIOR_CLASSES,
    **kwargs: Any,
) -> nn.Module:
    """Fábrica unificada dos modelos temporais do Módulo B (``gru``, ``lstm``, ``transformer``)."""
    if not isinstance(arch, str) or arch not in VALID_TEMPORAL_ARCHS:
        raise ValueError(
            f"Arquitetura temporal inválida: {arch!r}. Aceitas: {VALID_TEMPORAL_ARCHS}."
        )
    if arch in _RECURRENT_ARCHS:
        return RecurrentBehaviorClassifier(
            input_dim=input_dim,
            num_classes=num_classes,
            arch=arch,
            **kwargs,
        )
    return TransformerBehaviorClassifier(
        input_dim=input_dim,
        num_classes=num_classes,
        **kwargs,
    )


def count_trainable_parameters(model: nn.Module) -> int:
    """Retorna o número total de parâmetros treináveis do modelo."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def predict_temporal_batch(
    model: nn.Module,
    x: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    class_names: Sequence[str] = CANONICAL_BEHAVIORS,
) -> dict[str, Any]:
    """Executa inferência em lote sob ``torch.no_grad()`` preservando o modo do modelo."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            logits = model(x, valid_mask)
            probs = torch.softmax(logits, dim=-1)
            confidences, pred_indices = probs.max(dim=-1)
    finally:
        model.train(was_training)

    if len(class_names) != logits.shape[-1]:
        raise ValueError(
            f"class_names possui {len(class_names)} rótulos, mas o modelo retornou "
            f"{logits.shape[-1]} logits."
        )
    pred_behaviors = [str(class_names[idx]) for idx in pred_indices.tolist()]
    return {
        "logits": logits,
        "probs": probs,
        "pred_indices": pred_indices,
        "confidences": confidences,
        "pred_behaviors": pred_behaviors,
    }


def save_temporal_checkpoint(
    path: Path | str,
    model: nn.Module,
    *,
    feature_dim: int,
    use_kinematics: bool,
    kinematics_cols: Sequence[str],
    kinematics_mean: Sequence[float] | None,
    kinematics_std: Sequence[float] | None,
    window_size: int,
    window_stride: int,
    min_valid_frames: int,
    fps: float,
    class_names: Sequence[str],
    extraction_mode: str,
    seed: int,
    best_epoch: int,
    val_metrics: dict[str, Any],
) -> Path:
    """Salva checkpoint ``.pt`` autodescritivo com pesos em CPU (ADR-0007 / ADR-0013)."""
    for attr in ("arch", "input_dim", "model_kwargs"):
        if not hasattr(model, attr):
            raise ValueError(
                f"Modelo incompatível com o contrato de checkpoint: atributo {attr!r} ausente."
            )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "arch": str(model.arch),
        "input_dim": int(model.input_dim),
        "feature_dim": int(feature_dim),
        "use_kinematics": bool(use_kinematics),
        "kinematics_cols": [str(col) for col in kinematics_cols],
        "kinematics_mean": None if kinematics_mean is None else [float(v) for v in kinematics_mean],
        "kinematics_std": None if kinematics_std is None else [float(v) for v in kinematics_std],
        "window_size": int(window_size),
        "window_stride": int(window_stride),
        "min_valid_frames": int(min_valid_frames),
        "fps": float(fps),
        "class_names": [str(name) for name in class_names],
        "model_kwargs": dict(model.model_kwargs),
        "extraction_mode": str(extraction_mode),
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "val_metrics": dict(val_metrics),
        "state_dict": cpu_state_dict,
    }
    torch.save(payload, out_path)
    return out_path


def load_temporal_checkpoint(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Reconstrói modelo temporal e metadados a partir de checkpoint ``.pt`` em CPU/device."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint temporal não encontrado: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint inválido (esperado dict): {ckpt_path}")

    missing_keys = sorted(_REQUIRED_CHECKPOINT_KEYS - set(payload.keys()))
    if missing_keys:
        raise ValueError(
            f"Checkpoint temporal incompleto ({ckpt_path.name}); chaves ausentes: "
            + ", ".join(missing_keys)
        )

    schema_version = payload["schema_version"]
    if schema_version != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"schema_version incompatível no checkpoint: obtido {schema_version!r}, "
            f"esperado {CHECKPOINT_SCHEMA_VERSION!r}."
        )

    class_names = list(payload["class_names"])
    model = build_temporal_model(
        str(payload["arch"]),
        input_dim=int(payload["input_dim"]),
        num_classes=len(class_names),
        **dict(payload["model_kwargs"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()

    metadata = {k: v for k, v in payload.items() if k != "state_dict"}
    return model, metadata
