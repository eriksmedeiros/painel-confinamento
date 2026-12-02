"""Testes unitários do Módulo A — Leitura de Cocho (Escala SDSU)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mlflow
import pandas as pd
import pytest
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from data.fbsi_dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_ORDINAL_THRESHOLDS,
    NUM_SDSU_CLASSES,
    SDSU_SCORES,
    FBSIDataset,
    build_fbsi_transforms,
    compute_class_weights,
    index_to_ordinal_targets,
    index_to_score,
    score_to_index,
)
from data.splits import FBSI_COLUMNS
from models.bunk_score import (
    CHECKPOINT_SCHEMA_VERSION,
    DEFAULT_BACKBONE,
    VALID_MODES,
    BunkScoreModel,
    BunkScorePrediction,
    CoralOrdinalHead,
    compute_bunk_score_loss,
    decode_predictions,
    load_bunk_score_checkpoint,
    logits_to_probabilities,
    predict_batch,
    predict_image,
    save_bunk_score_checkpoint,
)
from train.train_bunk_score import (
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_OUTPUT_DIR,
    PREDICTIONS_CSV_COLUMNS,
    VAL_F1_MACRO_GATE,
    TrainConfig,
    _build_arg_parser,
    _ensure_no_test_split,
    build_comparison_summary,
    compare_approaches,
    compute_bunk_score_metrics,
    format_comparison_markdown,
    main,
    train_and_validate,
)


def _write_synthetic_fbsi_split(
    tmp_path: Path,
    split: str,
    rows: list[dict[str, object]],
    *,
    create_images: bool = True,
) -> tuple[Path, Path]:
    """Cria estrutura mínima de diretórios FBSI e CSV de split para testes."""
    fbsi_dir = tmp_path / "fbsi"
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    fbsi_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows, columns=list(FBSI_COLUMNS))
    csv_path = splits_dir / f"fbsi_{split}.csv"
    df.to_csv(csv_path, index=False, lineterminator="\n")

    if create_images:
        for row in rows:
            img_path = fbsi_dir / Path(str(row["image_path"]))
            img_path.parent.mkdir(parents=True, exist_ok=True)
            img = Image.new("RGB", (64, 48), color=(120, 80, 40))
            img.save(img_path)

    return fbsi_dir, splits_dir


class TestSDSUMapping:
    def test_constants(self) -> None:
        assert SDSU_SCORES == (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
        assert NUM_SDSU_CLASSES == 6
        assert NUM_ORDINAL_THRESHOLDS == 5
        assert IMAGENET_MEAN == (0.485, 0.456, 0.406)
        assert IMAGENET_STD == (0.229, 0.224, 0.225)

    @pytest.mark.parametrize(
        ("score", "expected_index"),
        [
            (0.0, 0),
            (0.5, 1),
            (1.0, 2),
            (2.0, 3),
            (3.0, 4),
            (4.0, 5),
            (0, 0),
            (1, 2),
            (4, 5),
        ],
    )
    def test_score_to_index_valid(self, score: float, expected_index: int) -> None:
        assert score_to_index(score) == expected_index

    @pytest.mark.parametrize(
        "invalid_score",
        [1.5, -0.5, 5.0, float("nan"), float("inf"), True, False, "1.0"],
    )
    def test_score_to_index_invalid(self, invalid_score: object) -> None:
        with pytest.raises(ValueError, match="SDSU"):
            score_to_index(invalid_score)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("index", "expected_score"),
        [
            (0, 0.0),
            (1, 0.5),
            (2, 1.0),
            (3, 2.0),
            (4, 3.0),
            (5, 4.0),
        ],
    )
    def test_index_to_score_valid(self, index: int, expected_score: float) -> None:
        score = index_to_score(index)
        assert score == expected_score
        assert isinstance(score, float)
        assert score_to_index(score) == index

    @pytest.mark.parametrize(
        "invalid_index",
        [-1, 6, 1.0, 1.5, True, False, "0", None],
    )
    def test_index_to_score_invalid(self, invalid_index: object) -> None:
        with pytest.raises(ValueError):
            index_to_score(invalid_index)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("index", "expected"),
        [
            (0, [0.0, 0.0, 0.0, 0.0, 0.0]),
            (1, [1.0, 0.0, 0.0, 0.0, 0.0]),
            (2, [1.0, 1.0, 0.0, 0.0, 0.0]),
            (3, [1.0, 1.0, 1.0, 0.0, 0.0]),
            (4, [1.0, 1.0, 1.0, 1.0, 0.0]),
            (5, [1.0, 1.0, 1.0, 1.0, 1.0]),
        ],
    )
    def test_index_to_ordinal_targets_scalar(self, index: int, expected: list[float]) -> None:
        out = index_to_ordinal_targets(index)
        assert isinstance(out, torch.Tensor)
        assert out.dtype == torch.float32
        assert out.shape == (5,)
        assert torch.equal(out, torch.tensor(expected, dtype=torch.float32))

    def test_index_to_ordinal_targets_batch(self) -> None:
        targets = torch.tensor([0, 2, 5, 1], dtype=torch.long)
        out = index_to_ordinal_targets(targets)
        expected = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0, 1.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        assert out.dtype == torch.float32
        assert out.shape == (4, 5)
        assert torch.equal(out, expected)

    @pytest.mark.parametrize(
        "invalid_targets",
        [
            -1,
            6,
            True,
            torch.tensor([-1, 0]),
            torch.tensor([0, 6]),
            torch.tensor([0.0, 1.0]),
            torch.tensor([True, False]),
            torch.tensor([[0, 1], [2, 3]]),
        ],
    )
    def test_index_to_ordinal_targets_invalid(self, invalid_targets: object) -> None:
        with pytest.raises(ValueError):
            index_to_ordinal_targets(invalid_targets)  # type: ignore[arg-type]


class TestBuildFBSITransforms:
    def test_train_transforms_composition(self) -> None:
        tf = build_fbsi_transforms(image_size=224, is_train=True)
        assert isinstance(tf, transforms.Compose)
        step_types = [type(t) for t in tf.transforms]
        assert step_types == [
            transforms.RandomResizedCrop,
            transforms.RandomHorizontalFlip,
            transforms.RandomRotation,
            transforms.ColorJitter,
            transforms.ToTensor,
            transforms.Normalize,
        ]
        assert transforms.RandomVerticalFlip not in step_types

        rrc = tf.transforms[0]
        assert rrc.size == (224, 224)
        assert rrc.scale == (0.80, 1.0)
        assert rrc.ratio == (0.9, 1.1)

        hflip = tf.transforms[1]
        assert hflip.p == pytest.approx(0.5)

        rot = tf.transforms[2]
        assert rot.degrees == [-15.0, 15.0]

        jitter = tf.transforms[3]
        assert jitter.brightness == (pytest.approx(0.75), pytest.approx(1.25))
        assert jitter.contrast == (pytest.approx(0.75), pytest.approx(1.25))
        assert jitter.saturation == (pytest.approx(0.85), pytest.approx(1.15))
        assert jitter.hue == (pytest.approx(-0.03), pytest.approx(0.03))

        norm = tf.transforms[5]
        assert tuple(norm.mean) == IMAGENET_MEAN
        assert tuple(norm.std) == IMAGENET_STD

    def test_eval_transforms_composition_and_determinism(self) -> None:
        tf = build_fbsi_transforms(image_size=128, is_train=False)
        assert isinstance(tf, transforms.Compose)
        step_types = [type(t) for t in tf.transforms]
        assert step_types == [
            transforms.Resize,
            transforms.ToTensor,
            transforms.Normalize,
        ]
        assert tf.transforms[0].size == (128, 128)

        img = Image.new("RGB", (80, 60), color=(200, 100, 50))
        out1 = tf(img)
        out2 = tf(img)
        assert out1.shape == (3, 128, 128)
        assert out1.dtype == torch.float32
        assert torch.equal(out1, out2)

    @pytest.mark.parametrize("bad_size", [0, -1, -224, False])
    def test_invalid_image_size(self, bad_size: object) -> None:
        with pytest.raises(ValueError):
            build_fbsi_transforms(image_size=bad_size)  # type: ignore[arg-type]


class TestFBSIDataset:
    def test_blocks_test_split_by_default_before_loading_files(self, tmp_path: Path) -> None:
        missing_splits = tmp_path / "nao_existe"
        with pytest.raises(ValueError, match="RNF02|test"):
            FBSIDataset(fbsi_dir=tmp_path, split="test", splits_dir=missing_splits)

    def test_allows_test_split_when_explicitly_enabled(self, tmp_path: Path) -> None:
        rows = [
            {
                "name_id": "img_t1",
                "image_path": "dataset/farm1/img_t1.jpg",
                "score": 2.0,
                "farm": 1,
                "adjustment": "0",
                "split": "test",
            }
        ]
        fbsi_dir, splits_dir = _write_synthetic_fbsi_split(tmp_path, "test", rows)
        ds = FBSIDataset(
            fbsi_dir=fbsi_dir,
            split="test",
            splits_dir=splits_dir,
            allow_test=True,
            image_size=64,
        )
        assert len(ds) == 1
        assert ds.split == "test"
        assert ds.targets == [3]
        item = ds[0]
        assert item["image"].shape == (3, 64, 64)
        assert item["target"] == 3
        assert item["score"] == 2.0
        assert item["name_id"] == "img_t1"
        assert item["farm"] == 1

    def test_loads_train_and_val_with_expected_contract(self, tmp_path: Path) -> None:
        rows = [
            {
                "name_id": "a_001",
                "image_path": "dataset/score_0/a_001.jpg",
                "score": 0.0,
                "farm": 2,
                "adjustment": "+0.5",
                "split": "train",
            },
            {
                "name_id": "a_002",
                "image_path": "dataset/score_05/a_002.png",
                "score": 0.5,
                "farm": 3,
                "adjustment": "0",
                "split": "train",
            },
        ]
        fbsi_dir, splits_dir = _write_synthetic_fbsi_split(tmp_path, "train", rows)
        ds = FBSIDataset(fbsi_dir=fbsi_dir, split="train", splits_dir=splits_dir, image_size=96)

        assert len(ds) == 2
        assert len(ds.df) == 2
        assert ds.split == "train"
        assert ds.targets == [0, 1]
        assert any(isinstance(t, transforms.RandomResizedCrop) for t in ds.transform.transforms)

        sample = ds[1]
        assert set(sample.keys()) == {"image", "target", "score", "name_id", "farm"}
        assert isinstance(sample["image"], torch.Tensor)
        assert sample["image"].shape == (3, 96, 96)
        assert sample["target"] == 1
        assert isinstance(sample["target"], int)
        assert sample["score"] == 0.5
        assert isinstance(sample["score"], float)
        assert sample["name_id"] == "a_002"
        assert isinstance(sample["name_id"], str)
        assert sample["farm"] == 3
        assert isinstance(sample["farm"], int)

    def test_val_uses_deterministic_transforms(self, tmp_path: Path) -> None:
        rows = [
            {
                "name_id": "v_001",
                "image_path": "dataset/v_001.jpg",
                "score": 4.0,
                "farm": 1,
                "adjustment": "0",
                "split": "val",
            }
        ]
        fbsi_dir, splits_dir = _write_synthetic_fbsi_split(tmp_path, "val", rows)
        ds = FBSIDataset(fbsi_dir=fbsi_dir, split="val", splits_dir=splits_dir, image_size=64)
        assert isinstance(ds.transform.transforms[0], transforms.Resize)
        assert torch.equal(ds[0]["image"], ds[0]["image"])

    def test_missing_image_raises_file_not_found_with_path(self, tmp_path: Path) -> None:
        rows = [
            {
                "name_id": "missing_01",
                "image_path": "dataset/missing_01.jpg",
                "score": 1.0,
                "farm": 1,
                "adjustment": "0",
                "split": "val",
            }
        ]
        fbsi_dir, splits_dir = _write_synthetic_fbsi_split(
            tmp_path, "val", rows, create_images=False
        )
        ds = FBSIDataset(fbsi_dir=fbsi_dir, split="val", splits_dir=splits_dir)
        with pytest.raises(FileNotFoundError, match="missing_01.jpg"):
            _ = ds[0]


class TestComputeClassWeights:
    def test_balanced_classes_return_ones(self) -> None:
        targets = [0, 1, 2, 3, 4, 5] * 3
        weights = compute_class_weights(targets)
        assert weights.dtype == torch.float32
        assert weights.shape == (NUM_SDSU_CLASSES,)
        assert torch.allclose(weights, torch.ones(NUM_SDSU_CLASSES))

    def test_imbalanced_classes_mean_sample_weight_is_one(self) -> None:
        targets = [0, 0, 0, 0, 1, 1, 2]
        weights = compute_class_weights(targets)
        assert weights.dtype == torch.float32
        assert weights.shape == (NUM_SDSU_CLASSES,)

        # N=7, K_present=3: w_0 = 7/(3*4), w_1 = 7/(3*2), w_2 = 7/(3*1), w_3=w_4=w_5=0
        assert weights[0].item() == pytest.approx(7.0 / 12.0)
        assert weights[1].item() == pytest.approx(7.0 / 6.0)
        assert weights[2].item() == pytest.approx(7.0 / 3.0)
        assert weights[3].item() == 0.0
        assert weights[4].item() == 0.0
        assert weights[5].item() == 0.0

        sample_weights = weights[torch.tensor(targets, dtype=torch.long)]
        assert sample_weights.mean().item() == pytest.approx(1.0)
        assert weights[2] > weights[1] > weights[0]

    def test_accepts_tensor_targets(self) -> None:
        targets = torch.tensor([0, 0, 5], dtype=torch.long)
        weights = compute_class_weights(targets)
        sample_weights = weights[targets]
        assert math.isclose(sample_weights.mean().item(), 1.0, rel_tol=1e-6)
        assert weights[5] > weights[0]

    @pytest.mark.parametrize(
        "bad_targets",
        [
            [],
            torch.tensor([], dtype=torch.long),
            [-1, 0],
            [0, 6],
            [True, False],
            torch.tensor([0.0, 1.0]),
            torch.tensor([True, False]),
        ],
    )
    def test_invalid_targets_raise_value_error(self, bad_targets: object) -> None:
        with pytest.raises(ValueError):
            compute_class_weights(bad_targets)  # type: ignore[arg-type]


class TestCoralOrdinalHead:
    def test_constants(self) -> None:
        assert VALID_MODES == ("multiclass", "ordinal")
        assert DEFAULT_BACKBONE == "resnet50"
        assert CHECKPOINT_SCHEMA_VERSION == "1.0"

    def test_rejects_num_classes_below_two(self) -> None:
        for bad_k in (0, 1, -3):
            with pytest.raises(ValueError):
                CoralOrdinalHead(in_features=16, num_classes=bad_k)

    def test_biases_strictly_decreasing_even_with_extreme_raw_deltas(self) -> None:
        head = CoralOrdinalHead(in_features=16, num_classes=NUM_SDSU_CLASSES, dropout=0.1)
        biases = head.biases
        assert biases.shape == (NUM_ORDINAL_THRESHOLDS,)
        assert torch.all(biases[:-1] > biases[1:])

        with torch.no_grad():
            head.raw_deltas.fill_(-50.0)
        extreme_biases = head.biases
        assert torch.all(extreme_biases[:-1] > extreme_biases[1:])

    def test_forward_shape_strict_monotonicity_and_gradients(self) -> None:
        torch.manual_seed(42)
        head = CoralOrdinalHead(in_features=32, num_classes=NUM_SDSU_CLASSES)
        features = torch.randn(4, 32)
        logits = head(features)

        assert logits.shape == (4, NUM_ORDINAL_THRESHOLDS)
        assert torch.all(logits[:, :-1] > logits[:, 1:])

        loss = logits.sum()
        loss.backward()
        assert head.fc.weight.grad is not None
        assert head.bias_0.grad is not None
        assert head.raw_deltas.grad is not None


class TestBunkScoreModel:
    @pytest.mark.parametrize("bad_mode", ["regression", "binary", "", "ORDINAL"])
    def test_rejects_invalid_mode(self, bad_mode: str) -> None:
        with pytest.raises(ValueError, match="multiclass.*ordinal"):
            BunkScoreModel(backbone="resnet18", mode=bad_mode, pretrained=False)

    @pytest.mark.parametrize(
        ("mode", "expected_dim"),
        [("multiclass", NUM_SDSU_CLASSES), ("ordinal", NUM_ORDINAL_THRESHOLDS)],
    )
    def test_forward_shapes_and_attributes(self, mode: str, expected_dim: int) -> None:
        torch.manual_seed(0)
        model = BunkScoreModel(backbone="resnet18", mode=mode, pretrained=False, dropout=0.2)
        model.eval()
        assert model.backbone_name == "resnet18"
        assert model.mode == mode
        assert model.num_features == 512

        x = torch.randn(2, 3, 64, 64)
        logits = model(x)
        assert logits.shape == (2, expected_dim)
        if mode == "ordinal":
            assert torch.all(logits[:, :-1] > logits[:, 1:])


class TestComputeBunkScoreLoss:
    def test_rejects_invalid_mode(self) -> None:
        logits = torch.randn(2, 6)
        targets = torch.tensor([0, 1])
        with pytest.raises(ValueError):
            compute_bunk_score_loss(logits, targets, mode="invalid")

    def test_multiclass_unweighted_and_weighted(self) -> None:
        torch.manual_seed(1)
        logits = torch.randn(4, NUM_SDSU_CLASSES, requires_grad=True)
        targets = torch.tensor([0, 2, 5, 1], dtype=torch.long)

        loss_unweighted = compute_bunk_score_loss(logits, targets, mode="multiclass")
        expected_unweighted = F.cross_entropy(logits, targets)
        assert torch.allclose(loss_unweighted, expected_unweighted)

        weights = torch.tensor([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=torch.float32)
        loss_weighted = compute_bunk_score_loss(
            logits, targets, mode="multiclass", class_weights=weights
        )
        expected_weighted = (
            F.cross_entropy(logits, targets, reduction="none") * weights[targets]
        ).mean()
        assert torch.allclose(loss_weighted, expected_weighted)

        loss_weighted.backward()
        assert logits.grad is not None

    def test_ordinal_unweighted_and_weighted_preserves_per_sample_weighting(self) -> None:
        torch.manual_seed(2)
        logits = torch.randn(4, NUM_ORDINAL_THRESHOLDS, requires_grad=True)
        targets = torch.tensor([0, 2, 5, 3], dtype=torch.long)
        ord_targets = index_to_ordinal_targets(targets)

        loss_unweighted = compute_bunk_score_loss(logits, targets, mode="ordinal")
        expected_unweighted = (
            F.binary_cross_entropy_with_logits(logits, ord_targets, reduction="none")
            .sum(dim=-1)
            .mean()
        )
        assert torch.allclose(loss_unweighted, expected_unweighted)

        weights = torch.tensor([1.0, 0.5, 2.0, 1.5, 1.0, 3.0], dtype=torch.float32)
        loss_weighted = compute_bunk_score_loss(
            logits, targets, mode="ordinal", class_weights=weights
        )
        per_sample = F.binary_cross_entropy_with_logits(logits, ord_targets, reduction="none").sum(
            dim=-1
        )
        expected_weighted = (per_sample * weights[targets]).mean()
        assert torch.allclose(loss_weighted, expected_weighted)

        loss_weighted.backward()
        assert logits.grad is not None


class TestDecoding:
    def test_invalid_mode_raises(self) -> None:
        with pytest.raises(ValueError):
            logits_to_probabilities(torch.zeros(6), mode="other")
        with pytest.raises(ValueError):
            decode_predictions(torch.zeros(2, 6), mode="other")

    def test_logits_to_probabilities_multiclass_1d_and_2d(self) -> None:
        logits_1d = torch.tensor([1.0, 2.0, 0.5, -1.0, 0.0, 3.0])
        probs_1d = logits_to_probabilities(logits_1d, mode="multiclass")
        assert probs_1d.shape == (NUM_SDSU_CLASSES,)
        assert torch.allclose(probs_1d, torch.softmax(logits_1d, dim=-1))
        assert probs_1d.sum().item() == pytest.approx(1.0)

        logits_2d = torch.stack([logits_1d, -logits_1d], dim=0)
        probs_2d = logits_to_probabilities(logits_2d, mode="multiclass")
        assert probs_2d.shape == (2, NUM_SDSU_CLASSES)
        assert torch.allclose(probs_2d.sum(dim=-1), torch.ones(2))

    def test_logits_to_probabilities_ordinal_exact_reconstruction(self) -> None:
        head = CoralOrdinalHead(in_features=8, num_classes=NUM_SDSU_CLASSES)
        torch.manual_seed(7)
        logits_2d = head(torch.randn(5, 8))

        probs_2d = logits_to_probabilities(logits_2d, mode="ordinal")
        assert probs_2d.shape == (5, NUM_SDSU_CLASSES)
        assert bool((probs_2d >= 0.0).all())
        assert bool((probs_2d <= 1.0).all())
        assert torch.allclose(probs_2d.sum(dim=-1), torch.ones(5), atol=1e-6)

        probs_1d = logits_to_probabilities(logits_2d[0], mode="ordinal")
        assert probs_1d.shape == (NUM_SDSU_CLASSES,)
        assert torch.allclose(probs_1d, probs_2d[0])

    def test_decode_predictions_multiclass(self) -> None:
        logits = torch.tensor(
            [
                [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 4.0, 1.0, 0.0],
            ]
        )
        pred_indices, confidences, probs = decode_predictions(logits, mode="multiclass")
        assert pred_indices.dtype == torch.long
        assert pred_indices.tolist() == [0, 3]
        assert probs.shape == (2, NUM_SDSU_CLASSES)
        assert torch.allclose(confidences, probs.gather(1, pred_indices.unsqueeze(1)).squeeze(1))
        assert bool((confidences >= 0.0).all() and (confidences <= 1.0).all())

    def test_decode_predictions_ordinal_uses_median_rule(self) -> None:
        # 6 amostras cobrindo todas as classes 0..5 pela regra da mediana: sum(sigmoid(l_k) > 0.5)
        logits = torch.tensor(
            [
                [-1.0, -2.0, -3.0, -4.0, -5.0],  # 0 acima de 0.5 -> classe 0
                [1.0, -1.0, -2.0, -3.0, -4.0],  # 1 acima de 0.5 -> classe 1
                [2.0, 1.0, -1.0, -2.0, -3.0],  # 2 acima de 0.5 -> classe 2
                [3.0, 2.0, 1.0, -1.0, -2.0],  # 3 acima de 0.5 -> classe 3
                [4.0, 3.0, 2.0, 1.0, -1.0],  # 4 acima de 0.5 -> classe 4
                [5.0, 4.0, 3.0, 2.0, 1.0],  # 5 acima de 0.5 -> classe 5
            ]
        )
        pred_indices, confidences, probs = decode_predictions(logits, mode="ordinal")
        assert pred_indices.dtype == torch.long
        assert pred_indices.tolist() == [0, 1, 2, 3, 4, 5]
        assert torch.allclose(probs.sum(dim=-1), torch.ones(6), atol=1e-6)
        assert torch.allclose(confidences, probs.gather(1, pred_indices.unsqueeze(1)).squeeze(1))
        assert bool((confidences >= 0.0).all() and (confidences <= 1.0).all())

        # Caso onde argmax(probs) != mediana ordinal:
        # p = [0.6, 0.55, 0.1, 0.05, 0.02] -> P = [0.40, 0.05, 0.45, 0.05, 0.03, 0.02]
        # Aqui mediana = 2 (2 thresholds > 0.5), mas também testamos:
        # p = [0.55, 0.52, 0.48, 0.02, 0.01] -> P = [0.45, 0.03, 0.04, 0.46, 0.01, 0.01]
        # argmax(P) = 3, enquanto mediana = 2!
        cum_p = torch.tensor([[0.55, 0.52, 0.48, 0.02, 0.01]])
        asym_logits = torch.logit(cum_p)
        idx, conf, asym_probs = decode_predictions(asym_logits, mode="ordinal")
        assert int(asym_probs.argmax(dim=-1).item()) == 3
        assert int(idx.item()) == 2
        assert conf.item() == pytest.approx(asym_probs[0, 2].item(), abs=1e-6)


class TestInferenceAndCheckpoints:
    @pytest.mark.parametrize("mode", VALID_MODES)
    def test_predict_batch_and_predict_image_contract(self, tmp_path: Path, mode: str) -> None:
        torch.manual_seed(11)
        model = BunkScoreModel(backbone="resnet18", mode=mode, pretrained=False)
        model.train()  # garante que predict_batch usa eval e restaura o estado

        batch = torch.randn(3, 3, 64, 64)
        preds = predict_batch(model, batch, device="cpu")
        assert model.training is True
        assert len(preds) == 3

        for pred in preds:
            assert isinstance(pred, BunkScorePrediction)
            assert pred.predicted_index in range(NUM_SDSU_CLASSES)
            assert pred.predicted_score == index_to_score(pred.predicted_index)
            assert 0.0 <= pred.confidence <= 1.0
            assert tuple(pred.probabilities.keys()) == SDSU_SCORES
            assert sum(pred.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
            assert pred.confidence == pytest.approx(
                pred.probabilities[pred.predicted_score], abs=1e-6
            )

        single_preds = predict_batch(model, batch[0], device="cpu")
        assert len(single_preds) == 1
        assert single_preds[0].predicted_index == preds[0].predicted_index

        img_path = tmp_path / "cocho.jpg"
        pil_img = Image.new("RGB", (80, 64), color=(140, 100, 60))
        pil_img.save(img_path)

        pred_path = predict_image(model, img_path, image_size=64, device="cpu")
        pred_str = predict_image(model, str(img_path), image_size=64, device="cpu")
        pred_pil = predict_image(model, Image.open(img_path), image_size=64, device="cpu")
        pred_gray = predict_image(model, pil_img.convert("L"), image_size=64, device="cpu")
        pred_tensor = predict_image(model, batch[0], image_size=64, device="cpu")

        assert pred_path == pred_str == pred_pil
        assert isinstance(pred_gray, BunkScorePrediction)
        assert pred_tensor.predicted_index == preds[0].predicted_index

        with pytest.raises(FileNotFoundError):
            predict_image(model, tmp_path / "nao_existe.jpg", image_size=64)

    @pytest.mark.parametrize("mode", VALID_MODES)
    def test_checkpoint_roundtrip_offline_and_metadata(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        torch.manual_seed(21)
        model = BunkScoreModel(backbone="resnet18", mode=mode, pretrained=False)
        model.eval()

        img_path = tmp_path / "sample.png"
        Image.new("RGB", (64, 64), color=(90, 120, 75)).save(img_path)
        expected_pred = predict_image(model, img_path, image_size=64, device="cpu")

        ckpt_path = tmp_path / "nested" / "dir" / f"best_{mode}.pt"
        saved_path = save_bunk_score_checkpoint(
            ckpt_path,
            model,
            image_size=64,
            seed=42,
            best_epoch=7,
            val_metrics={"qwk": 0.81, "mae_steps": 0.32},
            extra_metadata={"experiment": "unit-test", "backbone": "should-not-overwrite"},
        )
        assert saved_path == ckpt_path
        assert ckpt_path.is_file()

        # Garante que load_bunk_score_checkpoint SEMPRE passa pretrained=False (sem download)
        real_create_model = timm.create_model
        recorded_pretrained: list[bool] = []

        def spy_create_model(*args: object, **kwargs: object) -> object:
            recorded_pretrained.append(bool(kwargs.get("pretrained", True)))
            return real_create_model(*args, **kwargs)

        monkeypatch.setattr(timm, "create_model", spy_create_model)

        loaded_model, metadata = load_bunk_score_checkpoint(ckpt_path, device="cpu")
        assert recorded_pretrained == [False]
        assert loaded_model.training is False
        assert loaded_model.backbone_name == "resnet18"
        assert loaded_model.mode == mode

        assert "state_dict" not in metadata
        assert metadata["schema_version"] == CHECKPOINT_SCHEMA_VERSION
        assert metadata["backbone"] == "resnet18"
        assert metadata["mode"] == mode
        assert metadata["image_size"] == 64
        assert metadata["sdsu_scores"] == list(SDSU_SCORES)
        assert metadata["normalize_mean"] == list(IMAGENET_MEAN)
        assert metadata["normalize_std"] == list(IMAGENET_STD)
        assert metadata["seed"] == 42
        assert metadata["best_epoch"] == 7
        assert metadata["val_metrics"] == {"qwk": 0.81, "mae_steps": 0.32}
        assert metadata["experiment"] == "unit-test"

        loaded_pred = predict_image(loaded_model, img_path, image_size=64, device="cpu")
        assert loaded_pred.predicted_index == expected_pred.predicted_index
        assert loaded_pred.predicted_score == expected_pred.predicted_score
        assert loaded_pred.confidence == pytest.approx(expected_pred.confidence, abs=1e-6)
        for score in SDSU_SCORES:
            assert loaded_pred.probabilities[score] == pytest.approx(
                expected_pred.probabilities[score], abs=1e-6
            )

    def test_load_missing_checkpoint_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_bunk_score_checkpoint(tmp_path / "missing.pt", device="cpu")

    def test_predict_batch_and_predict_image_reject_invalid_inputs(self) -> None:
        model = BunkScoreModel(backbone="resnet18", mode="multiclass", pretrained=False)
        with pytest.raises(ValueError, match="3 ou 4"):
            predict_batch(model, torch.zeros(3, 64), device="cpu")
        with pytest.raises(ValueError, match="3 ou 4"):
            predict_batch(model, torch.zeros(1, 1, 3, 64, 64), device="cpu")
        with pytest.raises(TypeError, match="PIL.Image.Image"):
            predict_image(model, 123, device="cpu")  # type: ignore[arg-type]

    def test_predict_batch_aligns_model_device_when_different(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        torch.manual_seed(31)
        model = BunkScoreModel(backbone="resnet18", mode="multiclass", pretrained=False)
        batch = torch.randn(2, 3, 64, 64)

        moved_to: list[torch.device] = []
        real_to = model.to

        def spy_to(*args: object, **kwargs: object) -> BunkScoreModel:
            if args:
                moved_to.append(torch.device(args[0]))  # type: ignore[arg-type]
            elif "device" in kwargs and kwargs["device"] is not None:
                moved_to.append(torch.device(kwargs["device"]))  # type: ignore[arg-type]
            return real_to(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(model, "to", spy_to)

        # Mesmo dispositivo (cpu -> cpu): não precisa mover o modelo
        preds_same = predict_batch(model, batch, device="cpu")
        assert len(preds_same) == 2
        assert moved_to == []

        # Simula modelo atualmente em cuda:0 sendo chamado com device="cpu"
        class _FakeParam:
            device = torch.device("cuda:0")

        monkeypatch.setattr(model, "parameters", lambda recurse=True: iter([_FakeParam()]))

        preds_aligned = predict_batch(model, batch, device="cpu")
        assert len(preds_aligned) == 2
        assert moved_to == [torch.device("cpu")]


def _build_synthetic_train_val_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Cria splits sintéticos train/val cobrindo todas as 6 classes SDSU e 2 fazendas."""
    fbsi_dir = tmp_path / "fbsi_smoke"
    splits_dir = tmp_path / "splits_smoke"
    fbsi_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    for split_name in ("train", "val"):
        rows: list[dict[str, object]] = []
        for idx, score in enumerate(SDSU_SCORES):
            for farm in (1, 2):
                name_id = f"{split_name}_c{idx}_f{farm}"
                rel_path = f"dataset/{split_name}/{name_id}.jpg"
                rows.append(
                    {
                        "name_id": name_id,
                        "image_path": rel_path,
                        "score": score,
                        "farm": farm,
                        "adjustment": "0",
                        "split": split_name,
                    }
                )
                img_path = fbsi_dir / Path(rel_path)
                img_path.parent.mkdir(parents=True, exist_ok=True)
                color = (40 + idx * 30, 80 + farm * 25, 60 + idx * 20)
                Image.new("RGB", (64, 64), color=color).save(img_path)

        df = pd.DataFrame(rows, columns=list(FBSI_COLUMNS))
        df.to_csv(splits_dir / f"fbsi_{split_name}.csv", index=False, lineterminator="\n")

    return fbsi_dir, splits_dir


class TestComputeBunkScoreMetrics:
    def test_constants(self) -> None:
        assert VAL_F1_MACRO_GATE == pytest.approx(0.85)
        assert DEFAULT_CHECKPOINTS_DIR == Path("checkpoints/modulo_a")
        assert DEFAULT_OUTPUT_DIR == Path("outputs/modulo_a")
        assert PREDICTIONS_CSV_COLUMNS == (
            "name_id",
            "farm",
            "true_score",
            "pred_score",
            "confidence",
            "prob_0.0",
            "prob_0.5",
            "prob_1.0",
            "prob_2.0",
            "prob_3.0",
            "prob_4.0",
        )

    def test_perfect_predictions_all_classes_and_farms(self) -> None:
        y_true = [0, 1, 2, 3, 4, 5]
        y_pred = [0, 1, 2, 3, 4, 5]
        farms = [2, 1, 2, 1, 2, 1]

        metrics = compute_bunk_score_metrics(y_true, y_pred, farms=farms)
        assert metrics["accuracy"] == pytest.approx(1.0)
        assert metrics["f1_macro"] == pytest.approx(1.0)
        assert metrics["mae_ordinal"] == pytest.approx(0.0)
        assert list(metrics["f1_per_class"].keys()) == ["0.0", "0.5", "1.0", "2.0", "3.0", "4.0"]
        assert all(v == pytest.approx(1.0) for v in metrics["f1_per_class"].values())
        assert len(metrics["confusion_matrix"]) == 6
        assert all(len(row) == 6 for row in metrics["confusion_matrix"])
        assert [metrics["confusion_matrix"][i][i] for i in range(6)] == [1, 1, 1, 1, 1, 1]
        assert list(metrics["per_farm"].keys()) == ["1", "2"]
        assert metrics["per_farm"]["1"] == {"count": 3, "accuracy": 1.0, "mae_ordinal": 0.0}
        assert metrics["per_farm"]["2"] == {"count": 3, "accuracy": 1.0, "mae_ordinal": 0.0}

    def test_ordinal_step_mae_and_per_farm_breakdown(self) -> None:
        # 0->1 (0.0->0.5) = 1 degrau; 0->5 (0.0->4.0) = 5 degraus; 2->2 = 0; 5->4 = 1
        y_true = [0, 0, 2, 5]
        y_pred = [1, 5, 2, 4]
        farms = [2, 1, 2, 1]

        metrics = compute_bunk_score_metrics(y_true, y_pred, farms=farms)
        assert metrics["accuracy"] == pytest.approx(0.25)
        assert metrics["mae_ordinal"] == pytest.approx(7.0 / 4.0)
        assert metrics["f1_per_class"]["1.0"] == pytest.approx(1.0)
        assert metrics["f1_per_class"]["0.0"] == pytest.approx(0.0)
        assert metrics["confusion_matrix"][0][1] == 1
        assert metrics["confusion_matrix"][0][5] == 1
        assert metrics["confusion_matrix"][2][2] == 1
        assert metrics["confusion_matrix"][5][4] == 1
        assert list(metrics["per_farm"].keys()) == ["1", "2"]
        assert metrics["per_farm"]["1"] == {
            "count": 2,
            "accuracy": pytest.approx(0.0),
            "mae_ordinal": pytest.approx(3.0),
        }
        assert metrics["per_farm"]["2"] == {
            "count": 2,
            "accuracy": pytest.approx(0.5),
            "mae_ordinal": pytest.approx(0.5),
        }

    def test_farms_none_returns_empty_per_farm(self) -> None:
        metrics = compute_bunk_score_metrics([0, 1], [0, 1], farms=None)
        assert metrics["per_farm"] == {}

    @pytest.mark.parametrize(
        ("y_true", "y_pred", "farms"),
        [
            ([], [], None),
            ([0, 1], [0], None),
            ([0, 1], [0, 1], [1]),
            ([-1, 0], [0, 0], None),
            ([0, 6], [0, 0], None),
            ([0, 1], [0, 6], None),
        ],
    )
    def test_invalid_inputs_raise_value_error(
        self, y_true: list[int], y_pred: list[int], farms: list[int] | None
    ) -> None:
        with pytest.raises(ValueError):
            compute_bunk_score_metrics(y_true, y_pred, farms=farms)


class TestComparisonAndMarkdown:
    @staticmethod
    def _mock_result(
        mode: str,
        *,
        accuracy: float,
        f1_macro: float,
        mae_ordinal: float,
        f1_per_class: dict[str, float],
        per_farm: dict[str, dict[str, float | int]],
    ) -> dict[str, object]:
        return {
            "mode": mode,
            "backbone": "resnet50",
            "best_epoch": 5,
            "best_metrics": {
                "accuracy": accuracy,
                "f1_macro": f1_macro,
                "mae_ordinal": mae_ordinal,
                "f1_per_class": f1_per_class,
                "confusion_matrix": [[1 if i == j else 0 for j in range(6)] for i in range(6)],
                "per_farm": per_farm,
            },
            "checkpoint_path": f"checkpoints/modulo_a/resnet50_{mode}_seed42_best.pt",
            "predictions_csv_path": f"outputs/modulo_a/val_predictions_{mode}.csv",
            "run_id": f"run_{mode}",
        }

    def test_build_comparison_summary_tiebreak_and_gate_pass(self) -> None:
        f1_map = {"0.0": 0.90, "0.5": 0.88, "1.0": 0.87, "2.0": 0.86, "3.0": 0.85, "4.0": 0.86}
        farms = {"1": {"count": 10, "accuracy": 0.90, "mae_ordinal": 0.10}}
        results = {
            "multiclass": self._mock_result(
                "multiclass",
                accuracy=0.88,
                f1_macro=0.87,
                mae_ordinal=0.22,
                f1_per_class=f1_map,
                per_farm=farms,
            ),
            "ordinal": self._mock_result(
                "ordinal",
                accuracy=0.88,
                f1_macro=0.87,
                mae_ordinal=0.14,
                f1_per_class=f1_map,
                per_farm=farms,
            ),
        }

        summary = build_comparison_summary(results, f1_gate=VAL_F1_MACRO_GATE)
        assert summary["best_mode"] == "ordinal"
        assert summary["best_f1_macro"] == pytest.approx(0.87)
        assert summary["gate_threshold"] == pytest.approx(0.85)
        assert summary["gate_passed"] is True
        assert "0.85" in summary["diagnostic_note"]

        md = format_comparison_markdown(summary)
        assert "Aprovado" in md
        assert "multiclass" in md
        assert "ordinal" in md
        assert "ADR-0001" in md
        assert "val_predictions_ordinal.csv" in md
        assert "Issue #6" in md

    def test_build_comparison_summary_gate_fail_includes_formal_diagnostic(self) -> None:
        results = {
            "multiclass": self._mock_result(
                "multiclass",
                accuracy=0.72,
                f1_macro=0.68,
                mae_ordinal=0.45,
                f1_per_class={
                    "0.0": 0.85,
                    "0.5": 0.60,
                    "1.0": 0.78,
                    "2.0": 0.75,
                    "3.0": 0.55,
                    "4.0": 0.55,
                },
                per_farm={
                    "1": {"count": 20, "accuracy": 0.80, "mae_ordinal": 0.25},
                    "2": {"count": 10, "accuracy": 0.55, "mae_ordinal": 0.70},
                },
            ),
            "ordinal": self._mock_result(
                "ordinal",
                accuracy=0.70,
                f1_macro=0.65,
                mae_ordinal=0.40,
                f1_per_class={
                    "0.0": 0.82,
                    "0.5": 0.55,
                    "1.0": 0.75,
                    "2.0": 0.70,
                    "3.0": 0.53,
                    "4.0": 0.55,
                },
                per_farm={
                    "1": {"count": 20, "accuracy": 0.78, "mae_ordinal": 0.28},
                    "2": {"count": 10, "accuracy": 0.50, "mae_ordinal": 0.65},
                },
            ),
        }

        summary = build_comparison_summary(results, f1_gate=VAL_F1_MACRO_GATE)
        assert summary["best_mode"] == "multiclass"
        assert summary["gate_passed"] is False
        assert "3.0" in summary["diagnostic_note"] or "4.0" in summary["diagnostic_note"]
        assert "2" in summary["diagnostic_note"]

        md = format_comparison_markdown(summary)
        assert "Abaixo do limiar" in md
        assert "0.0" in md and "4.0" in md
        assert "val_predictions_multiclass.csv" in md

    def test_build_comparison_summary_gate_exact_threshold_and_empty_guard(self) -> None:
        f1_map = {"0.0": 0.85, "0.5": 0.85, "1.0": 0.85, "2.0": 0.85, "3.0": 0.85, "4.0": 0.85}
        farms = {"1": {"count": 6, "accuracy": 0.85, "mae_ordinal": 0.15}}
        summary = build_comparison_summary(
            {
                "ordinal": self._mock_result(
                    "ordinal",
                    accuracy=0.85,
                    f1_macro=0.85,
                    mae_ordinal=0.15,
                    f1_per_class=f1_map,
                    per_farm=farms,
                )
            },
            f1_gate=VAL_F1_MACRO_GATE,
        )
        assert summary["gate_passed"] is True
        assert "Aprovado" in format_comparison_markdown(summary)

        with pytest.raises(ValueError):
            build_comparison_summary({})


class TestTestSplitIsolationGuard:
    @pytest.mark.parametrize(
        ("train_split", "val_split"),
        [
            ("train", "test"),
            ("test", "val"),
            ("test", "test"),
            ("val", "val"),
            ("train", "train"),
        ],
    )
    def test_ensure_no_test_split_rejects_invalid_splits(
        self, train_split: str, val_split: str
    ) -> None:
        with pytest.raises(ValueError, match="RNF02|test|train|val"):
            _ensure_no_test_split(train_split, val_split)

    def test_train_and_compare_block_test_split_before_io_or_mlflow(self, tmp_path: Path) -> None:
        mlruns_dir = tmp_path / "mlruns_blocked"
        missing_dir = tmp_path / "nao_existe"

        with pytest.raises(ValueError, match="RNF02|test"):
            train_and_validate(
                TrainConfig(
                    fbsi_dir=missing_dir,
                    splits_dir=missing_dir,
                    tracking_uri=mlruns_dir.resolve().as_uri(),
                    val_split="test",
                )
            )
        assert not mlruns_dir.exists()

        with pytest.raises(ValueError, match="RNF02|test"):
            compare_approaches(
                fbsi_dir=missing_dir,
                splits_dir=missing_dir,
                tracking_uri=mlruns_dir.resolve().as_uri(),
                val_split="test",
            )
        assert not mlruns_dir.exists()

        with pytest.raises(ValueError, match="RNF02|test"):
            main(
                [
                    "--fbsi-dir",
                    str(missing_dir),
                    "--splits-dir",
                    str(missing_dir),
                    "--val-split",
                    "test",
                ]
            )

        for flag in ("--eval-split", "--train-split"):
            with pytest.raises(ValueError, match="RNF02|test"):
                main(
                    [
                        "--fbsi-dir",
                        str(missing_dir),
                        "--splits-dir",
                        str(missing_dir),
                        flag,
                        "test",
                    ]
                )

    @pytest.mark.parametrize(
        "bad_kwargs",
        [
            {"mode": "invalid"},
            {"class_weights_mode": "invalid"},
            {"epochs": 0},
            {"batch_size": 0},
        ],
    )
    def test_train_and_validate_rejects_invalid_config(
        self, tmp_path: Path, bad_kwargs: dict[str, object]
    ) -> None:
        missing_dir = tmp_path / "nao_existe"
        with pytest.raises(ValueError):
            train_and_validate(
                TrainConfig(
                    fbsi_dir=missing_dir,
                    splits_dir=missing_dir,
                    **bad_kwargs,  # type: ignore[arg-type]
                )
            )

    def test_cli_arg_parser_defaults(self, tmp_path: Path) -> None:
        args = _build_arg_parser().parse_args(["--fbsi-dir", str(tmp_path)])
        assert args.fbsi_dir == tmp_path
        assert args.mode == "compare"
        assert args.backbone == "resnet50"
        assert args.no_pretrained is False
        assert args.image_size == 224
        assert args.epochs == 30
        assert args.batch_size == 32
        assert args.lr == pytest.approx(3e-4)
        assert args.backbone_lr is None
        assert args.class_weights == "balanced"
        assert args.seed == 42
        assert args.train_split == "train"
        assert args.val_split == "val"


class TestTrainAndCompareSmoke:
    def test_compare_approaches_one_epoch_cpu_smoke(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        fbsi_dir, splits_dir = _build_synthetic_train_val_dataset(tmp_path)
        checkpoints_dir = tmp_path / "checkpoints" / "modulo_a"
        output_dir = tmp_path / "outputs" / "modulo_a"
        mlruns_dir = tmp_path / "mlruns"
        tracking_uri = mlruns_dir.resolve().as_uri()

        summary = compare_approaches(
            fbsi_dir=fbsi_dir,
            splits_dir=splits_dir,
            backbone="resnet18",
            pretrained=False,
            image_size=64,
            epochs=1,
            batch_size=4,
            lr=1e-3,
            seed=42,
            checkpoints_dir=checkpoints_dir,
            output_dir=output_dir,
            tracking_uri=tracking_uri,
            device="cpu",
        )

        assert set(summary["models"].keys()) == {"multiclass", "ordinal"}
        assert summary["best_mode"] in {"multiclass", "ordinal"}
        assert summary["gate_threshold"] == pytest.approx(VAL_F1_MACRO_GATE)

        # Checkpoints salvos fora do MLflow e carregáveis offline
        for mode in ("multiclass", "ordinal"):
            model_info = summary["models"][mode]
            ckpt_path = Path(model_info["checkpoint_path"])
            assert ckpt_path.is_file()
            assert checkpoints_dir in ckpt_path.parents

            loaded_model, metadata = load_bunk_score_checkpoint(ckpt_path, device="cpu")
            assert loaded_model.backbone_name == "resnet18"
            assert loaded_model.mode == mode
            assert metadata["seed"] == 42
            assert metadata["best_epoch"] == 1

            # Predições CSV de validação com contrato exato (ADR-0007)
            pred_csv = Path(model_info["predictions_csv_path"])
            assert pred_csv == output_dir / f"val_predictions_{mode}.csv"
            assert pred_csv.is_file()
            pred_df = pd.read_csv(pred_csv)
            assert tuple(pred_df.columns) == PREDICTIONS_CSV_COLUMNS
            assert len(pred_df) == 12
            prob_cols = [c for c in PREDICTIONS_CSV_COLUMNS if c.startswith("prob_")]
            prob_sums = pred_df[prob_cols].sum(axis=1)
            assert all(abs(s - 1.0) < 1e-4 for s in prob_sums)
            assert bool(((pred_df["confidence"] >= 0.0) & (pred_df["confidence"] <= 1.0)).all())

        # ZERO arquivos .pt/.pth dentro de mlruns/
        weight_artifacts = list(mlruns_dir.rglob("*.pt")) + list(mlruns_dir.rglob("*.pth"))
        assert weight_artifacts == []

        # Verifica registro no MLflow
        mlflow.set_tracking_uri(tracking_uri)
        runs_df = mlflow.search_runs(experiment_names=["modulo-a-cocho"])
        assert len(runs_df) == 2
        assert set(runs_df["tags.mode"].tolist()) == {"multiclass", "ordinal"}
        assert set(runs_df["tags.backbone"].tolist()) == {"resnet18"}
        assert set(runs_df["tags.split"].tolist()) == {"val"}
        for metric_col in (
            "metrics.train_loss",
            "metrics.val_loss",
            "metrics.val_accuracy",
            "metrics.val_f1_macro",
            "metrics.val_mae_ordinal",
        ):
            assert metric_col in runs_df.columns
            assert runs_df[metric_col].notna().all()

        # Artefatos comparativos JSON + Markdown
        json_path = output_dir / "validation_comparison.json"
        md_path = output_dir / "validation_comparison.md"
        assert json_path.is_file()
        assert md_path.is_file()
        loaded_summary = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded_summary["best_mode"] == summary["best_mode"]
        md_text = md_path.read_text(encoding="utf-8")
        assert "multiclass" in md_text and "ordinal" in md_text

    def test_cli_single_mode_with_differential_lr_and_no_class_weights(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        fbsi_dir, splits_dir = _build_synthetic_train_val_dataset(tmp_path)
        checkpoints_dir = tmp_path / "cli_ckpts"
        output_dir = tmp_path / "cli_out"
        mlruns_dir = tmp_path / "cli_mlruns"

        exit_code = main(
            [
                "--fbsi-dir",
                str(fbsi_dir),
                "--splits-dir",
                str(splits_dir),
                "--mode",
                "multiclass",
                "--backbone",
                "resnet18",
                "--no-pretrained",
                "--image-size",
                "64",
                "--epochs",
                "1",
                "--batch-size",
                "4",
                "--lr",
                "1e-3",
                "--backbone-lr",
                "1e-4",
                "--class-weights",
                "none",
                "--seed",
                "7",
                "--checkpoints-dir",
                str(checkpoints_dir),
                "--output-dir",
                str(output_dir),
                "--tracking-uri",
                mlruns_dir.resolve().as_uri(),
                "--device",
                "cpu",
            ]
        )

        assert exit_code == 0
        assert (output_dir / "val_predictions_multiclass.csv").is_file()
        assert list(checkpoints_dir.glob("*.pt"))
        assert list(mlruns_dir.rglob("*.pt")) == []
