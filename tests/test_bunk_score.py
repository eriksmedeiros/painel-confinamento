"""Testes unitários do Módulo A — Leitura de Cocho (Escala SDSU)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest
import torch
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
