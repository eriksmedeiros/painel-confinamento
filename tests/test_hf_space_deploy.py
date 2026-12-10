"""Testes TDD do empacotamento CPU-only para Hugging Face Spaces e exceção no .gitignore."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from app.simulated_day import CANONICAL_BEHAVIORS, load_cvb_test_split, load_fbsi_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = REPO_ROOT / "data" / "splits"


def _make_module_b_row(
    *,
    clip_id: str,
    track_id: int,
    window_idx: int,
    start_frame_idx: int,
    end_frame_idx: int,
    dominant: str,
) -> dict[str, object]:
    """Cria uma linha válida conforme ADR-0013 para testes do empacotador."""
    true_behavior = dominant if dominant in CANONICAL_BEHAVIORS else "other"
    probs = {behavior: 0.0 for behavior in CANONICAL_BEHAVIORS}
    if true_behavior == "grazing":
        probs["grazing"] = 0.85
        probs["drinking"] = 0.05
        probs["ruminating-standing"] = 0.10
    elif true_behavior in ("ruminating-lying", "ruminating-standing"):
        probs[true_behavior] = 0.80
        probs["grazing"] = 0.10
        probs["drinking"] = 0.10
    else:
        probs["resting-lying"] = 0.75
        probs["grazing"] = 0.10
        probs["ruminating-lying"] = 0.15

    pred_behavior = max(CANONICAL_BEHAVIORS, key=lambda b: probs[b])
    row: dict[str, object] = {
        "clip_id": clip_id,
        "track_id": track_id,
        "window_idx": window_idx,
        "start_frame_idx": start_frame_idx,
        "end_frame_idx": end_frame_idx,
        "valid_frames": 25,
        "true_behavior": true_behavior,
        "pred_behavior": pred_behavior,
        "confidence": probs[pred_behavior],
    }
    for behavior in CANONICAL_BEHAVIORS:
        row[f"prob_{behavior}"] = probs[behavior]
    return row


def _create_frozen_bundle(
    bundle_dir: Path,
    *,
    include_manifest: bool = True,
) -> tuple[Path, Path]:
    """Gera pacote congelado sintético estritamente a partir de fbsi_test.csv e cvb_test.csv."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    fbsi_test = load_fbsi_test_split(SPLITS_DIR)
    cvb_test = load_cvb_test_split(SPLITS_DIR)

    module_a_rows: list[dict[str, object]] = []
    for _, row in fbsi_test.iterrows():
        score = float(row["score"])
        prob_cols = {
            f"prob_{s:.1f}": (0.90 if s == score else 0.02) for s in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
        }
        module_a_rows.append(
            {
                "name_id": str(row["name_id"]),
                "farm": int(row["farm"]),
                "true_score": score,
                "pred_score": score,
                "confidence": 0.90,
                **prob_cols,
            }
        )
    module_a_csv = bundle_dir / "test_predictions_module_a.csv"
    pd.DataFrame(module_a_rows).to_csv(module_a_csv, index=False)

    module_b_rows: list[dict[str, object]] = []
    for idx, row in cvb_test.iterrows():
        clip_id = str(row["clip_id"])
        dominant = str(row["dominant_behavior"])
        track_id = -1 if idx % 5 == 0 else 1
        module_b_rows.append(
            _make_module_b_row(
                clip_id=clip_id,
                track_id=track_id,
                window_idx=0,
                start_frame_idx=0,
                end_frame_idx=144,
                dominant=dominant,
            )
        )
        module_b_rows.append(
            _make_module_b_row(
                clip_id=clip_id,
                track_id=track_id,
                window_idx=1,
                start_frame_idx=60,
                end_frame_idx=204,
                dominant=dominant,
            )
        )
    module_b_parquet = bundle_dir / "test_predictions_module_b.parquet"
    pd.DataFrame(module_b_rows).to_parquet(module_b_parquet, index=False)

    if include_manifest:
        manifest_payload = {
            "schema_version": "1.0",
            "module_a": {
                "model_name": "multiclass",
                "selected_on_val": True,
                "predictions_filename": "test_predictions_module_a.csv",
            },
            "module_b": {
                "model_name": "lstm",
                "selected_on_val": True,
                "predictions_filename": "test_predictions_module_b.parquet",
            },
        }
        (bundle_dir / "bundle_manifest.json").write_text(
            json.dumps(manifest_payload, indent=2) + "\n",
            encoding="utf-8",
        )

    return module_a_csv, module_b_parquet


# ---------------------------------------------------------------------------
# 1. Exceção cirúrgica no .gitignore (ADR-0016)
# ---------------------------------------------------------------------------


def test_gitignore_surgical_exception_for_panel_bundle_parquet() -> None:
    """Permite apenas test_predictions_module_b.parquet e mantém demais artefatos ignorados."""
    gitignore_lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "*.parquet" in gitignore_lines
    assert "openspec/" in gitignore_lines
    assert "materiais-aulas" in gitignore_lines
    assert "dados/" in gitignore_lines
    assert "dist/" in gitignore_lines

    parquet_idx = gitignore_lines.index("*.parquet")
    exception_rule = "!outputs/panel_test_bundle/test_predictions_module_b.parquet"
    assert gitignore_lines[parquet_idx + 1] == exception_rule

    allowed_check = subprocess.run(
        ["git", "check-ignore", "outputs/panel_test_bundle/test_predictions_module_b.parquet"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert allowed_check.returncode == 1, (
        "test_predictions_module_b.parquet ainda está sendo ignorado pelo Git: "
        f"{allowed_check.stdout}"
    )

    must_ignore = (
        "outputs/panel_test_bundle/other.parquet",
        "outputs/other.parquet",
        "data/features/test_tracks.parquet",
        "artifacts/sample.npy",
        "checkpoints/model.pt",
        "checkpoints/model.pth",
        "dados/FBSI_dataset/sample.jpg",
        "dist/hf_space/app.py",
    )
    for rel_path in must_ignore:
        proc = subprocess.run(
            ["git", "check-ignore", rel_path],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{rel_path} deveria permanecer ignorado no .gitignore"


# ---------------------------------------------------------------------------
# 2. Montagem do bundle CPU-only para Hugging Face Spaces (ADR-0017)
# ---------------------------------------------------------------------------


def test_build_hf_space_bundle_structure_frontmatter_and_cpu_requirements(tmp_path: Path) -> None:
    """Gera pacote autocontido CPU-only com frontmatter Spaces, dependências e código mínimo."""
    from deploy.build_hf_space import build_hf_space_bundle

    bundle_dir = tmp_path / "panel_test_bundle"
    _create_frozen_bundle(bundle_dir, include_manifest=True)

    space_dir = tmp_path / "dist" / "hf_space"
    space_dir.mkdir(parents=True)
    stale_file = space_dir / "stale_artifact.txt"
    stale_file.write_text("stale", encoding="utf-8")

    result = build_hf_space_bundle(
        output_dir=space_dir,
        splits_dir=SPLITS_DIR,
        bundle_dir=bundle_dir,
        sdk_version="6.33.0",
    )
    assert Path(result["output_dir"]) == space_dir
    assert not stale_file.exists(), "Arquivos obsoletos deveriam ser removidos ao reconstruir."

    expected_files = (
        "README.md",
        "requirements.txt",
        "app.py",
        "app/__init__.py",
        "app/alerts.py",
        "app/simulated_day.py",
        "app/dashboard.py",
        "app/app.py",
        "models/__init__.py",
        "models/bunk_action.py",
        "data/splits/fbsi_test.csv",
        "data/splits/cvb_test.csv",
        "outputs/panel_test_bundle/test_predictions_module_a.csv",
        "outputs/panel_test_bundle/test_predictions_module_b.parquet",
        "outputs/panel_test_bundle/bundle_manifest.json",
    )
    for rel_path in expected_files:
        assert (space_dir / rel_path).is_file(), f"Arquivo ausente no Space bundle: {rel_path}"

    forbidden_paths = (
        "train",
        "data/splits/fbsi_train.csv",
        "data/splits/fbsi_val.csv",
        "data/splits/cvb_train.csv",
        "data/splits/cvb_val.csv",
        "models/bunk_score.py",
        "models/behavior_temporal.py",
    )
    for rel_path in forbidden_paths:
        assert not (space_dir / rel_path).exists(), f"Artefato indevido copiado: {rel_path}"

    assert list(space_dir.rglob("__pycache__")) == []
    assert list(space_dir.rglob("*.pyc")) == []

    readme_text = (space_dir / "README.md").read_text(encoding="utf-8")
    assert readme_text.startswith("---\n")
    assert "title: Painel Diário do Confinamento" in readme_text
    assert "emoji: 🐄" in readme_text
    assert "sdk: gradio" in readme_text
    assert 'sdk_version: "6.33.0"' in readme_text
    assert "app_file: app.py" in readme_text
    assert 'python_version: "3.11"' in readme_text
    assert "license: mit" in readme_text
    assert "pinned: false" in readme_text
    assert "RNF06" in readme_text
    assert "FBSI" in readme_text and "CC BY 4.0" in readme_text
    assert "CVB" in readme_text and "CC BY-NC-SA 4.0" in readme_text
    assert "MIT" in readme_text

    req_text = (space_dir / "requirements.txt").read_text(encoding="utf-8")
    req_lines = [line.strip() for line in req_text.splitlines() if line.strip()]
    assert req_lines == [
        "gradio>=6.0,<7",
        "numpy>=2.0,<3",
        "pandas>=2.2,<4",
        "pyarrow>=18.0,<27",
    ]
    for banned in ("torch", "torchvision", "timm", "ultralytics", "mlflow", "pytest", "ruff"):
        assert banned not in req_text.lower()

    models_init_text = (space_dir / "models" / "__init__.py").read_text(encoding="utf-8")
    for banned in ("torch", "timm", "ultralytics", "mlflow"):
        assert banned not in models_init_text


def test_build_hf_space_bundle_refuses_missing_or_invalid_frozen_bundle_by_default(
    tmp_path: Path,
) -> None:
    """Sem --allow-demo-fallback, recusa montar pacote ausente, parcial ou com vazamento."""
    from deploy.build_hf_space import build_hf_space_bundle

    # 1. Diretório de bundle ausente -> FileNotFoundError antes de criar output_dir
    absent_space_dir = tmp_path / "space_absent"
    with pytest.raises(FileNotFoundError):
        build_hf_space_bundle(
            output_dir=absent_space_dir,
            splits_dir=SPLITS_DIR,
            bundle_dir=tmp_path / "missing_bundle",
        )
    assert not absent_space_dir.exists()

    # 2. Pacote parcial (apenas CSV sem Parquet) -> FileNotFoundError antes de criar output_dir
    partial_bundle = tmp_path / "partial_bundle"
    module_a_csv, module_b_parquet = _create_frozen_bundle(partial_bundle, include_manifest=False)
    module_b_parquet.unlink()
    partial_space_dir = tmp_path / "space_partial"
    with pytest.raises(FileNotFoundError):
        build_hf_space_bundle(
            output_dir=partial_space_dir,
            splits_dir=SPLITS_DIR,
            bundle_dir=partial_bundle,
        )
    assert not partial_space_dir.exists()

    # 3. Vazamento de train em test_predictions_module_a.csv -> ValueError antes de criar output_dir
    leaked_bundle = tmp_path / "leaked_bundle"
    leaked_a_csv, _ = _create_frozen_bundle(leaked_bundle, include_manifest=False)
    fbsi_train_id = pd.read_csv(SPLITS_DIR / "fbsi_train.csv", dtype=str)["name_id"].iloc[0]
    leaked_df = pd.read_csv(leaked_a_csv, dtype={"name_id": str})
    leaked_df.loc[0, "name_id"] = fbsi_train_id
    leaked_df.to_csv(leaked_a_csv, index=False)

    leaked_space_dir = tmp_path / "space_leaked"
    with pytest.raises(ValueError, match="test-only"):
        build_hf_space_bundle(
            output_dir=leaked_space_dir,
            splits_dir=SPLITS_DIR,
            bundle_dir=leaked_bundle,
        )
    assert not leaked_space_dir.exists()

    # 4. sdk_version fora da faixa 6.x -> ValueError antes de criar output_dir
    valid_bundle = tmp_path / "valid_bundle"
    _create_frozen_bundle(valid_bundle, include_manifest=False)
    bad_sdk_dir = tmp_path / "space_bad_sdk"
    with pytest.raises(ValueError, match="6\\."):
        build_hf_space_bundle(
            output_dir=bad_sdk_dir,
            splits_dir=SPLITS_DIR,
            bundle_dir=valid_bundle,
            sdk_version="5.0.0",
        )
    assert not bad_sdk_dir.exists()


def test_build_hf_space_bundle_allows_demo_fallback_only_when_explicit(tmp_path: Path) -> None:
    """Modo demo só empacota e verifica quando allow_demo_fallback=True é explícito."""
    from deploy.build_hf_space import build_hf_space_bundle, verify_hf_space_bundle

    space_dir = tmp_path / "space_demo"
    build_hf_space_bundle(
        output_dir=space_dir,
        splits_dir=SPLITS_DIR,
        bundle_dir=tmp_path / "absent_bundle",
        allow_demo_fallback=True,
    )
    assert (space_dir / "app.py").is_file()
    assert not (
        space_dir / "outputs" / "panel_test_bundle" / "test_predictions_module_a.csv"
    ).exists()

    with pytest.raises((FileNotFoundError, ValueError)):
        verify_hf_space_bundle(space_dir, allow_demo_fallback=False)

    report = verify_hf_space_bundle(space_dir, allow_demo_fallback=True)
    assert report["status"] == "ok"
    assert report["data_origin"] == "demo_test_metadata"
    assert report["loaded_forbidden_modules"] == []
    assert report["rnf06_notice_present"] is True


# ---------------------------------------------------------------------------
# 3. Verificador isolado em CPU (verify_hf_space_bundle) e entrypoint raiz
# ---------------------------------------------------------------------------


def test_verify_hf_space_bundle_isolated_cpu_frozen_mode(tmp_path: Path) -> None:
    """Verifica pacote congelado em subprocesso isolado sem torch/timm/ultralytics/mlflow."""
    from deploy.build_hf_space import build_hf_space_bundle, verify_hf_space_bundle

    bundle_dir = tmp_path / "panel_test_bundle"
    _create_frozen_bundle(bundle_dir, include_manifest=True)

    space_dir = tmp_path / "hf_space"
    build_hf_space_bundle(
        output_dir=space_dir,
        splits_dir=SPLITS_DIR,
        bundle_dir=bundle_dir,
    )

    report = verify_hf_space_bundle(space_dir)
    assert report["status"] == "ok"
    assert report["data_origin"] == "frozen_test_predictions"
    assert report["loaded_forbidden_modules"] == []
    assert report["rnf06_notice_present"] is True
    assert report["num_lots"] == 4
    assert report["frontmatter"]["sdk"] == "gradio"
    assert report["frontmatter"]["app_file"] == "app.py"
    assert report["frontmatter"]["python_version"] == "3.11"
    assert report["frontmatter"]["license"] == "mit"
    assert str(report["frontmatter"]["sdk_version"]).startswith("6.")

    # Prova independente carregando o entrypoint raiz app.py fora da raiz do repositório
    probe_code = (
        "import importlib.util, json, sys; "
        "from pathlib import Path; "
        "import gradio as gr; "
        "space_root = Path.cwd().resolve(); "
        "spec = importlib.util.spec_from_file_location('hf_space_app', space_root / 'app.py'); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "assert isinstance(mod.demo, gr.Blocks); "
        "import app.dashboard as dash; "
        "assert Path(dash.__file__).resolve().is_relative_to(space_root); "
        "forbidden = ('torch', 'torchvision', 'timm', 'ultralytics', 'mlflow'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "markdowns = [str(c.value) for c in mod.demo.blocks.values() "
        "if isinstance(c, gr.Markdown) and c.value]; "
        "print(json.dumps({'loaded': loaded, 'markdowns': markdowns}))"
    )
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONPATH", "PAINEL_MODULE_A_TEST_CSV", "PAINEL_MODULE_B_TEST_PARQUET"}
    }
    clean_env["PYTHONPATH"] = str(space_dir)
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(space_dir),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip())
    assert payload["loaded"] == []
    assert any(
        "RNF06" in text
        and "dia simulado" in text.lower()
        and "FBSI" in text
        and "CVB" in text
        and "frozen_test_predictions" in text
        for text in payload["markdowns"]
    )


def test_verify_hf_space_bundle_ignores_host_override_env_vars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """verify_hf_space_bundle isola overrides de ambiente do host ao sondar o Space."""
    from deploy.build_hf_space import build_hf_space_bundle, verify_hf_space_bundle

    bundle_dir = tmp_path / "panel_test_bundle"
    _create_frozen_bundle(bundle_dir, include_manifest=True)

    space_dir = tmp_path / "hf_space"
    build_hf_space_bundle(
        output_dir=space_dir,
        splits_dir=SPLITS_DIR,
        bundle_dir=bundle_dir,
    )

    monkeypatch.setenv("PAINEL_MODULE_A_TEST_CSV", "/nonexistent/override.csv")
    monkeypatch.setenv("PAINEL_MODULE_B_TEST_PARQUET", "/nonexistent/override.parquet")

    report = verify_hf_space_bundle(space_dir)
    assert report["status"] == "ok"
    assert report["data_origin"] == "frozen_test_predictions"
    assert report["num_lots"] == 4


def test_verify_hf_space_bundle_rejects_tampered_requirements_frontmatter_or_heavy_import(
    tmp_path: Path,
) -> None:
    """verify_hf_space_bundle falha diante de dependências GPU, frontmatter inválido ou torch."""
    from deploy.build_hf_space import build_hf_space_bundle, verify_hf_space_bundle

    bundle_dir = tmp_path / "panel_test_bundle"
    _create_frozen_bundle(bundle_dir, include_manifest=True)

    # 1. Dependência GPU injetada em requirements.txt
    space_req = tmp_path / "space_bad_req"
    build_hf_space_bundle(output_dir=space_req, splits_dir=SPLITS_DIR, bundle_dir=bundle_dir)
    (space_req / "requirements.txt").write_text(
        "gradio>=6.0,<7\nnumpy>=2.0,<3\npandas>=2.2,<4\npyarrow>=18.0,<27\ntorch>=2.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="torch"):
        verify_hf_space_bundle(space_req)

    # 2. Frontmatter com python_version sem aspas ou sdk_version fora de 6.x
    space_yaml = tmp_path / "space_bad_yaml"
    build_hf_space_bundle(output_dir=space_yaml, splits_dir=SPLITS_DIR, bundle_dir=bundle_dir)
    readme_text = (space_yaml / "README.md").read_text(encoding="utf-8")
    (space_yaml / "README.md").write_text(
        readme_text.replace('python_version: "3.11"', "python_version: 3.11"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="python_version"):
        verify_hf_space_bundle(space_yaml)

    # 3. Import pesado injetado em models/__init__.py
    space_heavy = tmp_path / "space_heavy_import"
    build_hf_space_bundle(output_dir=space_heavy, splits_dir=SPLITS_DIR, bundle_dir=bundle_dir)
    (space_heavy / "models" / "__init__.py").write_text("import torch\n", encoding="utf-8")
    with pytest.raises((RuntimeError, ValueError), match="torch"):
        verify_hf_space_bundle(space_heavy)


# ---------------------------------------------------------------------------
# 4. Interface CLI (python -m deploy.build_hf_space)
# ---------------------------------------------------------------------------


def test_cli_build_and_verify_exit_codes(tmp_path: Path) -> None:
    """CLI retorna código 0 com pacote congelado válido e código != 0 sem pacote."""
    bundle_dir = tmp_path / "panel_test_bundle"
    _create_frozen_bundle(bundle_dir, include_manifest=True)
    space_dir = tmp_path / "cli_space"

    build_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "deploy.build_hf_space",
            "--output-dir",
            str(space_dir),
            "--splits-dir",
            str(SPLITS_DIR),
            "--bundle-dir",
            str(bundle_dir),
            "--verify",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_proc.returncode == 0, f"stderr:\n{build_proc.stderr}\nstdout:\n{build_proc.stdout}"
    build_proc.stdout.encode("cp1252")

    verify_only_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "deploy.build_hf_space",
            "--output-dir",
            str(space_dir),
            "--verify-only",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_only_proc.returncode == 0, f"stderr:\n{verify_only_proc.stderr}"

    missing_space_dir = tmp_path / "cli_missing_space"
    fail_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "deploy.build_hf_space",
            "--output-dir",
            str(missing_space_dir),
            "--splits-dir",
            str(SPLITS_DIR),
            "--bundle-dir",
            str(tmp_path / "absent_bundle"),
            "--verify",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_proc.returncode != 0
    assert not missing_space_dir.exists()


def test_import_deploy_module_is_importable_lightweight() -> None:
    """Garante que importlib encontra deploy.build_hf_space após implementação."""
    assert importlib.util.find_spec("deploy.build_hf_space") is not None
