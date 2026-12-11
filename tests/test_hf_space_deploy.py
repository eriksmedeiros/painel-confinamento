"""Testes TDD do empacotamento CPU-only para Hugging Face Spaces e exceção no .gitignore."""

from __future__ import annotations

import importlib.util
import json
import os
import re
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


# ---------------------------------------------------------------------------
# 5. Exportação e verificação Static Space (sdk: static / app_file: index.html)
# ---------------------------------------------------------------------------


def _extract_embedded_static_json(html_text: str) -> dict[str, object]:
    import re

    match = re.search(
        r'<script[^>]*\bid=["\']simulated-day-data["\'][^>]*>(.*?)</script>',
        html_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    assert match is not None, "Script #simulated-day-data não encontrado em index.html."
    return json.loads(match.group(1))


def test_build_hf_static_space_bundle_structure_frontmatter_and_embedded_json(
    tmp_path: Path,
) -> None:
    """Gera bundle estático autocontido com README sdk:static, simulated_day.json e index.html."""
    from deploy.build_hf_space import build_hf_static_space_bundle

    bundle_dir = tmp_path / "panel_test_bundle"
    _create_frozen_bundle(bundle_dir, include_manifest=True)

    space_dir = tmp_path / "dist" / "hf_space_static"
    space_dir.mkdir(parents=True)
    stale_file = space_dir / "stale_artifact.txt"
    stale_file.write_text("stale", encoding="utf-8")

    result = build_hf_static_space_bundle(
        space_dir,
        splits_dir=SPLITS_DIR,
        bundle_dir=bundle_dir,
        seed=42,
    )
    assert Path(result["output_dir"]) == space_dir
    assert result["sdk"] == "static"
    assert result["data_origin"] == "frozen_test_predictions"
    assert result["num_lots"] == 4
    assert result["has_bundle_manifest"] is True
    assert not stale_file.exists(), "Arquivos obsoletos deveriam ser removidos ao reconstruir."

    for rel_path in (
        "README.md",
        "index.html",
        "simulated_day.json",
        "outputs/panel_test_bundle/bundle_manifest.json",
    ):
        assert (space_dir / rel_path).is_file(), f"Arquivo ausente no Static Space: {rel_path}"

    for gradio_only in ("app.py", "requirements.txt"):
        assert not (space_dir / gradio_only).exists(), (
            f"Artefato exclusivo de Gradio não deve existir no Static Space: {gradio_only}"
        )

    readme_text = (space_dir / "README.md").read_text(encoding="utf-8")
    assert readme_text.startswith("---\n")
    assert "title: Painel Diário do Confinamento" in readme_text
    assert "emoji: 🐄" in readme_text
    assert "colorFrom: green" in readme_text
    assert "colorTo: yellow" in readme_text
    assert "sdk: static" in readme_text
    assert "app_file: index.html" in readme_text
    assert "license: mit" in readme_text
    assert "pinned: false" in readme_text
    assert "RNF06" in readme_text
    assert "FBSI" in readme_text and "CC BY 4.0" in readme_text
    assert "CVB" in readme_text and "CC BY-NC-SA 4.0" in readme_text
    assert "MIT" in readme_text

    sim_json = json.loads((space_dir / "simulated_day.json").read_text(encoding="utf-8"))
    assert sim_json["schema_version"] == "1.0"
    assert sim_json["data_origin"] == "frozen_test_predictions"
    assert sim_json["seed"] == 42
    assert len(sim_json["lots"]) == 4
    assert len(sim_json["overview_rows"]) == 4
    assert "RNF06" in sim_json["notice"]["banner_markdown"]
    assert sim_json["provenance"]["bundle_manifest"]["module_a"]["model_name"] == "multiclass"
    assert sim_json["provenance"]["bundle_manifest"]["module_b"]["model_name"] == "lstm"

    first_lot = sim_json["lots"][0]
    assert len(first_lot["bunk_readings"]) == 3
    assert [r["feeding_time"] for r in first_lot["bunk_readings"]] == ["07:00", "13:00", "18:00"]
    assert len(first_lot["hourly_activities"]) == 8
    for hour in first_lot["hourly_activities"]:
        for key in ("feeding_minutes", "drinking_minutes", "ruminating_minutes", "resting_minutes"):
            assert 0.0 <= hour[key] <= 60.0

    html_text = (space_dir / "index.html").read_text(encoding="utf-8")
    embedded = _extract_embedded_static_json(html_text)
    assert embedded == sim_json

    lower_html = html_text.lower()
    assert "<script" in lower_html
    assert 'src="http' not in lower_html and "src='http" not in lower_html
    assert "rnf06" in lower_html
    assert "dia simulado" in lower_html
    assert "fbsi" in lower_html
    assert "cvb" in lower_html
    assert "frozen_test_predictions" in html_text
    assert "multiclass" in html_text
    assert "lstm" in html_text
    assert "CC BY 4.0" in html_text
    assert "CC BY-NC-SA 4.0" in html_text
    assert "MIT" in html_text


def test_static_payload_carries_display_labels(tmp_path: Path) -> None:
    """JSON do Static Space ganha rótulos de exibição aditivos vindos dos helpers Python."""
    from app.dashboard import SIMULATION_NOTICE_SHORT, action_label
    from deploy.build_hf_space import build_hf_static_space_bundle

    bundle_dir = tmp_path / "panel_test_bundle"
    _create_frozen_bundle(bundle_dir, include_manifest=True)
    space_dir = tmp_path / "static_labels"
    build_hf_static_space_bundle(space_dir, splits_dir=SPLITS_DIR, bundle_dir=bundle_dir)
    sim_json = json.loads((space_dir / "simulated_day.json").read_text(encoding="utf-8"))

    assert sim_json["notice"]["short_text"] == SIMULATION_NOTICE_SHORT
    assert "rnf06_text" in sim_json["notice"]
    statuses = {"Tudo certo", "Atenção", "Crítico"}
    for lot in sim_json["lots"]:
        summary = lot["summary"]
        assert summary["status_label"] in statuses
        assert summary["action_label"] == action_label(summary["predominant_action"])
        for reading in lot["bunk_readings"]:
            assert reading["action_label"] == action_label(reading["action"])
        for alert in lot["alerts"]:
            assert alert["status_label"] in {"Atenção", "Crítico"}
            assert "rule_id" in alert
    assert [lot["summary"]["status_label"] for lot in sim_json["lots"]] == [
        "Tudo certo",
        "Crítico",
        "Atenção",
        "Atenção",
    ]


def _visible_static_markup(html_text: str) -> str:
    without_scripts = re.sub(r"<script\b.*?</script>", "", html_text, flags=re.DOTALL)
    without_style = re.sub(r"<style\b.*?</style>", "", without_scripts, flags=re.DOTALL)
    return re.sub(r"<details\b.*?</details>", "", without_style, flags=re.DOTALL)


def test_static_index_visible_ui_is_plain_and_progressive(tmp_path: Path) -> None:
    """Vista principal sem jargão; detalhes técnicos recolhidos guardam rastreabilidade."""
    from app.dashboard import SIMULATION_NOTICE_SHORT
    from deploy.build_hf_space import build_hf_static_space_bundle, verify_hf_static_space_bundle

    bundle_dir = tmp_path / "panel_test_bundle"
    _create_frozen_bundle(bundle_dir, include_manifest=True)
    space_dir = tmp_path / "static_ui"
    build_hf_static_space_bundle(space_dir, splits_dir=SPLITS_DIR, bundle_dir=bundle_dir)
    html_text = (space_dir / "index.html").read_text(encoding="utf-8")
    visible = _visible_static_markup(html_text)

    for jargon in ("RNF", "<code", "frozen_test_predictions", "SHA-256", "schema_version", "SDSU"):
        assert jargon not in visible, f"Jargão visível fora dos detalhes técnicos: {jargon}"

    banner = re.search(
        r'<section id="rnf06-notice-banner"[^>]*>(.*?)</section>', visible, flags=re.DOTALL
    )
    assert banner is not None
    assert SIMULATION_NOTICE_SHORT in banner.group(1)
    assert "CC BY 4.0" in visible and "CC BY-NC-SA 4.0" in visible and "MIT" in visible

    details = re.search(
        r'<details id="technical-details"[^>]*>(.*?)</details>', html_text, flags=re.DOTALL
    )
    assert details is not None
    assert '<details id="technical-details" open' not in html_text
    for trace in ("dia simulado", "conjunto de teste", "FBSI", "CVB", "LSTM"):
        assert trace in details.group(1)

    style = re.search(r"<style>(.*?)</style>", html_text, flags=re.DOTALL).group(1)
    assert "text-transform: uppercase" not in style
    assert "min-width: 640px" not in style
    assert "prefers-reduced-motion" in style
    assert ":focus-visible" in style
    assert ".container > *, .tech > * { min-width: 0; }" in style

    script = html_text.split('<script id="simulated-day-data"')[1].split("</script>", 1)[1]
    for smell in ("alert.rule_id", '"Alim "', "(grazing)", "(drinking)", "(ruminating)", "MÉDIA"):
        assert smell not in script, f"Texto de desenvolvedor no JS da vista: {smell}"
    assert "Intl.NumberFormat" in script
    assert "function updateTabs" in script
    assert script.count("kpi(") - script.count("function kpi(") == 3
    assert 'selectLot(btn.getAttribute("data-lot-id"), false)' not in script
    assert "status_label" in script and "action_label" in script

    head_html, marker, tail_html = html_text.partition('<script id="simulated-day-data"')
    (space_dir / "index.html").write_text(
        head_html.replace(SIMULATION_NOTICE_SHORT, "aviso removido") + marker + tail_html,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="faixa"):
        verify_hf_static_space_bundle(space_dir)


def test_build_hf_static_space_bundle_provenance_sha256_and_without_manifest(
    tmp_path: Path,
) -> None:
    """Inclui hashes SHA-256 no rodapé quando há manifesto e funciona também sem manifesto."""
    from deploy.build_hf_space import build_hf_static_space_bundle

    bundle_with_hashes = tmp_path / "bundle_hashes"
    _create_frozen_bundle(bundle_with_hashes, include_manifest=False)
    sha_a = "a" * 64
    sha_b = "b" * 64
    sha_yolo = "c" * 64
    manifest_payload = {
        "schema_version": "1.0",
        "module_a": {
            "model_name": "multiclass",
            "backbone": "resnet50",
            "checkpoint_sha256": sha_a,
            "predictions_filename": "test_predictions_module_a.csv",
        },
        "module_b": {
            "model_name": "lstm",
            "checkpoint_sha256": sha_b,
            "predictions_filename": "test_predictions_module_b.parquet",
            "yolo": {
                "weights_path": "yolo11n.pt",
                "checkpoint_sha256": sha_yolo,
            },
        },
    }
    (bundle_with_hashes / "bundle_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    space_hashes = tmp_path / "space_hashes"
    res_hashes = build_hf_static_space_bundle(
        space_hashes,
        splits_dir=SPLITS_DIR,
        bundle_dir=bundle_with_hashes,
    )
    assert res_hashes["has_bundle_manifest"] is True
    html_hashes = (space_hashes / "index.html").read_text(encoding="utf-8")
    embedded_hashes = json.dumps(_extract_embedded_static_json(html_hashes))
    markup_hashes = re.sub(r"<script\b.*?</script>", "", html_hashes, flags=re.DOTALL)
    for sha in (sha_a, sha_b, sha_yolo):
        assert sha in embedded_hashes
        assert sha not in markup_hashes

    bundle_no_manifest = tmp_path / "bundle_no_manifest"
    _create_frozen_bundle(bundle_no_manifest, include_manifest=False)
    space_no_manifest = tmp_path / "space_no_manifest"
    res_no_manifest = build_hf_static_space_bundle(
        space_no_manifest,
        splits_dir=SPLITS_DIR,
        bundle_dir=bundle_no_manifest,
    )
    assert res_no_manifest["has_bundle_manifest"] is False
    assert not (
        space_no_manifest / "outputs" / "panel_test_bundle" / "bundle_manifest.json"
    ).exists()
    sim_no_manifest = json.loads(
        (space_no_manifest / "simulated_day.json").read_text(encoding="utf-8")
    )
    assert sim_no_manifest["provenance"]["bundle_manifest"] is None


def test_build_hf_static_space_bundle_refuses_missing_or_invalid_frozen_bundle_by_default(
    tmp_path: Path,
) -> None:
    """Sem allow_demo_fallback=True, static bundle recusa pacote ausente, parcial ou vazado."""
    from deploy.build_hf_space import build_hf_static_space_bundle

    absent_space = tmp_path / "static_absent"
    with pytest.raises(FileNotFoundError):
        build_hf_static_space_bundle(
            absent_space,
            splits_dir=SPLITS_DIR,
            bundle_dir=tmp_path / "missing_bundle",
        )
    assert not absent_space.exists()

    partial_bundle = tmp_path / "partial_bundle"
    _, module_b_parquet = _create_frozen_bundle(partial_bundle, include_manifest=False)
    module_b_parquet.unlink()
    partial_space = tmp_path / "static_partial"
    with pytest.raises(FileNotFoundError):
        build_hf_static_space_bundle(
            partial_space,
            splits_dir=SPLITS_DIR,
            bundle_dir=partial_bundle,
        )
    assert not partial_space.exists()

    leaked_bundle = tmp_path / "leaked_bundle"
    leaked_a_csv, _ = _create_frozen_bundle(leaked_bundle, include_manifest=False)
    fbsi_train_id = pd.read_csv(SPLITS_DIR / "fbsi_train.csv", dtype=str)["name_id"].iloc[0]
    leaked_df = pd.read_csv(leaked_a_csv, dtype={"name_id": str})
    leaked_df.loc[0, "name_id"] = fbsi_train_id
    leaked_df.to_csv(leaked_a_csv, index=False)

    leaked_space = tmp_path / "static_leaked"
    with pytest.raises(ValueError, match="test-only"):
        build_hf_static_space_bundle(
            leaked_space,
            splits_dir=SPLITS_DIR,
            bundle_dir=leaked_bundle,
        )
    assert not leaked_space.exists()


def test_build_hf_static_space_bundle_allows_demo_fallback_only_when_explicit(
    tmp_path: Path,
) -> None:
    """Static Space só aceita demo_test_metadata quando allow_demo_fallback=True é explícito."""
    from deploy.build_hf_space import (
        build_hf_static_space_bundle,
        verify_hf_static_space_bundle,
    )

    space_dir = tmp_path / "static_demo"
    result = build_hf_static_space_bundle(
        space_dir,
        splits_dir=SPLITS_DIR,
        bundle_dir=tmp_path / "absent_bundle",
        allow_demo_fallback=True,
    )
    assert result["data_origin"] == "demo_test_metadata"

    with pytest.raises(ValueError, match="frozen_test_predictions"):
        verify_hf_static_space_bundle(space_dir, allow_demo_fallback=False)

    report = verify_hf_static_space_bundle(space_dir, allow_demo_fallback=True)
    assert report["status"] == "ok"
    assert report["data_origin"] == "demo_test_metadata"
    assert report["num_lots"] == 4
    assert report["rnf06_notice_present"] is True


def test_verify_hf_static_space_bundle_validates_frozen_and_rejects_tampering(
    tmp_path: Path,
) -> None:
    """verify_hf_static_space_bundle valida Space estático íntegro e rejeita adulterações."""
    from deploy.build_hf_space import (
        build_hf_static_space_bundle,
        verify_hf_static_space_bundle,
    )

    bundle_dir = tmp_path / "panel_test_bundle"
    _create_frozen_bundle(bundle_dir, include_manifest=True)

    space_dir = tmp_path / "static_valid"
    build_hf_static_space_bundle(space_dir, splits_dir=SPLITS_DIR, bundle_dir=bundle_dir)

    report = verify_hf_static_space_bundle(space_dir)
    assert report["status"] == "ok"
    assert report["sdk"] == "static"
    assert report["data_origin"] == "frozen_test_predictions"
    assert report["num_lots"] == 4
    assert report["rnf06_notice_present"] is True
    assert report["frontmatter"]["sdk"] == "static"
    assert report["frontmatter"]["app_file"] == "index.html"
    assert report["frontmatter"]["license"] == "mit"

    # 1. Frontmatter com sdk != static
    bad_sdk = tmp_path / "static_bad_sdk"
    build_hf_static_space_bundle(bad_sdk, splits_dir=SPLITS_DIR, bundle_dir=bundle_dir)
    (bad_sdk / "README.md").write_text(
        (bad_sdk / "README.md").read_text(encoding="utf-8").replace("sdk: static", "sdk: gradio"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="static"):
        verify_hf_static_space_bundle(bad_sdk)

    # 2. Frontmatter com app_file != index.html
    bad_app_file = tmp_path / "static_bad_app_file"
    build_hf_static_space_bundle(bad_app_file, splits_dir=SPLITS_DIR, bundle_dir=bundle_dir)
    (bad_app_file / "README.md").write_text(
        (bad_app_file / "README.md")
        .read_text(encoding="utf-8")
        .replace("app_file: index.html", "app_file: app.py"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="app_file"):
        verify_hf_static_space_bundle(bad_app_file)

    # 3. simulated_day.json ausente
    missing_json = tmp_path / "static_missing_json"
    build_hf_static_space_bundle(missing_json, splits_dir=SPLITS_DIR, bundle_dir=bundle_dir)
    (missing_json / "simulated_day.json").unlink()
    with pytest.raises(FileNotFoundError):
        verify_hf_static_space_bundle(missing_json)

    # 4. Script JSON embutido removido de index.html
    missing_embed = tmp_path / "static_missing_embed"
    build_hf_static_space_bundle(missing_embed, splits_dir=SPLITS_DIR, bundle_dir=bundle_dir)
    (missing_embed / "index.html").write_text(
        "<html><body>RNF06 dia simulado FBSI CVB</body></html>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="simulated-day-data"):
        verify_hf_static_space_bundle(missing_embed)

    # 5. Menos de 4 lotes no payload (tanto em simulated_day.json quanto embutido)
    bad_lots = tmp_path / "static_bad_lots"
    build_hf_static_space_bundle(bad_lots, splits_dir=SPLITS_DIR, bundle_dir=bundle_dir)
    sim_payload = json.loads((bad_lots / "simulated_day.json").read_text(encoding="utf-8"))
    orig_json_text = (bad_lots / "simulated_day.json").read_text(encoding="utf-8").strip()
    sim_payload["lots"] = sim_payload["lots"][:3]
    trimmed_json = json.dumps(sim_payload, ensure_ascii=False, indent=2)
    (bad_lots / "simulated_day.json").write_text(trimmed_json + "\n", encoding="utf-8")
    (bad_lots / "index.html").write_text(
        (bad_lots / "index.html").read_text(encoding="utf-8").replace(orig_json_text, trimmed_json),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="4 lotes"):
        verify_hf_static_space_bundle(bad_lots)

    # 6. Aviso RNF06 removido do HTML visível (mantendo o JSON embutido intacto)
    no_notice = tmp_path / "static_no_notice"
    build_hf_static_space_bundle(no_notice, splits_dir=SPLITS_DIR, bundle_dir=bundle_dir)
    html_orig = (no_notice / "index.html").read_text(encoding="utf-8")
    head_html, marker, tail_html = html_orig.partition('<script id="simulated-day-data"')
    assert marker
    (no_notice / "index.html").write_text(
        head_html.replace("FBSI", "REMOVED") + marker + tail_html,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="RNF06"):
        verify_hf_static_space_bundle(no_notice)

    # 7. Script externo CDN injetado em index.html
    cdn_injected = tmp_path / "static_cdn_injected"
    build_hf_static_space_bundle(cdn_injected, splits_dir=SPLITS_DIR, bundle_dir=bundle_dir)
    (cdn_injected / "index.html").write_text(
        (cdn_injected / "index.html")
        .read_text(encoding="utf-8")
        .replace("</body>", '<script src="https://cdn.example.com/app.js"></script></body>'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="extern"):
        verify_hf_static_space_bundle(cdn_injected)


def test_cli_static_sdk_build_and_verify_exit_codes(tmp_path: Path) -> None:
    """CLI --sdk static gera e verifica bundle estático com códigos de saída corretos."""
    bundle_dir = tmp_path / "panel_test_bundle"
    _create_frozen_bundle(bundle_dir, include_manifest=True)
    space_dir = tmp_path / "cli_static_space"

    build_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "deploy.build_hf_space",
            "--sdk",
            "static",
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
    assert (space_dir / "index.html").is_file()
    assert (space_dir / "simulated_day.json").is_file()

    verify_only_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "deploy.build_hf_space",
            "--sdk",
            "static",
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

    missing_space_dir = tmp_path / "cli_static_missing"
    fail_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "deploy.build_hf_space",
            "--sdk",
            "static",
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


def test_static_technical_details_use_plain_scientific_language(tmp_path: Path) -> None:
    """Detalhes técnicos em linguagem natural, sem jargão de implementação nem travessão."""
    from deploy.build_hf_space import build_hf_static_space_bundle, verify_hf_static_space_bundle

    bundle_dir = tmp_path / "panel_test_bundle"
    _create_frozen_bundle(bundle_dir, include_manifest=False)
    manifest = {
        "schema_version": "1.0",
        "module_a": {
            "model_name": "multiclass",
            "mode": "multiclass",
            "backbone": "resnet50",
            "selected_on_val": True,
            "checkpoint_sha256": "a" * 64,
            "num_samples": 227,
        },
        "module_b": {
            "model_name": "lstm",
            "arch": "lstm",
            "selected_on_val": True,
            "checkpoint_sha256": "b" * 64,
            "num_clips": 67,
            "num_windows": 2005,
            "yolo": {"weights_path": "/content/ckpt/yolo_cvb_yolo11n_seed42_best.pt"},
        },
    }
    (bundle_dir / "bundle_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    space_dir = tmp_path / "static_tech"
    build_hf_static_space_bundle(space_dir, splits_dir=SPLITS_DIR, bundle_dir=bundle_dir)
    verify_hf_static_space_bundle(space_dir)
    html_text = (space_dir / "index.html").read_text(encoding="utf-8")

    details = re.search(
        r'<details id="technical-details"[^>]*>(.*?)</details>', html_text, flags=re.DOTALL
    ).group(1)
    for jargon in (
        "<code",
        "RNF",
        "RF0",
        "ADR",
        "PRD",
        "frozen_test_predictions",
        "schema",
        "SHA",
        "sha256",
        "checkpoint",
        "Checkpoint",
        ".pt",
        "seed=",
        "Issue",
        "bundle",
        "Bundle",
        "split",
        "×",
        "Módulo",
    ):
        assert jargon not in details, f"Jargão nos detalhes técnicos: {jargon}"
    for identifier in ("multiclass", "resnet50", "lstm", "yolo11n"):
        assert not re.search(rf"\b{identifier}\b", details), f"Identificador cru: {identifier}"
    for text in (
        "dia simulado",
        "conjunto de teste",
        "FBSI",
        "CVB",
        "15 s",
        "Semente aleatória: 42",
        "ResNet-50",
        "LSTM",
        "YOLO11n",
        "Escore SDSU",
        "Probabilidade da classe prevista",
        "Ingestão de água",
        "227 imagens de teste",
        "67 clipes de teste (2.005 janelas)",
        "conjunto de validação",
    ):
        assert text in details, f"Ausente nos detalhes técnicos: {text}"

    head_html, _, rest = html_text.partition('<script id="simulated-day-data"')
    tail_html = rest.split("</script>", 1)[1]
    for smell in ("—", "–"):
        assert smell not in head_html + tail_html, f"Travessão na página: {smell}"
    assert "<code>" not in tail_html
