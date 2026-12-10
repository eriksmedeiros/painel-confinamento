"""Empacotador e verificador CPU-only para Hugging Face Spaces (ADR-0017 / RNF05 / RNF06)."""

from __future__ import annotations

import argparse
import ast
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent

DEFAULT_SPACE_OUTPUT_DIR: Path = _REPO_ROOT / "dist" / "hf_space"
DEFAULT_SPLITS_DIR: Path = _REPO_ROOT / "data" / "splits"
DEFAULT_BUNDLE_DIR: Path = _REPO_ROOT / "outputs" / "panel_test_bundle"
DEFAULT_SDK_VERSION: str = "6.33.0"

BUNDLE_MANIFEST_FILENAME: str = "bundle_manifest.json"
MODULE_A_FILENAME: str = "test_predictions_module_a.csv"
MODULE_B_FILENAME: str = "test_predictions_module_b.parquet"

CPU_REQUIREMENTS_LINES: tuple[str, ...] = (
    "gradio>=6.0,<7",
    "numpy>=2.0,<3",
    "pandas>=2.2,<4",
    "pyarrow>=18.0,<27",
)
ALLOWED_CPU_PACKAGES: frozenset[str] = frozenset({"gradio", "numpy", "pandas", "pyarrow"})
FORBIDDEN_PACKAGES: frozenset[str] = frozenset(
    {
        "torch",
        "torchvision",
        "timm",
        "ultralytics",
        "mlflow",
        "pytest",
        "ruff",
        "scikit-learn",
        "opencv-python",
    }
)
FORBIDDEN_RUNTIME_MODULES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "timm",
    "ultralytics",
    "mlflow",
)

APP_RUNTIME_FILES: tuple[str, ...] = (
    "app/__init__.py",
    "app/alerts.py",
    "app/simulated_day.py",
    "app/dashboard.py",
    "app/app.py",
)
SPLIT_TEST_FILES: tuple[str, ...] = ("fbsi_test.csv", "cvb_test.csv")

_CLEAN_MODELS_INIT: str = '"""Definições leves de modelos para inferência em CPU (Módulo A)."""\n'
_PACKAGE_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")
_SDK_VERSION_RE = re.compile(r"^6\.\d+(?:\.\d+)*(?:[a-zA-Z0-9._-]+)?$")

_SPACE_ENTRYPOINT_CODE: str = (
    '"""Entrypoint raiz para o Hugging Face Spaces (Painel Diário do Confinamento)."""\n\n'
    "from __future__ import annotations\n\n"
    "import sys\n"
    "from pathlib import Path\n\n"
    "_SPACE_ROOT = Path(__file__).resolve().parent\n"
    "if str(_SPACE_ROOT) not in sys.path:\n"
    "    sys.path.insert(0, str(_SPACE_ROOT))\n\n"
    "from app.dashboard import build_dashboard  # noqa: E402\n"
    "from app.simulated_day import SimulatedDay, load_simulated_day  # noqa: E402\n\n"
    'SPLITS_DIR: Path = Path("data/splits")\n'
    'BUNDLE_DIR: Path = Path("outputs/panel_test_bundle")\n\n\n'
    "def _resolve_space_path(path: Path) -> Path:\n"
    "    return path if path.is_absolute() else _SPACE_ROOT / path\n\n\n"
    "def load_space_simulated_day() -> SimulatedDay:\n"
    '    """Carrega o dia simulado em CPU a partir dos diretórios do Space."""\n'
    "    return load_simulated_day(\n"
    "        splits_dir=_resolve_space_path(SPLITS_DIR),\n"
    "        bundle_dir=_resolve_space_path(BUNDLE_DIR),\n"
    "    )\n\n\n"
    "def build_space_app():\n"
    '    """Constrói o painel Gradio em CPU delegando diretamente para app.dashboard."""\n'
    "    return build_dashboard(\n"
    "        splits_dir=_resolve_space_path(SPLITS_DIR),\n"
    "        bundle_dir=_resolve_space_path(BUNDLE_DIR),\n"
    "    )\n\n\n"
    "demo = build_space_app()\n\n\n"
    'if __name__ == "__main__":\n'
    "    demo.launch()\n"
)


def _normalize_package_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def detect_gradio_sdk_version(sdk_version: str | None = None) -> str:
    """Valida ou detecta versão ``6.x`` do Gradio para o frontmatter do Spaces."""
    if sdk_version is not None:
        cleaned = sdk_version.strip()
        if not _SDK_VERSION_RE.fullmatch(cleaned):
            raise ValueError(
                f"sdk_version inválido para Hugging Face Spaces: {sdk_version!r}. "
                "Deve corresponder à faixa 6.x (gradio>=6.0,<7)."
            )
        return cleaned

    try:
        installed = importlib.metadata.version("gradio").strip()
    except importlib.metadata.PackageNotFoundError:
        return DEFAULT_SDK_VERSION

    if _SDK_VERSION_RE.fullmatch(installed):
        return installed
    return DEFAULT_SDK_VERSION


def _is_clean_models_init(init_path: Path) -> bool:
    """Verifica via AST se models/__init__.py não importa bibliotecas pesadas."""
    if not init_path.is_file():
        return False
    try:
        tree = ast.parse(init_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return False

    forbidden = set(FORBIDDEN_RUNTIME_MODULES)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden:
                    return False
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in forbidden:
                return False
    return True


def _render_space_readme(*, sdk_version: str, data_origin: str) -> str:
    from app.dashboard import SIMULATION_AND_DOMAIN_NOTICE

    return (
        "---\n"
        "title: Painel Diário do Confinamento\n"
        "emoji: 🐄\n"
        "colorFrom: green\n"
        "colorTo: yellow\n"
        "sdk: gradio\n"
        f'sdk_version: "{sdk_version}"\n'
        "app_file: app.py\n"
        'python_version: "3.11"\n'
        "license: mit\n"
        "pinned: false\n"
        "---\n\n"
        "# Painel Diário do Confinamento\n\n"
        "Protótipo acadêmico de visão computacional executado **100% em CPU** para consolidar "
        "leituras de cocho (escala SDSU — Módulo A) e comportamento bovino em vídeo (Módulo B) "
        "em um resumo diário com alertas determinísticos de manejo (`aumentar`, `manter`, "
        "`reduzir`).\n\n"
        f"> {SIMULATION_AND_DOMAIN_NOTICE}\n>\n"
        f"> **Origem ativa dos dados neste pacote:** `{data_origin}`.\n\n"
        "## Licenças (`RNF07`)\n\n"
        "- **Código-fonte do painel e empacotamento:** MIT\n"
        "- **Dataset FBSI (UFMG/UFJF):** CC BY 4.0\n"
        "- **Dataset CVB (CSIRO):** CC BY-NC-SA 4.0\n\n"
        "## Execução Local em CPU\n\n"
        "```bash\n"
        "pip install -r requirements.txt\n"
        "python app.py\n"
        "```\n"
    )


def _validate_build_inputs(
    *,
    splits_path: Path,
    bundle_path: Path,
    allow_demo_fallback: bool,
) -> tuple[str, Path | None, Path | None, Path | None]:
    from app.simulated_day import build_simulated_day, load_simulated_day

    for split_file in SPLIT_TEST_FILES:
        candidate = splits_path / split_file
        if not candidate.is_file():
            raise FileNotFoundError(f"Split de teste obrigatório não encontrado: {candidate}")

    module_a_csv = bundle_path / MODULE_A_FILENAME
    module_b_parquet = bundle_path / MODULE_B_FILENAME
    manifest_json = bundle_path / BUNDLE_MANIFEST_FILENAME
    has_a = module_a_csv.is_file()
    has_b = module_b_parquet.is_file()

    if not allow_demo_fallback:
        missing = [
            path.name
            for path, exists in ((module_a_csv, has_a), (module_b_parquet, has_b))
            if not exists
        ]
        if missing:
            raise FileNotFoundError(
                f"Pacote congelado obrigatório ausente em {bundle_path}: {', '.join(missing)}. "
                "Use --allow-demo-fallback apenas para testes isolados em modo demo."
            )
    elif has_a != has_b:
        raise ValueError(
            f"Pacote parcial encontrado em {bundle_path}: esperado ambos "
            f"{MODULE_A_FILENAME} e {MODULE_B_FILENAME}."
        )

    if has_a and has_b:
        simulated_day = load_simulated_day(
            module_a_csv=module_a_csv,
            module_b_parquet=module_b_parquet,
            splits_dir=splits_path,
        )
        copied_manifest: Path | None = None
        if manifest_json.is_file():
            try:
                parsed = json.loads(manifest_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"bundle_manifest.json inválido em {manifest_json}: {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"bundle_manifest.json deve ser um objeto JSON: {manifest_json}")
            copied_manifest = manifest_json
        return simulated_day.data_origin, module_a_csv, module_b_parquet, copied_manifest

    simulated_day = build_simulated_day(splits_dir=splits_path)
    return simulated_day.data_origin, None, None, None


def build_hf_space_bundle(
    *,
    output_dir: Path | str = DEFAULT_SPACE_OUTPUT_DIR,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    bundle_dir: Path | str = DEFAULT_BUNDLE_DIR,
    sdk_version: str | None = None,
    allow_demo_fallback: bool = False,
) -> dict[str, Any]:
    """Monta diretório autocontido CPU-only pronto para publicação no Hugging Face Spaces."""
    output_path = Path(output_dir)
    splits_path = Path(splits_dir)
    bundle_path = Path(bundle_dir)

    resolved_sdk_version = detect_gradio_sdk_version(sdk_version)
    data_origin, module_a_csv, module_b_parquet, manifest_json = _validate_build_inputs(
        splits_path=splits_path,
        bundle_path=bundle_path,
        allow_demo_fallback=allow_demo_fallback,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=str(output_path.parent), prefix=".hf_space_staging_"
    ) as tmp_str:
        staging_dir = Path(tmp_str) / "bundle"
        staging_dir.mkdir(parents=True, exist_ok=True)

        for rel_path in APP_RUNTIME_FILES:
            src = _REPO_ROOT / rel_path
            if not src.is_file():
                raise FileNotFoundError(f"Arquivo de runtime do painel ausente: {src}")
            dst = staging_dir / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        models_dir = staging_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        repo_models_init = _REPO_ROOT / "models" / "__init__.py"
        if _is_clean_models_init(repo_models_init):
            shutil.copy2(repo_models_init, models_dir / "__init__.py")
        else:
            (models_dir / "__init__.py").write_text(_CLEAN_MODELS_INIT, encoding="utf-8")

        bunk_action_src = _REPO_ROOT / "models" / "bunk_action.py"
        if not bunk_action_src.is_file():
            raise FileNotFoundError(f"Módulo canônico ausente: {bunk_action_src}")
        shutil.copy2(bunk_action_src, models_dir / "bunk_action.py")

        space_splits_dir = staging_dir / "data" / "splits"
        space_splits_dir.mkdir(parents=True, exist_ok=True)
        for split_file in SPLIT_TEST_FILES:
            shutil.copy2(splits_path / split_file, space_splits_dir / split_file)

        if module_a_csv is not None and module_b_parquet is not None:
            space_bundle_dir = staging_dir / "outputs" / "panel_test_bundle"
            space_bundle_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(module_a_csv, space_bundle_dir / MODULE_A_FILENAME)
            shutil.copy2(module_b_parquet, space_bundle_dir / MODULE_B_FILENAME)
            if manifest_json is not None:
                shutil.copy2(manifest_json, space_bundle_dir / BUNDLE_MANIFEST_FILENAME)

        (staging_dir / "app.py").write_text(_SPACE_ENTRYPOINT_CODE, encoding="utf-8")
        (staging_dir / "requirements.txt").write_text(
            "\n".join(CPU_REQUIREMENTS_LINES) + "\n", encoding="utf-8"
        )
        (staging_dir / "README.md").write_text(
            _render_space_readme(sdk_version=resolved_sdk_version, data_origin=data_origin),
            encoding="utf-8",
        )

        copied_files = sorted(
            path.relative_to(staging_dir).as_posix()
            for path in staging_dir.rglob("*")
            if path.is_file()
        )
        if output_path.exists():
            shutil.rmtree(output_path)
        shutil.move(str(staging_dir), str(output_path))

    return {
        "output_dir": str(output_path),
        "data_origin": data_origin,
        "sdk_version": resolved_sdk_version,
        "has_bundle_manifest": manifest_json is not None,
        "files": copied_files,
    }


def _parse_yaml_scalar(raw_value: str) -> Any:
    val = raw_value.strip()
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        return val[1:-1]
    lowered = val.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _parse_and_validate_frontmatter(readme_path: Path) -> dict[str, Any]:
    lines = readme_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        raise ValueError(f"Frontmatter YAML inicial '---' ausente em {readme_path}.")

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError(f"Frontmatter YAML sem delimitador final '---' em {readme_path}.")

    frontmatter: dict[str, Any] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"Linha YAML inválida no frontmatter de {readme_path}: {line!r}")
        key, raw_val = line.split(":", 1)
        frontmatter[key.strip()] = _parse_yaml_scalar(raw_val)

    if frontmatter.get("sdk") != "gradio":
        raise ValueError(
            f"Frontmatter deve definir sdk == 'gradio'; obtido {frontmatter.get('sdk')!r}."
        )
    if frontmatter.get("app_file") != "app.py":
        raise ValueError(
            "Frontmatter deve definir app_file == 'app.py'; "
            f"obtido {frontmatter.get('app_file')!r}."
        )
    if frontmatter.get("python_version") != "3.11":
        raise ValueError(
            "Frontmatter deve definir python_version como string '3.11'; "
            f"obtido {frontmatter.get('python_version')!r}."
        )
    sdk_version = frontmatter.get("sdk_version")
    if not isinstance(sdk_version, str) or not _SDK_VERSION_RE.fullmatch(sdk_version):
        raise ValueError(
            f"Frontmatter deve definir sdk_version na faixa '6.x'; obtido {sdk_version!r}."
        )
    if frontmatter.get("license") != "mit":
        raise ValueError(
            f"Frontmatter deve definir license == 'mit'; obtido {frontmatter.get('license')!r}."
        )
    return frontmatter


def _parse_and_validate_requirements(req_path: Path) -> list[str]:
    packages: list[str] = []
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-") or "://" in line or " @ " in line:
            raise ValueError(
                f"Diretiva/URL não permitida em requirements.txt CPU-only: {raw_line!r}"
            )
        match = _PACKAGE_NAME_RE.match(line)
        if not match:
            raise ValueError(f"Linha inválida em requirements.txt: {raw_line!r}")
        packages.append(_normalize_package_name(match.group(1)))

    pkg_set = set(packages)
    forbidden_found = sorted(pkg_set & FORBIDDEN_PACKAGES)
    if forbidden_found:
        raise ValueError(
            f"Dependências proibidas (GPU/treino/dev) em requirements.txt: {forbidden_found}"
        )

    unexpected = sorted(pkg_set - ALLOWED_CPU_PACKAGES)
    if unexpected:
        raise ValueError(f"Dependências não permitidas no runtime CPU-only: {unexpected}")

    missing = sorted(ALLOWED_CPU_PACKAGES - pkg_set)
    if missing:
        raise ValueError(f"Dependências CPU obrigatórias ausentes em requirements.txt: {missing}")

    return sorted(pkg_set)


def _run_isolated_space_probe(space_path: Path, *, allow_demo_fallback: bool) -> dict[str, Any]:
    probe_script = (
        "import importlib.util, json, sys\n"
        "from pathlib import Path\n"
        "import gradio as gr\n"
        "space_root = Path.cwd().resolve()\n"
        "entrypoint = space_root / 'app.py'\n"
        "spec = importlib.util.spec_from_file_location('hf_space_entrypoint', entrypoint)\n"
        "if spec is None or spec.loader is None:\n"
        "    raise RuntimeError('Não foi possível carregar app.py na raiz do Space.')\n"
        "space_mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(space_mod)\n"
        "import app.dashboard as space_dashboard\n"
        "import app.simulated_day as space_sim\n"
        "import models.bunk_action as space_bunk_action\n"
        "for loaded_mod in (space_dashboard, space_sim, space_bunk_action):\n"
        "    mod_path = Path(loaded_mod.__file__).resolve()\n"
        "    if not mod_path.is_relative_to(space_root):\n"
        "        raise RuntimeError(f'Módulo carregado fora do Space: {mod_path}')\n"
        "demo = getattr(space_mod, 'demo', None)\n"
        "if not isinstance(demo, gr.Blocks):\n"
        "    raise RuntimeError('app.py do Space não expôs demo como gr.Blocks.')\n"
        "sim_day = space_mod.load_space_simulated_day()\n"
        "forbidden = ('torch', 'torchvision', 'timm', 'ultralytics', 'mlflow')\n"
        "loaded_forbidden = [m for m in forbidden if m in sys.modules]\n"
        "markdown_values = [\n"
        "    str(comp.value)\n"
        "    for comp in demo.blocks.values()\n"
        "    if isinstance(comp, gr.Markdown) and comp.value\n"
        "]\n"
        "banner_texts = [\n"
        "    str(comp.value)\n"
        "    for comp in demo.blocks.values()\n"
        "    if isinstance(comp, gr.Markdown)\n"
        "    and getattr(comp, 'elem_id', None) == 'rnf06-notice-banner'\n"
        "    and comp.value\n"
        "]\n"
        "notice = space_dashboard.SIMULATION_AND_DOMAIN_NOTICE\n"
        "rnf06_ok = any(\n"
        "    notice in txt\n"
        "    and 'RNF06' in txt\n"
        "    and 'dia simulado' in txt.lower()\n"
        "    and 'FBSI' in txt\n"
        "    and 'CVB' in txt\n"
        "    and sim_day.data_origin in txt\n"
        "    for txt in (banner_texts or markdown_values)\n"
        ")\n"
        "print(json.dumps({\n"
        "    'data_origin': sim_day.data_origin,\n"
        "    'num_lots': len(sim_day.lots),\n"
        "    'loaded_forbidden_modules': loaded_forbidden,\n"
        "    'rnf06_notice_present': rnf06_ok,\n"
        "}))\n"
    )
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONPATH", "PAINEL_MODULE_A_TEST_CSV", "PAINEL_MODULE_B_TEST_PARQUET"}
    }
    clean_env["PYTHONPATH"] = str(space_path)
    proc = subprocess.run(
        [sys.executable, "-c", probe_script],
        cwd=str(space_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Falha ao executar entrypoint do Space em subprocesso CPU isolado "
            f"(código {proc.returncode}):\n{proc.stderr or proc.stdout}"
        )

    report = json.loads(proc.stdout.strip().splitlines()[-1])
    if report["loaded_forbidden_modules"]:
        raise RuntimeError(
            f"Dependências proibidas carregadas em runtime no Space: "
            f"{report['loaded_forbidden_modules']}"
        )
    if not report["rnf06_notice_present"]:
        raise RuntimeError("Aviso permanente RNF06 ausente no dashboard renderizado do Space.")
    if not allow_demo_fallback and report["data_origin"] != "frozen_test_predictions":
        raise ValueError(
            f"Origem de dados inválida no Space de produção: {report['data_origin']!r}. "
            "Esperado 'frozen_test_predictions'."
        )
    return report


def verify_hf_space_bundle(
    space_dir: Path | str,
    *,
    allow_demo_fallback: bool = False,
) -> dict[str, Any]:
    """Valida estaticamente e em subprocesso CPU isolado o pacote do Hugging Face Spaces."""
    space_path = Path(space_dir).resolve()
    if not space_path.is_dir():
        raise FileNotFoundError(f"Diretório do Space não encontrado: {space_path}")

    required_files = [
        "README.md",
        "requirements.txt",
        "app.py",
        *APP_RUNTIME_FILES,
        "models/__init__.py",
        "models/bunk_action.py",
        *(f"data/splits/{name}" for name in SPLIT_TEST_FILES),
    ]
    if not allow_demo_fallback:
        required_files.extend(
            [
                f"outputs/panel_test_bundle/{MODULE_A_FILENAME}",
                f"outputs/panel_test_bundle/{MODULE_B_FILENAME}",
            ]
        )

    missing_files = [rel for rel in required_files if not (space_path / rel).is_file()]
    if missing_files:
        raise FileNotFoundError(
            f"Arquivos obrigatórios ausentes em {space_path}: {', '.join(missing_files)}"
        )

    manifest_path = space_path / "outputs" / "panel_test_bundle" / BUNDLE_MANIFEST_FILENAME
    if manifest_path.is_file():
        try:
            manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"bundle_manifest.json inválido em {manifest_path}: {exc}") from exc
        if not isinstance(manifest_obj, dict):
            raise ValueError(f"bundle_manifest.json deve ser um objeto JSON: {manifest_path}")

    frontmatter = _parse_and_validate_frontmatter(space_path / "README.md")
    requirements = _parse_and_validate_requirements(space_path / "requirements.txt")
    runtime_report = _run_isolated_space_probe(space_path, allow_demo_fallback=allow_demo_fallback)

    return {
        "status": "ok",
        "space_dir": str(space_path),
        "allow_demo_fallback": allow_demo_fallback,
        "frontmatter": frontmatter,
        "requirements": requirements,
        **runtime_report,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Empacota e verifica bundle CPU-only do painel para Hugging Face Spaces."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_SPACE_OUTPUT_DIR,
        help="Diretório de saída do bundle do Space (padrão: dist/hf_space).",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help="Diretório dos splits test-only (padrão: data/splits).",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=DEFAULT_BUNDLE_DIR,
        help="Diretório do pacote congelado de predições (padrão: outputs/panel_test_bundle).",
    )
    parser.add_argument(
        "--sdk-version",
        type=str,
        default=None,
        help="Versão Gradio 6.x para o frontmatter do Spaces (padrão: autodetectada).",
    )
    parser.add_argument(
        "--allow-demo-fallback",
        action="store_true",
        help="Permite montar/verificar sem predições congeladas (apenas testes isolados).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Executa verificação CPU isolada após montar o bundle.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Executa apenas a verificação CPU isolada sobre --output-dir existente.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint CLI do empacotador/verificador Hugging Face Spaces."""
    args = _build_arg_parser().parse_args(argv)
    try:
        if not args.verify_only:
            build_info = build_hf_space_bundle(
                output_dir=args.output_dir,
                splits_dir=args.splits_dir,
                bundle_dir=args.bundle_dir,
                sdk_version=args.sdk_version,
                allow_demo_fallback=args.allow_demo_fallback,
            )
            print(
                f"[OK] Bundle Space gerado em {build_info['output_dir']} "
                f"(origin={build_info['data_origin']}, sdk_version={build_info['sdk_version']})"
            )

        if args.verify or args.verify_only:
            verify_info = verify_hf_space_bundle(
                args.output_dir,
                allow_demo_fallback=args.allow_demo_fallback,
            )
            print(
                f"[OK] Verificacao CPU isolada concluida: "
                f"origin={verify_info['data_origin']}, lots={verify_info['num_lots']}, "
                f"rnf06={verify_info['rnf06_notice_present']}"
            )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
