"""Empacotador e verificador CPU-only para Hugging Face Spaces (ADR-0017 / RNF05 / RNF06)."""

from __future__ import annotations

import argparse
import ast
import html
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent

DEFAULT_SPACE_OUTPUT_DIR: Path = _REPO_ROOT / "dist" / "hf_space"
DEFAULT_SPLITS_DIR: Path = _REPO_ROOT / "data" / "splits"
DEFAULT_BUNDLE_DIR: Path = _REPO_ROOT / "outputs" / "panel_test_bundle"
DEFAULT_SDK_VERSION: str = "6.33.0"
DEFAULT_SEED: int = 42

BUNDLE_MANIFEST_FILENAME: str = "bundle_manifest.json"
MODULE_A_FILENAME: str = "test_predictions_module_a.csv"
MODULE_B_FILENAME: str = "test_predictions_module_b.parquet"
STATIC_INDEX_FILENAME: str = "index.html"
STATIC_DATA_FILENAME: str = "simulated_day.json"
VALID_SPACE_SDKS: tuple[str, ...] = ("gradio", "static")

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


def _render_static_space_readme(*, data_origin: str) -> str:
    from app.dashboard import SIMULATION_AND_DOMAIN_NOTICE

    return (
        "---\n"
        "title: Painel Diário do Confinamento\n"
        "emoji: 🐄\n"
        "colorFrom: green\n"
        "colorTo: yellow\n"
        "sdk: static\n"
        "app_file: index.html\n"
        "license: mit\n"
        "pinned: false\n"
        "---\n\n"
        "# Painel Diário do Confinamento\n\n"
        "Versão estática (`sdk: static` / `index.html`) do protótipo acadêmico de visão "
        "computacional para leitura de cocho (escala SDSU — Módulo A) e comportamento bovino "
        "em vídeo (Módulo B), consolidando o dia simulado e alertas determinísticos de manejo "
        "(`aumentar`, `manter`, `reduzir`) sem dependência de servidor Python.\n\n"
        f"> {SIMULATION_AND_DOMAIN_NOTICE}\n>\n"
        f"> **Origem ativa dos dados neste pacote:** `{data_origin}`.\n\n"
        "## Licenças (`RNF07`)\n\n"
        "- **Código-fonte do painel e empacotamento:** MIT\n"
        "- **Dataset FBSI (UFMG/UFJF):** CC BY 4.0\n"
        "- **Dataset CVB (CSIRO):** CC BY-NC-SA 4.0\n\n"
        "## Visualização Local\n\n"
        "Abra `index.html` diretamente no navegador (`file://`) ou sirva a pasta com:\n\n"
        "```bash\n"
        "python -m http.server 7860\n"
        "```\n"
    )


def _validate_manifest_file(manifest_path: Path) -> dict[str, Any]:
    try:
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"bundle_manifest.json inválido em {manifest_path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"bundle_manifest.json deve ser um objeto JSON: {manifest_path}")
    return parsed


def _validate_bundle_guard(
    *,
    splits_path: Path,
    bundle_path: Path,
    allow_demo_fallback: bool,
) -> tuple[Path | None, Path | None, Path | None, dict[str, Any] | None]:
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
        copied_manifest: Path | None = None
        manifest_obj: dict[str, Any] | None = None
        if manifest_json.is_file():
            manifest_obj = _validate_manifest_file(manifest_json)
            copied_manifest = manifest_json
        return module_a_csv, module_b_parquet, copied_manifest, manifest_obj

    return None, None, None, None


def _validate_build_inputs(
    *,
    splits_path: Path,
    bundle_path: Path,
    allow_demo_fallback: bool,
) -> tuple[str, Path | None, Path | None, Path | None]:
    from app.simulated_day import build_simulated_day, load_simulated_day

    module_a_csv, module_b_parquet, copied_manifest, _ = _validate_bundle_guard(
        splits_path=splits_path,
        bundle_path=bundle_path,
        allow_demo_fallback=allow_demo_fallback,
    )
    if module_a_csv is not None and module_b_parquet is not None:
        simulated_day = load_simulated_day(
            module_a_csv=module_a_csv,
            module_b_parquet=module_b_parquet,
            splits_dir=splits_path,
        )
        return simulated_day.data_origin, module_a_csv, module_b_parquet, copied_manifest

    simulated_day = build_simulated_day(splits_dir=splits_path)
    return simulated_day.data_origin, None, None, None


def _write_atomic_space_dir(
    output_path: Path,
    populate_fn: Callable[[Path], None],
) -> list[str]:
    """Popula staging temporário atomicamente e move para output_path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=str(output_path.parent), prefix=".hf_space_staging_"
    ) as tmp_str:
        staging_dir = Path(tmp_str) / "bundle"
        staging_dir.mkdir(parents=True, exist_ok=True)
        populate_fn(staging_dir)

        copied_files = sorted(
            path.relative_to(staging_dir).as_posix()
            for path in staging_dir.rglob("*")
            if path.is_file()
        )
        if output_path.exists():
            shutil.rmtree(output_path)
        shutil.move(str(staging_dir), str(output_path))
    return copied_files


def _to_json_scalar(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _sanitize_metadata_for_export(metadata: Mapping[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in metadata.items():
        if key in {"splits_dir", "module_a_csv", "module_b_parquet"} and isinstance(value, str):
            sanitized[key] = Path(value).name or value
        else:
            sanitized[key] = _to_json_scalar(value)
    return sanitized


def _serialize_simulated_day(
    simulated_day: Any,
    *,
    manifest_obj: dict[str, Any] | None,
) -> dict[str, Any]:
    from app.dashboard import (
        _ORIGIN_DESCRIPTIONS,
        SIMULATION_AND_DOMAIN_NOTICE,
        _format_severity_label,
        format_lot_alerts_markdown,
        format_lot_summary_markdown,
        format_lots_overview_table,
        format_notice_banner,
    )

    overview_df = format_lots_overview_table(simulated_day)
    overview_rows = [
        {str(k): _to_json_scalar(v) for k, v in row.items()}
        for row in overview_df.to_dict(orient="records")
    ]

    lots_payload: list[dict[str, Any]] = []
    for lot in simulated_day.lots:
        hourly_rows: list[dict[str, Any]] = []
        resting_values: list[float] = []
        for activity in lot.hourly_activities:
            used_minutes = (
                activity.feeding_minutes + activity.drinking_minutes + activity.ruminating_minutes
            )
            resting_minutes = round(max(0.0, min(60.0, 60.0 - used_minutes)), 4)
            resting_values.append(resting_minutes)
            hourly_rows.append(
                {
                    "hour_label": activity.hour_label,
                    "feeding_minutes": round(float(activity.feeding_minutes), 4),
                    "drinking_minutes": round(float(activity.drinking_minutes), 4),
                    "ruminating_minutes": round(float(activity.ruminating_minutes), 4),
                    "resting_minutes": resting_minutes,
                    "clip_ids": list(activity.clip_ids),
                }
            )
        avg_resting = sum(resting_values) / len(resting_values) if resting_values else 0.0

        lots_payload.append(
            {
                "lot_id": lot.lot_id,
                "lot_name": lot.lot_name,
                "profile_label": lot.profile_label,
                "summary": {
                    "mean_bunk_score": round(float(lot.mean_bunk_score), 4),
                    "mean_bunk_score_display": round(float(lot.mean_bunk_score), 2),
                    "predominant_action": str(lot.predominant_action),
                    "avg_feeding_minutes": round(float(lot.avg_feeding_minutes), 4),
                    "avg_feeding_minutes_display": round(float(lot.avg_feeding_minutes), 1),
                    "avg_drinking_minutes": round(float(lot.avg_drinking_minutes), 4),
                    "avg_drinking_minutes_display": round(float(lot.avg_drinking_minutes), 1),
                    "avg_ruminating_minutes": round(float(lot.avg_ruminating_minutes), 4),
                    "avg_ruminating_minutes_display": round(float(lot.avg_ruminating_minutes), 1),
                    "avg_resting_minutes": round(float(avg_resting), 4),
                    "avg_resting_minutes_display": round(float(avg_resting), 1),
                    "alert_count": len(lot.alerts),
                    "highest_severity": (
                        str(lot.highest_severity) if lot.highest_severity is not None else None
                    ),
                    "highest_severity_label": _format_severity_label(lot.highest_severity),
                    "markdown": format_lot_summary_markdown(lot),
                },
                "alerts_markdown": format_lot_alerts_markdown(lot),
                "bunk_readings": [
                    {
                        "feeding_time": reading.feeding_time,
                        "name_id": reading.name_id,
                        "farm": _to_json_scalar(reading.farm),
                        "score": float(reading.score),
                        "confidence": (
                            float(reading.confidence) if reading.confidence is not None else None
                        ),
                        "action": str(reading.action),
                    }
                    for reading in lot.bunk_readings
                ],
                "hourly_activities": hourly_rows,
                "alerts": [
                    {
                        "lot_id": alert.lot_id,
                        "rule_id": alert.rule_id.value,
                        "severity": alert.severity.value,
                        "severity_label": _format_severity_label(alert.severity),
                        "title": alert.title,
                        "message": alert.message,
                        "recommendation": alert.recommendation,
                        "evidence": alert.evidence,
                    }
                    for alert in lot.alerts
                ],
            }
        )

    thresholds = simulated_day.thresholds
    return {
        "schema_version": simulated_day.schema_version,
        "data_origin": simulated_day.data_origin,
        "seed": simulated_day.seed,
        "notice": {
            "rnf06_text": SIMULATION_AND_DOMAIN_NOTICE,
            "banner_markdown": format_notice_banner(simulated_day),
            "origin_description": _ORIGIN_DESCRIPTIONS.get(
                simulated_day.data_origin, simulated_day.data_origin
            ),
        },
        "thresholds": {
            "high_leftover_score": float(thresholds.high_leftover_score),
            "clean_bunk_score": float(thresholds.clean_bunk_score),
            "critical_leftover_score": float(thresholds.critical_leftover_score),
            "low_feeding_min_per_hour": float(thresholds.low_feeding_min_per_hour),
            "high_feeding_min_per_hour": float(thresholds.high_feeding_min_per_hour),
            "min_consecutive_critical_feedings": int(thresholds.min_consecutive_critical_feedings),
        },
        "overview_rows": overview_rows,
        "lots": lots_payload,
        "metadata": _sanitize_metadata_for_export(simulated_day.metadata),
        "provenance": {
            "has_bundle_manifest": manifest_obj is not None,
            "bundle_manifest": manifest_obj,
        },
    }


def _markdown_inline_to_html(text: str) -> str:
    escaped = html.escape(text, quote=True)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"`([^`]+?)`", r"<code>\1</code>", escaped)
    return escaped


def _render_provenance_footer_html(payload: Mapping[str, Any]) -> str:
    provenance = payload.get("provenance") or {}
    manifest = provenance.get("bundle_manifest") if isinstance(provenance, Mapping) else None
    if not isinstance(manifest, Mapping):
        return (
            '<div class="provenance-empty">'
            "<strong>Proveniência do Bundle:</strong> "
            "<code>bundle_manifest.json</code> não incluído neste pacote "
            f"(origem: <code>{html.escape(str(payload.get('data_origin', '')))}</code>)."
            "</div>"
        )

    cards: list[str] = []
    mod_a = manifest.get("module_a")
    if isinstance(mod_a, Mapping):
        model_a_name = html.escape(str(mod_a.get("model_name", "—")))
        backbone_a = (
            f" (<code>{html.escape(str(mod_a['backbone']))}</code>)"
            if mod_a.get("backbone")
            else ""
        )
        parts_a = [f"<div><strong>Modelo:</strong> <code>{model_a_name}</code>{backbone_a}</div>"]
        if mod_a.get("checkpoint_sha256"):
            sha = html.escape(str(mod_a["checkpoint_sha256"]))
            parts_a.append(
                f'<div><strong>Checkpoint SHA-256:</strong> <code class="sha">{sha}</code></div>'
            )
        if mod_a.get("predictions_sha256"):
            sha = html.escape(str(mod_a["predictions_sha256"]))
            parts_a.append(
                f'<div><strong>Predições SHA-256:</strong> <code class="sha">{sha}</code></div>'
            )
        cards.append(
            '<div class="prov-card"><h4>Módulo A — Leitura de Cocho (FBSI / SDSU)</h4>'
            + "".join(parts_a)
            + "</div>"
        )

    mod_b = manifest.get("module_b")
    if isinstance(mod_b, Mapping):
        model_b_name = html.escape(str(mod_b.get("model_name", "—")))
        parts_b = [f"<div><strong>Modelo Temporal:</strong> <code>{model_b_name}</code></div>"]
        if mod_b.get("checkpoint_sha256"):
            sha = html.escape(str(mod_b["checkpoint_sha256"]))
            parts_b.append(
                f'<div><strong>Checkpoint SHA-256:</strong> <code class="sha">{sha}</code></div>'
            )
        if mod_b.get("predictions_sha256"):
            sha = html.escape(str(mod_b["predictions_sha256"]))
            parts_b.append(
                f'<div><strong>Predições SHA-256:</strong> <code class="sha">{sha}</code></div>'
            )
        yolo = mod_b.get("yolo")
        if isinstance(yolo, Mapping):
            weights_name = (
                Path(str(yolo["weights_path"])).name if yolo.get("weights_path") else "YOLO"
            )
            parts_b.append(
                f"<div><strong>Detector:</strong> <code>{html.escape(weights_name)}</code></div>"
            )
            if yolo.get("checkpoint_sha256"):
                sha = html.escape(str(yolo["checkpoint_sha256"]))
                parts_b.append(
                    f'<div><strong>YOLO SHA-256:</strong> <code class="sha">{sha}</code></div>'
                )
        cards.append(
            '<div class="prov-card"><h4>Módulo B — Comportamento em Vídeo (CVB)</h4>'
            + "".join(parts_b)
            + "</div>"
        )

    if not cards:
        return (
            '<div class="provenance-empty">'
            "<strong>Proveniência do Bundle:</strong> manifesto registrado sem detalhes de modelo."
            "</div>"
        )
    return f'<div class="prov-grid">{"".join(cards)}</div>'


_STATIC_INDEX_HTML_TEMPLATE: str = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Painel Diário do Confinamento</title>
  <style>
    :root {
      --bg: #f5f6f1;
      --surface: #ffffff;
      --surface-alt: #f8faf6;
      --border: #dce3d6;
      --text: #18231c;
      --muted: #526258;
      --primary: #1b5e3a;
      --primary-soft: #e6f2eb;
      --notice-bg: #fff8e7;
      --notice-border: #d97706;
      --high-bg: #fee2e2;
      --high-fg: #991b1b;
      --med-bg: #fef3c7;
      --med-fg: #92400e;
      --ok-bg: #dcfce7;
      --ok-fg: #166534;
      --info-bg: #e0f2fe;
      --info-fg: #075985;
      --bar-feed: #16a34a;
      --bar-drink: #0284c7;
      --bar-rum: #d97706;
      --bar-rest: #94a3b8;
      --radius: 12px;
      --shadow: 0 2px 10px rgba(24, 35, 28, 0.05);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    code {
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.88em;
      background: rgba(24, 35, 28, 0.06);
      padding: 0.1em 0.35em;
      border-radius: 4px;
    }
    code.sha {
      word-break: break-all;
      font-size: 0.78em;
    }
    .container {
      max-width: 1180px;
      margin: 0 auto;
      padding: 1.5rem 1rem 3rem;
      display: grid;
      gap: 1.25rem;
    }
    .header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
    }
    .header h1 {
      margin: 0;
      font-size: clamp(1.5rem, 2.8vw, 2.05rem);
      color: var(--primary);
      letter-spacing: -0.02em;
    }
    .subtitle {
      margin: 0.2rem 0 0;
      color: var(--muted);
      font-size: 0.95rem;
    }
    .notice-banner {
      background: var(--notice-bg);
      border: 1px solid #f3cf87;
      border-left: 5px solid var(--notice-border);
      border-radius: var(--radius);
      padding: 1rem 1.15rem;
      box-shadow: var(--shadow);
    }
    .notice-banner p { margin: 0 0 0.65rem; font-size: 0.94rem; }
    .notice-banner p:last-child { margin-bottom: 0; }
    .notice-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      align-items: center;
      font-size: 0.85rem;
      color: #6b4407;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1.15rem 1.25rem;
      box-shadow: var(--shadow);
    }
    .card h2 {
      margin: 0 0 0.9rem;
      font-size: 1.15rem;
      color: var(--text);
    }
    .card h3 {
      margin: 0 0 0.75rem;
      font-size: 1rem;
      color: var(--text);
    }
    .table-wrap {
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 8px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.9rem;
      min-width: 640px;
    }
    th, td {
      padding: 0.62rem 0.75rem;
      text-align: left;
      border-bottom: 1px solid var(--border);
      vertical-align: middle;
    }
    th {
      background: var(--surface-alt);
      font-weight: 600;
      color: var(--muted);
      font-size: 0.82rem;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    tbody tr:last-child td { border-bottom: none; }
    .overview-row {
      cursor: pointer;
      transition: background-color 0.15s ease;
    }
    .overview-row:hover { background: #f2f7f3; }
    .overview-row.active-row { background: var(--primary-soft); }
    .pill {
      display: inline-block;
      padding: 0.16rem 0.55rem;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      white-space: nowrap;
    }
    .pill-alta { background: var(--high-bg); color: var(--high-fg); }
    .pill-media { background: var(--med-bg); color: var(--med-fg); }
    .pill-none { background: #e2e8f0; color: #334155; }
    .pill-aumentar { background: var(--ok-bg); color: var(--ok-fg); }
    .pill-manter { background: var(--info-bg); color: var(--info-fg); }
    .pill-reduzir { background: var(--high-bg); color: var(--high-fg); }
    .pill-origin { background: #fff; border: 1px solid #e6be73; color: #78350f; }
    .lot-tabs {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 0.65rem;
      margin-bottom: 1rem;
    }
    .lot-tab {
      appearance: none;
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--text);
      border-radius: 10px;
      padding: 0.72rem 0.85rem;
      text-align: left;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      gap: 0.25rem;
      transition: border-color 0.15s ease, background-color 0.15s ease, transform 0.1s ease;
    }
    .lot-tab:hover { border-color: var(--primary); background: #f1f7f3; }
    .lot-tab[aria-selected="true"] {
      border-color: var(--primary);
      background: var(--primary-soft);
      box-shadow: inset 0 0 0 1px var(--primary);
    }
    .lot-tab-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
      font-weight: 700;
      font-size: 0.96rem;
    }
    .lot-tab-sub {
      font-size: 0.82rem;
      color: var(--muted);
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
      gap: 0.7rem;
      margin-bottom: 1.1rem;
    }
    .kpi {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 0.7rem 0.85rem;
    }
    .kpi-label {
      font-size: 0.78rem;
      color: var(--muted);
      margin-bottom: 0.2rem;
    }
    .kpi-value {
      font-size: 1.2rem;
      font-weight: 700;
      color: var(--text);
    }
    .detail-stack {
      display: grid;
      gap: 1.1rem;
    }
    .alerts-list {
      display: grid;
      gap: 0.75rem;
    }
    .alert-card {
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 0.85rem 1rem;
      background: #fffdfb;
    }
    .alert-card.sev-alta { border-left: 4px solid #dc2626; background: #fff7f7; }
    .alert-card.sev-media { border-left: 4px solid #d97706; background: #fffbeb; }
    .alert-empty {
      border: 1px dashed var(--border);
      border-radius: 9px;
      padding: 0.85rem 1rem;
      color: var(--muted);
      background: var(--surface-alt);
    }
    .alert-head {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.5rem;
      margin-bottom: 0.45rem;
    }
    .alert-title { font-weight: 700; font-size: 0.96rem; }
    .alert-body p { margin: 0.25rem 0; font-size: 0.9rem; }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 0.9rem;
      margin-bottom: 0.75rem;
      font-size: 0.84rem;
      color: var(--muted);
    }
    .legend-item { display: inline-flex; align-items: center; gap: 0.35rem; }
    .swatch {
      width: 12px;
      height: 12px;
      border-radius: 3px;
      display: inline-block;
    }
    .bars-wrap {
      display: grid;
      gap: 0.55rem;
      margin-bottom: 1rem;
    }
    .bar-row {
      display: grid;
      grid-template-columns: 56px 1fr auto;
      gap: 0.65rem;
      align-items: center;
      font-size: 0.85rem;
    }
    .bar-hour { font-weight: 600; color: var(--text); }
    .bar-track {
      height: 20px;
      background: #e9eee6;
      border-radius: 6px;
      overflow: hidden;
      display: flex;
      width: 100%;
      border: 1px solid var(--border);
    }
    .bar-seg { height: 100%; transition: width 0.2s ease; }
    .bar-values {
      font-size: 0.8rem;
      color: var(--muted);
      white-space: nowrap;
    }
    .mini-bar-wrap {
      display: flex;
      align-items: center;
      gap: 0.45rem;
    }
    .mini-track {
      width: 58px;
      height: 8px;
      background: #e9eee6;
      border-radius: 999px;
      overflow: hidden;
      flex-shrink: 0;
    }
    .mini-fill { height: 100%; border-radius: 999px; }
    .footer {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1.15rem 1.25rem;
      box-shadow: var(--shadow);
      display: grid;
      gap: 0.9rem;
      font-size: 0.88rem;
    }
    .prov-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 0.8rem;
    }
    .prov-card {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.75rem 0.9rem;
      display: grid;
      gap: 0.35rem;
    }
    .prov-card h4 { margin: 0 0 0.2rem; font-size: 0.92rem; color: var(--primary); }
    .licenses-list {
      margin: 0;
      padding-left: 1.15rem;
      color: var(--muted);
    }
    @media (max-width: 720px) {
      .bar-row { grid-template-columns: 48px 1fr; }
      .bar-values { grid-column: 1 / -1; }
    }
  </style>
</head>
<body>
  <main class="container">
    <header class="header">
      <div>
        <h1>Painel Diário do Confinamento</h1>
        <p class="subtitle">
          Leitura de cocho (SDSU — Módulo A) e comportamento bovino em vídeo (Módulo B)
        </p>
      </div>
    </header>

    <section id="rnf06-notice-banner" class="notice-banner" aria-label="Aviso obrigatório RNF06">
      __RNF06_BANNER_HTML__
    </section>

    <section class="card" aria-labelledby="overview-heading">
      <h2 id="overview-heading">Visão Geral dos Lotes</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Lote</th>
              <th>Perfil Simulado</th>
              <th>Escore Médio SDSU</th>
              <th>Ação Predominante</th>
              <th>Alimentação (min/h)</th>
              <th>Água (min/h)</th>
              <th>Ruminação (min/h)</th>
              <th>Alertas</th>
              <th>Maior Severidade</th>
            </tr>
          </thead>
          <tbody id="overview-tbody"></tbody>
        </table>
      </div>
    </section>

    <section class="card" aria-labelledby="detail-heading">
      <h2 id="detail-heading">Detalhamento por Lote</h2>
      <div id="lot-tabs" class="lot-tabs" role="tablist" aria-label="Selecionar Lote"></div>

      <div id="lot-detail" class="detail-stack">
        <div id="lot-kpis"></div>

        <div>
          <h3>Alertas de Manejo</h3>
          <div id="lot-alerts" class="alerts-list"></div>
        </div>

        <div>
          <h3>Leituras Diárias de Cocho (FBSI — Escala SDSU)</h3>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Horário</th>
                  <th>Amostra FBSI (name_id)</th>
                  <th>Fazenda</th>
                  <th>Escore SDSU</th>
                  <th>Confiança</th>
                  <th>Ação Recomendada</th>
                </tr>
              </thead>
              <tbody id="bunk-tbody"></tbody>
            </table>
          </div>
        </div>

        <div>
          <h3>Comportamento Horário (min/h) e Rastreabilidade CVB</h3>
          <div class="legend" aria-label="Legenda de comportamentos">
            <span class="legend-item">
              <span class="swatch" style="background: var(--bar-feed)"></span>Alimentação (grazing)
            </span>
            <span class="legend-item">
              <span class="swatch" style="background: var(--bar-drink)"></span>Água (drinking)
            </span>
            <span class="legend-item">
              <span class="swatch" style="background: var(--bar-rum)"></span>Ruminação (ruminating)
            </span>
            <span class="legend-item">
              <span class="swatch" style="background: var(--bar-rest)"></span>
              Descanso / Outros (resting)
            </span>
          </div>
          <div id="hourly-bars" class="bars-wrap"></div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Hora</th>
                  <th>Alimentação (min/h)</th>
                  <th>Água (min/h)</th>
                  <th>Ruminação (min/h)</th>
                  <th>Descanso / Outros (min/h)</th>
                  <th>Clipes CVB</th>
                </tr>
              </thead>
              <tbody id="hourly-tbody"></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <footer id="provenance-footer" class="footer">
      <div>
        <h3 style="margin: 0 0 0.55rem;">Proveniência dos Modelos e Predições</h3>
        __PROVENANCE_HTML__
      </div>
      <div>
        <h3 style="margin: 0 0 0.45rem;">Licenças (<code>RNF07</code>)</h3>
        <ul class="licenses-list">
          <li><strong>Código-fonte do painel e empacotamento:</strong> MIT</li>
          <li><strong>Dataset FBSI (UFMG/UFJF):</strong> CC BY 4.0</li>
          <li><strong>Dataset CVB (CSIRO):</strong> CC BY-NC-SA 4.0</li>
        </ul>
      </div>
    </footer>
  </main>

  <noscript>
    <p style="max-width:1180px;margin:0 auto 2rem;padding:0 1rem;color:#991b1b;">
      Ative o JavaScript no navegador para interagir com as abas dos lotes Lote 01 a Lote 04.
    </p>
  </noscript>

  <script id="simulated-day-data" type="application/json">__SIMULATED_DAY_JSON__</script>
  <script>
    (function () {
      function escapeHtml(value) {
        return String(value == null ? "" : value)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;")
          .replace(/'/g, "&#39;");
      }

      function actionPill(action) {
        var norm = String(action || "").toLowerCase();
        var cls = norm === "aumentar"
          ? "pill-aumentar"
          : (norm === "reduzir" ? "pill-reduzir" : "pill-manter");
        return '<span class="pill ' + cls + '">' + escapeHtml(action) + "</span>";
      }

      function severityPill(severity, label) {
        var norm = String(severity || "").toLowerCase();
        var cls = norm === "alta" ? "pill-alta" : (norm === "media" ? "pill-media" : "pill-none");
        var text = label || (norm === "alta" ? "ALTA" : (norm === "media" ? "MÉDIA" : "Nenhum"));
        return '<span class="pill ' + cls + '">' + escapeHtml(text) + "</span>";
      }

      function miniBarCell(val, colorVar) {
        var num = Number(val || 0);
        var pct = Math.max(0, Math.min(100, (num / 60.0) * 100.0));
        return (
          '<div class="mini-bar-wrap">' +
            '<div class="mini-track">' +
              '<div class="mini-fill" style="width:' + pct.toFixed(1) +
              "%;background:" + colorVar + ';"></div>' +
            "</div>" +
            "<span>" + num.toFixed(1) + "</span>" +
          "</div>"
        );
      }

      var dataEl = document.getElementById("simulated-day-data");
      if (!dataEl) return;
      var payload = JSON.parse(dataEl.textContent);
      var lots = Array.isArray(payload.lots) ? payload.lots : [];
      if (!lots.length) return;

      var selectedLotId = lots[0].lot_id;

      function renderOverview() {
        var tbody = document.getElementById("overview-tbody");
        tbody.innerHTML = lots.map(function (lot) {
          var s = lot.summary || {};
          var rowCls = "overview-row" + (lot.lot_id === selectedLotId ? " active-row" : "");
          return (
            '<tr class="' + rowCls + '" data-lot-id="' + escapeHtml(lot.lot_id) + '">' +
              "<td><strong>" + escapeHtml(lot.lot_id) + "</strong></td>" +
              "<td>" + escapeHtml(lot.profile_label) + "</td>" +
              "<td>" + Number(s.mean_bunk_score || 0).toFixed(2) + "</td>" +
              "<td>" + actionPill(s.predominant_action) + "</td>" +
              "<td>" + Number(s.avg_feeding_minutes || 0).toFixed(1) + "</td>" +
              "<td>" + Number(s.avg_drinking_minutes || 0).toFixed(1) + "</td>" +
              "<td>" + Number(s.avg_ruminating_minutes || 0).toFixed(1) + "</td>" +
              "<td>" + Number(s.alert_count || 0) + "</td>" +
              "<td>" + severityPill(s.highest_severity, s.highest_severity_label) + "</td>" +
            "</tr>"
          );
        }).join("");

        Array.prototype.forEach.call(tbody.querySelectorAll("tr[data-lot-id]"), function (row) {
          row.addEventListener("click", function () {
            selectLot(row.getAttribute("data-lot-id"));
          });
        });
      }

      function renderTabs() {
        var tabsEl = document.getElementById("lot-tabs");
        tabsEl.innerHTML = lots.map(function (lot) {
          var s = lot.summary || {};
          var sel = lot.lot_id === selectedLotId ? "true" : "false";
          var sevBadge = severityPill(s.highest_severity, s.highest_severity_label);
          return (
            '<button type="button" role="tab" class="lot-tab" aria-selected="' + sel +
            '" data-lot-id="' + escapeHtml(lot.lot_id) + '">' +
              '<span class="lot-tab-head"><span>' + escapeHtml(lot.lot_id) + "</span>" +
              sevBadge + "</span>" +
              '<span class="lot-tab-sub">' + escapeHtml(lot.profile_label) + "</span>" +
            "</button>"
          );
        }).join("");

        var buttons = tabsEl.querySelectorAll("button[data-lot-id]");
        Array.prototype.forEach.call(buttons, function (btn, idx) {
          btn.addEventListener("click", function () {
            selectLot(btn.getAttribute("data-lot-id"));
          });
          btn.addEventListener("keydown", function (ev) {
            if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
              var delta = ev.key === "ArrowRight" ? 1 : -1;
              var nextIdx = (idx + delta + buttons.length) % buttons.length;
              buttons[nextIdx].focus();
              selectLot(buttons[nextIdx].getAttribute("data-lot-id"));
            }
          });
        });
      }

      function kpiCard(label, valHtml) {
        return (
          '<div class="kpi"><div class="kpi-label">' + label +
          '</div><div class="kpi-value">' + valHtml + "</div></div>"
        );
      }

      function renderLotDetail() {
        var lot = lots.filter(function (item) {
          return item.lot_id === selectedLotId;
        })[0] || lots[0];
        var s = lot.summary || {};
        var sevBadge = severityPill(s.highest_severity, s.highest_severity_label);

        document.getElementById("lot-kpis").innerHTML =
          "<h3>" + escapeHtml(lot.lot_name) + "</h3>" +
          '<div class="kpi-grid">' +
            kpiCard("Escore Médio SDSU", Number(s.mean_bunk_score || 0).toFixed(2)) +
            kpiCard("Ação Predominante", actionPill(s.predominant_action)) +
            kpiCard("Alimentação Média", Number(s.avg_feeding_minutes || 0).toFixed(1) + " min/h") +
            kpiCard("Água Média", Number(s.avg_drinking_minutes || 0).toFixed(1) + " min/h") +
            kpiCard(
              "Ruminação Média", Number(s.avg_ruminating_minutes || 0).toFixed(1) + " min/h"
            ) +
            kpiCard("Alertas Ativos", Number(s.alert_count || 0) + " " + sevBadge) +
          "</div>";

        var alerts = Array.isArray(lot.alerts) ? lot.alerts : [];
        var alertsEl = document.getElementById("lot-alerts");
        if (!alerts.length) {
          alertsEl.innerHTML = '<div class="alert-empty">Nenhum alerta ativo para este lote.</div>';
        } else {
          alertsEl.innerHTML = alerts.map(function (alert) {
            var sevClass = alert.severity === "alta" ? "sev-alta" : "sev-media";
            return (
              '<article class="alert-card ' + sevClass + '">' +
                '<div class="alert-head">' +
                  severityPill(alert.severity, alert.severity_label) +
                  '<span class="alert-title">' + escapeHtml(alert.title) + "</span>" +
                  "<code>" + escapeHtml(alert.rule_id) + "</code>" +
                "</div>" +
                '<div class="alert-body">' +
                  "<p><strong>Diagnóstico:</strong> " + escapeHtml(alert.message) + "</p>" +
                  "<p><strong>Recomendação:</strong> " + escapeHtml(alert.recommendation) + "</p>" +
                "</div>" +
              "</article>"
            );
          }).join("");
        }

        var readings = Array.isArray(lot.bunk_readings) ? lot.bunk_readings : [];
        document.getElementById("bunk-tbody").innerHTML = readings.map(function (r) {
          var confText = r.confidence == null ? "—" : Number(r.confidence).toFixed(2);
          return (
            "<tr>" +
              "<td><strong>" + escapeHtml(r.feeding_time) + "</strong></td>" +
              "<td><code>" + escapeHtml(r.name_id || "—") + "</code></td>" +
              "<td>" + escapeHtml(r.farm == null ? "—" : r.farm) + "</td>" +
              "<td>" + Number(r.score || 0).toFixed(1) + "</td>" +
              "<td>" + escapeHtml(confText) + "</td>" +
              "<td>" + actionPill(r.action) + "</td>" +
            "</tr>"
          );
        }).join("");

        var hours = Array.isArray(lot.hourly_activities) ? lot.hourly_activities : [];
        function barSeg(pct, colorVar) {
          return '<div class="bar-seg" style="width:' + pct.toFixed(2) +
            "%;background:" + colorVar + ';"></div>';
        }
        document.getElementById("hourly-bars").innerHTML = hours.map(function (h) {
          var feed = Number(h.feeding_minutes || 0);
          var drink = Number(h.drinking_minutes || 0);
          var rum = Number(h.ruminating_minutes || 0);
          var rest = Number(h.resting_minutes || 0);
          var pFeed = Math.max(0, (feed / 60.0) * 100.0);
          var pDrink = Math.max(0, (drink / 60.0) * 100.0);
          var pRum = Math.max(0, (rum / 60.0) * 100.0);
          var pRest = Math.max(0, 100.0 - pFeed - pDrink - pRum);
          var summaryText = "Alim " + feed.toFixed(1) + " · Água " + drink.toFixed(1) +
            " · Rum " + rum.toFixed(1) + " · Desc " + rest.toFixed(1) + " min/h";
          return (
            '<div class="bar-row">' +
              '<span class="bar-hour">' + escapeHtml(h.hour_label) + "</span>" +
              '<div class="bar-track" title="' + escapeHtml(summaryText) + '">' +
                barSeg(pFeed, "var(--bar-feed)") +
                barSeg(pDrink, "var(--bar-drink)") +
                barSeg(pRum, "var(--bar-rum)") +
                barSeg(pRest, "var(--bar-rest)") +
              "</div>" +
              '<span class="bar-values">' + summaryText + "</span>" +
            "</div>"
          );
        }).join("");

        document.getElementById("hourly-tbody").innerHTML = hours.map(function (h) {
          var clips = Array.isArray(h.clip_ids) && h.clip_ids.length ? h.clip_ids.join(", ") : "—";
          return (
            "<tr>" +
              "<td><strong>" + escapeHtml(h.hour_label) + "</strong></td>" +
              "<td>" + miniBarCell(h.feeding_minutes, "var(--bar-feed)") + "</td>" +
              "<td>" + miniBarCell(h.drinking_minutes, "var(--bar-drink)") + "</td>" +
              "<td>" + miniBarCell(h.ruminating_minutes, "var(--bar-rum)") + "</td>" +
              "<td>" + miniBarCell(h.resting_minutes, "var(--bar-rest)") + "</td>" +
              "<td><code>" + escapeHtml(clips) + "</code></td>" +
            "</tr>"
          );
        }).join("");
      }

      function selectLot(lotId) {
        if (!lotId) return;
        selectedLotId = lotId;
        renderOverview();
        renderTabs();
        renderLotDetail();
      }

      selectLot(selectedLotId);
    })();
  </script>
</body>
</html>
"""


def _render_static_index_html(payload: Mapping[str, Any], *, raw_json: str) -> str:
    notice = payload["notice"]
    rnf06_html = (
        f"<p>{_markdown_inline_to_html(str(notice['rnf06_text']))}</p>"
        '<div class="notice-meta">'
        '<span class="pill pill-origin"><strong>Origem:</strong> '
        f"<code>{html.escape(str(payload['data_origin']))}</code></span>"
        f"<span>{html.escape(str(notice['origin_description']))}</span>"
        f"<span><code>schema_version={html.escape(str(payload['schema_version']))}</code></span>"
        f"<span><code>seed={html.escape(str(payload['seed']))}</code></span>"
        "</div>"
    )
    provenance_html = _render_provenance_footer_html(payload)
    safe_embedded_json = raw_json.strip().replace("</", "<\\/").replace("<!--", "<\\!--")
    return (
        _STATIC_INDEX_HTML_TEMPLATE.replace("__RNF06_BANNER_HTML__", rnf06_html)
        .replace("__PROVENANCE_HTML__", provenance_html)
        .replace("__SIMULATED_DAY_JSON__", safe_embedded_json)
    )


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

    def _populate_gradio(staging_dir: Path) -> None:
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

    copied_files = _write_atomic_space_dir(output_path, _populate_gradio)
    return {
        "output_dir": str(output_path),
        "data_origin": data_origin,
        "sdk_version": resolved_sdk_version,
        "has_bundle_manifest": manifest_json is not None,
        "files": copied_files,
    }


def build_hf_static_space_bundle(
    output_dir: Path | str = DEFAULT_SPACE_OUTPUT_DIR,
    *,
    splits_dir: Path | str = DEFAULT_SPLITS_DIR,
    bundle_dir: Path | str = DEFAULT_BUNDLE_DIR,
    allow_demo_fallback: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Monta diretório Static Space (sdk: static / index.html) zero-dependência."""
    from app.simulated_day import (
        ENV_MODULE_A_TEST_CSV,
        ENV_MODULE_B_TEST_PARQUET,
        load_simulated_day,
    )

    output_path = Path(output_dir)
    splits_path = Path(splits_dir)
    bundle_path = Path(bundle_dir)

    module_a_csv, module_b_parquet, manifest_json, manifest_obj = _validate_bundle_guard(
        splits_path=splits_path,
        bundle_path=bundle_path,
        allow_demo_fallback=allow_demo_fallback,
    )

    if (
        module_a_csv is not None
        and module_b_parquet is not None
        and (
            os.environ.get(ENV_MODULE_A_TEST_CSV, "").strip()
            or os.environ.get(ENV_MODULE_B_TEST_PARQUET, "").strip()
        )
    ):
        simulated_day = load_simulated_day(
            module_a_csv=module_a_csv,
            module_b_parquet=module_b_parquet,
            splits_dir=splits_path,
            bundle_dir=bundle_path,
            seed=seed,
        )
    else:
        simulated_day = load_simulated_day(
            splits_dir=splits_path,
            bundle_dir=bundle_path,
            seed=seed,
        )

    if not allow_demo_fallback and simulated_day.data_origin != "frozen_test_predictions":
        raise ValueError(
            f"Origem de dados inválida no Space estático de produção: "
            f"{simulated_day.data_origin!r}. Esperado 'frozen_test_predictions'."
        )

    payload = _serialize_simulated_day(simulated_day, manifest_obj=manifest_obj)
    raw_json = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    index_html = _render_static_index_html(payload, raw_json=raw_json)
    readme_md = _render_static_space_readme(data_origin=simulated_day.data_origin)

    def _populate_static(staging_dir: Path) -> None:
        (staging_dir / "README.md").write_text(readme_md, encoding="utf-8")
        (staging_dir / STATIC_DATA_FILENAME).write_text(raw_json, encoding="utf-8")
        (staging_dir / STATIC_INDEX_FILENAME).write_text(index_html, encoding="utf-8")
        if manifest_json is not None:
            space_bundle_dir = staging_dir / "outputs" / "panel_test_bundle"
            space_bundle_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(manifest_json, space_bundle_dir / BUNDLE_MANIFEST_FILENAME)

    copied_files = _write_atomic_space_dir(output_path, _populate_static)
    return {
        "output_dir": str(output_path),
        "sdk": "static",
        "data_origin": simulated_day.data_origin,
        "schema_version": simulated_day.schema_version,
        "seed": simulated_day.seed,
        "num_lots": len(simulated_day.lots),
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


def _parse_frontmatter(readme_path: Path) -> dict[str, Any]:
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
    return frontmatter


def _parse_and_validate_frontmatter(readme_path: Path) -> dict[str, Any]:
    frontmatter = _parse_frontmatter(readme_path)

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


def _parse_and_validate_static_frontmatter(readme_path: Path) -> dict[str, Any]:
    frontmatter = _parse_frontmatter(readme_path)

    if frontmatter.get("sdk") != "static":
        raise ValueError(
            f"Frontmatter deve definir sdk == 'static'; obtido {frontmatter.get('sdk')!r}."
        )
    if frontmatter.get("app_file") != STATIC_INDEX_FILENAME:
        raise ValueError(
            f"Frontmatter deve definir app_file == '{STATIC_INDEX_FILENAME}'; "
            f"obtido {frontmatter.get('app_file')!r}."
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


_EMBEDDED_DATA_SCRIPT_RE = re.compile(
    r"<script\b(?=[^>]*\bid\s*=\s*[\"']simulated-day-data[\"'])"
    r"(?=[^>]*\btype\s*=\s*[\"']application/json[\"'])[^>]*>(.*?)</script>",
    re.DOTALL | re.IGNORECASE,
)
_ALL_SCRIPT_TAGS_RE = re.compile(r"<script\b[^>]*>.*?</script>", re.DOTALL | re.IGNORECASE)
_EXTERNAL_SCRIPT_RE = re.compile(r"<script\b[^>]*\bsrc\s*=", re.IGNORECASE)
_EXTERNAL_LINK_RE = re.compile(r"<link\b[^>]*\bhref\s*=\s*[\"']https?://", re.IGNORECASE)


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
        _validate_manifest_file(manifest_path)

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


def verify_hf_static_space_bundle(
    space_dir: Path | str,
    *,
    allow_demo_fallback: bool = False,
) -> dict[str, Any]:
    """Valida integridade, frontmatter, JSON embutido e aviso RNF06 do Static Space."""
    space_path = Path(space_dir).resolve()
    if not space_path.is_dir():
        raise FileNotFoundError(f"Diretório do Static Space não encontrado: {space_path}")

    required_files = ("README.md", STATIC_INDEX_FILENAME, STATIC_DATA_FILENAME)
    missing_files = [rel for rel in required_files if not (space_path / rel).is_file()]
    if missing_files:
        raise FileNotFoundError(
            f"Arquivos obrigatórios ausentes em {space_path}: {', '.join(missing_files)}"
        )

    manifest_path = space_path / "outputs" / "panel_test_bundle" / BUNDLE_MANIFEST_FILENAME
    if manifest_path.is_file():
        _validate_manifest_file(manifest_path)

    frontmatter = _parse_and_validate_static_frontmatter(space_path / "README.md")

    data_path = space_path / STATIC_DATA_FILENAME
    try:
        external_data = json.loads(data_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{STATIC_DATA_FILENAME} inválido em {data_path}: {exc}") from exc
    if not isinstance(external_data, dict):
        raise ValueError(f"{STATIC_DATA_FILENAME} deve ser um objeto JSON: {data_path}")

    index_path = space_path / STATIC_INDEX_FILENAME
    html_text = index_path.read_text(encoding="utf-8")

    if _EXTERNAL_SCRIPT_RE.search(html_text) or _EXTERNAL_LINK_RE.search(html_text):
        raise ValueError(
            f"Dependência externa de script/stylesheet proibida no Static Space: {index_path}"
        )

    embed_match = _EMBEDDED_DATA_SCRIPT_RE.search(html_text)
    if embed_match is None:
        raise ValueError(
            'Script embutido <script id="simulated-day-data" type="application/json"> '
            f"ausente em {index_path}."
        )
    try:
        embedded_data = json.loads(embed_match.group(1))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"JSON inválido no bloco #simulated-day-data de {index_path}: {exc}"
        ) from exc
    if not isinstance(embedded_data, dict):
        raise ValueError(f"Bloco #simulated-day-data em {index_path} deve ser um objeto JSON.")

    if embedded_data != external_data:
        raise ValueError(
            f"Conteúdo de {STATIC_DATA_FILENAME} diverge do JSON embutido em {index_path}."
        )

    data_origin = embedded_data.get("data_origin")
    if not allow_demo_fallback and data_origin != "frozen_test_predictions":
        raise ValueError(
            f"Origem de dados inválida no Static Space de produção: {data_origin!r}. "
            "Esperado 'frozen_test_predictions'."
        )
    if allow_demo_fallback and data_origin not in {
        "frozen_test_predictions",
        "demo_test_metadata",
    }:
        raise ValueError(f"Origem de dados desconhecida no Static Space: {data_origin!r}.")

    lots = embedded_data.get("lots")
    if not isinstance(lots, list) or len(lots) != 4:
        lot_count = len(lots) if isinstance(lots, list) else None
        raise ValueError(
            f"Static Space deve conter exatamente 4 lotes em lots; obtido {lot_count!r}."
        )

    visible_html = _ALL_SCRIPT_TAGS_RE.sub("", html_text)
    rnf06_ok = (
        "RNF06" in visible_html
        and "dia simulado" in visible_html.lower()
        and "FBSI" in visible_html
        and "CVB" in visible_html
        and str(data_origin) in visible_html
    )
    if not rnf06_ok:
        raise ValueError(
            f"Aviso permanente RNF06 (dia simulado, FBSI, CVB, {data_origin}) "
            f"ausente no HTML visível de {index_path}."
        )

    return {
        "status": "ok",
        "sdk": "static",
        "space_dir": str(space_path),
        "allow_demo_fallback": allow_demo_fallback,
        "frontmatter": frontmatter,
        "data_origin": data_origin,
        "schema_version": embedded_data.get("schema_version"),
        "seed": embedded_data.get("seed"),
        "num_lots": len(lots),
        "rnf06_notice_present": True,
        "has_bundle_manifest": manifest_path.is_file(),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Empacota e verifica bundle CPU-only do painel para Hugging Face Spaces."
    )
    parser.add_argument(
        "--sdk",
        choices=VALID_SPACE_SDKS,
        default="gradio",
        help="SDK do Space Hugging Face a empacotar/verificar (padrão: gradio).",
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
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Semente determinística da simulação para --sdk static (padrão: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--allow-demo-fallback",
        action="store_true",
        help="Permite montar/verificar sem predições congeladas (apenas testes isolados).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Executa verificação isolada após montar o bundle.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Executa apenas a verificação isolada sobre --output-dir existente.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint CLI do empacotador/verificador Hugging Face Spaces."""
    args = _build_arg_parser().parse_args(argv)
    try:
        if not args.verify_only:
            if args.sdk == "static":
                build_info = build_hf_static_space_bundle(
                    output_dir=args.output_dir,
                    splits_dir=args.splits_dir,
                    bundle_dir=args.bundle_dir,
                    allow_demo_fallback=args.allow_demo_fallback,
                    seed=args.seed,
                )
                print(
                    f"[OK] Bundle Space estatico gerado em {build_info['output_dir']} "
                    f"(sdk=static, origin={build_info['data_origin']}, seed={build_info['seed']})"
                )
            else:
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
            if args.sdk == "static":
                verify_info = verify_hf_static_space_bundle(
                    args.output_dir,
                    allow_demo_fallback=args.allow_demo_fallback,
                )
                print(
                    f"[OK] Verificacao Space estatico concluida: "
                    f"origin={verify_info['data_origin']}, lots={verify_info['num_lots']}, "
                    f"rnf06={verify_info['rnf06_notice_present']}"
                )
            else:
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
