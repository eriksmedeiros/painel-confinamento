# Relatório Técnico — Issue #8 (Módulo B: Detecção, Rastreamento e Extração Única de Features do CVB)

- **Issue / Épico:** Issue #8 (`US06` / `RF03` / `RF04` / `RNF01`–`RNF04` / `RNF08`) — Épico E03 (Módulo B — Comportamento no Curral)
- **Branch / Commit de execução:** `feature/8-detecção-rastreamento-e-extração-de-dados-dos-videos` (`249970f`)
- **Ambiente de execução GPU:** Google Colab — **NVIDIA L4** (`22.563 MiB` VRAM), Python 3.13, PyTorch `2.14.1+cu130`, Ultralytics `8.4.230`, `timm 1.0.31`, `mlflow 3.18.0`, `pyarrow 23.0.1`
- **Decisões Arquiteturais:**
  - [ADR-0002](../adr/0002-divisao-cvb-estrita-por-clipe-estratificada-por-beh-code.md) / [ADR-0003](../adr/0003-splits-versionados-csv-e-api-carregamento-unica.md) — splits congelados por `clip_id` carregados exclusivamente via `load_cvb_split()`
  - [ADR-0004](../adr/0004-conversao-coco-para-yolo-classe-unica-clamping-e-hidden.md) / [ADR-0005](../adr/0005-layout-yolo-achatado-e-empacotamento-zip-hibrido-cvb.md) — derivado `5 fps`, `640×360`, classe única `0: cow` (`cvb_yolo_5fps_640.zip`)
  - [ADR-0008](../adr/0008-mlflow-file-store-no-drive-e-segregacao-de-checkpoints.md) — MLflow em modo *file store* no Google Drive e segregação obrigatória de checkpoints fora de `mlflow/mlruns/`
  - [ADR-0010](../adr/0010-extrator-visual-desacoplado-e-contrato-features-modulo-b.md) — extrator visual `timm` (`resnet18`, `512-d`, `float16`) e contrato `.npy`/`.parquet` por split
  - [ADR-0011](../adr/0011-rastreamento-intra-clipe-com-reset-e-contingencia-frame-fallback.md) — rastreamento intra-clipe com reset obrigatório por `clip_id`, plano de contingência `frame_fallback` e passagem cega no `test`
- **Isolamento do conjunto de teste (`RNF02`):** **100% preservado**. O fine-tuning do detector bloqueia explicitamente `eval_split != "val"`, todas as métricas de detecção (`val_mAP50`) e consistência de rastreamento (`val_track_consistency.json` + amostras visuais) foram computadas **exclusivamente em `val`**, e o split `test` passou apenas por inferência *forward* cega para persistir `test_features.npy` e `test_tracks.parquet` (sem métricas de avaliação ou *contact sheets*).

---

## 1. Índice Compacto de Ground Truth a 5 fps (`cvb_gt_5fps.parquet`)

Gerado localmente em modo somente leitura via `python -m data.cvb_gt_index` sobre `dados/CVB_dataset/annotations/` e os splits congelados (`data/splits/cvb_{train,val,test}.csv`), aplicando `stride = 6` e *clamping* em `[0, 1]` idênticos à Issue #4 (`ADR-0004`):

- **Arquivo gerado:** `dados/derived/cvb_gt_5fps.parquet` (`1,70 MiB` / `1.777.783` bytes), replicado em `/content/drive/MyDrive/painel-confinamento/dados/cvb_gt_5fps.parquet`.
- **Paridade exata com Issue #4:** **`194.037` caixas** (`train`: `137.324`, `val`: `26.575`, `test`: `30.138`) em `449` clipes com anotações não vazias (`53` clipes com quadros vazios sem bovinos, totalizando os `502` clipes / `37.640` quadros do CVB a `5 fps`), com `100%` de preenchimento de `gt_track_id` e `behavior` (incluindo `18.016` anotações `"hidden"`) e interseção zero de `clip_id` entre splits.

---

## 2. Fine-tuning do Detector YOLO (`RF03` / `ADR-0008`)

Executado no Google Colab (GPU **NVIDIA L4**) sobre o derivado `cvb_yolo_5fps_640.zip` descompactado no disco local (`/content/cvb_yolo/`, `30,2 s`, `37.640` imagens):

```bash
python -m train.train_yolo_cvb \
  --data-yaml /content/cvb_yolo/data.yaml \
  --model yolo11n.pt \
  --epochs 25 \
  --imgsz 640 \
  --batch 32 \
  --patience 8 \
  --workers 4 \
  --seed 42 \
  --eval-split val \
  --project-dir /content/runs/yolo_cvb \
  --run-name yolo11n_cvb_seed42 \
  --checkpoints-dir /content/drive/MyDrive/painel-confinamento/checkpoints \
  --summary-out /content/yolo_cvb_summary.json
```

### Métricas na Validação (`split="val"`, `5.621` quadros, `26.575` instâncias `cow`)

| Indicador | Valor (`val`) | Observação |
| --- | ---: | --- |
| **`val_mAP50`** | **`0.8659`** (`86,59%`) | Métrica primária do detector (`US06` / `RF03`) |
| **`val_mAP50_95`** | **`0.6067`** (`60,67%`) | IoU médio `[0.50:0.95]` |
| **`val_precision`** | **`0.8440`** (`84,40%`) | Precisão na classe `0: cow` |
| **`val_recall`** | **`0.8843`** (`88,43%`) | Revocação (incluindo bovinos `hidden`) |
| **Tempo de treino (L4)** | **`2.344,56 s`** (`39,08 min`) | `25` épocas, `rect=True`, `seed=42` (`RNF01`/`RNF03`) |
| **Latência de inferência (L4)** | **`0,7 ms/imagem`** | `0,1 ms` pré + `0,7 ms` inferência + `0,1 ms` pós |

### Artefatos e Conformidade MLflow (`ADR-0008`)

- **Checkpoint congelado:** `/content/drive/MyDrive/painel-confinamento/checkpoints/modulo_b/yolo_cvb_yolo11n_seed42_best.pt`
- **SHA-256 do checkpoint:** `f201850ad55699198c7a753fb0a56fe7d6d16c4f0dac5c5d5c542dff851a969f`
- **MLflow Tracking URI:** `file:///content/drive/MyDrive/painel-confinamento/mlflow/mlruns`
- **Experimento / Run ID:** `modulo-b-curral` / `8f6db27c1ab44a40bb9da7de770f032c` (`split="val"`)
- **Auditoria `ADR-0008`:** `0` arquivos `.pt`/`.pth`/`.npy`/`.parquet` gravados dentro de `mlflow/mlruns/`.

---

## 3. Rastreamento Intra-Clipe e Auditoria de Consistência de IDs na Validação (`RF04` / `ADR-0011`)

Com o detector congelado pela validação, executou-se o rastreamento intra-clipe em modo principal **`bytetrack`** (`ultralytics` `bytetrack.yaml`, `conf=0.25`, `iou_threshold=0.50`, reinicialização obrigatória do estado do rastreador em toda fronteira de `clip_id`) acoplado ao extrator visual **`resnet18`** congelado do `timm` (`512-d`, `float16`, *padding* contextual de `10%`, `224×224`, `batch_size=256`):

```bash
python -m train.extract_cvb_features \
  --dataset-dir /content/cvb_yolo \
  --output-dir /content/cvb_features_bytetrack \
  --gt-index /content/cvb_gt_5fps.parquet \
  --mode bytetrack \
  --detector-weights /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_b/yolo_cvb_yolo11n_seed42_best.pt \
  --tracker bytetrack.yaml \
  --conf 0.25 \
  --iou-threshold 0.50 \
  --imgsz 640 \
  --backbone resnet18 \
  --crop-padding 0.10 \
  --image-size 224 \
  --batch-size 256 \
  --seed 42 \
  --max-sample-clips 4 \
  --frames-per-clip 4 \
  --log-mlflow
```

### Métricas Quantitativas de Consistência na Validação (`val_track_consistency.json`, `split="val"` apenas)

| Métrica (`val`) | Valor | Interpretação |
| --- | ---: | --- |
| **Clipes com detecções (`val`)** | `68` (de `75` clipes de `val`) | `7` clipes sem animais anotados/detectados |
| **Detecções rastreadas (`val`)** | `28.989` | Total de caixas extraídas na validação |
| **Trajetórias distintas `(clip_id, track_id)`** | `448` | Isoladas por fronteira de `clip_id` |
| **Comprimento da trajetória (mediana / média)** | **`75,0` / `64,71` quadros** | Mediana cobre integralmente os `15 s` (`75` quadros a `5 fps`) |
| **Comprimento mínimo / máximo** | `1` / `75` quadros | Limite superior exatamente igual ao tamanho do clipe |
| **`track_purity`** | **`0.9598` (`95,98%`)** | Alta pureza de associação a um único `gt_track_id` |
| **`fragmentation`** | **`1.0667`** | Muito próxima do ideal (`1,00` = sem fragmentação) |
| **`gt_coverage_rate`** | **`0.8981` (`89,81%`)** | Cobertura das instâncias GT na validação |
| **`gt_match_rate`** | **`0.8233` (`82,33%`)** | Fração de detecções rastreadas casadas (`IoU >= 0.50`) |
| **`id_switches`** | **`49`** (`0,17%` das detecções) | Baixíssima taxa de troca de identificador ao longo dos clipes |

### Amostras Visuais Anotadas (`val` apenas)

Foram renderizados `4` *contact sheets* JPEG (`4` quadros uniformemente espaçados por clipe, caixas coloridas + rótulos `ID:<track_id>`) salvos em `/content/drive/MyDrive/painel-confinamento/dados/cvb_features_bytetrack/val_tracking_samples/` (fora de `mlflow/mlruns/`):

- `val_tracking_samples/0040_arm01_gopro1_20200322_233642_beh7_ani8_ins1_cut_1_tracking_sample.jpg` (`0,18 MB`)
- `val_tracking_samples/0089_arm01_gopro1_20200323_002948_beh7_ani2_ins1_cut_2_tracking_sample.jpg` (`0,19 MB`)
- `val_tracking_samples/0104_arm01_gopro1_20200323_002948_beh1_ani4_ins1_cut_61_tracking_sample.jpg` (`0,20 MB`)
- `val_tracking_samples/0190_arm01_gopro1_20200323_014036_beh7_ani6_ins1_cut_2_tracking_sample.jpg` (`0,24 MB`)

Diante da pureza de **`95,98%`**, fragmentação **`1,0667`** e mediana de duração de **`75,0` quadros**, o modo principal **`bytetrack`** cumpriu integralmente o critério de aceitação da Issue #8 (`contingency_applied: false`), não sendo necessário acionar a contingência `--mode frame-fallback` (mantida implementada e testada conforme `ADR-0011`).

---

## 4. Artefatos Extraídos (`.npy` / `.parquet`) e Orçamento Computacional (`RNF03` / `RNF04`)

Todos os 7 artefatos obrigatórios (`schema_version = "1.0"`) foram validados automaticamente por `validate_extracted_features()` (existência, SHA-256, `features.shape == (len(tracks), 512)`, `float16`, `100%` finitude sem `NaN`/`Inf`, `feature_row_idx == 0..N-1`, caixas em `[0, 1]` e `split_overlap_clips == 0`) e persistidos em `/content/drive/MyDrive/painel-confinamento/dados/cvb_features_bytetrack/`:

| Split | Clipes | Quadros (5 fps) | Linhas / Embeddings | Shape `.npy` (`float16`) | Tamanho `.npy` | Tamanho `.parquet` | SHA-256 `.npy` (prefixo) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `train` | `351` | `26.319` | `140.538` | `(140538, 512)` | `137,24 MB` | `8,91 MB` | `47569c0c9903...` |
| `val` | `75` | `5.621` | `28.989` | `(28989, 512)` | `28,31 MB` | `1,80 MB` | `a5ae11f290ff...` |
| `test` *(passagem cega)* | `76` | `5.700` | `30.963` | `(30963, 512)` | `30,24 MB` | `1,94 MB` | `565d3a02a6c0...` |
| **Total** | **`502`** | **`37.640`** | **`200.490`** | — | **`195,79 MB`** | **`12,65 MB`** | — |

- **Volume total persistido no Drive (incluindo manifesto, auditoria e 4 *contact sheets*):** **`209,25 MB`** (cópia local → Drive em `0,6 s`).
- **Tempo de extração (L4):** `1.234,20 s` (`20,57 min` para todos os `502` clipes / `37.640` quadros / `200.490` recortes).
- **Tempo total consolidado em GPU (Issue #8 completa):** `39,08 min` (fine-tuning YOLO) + `20,57 min` (rastreamento + extração `resnet18`) = **`59,65 min`** (~`1,0 h`, amplamente abaixo do teto de `<= ~3 h` da `RNF03`).

---

## 5. Registro de Isolamento do Conjunto de Teste (`RNF02`) e Qualidade de Código

- **Bloqueio de vazamento no treino:** `train/train_yolo_cvb.py` rejeita `eval_split="test"` com `ValueError` antes de carregar o modelo ou abrir run MLflow.
- **Passagem cega na extração:** `train/extract_cvb_features.py` executou apenas inferência *forward* em `test`, gravando `test_features.npy`, `test_tracks.parquet` e exclusivamente contagens estruturais + hashes SHA-256 em `extraction_manifest.json` — nenhuma métrica (`mAP50`, `id_switches`, `track_purity`, `gt_match_rate`) nem amostra visual foi calculada ou inspecionada sobre `test`, reservado integralmente à avaliação final única da Issue #11 (`US10`).
- **Verificação automatizada local (CI CPU):** `ruff check .`, `ruff format --check .` e `pytest -v` (**`514 passed`**, incluindo `28/28` testes sintéticos do Módulo B em `tests/test_cvb_tracking_features.py` sem GPU, rede ou `dados/`); `git ls-files dados/` = `0`.
