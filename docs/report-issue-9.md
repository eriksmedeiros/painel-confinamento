# Relatório Técnico — Issue #9 (Módulo B: Classificação Temporal de Comportamento Bovino)

- **Issue / Épico:** Issue #9 (`US07` / `RF05` / `RF06` / `RNF01`–`RNF03` / `RNF05` / `RNF08`) — Épico E03 (Módulo B — Comportamento no Curral)
- **Branch / Commit de execução:** `feature/9-classificação-temporal-de-comportamento-bovino` (`e3d3dbe`)
- **Ambiente de execução GPU:** Google Colab — **NVIDIA L4** (`CUDA available: True`), `mlflow`, `pyarrow`
- **Artefatos consumidos (Issue #8):** `cvb_features_bytetrack` (`schema_version = "1.0"`, embeddings `resnet18` `512-d` em `float16` + `tracks.parquet` com 19 colunas)
- **Decisões Arquiteturais:**
  - [ADR-0002](../adr/0002-divisao-cvb-estrita-por-clipe-estratificada-por-beh-code.md) / [ADR-0003](../adr/0003-splits-versionados-csv-e-api-carregamento-unica.md) — splits congelados por `clip_id` carregados exclusivamente via `load_cvb_split()`
  - [ADR-0004](../adr/0004-conversao-coco-para-yolo-classe-unica-clamping-e-hidden.md) / [ADR-0011](../adr/0011-rastreamento-intra-clipe-com-reset-e-contingencia-frame-fallback.md) — `5 fps`, chave única `(clip_id, track_id)`, exclusão de `None`/`hidden`/`none` na supervisão temporal
  - [ADR-0008](../adr/0008-mlflow-file-store-no-drive-e-segregacao-de-checkpoints.md) — MLflow em *file store* (`EXPERIMENT_MODULO_B = "modulo-b-curral"`, `split="val"`) e segregação obrigatória de `.pt` fora de `mlflow/mlruns/`
  - [ADR-0012](../adr/0012-janelamento-temporal-taxonomia-e-f1-macro-modulo-b.md) — janelamento fixo (`T=25`, `stride=10`, `min_valid_frames=5`), cinemática `9-d` *train-only*, taxonomia canônica de 10 comportamentos e `F1-macro` primário sobre classes com `support > 0`
  - [ADR-0013](../adr/0013-contrato-checkpoint-cpu-e-predicoes-temporais-modulo-b.md) — contrato unificado `RecurrentBehaviorClassifier` (`gru`/`lstm`) vs. `TransformerBehaviorClassifier`, checkpoints autodescritivos em CPU e predições de validação em `.parquet`
- **Isolamento do conjunto de teste (`RNF02`):** **100% preservado**. O script rejeita explicitamente qualquer `train_split != "train"` ou `val_split != "val"` antes de ler arquivos ou abrir runs no MLflow (`_ensure_no_test_split()`), e apenas `train_features.npy`, `train_tracks.parquet`, `val_features.npy`, `val_tracks.parquet` e `extraction_manifest.json` foram copiados para o disco local do Colab (`/content/cvb_features_bytetrack`). Os arquivos `test_*` permaneceram estritamente intocados para a avaliação final única da Issue #11.
- **Alinhamento ao escopo de 2 semanas (`US07` / comentário Issue #9):** Executado na configuração fixa `5 fps`, `window_size = 25` (`5,0 s`), `window_stride = 10` (`2,0 s`) e `min_valid_frames = 5` (`1,0 s`), mantendo `--window-size`, `--window-stride`, `--min-valid-frames`, `--fps` e `--no-kinematics` parametrizáveis via CLI para ablações futuras sem alteração de código.

---

## 1. Protocolo Experimental e Conjunto de Janelas (`train` e `val`)

Comando executado no Google Colab (GPU **NVIDIA L4**):

```bash
python -m train.train_behavior_temporal \
  --features-dir /content/cvb_features_bytetrack \
  --checkpoints-dir /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_b/temporal \
  --outputs-dir /content/drive/MyDrive/painel-confinamento/outputs/modulo_b/temporal \
  --compare \
  --archs gru lstm transformer \
  --window-size 25 \
  --window-stride 10 \
  --min-valid-frames 5 \
  --fps 5.0 \
  --seed 42 \
  --log-mlflow
```

### Resumo das Janelas e Hiperparâmetros Compartilhados

- **Vetor de entrada por passo temporal:** `521-d` (`512-d` embedding `resnet18` convertido para `float32` + `9-d` cinemática de caixa `cx, cy, w, h, conf, dcx, dcy, dw, dh` padronizada exclusivamente no split `train`).
- **Janelas supervisionadas geradas (`bytetrack`):**
  - `train`: **`9.787` janelas**
  - `val`: **`1.900` janelas**
- **Otimização idêntica para as três arquiteturas:** `AdamW(lr=1e-3, weight_decay=1e-2)`, `CosineAnnealingLR`, `grad_clip_norm=1.0`, `batch_size=128`, `epochs=40`, `patience=10` monitorando `val_f1_macro`, `CrossEntropyLoss` com `class_weights="sqrt_inv"` (ajustado apenas no `train`) + `label_smoothing=0.05` e `set_seed(42)` reiniciado antes de cada modelo.
- **Orçamento de GPU (`RNF03`):** Tempo total somado dos 3 modelos = **`176,31 s`** (`2,94 min`), ~60× abaixo do teto de `<= ~3 h`.

---

## 2. Comparação Justa na Validação (`split="val"`)

### 2.1 Métricas Globais

| Arquitetura | Parâmetros | Melhor Época | `F1-macro` (presentes)* | `F1-macro` (10 classes) | Acurácia | `F1-weighted` | Tempo em GPU L4 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`lstm` (melhor em `val`)** | **927.754** | **21** | **`0.6155`** | **`0.5539`** | **`0.8400`** | **`0.8347`** | **81,72** |
| `transformer` | 1.191.434 | 7 | `0.6140` | `0.5526` | `0.8379` | `0.8303` | 42,68 |
| `gru` | 730.122 | 7 | `0.6050` | `0.5445` | `0.8347` | `0.8315` | 51,91 |

> **Nota metodológica (`ADR-0012`):** `F1-macro (presentes)` é calculado sobre as **9 classes canônicas com `support > 0` em `val`**. A classe rara **`running`** ocorre em apenas 3 clipes do CVB inteiro (todos alocados no split `train`), possuindo **`support = 0` em `val`**. Para transparência total, a tabela também reporta `F1-macro (10 classes)` incluindo `running` com `F1 = 0.0000`.

### 2.2 F1 e Suporte por Comportamento na Validação (`1.900` janelas)

| Comportamento | Suporte (`val`) | F1 `gru` | F1 `lstm` | F1 `transformer` |
| --- | ---: | ---: | ---: | ---: |
| `drinking` | 85 | **0.8671** | 0.8503 | 0.8537 |
| `grazing` | 876 | 0.9469 | **0.9507** | 0.9412 |
| `grooming` | 20 | 0.2632 | 0.3636 | **0.4118** |
| `other` | 32 | **0.1071** | 0.0870 | 0.1017 |
| `resting-lying` | 339 | 0.8346 | **0.8446** | 0.8356 |
| `resting-standing` | 276 | 0.7692 | **0.7743** | 0.7707 |
| `ruminating-lying` | 157 | 0.6965 | 0.6752 | **0.7085** |
| `ruminating-standing` | 76 | 0.7037 | 0.7034 | **0.7179** |
| `running` *(suporte zero em `val`)* | 0 | 0.0000 | 0.0000 | 0.0000 |
| `walking` | 39 | 0.2564 | **0.2903** | 0.1852 |

### 2.3 Principais Observações Comparativas

1. **Equilíbrio entre Recorrente (`lstm`) e `transformer`:** `lstm` (`F1-macro = 0.6155`, acurácia `84,00%`) superou marginalmente `transformer` (`F1-macro = 0.6140`, acurácia `83,79%`, diferença de `+0,0015`) e `gru` (`0.6050`, acurácia `83,47%`). O `transformer` convergiu mais rápido (`42,68 s`, melhor época `7`), enquanto o `lstm` continuou ganhando generalização até a época `21` (`81,72 s`).
2. **Desempenho robusto nas classes operacionais principais do painel (E04):**
   - `grazing` (`support = 876`, principal indicador de atividade alimentar): F1 entre **`0.9412` e `0.9507`** (`lstm` em primeiro).
   - `drinking` (`support = 85`): F1 entre **`0.8503` e `0.8671`** (`gru` em primeiro).
   - `resting-lying` (`support = 339`) e `resting-standing` (`support = 276`): F1 de **`0.8346`–`0.8446`** e **`0.7692`–`0.7743`**, respectivamente.
   - `ruminating-lying` (`support = 157`) e `ruminating-standing` (`support = 76`): F1 de **`0.6752`–`0.7085`** e **`0.7034`–`0.7179`** (`transformer` liderando ambos os comportamentos de ruminação).
3. **Complementaridade arquitetural:** O `transformer` obteve os maiores F1 em `ruminating-lying` (`0.7085`), `ruminating-standing` (`0.7179`) e `grooming` (`0.4118`), sugerindo benefício da autoatenção em padrões sutis/intermitentes ao longo dos `5 s`. Já o `lstm` liderou em `grazing` (`0.9507`), `resting-lying` (`0.8446`), `resting-standing` (`0.7743`) e `walking` (`0.2903`), sendo selecionado como melhor modelo na validação (`best_arch_on_val = "lstm"`).

---

## 3. Análise Qualitativa de Erros e Pares de Confusão

Os principais pares `(verdadeiro -> predito)` extraídos da matriz de confusão na validação (`1.900` janelas) repetem-se de forma consistente entre as três arquiteturas:

1. **`ruminating-lying` ↔ `resting-lying`** (`lstm`: `51` + `45` = `96` erros; `gru`: `48` + `45` = `93`; `transformer`: `44` + `46` = `90`):
   - **Causa raiz:** É o par de confusão dominante (~30% de todos os erros). Ambos compartilham exatamente a mesma postura (animal deitado, razão de aspecto horizontal e baixa cinemática); a diferença reside no movimento mandibular fino, parcialmente atenuado em recortes `224×224` com backbone `resnet18` congelado.
2. **`resting-standing` ↔ `ruminating-standing`** (`lstm`: `18` + `24` = `42` erros; `gru`: `27` + `18` = `45`; `transformer`: `24` + `19` = `43`):
   - **Causa raiz:** Análogo ao caso anterior em postura em pé (mesma geometria de caixa e velocidade próxima de zero).
3. **`resting-standing` → `grazing`** (`lstm`: `34`; `transformer`: `36`; `gru`: `26`) e **`walking` → `grazing`** (`transformer`: `20`; `gru`: `16`; `lstm`: `13`):
   - **Causa raiz:** Forte prevalência de `grazing` (~46% das janelas de `val`) combinada com animais em pé próximos ao pasto ou deslocando-se lentamente com a cabeça abaixada durante pastejo.
4. **Classes minoritárias / heterogêneas (`other`, `grooming`, `walking`):**
   - `other` (`support = 32`, F1 `0.0870`–`0.1071`) agrupa comportamentos residuais sem padrão visual/cinemático homogêneo.
   - `walking` (`support = 39`, F1 `0.1852`–`0.2903`) e `grooming` (`support = 20`, F1 `0.2632`–`0.4118`) têm suporte muito baixo na validação e alta sobreposição visual com `grazing` e `resting-standing`.

---

## 4. Rastreabilidade MLflow, Checkpoints Congelados e Validação em CPU (`ADR-0008` / `ADR-0013`)

- **Experimento MLflow:** `modulo-b-curral` (`split="val"`, `file://` em `/content/drive/MyDrive/painel-confinamento/mlflow/mlruns/`)
- **Auditoria de segregação (`ADR-0008`):** **`0` arquivos `.pt`** encontrados dentro de `mlflow/mlruns/`.
- **Validação offline em CPU (`load_temporal_checkpoint(..., device="cpu")`):** **`OK`** para todos os 3 checkpoints.

| Arquitetura | MLflow Run ID | Checkpoint (Google Drive) | Tamanho | SHA-256 | Reload CPU |
| --- | --- | --- | ---: | --- | :---: |
| `gru` | `eb92cad47a5e4d478f2909964e3ad504` | `checkpoints/modulo_b/temporal/behavior_gru_seed42_best.pt` | `2,79 MB` | `978747fc690cdb6b88e3b30fe58df642ca26f0e288cf0b099b2d703b50fedaf2` | OK |
| `lstm` | `7aaac05c5c044c96979bab6fcca47861` | `checkpoints/modulo_b/temporal/behavior_lstm_seed42_best.pt` | `3,55 MB` | `d67943c3932fa49416ba074b26961954d094a49e63ae71e4197256947a2623d9` | OK |
| `transformer` | `0c498d91b7af4245ac7b07b2f6231df2` | `checkpoints/modulo_b/temporal/behavior_transformer_seed42_best.pt` | `4,56 MB` | `051219cb9dcdcbb4b497f9084bfd743923744cc249117bd0461a99418ee2b9dd` | OK |

### Artefatos Tabulares Exportados no Google Drive (`outputs/modulo_b/temporal/`)

- `val_predictions_gru_seed42.parquet`, `val_predictions_lstm_seed42.parquet`, `val_predictions_transformer_seed42.parquet` (esquema padronizado `ADR-0013` com metadados da janela + `true_behavior`, `pred_behavior`, `confidence` e `prob_<behavior>` para as 10 classes).
- `comparison_val_summary.json` e `comparison_val_table.md`.

---

## 5. Verificação Automatizada no CI em CPU (`pytest` + `ruff`)

Executado localmente em CPU sem GPU, sem internet e sem `dados/`:

- `ruff check .` → **0 erros**
- `ruff format --check .` → **60 arquivos formatados**
- `python -m pytest -v` → **549 passed** (incluindo `35/35` em `tests/test_behavior_temporal.py`, 0 warnings)

## 6. Próximos Passos (Fora do Escopo da Issue #9)

- **Issue #10 / Issue #12 (Épico E04):** Consumir as predições por janela (`.parquet`) e/ou o checkpoint `behavior_lstm_seed42_best.pt` em CPU para calcular minutos de atividade alimentar por hora (`grazing`, opcionalmente com detalhamento de `drinking` e `ruminating-*`) e acionar o motor de alertas no painel Gradio.
- **Issue #11 (`US10` / `RNF02`):** Executar a avaliação final única dos modelos congelados (`lstm` e `transformer`) sobre `test_features.npy` / `test_tracks.parquet`.
