# Relatório da Validação — Issue #5 (Módulo A: Classificação de Escore de Cocho SDSU)

- **Issue / Épico:** Issue #5 (`US03` / `RF01`) — Épico E02 (Módulo A — Leitura de Cocho)
- **Branch / Commit de execução:** `feat/5-classificação-escore-cocho-escala-sdsu` (`917ea16`)
- **Critério de passagem do épico (`val_f1_macro >= 0.85`):** **APROVADO** (`val_f1_macro = 0.8879` com `multiclass`)
- **Isolamento do conjunto de teste (`RNF02`):** `fbsi_test.csv` mantido **intocado** (treino exclusivamente em `fbsi_train.csv` e avaliação exclusivamente em `fbsi_val.csv`).

---

## 1. Ambiente e Protocolo Experimental Controlado

Ambas as abordagens (`multiclass` e `ordinal`) foram treinadas sob exatamente as mesmas condições (*ceteris paribus*) via `python -m train.train_bunk_score --mode compare`:

| Parâmetro | Valor |
| --- | --- |
| Ambiente / GPU | Google Colab — **Tesla T4** (`14,56 GB VRAM`), PyTorch `2.14.1+cu130`, CUDA `13.0`, `timm 1.0.31`, `mlflow 3.18.0` |
| Splits (`ADR-0003`) | `data/splits/fbsi_train.csv` (`1.057` imagens) e `data/splits/fbsi_val.csv` (`227` imagens); `fbsi_test.csv` bloqueado |
| Backbone CNN | `resnet50` (`pretrained=True`, `timm`, `num_classes=0`) |
| Resolução de entrada | `224 × 224` RGB (augmentations de campo apenas no `train`; redimensionamento determinístico no `val`) |
| Treino | `30` épocas, `batch_size=32`, `AdamW` (`lr=3e-4`, `weight_decay=1e-2`), `CosineAnnealingLR`, AMP em CUDA |
| Balanceamento | `class_weights="balanced"` (peso por amostra calculado exclusivamente sobre `train`) |
| Reprodutibilidade (`RNF01`) | `set_seed(42)` (`train/seed.py`) |
| Seleção de época | Maior `val_f1_macro` (desempate por menor `val_mae_ordinal`) |
| MLflow Tracking (`ADR-0008`) | `file:///content/drive/MyDrive/painel-confinamento/mlflow/mlruns` (experimento `modulo-a-cocho`, `split="val"`, sem `.pt` no `mlruns/`) |

---

## 2. Comparação na Validação (`multiclass` vs. `ordinal`)

| Abordagem | Acurácia (`val`) | F1-macro (`val`) | MAE ordinal (degraus `0..5`) | Melhor Época | MLflow Run ID | Checkpoint (Google Drive) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **`multiclass`** | **0.9075** (`206/227`) | **0.8879** | **0.1145** | 21 | `397e1dcae5e9444e834770e75aef8074` | `checkpoints/modulo_a/resnet50_multiclass_seed42_best.pt` (`91 MB`) |
| `ordinal` (CORAL) | 0.7797 (`177/227`) | 0.7494 | 0.2379 | 26 | `cb7a6d0854e047908c05e13b84f18cf4` | `checkpoints/modulo_a/resnet50_ordinal_seed42_best.pt` (`90 MB`) |
| **Diferença (`multiclass - ordinal`)** | **+0.1278** | **+0.1385** | **-0.1234** | — | — | — |

### Seleção do Modelo e Veredito do Portão

- **Modelo selecionado:** `multiclass` (`resnet50_multiclass_seed42_best.pt`, época 21).
- **Veredito do portão (`val_f1_macro >= 0.85`):** **APROVADO** — `multiclass` atingiu `val_f1_macro = 0.8879` (`+0.0379` acima do limiar), com acurácia de `90,75%` e MAE ordinal de apenas `0,1145` degrau na escala SDSU (`0..5`).

---

## 3. F1 por Classe SDSU e Matrizes de Confusão

### 3.1 F1 por Classe na Validação (`227` amostras)

| Escore SDSU | Suporte (`val`) | F1 — `multiclass` | F1 — `ordinal` (CORAL) | Diferença |
| --- | ---: | ---: | ---: | ---: |
| `0.0` | 13 | **0.8800** | 0.7222 | +0.1578 |
| `0.5` | 40 | **0.9398** | 0.7606 | +0.1792 |
| `1.0` | 40 | **0.9610** | 0.7887 | +0.1723 |
| `2.0` | 17 | **0.7647** | 0.6829 | +0.0818 |
| `3.0` | 41 | **0.8537** | 0.6761 | +0.1776 |
| `4.0` | 76 | **0.9281** | 0.8659 | +0.0622 |
| **Macro média** | **227** | **0.8879** | **0.7494** | **+0.1385** |

### 3.2 Matriz de Confusão — `multiclass` (Linhas = Real, Colunas = Previsto)

| Real \ Previsto | `0.0` | `0.5` | `1.0` | `2.0` | `3.0` | `4.0` | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.0` | **11** | 2 | 0 | 0 | 0 | 0 | 13 |
| `0.5` | 1 | **39** | 0 | 0 | 0 | 0 | 40 |
| `1.0` | 0 | 1 | **37** | 1 | 1 | 0 | 40 |
| `2.0` | 0 | 1 | 0 | **13** | 1 | 2 | 17 |
| `3.0` | 0 | 0 | 0 | 2 | **35** | 4 | 41 |
| `4.0` | 0 | 0 | 0 | 1 | 4 | **71** | 76 |

### 3.3 Matriz de Confusão — `ordinal` / CORAL (Linhas = Real, Colunas = Previsto)

| Real \ Previsto | `0.0` | `0.5` | `1.0` | `2.0` | `3.0` | `4.0` | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.0` | **13** | 0 | 0 | 0 | 0 | 0 | 13 |
| `0.5` | 10 | **27** | 3 | 0 | 0 | 0 | 40 |
| `1.0` | 0 | 4 | **28** | 7 | 1 | 0 | 40 |
| `2.0` | 0 | 0 | 0 | **14** | 1 | 2 | 17 |
| `3.0` | 0 | 0 | 0 | 2 | **24** | 15 | 41 |
| `4.0` | 0 | 0 | 0 | 1 | 4 | **71** | 76 |

### 3.4 Análise Comparativa dos Erros

1. **Predominância de erros adjacentes no `multiclass`:** Dos `21` erros totais em `227` imagens (`9,25%`), `16` (`76,2%`) ocorreram entre escores imediatamente vizinhos (`±1` degrau) e apenas `5` saltaram `2` degraus (`1.0→3.0`, `2.0→0.5`, `2.0→4.0` [2×], `4.0→2.0`), sem nenhum erro de `3` ou mais degraus.
2. **Gargalo principal no escore `2.0`:** Como previsto nos riscos do design, `2.0` é uma classe minoritária intermediária (`17` fotos em `val`, `7,81%` do FBSI) e apresentou o menor F1 (`0.7647` no `multiclass`). Os escores `0.5`, `1.0` e `4.0` ficaram todos acima de `0.92`.
3. **Comportamento do CORAL (`ordinal`):** Embora o CORAL tenha obtido recall perfeito em `0.0` (`13/13`), o gargalo de projeção linear escalar compartilhada ($z = w^\top h$) somado à ponderação balanceada puxou fronteiras adjacentes para os extremos (`10/40` fotos de `0.5` previstas como `0.0` e `15/41` fotos de `3.0` previstas como `4.0`). Assim, sob a mesma configuração de backbone e hiperparâmetros, a cabeça `multiclass` preservou melhor a separabilidade visual fina das 6 categorias SDSU e ainda obteve metade do MAE ordinal (`0.1145` vs. `0.2379`).

---

## 4. Análise de Erro por Fazenda (`ADR-0001` / `RNF06`)

| Fazenda (`farm`) | Amostras (`val`) | Acurácia — `multiclass` | MAE ordinal — `multiclass` | Acurácia — `ordinal` | MAE ordinal — `ordinal` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0` | 2 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| `1` | 15 | 0.9333 | 0.0667 | 0.8000 | 0.2000 |
| `2` | 4 | 0.7500 | 0.2500 | 0.5000 | 0.5000 |
| `3` | 40 | 0.8500 | 0.1750 | 0.8000 | 0.2250 |
| `5` | 88 | 0.9318 | 0.1023 | 0.8068 | 0.2159 |
| `6` | 51 | 0.8627 | 0.1569 | 0.6471 | 0.3725 |
| `7` | 27 | 1.0000 | 0.0000 | 0.9259 | 0.0741 |
| **Global (`val`)** | **227** | **0.9075** | **0.1145** | **0.7797** | **0.2379** |

**Observações por fazenda:**
- No modelo selecionado (`multiclass`), as fazendas `0` (`2/2`) e `7` (`27/27`) não tiveram erros, e as fazendas `1` (`93,33%`) e `5` (`93,18%`, maior subconjunto com `88` amostras) superaram a média global.
- As fazendas `3` (`85,00%`, `6` erros em `40` amostras) e `6` (`86,27%`, `7` erros em `51` amostras) concentraram `13` dos `21` erros totais (`61,9%`), indicando maior sensibilidade às condições de iluminação/cocho dessas duas unidades. A fazenda `2` (`3/4`) possui suporte reduzido demais para inferência isolada.
- As fazendas `4` e `8` não possuem amostras no split `val` em razão do forte desbalanceamento original do FBSI (`ADR-0001`).

> **Limitação Metodológica (`ADR-0001` / `RNF06`):** Conforme formalizado na [ADR-0001](../adr/0001-estratificacao-fbsi-por-escore-sem-agrupamento-por-fazenda.md), o split 70/15/15 do FBSI é estratificado por `score` sem agrupamento por `farm`. Imagens de uma mesma fazenda ocorrem em `train`, `val` e `test`; portanto, as métricas acima medem generalização dentro das fazendas observadas no FBSI e não devem ser interpretadas como garantia automática de desempenho em fazendas inéditas.

---

## 5. Artefatos Persistidos e Handoff para a Issue #6

Todos os artefatos da execução foram persistidos no Google Drive fora do `mlruns/` (`ADR-0007`, `ADR-0008`):

- **Checkpoint selecionado (CPU-ready, `pretrained=False`):**
  - `/content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/resnet50_multiclass_seed42_best.pt`
- **Checkpoint comparativo (`ordinal`):**
  - `/content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/resnet50_ordinal_seed42_best.pt`
- **Predições por amostra na validação (prontas para a Issue #6 — `RF02` / `US04`):**
  - `/content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/eval_issue5/val_predictions_multiclass.csv` (`227` amostras, colunas `name_id,farm,true_score,pred_score,confidence,prob_0.0..prob_4.0`)
  - `/content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/eval_issue5/val_predictions_ordinal.csv` (`227` amostras)
- **Resumo estruturado:**
  - `/content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/eval_issue5/validation_comparison.json`
  - `/content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/eval_issue5/validation_comparison.md`

Com as predições de validação congeladas e o critério `val_f1_macro >= 0.85` aprovado, a **Issue #6 (`RF02` / `US04`)** pode calcular diretamente a `% de erros que alteram a ação de manejo` (`0`, `0.5` → `aumentar`; `1` → `manter`; `2`, `3`, `4` → `reduzir`) sobre `val_predictions_multiclass.csv` (e compará-la com `val_predictions_ordinal.csv`) sem necessidade de retreinar os modelos.
