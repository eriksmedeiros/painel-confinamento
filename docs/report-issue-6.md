# Relatório da Validação — Issue #6 (Módulo A: Tradução de Escore SDSU em Ação de Manejo)

- **Issue / Épico:** Issue #6 (`US04` / `RF02`) — Épico E02 (Módulo A — Leitura de Cocho)
- **Branch / Commit de execução:** `feature/6-tradução-escore-cocho-em-ação-de-manejo` (`c2fcbff`)
- **Decisão Arquitetural:** [ADR-0009](../adr/0009-mapeamento-canonico-sdsu-para-acao-alinhado-ao-fbsi.md) — mapeamento canônico SDSU → ação alinhado ao FBSI oficial em módulo Python puro (`models/bunk_action.py`)
- **Isolamento do conjunto de teste (`RNF02`):** `fbsi_test.csv` mantido **intocado** (`split="val"` validado em código com bloqueio explícito a `split="test"` e conferência cruzada contra `data/splits/fbsi_val.csv`).

---

## 1. Mapeamento Canônico SDSU → Ação de Manejo (`ADR-0009`)

Conforme auditoria das `1.511` amostras oficiais do FBSI (`docs/auditoria-dados.md`), `US04` e `ADR-0009`, a tradução implementada em `models/bunk_action.py` segue integralmente a coluna oficial `adjustment` do `annotations.csv`:

| Escore SDSU | Ação Canônica (PT-BR) | Coluna Oficial FBSI (`adjustment`) | Interpretação Operacional no Cocho |
| ---: | --- | --- | --- |
| `0.0` | `aumentar` | `increase` | Cocho completamente limpo / lambido — aumentar oferta de ração |
| `0.5` | `aumentar` | `increase` | Sobras mínimas dispersas — aumentar oferta de ração |
| `1.0` | `manter` | `maintenance` | Sobras ideais (~5%) — manter oferta atual de ração |
| `2.0` | `reduzir` | `decrease` | Sobras moderadas — reduzir oferta de ração |
| `3.0` | `reduzir` | `decrease` | Sobras elevadas — reduzir oferta de ração |
| `4.0` | `reduzir` | `decrease` | Cocho cheio / rejeição acentuada — reduzir oferta de ração |

Qualquer valor fora da tupla canônica `SDSU_SCORES = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)` — incluindo intermediários como `1.5`, valores negativos/acima de `4.0`, `NaN`, `±inf`, inteiros que causem overflow, booleanos (`True`/`False`), `None` e tipos não numéricos — é rejeitado explicitamente com `ValueError`.

---

## 2. Protocolo de Execução sobre Predições Congeladas da Issue #5

A avaliação foi executada no Google Colab sem retreinar os modelos da Issue #5, consumindo diretamente os CSVs congelados da `ADR-0007` e verificando integralidade amostra a amostra contra `data/splits/fbsi_val.csv` (`227` imagens, `ADR-0003`):

```bash
python -m train.evaluate_bunk_action \
  --predictions multiclass=/content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/eval_issue5/val_predictions_multiclass.csv \
                ordinal=/content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/eval_issue5/val_predictions_ordinal.csv \
  --output-dir /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/eval_issue6 \
  --log-mlflow
```

- **Reprodutibilidade (`RNF01`):** `set_seed(42)` (`train/seed.py`).
- **MLflow Tracking (`ADR-0008`):** `file:///content/drive/MyDrive/painel-confinamento/mlflow/mlruns`, experimento `modulo-a-cocho`, `split="val"`, sem gravação de arquivos `.pt`/`.pth`.
- **Verificação cruzada com `docs/report-issue-5.md`:** os totais globais reproduziram exatamente as matrizes `6 × 6` congeladas na Issue #5 (`multiclass`: `21` erros de escore, `4` alterando a ação; `ordinal`: `50` erros de escore, `15` alterando a ação).

---

## 3. Comparação de Impacto Operacional na Validação (`multiclass` vs. `ordinal`)

| Abordagem | Amostras (`val`) | Erros de Escore | Erros Inofensivos (mesma ação) | Erros que Alteram a Ação | % dos Erros que Alteram Ação (`action_errors / score_errors`) | Taxa Global de Erro de Ação (`action_errors / total`) | Acurácia de Ação | Erros Direção Oposta (`aumentar ↔ reduzir`) | MLflow Run ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`multiclass`** | 227 | **21** (`9,25%`) | 17 (`80,95%` dos erros) | **4** | **19,05%** (`4/21`) | **1,76%** (`4/227`) | **98,24%** (`223/227`) | 1 | `268676ba74e34b12b49a37b1b516a121` |
| `ordinal` (CORAL) | 227 | 50 (`22,03%`) | 35 (`70,00%` dos erros) | 15 | 30,00% (`15/50`) | 6,61% (`15/227`) | 93,39% (`212/227`) | **0** | `e0d4096a19624d9283f29245d03dfbf7` |
| **Diferença (`multiclass - ordinal`)** | 0 | **-29** | -18 | **-11** | **-10,95 p.p.** | **-4,85 p.p.** | **+4,85 p.p.** | +1 | — |

### Principais Achados

1. **Alto amortecimento operacional dos erros de escore:** No modelo selecionado (`multiclass`), `17` dos `21` erros de escore (`80,95%`) ocorreram entre categorias equivalentes em termos de decisão prática (por exemplo, `0.0 ↔ 0.5` em `aumentar`, ou `2.0 / 3.0 / 4.0` em `reduzir`). Apenas **`19,05%` dos erros de escore (`4/21`)** alteram efetivamente a ação de ajuste recomendada, elevando a acurácia de decisão operacional para **`98,24%` (`223/227`)** — uma taxa global de erro de ação de apenas **`1,76%`**.
2. **Superioridade consistente do `multiclass` sobre o `ordinal` (CORAL):** Além de liderar em `val_f1_macro` (`0.8879` vs. `0.7494` na Issue #5), o `multiclass` reduziu em **73,3%** o número absoluto de erros que mudam a ação (`4` vs. `15`) e derrubou a taxa condicional entre erros de `30,00%` para `19,05%`.
3. **Trade-off qualitativo nos erros em direção oposta (`aumentar ↔ reduzir`):** O modelo `ordinal` (CORAL) não cometeu nenhum erro de direção oposta (`0`), enquanto o `multiclass` registrou `1` único caso (`2.0 → 0.5`, ou `reduzir → aumentar`, na fazenda `5`). Esse resultado ilustra a propriedade de monotonicidade do CORAL, embora não compense o aumento de quase 4× nos erros totais de ação (`15` vs. `4`).

---

## 4. Matrizes de Confusão `3 × 3` e Transições de Erro

### 4.1 Matriz de Confusão de Ações — `multiclass` (Linhas = Real, Colunas = Previsto)

| Real \ Previsto | `aumentar` | `manter` | `reduzir` | Total |
| --- | ---: | ---: | ---: | ---: |
| `aumentar` | **53** | 0 | 0 | 53 |
| `manter` | 1 | **37** | 2 | 40 |
| `reduzir` | 1 | 0 | **133** | 134 |

- **Transições incorretas (`4` casos):** `manter → reduzir` (`2`), `manter → aumentar` (`1`), `reduzir → aumentar` (`1`, direção oposta).

### 4.2 Matriz de Confusão de Ações — `ordinal` / CORAL (Linhas = Real, Colunas = Previsto)

| Real \ Previsto | `aumentar` | `manter` | `reduzir` | Total |
| --- | ---: | ---: | ---: | ---: |
| `aumentar` | **50** | 3 | 0 | 53 |
| `manter` | 4 | **28** | 8 | 40 |
| `reduzir` | 0 | 0 | **134** | 134 |

- **Transições incorretas (`15` casos):** `manter → reduzir` (`8`), `manter → aumentar` (`4`), `aumentar → manter` (`3`); nenhum erro `aumentar ↔ reduzir`.

---

## 5. Análise de Impacto Operacional por Fazenda (`ADR-0001` / `RNF06`)

### 5.1 `multiclass` (Modelo Selecionado)

| Fazenda (`farm`) | Amostras (`val`) | Erros de Escore | Erros de Ação | Erros Inofensivos | Direção Oposta | % Erros que Alteram Ação | Taxa Global Erro de Ação | Acurácia de Ação |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | 2 | 0 | 0 | 0 | 0 | 0,00% | 0,00% | 100,00% |
| `1` | 15 | 1 | 0 | 1 | 0 | 0,00% | 0,00% | 100,00% |
| `2` | 4 | 1 | 0 | 1 | 0 | 0,00% | 0,00% | 100,00% |
| `3` | 40 | 6 | 0 | 6 | 0 | 0,00% | 0,00% | 100,00% |
| `5` | 88 | 6 | 2 | 4 | 1 | 33,33% (`2/6`) | 2,27% (`2/88`) | 97,73% |
| `6` | 51 | 7 | 2 | 5 | 0 | 28,57% (`2/7`) | 3,92% (`2/51`) | 96,08% |
| `7` | 27 | 0 | 0 | 0 | 0 | 0,00% | 0,00% | 100,00% |
| **Global (`val`)** | **227** | **21** | **4** | **17** | **1** | **19,05% (`4/21`)** | **1,76% (`4/227`)** | **98,24%** |

### 5.2 `ordinal` (CORAL)

| Fazenda (`farm`) | Amostras (`val`) | Erros de Escore | Erros de Ação | Erros Inofensivos | Direção Oposta | % Erros que Alteram Ação | Taxa Global Erro de Ação | Acurácia de Ação |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | 2 | 0 | 0 | 0 | 0 | 0,00% | 0,00% | 100,00% |
| `1` | 15 | 3 | 0 | 3 | 0 | 0,00% | 0,00% | 100,00% |
| `2` | 4 | 2 | 0 | 2 | 0 | 0,00% | 0,00% | 100,00% |
| `3` | 40 | 8 | 1 | 7 | 0 | 12,50% (`1/8`) | 2,50% (`1/40`) | 97,50% |
| `5` | 88 | 17 | 4 | 13 | 0 | 23,53% (`4/17`) | 4,55% (`4/88`) | 95,45% |
| `6` | 51 | 18 | 9 | 9 | 0 | 50,00% (`9/18`) | 17,65% (`9/51`) | 82,35% |
| `7` | 27 | 2 | 1 | 1 | 0 | 50,00% (`1/2`) | 3,70% (`1/27`) | 96,30% |
| **Global (`val`)** | **227** | **50** | **15** | **35** | **0** | **30,00% (`15/50`)** | **6,61% (`15/227`)** | **93,39%** |

**Observações por fazenda:**
- No `multiclass`, **5 das 7 fazendas** presentes no split `val` (`0`, `1`, `2`, `3` e `7`) atingiram **`100,00%` de acurácia de ação**. Destaca-se a fazenda `3`, onde todos os `6` erros de escore registrados na Issue #5 foram integralmente inofensivos (`0/6` mudaram a ação).
- Os `4` erros de ação do `multiclass` concentraram-se nas fazendas `5` (`2/88`, `97,73%`, incluindo o único erro `reduzir → aumentar`) e `6` (`2/51`, `96,08%`). No `ordinal`, a fazenda `6` degradou fortemente (`9/51` erros de ação, acurácia de ação de `82,35%`).
- As fazendas `4` e `8` não possuem amostras no split `val` devido ao desbalanceamento original do FBSI (`ADR-0001`).

> **Limitação Metodológica (`ADR-0001` / `RNF06`):** Conforme formalizado na [ADR-0001](../adr/0001-estratificacao-fbsi-por-escore-sem-agrupamento-por-fazenda.md), o split 70/15/15 do FBSI é estratificado por `score` sem agrupamento por `farm`. Imagens de uma mesma fazenda ocorrem em `train`, `val` e `test`; portanto, as métricas acima medem impacto operacional dentro das fazendas observadas no FBSI e não devem ser interpretadas como garantia automática de desempenho em fazendas inéditas.

---

## 6. Artefatos Persistidos e Encerramento do Épico E02

- **Relatórios gerados no Google Drive (`eval_issue6/`):**
  - `/content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/eval_issue6/action_impact_validation.json`
  - `/content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/eval_issue6/action_impact_validation.md`
- **Runs MLflow (`modulo-a-cocho`, `split="val"`):**
  - `multiclass`: `268676ba74e34b12b49a37b1b516a121`
  - `ordinal`: `e0d4096a19624d9283f29245d03dfbf7`
- **Isolamento do teste (`RNF02`):** `data/splits/fbsi_test.csv` permaneceu **intocado** durante toda a execução da Issue #6, reservado exclusivamente à avaliação final única na Issue #11.
- **Reuso previsto:** `models/bunk_action.py` (Python puro, sem `torch`/`timm`) está pronto para consumo direto no motor de regras de alerta (`RF10`, Issue #10), na avaliação final no teste (Issue #11) e no painel Gradio em CPU (Issue #12).
