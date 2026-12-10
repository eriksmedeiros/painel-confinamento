# Relatório Técnico — Issue #11 (Avaliação Final no Conjunto de Teste, Publicação no Hugging Face Spaces e Consolidação Documental)

- **Issue / Épico:** Issue #11 (`US10` / `RNF01`–`RNF08`, *Definition of Done*) — Épico E05 (Avaliação Final, Deploy e Entrega Acadêmica)
- **Branch de execução:** `feature/11-avaliação-final-publicação-e-documentação`
- **Marcos / Commits principais da entrega:**
  - `6300ab1` — commit Git avaliado nos scripts finais somente-teste no Google Colab (NVIDIA L4)
  - `ce36851` — congelamento e versionamento de `outputs/panel_test_bundle/` (`multiclass` + `lstm`)
  - `19a3d95` — adição do modo `--sdk static` em `deploy/build_hf_space.py` para publicação gratuita no Hugging Face Spaces
- **Decisões Arquiteturais e Governança:**
  - `RNF01` — reprodutibilidade integral via `set_seed(42)` (`train/seed.py`), splits versionados (`data/splits/`) e rastreamento em *file store* MLflow (`file:///content/drive/MyDrive/painel-confinamento/mlflow/mlruns`).
  - `RNF02` — isolamento estrito do conjunto de teste (`fbsi_test.csv` e `cvb_test.csv`): avaliação executada **uma única vez** sobre os checkpoints congelados na validação, sem retreinamento, ajuste de hiperparâmetros ou re-seleção pós-teste; as travas anti-teste em `train/train_bunk_score.py`, `train/evaluate_bunk_action.py`, `train/train_yolo_cvb.py` e `train/train_behavior_temporal.py` permaneceram 100% intactas.
  - [ADR-0008](../adr/0008-mlflow-file-store-no-google-drive-e-segregacao-de-checkpoints.md) — MLflow em *file store* no Google Drive com segregação estrita de pesos e artefatos binários pesados fora de `mlflow/mlruns/` e callback nativo do Ultralytics desabilitado na avaliação do YOLO.
  - [ADR-0016](../adr/0016-avaliadores-somente-teste-trava-unica-e-selecao-congelada-bundle.md) — avaliadores dedicados somente-teste (`train/evaluate_test_modulo_a.py` e `train/evaluate_test_modulo_b.py`), trava anti-reexecução por `test_eval_manifest.json` (`FileExistsError` sem `--force`), congelamento de `outputs/panel_test_bundle/` nos vencedores da validação (`multiclass` e `lstm`) e exceção cirúrgica `!outputs/panel_test_bundle/test_predictions_module_b.parquet` no `.gitignore`.
  - [ADR-0017](../adr/0017-empacotamento-isolado-cpu-only-hugging-face-spaces.md) — empacotamento isolado e CPU-only para Hugging Face Spaces via `deploy/build_hf_space.py` (com adaptação operacional para `--sdk static` devido à política de 2026 do Hugging Face Spaces descrita na Seção 6).

---

## 1. Ambiente de Execução e Comandos Executados no Google Colab (`4.1` e `4.2`)

Ambas as avaliações finais sobre o split `test` foram executadas no **Google Colab** sobre o commit **`6300ab1`** (`seed = 42`):

| Item | Especificação Observada |
| --- | --- |
| **GPU** | NVIDIA L4 (`22,563 MiB` VRAM) |
| **Python / Stack** | Python `3.13.18`, PyTorch `2.14.1+cu130`, Ultralytics `8.4.231` |
| **Seed (`RNF01`)** | `42` |
| **MLflow Tracking URI (`ADR-0008`)** | `file:///content/drive/MyDrive/painel-confinamento/mlflow/mlruns` |
| **Timestamp UTC — Módulo A** | `2026-12-10T01:31:36.955601+00:00` |
| **Timestamp UTC — Módulo B** | `2026-12-10T01:33:22.878827+00:00` |

### 1.1 Avaliação Final Única — Módulo A (`python -m train.evaluate_test_modulo_a`)

Avaliação dos dois checkpoints congelados da Issue #5 (`multiclass` e `ordinal`) sobre `data/splits/fbsi_test.csv` (`227` imagens), com exportação do vencedor selecionado na validação (`multiclass`) para `outputs/panel_test_bundle/`:

```bash
python -m train.evaluate_test_modulo_a \
  --multiclass-checkpoint /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/resnet50_multiclass_seed42_best.pt \
  --ordinal-checkpoint /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/resnet50_ordinal_seed42_best.pt \
  --images-dir /content/drive/MyDrive/painel-confinamento/dados/FBSI_dataset \
  --splits-dir data/splits \
  --output-dir outputs/modulo_a/test_eval \
  --panel-bundle-dir outputs/panel_test_bundle \
  --validation-winner multiclass \
  --seed 42 \
  --log-mlflow \
  --tracking-uri file:///content/drive/MyDrive/painel-confinamento/mlflow/mlruns
```

### 1.2 Avaliação Final Única — Módulo B (`python -m train.evaluate_test_modulo_b`)

Avaliação conjunta do detector `yolo11n` congelado da Issue #8 sobre o split `test` do derivado CVB (`5.700` quadros, `30.138` caixas GT em `76` clipes) e dos três classificadores temporais congelados da Issue #9 (`gru`, `lstm`, `transformer`) sobre `test_features.npy`/`test_tracks.parquet` (`data/splits/cvb_test.csv`), com exportação do vencedor selecionado na validação (`lstm`) para `outputs/panel_test_bundle/`:

```bash
python -m train.evaluate_test_modulo_b \
  --features-dir /content/cvb_features_bytetrack \
  --splits-dir data/splits \
  --output-dir outputs/modulo_b/test_eval \
  --gru-checkpoint /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_b/temporal/behavior_gru_seed42_best.pt \
  --lstm-checkpoint /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_b/temporal/behavior_lstm_seed42_best.pt \
  --transformer-checkpoint /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_b/temporal/behavior_transformer_seed42_best.pt \
  --yolo-weights /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_b/yolo_cvb_yolo11n_seed42_best.pt \
  --yolo-data-yaml /content/cvb_yolo/data.yaml \
  --panel-bundle-dir outputs/panel_test_bundle \
  --validation-winner lstm \
  --seed 42 \
  --log-mlflow \
  --tracking-uri file:///content/drive/MyDrive/painel-confinamento/mlflow/mlruns
```

---

## 2. Proveniência Completa dos Checkpoints Avaliados (`.pt`)

Todos os **6 checkpoints `.pt`** avaliados foram carregados de forma determinística a partir dos pesos congelados nos Épicos E02 e E03, com integridade verificada por hash **SHA-256** e rastreamento no MLflow sob `split="test"`:

| Módulo / Papel | Modelo / Arquitetura | Melhor Época | `selected_on_val` | Checkpoint (`.pt`) | SHA-256 Completo | MLflow Run ID (`split="test"`) |
| --- | --- | ---: | :---: | --- | --- | --- |
| Módulo A (Cocho) | `multiclass` (`resnet50`) | `21` | **Sim** | `resnet50_multiclass_seed42_best.pt` | `e27910c8cb81f44ed2a877a6f4edf28b33dadcbae1d180c91beb75d0c3f73da0` | `c78b8917df1d4db08fed8257056d9761` |
| Módulo A (Cocho) | `ordinal` (`resnet50` CORAL) | `26` | Não | `resnet50_ordinal_seed42_best.pt` | `c2c2de68ff9badfb95089dbde2a38dc7d5ff965dbd6ffa8db9bd08689c6e6ade` | `bfd9efcbf17640ed87a5601373985d2d` |
| Módulo B (Detector) | `yolo11n` (`0: cow`) | — | **Sim** *(congelado)* | `yolo_cvb_yolo11n_seed42_best.pt` | `f201850ad55699198c7a753fb0a56fe7d6d16c4f0dac5c5d5c542dff851a969f` | `4bf386fb0332491a9e09f655acf86846` |
| Módulo B (Temporal) | `gru` (`521-d -> 10`) | `7` | Não | `behavior_gru_seed42_best.pt` | `978747fc690cdb6b88e3b30fe58df642ca26f0e288cf0b099b2d703b50fedaf2` | `94f1a39975d64c5680bd4eb1f23776ba` |
| Módulo B (Temporal) | `lstm` (`521-d -> 10`) | `21` | **Sim** | `behavior_lstm_seed42_best.pt` | `d67943c3932fa49416ba074b26961954d094a49e63ae71e4197256947a2623d9` | `416651c9acd74e4ca1721dea71e6fa37` |
| Módulo B (Temporal) | `transformer` (`521-d -> 10`) | `7` | Não | `behavior_transformer_seed42_best.pt` | `051219cb9dcdcbb4b497f9084bfd743923744cc249117bd0461a99418ee2b9dd` | `b77669bb85e34ea49e1ced33a393d918` |

---

## 3. Resultados Finais no Conjunto de Teste — Módulo A (Leitura de Cocho SDSU)

- **Conjunto avaliado:** `data/splits/fbsi_test.csv` (`227` imagens distribuídas nos 6 escores SDSU).
- **Nota de escopo (`RF07`):** A variante **ViT** (`RF07`) foi explicitamente **cortada** no escopo enxuto de 2 semanas (PRD / `US05`); portanto, a comparação final do Módulo A restringe-se a **CNN `resnet50` `multiclass`** vs. **CNN `resnet50` `ordinal` (CORAL)**.
- **Referência congelada na validação (`RNF02`, Issue #5 / Issue #6):**
  - `multiclass` (**vencedor selecionado em `val`**): `val_f1_macro = 0.8879`, `val_acc = 90.75%`, `val_mae = 0.1145`, `val_action_acc = 98.24%`.
  - `ordinal` (CORAL): `val_f1_macro = 0.7494`, `val_acc = 77.97%`, `val_mae = 0.2379`, `val_action_acc = 93.39%`.

### 3.1 Métricas Globais de Classificação (`227` amostras de teste)

| Modelo | Backbone | Melhor Época | Acurácia (`test`) | F1-macro (`test`) | MAE Ordinal (`test`) | Selecionado em `val` | MLflow Run ID |
| --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| **`multiclass`** | `resnet50` | 21 | **`0.9515`** (`95.15%`) | **`0.9446`** | **`0.0925`** | **Sim** | `c78b8917df1d4db08fed8257056d9761` |
| `ordinal` (CORAL) | `resnet50` | 26 | `0.7974` (`79.74%`) | `0.7648` | `0.2203` | Não | `bfd9efcbf17640ed87a5601373985d2d` |

> **Observação:** No conjunto de teste congelado, o modelo `multiclass` selecionado na validação manteve ampla vantagem sobre `ordinal` (CORAL) em todas as métricas (`+15,41 p.p.` em acurácia, `+0,1798` em F1-macro e `-0,1278` degrau em MAE ordinal), alcançando `95,15%` de acurácia — praticamente no mesmo patamar da referência publicada para ensemble na literatura do FBSI (`95,37%`, Rezende da Silva et al., 2025).

### 3.2 Impacto Operacional na Ação de Manejo SDSU (`ADR-0009`, `227` amostras)

Mapeamento canônico alinhado ao FBSI (`0.0`, `0.5` → `aumentar`; `1.0` → `manter`; `2.0`, `3.0`, `4.0` → `reduzir`):

| Modelo | Acurácia de Ação | Taxa Global de Erro de Ação | Taxa entre Erros de Escore | Direção Oposta (`aumentar <-> reduzir`) | Erros Inofensivos (mesma ação) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`multiclass`** | **`96.92%`** | **`3.08%`** | `63.64%` | `1` | `4` |
| `ordinal` (CORAL) | `91.63%` | `8.37%` | **`41.30%`** | **`0`** | `27` |

- No `multiclass`, dos `11` erros de escore em `227` imagens, `4` foram inofensivos dentro da mesma faixa de decisão e `7` (`63.64%` dos erros de escore; `3.08%` do total) alteraram a ação recomendada, incluindo `1` erro de direção oposta (`reduzir -> aumentar`).
- No `ordinal` (CORAL), apesar de cometer `46` erros de escore (`19` alterando a ação, `8.37%` do total), nenhum erro cruzou em direção oposta (`0` em `aumentar <-> reduzir`), confirmando o trade-off qualitativo de monotonicidade observado na validação.

### 3.3 F1 por Classe SDSU no Conjunto de Teste

| Escore SDSU | Suporte (`test`) | F1 — `multiclass` | F1 — `ordinal` (CORAL) |
| --- | ---: | ---: | ---: |
| `0.0` | 13 | **`1.0000`** | `0.7879` |
| `0.5` | 40 | **`0.9877`** | `0.8052` |
| `1.0` | 40 | **`0.9231`** | `0.7164` |
| `2.0` | 18 | **`0.8333`** | `0.6512` |
| `3.0` | 40 | **`0.9630`** | `0.7179` |
| `4.0` | 76 | **`0.9605`** | `0.9103` |

### 3.4 Matrizes de Confusão no Conjunto de Teste (`6 × 6` e `3 × 3`)

#### `multiclass` — Matriz de Confusão SDSU (`6 × 6`, Linhas = Real, Colunas = Predito)

| Real \ Predito | `0.0` | `0.5` | `1.0` | `2.0` | `3.0` | `4.0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.0` | **13** | 0 | 0 | 0 | 0 | 0 |
| `0.5` | 0 | **40** | 0 | 0 | 0 | 0 |
| `1.0` | 0 | 0 | **36** | 1 | 0 | 3 |
| `2.0` | 0 | 0 | 2 | **15** | 1 | 0 |
| `3.0` | 0 | 0 | 0 | 1 | **39** | 0 |
| `4.0` | 0 | 1 | 0 | 1 | 1 | **73** |

#### `multiclass` — Matriz de Confusão de Ações (`3 × 3`)

| Real \ Predito | `aumentar` | `manter` | `reduzir` |
| --- | ---: | ---: | ---: |
| `aumentar` | **53** | 0 | 0 |
| `manter` | 0 | **36** | 4 |
| `reduzir` | 1 | 2 | **131** |

#### `ordinal` (CORAL) — Matriz de Confusão SDSU (`6 × 6`, Linhas = Real, Colunas = Predito)

| Real \ Predito | `0.0` | `0.5` | `1.0` | `2.0` | `3.0` | `4.0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.0` | **13** | 0 | 0 | 0 | 0 | 0 |
| `0.5` | 7 | **31** | 2 | 0 | 0 | 0 |
| `1.0` | 0 | 6 | **24** | 7 | 3 | 0 |
| `2.0` | 0 | 0 | 1 | **14** | 3 | 0 |
| `3.0` | 0 | 0 | 0 | 3 | **28** | 9 |
| `4.0` | 0 | 0 | 0 | 1 | 4 | **71** |

#### `ordinal` (CORAL) — Matriz de Confusão de Ações (`3 × 3`)

| Real \ Predito | `aumentar` | `manter` | `reduzir` |
| --- | ---: | ---: | ---: |
| `aumentar` | **51** | 2 | 0 |
| `manter` | 6 | **24** | 10 |
| `reduzir` | 0 | 1 | **133** |

### 3.5 Análise por Fazenda no Teste (`ADR-0001`)

| Fazenda (`farm`) | Amostras (`test`) | `multiclass` — Acurácia Escore | `multiclass` — Acurácia Ação | `ordinal` — Acurácia Escore | `ordinal` — Acurácia Ação | Observação (`ADR-0001`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `0` | 1 | `1.0000` | `100.00%` | `0.0000` | `100.00%` | Suporte mínimo (`n=1`) |
| `1` | 10 | `1.0000` | `100.00%` | `0.8000` | `100.00%` | Sem erro de ação em ambos |
| `2` | 4 | `0.5000` | `75.00%` | `0.7500` | `100.00%` | Amostra pequena (`n=4`) |
| `3` | 50 | `0.9600` | `100.00%` | `0.8800` | `100.00%` | 100% de acurácia operacional |
| `4` | 3 | `1.0000` | `100.00%` | `0.3333` | `33.33%` | Amostra pequena (`n=3`) |
| `5` | 85 | `0.9647` | `96.47%` | `0.9059` | `96.47%` | `1` erro oposto no `multiclass` (`0` no `ordinal`) |
| `6` | 44 | `0.9091` | `93.18%` | `0.5227` | `68.18%` | Queda acentuada do `ordinal` |
| `7` | 30 | `1.0000` | `100.00%` | `0.8333` | `100.00%` | 100% no `multiclass` |

> **Nota metodológica (`ADR-0001`):** Conforme documentado na auditoria do FBSI, os splits estratificados por escore **não isolam fazendas entre `train`, `val` e `test`** (devido à ausência de metadado temporal e ao forte desbalanceamento entre as 9 fazendas; a Fazenda 8 possui apenas 7 amostras no dataset e não aparece no split `test`). Assim, os números por fazenda medem generalização dentro das fazendas observadas, não em fazendas inéditas.

---

## 4. Resultados Finais no Conjunto de Teste — Módulo B (Curral / CVB)

### 4.1 Detector `yolo11n` Congelado (`yolo_cvb_yolo11n_seed42_best.pt`)

- **Escopo avaliado:** `5.700` quadros do split `test` a `5 fps` (`700` quadros de fundo sem bovinos, `0` corrompidos), contendo `30.138` caixas GT distribuídas em `76` clipes de `data/splits/cvb_test.csv`.
- **Referência congelada na validação (`val`):** `val_mAP50 = 0.8659`.
- **Métricas finais no split `test`:**

| Indicador | Valor (`test`) | Valor completo / Observação |
| --- | ---: | --- |
| **`test_mAP50`** | **`0.8459`** | `0.845893` (queda moderada de `-0.0200` vs. `val`) |
| **`test_mAP50_95`** | **`0.5806`** | `0.580588` |
| **`test_precision`** | **`0.8553`** | Precisão na classe única `0: cow` |
| **`test_recall`** | **`0.8556`** | Revocação (incluindo anotações `hidden`) |
| **MLflow Run ID** | `4bf386fb0332491a9e09f655acf86846` | Experimento `modulo-b-curral`, `split="test"` |

### 4.2 Classificadores Temporais (`gru`, `lstm`, `transformer`)

- **Escopo avaliado:** **`67` clipes** com janelas válidas via ByteTrack (dos `76` clipes do split `test`; os demais não possuem trajetórias válidas com rótulo supervisionado), totalizando **`2.005` janelas** com configuração fixa `T = 25` / `stride = 10` / `min_valid_frames = 5` / `fps = 5.0` e vetor de entrada `input_dim = 521` (`512-d` embedding visual `resnet18` + `9-d` cinemática padronizada estritamente com `kinematics_mean` e `kinematics_std` ajustados no `train` e embutidos no checkpoint).
- **Referência congelada na validação (`val`, Issue #9):** `lstm` `0.6155` (acurácia `84.00%`, **selecionado**), `transformer` `0.6140` (acurácia `83.79%`), `gru` `0.6050` (acurácia `83.47%`).

| Arquitetura | Melhor Época | Checkpoint SHA-256 | `F1-macro` (9 presentes) | `F1-macro` (10 canônicas) | Acurácia (`test`) | `F1-weighted` | Selecionado em `val` | MLflow Run ID |
| --- | ---: | --- | ---: | ---: | ---: | ---: | :---: | --- |
| `gru` | 7 | `978747fc690cdb6b88e3b30fe58df642ca26f0e288cf0b099b2d703b50fedaf2` | `0.6176` | `0.5558` | `0.8449` (`84.49%`) | `0.8403` | Não | `94f1a39975d64c5680bd4eb1f23776ba` |
| **`lstm`** | **21** | `d67943c3932fa49416ba074b26961954d094a49e63ae71e4197256947a2623d9` | **`0.6555`** | **`0.5900`** | **`0.8658` (`86.58%`)** | **`0.8603`** | **Sim** | `416651c9acd74e4ca1721dea71e6fa37` |
| `transformer` | 7 | `051219cb9dcdcbb4b497f9084bfd743923744cc249117bd0461a99418ee2b9dd` | `0.6055` | `0.5450` | `0.8514` (`85.14%`) | `0.8391` | Não | `b77669bb85e34ea49e1ced33a393d918` |

> **Nota sobre a classe rara `running` (`ADR-0002` / `ADR-0012`):** Os únicos `3` clipes com comportamento `running` em todo o CVB foram alocados no split `train` pela estratificação em `beh_code`. Assim, `running` possui **`support = 0` tanto em `val` quanto em `test`**. Por transparência, reportam-se simultaneamente `F1-macro (9 presentes)` e `F1-macro (10 canônicas)` (onde `running` entra com `0.0000`).

### 4.3 F1 e Suporte por Comportamento no Teste (`2.005` janelas)

| Comportamento | Suporte (`test`) | F1 `gru` | F1 `lstm` | F1 `transformer` |
| --- | ---: | ---: | ---: | ---: |
| `drinking` | 56 | `0.7664` | **`0.8257`** | `0.7664` |
| `grazing` | 979 | `0.9397` | **`0.9551`** | `0.9408` |
| `grooming` | 60 | `0.2667` | **`0.4270`** | `0.1944` |
| `other` | 40 | `0.1176` | `0.1000` | **`0.1333`** |
| `resting-lying` | 493 | `0.9036` | **`0.9179`** | `0.9050` |
| `resting-standing` | 167 | `0.7248` | **`0.7379`** | `0.7198` |
| `ruminating-lying` | 134 | `0.6853` | `0.6827` | **`0.7104`** |
| `ruminating-standing` | 33 | `0.6667` | **`0.7143`** | `0.6585` |
| `running` *(suporte zero em `test`)* | 0 | `0.0000` | `0.0000` | `0.0000` |
| `walking` | 43 | `0.4874` | **`0.5393`** | `0.4211` |

**Destaques comparativos no teste:**
- O **`lstm`** selecionado previamente em `val` confirmou a liderança também no conjunto de teste (`F1-macro` presente de `0.6555` vs. `0.6176` do `gru` e `0.6055` do `transformer`; acurácia `86.58%`), superando inclusive a sua marca de validação (`0.6155`).
- O sinal operacional principal do painel — **`grazing`** (`979` janelas, base de `feeding_minutes` em `app/simulated_day.py`) — atingiu **`0.9551`** de F1 no `lstm`, acompanhado de **`0.9179`** em `resting-lying` e **`0.8257`** em `drinking`.

---

## 5. Auditoria `ADR-0008` / `RNF02` e Bundle Congelado do Painel (`outputs/panel_test_bundle/`)

1. **Auditoria MLflow (`ADR-0008`):** após a conclusão das execuções do Módulo A e do Módulo B no Colab, a varredura sobre `/content/drive/MyDrive/painel-confinamento/mlflow/mlruns` confirmou **`0` arquivos binários proibidos** (`.pt`, `.pth`, `.npy`, `.parquet`).
2. **Trava de avaliação única (`ADR-0016` / `RNF02`):** ambos os avaliadores gravam `test_eval_manifest.json` (`status = "completed"`) e bloqueiam reexecuções subsequentes com `FileExistsError` caso `--force` não seja informado explicitamente.
3. **Congelamento dos vencedores da validação (`outputs/panel_test_bundle/`, commit `ce36851`):** sem re-seleção pós-teste, apenas as predições de teste de `multiclass` (Módulo A) e `lstm` (Módulo B) foram exportadas e versionadas:

| Arquivo em `outputs/panel_test_bundle/` | Tamanho | SHA-256 | Conteúdo / Proveniência |
| --- | ---: | --- | --- |
| `test_predictions_module_a.csv` | `38.651` bytes | `d2dfb56d1befce52d46c2cc440cb4de46707e25caa742cd82768a3038ac5b452` | Modelo `multiclass` (`227` amostras de `fbsi_test.csv`, esquema `ADR-0007`) |
| `test_predictions_module_b.parquet` | `135.429` bytes | `9cd2775b97f401ea3da65543c9d646089229f3d947bf8c82e373a7dca13230d2` | Modelo `lstm` (`67` clipes, `2.005` janelas de `cvb_test.csv`, esquema `ADR-0013`) |
| `bundle_manifest.json` | `1.492` bytes | — | Manifesto `schema_version = "1.0"` com checkpoints, hashes e Run IDs |

### Resumo dos 4 Lotes Simulados no Painel (`data_origin = "frozen_test_predictions"`, `seed = 42`)

Saída determinística carregada por `load_simulated_day(splits_dir="data/splits", bundle_dir="outputs/panel_test_bundle", seed=42)`:

| Lote | Perfil Simulado | Escore Médio SDSU | Ação Predominante | Ativ. Alimentar Média (`grazing`, min/h) | Água (`drinking`, min/h) | Ruminação (`ruminating`, min/h) | Alertas Disparados (Severidade) |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `Lote 01` | Equilíbrio esperado | `1.00` | `manter` | `23.95` (`23.9463`) | `1.42` (`1.4224`) | `2.23` (`2.2292`) | `0` (Nenhum) |
| `Lote 02` | Sobra alta e baixa atividade | `2.33` | `reduzir` | `3.78` (`3.7768`) | `0.00` (`0.0000`) | `20.40` (`20.3981`) | `1` — `HIGH_LEFTOVER_LOW_FEEDING` (`alta`) |
| `Lote 03` | Cocho limpo e alta atividade | `0.33` | `aumentar` | `42.09` (`42.0914`) | `1.26` (`1.2612`) | `3.95` (`3.9519`) | `1` — `CLEAN_BUNK_HIGH_FEEDING` (`media`) |
| `Lote 04` | Sobra crítica recorrente | `3.33` | `reduzir` | `17.34` (`17.3370`) | `2.01` (`2.0106`) | `6.44` (`6.4375`) | `1` — `CRITICAL_RECURRENT_LEFTOVER` (`media`) |

---

## 6. Evidências de Deploy no Hugging Face Spaces (`5.1`, `ADR-0017`, `RNF05` / `RNF06`)

- **Página do Space:** `https://huggingface.co/spaces/deverik/painel-diario-confinamento` (`HTTP 200`, estado `RUNNING`)
- **Host estático direto:** `https://deverik-painel-diario-confinamento.static.hf.space` (`HTTP 200`, `56.149` bytes, `RNF06=True`, `frozen_test_predictions=True`, `Lote 01–04` verificados)
- **Commit no Hugging Face Spaces:** [`f9600901b300ac908204a8a19e7d7dc16c133f3a`](https://huggingface.co/spaces/deverik/painel-diario-confinamento/commit/f9600901b300ac908204a8a19e7d7dc16c133f3a)
- **Runtime publicado:** `sdk: static`, `app_file: index.html` (tier gratuito).

### Adaptação Documentada da `ADR-0017` (`402 Payment Required` em 2026)

Durante a criação do Space em 2026, a API do Hugging Face Spaces retornou **`402 Payment Required`** ao tentar provisionar `sdk: gradio` em `cpu-basic` gratuito com a política explícita: *"Static Spaces are free for everyone, but hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription"*. Para manter a demo pública **100% gratuita e acessível sem conta PRO**:

1. **App Gradio CPU e empacotador `--sdk gradio` preservados intactos:** tanto o aplicativo completo em CPU (`app/dashboard.py`, `app/app.py`) quanto o construtor/verificador Gradio (`python -m deploy.build_hf_space --sdk gradio --output-dir dist/hf_space --verify`, `sdk_version=6.33.0`) continuam 100% funcionais e testados para execução local em CPU ou em eventual ambiente HF PRO.
2. **Publicação pública gratuita via `--sdk static`:** foi adicionado e validado o modo `--sdk static` em `deploy/build_hf_space.py` (`python -m deploy.build_hf_space --sdk static --output-dir dist/hf_space_static --verify`), que serializa exatamente a saída determinística de `load_simulated_day(splits_dir="data/splits", bundle_dir="outputs/panel_test_bundle")` (`data_origin="frozen_test_predictions"`, `schema_version="1.0"`, `seed=42`) em um painel HTML/JS interativo sem dependências externas (`index.html`), exibindo o aviso permanente `RNF06` e as licenças `RNF07`.

---

## 7. Evidências de Verificação Local e CI em CPU

| Verificação | Comando | Resultado Observado |
| --- | --- | --- |
| Linter (`ruff`) | `ruff check .` | `All checks passed!` (`0` erros) |
| Formatação (`ruff`) | `ruff format --check .` | `78 files already formatted` |
| Suíte automatizada completa (`pytest`) | `pytest -v` | `681 passed` (`0` falhas) |
| Auditoria Git (`dados/` ignorado) | `git ls-files dados/` | Saída vazia (`0` arquivos rastreados) |
| Smoke check do painel CPU | `python -m app.dashboard --check-only` | Inicialização confirmada em `data_origin = "frozen_test_predictions"` |
