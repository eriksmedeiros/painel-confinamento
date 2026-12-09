# Relatório Técnico — Issue #12 (Painel Diário em CPU, Dia Simulado *Test-Only* e Alertas de Manejo)

- **Issue / Épico:** Issue #12 (`US08` / `RF08` / `RF09` / `RF10` / `RNF01` / `RNF02` / `RNF05` / `RNF06` / `RNF08`) — Épico E04 (Painel Consolidado e Alertas de Manejo)
- **Branch de execução:** `feature/12-painel-dia-simulado-por-lote-alertas-de-manejo`
- **Commits anteriores da entrega:**
  - `3163bc6` — `feat: implementa motor determinístico de alertas de manejo` (`app/alerts.py`, `tests/test_alerts.py`)
  - `7193d8d` — `feat: implementa agregação temporal sem dupla contagem e dia simulado test-only` (`app/simulated_day.py`, `tests/test_simulated_day_dashboard.py`)
  - `a5ef3da` — `feat: implementa painel Gradio leve em CPU com aviso RNF06` (`app/dashboard.py`, `app/app.py`, `tests/test_simulated_day_dashboard.py`)
- **Decisões Arquiteturais:**
  - [ADR-0003](../adr/0003-splits-versionados-em-csv-por-conjunto.md) — uso estrito dos CSVs versionados de split em `data/splits/`
  - [ADR-0007](../adr/0007-contrato-checkpoint-inferencia-cpu-e-predicoes-modulo-a.md) — esquema tabular de predições do Módulo A (`.csv`)
  - [ADR-0009](../adr/0009-mapeamento-canonico-sdsu-para-acao-alinhado-ao-fbsi.md) — reutilização de `score_to_action()` e `ManagementAction` de `models/bunk_action.py`
  - [ADR-0011](../adr/0011-rastreamento-intra-clipe-com-reset-e-contingencia-frame-fallback.md) / [ADR-0012](../adr/0012-janelamento-temporal-taxonomia-e-f1-macro-modulo-b.md) / [ADR-0013](../adr/0013-contrato-checkpoint-cpu-e-predicoes-temporais-modulo-b.md) — grade `5 fps` (`frame_step = 6` em `30 fps`), janelas sobrepostas (`window_size = 25`, `window_stride = 10`), compatibilidade com `bytetrack`, `native` e `frame_fallback` (`track_id = -1`) e esquema `.parquet` do Módulo B
  - [ADR-0014](../adr/0014-agregacao-atividade-alimentar-sem-dupla-contagem-e-motor-alertas-puro.md) — agregação temporal sem dupla contagem (`grazing` como atividade alimentar primária + `drinking`/`ruminating` auxiliares) e motor determinístico de 3 regras em Python puro
  - [ADR-0015](../adr/0015-contrato-pacote-dia-simulado-test-only-e-desacoplamento-issue-11.md) — contrato versionado (`schema_version = "1.0"`) de dia simulado *test-only* (`demo_test_metadata` vs. `frozen_test_predictions`), runtime CPU sem PyTorch e banner permanente `RNF06`
- **Isolamento do conjunto de teste (`RNF02`):** **100% preservado**. Nenhum checkpoint `.pt` dos Módulos A ou B foi executado sobre o split `test` nesta issue. Os metadados estruturais de `data/splits/fbsi_test.csv` (`227` linhas) e `data/splits/cvb_test.csv` (`76` linhas) alimentam o modo pré-avaliação (`data_origin = "demo_test_metadata"`), e `validate_test_only_ids()` bloqueia com `ValueError` qualquer `name_id` ou `clip_id` proveniente de `train`, `val` ou desconhecido.

---

## 1. Escopo Entregue

| Artefato | Papel na Arquitetura (`RNF08`) |
| --- | --- |
| `app/alerts.py` | Motor determinístico puro (`AlertRuleId`, `AlertSeverity`, `AlertThresholds`, `BunkReading`, `HourlyActivity`, `ManagementAlert`, `evaluate_lot_alerts()`) sem imports de `torch`, `timm`, `ultralytics` ou `gradio`. |
| `app/simulated_day.py` | Leitor leve de `fbsi_test.csv` e `cvb_test.csv` sem `torch`, validador *test-only* (`validate_test_only_ids()`), agregador temporal sem dupla contagem (`aggregate_clip_behavior_minutes()`), carregador versionado (`schema_version = "1.0"`) e gerador determinístico `build_simulated_day()` / `load_simulated_day()`. |
| `app/dashboard.py` | Interface Gradio (`gradio>=6.0,<7`, `gr.Blocks`) em CPU, constante `SIMULATION_AND_DOMAIN_NOTICE`, formatadores tabulares/Markdown, gráfico nativo `gr.BarPlot`, seletor interativo por lote (`gr.Dropdown`) e CLI (`python -m app.dashboard`, incluindo `--check-only`). |
| `app/app.py` | Entrypoint fino para execução local e deploy em CPU (compatível com Hugging Face Spaces na Issue #11), expondo `demo = build_dashboard()`. |
| `tests/test_alerts.py` | Testes unitários do motor de alertas (disparo, não disparo, fronteiras, combinação multi-alerta, sobrescrita de limiares, validação estrita e isolamento de imports). |
| `tests/test_simulated_day_dashboard.py` | Testes de deduplicação em grade `5 fps`, `frame_fallback`, paridade dos leitores *test-only*, rejeição de `train`/`val`, reprodutibilidade `seed=42`, modos `demo_test_metadata` e `frozen_test_predictions`, callbacks Gradio em CPU e aviso `RNF06`. |
| `.github/workflows/ci.yml` | Inclusão de `"gradio>=6.0,<7"` na etapa `Instalar dependências de teste (CPU)` do job `test`. |

---

## 2. Arquitetura em CPU sem PyTorch (`RNF05`) e Agregação Temporal (`ADR-0014`)

### 2.1 Isolamento de Dependências em Runtime (`RNF05`)

- `app/alerts.py` utiliza exclusivamente a biblioteca padrão do Python e `models/bunk_action.py` (`ADR-0009`).
- `app/simulated_day.py` lê `data/splits/fbsi_test.csv` e `data/splits/cvb_test.csv` diretamente com `pandas` (em vez de importar `data/splits.py`, que importa `train/seed.py` → `torch`), mantendo o runtime do painel totalmente livre de `torch`, `timm` e `ultralytics`.
- `app/dashboard.py` e `app/app.py` consomem apenas `app.alerts`, `app.simulated_day`, `pandas` e `gradio`.

### 2.2 Agregação Temporal Sem Dupla Contagem em Grade `5 fps` (`ADR-0012` / `ADR-0014`)

Como as janelas temporais do Módulo B possuem sobreposição (`window_size = 25` quadros, `window_stride = 10` quadros a `5 fps`, equivalente a `frame_step = 6` na indexação original de `30 fps`), somar janelas brutas multiplicaria a contagem das regiões sobrepostas:

1. **Reconciliação por slot discreto `(clip_id, track_id, frame_idx)`:** para cada linha de predição (`ADR-0013`), `aggregate_clip_behavior_minutes()` percorre os índices `range(start_frame_idx, end_frame_idx + 1, frame_step)` (garantindo inclusão de `end_frame_idx` quando não alinhado ao passo) e acumula os vetores de probabilidade `prob_<behavior>` nas `10` classes canônicas (`CANONICAL_BEHAVIORS` em ordem alfabética).
2. **Média e desempate determinístico:** para cada slot único `(clip_id, track_id, frame_idx)`, calcula-se a média aritmética das probabilidades das janelas que cobrem aquele slot e aplica-se `np.argmax()` (primeiro índice em caso de empate, determinístico pela ordem alfabética de `CANONICAL_BEHAVIORS`). O método trata de forma idêntica saídas de `bytetrack`, `native` e `frame_fallback` (`track_id = -1`), preservando trajetórias distintas de múltiplos animais (`(clip_id, track_id)`).
3. **Convenção `15 s → min/h` e separação de sinais (`ADR-0014`):** a partir da fração de slots únicos de cada clipe (`soma == 1.0`):
   - **Atividade alimentar primária (`feeding_minutes`):** estritamente `grazing`, convertida por `fração(grazing) * 60.0` em `[0.0, 60.0]` min/h.
   - **Contexto comportamental auxiliar:** `drinking_minutes = fração(drinking) * 60.0` e `ruminating_minutes = (fração(ruminating-lying) + fração(ruminating-standing)) * 60.0`, exibidos no painel sem interferir nos limiares de atividade alimentar.

---

## 3. Regras Determinísticas de Alerta e Limiares Padrão (`RF10`)

O motor `evaluate_lot_alerts()` em `app/alerts.py` avalia três regras determinísticas configuráveis via `AlertThresholds` (`DEFAULT_THRESHOLDS`), ordenando a saída por severidade (`alta` antes de `media`) e depois por ordem canônica da regra:

| Regra (`AlertRuleId`) | Severidade | Condição de Disparo (Limiares Padrão) | Interpretação / Recomendação |
| --- | :---: | --- | --- |
| `HIGH_LEFTOVER_LOW_FEEDING` | `alta` | Pelo menos 1 trato com `score >= high_leftover_score` (`2.0`) **e** média horária de `feeding_minutes < low_feeding_min_per_hour` (`15.0` min/h) | Sobra alta acompanhada de baixa atividade alimentar; investigar recusa (sanidade, dieta ou conforto térmico) e reduzir oferta no próximo trato. |
| `CLEAN_BUNK_HIGH_FEEDING` | `media` | Pelo menos 1 trato com `score <= clean_bunk_score` (`0.5`) **e** média horária de `feeding_minutes >= high_feeding_min_per_hour` (`30.0` min/h) | Cocho limpo com atividade alimentar elevada; possível suboferta de ração — avaliar aumento gradual conforme protocolo. |
| `CRITICAL_RECURRENT_LEFTOVER` | `media` | Tratos críticos com `score >= critical_leftover_score` (`3.0`) em sequência `>= min_consecutive_critical_feedings` (`2`) **ou** maioria estrita dos tratos do dia (`critical_count * 2 > total_feedings`) | Sobra crítica recorrente no cocho; revisar formulação/mistura, manejo de fornecimento e reduzir volume do trato. |

**Validações estritas de entrada (`app/alerts.py`):**
- Escores SDSU validados via `score_to_action()` (`models/bunk_action.py`), aceitando apenas `(0.0, 0.5, 1.0, 2.0, 3.0, 4.0)`.
- Minutos de atividade validados como números reais finitos em `[0.0, 60.0]` (rejeita booleanos, `NaN`, `±inf` e valores fora da faixa).
- Sequências vazias de `bunk_readings` ou `hourly_activities` e limiares incoerentes (`clean_bunk_score >= high_leftover_score`, `critical_leftover_score < high_leftover_score`, `low_feeding_min_per_hour >= high_feeding_min_per_hour`, `min_consecutive_critical_feedings < 1`) lançam `ValueError`.

---

## 4. Exemplos Reais dos 4 Lotes Simulados (`seed=42`, `demo_test_metadata`)

Execução determinística de `load_simulated_day()` (`schema_version = "1.0"`, `data_origin = "demo_test_metadata"`, `seed = 42`), montando `4` lotes com `3` tratos diários (`07:00`, `13:00`, `18:00`) e `8` horas simuladas (`07:00` a `14:00`, `1` clipe único por hora = `8` clipes por lote) amostrados exclusivamente de `fbsi_test.csv` e `cvb_test.csv`:

### 4.1 Visão Consolidada dos Lotes

| Lote | Perfil Simulado | Escore Médio SDSU | Ação Predominante | Ativ. Alimentar Média (`grazing`, min/h) | Água (`drinking`, min/h) | Ruminação (`ruminating`, min/h) | Clipes Únicos | Alertas Disparados (Severidade) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `Lote 01` | Equilíbrio esperado | `1.00` | `manter` | `20.7` (`20.700`) | `2.2` (`2.175`) | `11.9` (`11.925`) | `8` | `0` (`Nenhum`) |
| `Lote 02` | Sobra alta e baixa atividade | `2.33` | `reduzir` | `8.2` (`8.250`) | `2.5` (`2.475`) | `11.9` (`11.925`) | `8` | `1` — `HIGH_LEFTOVER_LOW_FEEDING` (`alta`) |
| `Lote 03` | Cocho limpo e alta atividade | `0.33` | `aumentar` | `38.9` (`38.925`) | `3.0` (`3.000`) | `5.3` (`5.325`) | `8` | `1` — `CLEAN_BUNK_HIGH_FEEDING` (`media`) |
| `Lote 04` | Sobra crítica recorrente | `3.33` | `reduzir` | `21.1` (`21.075`) | `2.1` (`2.100`) | `7.5` (`7.500`) | `8` | `1` — `CRITICAL_RECURRENT_LEFTOVER` (`media`) |

### 4.2 Rastreabilidade ao Split `test` (`name_id` e `clip_id` Reais) e Evidências de Alerta

| Lote | Tratos (`feeding_time` · `name_id` · fazenda · escore · ação) | Amostras de `clip_id` (split `cvb_test.csv`) | Detalhe do Alerta Disparado |
| --- | --- | --- | --- |
| `Lote 01` | `07:00` `score-1_14` (fazenda `4`, `1.0`, `manter`); `13:00` `score-1_104` (fazenda `6`, `1.0`, `manter`); `18:00` `score-1_193` (fazenda `7`, `1.0`, `manter`) | `0733_arm01_gopro1_20200325_025919_beh3_ani4_ins2_cut_14` (`07:00`, `43.2` min/h); `1330_arm01_gopro4_20200323_035752_beh5_ani1_ins2_cut_00022` (`08:00`, `6.0` min/h) | Sem alertas: escores em `1.0` e média alimentar de `20.7 min/h`. |
| `Lote 02` | `07:00` `score-2_0` (fazenda `2`, `2.0`, `reduzir`); `13:00` `score-3_146` (fazenda `6`, `3.0`, `reduzir`); `18:00` `score-2_26` (fazenda `3`, `2.0`, `reduzir`) | `1335_arm01_gopro4_20200323_035752_beh4_ani8_ins1_cut_00023` (`07:00`, `9.0` min/h); `1377_arm01_gopro4_20200324_041916_beh2_ani8_ins1_cut_00003` (`08:00`, `10.8` min/h) | **`HIGH_LEFTOVER_LOW_FEEDING` (`alta`)**: sobras `>= 2.0` nos 3 tratos com média alimentar de `8.25 min/h < 15.0 min/h`. |
| `Lote 03` | `07:00` `score-0_63` (fazenda `5`, `0.0`, `aumentar`); `13:00` `score-0.5_264` (fazenda `3`, `0.5`, `aumentar`); `18:00` `score-0.5_187` (fazenda `3`, `0.5`, `aumentar`) | `1312_arm01_gopro4_20200323_030449_beh1_ani3_ins2_cut_00015` (`07:00`, `43.2` min/h); `0851_arm01_gopro1_20200325_235812_beh1_ani8_ins3_cut_22` (`08:00`, `43.2` min/h) | **`CLEAN_BUNK_HIGH_FEEDING` (`media`)**: cocho limpo (`0.0`, `0.5`, `0.5`) com média alimentar de `38.925 min/h >= 30.0 min/h`. |
| `Lote 04` | `07:00` `score-3_262` (fazenda `6`, `3.0`, `reduzir`); `13:00` `score-4_332` (fazenda `5`, `4.0`, `reduzir`); `18:00` `score-3_184` (fazenda `6`, `3.0`, `reduzir`) | `0382_arm01_gopro1_20200324_003605_beh9_ani3_ins4_cut_1` (`07:00`, `43.2` min/h); `1373_arm01_gopro4_20200324_041916_beh2_ani3_ins1_cut_00004` (`08:00`, `9.0` min/h) | **`CRITICAL_RECURRENT_LEFTOVER` (`media`)**: `3` tratos críticos consecutivos (`3/3` do dia, `>= 3.0`), com atividade média de `21.075 min/h` (não dispara regra `HIGH_LEFTOVER_LOW_FEEDING`). |

---

## 5. Aviso Obrigatório de Simulação e Diferença de Domínio (`RNF06`)

O painel Gradio exibe permanentemente no topo (`format_notice_banner()` usando `SIMULATION_AND_DOMAIN_NOTICE` em `app/dashboard.py`) o aviso obrigatório exigido por `RNF06`:

1. **Caráter simulado (`RF08`):** o dia por lote é construído exclusivamente com amostras reservadas do split de **teste**, extrapolando clipes de `15 s` linearmente para `min/h` (`fração × 60.0`) como convenção acadêmica de simulação.
2. **Diferença de domínios entre os conjuntos de dados:** o Módulo A utiliza imagens de cocho de **confinamento de bovinos de corte no Brasil** (**FBSI** — UFMG/UFJF), enquanto o Módulo B utiliza vídeos de **bovinos Angus em pastejo na Austrália** (**CVB** — CSIRO).
3. **Transparência da origem ativa dos dados:** o banner informa explicitamente se o painel está operando com `data_origin = "demo_test_metadata"` (metadados dos splits de teste, sem inferência de checkpoints `.pt`) ou `data_origin = "frozen_test_predictions"` (predições congeladas da Issue #11), exibindo ainda `schema_version` e `seed`.

---

## 6. Contrato Versionado de Integração para a Issue #11 (`US10` / `RNF02`, `ADR-0015`)

O carregador `load_simulated_day()` em `app/simulated_day.py` (`schema_version = "1.0"`) permite comutar o painel para as predições reais do conjunto de teste na **Issue #11** sem nenhuma alteração de código:

### 6.1 Esquemas Esperados (100% restritos ao split `test`)

- **Módulo A — CSV (`ADR-0007`):** colunas obrigatórias `MODULE_A_REQUIRED_COLUMNS`:
  `name_id`, `farm`, `true_score`, `pred_score`, `confidence`, `prob_0.0`, `prob_0.5`, `prob_1.0`, `prob_2.0`, `prob_3.0`, `prob_4.0`.
  - Todos os `name_id` devem existir em `data/splits/fbsi_test.csv` (`227` amostras). `pred_score` e `true_score` são validados contra `SDSU_SCORES`, e `confidence` em `[0.0, 1.0]`.
- **Módulo B — Parquet (`ADR-0013`):** colunas obrigatórias `MODULE_B_REQUIRED_COLUMNS`:
  `clip_id`, `track_id`, `window_idx`, `start_frame_idx`, `end_frame_idx`, `valid_frames`, `true_behavior`, `pred_behavior`, `confidence` + as 10 colunas `prob_<behavior>` em `CANONICAL_BEHAVIORS`.
  - Todos os `clip_id` devem existir em `data/splits/cvb_test.csv` (`76` clipes), e probabilidades não finitas ou pacotes parciais (apenas um dos dois arquivos fornecido) são rejeitados com `ValueError`.

### 6.2 Ordem de Resolução de Caminhos (`_resolve_bundle_paths()`)

1. **Argumentos explícitos / CLI (prioridade máxima):** `--module-a-csv <caminho>` e `--module-b-parquet <caminho>` em `python -m app.dashboard` (ou parâmetros `module_a_csv` e `module_b_parquet` em `load_simulated_day()` / `build_dashboard()`).
2. **Variáveis de ambiente:** `PAINEL_MODULE_A_TEST_CSV` e `PAINEL_MODULE_B_TEST_PARQUET` (ambas definidas).
3. **Diretório padrão do pacote congelado:** `outputs/panel_test_bundle/test_predictions_module_a.csv` e `outputs/panel_test_bundle/test_predictions_module_b.parquet` (configurável via `--bundle-dir`).
4. **Fallback controlado pré-avaliação:** na ausência dos arquivos congelados, ativa automaticamente `data_origin = "demo_test_metadata"` a partir de `data/splits/fbsi_test.csv` e `data/splits/cvb_test.csv`.

---

## 7. Evidências de Verificação Automatizada em CPU

Todas as verificações abaixo foram executadas localmente em ambiente Windows + Python `3.11.9` (CPU) após as alterações finais da Issue #12:

| Verificação | Comando | Resultado Observado |
| --- | --- | --- |
| Linter (`ruff`) | `ruff check .` | `All checks passed!` (código de saída `0`) |
| Formatação (`ruff`) | `ruff format --check .` | `70 files already formatted` (código de saída `0`) |
| Testes da Issue #12 | `py -3.11 -m pytest tests/test_alerts.py tests/test_simulated_day_dashboard.py -q` | `77 passed in 17.30s` |
| Suíte completa do repositório | `py -3.11 -m pytest -v` | `626 passed in 58.87s` (código de saída `0`, `0` falhas, `0` skips) |
| Smoke test do painel Gradio em CPU | `py -3.11 -m app.dashboard --check-only` | Execução concluída com código de saída `0` (`CHECK_ONLY_EXIT=0`) |
