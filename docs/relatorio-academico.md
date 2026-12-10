# Relatório Acadêmico — Painel Diário do Confinamento

> **Disciplina:** Deep Learning · **Autor:** Erik Silva de Medeiros · **Data:** Dezembro de 2026
> **Repositório:** `painel-confinamento` (`commit` avaliado: `6300ab1`; pacote congelado: `ce36851`)
> **Demonstração Pública Online (Hugging Face Spaces):** [https://huggingface.co/spaces/deverik/painel-diario-confinamento](https://huggingface.co/spaces/deverik/painel-diario-confinamento)

---

## 1. Resumo Executivo e Definição do Problema

Em sistemas intensivos de bovinocultura de corte (confinamento), os custos com alimentação representam tipicamente entre **60% e 80% do custo operacional** (Data in Brief, 2023). Na rotina de manejo, o ajuste diário da quantidade de ração fornecida depende da **leitura visual do cocho**: um tratador inspeciona as sobras do trato anterior e atribui um escore discreto (como a escala SDSU — *South Dakota State University*, de `0.0` a `4.0`) para decidir entre **aumentar**, **manter** ou **reduzir** a oferta. Essa avaliação presencial sofre de variabilidade interobservador e, isoladamente, não captura a dinâmica comportamental dos animais ao longo do dia (pastejo/alimentação, ingestão de água, ruminação e descanso). Subestimar a oferta reduz o ganho médio diário; superestimar gera desperdício econômico e eleva o risco de distúrbios digestivos como acidose.

O **Painel Diário do Confinamento** é um protótipo acadêmico modular de visão computacional desenvolvido em ciclo enxuto de duas semanas que integra duas frentes complementares em um painel analítico leve em CPU:

1. **Módulo A — Leitura de Cocho (`RF01`, `RF02`):** classifica fotografias de cocho nos **6 escores da escala SDSU** (`0.0`, `0.5`, `1.0`, `2.0`, `3.0`, `4.0`) por meio de redes neurais convolucionais (`ResNet50` via `timm`), comparando classificação multiclasse padrão contra regressão ordinal monotônica (`CORAL`), e traduz deterministicamente o escore em recomendação operacional de manejo (`aumentar`, `manter`, `reduzir`), mensurando o impacto prático dos erros na decisão final.
2. **Módulo B — Comportamento Bovino em Vídeo (`RF03`–`RF06`):** detecta bovinos quadro a quadro com `YOLO11n` ajustado (`ultralytics`), rastreia trajetórias intra-clipe com `ByteTrack`, extrai representações visuais congeladas (`ResNet18`, `512-d`) combinadas à cinemática de caixa (`9-d`) e compara arquiteturas temporais recorrentes (`GRU` e `LSTM`) contra um encoder `Transformer` temporal para classificar **10 comportamentos canônicos** em janelas deslizantes de `5,0 s` (`25` quadros a `5 fps`).
3. **Painel Diário Simulado & Motor de Alertas (`RF08`–`RF10`):** consolida as predições **exclusivamente do conjunto de teste congelado** em um dia simulado por lote (`Lote 01` a `Lote 04`), agrega minutos horários de atividade alimentar sem dupla contagem em grade `5 fps`, dispara alertas determinísticos por regras e expõe permanentemente o aviso metodológico de simulação e divergência de domínios (`RNF06`).

### Síntese dos Resultados Finais no Conjunto de Teste Congelado (`RNF02`)

Sob protocolo rigoroso de isolamento em que o conjunto de teste foi avaliado **uma única vez** após o congelamento da seleção em validação (`seed = 42`), os modelos selecionados alcançaram:

- **Módulo A (`ResNet50 multiclass`, `227` imagens de teste do FBSI):** **`95,15%` de acurácia** (`0.9446` de `F1-macro`, `0.0925` de `MAE` ordinal em degraus) e **`96,92%` de acurácia na ação de manejo** (taxa global de erro operacional de apenas **`3,08%`**, `7/227`), aproximando-se do estado da arte publicado com *ensemble* no mesmo conjunto (`95,37%`, Rezende da Silva et al., 2025) utilizando um único modelo leve.
- **Módulo B — Detector (`YOLO11n`, `5.700` quadros e `30.138` caixas *ground truth* em `76` clipes de teste do CVB):** **`test_mAP50 = 0.8459`** (`test_mAP50_95 = 0.5806`, precisão `0.8553`, revocação `0.8556`).
- **Módulo B — Classificador Temporal (`LSTM`, `2.005` janelas sobre `67` clipes com trajetórias `ByteTrack` válidas):** **`F1-macro = 0.6555`** sobre as 9 classes presentes no teste (`0.5900` considerando as 10 classes canônicas com `running` em suporte zero), **`86,58%` de acurácia** e **`0.8603` de `F1-weighted`**, superando `GRU` (`F1-macro = 0.6176`, `84,49%` acurácia) e `Transformer` (`F1-macro = 0.6055`, `85,14%` acurácia).

---

## 2. Datasets, Governança e Splits Sem Vazamento

A auditoria somente-leitura realizada antes de qualquer treinamento ([auditoria-dados.md](auditoria-dados.md)) verificou integridade, esquemas de anotação, metadados e licenças dos dois conjuntos públicos locais (`dados/`, estritamente não versionados no Git conforme `RNF07`).

### 2.1 Caracterização dos Conjuntos de Dados

| Característica | FBSI (*Feed Bunk Score Images*) | CVB (*Cattle Visual Behaviors*) |
| --- | --- | --- |
| **Origem e Domínio** | Confinamentos de corte no Brasil (UFMG / UFJF) | 8 bovinos Angus em pastejo na Austrália (CSIRO) |
| **Módulo Alvo** | Módulo A — Leitura de Cocho | Módulo B — Comportamento em Vídeo |
| **Volume Auditado** | `1.511` imagens + `1.511` XMLs + `annotations.csv` (1:1) | `502` clipes (`411–450` quadros a `30 fps`, `1920×1080`, `225.829` quadros, `14,26 GiB`) |
| **Anotações** | `6` escores SDSU (`0.0`, `0.5`, `1.0`, `2.0`, `3.0`, `4.0`) e `adjustment` | `1.163.408` caixas COCO em pixels `[x, y, w, h]`, `12` rótulos (`10` canônicos + `hidden` + `none`), `track_id` em `100%` |
| **Metadados Críticos** | `farm` (`9` fazendas: `0`–`8`), sem data/timestamp | `beh_code` (`beh1`–`beh9`) e `230` prefixos `recording_prefix` GoPro; `attributes.id` conhecido em `87,40%` (`12,60%` `"unknown"`) |
| **Licença (`RNF07`)** | **CC BY 4.0** (Mendeley Data) | **CC BY-NC-SA 4.0** (uso estritamente não comercial + ShareAlike) |

### 2.2 Estratégia de Divisão (70/15/15) e Prevenção de Vazamento (`RNF02`)

Os splits foram congelados previamente no repositório em seis arquivos CSV em `data/splits/` e um manifesto de hashes ([splits_metadata.json](../data/splits/splits_metadata.json)) sob `seed = 42` (`ADR-0003`):

| Conjunto | Critério de Divisão e Estratificação | `train` (70%) | `val` (15%) | `test` (15%) | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| **FBSI** (`ADR-0001`) | Estratificado por `score` SDSU (sem agrupamento por `farm`) | `1.057` fotos | `227` fotos | `227` fotos | `1.511` fotos |
| **CVB** (`ADR-0002`) | Estrito por `clip_id`, estratificado por `beh_code` (`beh1`–`beh9`) | `351` clipes (`26.319` q.) | `75` clipes (`5.621` q.) | `76` clipes (`5.700` q.) | `502` clipes (`37.640` q. a `5 fps`) |

Duas decisões estruturais de governança merecem destaque:

1. **FBSI sem agrupamento por fazenda (`ADR-0001`):** o dataset não possui carimbo temporal e exibe desbalanceamento severo entre as 9 fazendas — a Fazenda `5` concentra `37,86%` (`572/1.511`) de todas as fotos e `71,0%` (`360/507`) das imagens de escore `4.0`, enquanto diversas fazendas não contêm todos os escores (ex.: Fazenda `4` possui apenas `9` imagens, todas `1.0`). Uma busca exaustiva por partições disjuntas por fazenda que mantivessem os 6 escores nos três splits atingiu no máximo `~62,7% / 17,7% / 19,6%` com classe mínima de apenas `2` imagens. Optou-se pela estratificação exata `70/15/15` por escore (alinhada ao protocolo original de validação do FBSI), preservando a coluna `farm` para auditoria desagregada de erro e declarando explicitamente que as métricas medem generalização dentro das fazendas observadas.
2. **CVB estrito por clipe (`ADR-0002`):** todos os quadros de um mesmo `clip_id` residem no mesmo split (`interseção = 0`), eliminando vazamento temporal intra-clipe. A estratificação utilizou o código `beh_code` (`beh1`–`beh9`, mínimo de `7` clipes em `beh9`) porque classes raras ocorrem como comportamento dominante em apenas `1` a `3` clipes (`other`: `1`, `drinking`: `2`, `grooming`: `2`, `running`: `3`). Como consequência transparente, os `3` clipes do comportamento `running` ficaram alocados em `train`, resultando em suporte zero em `val` e `test` (`ADR-0012`). Além disso, `359` clipes pertencem a `87` prefixos de gravação GoPro compartilhados (`230` prefixos distintos).

### 2.3 Pré-processamento Local do CVB em Passada Única (`RNF03` / `RNF04`)

Para viabilizar o treinamento em GPU no Google Colab sem saturar o Google Drive ou o barramento de I/O, o pipeline local ([data/preprocess_cvb.py](../data/preprocess_cvb.py)) executou em passada única:
- Subamostragem uniforme de `30 fps` para **`5 fps`** (`stride = 6`);
- Redimensionamento proporcional com lado maior de **`640 px`** (`1920×1080` → `640×360`, JPEG qualidade `85`);
- Conversão COCO → YOLO para classe única **`0: cow`**, preservando anotações `hidden` para proteger a revocação do detector e aplicando *clamping* determinístico nas bordas (`9` caixas ajustadas no total, `0` degeneradas descartadas, `ADR-0004`);
- Empacotamento híbrido (`ZIP_STORED` para `.jpg` e `ZIP_DEFLATED` para `.txt`, `data.yaml` e `preprocessing_manifest.json`) com layout achatado `<clip_id>__<frame_stem>` (`ADR-0005`).

O pacote gerado (`cvb_yolo_5fps_640.zip`) totalizou **`1.813.452.265` bytes** (`1,81 GB` decimais / `1.729,44 MiB`, redução de **`~88,2%`** frente aos `14,26 GiB` originais), preservando **todos os `502` clipes** (`37.640` quadros, `194.037` caixas YOLO e `4.530` quadros de fundo vazios; `contingency_applied = false`).

---

## 3. Arquitetura Geral e Cobertura da Ementa

A arquitetura desacopla integralmente os módulos de treinamento pesado (executados em GPU no Google Colab com rastreamento MLflow em `file://`) do runtime de apresentação e tomada de decisão em CPU (`RNF05`, `RNF08`), encontrando-se apenas no contrato tabular versionado (`outputs/panel_test_bundle/`).

```mermaid
flowchart TD
    FBSI["Dataset FBSI (1.511 fotos, Brasil)"] --> S1["Splits 70/15/15 por Score (ADR-0001/0003)"]
    CVB["Dataset CVB (502 clipes 30 fps, Australia)"] --> S2["Splits 70/15/15 por Clipe (ADR-0002/0003)"]

    S1 --> MA["Modulo A: ResNet50 (Multiclass vs CORAL Ordinal)"]
    MA --> ACT["Regra SDSU para Acao (aumentar, manter, reduzir)"]

    S2 --> PRE["Pre-processamento Local: 5 fps, 640 px, YOLO"]
    PRE --> YOLO["Detector YOLO11n (classe cow)"]
    YOLO --> BT["Rastreamento ByteTrack Intra-Clipe + ResNet18 (512-d)"]
    BT --> FEAT["Features Congeladas (.npy float16 + .parquet + 9-d cinematica)"]
    FEAT --> TEMP["Classificadores Temporais (GRU, LSTM vs Transformer, T=25)"]

    ACT --> BUNDLE["Pacote Congelado de Teste (outputs/panel_test_bundle)"]
    TEMP --> BUNDLE
    BUNDLE --> AGG["Agregacao 5 fps Sem Dupla Contagem (grazing min/h)"]
    AGG --> ALERTS["Motor Deterministico de 3 Alertas (app/alerts.py)"]
    ALERTS --> UI["Painel CPU Local (Gradio) e Publico (HF Spaces sdk: static)"]
```

### 3.1 Cobertura dos Quatro Tópicos da Ementa de Deep Learning

| Tópico da Ementa | Implementação no Projeto | Papel Arquitetural e Detalhes Técnicos |
| --- | --- | --- |
| **1. CNN** (`timm`) | `ResNet50` ([models/bunk_score.py](../models/bunk_score.py)) e `ResNet18` ([models/cattle_tracker.py](../models/cattle_tracker.py)) | **Módulo A:** `ResNet50` (`pretrained=True`, `224×224`, `AdamW` `lr=3e-4`, `weight_decay=1e-2`, `CosineAnnealingLR`, `30` épocas, `batch=32`, `class_weights="balanced"`, augmentations de campo apenas no `train`) em duas cabeças: *Multiclass* (Cross-Entropy + softmax) vs. *CORAL Ordinal* (projeção escalar compartilhada `nn.Linear(in_features, 1, bias=False)` + `5` vieses estritamente decrescentes via `softplus` e `BCEWithLogits` somada nos `5` limiares cumulativos `I(y > k)`, `ADR-0006`). **Módulo B:** `ResNet18` congelado (`512-d`, `float16`) extraindo embeddings visuais por recorte com `10%` de *padding* contextual (`ADR-0010`). |
| **2. YOLO** (`ultralytics`) | `YOLO11n` ([train/train_yolo_cvb.py](../train/train_yolo_cvb.py)) + `ByteTrack` | *Fine-tuning* para detecção de classe única `0: cow` (`25` épocas, `imgsz=640`, `batch=32`, `patience=8`, `rect=True`, `seed=42`). Acoplado ao rastreador intra-clipe `ByteTrack` (`conf=0.25`, `iou_threshold=0.50`, reset obrigatório a cada fronteira de `clip_id`, com contingência `frame_fallback` pronta, `ADR-0011`). |
| **3. RNN (`GRU` / `LSTM`)** (`RF05`) | `RecurrentBehaviorClassifier` ([models/behavior_temporal.py](../models/behavior_temporal.py)) | Projeção de entrada compartilhada (`Linear(521 -> 256) + LayerNorm + GELU + Dropout(0.2)`), `nn.GRU` (`730.122` parâmetros) ou `nn.LSTM` (`927.754` parâmetros) bidirecional de `2` camadas (`hidden_size=128`, saída `256-d`) com `pack_padded_sequence` / `pad_packed_sequence` + `masked_mean_pool` invariante ao *padding* + cabeça `LayerNorm + Dropout + Linear(256 -> 10)`. |
| **4. Transformer** (`RF06`) | `TransformerBehaviorClassifier` ([models/behavior_temporal.py](../models/behavior_temporal.py)) | Mesma projeção `521 -> 256`, `SinusoidalPositionalEncoding`, `nn.TransformerEncoder` Pre-LN (`norm_first=True`, `2` camadas, `nhead=4`, `dim_feedforward=512`, `activation="gelu"`, `dropout=0.2`, `src_key_padding_mask=~mask_bool`, `1.191.434` parâmetros) + `masked_mean_pool` + cabeça classificatória sobre as exatas mesmas features da RNN. |

### 3.2 Extração de Features, Janelamento Temporal e Motor de Decisão

- **Vetor de entrada temporal (`521-d`, `ADR-0010` / `ADR-0012`):** concatenação dos `512` atributos visuais (`ResNet18`, convertidos para `float32`) com `9` atributos cinemáticos intra-trajetória (`cx`, `cy`, `w`, `h`, `conf`, `dcx`, `dcy`, `dw`, `dh`), padronizados via Z-score (`KinematicsStats`) ajustado **estritamente sobre o split `train`** e persistido dentro de cada checkpoint `.pt`.
- **Janelamento e treinamento justo (`ADR-0012` / `ADR-0013`):** trajetórias `(clip_id, track_id)` fatiadas em janelas de `T = 25` quadros (`5,0 s`), `stride = 10` (`2,0 s`), mínimo de `5` quadros válidos (`1,0 s`) e exclusão de quadros rotulados como `hidden` ou `none` na supervisão temporal. Resultaram `9.787` janelas em `train`, `1.900` em `val` e `2.005` em `test`. As três arquiteturas compartilharam rigorosamente o mesmo otimizador e regularização: `AdamW(lr=1e-3, weight_decay=1e-2)`, `CosineAnnealingLR`, `grad_clip_norm=1.0`, `batch_size=128`, `epochs=40`, `patience=10` monitorando `val_f1_macro`, `CrossEntropyLoss` com `class_weights="sqrt_inv"` (calculado só no `train`) e `label_smoothing=0.05`.
- **Tradução SDSU → Ação (`models/bunk_action.py`, `ADR-0009`):** `0.0` e `0.5` → `aumentar` (*increase*); `1.0` → `manter` (*maintenance*); `2.0`, `3.0` e `4.0` → `reduzir` (*decrease*), alinhado à coluna `adjustment` oficial do FBSI.
- **Agregação sem dupla contagem e regras de alerta (`app/simulated_day.py`, `app/alerts.py`, `ADR-0014`):** janelas sobrepostas são reconciliadas por slot discreto `(clip_id, track_id, frame_idx)` em grade de `5 fps` (média das probabilidades e `argmax` determinístico). A atividade alimentar primária é definida estritamente por `grazing` (`fração × 60.0` min/h), exibindo `drinking` e `ruminating` (`ruminating-lying + ruminating-standing`) como contexto auxiliar. O motor avalia três regras determinísticas puras: `HIGH_LEFTOVER_LOW_FEEDING` (`alta`, escore `>= 2.0` com média alimentar `< 15.0 min/h`), `CLEAN_BUNK_HIGH_FEEDING` (`media`, escore `<= 0.5` com média alimentar `>= 30.0 min/h`) e `CRITICAL_RECURRENT_LEFTOVER` (`media`, `>= 2` tratos consecutivos `>= 3.0` ou maioria estrita no dia).

---

## 4. Decisões Arquiteturais Consolidadas (`ADR-0001` a `ADR-0017`)

Todo o histórico de engenharia do projeto foi registrado em 17 *Architecture Decision Records* em [adr/](../adr/), todos vigentes sem substituições (`Supersedes: none`):

| ADR | Decisão Arquitetural | Motivação / Consequência Principal |
| --- | --- | --- |
| **ADR-0001** | Estratificar FBSI em 70/15/15 por escore SDSU sem agrupamento por `farm` | Garante proporções balanceadas dos 6 escores; métricas refletem fazendas observadas (`RNF06`). |
| **ADR-0002** | Dividir CVB estritamente por `clip_id` estratificado por `beh_code` | Elimina 100% do vazamento intra-clipe e preserva os 9 estratos `beh1`–`beh9` nos três splits. |
| **ADR-0003** | Versionar 6 splits CSV em `data/splits/` + `splits_metadata.json` | Isola o teste no repositório e garante carregamento único determinístico via `data/splits.py`. |
| **ADR-0004** | Manter caixas `hidden` como `0: cow` e aplicar *clamping* nas bordas do CVB | Protege a revocação do detector YOLO; filtra `hidden`/`none` apenas na supervisão temporal. |
| **ADR-0005** | Layout YOLO achatado (`<clip_id>__<frame_stem>`) e `.zip` híbrido (`STORED`/`DEFLATED`) | Reduz `14,26 GiB` para `1,81 GB` (`~88,2%`) mantendo rastreabilidade de `clip_id` e velocidade no Colab. |
| **ADR-0006** | Adotar CORAL monotônico, confiança $P(y=\hat{y})$ unificada e MAE em degraus (`0..5`) | Garante probabilidades consistentes ($1 \ge p_0 \ge \dots \ge p_4 \ge 0$) e comparação justa com multiclasse. |
| **ADR-0007** | Checkpoints `.pt` autodescritivos em CPU (`pretrained=False`) + CSV de predições | Garante portabilidade offline entre Colab GPU e execução em CPU sem dependência de rede. |
| **ADR-0008** | MLflow em *file store* (`file://`) no Drive, segregação de `.pt` e callback Ultralytics | Impede gravação de binários pesados dentro de `mlruns/` e centraliza experimentos `modulo-a-cocho` e `modulo-b-curral`. |
| **ADR-0009** | Mapeamento canônico SDSU → ação alinhado ao FBSI em módulo Python puro | Centraliza regra oficial em `models/bunk_action.py` sem importar PyTorch, servindo avaliação e painel. |
| **ADR-0010** | Extrator visual `timm` (`resnet18`, `512-d`, `float16`) e contrato `.npy`/`.parquet` | Desacopla vídeo de modelagem temporal, reduzindo treino de horas para minutos (`209,25 MB` totais). |
| **ADR-0011** | Rastreamento intra-clipe com reset por `clip_id`, `frame_fallback` e passagem cega no `test` | Evita colisão de IDs entre clipes e impede inspeção de métricas/amostras sobre `test` durante extração. |
| **ADR-0012** | Janelamento por trajetória (`T=25`, `stride=10`, `min_valid=5`), 10 classes e `F1-macro` | Evita penalização artificial de classes ausentes (`running`), reportando `F1-macro` de classes presentes e totais. |
| **ADR-0013** | Contrato unificado `forward(x, valid_mask)`, checkpoint CPU e predições `.parquet` | Padroniza avaliação de `GRU`, `LSTM` e `Transformer` com estatísticas `train-only` embutidas no `.pt`. |
| **ADR-0014** | Agregação em grade `5 fps` sem dupla contagem (`grazing`) + motor de 3 regras puro | Impede inflação por sobreposição de janelas e isola regras de manejo em Python puro testável. |
| **ADR-0015** | Contrato *test-only* versionado (`schema_version="1.0"`) e banner obrigatório `RNF06` | Desacopla painel em CPU (`demo_test_metadata` vs. `frozen_test_predictions`) sem imports de PyTorch. |
| **ADR-0016** | Avaliadores somente-teste com trava `test_eval_manifest.json` e exceção `.gitignore` | Protege `RNF02` contra reexecuções acidentais e versiona só o bundle leve vencedor da validação. |
| **ADR-0017** | Empacotamento isolado e CPU-only para Hugging Face Spaces (`deploy/build_hf_space.py`) | Mantém `README.md` e `requirements.txt` do GitHub intactos e entrega bundle verificado (adaptado para `sdk: static` em 2026). |

---

## 5. Protocolo Experimental e Resultados Comparativos Finais

### 5.1 Ambiente, Rastreabilidade e Governança da Avaliação Final

A avaliação final única no conjunto de teste (`commit` `6300ab1`, `seed = 42`) foi executada em GPU **NVIDIA L4** (`22.563 MiB` VRAM) no Google Colab (`Python 3.13.18`, `PyTorch 2.14.1+cu130`, `Ultralytics 8.4.231`), utilizando exclusivamente os scripts segregados `train/evaluate_test_modulo_a.py` (executado em `2026-12-10T01:31:36.955601+00:00`) e `train/evaluate_test_modulo_b.py` (executado em `2026-12-10T01:33:22.878827+00:00`). Todas as execuções mantiveram:
- Travas de reexecução ativa via `test_eval_manifest.json` (`ADR-0016`);
- Registro no MLflow (`file:///content/drive/MyDrive/painel-confinamento/mlflow/mlruns`, `split="test"`);
- Auditoria pós-execução confirmando **`0` arquivos binários** (`.pt`, `.pth`, `.npy`, `.parquet`) dentro de `mlflow/mlruns/` (`ADR-0008`).

### 5.2 Módulo A — Leitura de Cocho SDSU (Validação vs. Teste Congelado)

Conforme planejado no escopo enxuto de 2 semanas (`RF07` / `US05`), a variante Vision Transformer (ViT) no cocho foi explicitamente cortada para trabalho futuro, restringindo a comparação controlada à arquitetura `ResNet50` sob duas formulações de saída (`multiclass` vs. `ordinal` CORAL). Na validação (`227` imagens), a abordagem `multiclass` obteve `val_f1_macro = 0.8879` (superando o portão `>= 0.85`), sendo congelada como vencedora antes de tocar o conjunto de teste (`227` imagens de `data/splits/fbsi_test.csv`).

#### Tabela 1 — Comparação Global e Impacto Operacional na Ação (Validação vs. Teste Congelado)

| Modelo (`resnet50`) | Split | Melhor Época | Acurácia | `F1-macro` | `MAE` Ordinal (`0..5`) | Acurácia de Ação | Erro Global de Ação | % Erros de Escore que Mudam Ação | Erros Direção Oposta (`aumentar ↔ reduzir`) | Erros Inofensivos | MLflow Run ID (`test`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`multiclass`** *(selecionado)* | `val` (`227`) | 21 | `90,75%` (`0.9075`) | `0.8879` | `0.1145` | `98,24%` | `1,76%` (`4/227`) | `19,05%` (`4/21`) | `1` | `17` | — |
| **`multiclass`** *(selecionado)* | **`test`** (`227`) | **21** | **`95,15%` (`0.9515`)** | **`0.9446`** | **`0.0925`** | **`96,92%`** | **`3,08%` (`7/227`)** | **`63,64%` (`7/11`)** | **`1`** | **`4`** | `c78b8917df1d4db08fed8257056d9761` |
| `ordinal` (CORAL) | `val` (`227`) | 26 | `77,97%` (`0.7797`) | `0.7494` | `0.2379` | `93,39%` | `6,61%` (`15/227`) | `30,00%` (`15/50`) | `0` | `35` | — |
| `ordinal` (CORAL) | **`test`** (`227`) | **26** | `79,74%` (`0.7974`) | `0.7648` | `0.2203` | `91,63%` | `8,37%` (`19/227`) | `41,30%` (`19/46`) | **`0`** | `27` | `bfd9efcbf17640ed87a5601373985d2d` |

- **SHA-256 dos Checkpoints Avaliados:**
  - `resnet50_multiclass_seed42_best.pt`: `e27910c8cb81f44ed2a877a6f4edf28b33dadcbae1d180c91beb75d0c3f73da0`
  - `resnet50_ordinal_seed42_best.pt`: `c2c2de68ff9badfb95089dbde2a38dc7d5ff965dbd6ffa8db9bd08689c6e6ade`

#### Tabela 2 — `F1` por Classe SDSU no Teste Congelado (`227` amostras)

| Escore SDSU | Ação Canônica (`ADR-0009`) | Suporte (`test`) | `F1` — `multiclass` | `F1` — `ordinal` (CORAL) | Diferença (`multiclass - ordinal`) |
| ---: | --- | ---: | ---: | ---: | ---: |
| `0.0` | `aumentar` | 13 | **`1.0000`** | `0.7879` | `+0.2121` |
| `0.5` | `aumentar` | 40 | **`0.9877`** | `0.8052` | `+0.1825` |
| `1.0` | `manter` | 40 | **`0.9231`** | `0.7164` | `+0.2067` |
| `2.0` | `reduzir` | 18 | **`0.8333`** | `0.6512` | `+0.1821` |
| `3.0` | `reduzir` | 40 | **`0.9630`** | `0.7179` | `+0.2451` |
| `4.0` | `reduzir` | 76 | **`0.9605`** | `0.9103` | `+0.0502` |
| **Macro média** | — | **227** | **`0.9446`** | **`0.7648`** | **`+0.1798`** |

#### Matrizes de Confusão no Teste (`6 × 6` Escores e `3 × 3` Ações)

**`multiclass` — Escores `6 × 6` (Linhas = Real, Colunas = Previsto):**

| Real \ Previsto | `0.0` | `0.5` | `1.0` | `2.0` | `3.0` | `4.0` | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.0` | **13** | 0 | 0 | 0 | 0 | 0 | 13 |
| `0.5` | 0 | **40** | 0 | 0 | 0 | 0 | 40 |
| `1.0` | 0 | 0 | **36** | 1 | 0 | 3 | 40 |
| `2.0` | 0 | 0 | 2 | **15** | 1 | 0 | 18 |
| `3.0` | 0 | 0 | 0 | 1 | **39** | 0 | 40 |
| `4.0` | 0 | 1 | 0 | 1 | 1 | **73** | 76 |

**`ordinal` (CORAL) — Escores `6 × 6` (Linhas = Real, Colunas = Previsto):**

| Real \ Previsto | `0.0` | `0.5` | `1.0` | `2.0` | `3.0` | `4.0` | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.0` | **13** | 0 | 0 | 0 | 0 | 0 | 13 |
| `0.5` | 7 | **31** | 2 | 0 | 0 | 0 | 40 |
| `1.0` | 0 | 6 | **24** | 7 | 3 | 0 | 40 |
| `2.0` | 0 | 0 | 1 | **14** | 3 | 0 | 18 |
| `3.0` | 0 | 0 | 0 | 3 | **28** | 9 | 40 |
| `4.0` | 0 | 0 | 0 | 1 | 4 | **71** | 76 |

**Matrizes `3 × 3` de Ação Operacional (`aumentar`, `manter`, `reduzir`):**

| Real \ Previsto (`multiclass`) | `aumentar` | `manter` | `reduzir` | Real \ Previsto (`ordinal`) | `aumentar` | `manter` | `reduzir` |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `aumentar` | **53** | 0 | 0 | `aumentar` | **51** | 2 | 0 |
| `manter` | 0 | **36** | 4 | `manter` | 6 | **24** | 10 |
| `reduzir` | 1 | 2 | **131** | `reduzir` | 0 | 1 | **133** |

### 5.3 Módulo B — Detecção `YOLO11n`, Rastreamento e Classificação Temporal

#### Tabela 3 — Detector `YOLO11n` Congelado (`yolo_cvb_yolo11n_seed42_best.pt`)

- **Checkpoint SHA-256:** `f201850ad55699198c7a753fb0a56fe7d6d16c4f0dac5c5d5c542dff851a969f`
- **MLflow Run ID (`test`):** `4bf386fb0332491a9e09f655acf86846`

| Split | Quadros | Quadros Vazios (Background) | Quadros Corrompidos | Caixas GT (`cow`) | `mAP50` | `mAP50-95` | Precisão | Revocação |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `val` (`75` clipes) | `5.621` | `730` | `0` | `26.575` | `0.8659` | `0.6067` | `0.8440` | `0.8843` |
| **`test` (`76` clipes)** | **`5.700`** | **`700`** | **`0`** | **`30.138`** | **`0.8459`** (`0.845893`) | **`0.5806`** (`0.580588`) | **`0.8553`** | **`0.8556`** |

Na validação, o acoplamento do detector ao rastreador `ByteTrack` atingiu `track_purity = 0.9598`, `fragmentation = 1.0667`, mediana de comprimento de trajetória de `75,0` quadros (cobertura total de `15 s` a `5 fps`) e `id_switches = 49` em `28.989` detecções (`0,17%`), dispensando o modo de contingência `frame_fallback` (`ADR-0011`). No teste (`5.700` quadros em `76` clipes), a passagem cega extraiu `30.963` embeddings `ResNet18` (`float16`), resultando em **`2.005` janelas válidas** distribuídas em **`67` clipes** com trajetórias `ByteTrack` satisfazendo `min_valid_frames = 5`.

#### Tabela 4 — Classificadores Temporais (Validação vs. Teste Congelado, `2.005` janelas)

| Arquitetura | Parâmetros | Melhor Época | `val` `F1-macro` (9 presentes) | `val` Acurácia | Selecionado em `val` | `test` `F1-macro` (9 presentes) | `test` `F1-macro` (10 classes) | `test` Acurácia | `test` `F1-weighted` | Checkpoint SHA-256 | MLflow Run ID (`test`) |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | --- | --- |
| `gru` | `730.122` | 7 | `0.6050` | `83,47%` | Não | `0.6176` | `0.5558` | `84,49%` (`0.8449`) | `0.8403` | `978747fc690cdb6b88e3b30fe58df642ca26f0e288cf0b099b2d703b50fedaf2` | `94f1a39975d64c5680bd4eb1f23776ba` |
| **`lstm`** | **`927.754`** | **21** | **`0.6155`** | **`84,00%`** | **Sim** | **`0.6555`** | **`0.5900`** | **`86,58%` (`0.8658`)** | **`0.8603`** | `d67943c3932fa49416ba074b26961954d094a49e63ae71e4197256947a2623d9` | `416651c9acd74e4ca1721dea71e6fa37` |
| `transformer` | `1.191.434` | 7 | `0.6140` | `83,79%` | Não | `0.6055` | `0.5450` | `85,14%` (`0.8514`) | `0.8391` | `051219cb9dcdcbb4b497f9084bfd743923744cc249117bd0461a99418ee2b9dd` | `b77669bb85e34ea49e1ced33a393d918` |

#### Tabela 5 — `F1` e Suporte por Comportamento no Teste Congelado (`2.005` janelas)

| Comportamento | Suporte (`test`) | `F1` — `gru` | `F1` — `lstm` *(selecionado)* | `F1` — `transformer` |
| --- | ---: | ---: | ---: | ---: |
| `drinking` | 56 | `0.7664` | **`0.8257`** | `0.7664` |
| `grazing` | 979 | `0.9397` | **`0.9551`** | `0.9408` |
| `grooming` | 60 | `0.2667` | **`0.4270`** | `0.1944` |
| `other` | 40 | `0.1176` | `0.1000` | **`0.1333`** |
| `resting-lying` | 493 | `0.9036` | **`0.9179`** | `0.9050` |
| `resting-standing` | 167 | `0.7248` | **`0.7379`** | `0.7198` |
| `ruminating-lying` | 134 | `0.6853` | `0.6827` | **`0.7104`** |
| `ruminating-standing` | 33 | `0.6667` | **`0.7143`** | `0.6585` |
| `running` *(suporte zero)* | 0 | `0.0000` | `0.0000` | `0.0000` |
| `walking` | 43 | `0.4874` | **`0.5393`** | `0.4211` |

#### Tabela 6 — Matriz de Confusão `10 × 10` no Teste do Modelo Selecionado (`lstm`, `test_predictions_module_b.parquet`)

| Real \ Previsto | `drink` | `graz` | `groom` | `other` | `rest-L` | `rest-S` | `rum-L` | `rum-S` | `run` | `walk` | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `drinking` | **45** | 2 | 0 | 7 | 0 | 2 | 0 | 0 | 0 | 0 | 56 |
| `grazing` | 1 | **926** | 5 | 4 | 1 | 26 | 0 | 1 | 0 | 15 | 979 |
| `grooming` | 0 | 15 | **19** | 0 | 0 | 25 | 0 | 0 | 0 | 1 | 60 |
| `other` | 7 | 5 | 0 | **3** | 2 | 16 | 1 | 2 | 0 | 4 | 40 |
| `resting-lying` | 0 | 0 | 0 | 0 | **464** | 6 | 23 | 0 | 0 | 0 | 493 |
| `resting-standing` | 0 | 1 | 4 | 6 | 0 | **145** | 0 | 9 | 0 | 2 | 167 |
| `ruminating-lying` | 0 | 0 | 0 | 0 | 49 | 0 | **85** | 0 | 0 | 0 | 134 |
| `ruminating-standing` | 0 | 0 | 0 | 0 | 0 | 2 | 6 | **25** | 0 | 0 | 33 |
| `running` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** | 0 | 0 |
| `walking` | 0 | 11 | 1 | 0 | 2 | 4 | 0 | 0 | 1 | **24** | 43 |

*(Legenda abreviada das colunas: `drink` = `drinking`, `graz` = `grazing`, `groom` = `grooming`, `rest-L` = `resting-lying`, `rest-S` = `resting-standing`, `rum-L` = `ruminating-lying`, `rum-S` = `ruminating-standing`, `run` = `running`, `walk` = `walking`. Matriz construída diretamente sobre as `2.005` predições congeladas do modelo `lstm` em `outputs/panel_test_bundle/test_predictions_module_b.parquet`.)*

---

## 6. Análise Crítica de Erros

### 6.1 Módulo A — Erros por Classe SDSU e Impacto Operacional (`multiclass` vs. `ordinal`)

1. **Comportamento por classe e gargalo no escore `2.0`:** No modelo vencedor (`multiclass`), os extremos de cocho limpo (`0.0` com `F1 = 1.0000`, `0.5` com `0.9877`) e sobra acentuada (`3.0` com `0.9630`, `4.0` com `0.9605`) atingiram separabilidade quase perfeita no teste. O menor desempenho ocorreu no escore intermediário **`2.0`** (`F1 = 0.8333` no `multiclass` e `0.6512` no `ordinal`), classe minoritária (`18` amostras no teste, `7,81%` do dataset total) situada exatamente na fronteira decisória entre `manter` (`1.0`) e `reduzir` (`2.0..4.0`).
2. **Análise dos `11` erros do `multiclass` no teste (`227` amostras):** apenas `4,85%` das amostras (`11/227`) tiveram escore previsto divergente do real. Destes `11` erros, **`4` (`36,36%`) foram operacionais inofensivos** entre classes que mapeiam para a mesma ação `reduzir` (`score-2_110`: `2.0 → 3.0`; `score-3_102`: `3.0 → 2.0`; `score-4_0`: `4.0 → 2.0`; `score-4_303`: `4.0 → 3.0`), enquanto **`7` (`63,64%` dos erros; `3,08%` do total)** alteraram a recomendação prática: `4` casos de `manter → reduzir` (`1.0 → 2.0` e três `1.0 → 4.0`), `2` de `reduzir → manter` (`2.0 → 1.0`) e **1 único erro crítico em direção oposta (`reduzir → aumentar`)** na amostra `score-4_505` (Fazenda `5`, real `4.0` → previsto `0.5`, confiança baixa `0.3770`).
3. **Comparação crítica com o CORAL (`ordinal`):** Na validação, o `multiclass` teve maior amortecimento (`80,95%` dos erros inofensivos), ao passo que no teste a redução absoluta de erros (`21 → 11`) concentrou-se na faixa intermediária/limítrofe, elevando a fração condicional de erro de ação entre os erros (`19,05% → 63,64%`), porém mantendo o erro global de ação em **`3,08%`** (quase `3×` menor que os **`8,37%`** do `ordinal`). O `ordinal` (CORAL) confirmou sua propriedade teórica de monotonicidade ao registrar **`0` erros em direção oposta (`aumentar ↔ reduzir`)** tanto na validação quanto no teste; entretanto, a projeção escalar única $z = w^\top h$ somada aos pesos balanceados comprimiu fronteiras adjacentes (`9` amostras de `3.0` previstas como `4.0`, `7` de `0.5` como `0.0` e `10` de `1.0` como `2.0/3.0`), produzindo `46` erros de escore (`27` inofensivos e `19` erros de ação). Em ambiente real, o baixo valor de confiança (`0.3770`) no único erro oposto do `multiclass` sugere que um limiar simples de revisão humana para previsões de baixa confiança mitigaria o risco extremo sem abrir mão da acurácia superior (`95,15%` vs. `79,74%`).

### 6.2 Módulo A — Análise Desagregada por Fazenda (`ADR-0001`)

| Fazenda (`farm`) | Amostras (`test`) | Acurácia Escore (`multiclass`) | Acurácia Ação (`multiclass`) | Acurácia Escore (`ordinal`) | Acurácia Ação (`ordinal`) | Observação Crítica |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `0` | 1 | `100,00%` (`1.0000`) | `100,00%` | `0,00%` (`0.0000`) | `100,00%` | Suporte mínimo (`n=1`) |
| `1` | 10 | `100,00%` (`1.0000`) | `100,00%` | `80,00%` (`0.8000`) | `100,00%` | Todos os `2` erros do `ordinal` inofensivos |
| `2` | 4 | `50,00%` (`0.5000`) | `75,00%` | `75,00%` (`0.7500`) | `100,00%` | Suporte reduzido; `multiclass`: `score-2_0` (`2→1`) e `score-4_0` (`4→2`) |
| `3` | 50 | `96,00%` (`0.9600`) | `100,00%` | `88,00%` (`0.8800`) | `100,00%` | Todos os erros (`2` e `6`) foram inofensivos na ação |
| `4` | 3 | `100,00%` (`1.0000`) | `100,00%` | `33,33%` (`0.3333`) | `33,33%` | Forte degradação do `ordinal` em `1.0` (`n=3`) |
| `5` | 85 | `96,47%` (`0.9647`) | `96,47%` | `90,59%` (`0.9059`) | `96,47%` | Concentra o único erro oposto do `multiclass` (`score-4_505`); `ordinal`: `0` opostos |
| `6` | 44 | `90,91%` (`0.9091`) | `93,18%` | `52,27%` (`0.5227`) | `68,18%` | Principal fonte de erros de ação (`3` casos `1.0 → 2/4` no `multiclass`; `14` erros ação no `ordinal`) |
| `7` | 30 | `100,00%` (`1.0000`) | `100,00%` | `83,33%` (`0.8333`) | `100,00%` | Desempenho perfeito do `multiclass` (`30/30`) |
| **Total (`test`)** | **227** | **`95,15%`** | **`96,92%`** | **`79,74%`** | **`91,63%`** | Fazenda `8` (`n=7` no dataset) não ocorreu no split `test` |

No `multiclass`, **5 das 8 fazendas presentes no teste** (`0`, `1`, `3`, `4`, `7`) atingiram **`100,00%` de acurácia de ação**, replicando o padrão da validação em que a Fazenda `6` concentrou a maior taxa de erro operacional em ambas as arquiteturas (possivelmente por variações de geometria de cocho e iluminação características da unidade). Contudo, devido à não separação por fazenda entre os splits (`ADR-0001`), a generalização em fazendas completamente inéditas permanece uma hipótese em aberto.

### 6.3 Módulo B — Análise de Erros por Comportamento e Comparação Arquitetural

1. **Classes operacionais principais robustas (`grazing`, `resting-lying`, `drinking`):** No modelo selecionado (`lstm`), `grazing` (principal sinal de atividade alimentar do painel, `979` janelas) alcançou **`F1 = 0.9551`** (`94,59%` de revocação), `resting-lying` (`493` janelas) atingiu **`0.9179`** e `drinking` (`56` janelas) obteve **`0.8257`**, indicando alta confiabilidade para os indicadores agregados no painel.
2. **Confusão dominante em posturas estáticas (`ruminating-*` ↔ `resting-*`):** O par `ruminating-lying` ↔ `resting-lying` somou **`72` erros** no `lstm` (`49` de `ruminating-lying → resting-lying` e `23` no sentido inverso), respondendo sozinho por **`26,8%`** dos `269` erros totais em `2.005` janelas; analogamente, `resting-standing` ↔ `ruminating-standing` respondeu por `15` erros (`9 + 6`). A causa raiz é física e representacional: um bovino em repouso ou ruminando na mesma postura exibe geometria de caixa idêntica e velocidade translacional próxima de zero (`dcx ≈ 0, dcy ≈ 0`), diferenciando-se apenas por movimentos sutis da mandíbula atenuados pela subamostragem a `5 fps` e pelo redimensionamento dos recortes para `224×224` sobre um extrator `ResNet18` congelado.
3. **Classes raras e heterogêneas (`grooming`, `other`, `walking`, `running`):**
   - `grooming` (`60` janelas, `F1 = 0.4270`) foi frequentemente confundido com `resting-standing` (`25` casos) e `grazing` (`15` casos);
   - `other` (`40` janelas, `F1 = 0.1000`) agrupa comportamentos residuais heterogêneos sem assinatura cinemática única;
   - `walking` (`43` janelas, `F1 = 0.5393`) apresentou `11` confusões com `grazing` (deslocamento lento com cabeça baixa enquanto o animal pasta) e `1` falso positivo previsto como `running` (embora `running` tivesse suporte `0` no teste).
4. **Superioridade do `LSTM` sobre `GRU` e `Transformer`:** Na validação, `LSTM` (`0.6155`) e `Transformer` (`0.6140`) ficaram tecnicamente empatados (`+0.0015`). No conjunto de teste congelado, o `LSTM` confirmou melhor capacidade de generalização (**`0.6555`** contra **`0.6055`** do `Transformer` e **`0.6176`** do `GRU`), vencendo em **7 das 9 classes presentes** (com ganhos notáveis em `grooming` `+0.2326`, `walking` `+0.1182`, `drinking` `+0.0593` e `ruminating-standing` `+0.0558` frente ao `Transformer`), enquanto o `Transformer` liderou apenas em `ruminating-lying` (`0.7104`) e `other` (`0.1333`). Em regime de dados moderados (`9.787` janelas de treino) e janelas curtas (`25` passos temporais), o viés indutivo recorrente com controle de memória por portões (`LSTM`) mostrou-se menos suscetível a sobreajuste rápido do que a autoatenção sem pré-treino temporal (note-se que `Transformer` e `GRU` pararam na época `7`, enquanto `LSTM` continuou evoluindo até a época `21`).

---

## 7. Integração no Painel Diário Simulado e Publicação Online

### 7.1 Pacote Congelado de Teste e Dia Simulado (`outputs/panel_test_bundle/`)

Os vencedores selecionados pela validação (`multiclass` no Módulo A e `lstm` no Módulo B) foram exportados para `outputs/panel_test_bundle/` (`commit ce36851`, exceção cirúrgica no `.gitignore` definida na `ADR-0016`):
- `test_predictions_module_a.csv`: `38.651` bytes, `227` amostras, SHA-256 `d2dfb56d1befce52d46c2cc440cb4de46707e25caa742cd82768a3038ac5b452`;
- `test_predictions_module_b.parquet`: `135.429` bytes, `67` clipes / `2.005` janelas, SHA-256 `9cd2775b97f401ea3da65543c9d646089229f3d947bf8c82e373a7dca13230d2`;
- `bundle_manifest.json`: `1.492` bytes (`schema_version = "1.0"`).

Ao carregar esse pacote em CPU (`data_origin = "frozen_test_predictions"`, `seed = 42`), o painel consolida 4 lotes simulados (`3` tratos diários + `8` clipes horários por lote, `07:00`–`14:00`):

| Lote | Perfil Simulado | Escore Médio SDSU | Ação Predominante | Atividade Alimentar (`grazing`, min/h) | Água (`drinking`, min/h) | Ruminação (`ruminating`, min/h) | Alertas Disparados (Severidade) |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `Lote 01` | Equilíbrio esperado | `1.00` | `manter` | `23.9` | `1.4` | `2.2` | `0` (`Nenhum`) |
| `Lote 02` | Sobra alta e baixa atividade | `2.33` | `reduzir` | `3.8` | `0.0` | `20.4` | `1` — `HIGH_LEFTOVER_LOW_FEEDING` (`ALTA`) |
| `Lote 03` | Cocho limpo e alta atividade | `0.33` | `aumentar` | `42.1` | `1.3` | `4.0` | `1` — `CLEAN_BUNK_HIGH_FEEDING` (`MÉDIA`) |
| `Lote 04` | Sobra crítica recorrente | `3.33` | `reduzir` | `17.3` | `2.0` | `6.4` | `1` — `CRITICAL_RECURRENT_LEFTOVER` (`MÉDIA`) |

### 7.2 Publicação Online no Hugging Face Spaces e Adaptação para `sdk: static` (`ADR-0017`)

Durante a publicação pública na Issue #11, a API do Hugging Face Spaces retornou **`402 Payment Required`** ao tentar provisionar um Space `sdk: gradio` em `cpu-basic` gratuito (política vigente em 2026: *"Static Spaces are free for everyone, but hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription"*). Para cumprir integralmente o requisito de hospedagem pública gratuita (`RNF05`) sem sacrificar o código Python:

1. **Preservação integral do runtime Gradio em CPU:** `app/dashboard.py`, `app/app.py` e o empacotador `python -m deploy.build_hf_space --sdk gradio --output-dir dist/hf_space --verify` (`sdk_version = "6.33.0"`, sem `torch`/`timm`/`ultralytics`/`mlflow`) permanecem 100% operacionais e cobertos por testes para execução local em CPU ou em assinatura Hugging Face PRO.
2. **Adaptação para `sdk: static` (`commit 19a3d95`):** estendeu-se `deploy/build_hf_space.py` com o modo `--sdk static`, que consome exatamente o mesmo objeto retornado por `load_simulated_day(splits_dir="data/splits", bundle_dir="outputs/panel_test_bundle")` (`data_origin = "frozen_test_predictions"`, `schema_version = "1.0"`, `seed = 42`) e o serializa em um painel HTML/JS interativo zero-dependências (`index.html` + `simulated_day.json`), preservando o aviso permanente `RNF06` e as licenças `RNF07`.

- **Evidências de Produção Verificada:**
  - **Space Page URL:** [`https://huggingface.co/spaces/deverik/painel-diario-confinamento`](https://huggingface.co/spaces/deverik/painel-diario-confinamento) (`HTTP 200`, `sdk: static`, `app_file: index.html`, `runtime: RUNNING`)
  - **Direct Static Host URL:** [`https://deverik-painel-diario-confinamento.static.hf.space`](https://deverik-painel-diario-confinamento.static.hf.space) (`HTTP 200`, `56,149 bytes`, `RNF06=True`, `frozen_test_predictions=True`, `Lote 01–04` verificados)
  - **Commit Publicado no Space:** [`f9600901b300ac908204a8a19e7d7dc16c133f3a`](https://huggingface.co/spaces/deverik/painel-diario-confinamento/commit/f9600901b300ac908204a8a19e7d7dc16c133f3a)
- **Qualidade e Verificação Local em CPU (CI):** `ruff check .` (`All checks passed!`), `ruff format --check .` (`78 files already formatted`), `pytest` (`681 passed`, `0` falhas) e `git ls-files dados/` vazio.

---

## 8. Limitações Metodológicas Explícitas (`RNF06`) e Trabalhos Futuros

Em estrito alinhamento ao requisito de transparência científica (`RNF06`) e aos critérios de aceite do projeto (*Definition of Done*), declaram-se as seguintes limitações metodológicas e itens de trabalho futuro:

1. **Diferença de domínio entre os módulos:** o Módulo A utiliza fotos de cochos em **confinamentos brasileiros de corte** (FBSI — UFMG/UFJF), enquanto o Módulo B utiliza vídeos de **bovinos Angus em pastejo na Austrália** (CVB — CSIRO). A integração no painel simula a combinação operacional dos dois sinais, mas um sistema de produção em curral brasileiro exigirá coleta e *fine-tuning* do detector/classificador temporal no próprio ambiente de confinamento (raças zebuínas/cruzamentos, maior densidade de animais e cocho linear).
2. **Split do FBSI sem agrupamento por fazenda (`ADR-0001`) e sessões compartilhadas no CVB (`ADR-0002`):** imagens de uma mesma fazenda aparecem em `train`, `val` e `test` do FBSI em virtude do severo desbalanceamento das 9 fazendas e ausência de timestamps; logo, os `95,15%` do Módulo A refletem generalização dentro das fazendas observadas e não garantem desempenho equivalente em propriedades inéditas. No CVB, embora haja vazamento zero intra-clipe, clipes oriundos de uma mesma sessão de gravação GoPro podem ocorrer em splits distintos.
3. **Classe rara `running` com suporte zero em `val` e `test` (`ADR-0012`):** todos os `3` clipes do comportamento `running` ficaram alocados no split `train`, impossibilitando avaliar recall/F1 real dessa classe na validação e no teste (`F1 = 0.0000`, com `1` falso positivo originado de `walking` no `lstm`).
4. **Extrapolação linear `15 s → min/h` (`ADR-0014`):** a conversão `fração(grazing) × 60.0` assume estacionariedade horária a partir de clipes curtos (~15 s) como convenção didática de simulação, devendo ser substituída por agregação contínua sobre janelas de 60 minutos reais em implantação de campo.
5. **Funcionalidades cortadas no escopo de 2 semanas (Trabalhos Futuros):**
   - **`RF07`:** treinar e comparar uma arquitetura *Vision Transformer* (`ViT`) no Módulo A contra a `ResNet50`;
   - **`RF11`:** habilitar upload interativo de novas fotos de cocho no painel (executando inferência da `ResNet50` em CPU);
   - **`RF12`:** exibir reprodução de vídeo com caixas, IDs de rastreamento `ByteTrack` e rótulos comportamentais sobrepostos;
   - **`RF13`:** incorporar mapas de atenção (`Grad-CAM`) para interpretabilidade visual das leituras de cocho (especialmente nas classes limítrofes `1.0`/`2.0` e no erro oposto `4.0 → 0.5`);
   - **`RF14`:** validar externamente o Módulo A em `30` a `50` fotografias reais coletadas em campo (fazenda-escola ou confinamento comercial) e conduzir ablações sistemáticas de taxa de quadros (`fps`) e comprimento de janela temporal (`T`) no Módulo B.

---

## 9. Referências e Licenças (`RNF07`)

### Licenciamento de Software e Dados

- **Código-fonte do projeto (`painel-confinamento`):** Licença **MIT** ([LICENSE](../LICENSE)).
- **Dataset FBSI (Módulo A):** Licença **CC BY 4.0** — atribuição exigida aos autores e à fonte original no Mendeley Data.
- **Dataset CVB (Módulo B):** Licença **CC BY-NC-SA 4.0** — uso estritamente não comercial, atribuição obrigatória e compartilhamento sob a mesma licença (*ShareAlike*).

### Referências Bibliográficas e Técnicas

1. **FBSI Dataset (Mendeley Data):** *Feed Bunk Score Images — FBSI* (UFMG / UFJF). Disponível em: [https://data.mendeley.com/datasets/p9cr67s6jp](https://data.mendeley.com/datasets/p9cr67s6jp).
2. **Data in Brief (2023):** *Dataset of feed bunk score images of cattle feedlot*. Disponível em: [https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9989516/](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9989516/).
3. **Rezende da Silva et al. (2025):** *Feed bunk score images classification using deep transfer learning*. *Signal, Image and Video Processing*. DOI: [https://doi.org/10.1007/s11760-025-04670-y](https://doi.org/10.1007/s11760-025-04670-y).
4. **CVB Dataset (CSIRO):** *CVB: A Video Dataset of Cattle Visual Behaviors*. Disponível em: [https://researchdata.edu.au/cvb-a-video-visual-behaviors/2593248](https://researchdata.edu.au/cvb-a-video-visual-behaviors/2593248).
5. **CVB Paper (arXiv, 2023):** *CVB: A Video Dataset of Cattle Visual Behaviors*. Disponível em: [https://arxiv.org/abs/2305.16555](https://arxiv.org/abs/2305.16555).
6. **Dorea & Cheong (2019):** *A computer vision system for feed bunk management in beef cattle feedlot*. Disponível em: [https://pmc.ncbi.nlm.nih.gov/articles/PMC6898560](https://pmc.ncbi.nlm.nih.gov/articles/PMC6898560).
7. **Pi et al. (2023):** *Using Computer Vision's Pixel Segmentation to Detect Beef Cattle Feeding Behavior*. Disponível em: [https://www.preprints.org/manuscript/202307.0705](https://www.preprints.org/manuscript/202307.0705).
8. **Ecossistema de Bibliotecas Utilizadas:** PyTorch (`2.14.1+cu130` em ambiente de treino/avaliação), `timm` (`1.0.31`), `ultralytics` (`8.4.231`), MLflow (`3.18.0`), Gradio (`6.33.0`), `scikit-learn`, `pandas`, `pyarrow`, `numpy` e `ruff`.
