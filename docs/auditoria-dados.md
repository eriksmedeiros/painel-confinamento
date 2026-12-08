# Auditoria dos Datasets Locais (FBSI e CVB)

Relatório determinístico gerado em modo somente leitura a partir de estatísticas agregadas e inspeção de schema, sem expor imagens brutas ou caminhos locais.

## Resumo Executivo — Questões em Aberto (PRD / Issue #3)

| Questão em Aberto (PRD / Issue #3) | Evidência Auditada | Implicação / Referência |
| --- | --- | --- |
| Metadados de fazenda e data no FBSI | `farm` presente (9 fazendas: `0`, `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`); data/timestamp ausente. | Split 70/15/15 estratificado por escore SDSU sem agrupamento por fazenda (`ADR-0001`). |
| Licença do FBSI (`RNF07`) | CC BY 4.0 | Registrar termos e atribuição exigidos pela fonte Mendeley (`RNF07`). |
| IDs persistentes por animal no CVB | `attributes.track_id` presente em 100.00% das caixas; `attributes.id` conhecido em 87.40%, `"unknown"` em 12.60% e ausente em 0.00%. | Rastreamento intra-clipe garantido via `track_id`; reidentificação global limitada. |
| Formato das caixas no CVB | COCO em `pixels [x, y, w, h]` (valor máximo observado: 1904). | Converter para YOLO normalizado `[cx, cy, w, h]` no pré-processamento. |
| Comportamentos e estrutura de clipes do CVB | 502 clipes (411–450 quadros/clipe), 12 comportamentos anotados, 9 códigos `beh_code` e 230 prefixos `recording_prefix`. | Split 70/15/15 estrito por `clip_id` estratificado por `beh_code` (`ADR-0002`). |
| Licença do CVB (`RNF07`) | CC BY-NC-SA 4.0 | Uso estritamente não comercial, atribuição obrigatória e ShareAlike (`RNF07`). |

## 1. Dataset FBSI (Módulo A — Leitura de Cocho)

### Resumo Geral e Integridade

| Métrica | Valor |
| --- | --- |
| Total de linhas (`annotations.csv`) | 1511 |
| `name_id` únicos | 1511 |
| Total de imagens (`dataset/`) | 1511 |
| Total de XMLs (`xml/`) | 1511 |
| Correspondência 1:1 (CSV ↔ imagens) | Sim |
| Correspondência 1:1 (CSV ↔ XMLs) | Sim |
| Pastas de escore em `dataset/` | `Score 0`, `Score 1`, `Score 1-2`, `Score 2`, `Score 3`, `Score 4` |
| Colunas do CSV | `name_id`, `farm`, `diet_composition`, `feed_bunk_background`, `feed_bunk_format`, `adjustment`, `score` |
| Tags extras nos XMLs | `original_name` |
| Metadado `farm` / metadado de data | farm=Sim, data=Não |
| Status de integridade | Íntegro (OK) |

### Distribuição dos Escores SDSU

| Escore SDSU | Contagem | Percentual |
| --- | --- | --- |
| `0.0` | 85 | 5.63% |
| `0.5` | 266 | 17.60% |
| `1.0` | 265 | 17.54% |
| `2.0` | 118 | 7.81% |
| `3.0` | 270 | 17.87% |
| `4.0` | 507 | 33.55% |

### Distribuição por Fazenda e Tabela Cruzada (`farm x score`)

| Fazenda (`farm`) | Total | % | `0.0` | `0.5` | `1.0` | `2.0` | `3.0` | `4.0` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0` | 17 | 1.13% | 0 | 2 | 4 | 0 | 3 | 8 |
| `1` | 75 | 4.96% | 1 | 0 | 0 | 17 | 11 | 46 |
| `2` | 34 | 2.25% | 2 | 16 | 10 | 2 | 2 | 2 |
| `3` | 296 | 19.59% | 2 | 92 | 49 | 55 | 34 | 64 |
| `4` | 9 | 0.60% | 0 | 0 | 9 | 0 | 0 | 0 |
| `5` | 572 | 37.86% | 33 | 53 | 16 | 24 | 86 | 360 |
| `6` | 309 | 20.45% | 4 | 100 | 97 | 20 | 61 | 27 |
| `7` | 192 | 12.71% | 41 | 2 | 79 | 0 | 70 | 0 |
| `8` | 7 | 0.46% | 2 | 1 | 1 | 0 | 3 | 0 |

### Tabela Cruzada (`score x adjustment`) e Divergência com US04 (`RF02`)

| Escore SDSU | `decrease` | `increase` | `maintenance` | Total |
| --- | --- | --- | --- | --- |
| `0.0` | 0 | 85 | 0 | 85 |
| `0.5` | 0 | 266 | 0 | 266 |
| `1.0` | 0 | 0 | 265 | 265 |
| `2.0` | 118 | 0 | 0 | 118 |
| `3.0` | 270 | 0 | 0 | 270 |
| `4.0` | 507 | 0 | 0 | 507 |

> **Nota — Divergência com US04 (`RF02`) [Resolvida]:** No `annotations.csv` original do FBSI observa-se `0.0` e `0.5` -> `increase`, `1.0` -> `maintenance` e `2.0..4.0` -> `decrease`, enquanto o planejamento inicial da US04 (`RF02`) previa `0.0` -> `aumentar`, `0.5` -> `manter` e `1.0..4.0` -> `reduzir`. **Decisão adotada:** seguir o mapeamento oficial do FBSI (`0`, `0.5` → `aumentar`; `1` → `manter`; `2`, `3`, `4` → `reduzir`), já atualizado em [docs/requisitos/user-stories.md](requisitos/user-stories.md).

> **Nota — Limitação Metodológica (`ADR-0001` / `RNF06`):** Devido à ausência de metadado temporal e ao forte desbalanceamento entre fazendas, os splits 70/15/15 são estratificados por escore SDSU sem agrupamento por `farm`. Imagens de uma mesma fazenda podem ocorrer em `train`, `val` e `test`, exigindo análise de erro por fazenda no E02 e declaração explícita no painel e no relatório acadêmico.

## 2. Dataset CVB (Módulo B — Comportamento Bovino)

### Resumo Geral e Integridade

| Métrica | Valor |
| --- | --- |
| Clipes em `annotations/` | 502 |
| Clipes em `raw_frames/` | 502 |
| Clipes com JSON válido | 502 |
| Correspondência `annotations/` ↔ `raw_frames/` | Sim |
| Total de quadros anotados (JSON) | 225829 |
| Total de arquivos em `raw_frames/` | 225829 |
| Quadros por clipe (mín–máx) | 411–450 (411 quadros: 1 clipes, 434 quadros: 1 clipes, 443 quadros: 2 clipes, 449 quadros: 2 clipes, 450 quadros: 496 clipes) |
| Resoluções observadas | `1920x1080`: 225829 |
| Diretório `cvb_in_ava_format/` | Presente (`ava_train_set.csv`, `ava_train_set.pkl`, `ava_val_set.csv`, `ava_val_set.pkl`, `behaviour_list.pbtx`, `train_set_tasklist.csv`, `val_set_tasklist.csv`) |
| Status de integridade | Íntegro (OK) |

### Schema COCO

| Propriedade | Detalhe |
| --- | --- |
| Chaves de topo | `annotations`, `categories`, `images`, `info`, `licenses` |
| Categorias | `cow` |
| Formato das caixas (`bbox`) | `pixels [x, y, w, h]` |
| Normalização detectada (`<= 1.0`) | Não (máximo=1904) |
| Atributos das anotações (`attributes`) | `behavior`, `id`, `keyframe`, `occluded`, `rotation`, `track_id` |

### Cobertura de Identificadores (`total_annotations=1163408`)

| Identificador | Anotações | Percentual |
| --- | --- | --- |
| `attributes.track_id` presente | 1163408 | 100.00% |
| `attributes.track_id` ausente | 0 | 0.00% |
| `attributes.id` conhecido | 1016808 | 87.40% |
| `attributes.id` = `"unknown"` | 146600 | 12.60% |
| `attributes.id` ausente | 0 | 0.00% |

### Distribuição de Comportamentos

| Comportamento | Anotações | % Anotações | Clipes com Ocorrência | Clipes como Dominante |
| --- | --- | --- | --- | --- |
| `drinking` | 33379 | 2.87% | 78 | 2 |
| `grazing` | 496394 | 42.67% | 382 | 224 |
| `grooming` | 16690 | 1.43% | 70 | 2 |
| `hidden` | 107915 | 9.28% | 189 | 24 |
| `none` | 5056 | 0.43% | 123 | 5 |
| `other` | 26637 | 2.29% | 99 | 1 |
| `resting-lying` | 208586 | 17.93% | 155 | 78 |
| `resting-standing` | 137987 | 11.86% | 197 | 70 |
| `ruminating-lying` | 75864 | 6.52% | 108 | 14 |
| `ruminating-standing` | 29239 | 2.51% | 61 | 16 |
| `running` | 1732 | 0.15% | 3 | 3 |
| `walking` | 23929 | 2.06% | 99 | 13 |

### Distribuição por `beh_code` e Análise de `recording_prefix` (`ADR-0002`)

| `beh_code` | Clipes | Percentual |
| --- | --- | --- |
| `beh1` | 71 | 14.14% |
| `beh2` | 65 | 12.95% |
| `beh3` | 67 | 13.35% |
| `beh4` | 70 | 13.94% |
| `beh5` | 56 | 11.16% |
| `beh6` | 69 | 13.75% |
| `beh7` | 67 | 13.35% |
| `beh8` | 30 | 5.98% |
| `beh9` | 7 | 1.39% |

| Métrica de `recording_prefix` | Valor |
| --- | --- |
| Prefixos distintos (`recording_prefix`) | 230 |
| Prefixos compartilhados (> 1 clipe) | 87 |
| Clipes em prefixos compartilhados | 359 |
| Máximo de clipes por prefixo | 22 |

> **Nota — Estratégia de Split (`ADR-0002`):** A divisão 70/15/15 é feita estritamente por `clip_id` (eliminando vazamento intra-clipe) e estratificada por `beh_code`, preservando `recording_prefix` e `dominant_behavior` nos arquivos de split para rastreabilidade.

## 3. Licenças e Governança de Dados (`RNF07`)

| Dataset | Fonte / URL | Licença | Restrições | Política de Versionamento |
| --- | --- | --- | --- | --- |
| FBSI | Mendeley Data (`https://data.mendeley.com/datasets/p9cr67s6jp`) | CC BY 4.0 | Atribuição acadêmica e verificação dos termos de uso (`RNF07`). | Dados brutos em `dados/` nunca versionados no Git; versionar apenas metadados e splits. |
| CVB | Cattle Visual Behavior (`dados/CVB_dataset`) | CC BY-NC-SA 4.0 | Uso estritamente não comercial, atribuição obrigatória e compartilhamento pela mesma licença (`RNF07`). | Dados brutos em `dados/` nunca versionados no Git; versionar apenas metadados e splits. |
