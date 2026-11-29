# ADR-0001: Estratificar o FBSI em 70/15/15 por escore SDSU sem agrupamento por fazenda

- Status: accepted
- Date: 2026-11-27
- Supersedes: none

## Context and Problem Statement

O dataset FBSI (`dados/FBSI_dataset/annotations.csv`) contém 1.511 fotos de cocho classificadas em 6 escores SDSU (`0.0`, `0.5`, `1.0`, `2.0`, `3.0`, `4.0`). A auditoria inicial confirmou ausência de metadado de data/timestamp e presença da coluna `farm` com 9 fazendas (`0`–`8`), porém com forte desbalanceamento: a fazenda `5` concentra 37,9% das fotos (572) e 71,0% do escore `4.0`, enquanto as fazendas `3`, `5`, `6` e `7` somam 90,6% do dataset e várias fazendas não possuem todos os escores.

Uma busca exaustiva por partições estritamente disjuntas por `farm` que preservem os 6 escores em treino, validação e teste mostrou que a melhor combinação viável atinge apenas ~62,7% / 17,7% / 19,6% com classe mínima de apenas 2 amostras em `val` ou `test`, o que compromete a estabilidade de F1-macro e MAE ordinal exigidos no Módulo A (E02) e na avaliação final (E04/E05).

## Considered Options

- Estratificação exata 70/15/15 por `score` sem agrupamento por `farm` (seguindo a convenção do `cross_validation` original do FBSI)
- Partição estritamente agrupada por `farm` (~62,7% / 17,7% / 19,6%, com classe mínima = 2 fotos)
- Holdout agrupado por `farm` apenas no teste (~15%–20%) com treino/validação estratificados por `score`

## Decision Outcome

Chosen option: "Estratificação exata 70/15/15 por `score` sem agrupamento por `farm`", because garante proporções exatas de 70/15/15 e representatividade equilibrada dos 6 escores SDSU nos três conjuntos, viabilizando métricas estáveis de classificação e regressão ordinal e mantendo comparabilidade com a referência publicada do FBSI.

### Consequences

- Good, because todos os 6 escores SDSU aparecem em treino, validação e teste nas mesmas proporções globais (~70/15/15), estabilizando F1-macro e MAE ordinal.
- Good, because mantém compatibilidade metodológica com o protocolo original de validação cruzada do artigo de referência do FBSI.
- Bad, because imagens de uma mesma fazenda podem aparecer em treino, validação e teste; as métricas medem generalização dentro das fazendas observadas e podem superestimar desempenho em confinamentos inéditos.
- Follow-up: Preservar a coluna `farm` nos CSVs de split para análise de erro por fazenda no E02 e declarar explicitamente essa limitação no relatório de auditoria (`docs/auditoria-dados.md`), no relatório acadêmico e no painel (`RNF06`).
