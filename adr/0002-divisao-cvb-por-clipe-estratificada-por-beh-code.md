# ADR-0002: Dividir o CVB estritamente por clipe com estratificação por beh_code

- Status: proposed
- Date: 2026-11-27
- Supersedes: none

## Context and Problem Statement

O dataset CVB (`dados/CVB_dataset/`) contém 502 clipes de ~15 s (411–450 quadros a 30 fps; 1.163.408 anotações COCO em pixels com `attributes.track_id` presente em 100% das caixas). Para evitar vazamento temporal entre quadros quase idênticos de um mesmo vídeo (`RNF02` e Issue #3), todos os quadros de um clipe devem permanecer no mesmo conjunto (`train`, `val` ou `test`).

Ao mesmo tempo, é necessário manter cobertura balanceada dos comportamentos nos três splits. Estratificar pelo comportamento majoritário das anotações do clipe (`dominant_behavior`) é inviável diretamente porque classes raras aparecem como dominantes em apenas 1 a 3 clipes (`other`: 1, `drinking`: 2, `grooming`: 2, `running`: 3). Além disso, os 502 clipes originam-se de 230 prefixos de gravação GoPro (`<seq>_arm01_goproX_<data>_<hora>`).

## Considered Options

- Separação estrita por `clip_id` (70/15/15) estratificada pelo código de comportamento do identificador do clipe (`beh_code`: `beh1`..`beh9`, mínimo de 7 clipes em `beh9`)
- Separação por `clip_id` estratificada por `dominant_behavior` das caixas anotadas
- Agrupamento por prefixo de gravação GoPro (`recording_prefix`, 230 grupos)
- Separação aleatória por `clip_id` sem estratificação

## Decision Outcome

Chosen option: "Separação estrita por `clip_id` (70/15/15) estratificada pelo código de comportamento do identificador do clipe (`beh_code`)", because elimina 100% do vazamento intra-clipe atendendo ao contrato da Issue #3 e garante representação determinística de todos os 9 estratos comportamentais primários do CVB em treino, validação e teste.

### Consequences

- Good, because garante interseção zero de clipes e quadros entre `train`, `val` e `test`, protegendo o fine-tuning do YOLO (US06) e os modelos temporais LSTM/GRU e Transformer (US07).
- Good, because evita que estratos comportamentais fiquem ausentes na validação ou no teste sem exigir fusão arbitrária de classes raras.
- Bad, because clipes diferentes extraídos da mesma sessão de câmera GoPro (`recording_prefix`) podem cair em splits distintos, mantendo alguma correlação de cenário/iluminação.
- Follow-up: Persistir `recording_prefix` e `dominant_behavior` nos CSVs de split do CVB e reportar a distribuição de prefixos compartilhados em `docs/auditoria-dados.md` e no relatório acadêmico.
