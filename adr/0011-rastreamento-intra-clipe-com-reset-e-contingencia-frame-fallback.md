# ADR-0011: Padronizar rastreamento intra-clipe isolado por `clip_id`, contingência `frame_fallback` e passagem cega no `test`

- Status: proposed
- Date: 2026-12-08
- Supersedes: none

## Context and Problem Statement

O requisito `RF04` (`US06` / Issue #8) exige manter identificadores consistentes para cada bovino ao longo dos clipes do CVB (por rastreador automático ou ID nativo) e prever um plano de contingência sem rastreamento individual caso o prazo da Semana 2 ameace o portão do Épico E03. Paralelamente, o layout YOLO da Issue #4 (`ADR-0005`) achata os quadros de todos os clipes de cada split em um único diretório (`images/<split>/<clip_id>__<frame_stem>.jpg`), e a `RNF02` proíbe qualquer tuning, seleção de modelo ou reporte de métricas sobre o conjunto de teste antes da avaliação final única (Issue #11).

Se o rastreador processar o diretório achatado sem isolamento por clipe, trajetórias vazam entre clipes distintos; se o plano de contingência alterar o esquema de arquivos, os scripts da Issue #9 precisarão de dois pipelines incompatíveis.

## Considered Options

- **Agrupamento e ordenação temporal estrita por `clip_id` (via `<clip_id>__<frame_stem>`) com reinicialização obrigatória do rastreador a cada fronteira de clipe, chave de trajetória `(clip_id, track_id)`, suporte a três modos sob o mesmo schema (`bytetrack` padrão com associação IoU 1-para-1 ao GT, `native` usando `attributes.track_id` e contingência `frame_fallback` com `track_id = -1`) e auditoria quantitativa/visual restrita exclusivamente ao split `val` (passagem *forward* cega no `test`)**
- **Executar `ultralytics` `model.track()` diretamente sobre o diretório achatado `images/<split>/` sem reset entre clipes, usando um formato de saída separado para o fallback por quadro**
- **Usar exclusivamente os identificadores nativos do CVB (`attributes.track_id`) sem executar rastreador automático nem avaliar consistência de IDs sobre as detecções do YOLO**

## Decision Outcome

Chosen option: "Agrupamento e ordenação temporal estrita por `clip_id` (via `<clip_id>__<frame_stem>`) com reinicialização obrigatória do rastreador a cada fronteira de clipe, chave de trajetória `(clip_id, track_id)`, suporte a três modos sob o mesmo schema (`bytetrack` padrão com associação IoU 1-para-1 ao GT, `native` usando `attributes.track_id` e contingência `frame_fallback` com `track_id = -1`) e auditoria quantitativa/visual restrita exclusivamente ao split `val` (passagem *forward* cega no `test`)", because elimina qualquer vazamento de estado de rastreamento entre clipes ou splits (`ADR-0002`, `RNF02`), comprova o pipeline ponta a ponta YOLO + ByteTrack com métricas objetivas (`id_switches`, `track_purity`, `gt_match_rate`) e evidências visuais apenas na validação, e garante que a Issue #9 consuma exatamente o mesmo contrato `.npy`/`.parquet` independentemente do modo escolhido (`bytetrack`, `native` ou `frame_fallback`).

### Consequences

- Good, because nenhum estado de filtro de Kalman ou `track_id` atravessa fronteiras de `clip_id`, mantendo a invariante de separação por clipe da `ADR-0002`.
- Good, because acionar o plano de contingência (`--mode frame-fallback`) ou o modo `native` na Semana 2 não quebra o código de treinamento de LSTM/GRU ou Transformer da Issue #9, que lê o mesmo schema com chave `(clip_id, track_id)` (`track_id = -1` no fallback).
- Good, because a passagem cega no split `test` cumpre simultaneamente o requisito de extração única para todos os splits (Issue #8 / `RNF04`) e a proibição de avaliar ou tunar sobre o teste (`RNF02`).
- Bad, because a subamostragem a `5 fps` (`stride = 6`) pode aumentar fragmentação ou `id_switches` do ByteTrack em oclusões prolongadas, exigindo auditoria cuidadosa na validação antes de congelar o modo de extração.
- Bad, because no modo `bytetrack` detecções falsas positivas sem par GT (`match_iou < iou_threshold`) ficam com `gt_behavior = None` e precisam ser ignoradas na função de perda supervisionada da Issue #9 (mantidas disponíveis para inferência/avaliação realista).
- Follow-up: Cobrir o reset de rastreador entre clipes, o emparelhamento IoU 1-para-1, o cálculo de `id_switches`/`track_purity` na validação e a compatibilidade do modo `frame_fallback` em `tests/test_cvb_tracking_features.py`, e documentar na Issue #9 o filtro de linhas sem `gt_behavior` durante o treino.
