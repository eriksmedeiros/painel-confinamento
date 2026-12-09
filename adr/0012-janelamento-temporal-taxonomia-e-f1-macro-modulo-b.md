# ADR-0012: Padronizar janelamento temporal por trajetória, taxonomia canônica de 10 comportamentos e política de `F1-macro` no Módulo B

- Status: proposed
- Date: 2026-12-08
- Supersedes: none

## Context and Problem Statement

A Issue #9 (`US07` / `RF05` / `RF06`) treina e compara modelos temporais (LSTM/GRU vs. Transformer) sobre os artefatos congelados a `5 fps` gerados na Issue #8 (`ADR-0010`, `ADR-0011`), respeitando o escopo atualizado de 2 semanas (manter `5 fps` e janela fixa, cortando a grade extensa de ablação para trabalho futuro) e preparando o contrato de dados que será congelado para a avaliação final única no teste (Issue #11) e para o painel diário simulado (Issues #10 e #12).

A auditoria dos splits `train` e `val` do CVB a `5 fps` (`dados/derived/cvb_gt_5fps.parquet` e `docs/report-issue-8.md`) revelou quatro propriedades críticas que exigem decisões arquiteturais duráveis:

1. As trajetórias `bytetrack` na validação têm mediana de `75` quadros (`15 s`), média de `64,71` e mínimo de `1` quadro, havendo trajetórias reais mais curtas que uma janela fixa.
2. Cerca de `17,7%` das detecções `bytetrack` não possuem par GT (`gt_behavior = None`), `6,4%`–`9,7%` dos quadros anotados são `"hidden"` (mantidos na detecção conforme `ADR-0004`) e `0,25%`–`0,27%` são `"none"`.
3. O dataset é fortemente desbalanceado (`grazing` ~42,5% vs. `grooming` ~1,2%), e a classe `"running"` ocorre em apenas `3` clipes do CVB inteiro (`282` quadros), todos alocados no split `train`, resultando em **`support = 0` na validação**.
4. Os embeddings visuais congelados `resnet18` (`512-d`) capturam aparência do recorte, mas perdem deslocamento espacial e razão de aspecto da caixa no quadro, sinais diretamente disponíveis em `<split>_tracks.parquet`.

## Considered Options

- **Janelas fixas por trajetória `(clip_id, track_id)` a `5 fps` (`window_size = 25` quadros / `5,0 s`, `window_stride = 10` / `2,0 s`, `min_valid_frames = 5`) com *padding* mascarado à direita, vetor de entrada `512-d` visual + `9-d` cinemática de caixa (`cx, cy, w, h, conf, dcx, dcy, dw, dh`) padronizada exclusivamente no `train`, taxonomia canônica imutável de `10` comportamentos observáveis excluindo `None`/`hidden`/`none` da votação do alvo (mantendo-os como contexto visual na sequência) e `f1_macro` primário calculado sobre classes com `support > 0` no split avaliado (com `f1_macro_all_classes` e `support` por classe sempre reportados)**
- **Manter todas as `12` etiquetas do CVB (incluindo `hidden` e `none`) como classes supervisionadas e calcular `F1-macro` sobre as 12 classes com `zero_division=0`, usando apenas os `512-d` embeddings visuais puros sem cinemática**
- **Classificar em nível de trajetória inteira (`T = 75`) reduzindo o vocabulário para `9` classes (removendo `running`) ou agrupando comportamentos em superclasses (ex.: alimentar vs. descanso vs. locomoção)**

## Decision Outcome

Chosen option: "Janelas fixas por trajetória `(clip_id, track_id)` a `5 fps` (`window_size = 25`, `window_stride = 10`, `min_valid_frames = 5`) com *padding* mascarado à direita, vetor de entrada `512-d` visual + `9-d` cinemática padronizada apenas no `train`, taxonomia canônica de `10` comportamentos observáveis excluindo `None`/`hidden`/`none` da supervisão e `f1_macro` primário sobre classes com `support > 0` (reportando também `f1_macro_all_classes` e suporte por classe)", because preserva isolamento estrito por `(clip_id, track_id)` e compatibilidade automática com `frame_fallback` (`ADR-0011`), fornece granularidade temporal de `5 s` adequada tanto à dinâmica comportamental quanto ao cálculo de minutos de atividade alimentar no painel (E04), aproveita movimento/postura da caixa sem vazar estatísticas da validação/teste, evita poluir a supervisão com rótulos não informativos (`ADR-0004`/`ADR-0011`) e impede que o suporte zero de `running` em `val` distorça artificialmente o `F1-macro` sem esconder a limitação.

### Consequences

- Good, because nenhum dado cruza fronteiras de clipe ou animal e tanto `bytetrack`/`native` quanto `frame_fallback` (`track_id = -1`) reutilizam exatamente o mesmo dataset temporal.
- Good, because a exclusão de `None`, `"hidden"` e `"none"` da votação supervisionada (preservando os quadros na sequência de contexto) cumpre diretamente os follow-ups das `ADR-0004` e `ADR-0011` sem quebrar trajetórias em oclusões breves.
- Good, because manter `running` no espaço canônico de `10` classes com `f1_macro` primário sobre `support > 0` + `f1_macro_all_classes` garante transparência metodológica com a banca e compatibilidade se `running` aparecer em inferência futura.
- Good, because a padronização da cinemática ajustada exclusivamente no `train` e os parâmetros de janela configuráveis via CLI evitam vazamento (`RNF02`) e permitem ablações futuras sem refatoração.
- Bad, because janelas sobrepostas (`stride = 10` em `window_size = 25`) introduzem correlação entre janelas vizinhas da mesma trajetória, exigindo que a agregação de minutos no painel (E04) leve em conta `window_stride` / intervalos de quadros (ou use inferência sem sobreposição) para não contabilizar tempo em duplicidade.
- Bad, because a métrica `f1_macro` primária na validação cobre `9` classes presentes (`running` tem `support = 0`), exigindo explicitação clara dessa nota em todas as tabelas da Issue #9 e na avaliação final da Issue #11.
- Follow-up: Implementar `data/cvb_temporal_dataset.py` com constantes canônicas `CANONICAL_BEHAVIORS` e `IGNORED_BEHAVIORS`, cobrir isolamento de janelas, desempate determinístico, padronização *train-only*, `frame_fallback` e cálculo de `f1_macro` com classe de suporte zero em `tests/test_behavior_temporal.py`, e reutilizar exatamente o mesmo contrato de janelas e taxonomia nas Issues #10, #11 e #12.
