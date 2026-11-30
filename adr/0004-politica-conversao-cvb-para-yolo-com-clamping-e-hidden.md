# ADR-0004: Manter caixas `hidden` e aplicar clamping de borda na conversão COCO → YOLO do CVB

- Status: proposed
- Date: 2026-11-29
- Supersedes: none

## Context and Problem Statement

A auditoria local do dataset CVB (`docs/auditoria-dados.md` e inspeção das 1.163.408 anotações COCO em `dados/CVB_dataset/annotations/`) identificou três características estruturais relevantes para a geração do ground truth de detecção de bovinos (Issue #4 / US02 → US06):

1. Todas as anotações pertencem à categoria única `cow`, mas 107.915 caixas (9,28%) possuem `attributes.behavior == "hidden"` — representando bovinos fisicamente visíveis na cena com caixas regulares (ex.: `~54×68 px`) cujo comportamento não pode ser distinguido.
2. 21 caixas extrapolam levemente as dimensões da imagem `1920×1080` (`min_x = -6.0`, `max_y2 = 1089.65`), o que violaria os limites `[0, 1]` exigidos pelo formato YOLO se normalizadas sem tratamento.
3. 27.207 dos 225.829 quadros (~12%) não possuem nenhuma caixa anotada (quadros de fundo).

A escolha de como converter essas anotações define permanentemente o ground truth usado no fine-tuning e na avaliação de `mAP50` do YOLO (E03 / US06 e E05 / US10).

## Considered Options

- Manter todas as caixas `cow` (incluindo `behavior == "hidden"`), aplicar clamping determinístico dos cantos `[x1, y1, x2, y2]` para `[0, width] × [0, height]` antes da normalização (descartando apenas caixas degeneradas `w <= 0` ou `h <= 0`) e emitir arquivo `.txt` vazio para quadros sem anotações
- Excluir caixas com `behavior == "hidden"` das labels YOLO e descartar caixas que extrapolam a borda da imagem
- Excluir quadros sem anotações (background frames) do conjunto derivado YOLO

## Decision Outcome

Chosen option: "Manter todas as caixas `cow` (incluindo `behavior == "hidden"`), aplicar clamping determinístico dos cantos `[x1, y1, x2, y2]` para `[0, width] × [0, height]` antes da normalização (descartando apenas caixas degeneradas `w <= 0` ou `h <= 0`) e emitir arquivo `.txt` vazio para quadros sem anotações", because preserva o recall do detector em bovinos parcialmente encobertos ou junto às bordas da câmera, mantém a taxa temporal contínua de 5 fps inclusive em quadros sem animais e garante paridade estrita 1:1 entre imagens e labels com invariante matemático em `[0, 1]`.

### Consequences

- Good, because evita ensinar o YOLO a tratar bovinos visíveis marcados como `hidden` como falsos positivos de fundo, protegendo o `mAP50` e o rastreamento na US06.
- Good, because garante que 100% das coordenadas convertidas respeitem `[0, 1]` sem descartar animais válidos junto às margens da câmera.
- Good, because arquivos `.txt` vazios em quadros sem anotações seguem a convenção nativa do `ultralytics` para exemplos negativos (background) e simplificam a auditoria de paridade.
- Bad, because o clamping altera ligeiramente a área original das 21 caixas de borda e inclui caixas `hidden` de menor visibilidade, o que pode exigir filtragem específica de comportamento na etapa temporal (US07).
- Follow-up: Contabilizar `clamped_boxes`, `dropped_degenerate_boxes` e `empty_label_frames` no `preprocessing_manifest.json` e cobrir esses casos com testes automatizados em `tests/test_preprocess_cvb.py`.
