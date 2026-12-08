# ADR-0009: Adotar mapeamento canônico SDSU → ação alinhado ao FBSI oficial em módulo Python puro

- Status: proposed
- Date: 2026-12-07
- Supersedes: none

## Context and Problem Statement

O requisito `RF02` (`US04` / Issue #6) exige traduzir os 6 escores da escala SDSU (`0.0`, `0.5`, `1.0`, `2.0`, `3.0`, `4.0`) em uma recomendação de ajuste de ração (`aumentar`, `manter` ou `reduzir`) e rejeitar explicitamente valores fora da escala. Essa regra será consumida transversalmente por múltiplos módulos e épicos: avaliação de impacto operacional na validação (Issue #6), motor de regras de alerta (Issue #10 / `RF10`), avaliação final única no conjunto de teste (Issue #11 / `RNF02`) e painel Gradio leve em CPU no Hugging Face Spaces (Issue #12 / `RNF05`).

Durante a auditoria do dataset FBSI (`docs/auditoria-dados.md`), identificou-se uma divergência entre o rascunho original da Issue #6 (`0 → aumentar`, `0.5 → manter`, `1..4 → reduzir`) e a coluna oficial `adjustment` das 1.511 anotações do `annotations.csv` do FBSI (`0.0` [85] e `0.5` [266] → `increase`; `1.0` [265] → `maintenance`; `2.0` [118], `3.0` [270] e `4.0` [507] → `decrease`). Além disso, os módulos existentes do Módulo A (`data/fbsi_dataset.py` e `models/bunk_score.py`) importam `torch`/`torchvision`/`timm` no topo do arquivo, o que acoplaria regras leves de negócio e o painel CPU a dependências pesadas de treino caso a tradução fosse colocada neles.

## Considered Options

- Formalizar o mapeamento oficial do FBSI (`0.0`, `0.5` → `"aumentar"` ↔ `"increase"`; `1.0` → `"manter"` ↔ `"maintenance"`; `2.0`, `3.0`, `4.0` → `"reduzir"` ↔ `"decrease"`) em um módulo dedicado de Python puro (`models/bunk_action.py`, sem importar `torch`/`timm`), usando `ManagementAction(StrEnum)` e rejeição estrita com `ValueError` para qualquer valor fora de `SDSU_SCORES` (incluindo `bool`, `None`, `NaN`/`inf` e strings)
- Seguir o mapeamento originalmente redigido no texto inicial da Issue #6 (`0 → aumentar`; `0.5 → manter`; `1..4 → reduzir`), divergindo da coluna `adjustment` do `annotations.csv` do FBSI
- Implementar a regra dentro de `models/bunk_score.py` ou `data/fbsi_dataset.py`, reutilizando diretamente os imports existentes de PyTorch/`timm`

## Decision Outcome

Chosen option: "Formalizar o mapeamento oficial do FBSI (`0.0`, `0.5` → `"aumentar"` ↔ `"increase"`; `1.0` → `"manter"` ↔ `"maintenance"`; `2.0`, `3.0`, `4.0` → `"reduzir"` ↔ `"decrease"`) em um módulo dedicado de Python puro (`models/bunk_action.py`, sem importar `torch`/`timm`), usando `ManagementAction(StrEnum)` e rejeição estrita com `ValueError` para qualquer valor fora de `SDSU_SCORES`", because preserva fidelidade 100% ao ground truth oficial do FBSI e à resolução já registrada em `docs/auditoria-dados.md` e `US04`, garante uma única fonte de verdade imutável para todos os consumidores em CPU (`RNF05`) e mantém separação modular limpa sem acoplar regras de domínio a bibliotecas pesadas de Deep Learning (`RNF08`).

### Consequences

- Good, because 100% das 1.511 amostras do FBSI ficam coerentes entre escore SDSU e ação de manejo, garantindo rigor experimental nas análises da Issue #6 e da avaliação final no teste (Issue #11).
- Good, because o painel Gradio (`app/`), o motor de alertas (`RF10`) e os testes unitários em CI podem importar `models.bunk_action` instantaneamente em CPU sem instalar nem carregar `torch`/`timm`.
- Good, because a validação estrita (`ValueError` para booleanos, `NaN`, strings e valores fora dos 6 escores) impede erros silenciosos de recomendação de ração.
- Bad, because diverge do texto original ainda não editado no corpo da Issue #6 no GitHub, exigindo registro explícito dessa resolução na issue e no relatório `docs/report-issue-6.md` para evitar confusão de leitura.
- Bad, because mantém a tupla canônica `SDSU_SCORES` declarada em `models/bunk_action.py` separadamente de `data/fbsi_dataset.py` para evitar o import transitivo de PyTorch, exigindo teste automatizado de paridade entre ambos.
- Follow-up: Cobrir todos os 6 escores, rejeição de entradas inválidas, independência de `torch`/`timm` e paridade de `SDSU_SCORES` em `tests/test_bunk_action.py`; reutilizar `models.bunk_action` no motor de alertas (Issue #10), na avaliação final no teste (Issue #11) e no painel Gradio (Issue #12).
