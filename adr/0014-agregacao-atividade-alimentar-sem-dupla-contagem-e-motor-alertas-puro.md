# ADR-0014: Padronizar agregação de atividade alimentar sem dupla contagem em grade `5 fps` (`grazing`) e motor determinístico de 3 regras em Python puro

- Status: proposed
- Date: 2026-12-09
- Supersedes: none

## Context and Problem Statement

A `ADR-0012` estabeleceu janelas temporais sobrepostas no Módulo B (`window_size = 25` quadros, `window_stride = 10` quadros a `5 fps`, passo `6` em `30 fps`) e registrou explicitamente a consequência de que a agregação de minutos de atividade alimentar no painel (`RF09` / Issue #12) precisa eliminar a dupla contagem de quadros entre janelas vizinhas. Além disso, a taxonomia canônica do CVB possui `10` comportamentos observáveis (`grazing`, `drinking`, `ruminating-lying`, `ruminating-standing`, etc.) e o painel precisa combinar esse sinal comportamental com a leitura de cocho SDSU (`ADR-0009`) para disparar alertas automáticos (`RF10` / `US08`) rodando em ambiente leve de CPU (`RNF05`, Hugging Face Spaces) sem acoplar regras de negócio a `torch`, `timm`, `ultralytics` ou `gradio`.

## Considered Options

- **Reconciliar janelas sobrepostas por `(clip_id, track_id)` em grade discreta de `5 fps` (média aritmética das probabilidades `prob_<behavior>` por slot único com `argmax` e desempate alfabético determinístico), definir atividade alimentar primária estritamente como `grazing` (`fração * 60.0` min/h) expondo `drinking` e `ruminating` (`ruminating-lying` + `ruminating-standing`) como contexto auxiliar, e implementar o motor de 3 regras determinísticas configuráveis (`HIGH_LEFTOVER_LOW_FEEDING`, `CLEAN_BUNK_HIGH_FEEDING`, `CRITICAL_RECURRENT_LEFTOVER`) em Python puro (`app/alerts.py`) reusando `models/bunk_action.py`**
- **Contar diretamente a proporção de janelas brutas classificadas como `grazing + drinking` multiplicada por `5 s`, e embutir uma única regra fixa de alerta (`escore >= 2` + baixa atividade) dentro da camada Gradio (`app/dashboard.py`)**
- **Exigir re-inferência sem sobreposição (`window_stride = 25`) sobre os checkpoints `.pt` do Módulo B em tempo de execução no painel para computar os minutos de atividade alimentar**

## Decision Outcome

Chosen option: "Reconciliar janelas sobrepostas por `(clip_id, track_id)` em grade discreta de `5 fps`, definir atividade alimentar primária estritamente como `grazing` com `drinking`/`ruminating` como contexto auxiliar, e implementar o motor de 3 regras determinísticas configuráveis em Python puro (`app/alerts.py`) reusando `models/bunk_action.py`", because elimina integralmente a dupla contagem de quadros sobrepostos sem exigir nova inferência em GPU (`ADR-0012`/`ADR-0013`), mantém `grazing` (`F1 = 0.9507` na validação) como indicador limpo de ingestão de ração sem misturá-lo a ingestão de água, cobre os três principais desvios operacionais de manejo de cocho com limiares auditáveis e preserva isolamento total de dependências pesadas em CPU (`RNF05`, `RNF08`).

### Consequences

- Good, because cada quadro discreto `(clip_id, track_id, frame_idx)` é contabilizado no máximo uma vez, garantindo soma das frações comportamentais igual a `1.0` tanto em `bytetrack`/`native` quanto em `frame_fallback` (`track_id = -1`).
- Good, because separar `grazing` (atividade alimentar principal) de `drinking` e `ruminating` (contexto auxiliar) impede que picos de consumo de água (ex.: estresse térmico) mascarem quedas reais de consumo alimentar.
- Good, because `app/alerts.py` importa apenas biblioteca padrão e `models.bunk_action` (`ADR-0009`), executando testes unitários em milissegundos e permitindo reuso direto na Issue #11 e em qualquer interface futura.
- Bad, because a conversão linear de frações em clipes de `15 s` (`450` quadros a `30 fps`) para `min/h` (`fração * 60.0`) é uma extrapolação didática de simulação e não uma medição contínua de 60 minutos reais, exigindo transparência explícita no painel e no relatório (`RNF06`).
- Bad, because os limiares padrão (`low_feeding_min_per_hour = 15.0`, `high_feeding_min_per_hour = 30.0`, `min_consecutive_critical_feedings = 2`) são heurísticas operacionais configuráveis do protótipo acadêmico e não limiares calibrados em campo com zootecnistas.
- Follow-up: Cobrir a deduplicação de janelas sobrepostas, normalização de frações, `frame_fallback`, e todos os cenários de disparo, não disparo, fronteiras e entradas inválidas das 3 regras em `tests/test_alerts.py` e `tests/test_simulated_day_dashboard.py`; documentar explicitamente a convenção `15 s → min/h` e os limiares no painel e em `docs/report-issue-12.md`.
