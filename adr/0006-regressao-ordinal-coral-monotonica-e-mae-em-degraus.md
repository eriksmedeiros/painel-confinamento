# ADR-0006: Adotar CORAL monotônico, confiança probabilística unificada e MAE ordinal em degraus no Módulo A

- Status: proposed
- Date: 2026-12-01
- Supersedes: none

## Context and Problem Statement

A Issue #5 (`RF01` / `US03`) exige classificar fotos de cocho do FBSI nos 6 escores ordenados da escala SDSU (`0.0`, `0.5`, `1.0`, `2.0`, `3.0`, `4.0`), retornar nível de confiança para cada previsão e comparar classificação multiclasse padrão versus regressão ordinal na validação reportando Acurácia, F1-macro e MAE ordinal. Além disso, a escala SDSU possui espaçamento numérico não uniforme (`0.0 → 0.5` e `0.5 → 1.0` diferem em `0.5`, enquanto `1.0 → 2.0 → 3.0 → 4.0` diferem em `1.0`), e a avaliação final (Issue #11) e o painel (Issue #12) precisam comparar e consumir saídas das duas abordagens sob o mesmo contrato matemático.

## Considered Options

- Regressão ordinal **CORAL monotônico** (projeção linear compartilhada + 5 vieses estritamente decrescentes via incrementos negativos `softplus`, treinada com BCE acumulativa), decodificação exata das 6 probabilidades de classe ($P(y=k)=p_{k-1}-p_k$), predição pela mediana ordinal ($\hat{y}=\sum \mathbb{I}(p_k > 0.5)$), confiança unificada como $P(y=\hat{y})$ em ambos os modos e MAE ordinal calculado em **degraus** sobre os índices `0..5`
- Regressão contínua (MSE ou Huber) diretamente sobre os valores numéricos `[0.0, 4.0]` ou `[0, 5]` com arredondamento para o escore SDSU mais próximo
- Cinco classificadores binários acumulativos irrestritos (BCE independente sem garantia estrutural de monotonicidade $p_0 \ge p_1 \ge \dots \ge p_4$) e MAE sobre a diferença numérica bruta `|score_true - score_pred|`

## Decision Outcome

Chosen option: "Regressão ordinal CORAL monotônico com decodificação exata das 6 classes, confiança unificada $P(y=\hat{y})$ e MAE ordinal em degraus (`0..5`)", because garante consistência ordinal estrita por construção ($1 \ge p_0 \ge \dots \ge p_4 \ge 0$), produz distribuição de probabilidades sempre válida e não negativa para a mesma interface de confiança da classificação multiclasse e mede o erro ordinal em degraus da escala SDSU em conformidade literal com o PRD.

### Consequences

- Good, because elimina inversões de limiares ordinais e probabilidades negativas sem precisar de pós-processamento ou renormalização ad-hoc.
- Good, because mantém contrato idêntico de probabilidades (`6` classes somando `1.0`) e confiança (`[0, 1]`) entre as formulações `multiclass` e `ordinal`, simplificando a comparação, a avaliação final (Issue #11) e o consumo no painel (Issue #12).
- Good, because o MAE ordinal em degraus `0..5` trata toda confusão entre classes adjacentes (ex.: `0.0 ↔ 0.5` e `1.0 ↔ 2.0`) com o mesmo peso de 1 degrau, refletindo a severidade operacional na escala SDSU.
- Bad, because a projeção escalar compartilhada do CORAL tem menos graus de liberdade que 6 cabeças lineares independentes, o que pode reduzir ligeiramente a acurácia exata caso fronteiras entre escores exijam direções distintas no espaço de features.
- Bad, because a ponderação de classes no treino precisa ser aplicada por amostra (e não via `pos_weight` por limiar) para não deslocar o corte natural de `0.5` das probabilidades acumulativas.
- Follow-up: Cobrir a invariante de monotonicidade ($p_0 \ge \dots \ge p_4$), a soma unitária das 6 probabilidades e o cálculo de MAE em degraus com testes unitários em `tests/test_bunk_score.py` e reutilizar a mesma definição de métrica na avaliação final no teste (Issue #11).
