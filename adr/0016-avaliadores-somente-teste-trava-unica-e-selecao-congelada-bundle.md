# ADR-0016: Segregar avaliadores somente-teste com trava anti-reexecução, seleção congelada pela validação e exceção cirúrgica para `panel_test_bundle`

- Status: proposed
- Date: 2026-12-09
- Supersedes: none

## Context and Problem Statement

O requisito `RNF02` exige que o conjunto de teste (`data/splits/fbsi_test.csv` e `data/splits/cvb_test.csv`) seja tocado **uma única vez** na avaliação final dos modelos congelados (Issue #11 / `US10`), sem retreinamento, ajuste de hiperparâmetros ou troca de modelo pós-teste. Ao mesmo tempo, todos os scripts existentes em `train/` (`train_bunk_score.py`, `evaluate_bunk_action.py`, `train_yolo_cvb.py` e `train_behavior_temporal.py`) possuem guardas explícitas e cobertas por testes automatizados que rejeitam `split="test"`. Além disso, a `ADR-0015` definiu que `app/dashboard.py` e `app/app.py` comutam automaticamente para `data_origin = "frozen_test_predictions"` quando `outputs/panel_test_bundle/test_predictions_module_a.csv` e `outputs/panel_test_bundle/test_predictions_module_b.parquet` estão presentes, porém `.gitignore` bloqueia globalmente `*.parquet` (impedindo versionar esse artefato leve de ~100–250 KB sem abrir exceção controlada).

## Considered Options

- **Criar scripts dedicados exclusivamente ao split `test` (`train/evaluate_test_modulo_a.py` e `train/evaluate_test_modulo_b.py`) preservando intactas todas as travas `split != "test"` dos scripts de treino/validação, com manifesto auditável (`test_eval_manifest.json` + SHA-256) e bloqueio contra reexecução acidental (`FileExistsError` sem `--force`), congelando `outputs/panel_test_bundle/` estritamente nos vencedores já definidos na validação (`multiclass` no Módulo A e `lstm` no Módulo B) e adicionando exceção cirúrgica `!outputs/panel_test_bundle/test_predictions_module_b.parquet` ao `.gitignore`**
- **Adicionar uma flag `--allow-test` nos quatro scripts existentes em `train/` e selecionar para o painel o modelo que obtiver maior métrica após rodar no split `test`**
- **Executar a avaliação no `test` apenas em células manuais de notebook no Colab e carregar `panel_test_bundle` em runtime via download externo (Google Drive / HF Hub) sem versionar no Git**

## Decision Outcome

Chosen option: "Criar scripts dedicados exclusivamente ao split `test` (`train/evaluate_test_modulo_a.py` e `train/evaluate_test_modulo_b.py`) preservando intactas todas as travas `split != 'test'` dos scripts de treino/validação, com manifesto auditável (`test_eval_manifest.json` + SHA-256) e bloqueio contra reexecução acidental (`FileExistsError` sem `--force`), congelando `outputs/panel_test_bundle/` estritamente nos vencedores já definidos na validação (`multiclass` no Módulo A e `lstm` no Módulo B) e adicionando exceção cirúrgica `!outputs/panel_test_bundle/test_predictions_module_b.parquet` ao `.gitignore`", because preserva permanentemente a barreira anti-vazamento nos scripts de treino/seleção (`RNF02`), torna a avaliação final 100% reprodutível e testável em CI CPU (`RNF01`), impede seleção pós-teste enviesada ao congelar `multiclass` e `lstm` previamente escolhidos em `val`, mantém `*.parquet`/`*.npy`/`*.pt`/`dados/` bloqueados no Git e viabiliza inicialização offline imediata do painel em modo `frozen_test_predictions` (`ADR-0015`).

### Consequences

- Good, because nenhuma guarda de isolamento de teste nos scripts de treino/validação (`tests/test_bunk_score.py`, `tests/test_bunk_action.py`, `tests/test_cvb_tracking_features.py`, `tests/test_behavior_temporal.py`) é enfraquecida ou alterada.
- Good, because o manifesto `test_eval_manifest.json` com hashes SHA-256 e trava contra sobrescrita sem `--force` cria trilha de auditoria objetiva para banca e revisores (`RNF01`, `RNF02`, `ADR-0008`).
- Good, because `outputs/panel_test_bundle/` fica versionado de forma leve (~100–250 KB) com `bundle_manifest.json`, permitindo que tanto o clone local quanto o Hugging Face Spaces operem em `frozen_test_predictions` sem dependência de rede ou GPU (`RNF05`).
- Bad, because a política de congelamento pela validação implica manter `lstm` (ou `multiclass`) no painel mesmo que outra arquitetura comparada (`transformer` ou `ordinal`) apresente diferença marginal favorável no `test`, exigindo documentação transparente no relatório acadêmico.
- Bad, because manter uma exceção pontual no `.gitignore` exige cuidado em PRs futuros para nunca generalizá-la para outros arquivos `.parquet` pesados de features/GT.
- Follow-up: Cobrir ambos os avaliadores (`train/evaluate_test_modulo_a.py` e `train/evaluate_test_modulo_b.py`), a trava anti-reexecução sem `--force`, o reuso estrito de `kinematics_mean`/`kinematics_std` embutidos no checkpoint, o bloqueio de `.pt` em `mlruns/` e a integração do `panel_test_bundle` com `load_simulated_day()` em `tests/test_final_test_evaluation.py`.
