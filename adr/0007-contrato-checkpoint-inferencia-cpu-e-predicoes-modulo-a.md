# ADR-0007: Padronizar checkpoint autodescritivo em CPU e exportação de predições de validação do Módulo A

- Status: proposed
- Date: 2026-12-01
- Supersedes: none

## Context and Problem Statement

O Módulo A é treinado em GPU no Google Colab (Issue #5), mas seus resultados precisam ser consumidos em etapas posteriores e ambientes distintos: cálculo de impacto prático de erros na ação de manejo na validação sem retreino (Issue #6 / `RF02`), análise de erro por fazenda exigida pela `ADR-0001`, avaliação final única com modelo congelado no conjunto de teste (Issue #11 / `RNF02`) e eventual inferência leve em CPU sem acesso a rede para download de pesos pré-treinados (`RNF05`). Além disso, a política de rastreamento em `docs/guia-mlflow-colab.md` proíbe gravar checkpoints `.pt`/`.pth` como artefatos dentro do *file store* do MLflow no Google Drive.

## Considered Options

- Salvar checkpoints `.pt` autodescritivos fora do MLflow (`checkpoints/modulo_a/`, contendo `schema_version`, `backbone`, `mode`, `image_size`, `sdsu_scores`, `normalize_mean`, `normalize_std`, `seed`, `best_epoch`, `val_metrics` e `state_dict`), reconstruíveis em CPU com `pretrained=False`, e exportar predições de validação em CSV padronizado (`name_id,farm,true_score,pred_score,confidence,prob_0.0..prob_4.0`)
- Salvar apenas `model.state_dict()` em disco e exigir que scripts consumidores passem manualmente backbone, modo e pré-processamento, mantendo predições apenas em memória durante o treino
- Registrar modelos completos via `mlflow.pytorch.log_model()` diretamente no `mlflow/mlruns/` do Google Drive

## Decision Outcome

Chosen option: "Salvar checkpoints `.pt` autodescritivos fora do MLflow reconstruíveis em CPU com `pretrained=False` e exportar predições de validação em CSV padronizado", because garante portabilidade offline entre Colab (GPU) e ambientes CPU (`RNF05`), respeita a restrição de I/O e armazenamento do MLflow no Google Drive e desacopla o treino da Issue #5 das análises da Issue #6 (`RF02`), da auditoria por `farm` (`ADR-0001`) e da avaliação final da Issue #11.

### Consequences

- Good, because qualquer consumidor (`load_bunk_score_checkpoint(path, device="cpu")`) reconstrói exatamente a arquitetura, o modo (`multiclass` ou `ordinal`) e a normalização sem precisar baixar pesos do `timm` nem duplicar flags de treino.
- Good, because o CSV de predições de validação permite que a Issue #6 compute `% de erros que alteram a ação` diretamente sobre as predições congeladas da Issue #5 e que a tabela de erro por fazenda seja auditada de forma reproduzível.
- Good, because mantém `mlflow/mlruns/` leve no Google Drive, registrando apenas métricas por época, parâmetros, tags e o caminho lógico do checkpoint.
- Bad, because introduz um contrato versionado (`schema_version`) de checkpoint e CSV que precisa ser preservado ou migrado explicitamente caso novas arquiteturas do Módulo A sejam adicionadas no futuro.
- Follow-up: Validar o roundtrip de salvamento/carregamento em CPU sem acesso à rede em `tests/test_bunk_score.py` e consumir o mesmo contrato de checkpoint e predições nas Issues #6, #11 e #12.
