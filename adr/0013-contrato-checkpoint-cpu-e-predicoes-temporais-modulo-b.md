# ADR-0013: Padronizar contrato unificado de modelos temporais, checkpoints autodescritivos em CPU e predições em `.parquet` no Módulo B

- Status: proposed
- Date: 2026-12-08
- Supersedes: none

## Context and Problem Statement

A Issue #9 (`US07` / `RF05` / `RF06`) exige comparar um modelo recorrente (LSTM/GRU) e um encoder Transformer temporal sob as mesmas condições experimentais na validação, enquanto as entregas seguintes precisam consumir os modelos vencedores e/ou suas saídas congeladas sem retreinar nem depender de GPU ou rede: avaliação final única no conjunto de teste (Issue #11 / `US10` / `RNF02`), motor de alertas e dia simulado em CPU no Hugging Face Spaces (Issues #10 e #12 / `RNF05`).

Além disso, a `ADR-0008` proíbe salvar checkpoints `.pt`/`.pth` dentro do *file store* do MLflow (`mlflow/mlruns/`) no Google Drive, e a `ADR-0007` já estabeleceu no Módulo A o padrão de checkpoints autodescritivos reconstruíveis em CPU e exportação tabular de predições de validação. Sem um contrato equivalente no Módulo B, a Issue #11 teria de duplicar hiperparâmetros de pré-processamento (cinemática, `window_size`, vocabulário de classes) e lógica de inferência distinta para RNN e Transformer.

## Considered Options

- **Interface unificada `forward(x, valid_mask)` em `models/behavior_temporal.py` com fábrica `build_temporal_model()` (`gru`, `lstm`, `transformer` usando `nn.GRU`/`nn.LSTM` com `pack_padded_sequence` e `nn.TransformerEncoder` Pre-LN + codificação posicional sinusoidal + `src_key_padding_mask`, todos com *masked mean pooling* e capacidade paramétrica pareada ~`1M`–`1,3M`), checkpoints `.pt` autodescritivos fora do MLflow (`checkpoints/modulo_b/temporal/`, reconstruíveis offline em CPU via `load_temporal_checkpoint()` contendo estatísticas cinemáticas, janela, vocabulário e hiperparâmetros) e predições de validação exportadas em `.parquet` padronizado (`clip_id, track_id, window_idx, start_frame_idx, end_frame_idx, valid_frames, true_behavior, pred_behavior, confidence, prob_<behavior>...`)**
- **Implementar dois scripts isolados (um para LSTM/GRU e outro para Transformer) salvando apenas `model.state_dict()` em disco e mantendo as predições de validação apenas em memória**
- **Registrar os modelos PyTorch completos via `mlflow.pytorch.log_model()` dentro de `mlflow/mlruns/` no Google Drive e exportar predições em CSV**

## Decision Outcome

Chosen option: "Interface unificada `forward(x, valid_mask)` em `models/behavior_temporal.py`, checkpoints `.pt` autodescritivos em `checkpoints/modulo_b/temporal/` reconstruíveis offline em CPU e predições exportadas em `.parquet` padronizado", because garante comparação experimental estritamente justa entre recorrente e Transformer sob o mesmo laço de treino/avaliação, assegura invariância exata ao *padding* em ambas as arquiteturas, cumpre integralmente a segregação de checkpoints da `ADR-0008`, espelha a ergonomia offline em CPU da `ADR-0007` (`RNF05`) e entrega artefatos `.parquet` compactos e tipados (reaproveitando `pyarrow` já presente em `requirements.txt`) prontos para a Issue #11 e o Épico E04.

### Consequences

- Good, because `load_temporal_checkpoint(path, device="cpu")` carrega qualquer modelo (`gru`, `lstm` ou `transformer`) junto com `kinematics_mean`, `kinematics_std`, `window_size`, `window_stride`, `fps` e `class_names` sem precisar de flags externas nem acesso à rede.
- Good, because o uso exclusivo de primitivas nativas de `torch.nn` (`nn.GRU`, `nn.LSTM`, `nn.TransformerEncoder`) elimina novas dependências em `requirements.txt` (`RNF01`, `RNF08`) e garante execução rápida em CPU no CI.
- Good, because a exportação das predições de validação (e futuramente de teste na Issue #11) em `.parquet` com intervalos de quadros (`start_frame_idx`, `end_frame_idx`, `valid_frames`) e probabilidades por comportamento desacopla completamente o treino do Módulo B do agregador de atividade alimentar e do painel Gradio (Issues #10 e #12).
- Bad, because introduz um contrato versionado (`schema_version = "1.0"`) para checkpoints e `.parquet` de predições do Módulo B que deve ser preservado ou versionado explicitamente caso novas arquiteturas temporais sejam adicionadas.
- Bad, because `pack_padded_sequence` em RNNs exige que toda sequência do lote tenha pelo menos `1` quadro válido (`valid_mask.any(dim=1)`), impondo validação explícita na entrada da camada recorrente.
- Follow-up: Cobrir a invariância ao *padding* (`gru`, `lstm`, `transformer`), o roundtrip de `save_temporal_checkpoint()`/`load_temporal_checkpoint()` em CPU, o esquema das colunas de predições `.parquet` e a segregação fora de `mlflow/mlruns/` em `tests/test_behavior_temporal.py`, e reutilizar esse contrato na avaliação final no teste (Issue #11) e no painel (Issues #10/#12).
