# ADR-0015: Formalizar contrato versionado *test-only* do dia simulado (`frozen_test_predictions` vs. `demo_test_metadata`), runtime CPU sem PyTorch e aviso obrigatório `RNF06`

- Status: proposed
- Date: 2026-12-09
- Supersedes: none

## Context and Problem Statement

O requisito `RF08` (Issue #12 / `US08`) determina que o painel monte um "dia simulado" por lote usando exclusivamente amostras reservadas do conjunto de teste (fotos FBSI + clipes CVB) e rode de forma leve em CPU (`RNF05`, futuro deploy gratuito no Hugging Face Spaces). Ao mesmo tempo, `RNF02` e a divisão de épicos/issues determinam que a avaliação final única dos checkpoints congelados dos Módulos A e B sobre o conjunto `test` pertença à Issue #11 (`US10`), que depende do painel entregue na Issue #12. Adicionalmente, a inspeção do repositório mostrou que `data/splits.py` importa `train/seed.py`, que importa `torch` no topo do módulo — acoplando inadvertidamente qualquer consumidor de `data.splits` ao PyTorch em tempo de execução.

## Considered Options

- **Definir um contrato versionado (`schema_version = "1.0"`) em `app/simulated_day.py` que valida 100% dos `name_id` e `clip_id` lendo diretamente `data/splits/fbsi_test.csv` (`227`) e `data/splits/cvb_test.csv` (`76`) sem importar `torch`, suportando comutação sem alteração de código entre `data_origin = "frozen_test_predictions"` (CSV `ADR-0007` + `.parquet` `ADR-0013` gerados uma única vez na Issue #11) e `data_origin = "demo_test_metadata"` (pacote pré-avaliação determinístico derivado exclusivamente dos CSVs de teste sem executar checkpoints `.pt`), acompanhado de banner permanente e obrigatório (`RNF06`) no topo do painel Gradio**
- **Antecipar a execução dos checkpoints congelados (Módulo A `multiclass` + Módulo B `lstm`) sobre o split `test` já na Issue #12 e embutir os arquivos reais de predição no repositório antes da Issue #11**
- **Montar o painel da Issue #12 sobre amostras sintéticas com IDs fictícios ou sobre o split `val`, alterando depois o código para o split `test` na Issue #11**

## Decision Outcome

Chosen option: "Definir um contrato versionado (`schema_version = "1.0"`) em `app/simulated_day.py` que valida 100% dos `name_id` e `clip_id` diretamente contra `data/splits/fbsi_test.csv` e `data/splits/cvb_test.csv` sem importar `torch`, suportando `frozen_test_predictions` e `demo_test_metadata`, com banner permanente `RNF06` no topo do painel Gradio", because preserva integralmente a invariante `RNF02` (modelos congelados só tocam o `test` uma única vez na Issue #11), elimina qualquer dependência de PyTorch/`timm`/Ultralytics no runtime CPU do painel (`RNF05`), impede vazamento acidental de `train`/`val` por validação estrita de pertença ao split `test` (`RF08`), permite plug-and-play imediato das predições reais na Issue #11 e garante transparência absoluta sobre simulação, diferença de domínio (Brasil/confinamento vs. Austrália/pasto) e origem ativa dos dados (`RNF06`).

### Consequences

- Good, because o painel da Issue #12 carrega ponta a ponta em CPU com inicialização instantânea usando apenas `gradio`, `pandas`, `numpy` e `pyarrow`, estando pronto para o deploy em CPU gratuita no Hugging Face Spaces na Issue #11.
- Good, because qualquer tentativa de injetar amostras de `train`, `val` ou IDs desconhecidos é bloqueada com `ValueError`, garantindo rastreabilidade auditável de cada trato (`name_id`) e hora (`clip_id`) ao conjunto de teste congelado (`ADR-0003`).
- Good, because na Issue #11 basta fornecer o CSV do Módulo A (`ADR-0007`) e o `.parquet` do Módulo B (`ADR-0013`) gerados na avaliação final única do `test` para o painel comutar automaticamente para `frozen_test_predictions` sem alterar código.
- Bad, because manter a leitura leve de `data/splits/*_test.csv` em `app/simulated_day.py` separada de `data/splits.py` (para evitar `import torch` via `train/seed.py`) exige teste automatizado de paridade exata contra `load_fbsi_split("test")` e `load_cvb_split("test")`.
- Bad, because até a conclusão da Issue #11, o painel exibido por padrão opera em modo `demo_test_metadata` (sem escores/comportamentos inferidos pelos checkpoints treinados), exigindo rotulagem destacada no banner para não ser confundido com métricas finais dos modelos.
- Follow-up: Cobrir a validação estrita *test-only* (rejeição de `train`/`val`), paridade com `data.splits`, ausência de import de `torch`/`timm`/`ultralytics` em `app.*`, ambos os modos (`demo_test_metadata` e `frozen_test_predictions`) e a presença do aviso `RNF06` em `tests/test_simulated_day_dashboard.py`, e plugar os artefatos congelados de teste na Issue #11 (`US10`).
