# ADR-0008: Adotar MLflow em modo *file store* (`file://`) no Google Drive com segregação de checkpoints e callback nativo do Ultralytics

- Status: proposed
- Date: 2026-12-05
- Supersedes: none

## Context and Problem Statement

Os treinos com GPU dos Módulos A (`timm`, classificação/regressão ordinal de cocho no FBSI) e B (`ultralytics` YOLO e modelos temporais no CVB) executam em sessões efêmeras do Google Colab (Google AI Pro, L4/A100), sujeitas a desconexões por inatividade ou limite de tempo (`RNF01`, `RNF03`, `RNF04`). É necessário persistir parâmetros, tags de reprodutibilidade (`seed`, `split`, `git_commit`, `environment`) e métricas de forma incremental no Google Drive montado em `/content/drive/MyDrive`, evitando falhas de travamento/corrupção do sistema de arquivos FUSE do Drive e sem introduzir infraestrutura remota ou custos extras.

## Considered Options

- **MLflow em modo *file store* (`file://`) no Google Drive (`/content/drive/MyDrive/painel-confinamento/mlflow/mlruns`)** com fallback local `./mlruns`, segregação obrigatória de pesos `.pt`/`.pth` em `checkpoints/`, registro de métricas por época (nunca por batch), restrição de `split` a `{"val", "test"}` e integração via variáveis de ambiente para o callback nativo do `ultralytics` (`MLFLOW_TRACKING_URI` / `MLFLOW_EXPERIMENT_NAME`).
- **MLflow com backend SQLite no Google Drive (`sqlite:///content/drive/.../mlflow.db`)** gravando metadados e artefatos no mesmo banco no FUSE do Drive.
- **Servidor remoto de MLflow (HTTP/REST) ou serviço SaaS externo** (ex.: Dagshub / servidor dedicado) armazenando métricas e pesos na nuvem.

## Decision Outcome

Chosen option: "MLflow em modo *file store* (`file://`) no Google Drive (`/content/drive/MyDrive/painel-confinamento/mlflow/mlruns`) com fallback local `./mlruns`, segregação obrigatória de pesos `.pt`/`.pth` em `checkpoints/`, registro de métricas por época (nunca por batch), restrição de `split` a `{"val", "test"}` e integração via variáveis de ambiente para o callback nativo do `ultralytics`", because grava arquivos simples e independentes por métrica/parâmetro no Drive (evitando `database is locked` e corrupção de SQLite sobre FUSE), persiste resultados incrementalmente contra quedas de sessão do Colab, dispensa credenciais e servidores externos (`RNF03`), evita inchaço de I/O mantendo pesos `.pt`/`.pth` fora de `mlruns/` e reutiliza o callback nativo do `ultralytics` sem reimplementação.

### Consequences

- Good, because métricas, parâmetros e tags de cada época sobrevivem automaticamente a quedas de sessão do Google Colab e podem ser consultados como `DataFrame` via `load_runs_dataframe()` sem subir interface web.
- Good, because elimina completamente erros de lock/corrupção de SQLite no FUSE do Google Drive e não exige provisionar nem manter servidor de tracking externo.
- Good, because a segregação de pesos `.pt`/`.pth` em `checkpoints/` (já adotada na `ADR-0007`) mantém o diretório `mlflow/mlruns/` leve e facilita limpeza seletiva de modelos intermediários.
- Good, because a validação explícita de `split in {"val", "test"}` em `start_experiment_run()` reforça no código o rigor experimental da `RNF02`.
- Bad, because o *file store* não oferece concorrência transacional para múltiplos workers escrevendo simultaneamente no mesmo experimento (aceitável neste projeto, que executa um treino por vez no Colab) e possui latência de I/O perceptível caso métricas sejam logadas por batch.
- Follow-up: Todo script de treino (Módulo A e Módulo B) e o validador `train/validate_colab_env.py` devem provisionar `/content/drive/MyDrive/painel-confinamento/{dados,checkpoints,mlflow/mlruns}`, registrar métricas apenas por época e utilizar `train/tracking.py` (`start_experiment_run` / `configure_ultralytics_mlflow`).
