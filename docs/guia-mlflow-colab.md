# Guia de Rastreamento e Ambiente Colab — MLflow no Google Drive

Este projeto utiliza **MLflow em modo *file store* (`file://`)** gravado diretamente no Google Drive durante os treinos com GPU no Google Colab, com fallback automático para `./mlruns` em desenvolvimento local. A decisão arquitetural está formalizada na [ADR-0008](../adr/0008-mlflow-file-store-no-google-drive-e-segregacao-de-checkpoints.md).

## Estrutura de Pastas no Google Drive

O provisionamento idempotente da árvore abaixo é feito por `ensure_drive_workspace()` em `train/tracking.py` (executado automaticamente pelo validador de ambiente):

```text
/content/drive/MyDrive/painel-confinamento/
├── dados/          # FBSI + derivado compactado do CVB (5 fps, 640 px)
├── checkpoints/    # Pesos .pt/.pth (fora do MLflow para economizar cota e tempo)
└── mlflow/
    └── mlruns/     # File store do MLflow (métricas, parâmetros, tags e figuras leves)
```

> **Por que *file store* (`file://`) em vez de SQLite?** (`ADR-0008`)
> O sistema de arquivos FUSE do Google Drive no Colab pode travar ou corromper bancos SQLite (`database is locked`). O *file store* em `/content/drive/MyDrive/painel-confinamento/mlflow/mlruns` grava arquivos simples por métrica/parâmetro e persiste os resultados incrementalmente caso a sessão do Colab caia.

## Regras de Uso e Governança (`ADR-0008`)

1. **Usar exclusivamente *file store* (`file://`):** nunca configurar backend SQLite sobre o FUSE do Google Drive.
2. **Segregar checkpoints em `checkpoints/`:** nunca salvar pesos `.pt`/`.pth` como artefato do MLflow; grave os pesos em `checkpoints/` no Drive e registre apenas o caminho ou nome do arquivo nos parâmetros/tags.
3. **Logar métricas por época (nunca por batch):** reduz latência de I/O no Drive e evita gargalos durante o treino.
4. **Respeitar `RNF02` (`split`):** `start_experiment_run()` aceita apenas `split="val"` (tuning e seleção de modelo) ou `split="test"` (avaliação final única).
5. **Callback nativo do `ultralytics`:** configurar via `configure_ultralytics_mlflow()`, que aponta `MLFLOW_TRACKING_URI` e `MLFLOW_EXPERIMENT_NAME` para o *file store* no Drive.

## Validação Automatizada do Ambiente (`train/validate_colab_env.py`)

Antes de iniciar qualquer treino em GPU, execute o validador ponta a ponta para verificar seed (`set_seed()`), GPU CUDA, dependências de `requirements.txt`, árvore de diretórios no Drive, *smoke test* de escrita/leitura no MLflow (`load_runs_dataframe()`) e callback nativo do `ultralytics`:

```bash
python -m train.validate_colab_env
```

Por padrão (modo estrito para Colab), o comando exige GPU CUDA ativa e Google Drive montado em `/content/drive/MyDrive`, retornando código de saída `0` apenas quando todas as checagens são aprovadas. Para validação local ou em CI sem GPU/Drive, utilize `--allow-cpu` com `--local-dir`:

```bash
python -m train.validate_colab_env --allow-cpu --local-dir ./mlruns
```

### Flags da CLI (`python -m train.validate_colab_env`)

| Flag | Padrão | Descrição |
| --- | --- | --- |
| `--seed` | `42` | Seed de reprodutibilidade aplicada via `set_seed()` (`RNF01`). |
| `--allow-cpu` | `False` | Permite execução sem GPU CUDA e sem Google Drive montado (modo local/CI). |
| `--drive-mount` | `/content/drive/MyDrive` | Caminho de montagem do Google Drive. |
| `--project-dirname` | `painel-confinamento` | Nome do diretório do projeto no Google Drive. |
| `--local-dir` | `mlruns` | Diretório local de fallback do MLflow quando fora do Colab. |
| `--requirements` | `requirements.txt` | Caminho para o arquivo `requirements.txt`. |
| `--skip-deps` | `False` | Ignora a checagem de pacotes instalados do `requirements.txt`. |
| `--json-out` | `None` | Caminho opcional para salvar o relatório estruturado em JSON. |
| `--report-out` | `None` | Caminho opcional para salvar o relatório em Markdown. |

## Fluxos de Execução no Google Colab

### Fluxo 1 — Via Google Colab CLI (`colab`)

1. Crie ou conecte-se a uma sessão com runtime GPU (ex.: L4/A100) pela Google Colab CLI (`colab`).
2. Monte o Google Drive na sessão:

```bash
colab drivemount
```

3. No diretório do repositório dentro da sessão, instale as dependências e execute a validação gerando o relatório:

```bash
pip install -r requirements.txt
python -m train.validate_colab_env --report-out docs/report-issue-15.md
```

### Fluxo 2 — Via Notebook Colab

1. Monte o Google Drive na primeira célula do notebook:

```python
from google.colab import drive

drive.mount("/content/drive")
```

2. Clone ou atualize o repositório, instale as dependências e execute o validador:

```bash
!pip install -r requirements.txt
!python -m train.validate_colab_env
```

## Uso nos Scripts de Treino

### 1. Treinos PyTorch / `timm` (Módulo A e modelos temporais do Módulo B)

```python
import mlflow

from train.seed import set_seed
from train.tracking import EXPERIMENT_MODULO_A, start_experiment_run

set_seed(42)

with start_experiment_run(
    EXPERIMENT_MODULO_A,
    run_name="resnet50-ordinal",
    seed=42,
    split="val",
    params={"backbone": "resnet50", "lr": 1e-4, "epochs": 30},
):
    for epoch in range(1, 31):
        # ... loop de treino e validação ...
        mlflow.log_metrics(
            {"val_f1_macro": val_f1, "val_mae_ordinal": val_mae},
            step=epoch,
        )
```

### 2. Fine-tuning de YOLO com `ultralytics` (Módulo B)

```python
from ultralytics import YOLO

from train.tracking import EXPERIMENT_MODULO_B, configure_ultralytics_mlflow

configure_ultralytics_mlflow(experiment_name=EXPERIMENT_MODULO_B)

model = YOLO("yolo11n.pt")
model.train(data="cvb.yaml", epochs=50, imgsz=640)
```

## Gerar Tabelas Comparativas para o Relatório

Não é necessário subir a interface web do MLflow para analisar os resultados. Você pode consultar as *runs* diretamente como `DataFrame`:

```python
from train.tracking import EXPERIMENT_MODULO_A, load_runs_dataframe

df = load_runs_dataframe(EXPERIMENT_MODULO_A)
print(df[["tags.mlflow.runName", "tags.split", "metrics.val_f1_macro", "metrics.val_mae_ordinal"]])
```

Se quiser abrir a UI visual do MLflow localmente na sua máquina, baixe a pasta `mlruns/` do Google Drive e execute:

```bash
mlflow ui --backend-store-uri file:./mlruns
```
