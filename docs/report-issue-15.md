# Relatório de Validação do Ambiente Colab GPU e MLflow

- **Status geral:** APROVADO
- **Seed:** `42`
- **Modo CPU permitido (`--allow-cpu`):** `False`

## 1. GPU e PyTorch

- **Status:** OK
- **PyTorch:** `2.14.1+cu130`
- **CUDA disponível:** `True`
- **Versão CUDA:** `13.0`
- **GPU:** `Tesla T4`
- **VRAM (GB):** `14.56`

## 2. Dependências (`requirements.txt`)

- **Status:** OK
- **Instaladas:** 12
- **Ausentes:** nenhuma

## 3. Workspace (Google Drive / Local)

- **Status:** OK
- **Modo:** `drive`
- **root:** `/content/drive/MyDrive/painel-confinamento`
- **dados:** `/content/drive/MyDrive/painel-confinamento/dados`
- **checkpoints:** `/content/drive/MyDrive/painel-confinamento/checkpoints`
- **mlruns:** `/content/drive/MyDrive/painel-confinamento/mlflow/mlruns`

## 4. Smoke Test MLflow

- **Status:** OK
- **Experimento:** `modulo-a-cocho`
- **Tracking URI:** `file:///content/drive/MyDrive/painel-confinamento/mlflow/mlruns`
- **Run ID:** `e80cbdef7fbf47adb44948e92f6e157f`
- **Runs encontradas:** `1`

## 5. Integração Ultralytics + MLflow

- **Status:** OK
- **Experimento:** `modulo-b-curral`
- **Tracking URI:** `file:///content/drive/MyDrive/painel-confinamento/mlflow/mlruns`
- **Ultralytics instalado:** `True`
- **Callback MLflow ativo (`SETTINGS['mlflow']`):** `True`
