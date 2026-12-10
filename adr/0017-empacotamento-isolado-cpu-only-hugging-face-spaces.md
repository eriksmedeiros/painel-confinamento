# ADR-0017: Adotar empacotamento isolado e CPU-only para Hugging Face Spaces via `deploy/build_hf_space.py`

- Status: proposed
- Date: 2026-12-09
- Supersedes: none

## Context and Problem Statement

A Issue #11 (`US10` / `RNF05`) exige publicar o Painel Diário do Confinamento em ambiente de CPU gratuita no Hugging Face Spaces consumindo exclusivamente os resultados pré-computados do conjunto de teste (`frozen_test_predictions`, `ADR-0015`). Contudo, o repositório principal possui duas incompatibilidades estruturais com o espelhamento direto para o Hugging Face Spaces: (1) o `requirements.txt` raiz declara dependências pesadas de treino e GPU (`torch>=2.5`, `torchvision`, `timm`, `ultralytics`, `mlflow`, `pytest`, `ruff`), que aumentariam drasticamente o tempo de build e consumo de disco/RAM no container gratuito de CPU; e (2) o Hugging Face Spaces exige frontmatter YAML (`sdk: gradio`, `app_file`, `python_version`) no `README.md` raiz do Space, conflitando com o `README.md` técnico/acadêmico do repositório GitHub.

## Considered Options

- **Criar um construtor e verificador determinístico (`deploy/build_hf_space.py`) que monta um diretório autocontido (ex.: `dist/hf_space/`, ignorado pelo `.gitignore`) contendo `README.md` com frontmatter YAML do Spaces, `requirements.txt` mínimo de CPU (`gradio`, `numpy`, `pandas`, `pyarrow` — sem `torch`/`torchvision`/`timm`/`ultralytics`/`mlflow`), `app.py` raiz, subconjunto mínimo (`app/`, `models/__init__.py`, `models/bunk_action.py`, `data/splits/{fbsi_test.csv,cvb_test.csv}`, `outputs/panel_test_bundle/`) e verificação automatizada exigindo `data_origin == "frozen_test_predictions"`, zero imports pesados e banner `RNF06`**
- **Espelhar o repositório GitHub inteiro diretamente no Hugging Face Spaces adicionando frontmatter YAML ao `README.md` raiz e instalando o `requirements.txt` completo no Space**
- **Adotar `sdk: docker` com `Dockerfile` customizado no repositório raiz para filtrar dependências manualmente durante o build do Space**

## Decision Outcome

Chosen option: "Criar um construtor e verificador determinístico (`deploy/build_hf_space.py`) que monta um diretório autocontido (ex.: `dist/hf_space/`) contendo `README.md` com frontmatter YAML do Spaces, `requirements.txt` mínimo de CPU (`gradio`, `numpy`, `pandas`, `pyarrow`), `app.py` raiz, subconjunto mínimo de runtime + `outputs/panel_test_bundle/` e verificação automatizada de CPU/RNF05/RNF06", because preserva integralmente o `README.md` e o `requirements.txt` de reprodutibilidade completa no GitHub (`RNF01`), reduz o artefato publicado no Hugging Face Spaces a poucos arquivos (~300 KB) com build rápido e previsível em CPU gratuita (`RNF05`), impede publicação acidental em modo `demo_test_metadata` ou com import inadvertido de PyTorch, e evita a sobrecarga operacional de manter um container Docker customizado.

### Consequences

- Good, because o Space no Hugging Face instala apenas 4 bibliotecas leves de runtime CPU (`gradio`, `numpy`, `pandas`, `pyarrow`), garantindo inicialização rápida e estabilidade no tier gratuito (`RNF05`).
- Good, because o `README.md` acadêmico do GitHub permanece limpo sem frontmatter YAML proprietário do Hugging Face, enquanto o Space exibe seu próprio `README.md` configurado corretamente para `sdk: gradio` e `python_version: "3.11"`.
- Good, because a verificação automatizada (`verify_hf_space_bundle()`) testa em CI o exatamente mesmo artefato que será publicado, bloqueando regressões de import (`torch`/`timm`/`ultralytics`/`mlflow`), ausência do aviso `RNF06` ou fallback acidental para `demo_test_metadata`.
- Bad, because alterações futuras em `app/` ou `outputs/panel_test_bundle/` exigem reexecutar `python -m deploy.build_hf_space --verify` e republicar o diretório gerado no Space.
- Follow-up: Implementar `deploy/build_hf_space.py` e cobrir geração, validação do frontmatter YAML, lista restrita de dependências em `requirements.txt`, bloqueio sem `panel_test_bundle` real e verificação isolada em CPU em `tests/test_hf_space_deploy.py`.
