# ADR-0003: Versionar splits em arquivos CSV separados por conjunto em data/splits/

- Status: proposed
- Date: 2026-11-27
- Supersedes: none

## Context and Problem Statement

Os requisitos `RNF01` e `RNF02` exigem que todas as etapas posteriores do projeto — pré-processamento local do CVB (US02), treino do Módulo A (E02), treino do Módulo B (E03), montagem do dia simulado (E04) e avaliação final única no teste (E05) — consumam exatamente as mesmas divisões de treino, validação e teste, executando tanto em Windows (local) quanto em Linux (Google Colab), sem versionar os 14,8 GB de arquivos brutos de `dados/`.

## Considered Options

- Seis arquivos CSV versionados em `data/splits/` (`{fbsi,cvb}_{train,val,test}.csv`) com caminhos relativos POSIX, ordenação determinística, quebras de linha LF e manifesto `splits_metadata.json` com hashes SHA-256
- Um único arquivo CSV consolidado por dataset com coluna `split`
- Arquivos Parquet versionados em `data/splits/`

## Decision Outcome

Chosen option: "Seis arquivos CSV versionados em `data/splits/` (`{fbsi,cvb}_{train,val,test}.csv`) com caminhos relativos POSIX, ordenação determinística, quebras de linha LF e manifesto `splits_metadata.json`", because isola fisicamente o conjunto de teste dos conjuntos de treino/validação, permite inspeção direta em PRs no GitHub, funciona de forma idêntica em Windows e Google Colab e não exige novas dependências em `requirements.txt`.

### Consequences

- Good, because reduz o risco de leitura acidental do conjunto de teste durante tuning (`RNF02`) e permite que testes automatizados em CI validem vazamento zero sem baixar `dados/`.
- Good, because caminhos relativos POSIX + `lineterminator="\n"` garantem arquivos idênticos byte a byte entre Windows e Linux.
- Bad, because altera ligeiramente o número de arquivos gerenciados em `data/splits/` (7 arquivos pequenos em vez de 2) e exige que consumidores resolvam caminhos relativos a partir do diretório raiz local do dataset (`dados/` ou `/content/...` no Colab).
- Follow-up: Todo script de pré-processamento, treino e avaliação (US02, E02, E03, E04, E05) deve carregar splits exclusivamente via `load_fbsi_split()` e `load_cvb_split()` de `data/splits.py`.
