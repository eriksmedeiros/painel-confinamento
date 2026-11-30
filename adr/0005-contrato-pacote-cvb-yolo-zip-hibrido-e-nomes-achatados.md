# ADR-0005: Adotar layout YOLO achatado (`<clip_id>__<frame_stem>`) e pacote único `.zip` híbrido para o derivado CVB

- Status: proposed
- Date: 2026-11-29
- Supersedes: none

## Context and Problem Statement

O dataset CVB derivado (5 fps, lado maior `640` px em JPEG, estimado em ~1,82 GB para ~37.638 quadros dos 502 clipes) é gerado localmente em Windows (`data/preprocess_cvb.py`), enviado ao Google Drive e descompactado no disco local de sessões Linux do Google Colab para treino do YOLO na E03 (`RNF03`, `RNF04`). Todos os 502 clipes repetem os mesmos nomes de arquivo de quadro (`img_00001.jpg`..`img_00450.jpg`), e os treinamentos no Colab precisam consumir os splits exatos da Issue #3 (`ADR-0002`, `ADR-0003`) sem gargalo de I/O ou incompatibilidade de caminhos entre Windows e Linux.

## Considered Options

- Layout canônico `ultralytics` achatado por split (`images/{train,val,test}/<clip_id>__<frame_stem>.jpg`, `labels/{train,val,test}/<clip_id>__<frame_stem>.txt`, `data.yaml` com caminhos POSIX relativos e `preprocessing_manifest.json`) empacotado em arquivo único `.zip` híbrido (`ZIP_STORED` para `.jpg` + `ZIP_DEFLATED` para `.txt`/`.yaml`/`.json`)
- Layout com subdiretórios aninhados por clipe (`images/<split>/<clip_id>/img_00001.jpg`) empacotado em `.tar.gz` com compressão gzip total
- Arquivo `.tar` sem compressão com nomes numéricos sequenciais (`000001.jpg`)

## Decision Outcome

Chosen option: "Layout canônico `ultralytics` achatado por split (`images/{train,val,test}/<clip_id>__<frame_stem>.jpg`, `labels/{train,val,test}/<clip_id>__<frame_stem>.txt`, `data.yaml` com caminhos POSIX relativos e `preprocessing_manifest.json`) empacotado em arquivo único `.zip` híbrido (`ZIP_STORED` para `.jpg` + `ZIP_DEFLATED` para `.txt`/`.yaml`/`.json`)", because elimina colisões de nomes preservando o rastreio direto de `clip_id` e `frame_stem`, evita desperdício de CPU tentando recomprimir JPEGs já comprimidos e oferece extração rápida e universal tanto no Windows quanto no Google Colab (`unzip -q`) usando apenas a biblioteca padrão Python (`zipfile`).

### Consequences

- Good, because qualquer consumidor na E03 (US06) consegue extrair `clip_id` e `frame_stem` diretamente do nome do arquivo via `stem.rsplit("__", 1)` e passar `data.yaml` diretamente ao `ultralytics` sem reescrever caminhos absolutos.
- Good, because `ZIP_STORED` nos JPEGs acelera drasticamente a geração local e a descompactação no Colab enquanto `ZIP_DEFLATED` comprime os ~37.638 arquivos `.txt` e permite leitura aleatória de `preprocessing_manifest.json` sem descompactar o pacote inteiro.
- Good, because não adiciona nenhuma dependência externa ao `requirements.txt` (`RNF01`).
- Bad, because concentra ~26.000 arquivos no diretório `images/train/` (e igualmente em `labels/train/`), o que pode ser mais lento em listagens manuais via interface gráfica, embora seja padrão e eficiente no filesystem local do Colab (`/content/`).
- Follow-up: Os scripts de fine-tuning e extração de features do Módulo B (E03 / US06) devem descompactar o `.zip` diretamente no disco local do Colab (`/content/`) e consumir `data.yaml` e a convenção `<clip_id>__<frame_stem>`.
