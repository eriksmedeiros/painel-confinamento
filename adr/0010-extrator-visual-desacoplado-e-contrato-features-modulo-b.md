# ADR-0010: Adotar extrator visual `timm` desacoplado e contrato `.npy`/`.parquet` por split para features do Módulo B

- Status: proposed
- Date: 2026-12-08
- Supersedes: none

## Context and Problem Statement

A Issue #8 (`US06`, `RNF03`, `RNF04`) precisa extrair uma única vez representações visuais, caixas delimitadoras e metadados de comportamento de todos os splits (`train`, `val` e `test`) do dataset CVB a `5 fps` (`37.640` quadros e `194.037` anotações em `502` clipes) para que os modelos temporais da Issue #9 (`US07` — LSTM/GRU e Transformer temporal) e a avaliação final da Issue #11 (`US10`) treinem e avaliem em minutos sem reprocessar vídeo.

O derivado YOLO gerado na Issue #4 (`cvb_yolo_5fps_640.zip`, `ADR-0005`) contém apenas imagens `640×360` e rótulos de detecção `0: cow` (`0 cx cy w h`), sem `attributes.track_id` nem `attributes.behavior` dos JSONs originais (`358 MB` a `30 fps`). Além disso, o armazenamento no Google Drive (FUSE) penaliza milhares de arquivos pequenos, e a extração precisa manter exatamente o mesmo contrato tanto em rastreamento individual quanto no plano de contingência por quadro (`RF04`).

## Considered Options

- **Extrator CNN congelado via `timm` (`resnet18`, `512-d`, `float16`) sobre recortes com *padding* contextual de `10%`, persistido em 7 arquivos globais (`{train,val,test}_features.npy`, `{train,val,test}_tracks.parquet` e `extraction_manifest.json`), alimentado por um índice GT compacto (`cvb_gt_5fps.parquet`, ~5 MB) gerado localmente sem reempacotar o `.zip` da Issue #4**
- **Extração via RoIAlign nos mapas internos P3/P4/P5 do detector YOLO (`ultralytics`), salvando um arquivo `.npy` por clipe (`502` arquivos) e subindo os `358 MB` de JSONs COCO originais para o Drive**
- **Extrator pesado (`resnet50` `2048-d` ou ViT/DINOv2) serializando embeddings em listas aninhadas dentro do `.parquet`**

## Decision Outcome

Chosen option: "Extrator CNN congelado via `timm` (`resnet18`, `512-d`, `float16`) sobre recortes com *padding* contextual de `10%`, persistido em 7 arquivos globais (`{train,val,test}_features.npy`, `{train,val,test}_tracks.parquet` e `extraction_manifest.json`), alimentado por um índice GT compacto (`cvb_gt_5fps.parquet`, ~5 MB) gerado localmente sem reempacotar o `.zip` da Issue #4", because desacopla a representação visual de *hooks* internos frágeis do `ultralytics`, preserva exatamente a mesma dimensão (`D = 512`) nos modos rastreado (`bytetrack`/`native`) e contingência (`frame_fallback`), mantém o volume total extraído compacto (~210 MB para todos os 502 clipes com leitura via `mmap_mode="r"`), evita re-upload de `1,81 GB` do `.zip` já validado (`ADR-0005`) e atende literalmente à `RNF04`.

### Consequences

- Good, because os modelos temporais da Issue #9 carregam `train`/`val` em poucos segundos a partir de 2 arquivos por split (`<split>_features.npy` + `<split>_tracks.parquet`), com acesso direto a embeddings visuais (`float16`), geometria normalizada (`cx, cy, w, h, conf`) e rótulos `gt_behavior`.
- Good, because o índice `cvb_gt_5fps.parquet` (~5 MB) reaproveita `stride = 6` e *clamping* da `ADR-0004` sem invalidar o SHA-256 de `cvb_yolo_5fps_640.zip` nem subir `358 MB` de JSONs a `30 fps`.
- Good, because o extrator `timm` roda de forma determinística em CI com `pretrained=False` sobre imagens sintéticas, sem depender de GPU ou rede.
- Bad, because introduz `pyarrow` como dependência explícita em `requirements.txt` (e no CI) para leitura/escrita determinística de arquivos `.parquet` via `pandas`.
- Bad, because requer duas passadas de rede neural na extração (detector YOLO + backbone `resnet18` nos recortes), embora o custo total permaneça em poucos minutos na GPU do Colab (`RNF03`).
- Follow-up: Declarar `pyarrow` em `requirements.txt`, validar paridade `features.shape[0] == len(tracks)`, finitude dos embeddings e isolamento de splits via `validate_extracted_features()` em `tests/test_cvb_tracking_features.py`, e consumir esse contrato versionado (`schema_version = "1.0"`) nas Issues #9, #11 e #12.
