# Report da Issue #4 — Pré-processamento Local do CVB para YOLO (US02 / E01)

> Resumo executivo para acompanhamento acadêmico sobre o que foi implementado, principais resultados, validações e decisões documentadas ao concluir a Issue #4.

---

## 1. O que foi feito

Implementamos o pipeline determinístico de pré-processamento local do dataset **CVB** em passada única ([data/preprocess_cvb.py](../data/preprocess_cvb.py)), consumindo exclusivamente os splits congelados da Issue #3 em [data/splits/](../data/splits/) (`cvb_train.csv`, `cvb_val.csv` e `cvb_test.csv`, `seed = 42`):

- **Subamostragem e redimensionamento:** Extração uniforme a **5 fps** (`stride = 6` sobre os `30 fps` originais) e redimensionamento proporcional com lado maior de **`640` px** (`1920×1080` → `640×360`), salvos em **JPEG (qualidade `85`)**.
- **Conversão COCO → YOLO:** Mapeamento de todas as caixas para classe única **`0: cow`** com coordenadas normalizadas em `[0, 1]`, preservando anotações `hidden`, aplicando *clamping* determinístico nas bordas da imagem e gerando `.txt` vazio para quadros sem anotações ([ADR-0004](../adr/0004-politica-conversao-cvb-para-yolo-com-clamping-e-hidden.md)).
- **Layout achatado e empacotamento híbrido:** Organização no padrão `ultralytics` (`images/{train,val,test}/<clip_id>__<frame_stem>.jpg`, `labels/{train,val,test}/<clip_id>__<frame_stem>.txt`), geração de `data.yaml` (caminhos POSIX relativos) e `preprocessing_manifest.json`, e empacotamento em arquivo único `.zip` híbrido (`ZIP_STORED` para `.jpg` e `ZIP_DEFLATED` para `.txt`, `data.yaml` e `preprocessing_manifest.json`) ([ADR-0005](../adr/0005-contrato-pacote-cvb-yolo-zip-hibrido-e-nomes-achatados.md)).
- **Salvaguarda de contingência e testes:** Implementamos a seleção estratificada de contingência (~250 clipes) para fallback operacional caso o pacote ultrapassasse o teto de `15.000.000.000` bytes (`15 GB`), além de validação completa da árvore e do `.zip` (`validate_yolo_dataset()`) e suíte automatizada em [tests/test_preprocess_cvb.py](../tests/test_preprocess_cvb.py) (**150 testes** específicos do CVB; **234 testes passando** no `pytest`, 100% independentes de `dados/`).

---

## 2. Principais resultados e descobertas

### Contagens por split e totais (`preprocessing_manifest.json`)

| Split | Clipes | Quadros brutos | Quadros 5 fps (`stride = 6`) | Caixas YOLO (`0: cow`) | Caixas *clamped* | Caixas degeneradas descartadas | Quadros vazios (`.txt` vazio) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | `351` | `157.911` | `26.319` | `137.324` | `8` | `0` | `3.100` |
| `val` | `75` | `33.720` | `5.621` | `26.575` | `0` | `0` | `730` |
| `test` | `76` | `34.198` | `5.700` | `30.138` | `1` | `0` | `700` |
| **Total** | **`502`** | **`225.829`** | **`37.640`** | **`194.037`** | **`9`** | **`0`** | **`4.530`** |

Distribuição de clipes por `beh_code` preservada nos splits (`beh_code_counts`):

- **`train` (`351`):** `beh1`: `50`, `beh2`: `45`, `beh3`: `47`, `beh4`: `49`, `beh5`: `39`, `beh6`: `48`, `beh7`: `47`, `beh8`: `21`, `beh9`: `5`.
- **`val` (`75`):** `beh1`: `10`, `beh2`: `10`, `beh3`: `10`, `beh4`: `10`, `beh5`: `9`, `beh6`: `10`, `beh7`: `10`, `beh8`: `5`, `beh9`: `1`.
- **`test` (`76`):** `beh1`: `11`, `beh2`: `10`, `beh3`: `10`, `beh4`: `11`, `beh5`: `8`, `beh6`: `11`, `beh7`: `10`, `beh8`: `4`, `beh9`: `1`.

### Pacote derivado, integridade e contingência

- **Artefato gerado (ignorado pelo Git):** `dados/derived/cvb_yolo_5fps_640.zip` (derivado em `dados/derived/cvb_yolo_5fps_640/`).
- **Tamanho final:** `1.813.452.265` bytes (`1.729,44 MiB` / `1,81 GB` decimais) — redução de **~88,2%** em relação aos `15.308.497.750` bytes (`14,26 GiB`) do `dados/CVB_dataset` bruto, bem abaixo do teto de `15.000.000.000` bytes (`15 GB`).
- **SHA-256:** `c26b94295a780e0058ce9d36c2b457bac2cfc3a197263eab4506ef5211ce26a6`.
- **Status da contingência:** `contingency_applied: false` — todos os **502 clipes** foram mantidos integralmente; o modo de contingência estratificada (~250 clipes) foi implementado e validado em CI apenas como salvaguarda operacional e de reprodutibilidade.
- **Validação e auditoria:**
  - `validate_yolo_dataset()` aprovado (`valid: true`): CRC-32 completo via `testzip()`, paridade estrita 1:1 entre imagens e labels, todas as coordenadas em `[0, 1]`, zero sobreposição de `clip_id` entre `train`/`val`/`test` e contrato híbrido do `.zip` verificado.
  - Qualidade de código e testes: `ruff check .` e `ruff format --check .` limpos; `pytest` com **`234` testes passando** (`150` em [tests/test_preprocess_cvb.py](../tests/test_preprocess_cvb.py), sem depender de `dados/`).
  - Auditoria Git: `git status --short` e `git ls-files dados/` confirmam **zero** arquivos brutos ou derivados sob `dados/` rastreados ou staged.

---

## 3. Decisões e pontos de atenção

1. **Caixas `hidden` e *clamping* de borda ([ADR-0004](../adr/0004-politica-conversao-cvb-para-yolo-com-clamping-e-hidden.md)):** As `9` caixas nos quadros amostrados a 5 fps que ultrapassavam levemente os limites da imagem receberam *clamping* determinístico para `[0, 1]` (`0` caixas degeneradas descartadas). As anotações `hidden` foram mantidas como `0: cow` para proteger o *recall* do detector, exigindo filtragem específica de comportamento apenas na modelagem temporal (US07).
2. **Nomes achatados e `.zip` híbrido ([ADR-0005](../adr/0005-contrato-pacote-cvb-yolo-zip-hibrido-e-nomes-achatados.md)):** A convenção `<clip_id>__<frame_stem>` evita colisões entre os 502 clipes e permite extrair `clip_id` diretamente no pós-processamento, mantendo `data.yaml` pronto para consumo imediato pelo `ultralytics` no Google Colab.
3. **Cortes da mesma sessão de gravação ([ADR-0002](../adr/0002-divisao-cvb-por-clipe-estratificada-por-beh-code.md)):** Permanece a ressalva metodológica registrada na Issue #3 de que clipes distintos extraídos da mesma sessão GoPro podem ocorrer em conjuntos diferentes, sem vazamento de quadros de um mesmo `clip_id`.

---

## 4. Próximo passo

Realizar o upload do pacote validado `dados/derived/cvb_yolo_5fps_640.zip` (`1,81 GB`, SHA-256 `c26b94295a780e0058ce9d36c2b457bac2cfc3a197263eab4506ef5211ce26a6`) para o Google Drive (`/content/drive/MyDrive/painel-confinamento/dados/`) e descompactá-lo no disco local do Google Colab (`/content/cvb_yolo`) para iniciar o treinamento e extração de features do Módulo B (**E03 / US06**).
