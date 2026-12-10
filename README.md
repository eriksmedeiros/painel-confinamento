# Painel Diário do Confinamento

> Protótipo acadêmico de visão computacional e aprendizado profundo que consolida fotos de cocho (escala SDSU — Módulo A) e vídeos de comportamento bovino (Módulo B) em um painel diário simulado com alertas determinísticos de manejo.

**Demo Pública Online (Hugging Face Spaces — modo `frozen_test_predictions`):**
- **Página do Space:** [https://huggingface.co/spaces/deverik/painel-diario-confinamento](https://huggingface.co/spaces/deverik/painel-diario-confinamento)
- **Painel Interativo Direto:** [https://deverik-painel-diario-confinamento.static.hf.space](https://deverik-painel-diario-confinamento.static.hf.space)

> **Nota sobre a hospedagem pública:** Em 2026, o Hugging Face Spaces passou a exigir assinatura PRO para `sdk: gradio` em `cpu-basic`. Por isso, a demo pública gratuita utiliza o bundle estático equivalente gerado por `deploy/build_hf_space.py --sdk static` sobre as mesmas predições congeladas de teste, enquanto o aplicativo Gradio completo em CPU (`app/dashboard.py`) permanece 100% funcional para execução local (`python -m app.dashboard`) ou em ambiente Gradio dedicado.
>
> **Datasets não versionados:** As bases brutas (FBSI e CVB) não são versionadas neste repositório (`dados/` está no `.gitignore`).

---

## Arquitetura do Sistema

- **Módulo A — Cocho (`models/bunk_score.py`, `models/bunk_action.py`):** Classificação da sobra de ração em 6 escores da escala SDSU (`0.0`, `0.5`, `1.0`, `2.0`, `3.0`, `4.0`) com backbone CNN (`resnet50`) comparando abordagem `multiclass` vs. regressão ordinal (`CORAL`), e tradução determinística para ação de ajuste (`aumentar`, `manter`, `reduzir`) alinhada ao FBSI oficial (`ADR-0009`).
- **Módulo B — Curral (`models/cattle_tracker.py`, `models/behavior_temporal.py`):** Detecção de bovinos por quadro (`yolo11n` treinado a `5 fps`), rastreamento intra-clipe (`ByteTrack` com fallback por quadro, `ADR-0011`), extração visual (`resnet18` `512-d`) + cinemática (`9-d`) e classificação temporal comparando arquiteturas recorrentes (`GRU`, `LSTM`) e `Transformer` (`ADR-0012`, `ADR-0013`).
- **Painel Diário e Alertas (`app/alerts.py`, `app/simulated_day.py`, `app/dashboard.py`):** Execução leve **100% em CPU** (sem `torch`, `timm` ou `ultralytics`) que consome o pacote congelado de teste (`outputs/panel_test_bundle/`), agrega comportamento a `5 fps` sem dupla contagem (`ADR-0014`) e avalia três regras determinísticas de alerta (`HIGH_LEFTOVER_LOW_FEEDING`, `CLEAN_BUNK_HIGH_FEEDING`, `CRITICAL_RECURRENT_LEFTOVER`).

---

## Resumo dos Resultados Finais no Conjunto de Teste (`RNF02`)

Os modelos foram selecionados **exclusivamente na validação** (`multiclass` no Módulo A; `lstm` no Módulo B) e avaliados **uma única vez** no conjunto de teste reservado (`seed = 42`, commit `6300ab1`). O relatório completo de auditoria está em [docs/report-issue-11.md](docs/report-issue-11.md).

### Módulo A — Leitura de Cocho SDSU (`data/splits/fbsi_test.csv`, `227` imagens)

| Abordagem (`resnet50`) | Selecionado em `val` | Acurácia (`test`) | F1-macro (`test`) | MAE Ordinal | Acurácia de Ação | Erro Global de Ação | Direção Oposta (`aumentar ↔ reduzir`) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`multiclass`** | **Sim** | **`95,15%`** | **`0.9446`** | **`0.0925`** | **`96,92%`** | **`3,08%`** | `1` |
| `ordinal` (CORAL) | Não | `79,74%` | `0.7648` | `0.2203` | `91,63%` | `8,37%` | **`0`** |

> *Escopo (`RF07`):* A variante ViT no cocho foi explicitamente cortada no escopo de 2 semanas (PRD / `US05`).

### Módulo B — Detecção e Comportamento Bovino (`data/splits/cvb_test.csv`)

- **Detector congelado (`yolo11n`, `5.700` quadros / `30.138` caixas GT em `76` clipes):**
  - `test_mAP50 = 0.8459` | `test_mAP50_95 = 0.5806` | `test_precision = 0.8553` | `test_recall = 0.8556`
- **Classificadores temporais (`67` clipes com janelas válidas, `2.005` janelas `T=25 / stride=10 / 5 fps`):**

| Arquitetura | Selecionado em `val` | `F1-macro` (9 presentes) | `F1-macro` (10 canônicas)* | Acurácia (`test`) | `F1-weighted` | F1 `grazing` (`n=979`) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `gru` | Não | `0.6176` | `0.5558` | `84,49%` | `0.8403` | `0.9397` |
| **`lstm`** | **Sim** | **`0.6555`** | **`0.5900`** | **`86,58%`** | **`0.8603`** | **`0.9551`** |
| `transformer` | Não | `0.6055` | `0.5450` | `85,14%` | `0.8391` | `0.9408` |

> \*`running` possui `support = 0` em `val` e `test` pois todos os 3 clipes da classe no CVB estão alocados em `train` (`ADR-0002`, `ADR-0012`).

---

## Reprodução Ponta a Ponta

### 1. Ambiente Local (Python 3.11+)

```bash
git clone https://github.com/eriksmedeiros/painel-confinamento.git
cd painel-confinamento
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Para reproduzir desde os dados brutos, baixe os datasets oficiais e posicione-os fora do controle do Git em `dados/FBSI_dataset/` e `dados/CVB_dataset/`.

### 2. Auditoria de Dados e Splits Sem Vazamento (`E01`)

Os arquivos congelados em `data/splits/` já estão versionados no repositório. Para auditar os dados locais ou regenerar os splits determinísticos (`seed = 42`):

```bash
python -m data.audit \
  --fbsi-dir dados/FBSI_dataset \
  --cvb-dir dados/CVB_dataset \
  --output docs/auditoria-dados.md

python -m data.splits \
  --fbsi-dir dados/FBSI_dataset \
  --cvb-dir dados/CVB_dataset \
  --output-dir data/splits \
  --seed 42
```

### 3. Pré-processamento Local do CVB (`5 fps`, `640 px`, YOLO) e Índice GT

Gera em passada única o derivado compactado `dados/derived/cvb_yolo_5fps_640.zip` e o índice de ground truth `dados/derived/cvb_gt_5fps.parquet`:

```bash
python -m data.preprocess_cvb \
  --cvb-dir dados/CVB_dataset \
  --splits-dir data/splits \
  --output-dir dados/derived/cvb_yolo_5fps_640 \
  --archive-path dados/derived/cvb_yolo_5fps_640.zip \
  --stride 6 \
  --max-side 640 \
  --jpeg-quality 85 \
  --seed 42

python -m data.cvb_gt_index \
  --cvb-dir dados/CVB_dataset \
  --splits-dir data/splits \
  --output dados/derived/cvb_gt_5fps.parquet \
  --stride 6
```

### 4. Treinamento em GPU no Google Colab + MLflow (`E02` / `E03`)

Com o Google Drive montado em `/content/drive/MyDrive/painel-confinamento` e `cvb_yolo_5fps_640.zip` descompactado em `/content/cvb_yolo`:

```bash
# 4.1 Validar GPU, Drive e MLflow em file store (ADR-0008)
python -m train.validate_colab_env

# 4.2 Módulo A — Treinar resnet50 (multiclass vs. ordinal) e avaliar impacto na ação em val
python -m train.train_bunk_score \
  --fbsi-dir /content/drive/MyDrive/painel-confinamento/dados/FBSI_dataset \
  --mode compare \
  --backbone resnet50 \
  --epochs 30 \
  --batch-size 32 \
  --lr 3e-4 \
  --seed 42 \
  --checkpoints-dir /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a \
  --output-dir /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/eval_issue5

python -m train.evaluate_bunk_action \
  --predictions multiclass=/content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/eval_issue5/val_predictions_multiclass.csv \
                ordinal=/content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/eval_issue5/val_predictions_ordinal.csv \
  --output-dir /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/eval_issue6 \
  --log-mlflow

# 4.3 Módulo B — Fine-tuning YOLO11n + extração ByteTrack/ResNet18 + classificadores temporais
python -m train.train_yolo_cvb \
  --data-yaml /content/cvb_yolo/data.yaml \
  --model yolo11n.pt \
  --epochs 25 \
  --imgsz 640 \
  --batch 32 \
  --patience 8 \
  --workers 4 \
  --seed 42 \
  --eval-split val \
  --checkpoints-dir /content/drive/MyDrive/painel-confinamento/checkpoints

python -m train.extract_cvb_features \
  --dataset-dir /content/cvb_yolo \
  --output-dir /content/cvb_features_bytetrack \
  --gt-index /content/drive/MyDrive/painel-confinamento/dados/cvb_gt_5fps.parquet \
  --mode bytetrack \
  --detector-weights /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_b/yolo_cvb_yolo11n_seed42_best.pt \
  --tracker bytetrack.yaml \
  --conf 0.25 \
  --iou-threshold 0.50 \
  --imgsz 640 \
  --backbone resnet18 \
  --crop-padding 0.10 \
  --image-size 224 \
  --batch-size 256 \
  --seed 42 \
  --log-mlflow

python -m train.train_behavior_temporal \
  --features-dir /content/cvb_features_bytetrack \
  --checkpoints-dir /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_b/temporal \
  --outputs-dir /content/drive/MyDrive/painel-confinamento/outputs/modulo_b/temporal \
  --compare \
  --archs gru lstm transformer \
  --window-size 25 \
  --window-stride 10 \
  --min-valid-frames 5 \
  --fps 5.0 \
  --seed 42 \
  --log-mlflow
```

### 5. Avaliação Final Única no Conjunto de Teste (`RNF02` / `ADR-0016`)

Executar **uma única vez** sobre os checkpoints congelados (reexecuções no mesmo diretório são bloqueadas por `test_eval_manifest.json` salvo com `--force`):

```bash
python -m train.evaluate_test_modulo_a \
  --multiclass-checkpoint /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/resnet50_multiclass_seed42_best.pt \
  --ordinal-checkpoint /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_a/resnet50_ordinal_seed42_best.pt \
  --images-dir /content/drive/MyDrive/painel-confinamento/dados/FBSI_dataset \
  --validation-winner multiclass \
  --seed 42 \
  --panel-bundle-dir outputs/panel_test_bundle \
  --log-mlflow

python -m train.evaluate_test_modulo_b \
  --features-dir /content/cvb_features_bytetrack \
  --gru-checkpoint /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_b/temporal/behavior_gru_seed42_best.pt \
  --lstm-checkpoint /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_b/temporal/behavior_lstm_seed42_best.pt \
  --transformer-checkpoint /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_b/temporal/behavior_transformer_seed42_best.pt \
  --yolo-weights /content/drive/MyDrive/painel-confinamento/checkpoints/modulo_b/yolo_cvb_yolo11n_seed42_best.pt \
  --yolo-data-yaml /content/cvb_yolo/data.yaml \
  --validation-winner lstm \
  --seed 42 \
  --panel-bundle-dir outputs/panel_test_bundle \
  --log-mlflow
```

### 6. Painel Local em CPU e Empacotamento Hugging Face Spaces (`RNF05`)

Não requer GPU, `dados/` ou checkpoints `.pt`: o painel carrega diretamente `outputs/panel_test_bundle/`.

```bash
# Smoke check do painel em CPU (confirma modo frozen_test_predictions)
python -m app.dashboard --check-only

# Subir painel Gradio local em http://127.0.0.1:7860
python -m app.dashboard

# Montar e validar o pacote estático (publicado no Hugging Face Spaces gratuito)
python -m deploy.build_hf_space --sdk static --output-dir dist/hf_space_static --verify

# Montar e validar o pacote Gradio mínimo em CPU (para execução local isolada ou HF PRO)
python -m deploy.build_hf_space --sdk gradio --output-dir dist/hf_space --verify
```

### 7. Verificação Local de Qualidade e Testes (`CI`)

```bash
ruff check .
ruff format --check .
pytest -v
git ls-files dados/   # deve retornar vazio
```

---

## Estrutura do Repositório

```text
painel-confinamento/
├── .github/                      # Templates de PR e workflow de CI (Ruff + pytest em CPU)
├── adr/                          # Decisões Arquiteturais (0001 a 0017)
├── app/                          # Painel em CPU (alerts.py, simulated_day.py, dashboard.py, app.py)
├── dados/                        # Datasets locais (não versionados no Git)
│   ├── CVB_dataset/
│   └── FBSI_dataset/
├── data/                         # Pré-processamento, conversores, datasets PyTorch e splits congelados
│   └── splits/                   # fbsi_{train,val,test}.csv, cvb_{train,val,test}.csv e metadata
├── deploy/                       # Empacotador e verificador CPU-only do Hugging Face Spaces (build_hf_space.py)
├── docs/
│   ├── requisitos/               # PRD, Épicos e User Stories
│   ├── auditoria-dados.md        # Auditoria estática dos datasets FBSI e CVB
│   ├── guia-mlflow-colab.md      # Guia de configuração Colab + Drive + MLflow
│   ├── post-tecnico.md           # Artigo técnico para blog/portfólio
│   ├── relatorio-academico.md    # Relatório acadêmico consolidado (banca/disciplina)
│   ├── report-issue-11.md        # Auditoria da avaliação final, deploy e testes
│   └── report-issue-*.md         # Relatórios técnicos das entregas E01–E04
├── models/                       # Arquiteturas (Módulo A: Cocho; Módulo B: Curral)
├── outputs/
│   └── panel_test_bundle/        # Predições congeladas de teste (multiclass + lstm) e bundle_manifest.json
├── tests/                        # Suíte unitária e de integração em CPU (681 testes)
├── train/                        # Treino, extração de features, avaliação em val e avaliadores test-only
├── .gitattributes
├── .gitignore
├── AGENTS.md
├── LICENSE
├── pyproject.toml
├── README.md
└── requirements.txt
```

---

## Documentação e Relatórios

- [PRD — Painel Diário do Confinamento](docs/requisitos/PRD-Painel-Diario-do-Confinamento.md)
- [Épicos e Portões do Projeto](docs/requisitos/epicos.md)
- [User Stories e Critérios de Aceite](docs/requisitos/user-stories.md)
- [Relatório Técnico da Issue #11 — Avaliação Final e Deploy](docs/report-issue-11.md)
- [Relatório Acadêmico Consolidado](docs/relatorio-academico.md)
- [Post Técnico (Blog / Portfólio)](docs/post-tecnico.md)
- [Auditoria dos Datasets (FBSI e CVB)](docs/auditoria-dados.md)
- [Guia Colab + MLflow](docs/guia-mlflow-colab.md)
- [Registro de Decisões Arquiteturais (`adr/0001`–`0017`)](adr/)
- [AGENTS.md — Regras para Agentes de IA](AGENTS.md)

---

## Limitações Metodológicas e Escopo (`RNF06`)

1. **Dia simulado (`RF08` / `RNF06`):** Os 4 lotes exibidos no painel combinam amostras independentes reservadas do conjunto de teste (`fbsi_test.csv` e `cvb_test.csv`) para fins de demonstração acadêmica, não representando um acompanhamento longitudinal real de um mesmo curral ao longo de 24 horas.
2. **Diferença de domínio entre os conjuntos de dados (`RNF06`):** O Módulo A foi treinado e avaliado em imagens de cocho de **confinamentos de bovinos de corte no Brasil** (**FBSI** — UFMG/UFJF), enquanto o Módulo B utiliza vídeos de **bovinos Angus em pastejo na Austrália** (**CVB** — CSIRO). Os modelos não devem ser assumidos como transferíveis sem nova validação em confinamento comercial brasileiro.
3. **Split do FBSI sem agrupamento por fazenda (`ADR-0001`):** Como as anotações do FBSI não trazem data/horário e há forte desbalanceamento entre as 9 fazendas (`farm`), o split 70/15/15 foi estratificado por escore SDSU. Fotos de uma mesma fazenda ocorrem em `train`, `val` e `test`, medindo generalização intra-fazendas observadas e não em fazendas inéditas.
4. **Classe rara `running` no CVB (`ADR-0002` / `ADR-0012`):** Os únicos 3 clipes com `running` em todo o CVB foram alocados em `train`, resultando em `support = 0` em `val` e `test`. Para transparência, todas as tabelas reportam `F1-macro` tanto sobre as 9 classes presentes quanto sobre as 10 classes canônicas.
5. **Extrapolação linear `15 s → min/h` (`ADR-0014`):** Cada clipe de `15 s` do CVB representa uma janela horária simulada no painel por extrapolação linear da fração de quadros únicos (`fração × 60.0` min/h), servindo exclusivamente como convenção de simulação.
6. **Escopo cortado e trabalho futuro (`RF07`, `RF11`–`RF14`):** Ficaram explicitamente fora da janela de 2 semanas a variante **ViT** para leitura de cocho (`RF07`), o envio interativo de foto no painel (`RF11`), a renderização de clipe anotado com caixas e IDs (`RF12`), mapas de atenção Grad-CAM (`RF13`), a avaliação em fotos coletadas em campo (`RF14`) e grades extensas de ablação de `fps` e tamanho de janela no Módulo B.

---

## Licenças e Atribuição (`RNF07`)

- **Código-fonte do projeto:** [MIT](LICENSE)
- **Dataset FBSI (Módulo A — UFMG/UFJF):** **CC BY 4.0** — [Feed Bunk Score Images (Mendeley Data `p9cr67s6jp`)](https://data.mendeley.com/datasets/p9cr67s6jp) / *Data in Brief* (2023).
- **Dataset CVB (Módulo B — CSIRO, Austrália):** **CC BY-NC-SA 4.0** (uso estritamente **não comercial**, atribuição obrigatória e compartilhamento pela mesma licença) — [CVB: A Video Dataset of Cattle Visual Behaviors (Research Data Australia `2593248`)](https://researchdata.edu.au/cvb-a-video-visual-behaviors/2593248).
