# Da Foto de Cocho ao Vídeo do Curral: Construindo um Painel de Visão Computacional para Confinamento em 2 Semanas

> Como integrei **ResNet50**, **YOLO11n + ByteTrack**, **LSTM/GRU vs. Transformer** e regras determinísticas de manejo em um painel gratuito online — com rigor experimental, `681` testes automatizados em CPU e lições reais de engenharia de ML.

🔗 **Teste a demo online (gratuita, em produção):** [Painel Diário do Confinamento no Hugging Face Spaces](https://huggingface.co/spaces/deverik/painel-diario-confinamento)

---

## O problema prático no confinamento (e por que só olhar o cocho não basta)

Em um confinamento de bovinos de corte, **entre 60% e 80% do custo operacional vem da alimentação**. Todo dia pela manhã, o tratador percorre os cochos, avalia visualmente quanto sobrou do dia anterior (por exemplo, na escala SDSU de `0` — cocho lambido — a `4` — cocho cheio) e decide se aumenta, mantém ou reduz a ração do lote.

O problema é duplo:

1. **A leitura de cocho é subjetiva:** varia entre avaliadores e turnos. Um erro pequeno pode significar desperdício de ração ou perda de ganho de peso.
2. **A foto do cocho mostra o efeito, não a causa:** encontrar o cocho cheio pode indicar excesso de comida na oferta *ou* que os animais comeram pouco por estresse térmico, desconforto ou algum problema sanitário.

A ideia deste projeto foi construir um **protótipo ponta a ponta em 2 semanas** que respondesse a esses dois sinais juntos e entregasse um **painel diário por lote** com recomendações objetivas (`aumentar`, `manter`, `reduzir`) e alertas automáticos — cobrindo na prática os quatro pilares clássicos da visão computacional moderna (**CNN**, **YOLO**, **RNN** e **Transformer**).

---

## Arquitetura ponta a ponta: dois pipelines desacoplados que se encontram em CPU

Em vez de criar um monólito pesado que exige GPU para abrir uma página web, separei o projeto em **treino/extração offline em GPU** (Google Colab L4 + MLflow no Google Drive) e **consumo determinístico em CPU** no painel:

```mermaid
flowchart LR
    A["Fotos de Cocho (FBSI)"] --> B["ResNet50 (Multiclass vs CORAL)"]
    B --> C["Escore SDSU e Acao (aumentar, manter, reduzir)"]

    D["Videos 30 fps (CVB)"] --> E["Pre-processamento 5 fps e 640 px"]
    E --> F["YOLO11n + ByteTrack"]
    F --> G["ResNet18 (512-d) + 9-d Cinematica"]
    G --> H["LSTM vs GRU vs Transformer (janelas 5s)"]

    C --> I["Bundle Congelado de Teste"]
    H --> I
    I --> J["Agregacao 5 fps + Motor de Alertas"]
    J --> K["Painel CPU (Gradio Local / Static HF Space)"]
```

### Módulo A — Leitura de Cocho (`ResNet50`: classificação vs. regressão ordinal)
- **Entrada:** `1.511` fotos de cocho de confinamentos brasileiros (dataset **FBSI**, UFMG/UFJF), divididas `70/15/15` (`1.057 / 227 / 227`) estratificadas pelos 6 escores SDSU.
- **Experimento:** comparei o mesmo backbone `ResNet50` (`timm`) em dois formatos: cabeça **multiclasse** padrão (`CrossEntropy`) contra cabeça **ordinal monotônica (`CORAL`)** (que garante probabilidades consistentes entre degraus adjacentes).
- **Camada de decisão:** [models/bunk_action.py](../models/bunk_action.py) traduz em Python puro o escore previsto para a ação oficial do FBSI (`0.0`/`0.5` → `aumentar`, `1.0` → `manter`, `2.0`/`3.0`/`4.0` → `reduzir`).

### Módulo B — Comportamento no Curral (`YOLO11n + ByteTrack + LSTM/GRU/Transformer`)
- **Entrada:** `502` clipes de `15 s` (`225.829` quadros a `30 fps`, `14,26 GiB`, dataset **CVB**, CSIRO).
- **Pipeline de visão:** detecção de bovinos com `YOLO11n` (`ultralytics`), rastreamento intra-clipe com `ByteTrack` (reiniciando o estado do rastreador a cada clipe), extração de embeddings `ResNet18` (`512-d` em `float16`) + `9` features cinemáticas (`cx, cy, w, h, conf` e deltas `dcx, dcy, dw, dh`).
- **Modelagem temporal:** sobre janelas de `25` quadros (`5 s` a `5 fps`, passo `10`), treinei sob as mesmas condições um **GRU**, um **LSTM** bidirecional (`pack_padded_sequence`) e um encoder **Transformer** Pre-LN (`SinusoidalPositionalEncoding` + `masked_mean_pool`) para classificar `10` comportamentos canônicos.

### Painel e Motor de Alertas
Em [app/simulated_day.py](../app/simulated_day.py) e [app/alerts.py](../app/alerts.py), as janelas sobrepostas são reconciliadas quadro a quadro em grade `5 fps` para evitar dupla contagem. A fração de `grazing` vira minutos de atividade alimentar por hora (`min/h`), enquanto `drinking` e `ruminating` entram como contexto. A combinação com o escore do cocho dispara três alertas determinísticos — e o resultado real nos 4 lotes simulados do conjunto de teste congelado fica assim:

- **`Lote 01` (Equilíbrio):** escore médio `1.00` (`manter`), `23.9 min/h` de alimentação → **0 alertas**.
- **`Lote 02` (Sobra alta + baixa atividade):** escore médio `2.33` (`reduzir`), `3.8 min/h` de alimentação → **`HIGH_LEFTOVER_LOW_FEEDING` (severidade ALTA)**.
- **`Lote 03` (Cocho limpo + alta atividade):** escore médio `0.33` (`aumentar`), `42.1 min/h` de alimentação → **`CLEAN_BUNK_HIGH_FEEDING` (severidade MÉDIA)**.
- **`Lote 04` (Sobra crítica recorrente):** escore médio `3.33` (`reduzir`), `17.3 min/h` de alimentação → **`CRITICAL_RECURRENT_LEFTOVER` (severidade MÉDIA)**.

---

## Principais números reais no conjunto de teste congelado

Depois de congelar a seleção de modelos exclusivamente na validação (`multiclass` no Módulo A e `lstm` no Módulo B), toquei o conjunto de teste **uma única vez** (`seed = 42`, GPU NVIDIA L4).

### Módulo A — Cocho (FBSI, `227` imagens de teste)

| Abordagem (`ResNet50`) | Acurácia (`test`) | `F1-macro` | `MAE` Ordinal (`0..5`) | Acurácia de Ação | Erro Global de Ação | Erros Opostos (`aumentar ↔ reduzir`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`multiclass` (vencedor)** | **`95,15%`** | **`0.9446`** | **`0.0925`** | **`96,92%`** | **`3,08%` (`7/227`)** | `1` |
| `ordinal` (CORAL) | `79,74%` | `0.7648` | `0.2203` | `91,63%` | `8,37%` (`19/227`) | **`0`** |

Dois detalhes práticos chamaram atenção:
1. Um único `ResNet50` multiclasse chegou a **`95,15%`** no teste — praticamente colado nos `95,37%` reportados com *ensemble* na literatura recente sobre o FBSI (Rezende da Silva et al., 2025).
2. O `CORAL` ordinal provou sua propriedade teórica (`0` erros em direção oposta contra `1` erro `4.0 → 0.5` do `multiclass`), mas sofreu com o gargalo da projeção escalar única, errando `46` escores contra apenas `11` do `multiclass`.

### Módulo B — Curral (CVB, `76` clipes / `5.700` quadros / `2.005` janelas de teste)

- **Detector `YOLO11n`:** **`0.8459` `mAP50`** (`0.5806` `mAP50-95`, precisão **`85,53%`**, revocação **`85,56%`** em `30.138` caixas *ground truth*).
- **Classificadores Temporais (9 classes presentes / 10 canônicas):**

| Arquitetura | `F1-macro` (9 presentes) | `F1-macro` (10 classes) | Acurácia (`test`) | `F1` em `grazing` | `F1` em `resting-lying` | `F1` em `drinking` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`lstm` (vencedor)** | **`0.6555`** | **`0.5900`** | **`86,58%`** | **`0.9551`** | **`0.9179`** | **`0.8257`** |
| `gru` | `0.6176` | `0.5558` | `84,49%` | `0.9397` | `0.9036` | `0.7664` |
| `transformer` | `0.6055` | `0.5450` | `85,14%` | `0.9408` | `0.9050` | `0.7664` |

Nas classes operacionais centrais para o painel (`grazing`, `resting-lying`, `drinking`), o sinal é muito sólido (`F1` de `0.83` a `0.96`). Já a principal fonte de erro do Módulo B faz total sentido físico: confundir `ruminating-lying` com `resting-lying` (`72` erros no `LSTM`). Deitada, a vaca tem exatamente a mesma caixa delimitadora e velocidade zero; diferenciar repouso de ruminação exige perceber movimentos finos da mandíbula que se perdem em recortes `224×224` a `5 fps`. Além disso, com `9.787` janelas de treino e sequência curta (`25` passos), o viés indutivo da recorrência (`LSTM`) generalizou melhor que o `Transformer` (`0.6555` vs. `0.6055`).

---

## 6 lições de Engenharia de ML que fizeram o projeto parar de pé

Mais do que treinar modelos, o que realmente viabilizou entregar tudo em duas semanas sem vazamentos nem retrabalho foram as decisões de engenharia documentadas em `17` ADRs ([adr/](../adr/)):

1. **Pré-processamento local em passada única + prevenção de vazamento por clipe (`ADR-0002`, `ADR-0005`):** o CVB bruto pesava `14,26 GiB` (`225.829` quadros a `30 fps`). Subamostrando localmente para `5 fps` (`640 px`, JPEG) e convertendo para YOLO em uma passada, o pacote caiu **`~88,2%`** para **`1,81 GB`** (`cvb_yolo_5fps_640.zip`). Com os splits travados por `clip_id` antes de extrair um único recorte, nenhum quadro do mesmo clipe vazou entre treino, validação e teste. E extrair features em `.npy` (`209,25 MB`) permitiu treinar `GRU`, `LSTM` e `Transformer` juntos em **menos de 3 minutos** em GPU L4.
2. **Avaliação única no teste com trava de código (`RNF02`, `ADR-0016`):** os scripts de treino rejeitam `split="test"` com `ValueError`. Os avaliadores finais (`train/evaluate_test_modulo_a.py` e `train/evaluate_test_modulo_b.py`) gravam um `test_eval_manifest.json` e abortam com `FileExistsError` se alguém tentar reexecutar sem `--force`, além de aplicarem estritamente `kinematics_mean` e `kinematics_std` salvos dentro do checkpoint do treino.
3. **Seleção congelada pela validação (`ADR-0016`):** `multiclass` e `lstm` foram cravados como vencedores no painel *antes* de o script tocar o teste — zero *cherry-picking* pós-teste.
4. **Segregação de pesos fora do MLflow (`ADR-0008`):** nada de gravar `.pt`, `.npy` ou `.parquet` dentro de `mlflow/mlruns/`. O MLflow no Google Drive registra métricas, hiperparâmetros, `run_id` e hashes SHA-256, enquanto os pesos ficam segregados em `checkpoints/`. Auditoria pós-teste: **`0` binários proibidos** em `mlruns/`.
5. **Qualidade de software com testes unitários em CPU:** antes mesmo de rodar em GPU, toda a lógica de splits, conversor YOLO, mapeamento SDSU → ação, agregação sem dupla contagem em `5 fps`, regras de alerta e empacotamento do Space foi blindada com **`681` testes automatizados (`pytest`) em CPU** sem depender de GPU ou dos `14,8 GB` de dados brutos, mais `ruff check .` e `ruff format --check .` limpos.
6. **Deploy pragmatista em tier gratuito (`ADR-0017`):** na hora de publicar no Hugging Face Spaces, a API de 2026 retornou **`402 Payment Required`** ao tentar criar um Space `sdk: gradio` gratuito em `cpu-basic` (agora exclusivo para contas PRO). Em vez de abandonar o deploy público ou deixar o app só rodando local, preservei o painel Gradio em CPU intacto para uso local/PRO e adicionei o modo `--sdk static` em [deploy/build_hf_space.py](../deploy/build_hf_space.py). Ele consome exatamente a mesma saída de `load_simulated_day()` (`frozen_test_predictions`) e gera um dashboard interativo estático de **`56 KB`** sem dependências Python — hoje no ar em HTTP 200.

---

## Limitações transparentes (`RNF06`) e próximos passos

Transparência experimental importa tanto quanto acurácia. As limitações explícitas deste protótipo são:

- **Domínios diferentes entre os módulos:** o Módulo A vem de **confinamentos no Brasil** (FBSI), enquanto o Módulo B vem de **bovinos Angus a pasto na Austrália** (CVB). O painel combina os dois sinais como prova de conceito acadêmica, não como modelo pronto para produção em curral comercial.
- **Split do FBSI sem agrupamento por fazenda (`ADR-0001`):** sem timestamps e com desbalanceamento severo entre as 9 fazendas (uma única fazenda concentra `37,86%` das fotos), imagens da mesma fazenda aparecem em treino, validação e teste. As métricas medem generalização *dentro das fazendas observadas*.
- **Classe rara `running` com suporte zero em `val` e `test` (`ADR-0012`):** todos os `3` clipes de `running` do CVB ficaram no split `train`, impossibilitando medir F1 dessa classe na avaliação final (`0` janelas de teste).
- **Extrapolação linear `15 s → min/h` (`ADR-0014`):** a conversão da fração de `grazing` em clipes de `15 s` para `min/h` (`fração × 60`) é uma convenção acadêmica de simulação, não uma média horária contínua de 60 minutos reais.

### Próximos passos (escopo cortado para caber em 2 semanas)

- **`RF07`:** avaliar um *Vision Transformer* (`ViT`) na leitura de cocho para comparar com a `ResNet50`.
- **`RF11` e `RF12`:** habilitar upload interativo de fotos de cocho em backend Python e player de vídeo anotado com caixas e IDs do `ByteTrack`.
- **`RF13`:** adicionar mapas de atenção (`Grad-CAM`) para explicar visualmente erros limítrofes (como a classe `2.0` e o único erro oposto `4.0 → 0.5`).
- **`RF14`:** validar o Módulo A em `30` a `50` fotos inéditas coletadas diretamente em campo.

---

## Quer explorar ou reproduzir?

- **Demo online:** [https://huggingface.co/spaces/deverik/painel-diario-confinamento](https://huggingface.co/spaces/deverik/painel-diario-confinamento)
- **Relatório acadêmico completo (com todas as matrizes de confusão e ADRs):** [docs/relatorio-academico.md](relatorio-academico.md)
- **Licenças (`RNF07`):** código-fonte sob licença [MIT](../LICENSE); dataset FBSI sob **CC BY 4.0**; dataset CVB sob **CC BY-NC-SA 4.0** (uso estritamente não comercial e atribuição obrigatória).
