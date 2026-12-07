# Report da Issue #3 — Auditoria de Dados e Splits Sem Vazamento (US01 / E01)

> Resumo executivo para acompanhamento acadêmico sobre o que foi implementado, principais resultados e limitações encontradas ao concluir a Issue #3.

---

## 1. O que foi feito

Concluímos a auditoria completa (em modo somente leitura) dos dois conjuntos de dados do projeto — **FBSI** (fotos de cocho) e **CVB** (vídeos de comportamento bovino) — e congelamos a divisão fixa de **treino (70%), validação (15%) e teste (15%)** antes do início de qualquer treinamento.

Também foram criados testes automatizados (**84 testes passando** no `pytest`, sem depender dos dados brutos locais) e uma etapa de verificação automática no GitHub Actions para garantir reprodutibilidade e comprovar que nenhuma foto ou clipe aparece em mais de um conjunto. Toda a auditoria técnica detalhada está registrada em [docs/auditoria-dados.md](auditoria-dados.md) e consolidada no PR #16.

---

## 2. Principais resultados e descobertas

### Módulo A — FBSI (leitura de cocho)

- **Integridade:** `1.511` imagens íntegras, com correspondência exata 1:1 entre a planilha de anotações, as imagens e os arquivos XML auxiliares, distribuídas nos **6 escores da escala SDSU** (`0`, `0,5`, `1`, `2`, `3` e `4`).
- **Metadados:** Confirmada a presença da identificação de fazenda (`9` fazendas, `0`–`8`) e a **ausência de metadado de data/horário**.
- **Licença confirmada:** `CC BY 4.0` (uso aberto com atribuição).
- **Divisão salva (70/15/15):** `1.057` fotos para treino, `227` para validação e `227` para teste, mantendo a proporção dos 6 escores nos três conjuntos.

### Módulo B — CVB (comportamento em vídeo)

- **Integridade:** `502` clipes íntegros (~15 s cada, somando `225.829` quadros em `1920×1080`), com **11 comportamentos** bovinos anotados (além da classe `none`).
- **Questões em aberto respondidas:**
  - As caixas delimitadoras estão no formato COCO em **pixels** (`[x, y, w, h]`).
  - **100% das anotações já possuem identificador contínuo de rastreamento** dentro do clipe (`track_id`), e **87,4%** também trazem a identificação individual do animal (contra `12,6%` marcados como `"unknown"`).
- **Licença confirmada:** `CC BY-NC-SA 4.0` (uso não comercial com atribuição).
- **Divisão salva (70/15/15):** `351` clipes para treino, `75` para validação e `76` para teste, separados **estritamente por clipe** (todos os quadros de um mesmo vídeo ficam no mesmo conjunto) e mantendo cobertura de todos os grupos comportamentais.

---

## 3. Limitações encontradas e pontos de atenção

Não há impedimentos técnicos bloqueando o cronograma, mas três pontos metodológicos foram mapeados e documentados para transparência na avaliação:

1. **Desbalanceamento de fazendas no FBSI ([ADR-0001](../adr/0001-estratificacao-fbsi-por-escore-sem-agrupamento-por-fazenda.md)):** Não há data nas fotos e as 9 fazendas são muito desiguais (uma única fazenda concentra 37,9% das fotos e 71,0% do escore `4`). Separar treino e teste por fazenda deixaria classes com apenas 2 imagens na validação/teste, inviabilizando métricas confiáveis. Optamos pela divisão estratificada pelos 6 escores (seguindo o protocolo do artigo original) e registrando que as métricas medem generalização dentro das fazendas observadas, com análise de erro por fazenda prevista na etapa de modelagem.
2. **Cortes da mesma gravação no CVB ([ADR-0002](../adr/0002-divisao-cvb-por-clipe-estratificada-por-beh-code.md)):** Os `502` clipes vêm de `230` sessões de gravação GoPro. Garantimos vazamento zero de quadros de um mesmo clipe entre treino, validação e teste, mas clipes distintos extraídos da mesma sessão de câmera podem cair em conjuntos diferentes — limitação já quantificada e documentada.
3. **Divergência na regra de ajuste de ração (`RF02` / `US04`) — [Resolvida]:** Na planilha original do FBSI, a nota `0,5` mapeia para *aumentar* a ração e `1,0` para *manter*, enquanto o planejamento inicial previa `0,5` → *manter* e `1,0` a `4,0` → *reduzir*. **Decisão tomada:** adotar o mapeamento do FBSI (`0` e `0,5` → *aumentar*; `1` → *manter*; `2` a `4` → *reduzir*), atualizado em [docs/requisitos/user-stories.md](requisitos/user-stories.md).

---

## 4. Próximo passo

Com a base auditada e as divisões congeladas em [data/splits/](../data/splits/), a próxima etapa é o pré-processamento leve dos vídeos do CVB (subamostragem para 5 quadros por segundo, redimensionamento e conversão para o formato YOLO) para iniciar os experimentos de treino.
