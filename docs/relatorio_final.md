# Relatório final — M3

**Projeto:** Vistoria automática de veículos — detecção de arranhões na lataria
**Disciplina:** Processamento de Imagens (PDI), 2026-02 — Projeto Aplicado Longitudinal
**Integrante:** Mateus Rachadel Lohn (trabalho individual)
**Repositório:** <https://github.com/Mateusrlohnn/projeto-vistoria-veiculos>
**Versão final:** tag `m3` (branch `m3` integrada à `main`)

Versões anteriores preservadas: [proposta](proposta.md) (M1, revisada na M2),
[relatório da M2](relatorio_m2.md) (tag `m2`), [diário da M2](diario_m2.md),
[diário da M3](diario_m3.md).

---

## Sumário

1. [Problema, objetivos e escopo final](#1-problema-contexto-objetivos-e-escopo-final)
2. [Fundamentação e fontes](#2-fundamentação-e-fontes)
3. [Dados, referência e protocolo](#3-dados-referência-e-protocolo-de-avaliação)
4. [Pipeline final e implementação](#4-pipeline-final-e-organização-da-implementação)
5. [Decisões e parâmetros](#5-justificativa-das-decisões-e-parâmetros)
6. [Baseline, ablações e procedimento](#6-baseline-comparação-ablações-e-procedimento-experimental)
7. [Resultados](#7-resultados-quantitativos-e-qualitativos)
8. [Erros, limitações e ameaças à validade](#8-análise-de-erros-limitações-e-ameaças-à-validade)
9. [Objetivos, conclusão e melhorias](#9-atendimento-aos-objetivos-conclusão-e-melhorias-futuras)
10. [Evolução M1 → M2 → M3](#10-evolução-m1--m2--m3-e-tratamento-do-feedback)
11. [Contribuições e uso de IA](#11-contribuições-e-uso-de-ia-generativa)
12. [Referências e reprodução](#12-referências-e-instruções-de-reprodução)

---

## 1. Problema, contexto, objetivos e escopo final

Locadoras precisam verificar, na devolução, se o carro voltou com avarias, e
hoje isso é feito manualmente. O projeto investiga até onde **técnicas
clássicas de PDI** conseguem **localizar arranhões em uma foto próxima da
lataria**, distinguindo-os de reflexos, vãos entre peças e texturas, para
apoiar a revisão humana.

**Objetivo geral:** dada uma foto próxima de um painel, produzir a máscara
e as caixas delimitadoras das regiões compatíveis com arranhão, além da
descrição de cada região.

**Escopo final entregue:**

| Item | Entregue |
|---|---|
| Tipo de dano | somente arranhão |
| Entrada | foto colorida de um painel da lataria, em close-up e de qualquer resolução (reduzida para 640 px no maior lado) |
| Saída final | **caixas delimitadoras** na resolução original (imagem anotada + JSON), **máscara binária** e CSV com os descritores de cada região candidata (aprovada ou rejeitada, com o motivo) |
| Saída de avaliação | IoU/Dice por pixel, precisão/recall/F1 por região e FP por imagem, comparados à referência |
| Configuração final | **B** (`configs/B_ajustado.yaml`): top-hat/black-hat + máscara de reflexo + morfologia + regra por descritores |
| Comparações | baseline A (M1) × B; ablação do fechamento (7 variantes); ablação da decisão (regra × Random Forest, config C); **curva de sensibilidade do limiar e ajuste moderado B_moderado** (pedidos na devolutiva da M2) |

**Uso pretendido e o que o sistema não é.** A saída é um **apoio à triagem
visual**: aponta regiões da lataria que merecem um olhar humano. **Não é um
laudo de dano.** Não afirma que existe ou não existe avaria, não mede
gravidade e, como mostram os resultados (§7), deixa de marcar a maior parte
dos arranhões. A ausência de caixas **não** significa que o painel está
íntegro.

**Mudanças em relação à proposta (M2):**

| Planejado para a M3 | Situação | Justificativa |
|---|---|---|
| Corrigir o fechamento (kernel quadrado/linear) | **feito como ablação** | Implementei o fechamento linear orientado. Não melhorou o F1 nem no ajuste nem no teste, então a elipse foi mantida (§7.3). |
| Validação por blocos de captura (k = 4) | **feito** | Usada para escolher os hiperparâmetros do classificador e para comparar com a regra no ajuste (§7.4). |
| Classificador sobre os descritores | **feito (config C)** | Perdeu para a regra na validação por blocos, então **não foi adotado** como sistema final. Mesmo assim foi avaliado no teste, para registro. |
| Saída em caixas delimitadoras | **feito** | `src/detectar.py` (§4). |
| Curva de sensibilidade e "ajuste moderado que preserve revocação" (devolutiva da M2) | **feito (E4)** | O critério definido antes da execução escolheu p99,5, mais restritivo. Nenhuma das 1296 configurações da grade da M2 alcança o recall de A no ajuste (§7.9). |
| Experimento antes/depois com fotos próprias | **não feito, removido do escopo** | Exigia de 10 a 20 pares de fotos próprias com captura controlada (mesmo painel, posição e iluminação) e marcação manual, o que não coube no prazo. A discussão qualitativa da M2 (§8.4) continua válida, e o experimento fica como principal trabalho futuro (§9). |

## 2. Fundamentação e fontes

- **Realce morfológico (top-hat e black-hat).** O top-hat (imagem − abertura)
  realça estruturas claras e o black-hat (fechamento − imagem) realça
  estruturas escuras. Os dois respondem só a estruturas **mais estreitas
  que o elemento estruturante**, que é a propriedade geométrica de um
  arranhão (Gonzalez e Woods, 2018, cap. 9; Soille, 2003). Usar o máximo
  dos dois cobre arranhões claros (verniz removido) e escuros (sulco).
- **CLAHE** (Zuiderveld, 1994) compensa a iluminação desigual na
  lataria. O **Gaussiano 3 × 3** reduz o ruído do sensor.
- **Limiar por percentil.** O Otsu (1979) supõe um histograma bimodal. Aqui
  os arranhões ocupam 0,2 % da imagem (mediana) e o Otsu devolvia a textura
  inteira (10,5 FP/imagem no primeiro teste no ajuste).
- **Reflexo especular em HSV.** O reflexo satura o V e tem S baixo,
  qualquer que seja a cor do carro.
- **Morfologia binária.** A abertura remove pontos isolados. O fechamento
  reconecta trechos próximos. O fechamento linear (união de fechamentos com
  segmentos em 8 orientações) é a variante orientada clássica para
  estruturas lineares (Soille, 2003).
- **Representação por regiões.** Componentes conexos com vizinhança 8 e
  descritores de forma (momentos de 2ª ordem, solidez), intensidade,
  contexto (anel de 5 px) e cor (canal S), via `skimage.measure.regionprops`.
- **Decisão.** Uma regra verificável com limiares por descritor (config B),
  comparada a uma **Random Forest** (Breiman, 2001; scikit-learn) sobre os
  mesmos descritores (config C).
- **Baseline.** Canny (1986) + dilatação + área, que era o método da M1.

A lista completa de referências está na §12.

## 3. Dados, referência e protocolo de avaliação

### 3.1 Origem, licença e acesso

- **Dataset:** "Car scratch", autor PRISMAUTO, Roboflow Universe,
  **versão 10**, licença **CC BY 4.0** —
  <https://universe.roboflow.com/prismauto/car-scratch-pizj9-uu3hr>.
  Exportado em *COCO Segmentation* em 27/10/2026.
- **Não versionado.** O repositório guarda só `data/catalogo.csv`
  (características de cada imagem) e `data/split.csv` (divisão). Para obter
  o dataset: conta gratuita na Roboflow → página acima → *Dataset* → v10 →
  *Download Dataset* → **COCO Segmentation** → *Download zip to computer* →
  extrair em `data/raw/car_scratch_v10/` → `python scripts/preparar_dados.py`.

### 3.2 Seleção e exclusões

O export tem 146 imagens de origens misturadas. Fiquei só com o grupo de
origem coerente:

| Grupo | Qtd | Origem provável | Decisão |
|---|---:|---|---|
| `IMG_5481` … `IMG_5667` | 67 | mesma câmera, numeração sequencial, close-ups | **usado** |
| `000020`, `001052`, … | 43 | padrão de nomes do CarDD (licença restrita) | descartado |
| `240_F_…`, `adobestock…` | ≈ 10 | Adobe Stock (comercial) | descartado |
| WhatsApp, Reddit, Flickr, outros | ≈ 26 | desconhecida | descartado |

As imagens descartadas **também não foram usadas para treinar o
classificador** na M3, embora aumentassem os exemplos positivos. O motivo
da exclusão é a licença, e ele vale para qualquer uso.

`preparar_dados.py` também recorta as faixas pretas do resize da Roboflow
(as fotos ficam com 1280 × 960) e une `scratch` e `tiny-scratch` em
"arranhão", preservando o tipo original para análise.

### 3.3 Conjuntos avaliados

| Conjunto | Imagens | IDs | Arranhões | dos quais `tiny-scratch` | Imagens com > 1 % de reflexo | Uso |
|---|---:|---|---:|---:|---:|---|
| ajuste | 13 | `IMG_5481`–`IMG_5493` | 178 | 122 | 12 | busca em grade de B (M2), ablação do fechamento (escolha), treino e validação por blocos do classificador |
| teste | 54 | `IMG_5498`–`IMG_5667` | 743 | 358 | 40 | só avaliação das configurações já congeladas |

A divisão segue a **ordem de captura**, porque fotos consecutivas tendem a
ser do mesmo carro. A fronteira é o maior salto de numeração no início da
sequência (5493 → 5498). Lista exata em `data/split.csv`. As 67 fotos são
de carros majoritariamente prata, cinza ou branco, ao ar livre.

### 3.4 Referência: papel dos polígonos e regra de correspondência

**Papel dos polígonos.** A referência são os 921 polígonos de arranhão do
próprio dataset, feitos por terceiros (743 no teste). Cada polígono é uma
**instância** de arranhão. `src/data.py` rasteriza os polígonos em máscaras
binárias no tamanho original, e o pipeline as reduz para 640 px com vizinho
mais próximo. Os polígonos servem para três coisas:
1. a **união** das instâncias forma a máscara de referência usada no IoU/Dice;
2. **cada instância** é a unidade do recall (detectada ou não);
3. a **máscara dilatada** decide se uma região predita é VP ou FP.

Também servem de rótulo de treino do classificador (§5.3), só no ajuste.

**Regra de correspondência** (`src/avaliacao.py`, testada em
`tests/test_pipeline.py::test_avaliar_conta_falso_positivo`):

| Pergunta | Regra | Parâmetro |
|---|---|---|
| Um arranhão de referência foi **detectado**? | pelo menos 30 % dos seus pixels caem na predição **dilatada** em 3 px | `cobertura_min = 0,3`, `tolerancia_px = 3` |
| Uma região predita é **VP**? | pelo menos 50 % dos seus pixels caem na referência **dilatada** em 3 px | `pureza_min = 0,5` |
| Senão | região predita = **FP**; instância não detectada = **FN** | — |

A regra **não é um pareamento um a um**. Uma região predita longa pode
cobrir dois arranhões (as duas instâncias contam como detectadas) e um
arranhão fragmentado pode gerar várias regiões VP. Por isso o recall é
calculado sobre **instâncias** e a precisão sobre **regiões**. *Exemplo*
(Figura 1): em `IMG_5498`, 7 das 15 instâncias são cobertas (recall 7/15),
e das 13 regiões preditas, 7 caem sobre a referência (precisão 7/13).

**Limites da referência.** Não há documentação do critério de anotação. Os
`tiny-scratch` são marcas de poucos pixels. Na inspeção dos falsos negativos
(§7.10) apareceram polígonos que **não descrevem um traço fino**: uma faixa
larga sobre um friso cromado (`IMG_5553`) e o contorno de um vinco da
carroceria (`IMG_5621`). Esses casos são inalcançáveis para um detector de
estruturas finas e reduzem o recall de qualquer configuração.

### 3.5 Métricas

Implementadas em `src/avaliacao.py` (com testes em `tests/test_pipeline.py`):

- **IoU** = |P ∩ R| / |P ∪ R| e **Dice** = 2|P ∩ R| / (|P| + |R|), calculados
  por imagem e com média nas imagens que têm arranhão.
- **Recall por região:** um arranhão de referência conta como *detectado* se
  ≥ 30 % dos seus pixels estão cobertos pela predição dilatada em 3 px.
- **Precisão por região:** uma região predita é *verdadeiro positivo* (VP) se
  ≥ 50 % dos seus pixels caem na referência dilatada em 3 px. Caso
  contrário, é falso positivo (FP).
- **F1** = 2PR/(P + R), acumulado no conjunto, e **FP por imagem**.
- **Intervalo de confiança de 95 % do F1:** bootstrap sobre **imagens**
  (2000 reamostragens, semente 42), com os mesmos índices para todas as
  configurações, o que torna as diferenças pareadas.
- **Tempo:** média por imagem da função `processar`, sem contar a leitura
  de disco.

O **F1 por região é o critério principal**, porque os arranhões têm de 1 a 5 px
de largura e um deslocamento de 1 px zeraria o IoU de uma marca correta. A
tolerância de 3 px absorve isso.

### 3.6 Separação entre ajuste e avaliação

- Todos os parâmetros, hiperparâmetros e escolhas de variante foram feitos
  **só no ajuste**: a grade de B (M2), a escolha do fechamento (M3) e a
  validação por blocos e o treino do classificador (M3).
  `scripts/treinar_classificador.py` e
  `scripts/ablacao_fechamento.py --conjunto ajuste` não leem o teste.
- A configuração final (B) foi decidida **antes** da execução final no
  teste. Depois de rodar o teste, nada foi reajustado.
- **Ressalva (ameaça à validade, §8.3):** o teste já tinha sido usado na M2,
  e a *análise de falhas* da M2 nele (fragmentação, reflexos de ambiente)
  inspirou as **hipóteses** testadas na M3. Nenhum valor foi escolhido no
  teste, mas o conjunto não é virgem. Por isso trato os resultados como uma
  **avaliação exploratória em um único conjunto de 54 imagens de poucas
  sessões de captura**, sem prova de generalização.

## 4. Pipeline final e organização da implementação

```mermaid
flowchart LR
    A[Foto] --> B[Redimensiona 640 px<br/>CLAHE + Gaussiano]
    B --> C[Top-hat + black-hat<br/>limiar percentil 98]
    A --> R[Máscara de reflexo<br/>HSV: V alto, S baixo]
    C --> D[Remove pixels de reflexo]
    R --> D
    D --> E[Abertura 2 + fechamento 5]
    E --> F[Componentes conexos]
    F --> G[Descritores por região]
    G --> H{Decisão}
    H -->|B: regra| I[Regiões aprovadas]
    H -->|C: Random Forest| I
    I --> J[Máscara + caixas<br/>+ CSV + métricas]
```

| Etapa do PDI | Onde | Papel no pipeline | Parâmetros (B) |
|---|---|---|---|
| Pré-processamento | `pipeline.redimensionar`, `pipeline.preprocessar` | escala padronizada (kernels e áreas em px significam o mesmo em todas as fotos), contraste local e redução de ruído | 640 px, CLAHE (clip 2, grade 8 × 8), Gaussiano 3 |
| Realce e segmentação | `pipeline.realce_tophat` | destaca estruturas finas e mantém os 2 % de maior resposta | elipse 9, `p98` |
| Negativos difíceis | `pipeline.mascara_reflexo` | zera os pixels de reflexo especular antes da morfologia | V ≥ 230, S ≤ 40, dilatação 7 |
| Morfologia | `pipeline.aplicar_morfologia`, `pipeline.fechamento_linear` | a abertura remove ruído e o fechamento reconecta trechos | abrir 2 (quadrado), fechar 5 (elipse) |
| Localização | `skimage.measure.label` | separa as regiões candidatas | vizinhança 8 |
| Representação e descrição | `descritores.extrair_descritores` | 17 atributos por região (forma, intensidade, contexto, cor) | anel de 5 px |
| Decisão | `pipeline.regiao_aprovada` (B) / `classificador.decidir` (C) | transforma a região candidata em "arranhão" | §5.2 |
| Saída final | `detectar.caixas`, `detectar.desenhar` | caixas na resolução original | — |
| Avaliação | `avaliacao.*` | compara com a referência | tolerância 3 px |

**Organização:**

```text
src/        pipeline.py, descritores.py, classificador.py, avaliacao.py, data.py,
            executar.py (avaliação com referência), detectar.py (uso final),
            visualizacao.py
scripts/    preparar_dados.py, ajustar_parametros.py (M2), ablacao_fechamento.py,
            treinar_classificador.py, analisar_resultados.py (M2), analise_final.py (M3)
configs/    A_baseline_m1.yaml, B_proposto.yaml, B_ajustado.yaml, C_classificador.yaml
models/     classificador_C.joblib (170 kB, versionado)
results/    ajuste_B/, teste/, casos/ (M2) · ablacao_fechamento/, classificador/,
            m3/teste/, m3/casos/, m3/analise_final.md, deteccao/ (M3)
tests/      test_pipeline.py (11 testes, imagens sintéticas, sem dataset)
```

**Saída final de demonstração** (`python -m src.detectar --imagens …`):

![Caixas em IMG_5498](../results/deteccao/IMG_5498_deteccoes.jpg)

*Figura 1 — Saída para o usuário em `IMG_5498` (teste): caixas numeradas
sobre a foto original. As coordenadas estão em
`results/deteccao/deteccoes.json`. Das 13 regiões, 7 coincidem com arranhões
da referência e 6 são falsos positivos.*

## 5. Justificativa das decisões e parâmetros

### 5.1 Segmentação e morfologia (herdadas da M2)

Os parâmetros de B vieram de uma busca em grade de 1296 combinações **no
ajuste** (`scripts/ajustar_parametros.py`, `results/ajuste_B/grade.csv`):
kernel do top-hat ∈ {9, 15, 21}, percentil ∈ {96, 98, 99}, fechamento ∈
{3, 5, 7}, área mínima ∈ {15, 30, 60}, alongamento ∈ {1,5; 2,5}, textura
máxima ∈ {15, 20, 30, sem} e junção ∈ {0,15; 0,30}. O critério de escolha
foi o maior F1. A forma do fechamento foi revista na M3 por ablação (§6.2).

### 5.2 Regra de decisão de B

| Critério | Rejeita se | Motivo físico |
|---|---|---|
| área mínima | `area_px < 15` | fragmentos de ruído ou textura |
| área máxima | `area_frac > 0,05` | arranhão é fino; regiões grandes são peças ou sombras |
| alongamento | `alongamento < 2,5` | arranhões são alongados |
| reflexo | `frac_reflexo > 0,3` | região dentro de reflexo especular |
| entorno texturizado | `textura_entorno > 20` | pneu, roda e asfalto têm vizinhança texturizada; a pintura é lisa |
| junção de peças | `toca_borda` e `comprimento_frac > 0,15` | vãos entre portas e painéis atravessam a foto |

### 5.3 Classificador (config C)

- **Por que substituir só a decisão.** Assim a comparação B × C isola a
  etapa de decisão: segmentação, morfologia e o pré-filtro de tamanho
  (área ≥ 15 px² e ≤ 5 % da imagem) são idênticos.
- **Atributos:** os 16 descritores numéricos (a orientação entra em valor
  absoluto, pela simetria de ±90°).
- **Rótulo:** região com pureza ≥ 0,5, o mesmo critério de VP da avaliação.
- **Modelo:** Random Forest com 300 árvores e semente 42. É robusta em
  amostras pequenas, aceita atributos em escalas diferentes e fornece a
  importância de cada atributo.
- **Seleção:** grade `max_depth` ∈ {3, 5, sem} × `min_samples_leaf` ∈
  {1, 3, 10} × `class_weight` ∈ {balanced, nenhum} × limiar de
  probabilidade ∈ {0,05 … 0,7}. Validação por **4 blocos de captura
  contíguos** no ajuste, com F1 do pipeline (não da região isolada)
  calculado nas imagens de validação e escolha pelo maior F1 médio.
  Resultado: `max_depth` livre, `min_samples_leaf` 3, `balanced`, limiar
  0,05. O modelo final foi treinado nas 13 imagens de ajuste.
- **Escolha do sistema final.** Na mesma validação por blocos, a regra de B
  teve F1 maior (0,088 ± 0,050 contra 0,073 ± 0,048) com menos da metade dos
  FP por imagem. Pelo protocolo, **B foi mantida como sistema final**, sem
  olhar o teste.

## 6. Baseline, comparação, ablações e procedimento experimental

Todas as configurações usam **as mesmas 54 imagens de teste, a mesma escala
de 640 px, a mesma referência, as mesmas métricas e tolerâncias**.

### 6.1 E1 — Baseline A × sistema B (comparação de sistemas)

**Pergunta:** o pipeline morfológico com regra (B) reduz os falsos
positivos do pipeline da M1 (A) sem perder F1?

| | A — `A_baseline_m1.yaml` | B — `B_ajustado.yaml` |
|---|---|---|
| Realce | Canny (50, 150) sobre Gaussiano 5 | top-hat + black-hat (elipse 9), CLAHE, Gaussiano 3 |
| Segmentação | bordas | percentil 98 |
| Reflexo | — | HSV |
| Morfologia | dilatação 5 × 5 × 2 | abertura 2 + fechamento 5 |
| Decisão | área ≥ 150 px² | regra §5.2 |

Muitos componentes mudam ao mesmo tempo. Por isso o E1 **compara sistemas,
mas não atribui o efeito a um componente**. As ablações E2 e E3 fazem isso.

### 6.2 E2 — Ablação do fechamento (um componente)

**Pergunta:** a forma do elemento estruturante do fechamento reduz a
fragmentação dos arranhões, e com isso aumenta o recall, quando todo o resto
de B fica fixo?

**Hipótese (da M2):** o fechamento com elipse 5 × 5 não reconecta traços de
1 px. Um fechamento linear orientado reconectaria lacunas *ao longo* do traço
sem engordá-lo (verificado em `test_fechamento_linear_reconecta_sem_engordar`).

**Variantes:** sem fechamento · elipse 5 (B) · quadrado 5 · linha 7/9/11/15
(união de fechamentos em 8 orientações). O **único item alterado** é a
operação `fechar` (`scripts/ablacao_fechamento.py`). A escolha foi feita no
ajuste e o teste foi rodado depois só para registro.

### 6.3 E3 — Ablação da decisão: regra × classificador

**Pergunta:** um classificador supervisionado sobre os mesmos descritores
separa melhor arranhões de falsos candidatos do que a regra com limiares
fixos?

B e C diferem **só** na decisão (§5.3). Comparações em dois níveis: na
validação por blocos no ajuste (base da escolha) e no teste (registro).

### 6.4 E4 — Sensibilidade ao limiar e ajuste moderado (devolutiva da M2)

**Pergunta:** quanto de precisão se troca por recall ao variar o parâmetro
que controla a segmentação? Existe um ponto "moderado" que preserve o recall
sem perder a redução de FP?

- **Parâmetro:** percentil do limiar ∈ {90, 92, 94, 95, 96, 97, 98, 98,5,
  99, 99,5}. Todo o resto de B fica fixo (`scripts/sensibilidade_limiar.py`).
- **Critério de B_moderado, fixado e commitado antes da execução** (commit
  `d31c881`): no **ajuste**, o percentil de maior recall entre os que têm
  FP/imagem ≤ 50 % do FP/imagem de A no ajuste.
- O teste é rodado **depois**, só para registrar a curva e avaliar o
  B_moderado já congelado.
- Complemento sem custo de dados: a **fronteira recall × FP/imagem** das
  1296 configurações da grade da M2 (todas no ajuste), para ver se *alguma*
  configuração da família de B preserva o recall.

### 6.5 Comandos

```bash
python scripts/ablacao_fechamento.py --conjunto ajuste      # E2 (escolha)
python scripts/treinar_classificador.py                     # E3 (CV + modelo + config C)
for c in A_baseline_m1 B_ajustado C_classificador; do       # avaliação final
  python -m src.executar --config configs/$c.yaml --dados data/car_scratch \
      --conjunto teste --saida results/m3/teste/$c
done
python scripts/ablacao_fechamento.py --conjunto teste       # E2 (registro)
python scripts/sensibilidade_limiar.py --conjunto ajuste    # E4 (curva + escolha de B_moderado)
python scripts/sensibilidade_limiar.py --conjunto teste     # E4 (registro)
python scripts/sensibilidade_limiar.py --figura             # E4 (figuras)
python -m src.executar --config configs/B_moderado.yaml --dados data/car_scratch \
    --conjunto teste --saida results/m3/teste/B_moderado
python scripts/analise_final.py                             # tabelas -> results/m3/analise_final.md
python scripts/analise_falsos_negativos.py                  # causas dos FN -> results/m3/falsos_negativos/
python scripts/figura_demonstracao.py                       # -> results/m3/demonstracao.png
```

## 7. Resultados quantitativos e qualitativos

Todas as tabelas desta seção vêm de
[`results/m3/analise_final.md`](../results/m3/analise_final.md), gerado
por `scripts/analise_final.py` a partir das saídas versionadas em
`results/m3/teste/`. A e B reproduzem **exatamente** os números da M2
(`results/teste/`), o que confirma que a refatoração da M3 não alterou o
comportamento.

### 7.1 Tabela consolidada (teste, 54 imagens, 743 arranhões)

| Config | Precisão | Recall | F1 | IC 95 % do F1 | IoU médio | Dice médio | Regiões preditas | FP/imagem | ms/imagem |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| A — baseline (M1) | 0,071 | **0,287** | **0,114** | [0,080; 0,145] | 0,011 | 0,022 | 494 | 8,50 | **70** |
| **B — regra (final)** | **0,170** | 0,030 | 0,050 | [0,011; 0,095] | 0,017 | 0,027 | 100 | **1,54** | 254 |
| B_moderado — B com p99,5 (E4) | 0,083 | 0,001 | 0,003 | [0,000; 0,009] | 0,002 | 0,003 | 12 | 0,20 | 86 |
| C — B + classificador | 0,046 | 0,040 | 0,043 | [0,017; 0,073] | **0,018** | **0,031** | 646 | 11,41 | 315 |

Tempo medido em Intel Core i5-10300H, 16 GB, Windows 10, Python 3.14,
execução sequencial.

**Diferenças pareadas de F1 (bootstrap de imagens):**

| Comparação | ΔF1 | IC 95 % | Reamostragens com Δ > 0 |
|---|---:|---|---:|
| B − A | −0,063 | [−0,114; −0,006] | 2 % |
| B_moderado − B | −0,048 | [−0,091; −0,009] | 0 % |
| C − B | −0,007 | [−0,032; 0,016] | 28 % |
| C − A | −0,070 | [−0,112; −0,026] | 0 % |

**Custo de reduzir falsos positivos** (em relação a A, somando o teste):

| Config | FP removidos | Arranhões que deixam de ser detectados | Detecções perdidas por FP removido |
|---|---:|---:|---:|
| B | 376 | 191 | **0,51** |
| B_moderado | 448 | 212 | 0,47 |
| C | −157 (FP aumentam) | 183 | — |

Ou seja: **cada falso positivo eliminado por B custou cerca de meio
arranhão real não encontrado.** Para o uso em vistoria, é o preço de mostrar
menos alarmes falsos.

### 7.2 E1 — A × B

- **B reduz os falsos positivos em 82 %** (8,50 → 1,54 por imagem) e
  multiplica a precisão por 2,4.
- **B perde recall** (0,287 → 0,030) e o **F1 é menor que o do baseline**,
  com IC da diferença inteiramente negativo. O critério da M3 na proposta
  ("F1 acima do baseline A") **não foi atingido**.
- As regras de **reflexo** (24 regiões) e **junção** (6) não removeram
  nenhum arranhão real. São os negativos difíceis da devolutiva da M1,
  tratados com evidência.
- O recall de A é parcialmente artificial: a dilatação 5 × 5 × 2 gera
  manchas largas que "cobrem" arranhões vizinhos por acaso. O IoU de A
  (0,011, o menor dos três) mostra que A marca a área, não o traço.

### 7.3 E2 — Ablação do fechamento

| Variante | F1 ajuste | F1 teste | Recall teste | Precisão teste | FP/imagem teste |
|---|---:|---:|---:|---:|---:|
| sem fechamento | 0,053 | 0,033 | 0,019 | 0,144 | 1,98 |
| **elipse 5 (B)** | **0,076** | **0,050** | **0,030** | **0,170** | **1,54** |
| quadrado 5 | 0,069 | 0,048 | 0,028 | 0,152 | 1,65 |
| linha 7 | 0,059 | 0,036 | 0,021 | 0,105 | 2,20 |
| linha 9 | 0,049 | 0,038 | 0,023 | 0,107 | 2,17 |
| linha 11 | 0,056 | 0,038 | 0,023 | 0,113 | 1,89 |
| linha 15 | 0,048 | 0,038 | 0,023 | 0,121 | 1,74 |

- **O fechamento contribui:** removê-lo reduz o F1 em 0,017 a 0,023 (no
  ajuste e no teste).
- **A hipótese da M2 foi refutada.** O fechamento linear **piora** o
  F1 e aumenta os FP nos dois conjuntos. Explicação provável: ele alonga
  também ruído e bordas de reflexo, que passam a ser aprovados pelo
  critério de alongamento. O quadrado fica próximo da elipse. Nos dois
  conjuntos, elipse > quadrado > variantes lineares e sem fechamento.
- **Interpretação:** a perda de recall **não vem do fechamento**. Na M3,
  primeiro atribuí essa perda ao limiar p98, mas o E4 (§7.9) mostrou que
  baixar o limiar também não recupera recall. A análise dos falsos negativos
  (§7.10) localiza o problema: 84 % dos arranhões **nunca viram região
  candidata**, porque o realce top-hat não os destaca do fundo em nenhum
  limiar que mantenha os FP sob controle.

### 7.4 E3 — Regra × classificador

Na **validação por blocos no ajuste** (base da escolha):

| Decisão | F1 médio ± desvio | Precisão média | Recall médio | FP/imagem |
|---|---|---:|---:|---:|
| **regra (B)** | **0,088 ± 0,050** | **0,243** | 0,098 | **4,71** |
| Random Forest (C) | 0,073 ± 0,048 | 0,077 | **0,103** | 10,10 |

No **teste**, o mesmo padrão: C detecta 30 arranhões contra 22 de B, mas
aprova 646 regiões em vez de 100. O FP sobe para 11,4 por imagem, e o F1
fica estatisticamente indistinguível de B (ΔF1 = −0,007, IC [−0,032; 0,016]).

**Por que o classificador não ganha:**
1. **Poucos positivos.** O ajuste tem apenas 294 regiões candidatas e **14
   positivas**. Com 4 dobras, cada modelo treina com cerca de 10 positivos.
2. **O modelo degenera para "aprovar quase tudo".** O limiar escolhido foi
   0,05: com tão poucos positivos, a forma de maximizar o F1 na validação é
   aumentar o recall aprovando muito. Isso se transfere para o teste como
   excesso de FP.
3. **Os descritores se sobrepõem.** As medianas de reais e falsos já se
   sobrepunham na M2 (tabela da §5 do relatório da M2). O modelo final dá
   mais importância a `textura_entorno` (0,20), `intensidade_media` (0,14),
   `saturacao_media` e `orientacao_abs` (0,09 cada), os mesmos atributos que a
   regra já usa ou que distinguem cenas, não arranhões.

**Conclusão do E3:** com 13 imagens de treino, um classificador sobre esses
descritores **não supera a regra verificável**. A limitação é a quantidade
de exemplos positivos, não o tipo de modelo.

### 7.5 Recall por tipo de anotação

| Config | `scratch` (385) | `tiny-scratch` (357) |
|---|---:|---:|
| A | 0,343 | 0,227 |
| B | 0,055 | 0,003 |
| C | 0,075 | 0,003 |

`tiny-scratch` (marcas de 2 a 10 px em 640 px) fica fora do alcance de B e C.

### 7.6 Regiões por motivo de decisão (teste)

| Config | Motivo | Regiões | Sobre arranhão real |
|---|---|---:|---:|
| B | área pequena | 3732 | 85 (2,3 %) |
| B | entorno texturizado | 877 | 14 (1,6 %) |
| B | pouco alongada | 818 | 16 (2,0 %) |
| B | reflexo | 24 | **0** |
| B | junção de peças | 6 | **0** |
| B | *aprovadas* | *100* | *17 (17 %)* |
| C | rejeitadas pelo classificador | 1179 | 17 (1,4 %) |
| C | *aprovadas* | *646* | *30 (4,6 %)* |

### 7.7 Condições de aquisição (cor, brilho e reflexo)

A devolutiva pediu desagregar P/R, F1 e IoU/Dice **por tipo de cor e
reflexo**. O conjunto não tem rótulo de cor, e quase todos os carros são
prata, cinza ou branco. Por isso usei a **saturação média** (canal S do
HSV) como proxy de cor: saturação baixa corresponde a cinza neutro e alta a
pintura com algum matiz ou cena colorida. As imagens foram divididas em
**tercis** (18 imagens cada) de brilho (média do V), saturação e fração de
reflexo especular (`data/catalogo.csv`). A tabela completa, com P, R, F1,
IoU, Dice e FP/imagem das 4 configurações em cada um dos 9 grupos, está em
[`results/m3/analise_final.md` §6](../results/m3/analise_final.md#6-desempenho-por-condição-de-aquisição).
Resumo de A × B:

| Grupo (18 imagens) | Precisão A | Precisão B | Recall A | Recall B | F1 A | F1 B | IoU A | IoU B | FP/img A | FP/img B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| brilho baixo (< 143) | 0,072 | 0,000 | 0,439 | 0,000 | 0,124 | 0,000 | 0,015 | 0,000 | 11,44 | 0,00 |
| brilho médio | 0,086 | 0,143 | 0,280 | 0,009 | 0,131 | 0,018 | 0,014 | 0,021 | 7,11 | 0,67 |
| brilho alto (≥ 161) | 0,053 | 0,174 | 0,152 | 0,072 | 0,079 | **0,102** | 0,006 | 0,030 | 6,94 | 3,94 |
| saturação baixa (< 24, cinza) | 0,139 | 0,121 | 0,286 | 0,052 | 0,187 | 0,072 | 0,012 | 0,018 | 7,56 | 3,22 |
| saturação média | 0,065 | 0,250 | 0,363 | 0,009 | 0,110 | 0,017 | 0,016 | 0,021 | 8,78 | 0,33 |
| saturação alta (≥ 33) | **0,012** | 0,269 | 0,224 | 0,026 | 0,023 | **0,048** | 0,006 | 0,012 | 9,17 | 1,06 |
| reflexo baixo (< 0,016) | 0,050 | 0,108 | 0,159 | 0,045 | 0,076 | 0,063 | 0,006 | 0,017 | 7,33 | 3,22 |
| reflexo médio | 0,083 | 0,091 | 0,362 | 0,000 | 0,136 | 0,000 | 0,016 | 0,001 | 9,78 | 0,56 |
| reflexo alto (≥ 0,034) | 0,074 | **0,375** | 0,374 | 0,038 | 0,123 | 0,069 | 0,013 | 0,033 | 8,39 | 0,83 |

- **Brilho:** B não marca nada nas fotos escuras e é a única configuração que
  **supera A** nas fotos claras (F1 0,102 × 0,079). O contraste dos
  arranhões cresce com a iluminação, e o limiar por percentil fixa uma
  fração de pixels, não um nível de resposta. A tem o comportamento oposto:
  mais FP nas fotos escuras, onde o Canny responde ao ruído realçado.
- **Cor (saturação):** A é bom em cinza neutro (F1 0,187), mas **colapsa em
  cenas mais saturadas** (precisão 0,012), porque o Canny marca as bordas de
  cor. B mantém a precisão (0,12–0,27) em todos os tercis e supera A no F1
  no tercil mais saturado (0,048 × 0,023). Não há carros de cores fortes no
  conjunto, então **nada se conclui sobre carros vermelhos, azuis ou pretos**.
- **Reflexo:** com mais reflexo especular, B tem a **maior precisão (0,375)
  e o menor FP (0,83/imagem)**. A máscara HSV remove os candidatos dos
  reflexos brancos e mostra o custo/benefício pedido na devolutiva: precisão
  5× maior que A, ao preço de recall 10× menor.

### 7.8 Casos de sucesso e falha

**Demonstração com verdade-terreno.** Para cada caso, a saída que o usuário
recebe e a conferência contra a referência:

![Demonstração](../results/m3/demonstracao.png)

*Figura 2 — Configuração final no teste (`scripts/figura_demonstracao.py`).
Direita: contorno verde-água = referência; caixa azul = VP; caixa laranja =
FP; contorno sem caixa = FN. `IMG_5498`: acertos nos riscos longos da área
lisa; FP nas bordas da caixa de roda; FN nos riscos curtos. `IMG_5522`: os
FP se concentram no reflexo do céu (alto da foto). `IMG_5581`: nenhuma
caixa, porque os 25 arranhões, sobre um para-choque curvo, não viram
candidatos.*

Painéis com as 8 etapas intermediárias:

Painéis com 8 etapas intermediárias (entrada, realce, binária, reflexo,
morfologia, componentes, aprovadas, comparação com a referência: verde =
referência, vermelho = predição, amarelo = acerto). Os de A e B são da M2
(`results/casos/`, mesma configuração e mesmos números) e os de C são da M3
(`results/m3/casos/`).

**Sucesso — `IMG_5498` (B: 7/15 arranhões, IoU 0,22).**

![IMG_5498 B](../results/casos/B_ajustado/figuras/IMG_5498.png)

*Figura 3 — Painel prata, arranhões finos sobre pintura lisa. A máscara de
reflexo (4) cobre a borda iluminada do vão da porta. Os arranhões longos
são aprovados; os curtos se fragmentam e caem na área mínima. Na mesma foto,
A não detecta nenhum arranhão e marca o vão e a caixa de roda
(`results/casos/A_baseline_m1/figuras/IMG_5498.png`).*

**Falha de segmentação — `IMG_5581` (B: 0/25, 0 FP).**

![IMG_5581 B](../results/casos/B_ajustado/figuras/IMG_5581.png)

*Figura 4 — Para-choque curvo e reflexivo, com grama e asfalto no quadro.
Nenhuma região candidata coincide com a referência: a falha está antes da
decisão. Por isso C também falha aqui
(`results/m3/casos/C_classificador/figuras/IMG_5581.png`).*

**Falha de decisão — `IMG_5522` (B: 14 FP).**

![IMG_5522 C](../results/m3/casos/C_classificador/figuras/IMG_5522.png)

*Figura 5 — Configuração C na foto com reflexo de céu e galhos. As bordas
dos reflexos de ambiente são finas, alongadas, sobre entorno liso e não
brancas. Passam na regra de B (14 FP,
`results/casos/B_ajustado/figuras/IMG_5522.png`) e o classificador também
as aprova. É o negativo difícil que nenhuma decisão baseada só nesses
descritores resolve.*

### 7.9 E4 — Sensibilidade ao limiar e B_moderado

![Curva de sensibilidade](../results/sensibilidade/curva_sensibilidade.png)

*Figura 6 — P, R e F1 (em cima) e FP/imagem (embaixo) em função do
percentil do limiar, com o resto de B fixo. Pontilhado = baseline A. Linha
tracejada = B (p98); linha cheia = B_moderado (p99,5). Dados:
`results/sensibilidade/{ajuste,teste}.csv`.*

- **Baixar o limiar não compra recall.** De p98 para p90, o FP/imagem
  passa de 4,5 para 32 no ajuste (de 1,5 para 17 no teste), mas o recall só
  vai de 0,05 para 0,07 (de 0,03 para 0,07 no teste). Os pixels adicionais
  são textura e borda, que se fundem em manchas e são rejeitados pela regra,
  ou aprovados como FP.
- **Subir o limiar compra precisão a custo alto.** Acima de p98, o FP cai
  e o recall cai junto.
- **Resultado do critério pré-declarado.** No ajuste, A tem 3,77 FP/imagem,
  então o teto era 1,88. Só p99,5 fica abaixo (0,92). Por isso **B_moderado =
  p99,5**, o ponto **mais restritivo** da curva. O critério pretendia gastar
  folga de FP em recall, mas a curva não tem essa folga. No teste,
  B_moderado tem 0,20 FP/imagem e recall 0,001 (F1 0,003), pior que B
  (ΔF1 −0,048, IC [−0,091; −0,009]). Mantive o resultado como definido, sem
  trocar o critério depois de ver os números.
- **Nenhuma configuração da família de B preserva o recall:**

![Fronteira](../results/sensibilidade/fronteira_grade_ajuste.png)

*Figura 7 — As 1296 configurações da busca em grade da M2 (ajuste). A
fronteira (melhor recall para cada nível de FP) satura em **0,09 de recall**
mesmo com 32 FP/imagem. A, com 3,8 FP/imagem, tem recall 0,24. O recall
de A não é alcançável trocando parâmetros de B. Dados:
`results/sensibilidade/fronteira_grade_ajuste.csv`.*

**Resposta à pergunta do E4:** não há "ajuste moderado" que preserve o
recall dentro dessa família de métodos. O que se pode escolher é o nível de
FP aceitável, e B (p98) é o ponto de maior F1 da curva no ajuste e no
teste.

### 7.10 Falsos negativos: onde os arranhões se perdem

`scripts/analise_falsos_negativos.py` classifica cada arranhão de
referência do teste não detectado por B pela etapa em que se perdeu.
Resultados em `results/m3/falsos_negativos/` (`instancias.csv`, `causas.md`).

| Causa | `scratch` (385) | `tiny-scratch` (357) | Total |
|---|---:|---:|---:|
| **não segmentado** (candidatas cobrem < 30 %) | 299 (78 %) | 327 (92 %) | 626 (84 %) |
| rejeitado: área pequena | 27 (7 %) | 17 (5 %) | 44 |
| rejeitado: entorno texturizado | 27 (7 %) | 10 (3 %) | 37 |
| rejeitado: pouco alongada | 10 (3 %) | 2 (1 %) | 12 |
| coberto parcialmente (região aprovada cobre < 30 %) | 1 | 0 | 1 |
| *detectado* | *21 (5 %)* | *1 (0 %)* | *22* |

Comprimento mediano (diagonal da caixa, px a 640): `tiny-scratch` não
segmentados têm **3,6 px**; `scratch` não segmentados têm 13,9 px, o mesmo
que os detectados (13,4 px). Para os riscos comuns, o tamanho não explica a
perda; o contraste e o fundo explicam.

![Falsos negativos](../results/m3/falsos_negativos/exemplos.png)

*Figura 8 — Recortes de arranhões perdidos, um por causa mais frequente de
cada tipo (o mais longo, para ser visível). Interpretação:*
- *`IMG_5534` (scratch, rejeitado por área): risco fino **visível**, mas
  segmentado em fragmentos de poucos pixels (amarelo), cada um abaixo da
  área mínima. É a fragmentação apontada na M2.*
- *`IMG_5510` e `IMG_5527` (tiny-scratch): pontos de 9–10 px de diagonal
  sem forma de traço. Um deles nem vira candidato e o outro é rejeitado
  por área. Estão abaixo da escala que o método resolve a 640 px.*
- *`IMG_5533` (tiny-scratch, entorno texturizado): marca colada a uma
  borda de peça. O anel de 5 px pega a borda e a regra de textura rejeita.*
- *`IMG_5553` e `IMG_5621` (scratch): a referência é uma **faixa larga**
  sobre um friso cromado ou um **vinco da carroceria**, não um traço fino.
  É um limite da anotação (§3.4).*

**Conclusão:** a regra de decisão responde por só 12 % das perdas. **O
gargalo é o realce/segmentação**, e mexer no limiar não resolve (§7.9). Isso
explica por que nem o classificador (E3) nem o fechamento (E2) melhoraram o
recall: os dois atuam depois da etapa em que 84 % dos arranhões já se
perderam.

## 8. Análise de erros, limitações e ameaças à validade

### 8.1 Fontes de erro observadas

| Erro | Onde aparece | Causa | Evidência |
|---|---|---|---|
| Arranhões que não viram candidatos (84 % dos FN) | B e C, sobretudo em fotos escuras | o realce top-hat não destaca traços de baixo contraste do fundo; baixar o limiar só traz ruído | §7.9, §7.10, Figura 8 |
| Arranhões fragmentados | B e C | o traço vira pedaços abaixo da área mínima | Figura 8 (`IMG_5534`) |
| Referência larga ou sobre vinco/friso | todas | o polígono não descreve um traço fino | §3.4, Figura 8 |
| Falsos positivos de reflexo de ambiente | B e C | bordas de reflexos não brancos têm forma de arranhão | Figuras 2 e 5 |
| Falha de segmentação em superfície curva | B e C | variações do reflexo maiores que o contraste do arranhão | Figuras 2 e 4 |
| `tiny-scratch` não detectado | B e C | 2–10 px a 640 px | §7.5 |
| Recall "por acaso" | A | manchas dilatadas cobrem arranhões vizinhos | IoU 0,011 |
| Pneu, asfalto, vãos | A | Canny responde a qualquer borda | painéis de A |

### 8.2 Limitações

- **Um único dataset e uma única câmera**, carros majoritariamente prata ou
  cinza, ao ar livre. Nada indica que os resultados valem para cores
  escuras ou saturadas, ambientes internos ou outras câmeras.
- **Referência de terceiros** sem critério documentado. Só uma amostra foi
  conferida visualmente.
- **Ajuste com 13 imagens e 14 regiões positivas:** pouco para escolher
  parâmetros (IoU de B no ajuste foi 0,097 e no teste 0,017) e
  insuficiente para treinar um classificador.
- **Detecção em foto única:** sem foto de referência do mesmo painel, os
  reflexos de ambiente são indistinguíveis de arranhões só por forma e cor.
- Não houve teste com resolução maior (que poderia ajudar os
  `tiny-scratch`).

### 8.3 Ameaças à validade

- **Reuso do conjunto de teste entre M2 e M3.** As hipóteses da M3 vieram da
  análise de falhas da M2 *no teste*. Nenhum parâmetro foi escolhido no
  teste e as escolhas da M3 favoreceram a configuração já existente (elipse,
  regra). Mesmo assim, o teste não é um conjunto nunca visto. Os números são
  uma avaliação exploratória.
- **Dependência entre imagens:** as 54 de teste vêm de poucas sessões de
  captura. O bootstrap por imagem trata as imagens como independentes, e os
  ICs reais devem ser mais largos.
- **Filtros de B ajustados com o fechamento elíptico:** na ablação E2, as
  variantes usam limiares de regra escolhidos para a elipse, o que pode
  favorecê-la. A mesma ordem nos dois conjuntos (elipse > quadrado >
  lineares) reduz, mas não elimina, essa ameaça.
- **Métrica por região sensível à tolerância** (3 px, cobertura 30 %, pureza
  50 %). As conclusões relativas (A × B × C) foram consistentes entre F1,
  FP/imagem e as regras; os valores absolutos mudariam com outra
  tolerância.

### 8.4 Detecção direta × antes/depois

Os resultados reforçam o que a devolutiva da M1 sugeria: o principal erro
restante (Figura 5) vem de estruturas que **existem na cena e não no dano**.
Com uma foto de referência do mesmo painel, alinhada (ORB + homografia), os
reflexos fixos se repetiriam e se cancelariam na diferença. O custo é exigir
captura controlada. Esse experimento ficou fora do escopo final (§1) e é a
principal melhoria proposta.

## 9. Atendimento aos objetivos, conclusão e melhorias futuras

| Objetivo / critério | Atendido? | Evidência |
|---|---|---|
| Pipeline executável da foto até uma saída verificável | **sim** | `src/executar.py`, `src/detectar.py`, Figura 1, 11 testes |
| Tratamento explícito de reflexos e junções | **sim** | 30 regiões removidas, 0 arranhões perdidos (§7.6) |
| B reduz FP/imagem em relação a A (M2) | **sim** | 8,50 → 1,54 |
| B sem reduzir o F1 (M2) | **não** | 0,114 → 0,050, IC da diferença negativo |
| Classificador sobre os descritores (M3) | **implementado; não adotado** | perdeu na validação por blocos (§7.4) |
| F1 acima do baseline A no teste (M3) | **não** | nenhuma configuração superou A no conjunto completo; B supera A só nas fotos claras (§7.7) |
| Saída em caixas para o usuário (M3) | **sim** | Figura 1 |
| Curva de sensibilidade e ajuste moderado (devolutiva M2) | **sim; ajuste moderado sem ganho** | §7.9 |
| Desagregar por cor/reflexo e mostrar o custo de reduzir FP (devolutiva M2) | **sim** | §7.1, §7.7 |
| Exemplos de falso negativo em riscos finos (devolutiva M2) | **sim** | §7.10, Figura 8 |
| Antes/depois controlado (M3) | **não feito** | removido do escopo (§1) |

**Conclusão.** Com PDI clássico, foto única e o volume de dados disponível,
é possível **localizar com alta seletividade** parte dos arranhões mais
visíveis em fotos bem iluminadas: B gera 1,5 falso positivo por imagem
contra 8,5 do baseline, e não remove arranhões nas regras de reflexo e
junção. Mas **não é possível encontrar a maioria dos arranhões**: o recall
fica em 3 %, e o baseline mais "permissivo" tem F1 maior. As ablações e a
análise de falsos negativos mostram onde está o gargalo. Não é a
morfologia (o fechamento linear não ajudou), nem a regra (o classificador
também não ajudou; a regra responde por 12 % das perdas), nem o valor do
limiar (a curva de sensibilidade não tem ponto que recupere o recall). É o
**realce**: 84 % dos arranhões não se destacam do fundo o bastante para
virar candidatos. Entre os que se destacam, **os descritores não separam
arranhões de bordas de reflexo**. Para o uso em locadora, o sistema
serve no máximo como **sinalizador de regiões suspeitas para revisão humana
em fotos bem iluminadas**. Não é um laudo: a ausência de marcação não
garante ausência de dano.

**Melhorias futuras (em ordem de impacto esperado):**
1. **Antes/depois controlado** com fotos próprias (alinhamento ORB +
   homografia + diferença), para atacar os reflexos de ambiente na origem.
2. **Realce orientado a linhas** (filtros de linha multiescala, como
   Frangi/Hessiana ou Gabor), avaliado com ablação igual à E2. O E4 mostrou
   que não adianta só mudar o limiar do top-hat; é preciso uma resposta que
   separe traços finos do fundo.
3. **Mais dados de ajuste com licença clara** (fotos próprias anotadas ou
   CarDD com licença), condição para um classificador fazer sentido.
4. **Resolução maior** e avaliação separada de `tiny-scratch`.

## 10. Evolução M1 → M2 → M3 e tratamento do feedback

| Aspecto | M1 | M2 | M3 |
|---|---|---|---|
| Escopo | risco, amassado, trinca; foto qualquer | só arranhão; close-up | igual à M2; antes/depois removido |
| Dados | Google Imagens, sem licença | 67 fotos CC BY 4.0 + polígonos | iguais (descartadas continuam fora, também do treino) |
| Método | Canny + dilatação + área | top-hat + reflexo HSV + regra | + fechamento linear (ablação) + Random Forest (ablação) + caixas |
| Avaliação | visual | IoU/Dice, P/R/F1, A × B | + IC bootstrap, ablações, validação por blocos, condições, tempo |
| Saída | caixas sem verificação | máscara + CSV | máscara + **caixas na resolução original** + CSV |

**Devolutiva da M1** (detalhada no
[relatório da M2, §2](relatorio_m2.md#2-resposta-à-devolutiva-e-evolução-desde-a-m1)):
os itens 1 a 4 (licença, escopo, referência, negativos difíceis) foram
resolvidos na M2. O item 5 (antes/depois) foi planejado para a M3 e
**não foi executado** (§1, §8.4).

**Devolutiva da M2** (íntegra em [`devolutiva_m2.md`](devolutiva_m2.md)).
O professor apontou como principal lacuna que **B reduz FP mas perde F1**,
sem superioridade global, e destacou variações de cor, reflexo e elementos
de carroceria. Ação para cada recomendação:

| # | Recomendação da devolutiva | Ação na M3 | Evidência |
|---|---|---|---|
| 1 | Não ampliar para vários danos; só localização de arranhões em close-ups, como apoio à vistoria | Escopo mantido; antes/depois retirado; uso declarado como **apoio à triagem, não laudo** | §1, README |
| 2 | Comparar A × B e, se possível, um ajuste moderado que preserve revocação sem reabrir o teste | A × B mantido no teste congelado. **B_moderado** escolhido no ajuste por critério commitado antes da execução. Resultado: nenhum ajuste da família de B preserva o recall | §6.4, §7.9, Figuras 6–7, commit `d31c881` |
| 3 | Desagregar P/R, F1, IoU/Dice por cor/reflexo; mostrar o custo de reduzir FP | Tercis de brilho, saturação (proxy de cor) e reflexo, com as 6 métricas por config; tabela "detecções perdidas por FP removido" (0,51 para B) | §7.1, §7.7, `results/m3/analise_final.md` |
| 4 | Conferir a obtenção do dataset; manter o teste congelado; documentar o papel dos polígonos e o pareamento | Download e `preparar_dados.py` reproduzem `split.csv`/`catalogo.csv` bit a bit; nenhum parâmetro escolhido no teste; nova §3.4 com o papel dos polígonos e a regra de correspondência | §3.1, §3.4, §3.6, §12.2 |
| 5 | Demonstração com máscara, marcação na lataria, verdade-terreno e interpretação dos erros; não apresentar como laudo | Figura de saída × referência com VP/FP/FN e interpretação; painéis de 8 etapas; aviso de "não é laudo" | §7.8 (Figura 2), §1 |
| — | Experimento final: A × B em conjunto congelado, ganho de precisão × perda de revocação e curva de sensibilidade | Feito como descrito | §7.1, §7.9 |
| — | Evidência mínima: tabela P/R/F1/IoU, exemplos de FN em riscos finos, documentação do acesso ao dataset | Tabela consolidada; análise de causas dos FN com recortes de `tiny-scratch`; §3.1 | §7.1, §7.10 (Figura 8), §3.1 |
| — | `docs/relatorio_m3.md` | Criado como índice apontando para este relatório (o enunciado da M3 pede `relatorio_final.md`) | [`relatorio_m3.md`](relatorio_m3.md) |
| — | Página itch.io, slides, apresentação | Pertencem à atividade M3-B | — |

**Itens do plano da M3** (relatório da M2, §8): 1 (fechamento) → E2; 2
(blocos) → §5.3; 3 (classificador) → E3; 4 (antes/depois) → não feito; 5
(caixas) → `src/detectar.py`; 6 (relatório e tag) → este documento e a tag
`m3`. O nome previsto `docs/relatorio_m3.md` virou `docs/relatorio_final.md`,
seguindo o enunciado da M3.

O histórico Git preserva cada etapa: tags `m2` e `m3`, branches `m2` e `m3`,
com um commit por parte. As decisões da M3 estão em
[`diario_m3.md`](diario_m3.md).

## 11. Contribuições e uso de IA generativa

**Contribuições.** Trabalho **individual**. Mateus Rachadel Lohn é
responsável por todas as frentes:

| Frente | Evidência |
|---|---|
| Implementação | `src/`, `scripts/` (branch `m3`: `8375681`, `9746235`, `05af76d`, `7a26eeb`, `d31c881`, `baeae85`, `e7d68ab`, `90d6f80`, `bdccd65`) |
| Dados | seleção e preparação (`scripts/preparar_dados.py`, `data/catalogo.csv`, M2) |
| Experimentos | E1–E4, `results/ablacao_fechamento/`, `results/classificador/`, `results/sensibilidade/`, `results/m3/` |
| Análise | `results/m3/analise_final.md`, §7–§8 |
| Documentação e revisão | este relatório, README, diários; revisão de cada etapa antes do commit |

**Declaração de uso de IA generativa:**

| Ferramenta | Finalidade | Materiais | Verificação |
|---|---|---|---|
| Claude Code (Anthropic, modelo Claude Opus 5.5) — M3 | mapeamento do que faltava frente ao enunciado, à rubrica e à devolutiva da M2; código do fechamento linear, do classificador, da saída em caixas e das análises; execução dos experimentos; redação deste relatório, do diário da M3 e da atualização do README | `src/pipeline.py`, `src/classificador.py`, `src/detectar.py`, `src/executar.py`, `scripts/ablacao_fechamento.py`, `scripts/treinar_classificador.py`, `scripts/analise_final.py`, `scripts/sensibilidade_limiar.py`, `scripts/analise_falsos_negativos.py`, `scripts/figura_demonstracao.py`, `configs/B_moderado.yaml`, `docs/relatorio_m3.md`, `tests/test_pipeline.py`, `configs/C_classificador.yaml`, `docs/relatorio_final.md`, `docs/diario_m3.md`, `README.md` | testes automatizados (11), conferência de que A e B reproduzem exatamente os números da M2, execução real dos comandos da §12, inspeção das figuras, revisão de cada commit por mim |
| Claude Code — M2 | planejamento, busca do dataset, código, experimentos e documentação da M2 | ver [relatório da M2, §12](relatorio_m2.md#12-declaração-de-uso-de-ia-generativa) | idem |
| (M1) ferramenta de IA generativa | estruturação da documentação | `README.md`, `docs/proposta.md` da M1 | revisão própria |

Respondo pelo conteúdo entregue e sou capaz de explicar cada operação
utilizada.

## 12. Referências e instruções de reprodução

### 12.1 Referências

- PRISMAUTO. *Car scratch Dataset*, v10. Roboflow Universe, 2025. CC BY 4.0.
  <https://universe.roboflow.com/prismauto/car-scratch-pizj9-uu3hr>.
- BREIMAN, L. Random Forests. *Machine Learning*, v. 45, n. 1, p. 5–32, 2001.
- CANNY, J. A Computational Approach to Edge Detection. *IEEE TPAMI*, v. 8,
  n. 6, 1986.
- FRANGI, A. F. et al. Multiscale Vessel Enhancement Filtering. In: *MICCAI*,
  1998 (citado como melhoria futura).
- EFRON, B.; TIBSHIRANI, R. J. *An Introduction to the Bootstrap*. Chapman &
  Hall, 1993.
- GONZALEZ, R. C.; WOODS, R. E. *Digital Image Processing*. 4. ed. Pearson,
  2018: morfologia, limiarização, representação de regiões.
- OTSU, N. A Threshold Selection Method from Gray-Level Histograms. *IEEE
  TSMC*, v. 9, n. 1, 1979.
- PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. *JMLR*, v. 12,
  p. 2825–2830, 2011.
- SOILLE, P. *Morphological Image Analysis*. 2. ed. Springer, 2003: top-hat,
  fechamentos com segmentos orientados.
- WANG, X. et al. CarDD: A New Dataset for Vision-Based Car Damage Detection.
  *IEEE T-ITS*, 2023 (citado como alternativa não utilizada).
- ZUIDERVELD, K. Contrast Limited Adaptive Histogram Equalization. In:
  *Graphics Gems IV*, 1994.
- Documentação: OpenCV 5.0, scikit-image 0.26, scikit-learn 1.8.

### 12.2 Reprodução

Ambiente usado: Windows 10, Python 3.14, versões em `requirements.txt`.
Semente: 42 (Random Forest e bootstrap). Sem GPU nem serviço externo, exceto
o download do dataset na Roboflow (conta gratuita).

```bash
pip install -r requirements.txt
python -m pytest tests                       # 11 testes; não precisam do dataset

# dados (ver §3.1): extrair o zip em data/raw/car_scratch_v10/
python scripts/preparar_dados.py

# exemplo mínimo: caixas em uma foto (não usa a referência)
python -m src.detectar --config configs/B_ajustado.yaml \
    --imagens data/car_scratch/IMG_5498.jpg --saida results/deteccao
# -> "IMG_5498: 13 regioes compativeis com arranhao"

# avaliação final (cerca de 1 min)
for c in A_baseline_m1 B_ajustado C_classificador; do
  python -m src.executar --config configs/$c.yaml --dados data/car_scratch \
      --conjunto teste --saida results/m3/teste/$c
done
python scripts/ablacao_fechamento.py --conjunto ajuste
python scripts/ablacao_fechamento.py --conjunto teste
python scripts/sensibilidade_limiar.py --conjunto ajuste   # E4: curva + B_moderado
python scripts/sensibilidade_limiar.py --conjunto teste
python scripts/sensibilidade_limiar.py --figura
python -m src.executar --config configs/B_moderado.yaml --dados data/car_scratch \
    --conjunto teste --saida results/m3/teste/B_moderado
python scripts/analise_final.py              # -> results/m3/analise_final.md
python scripts/analise_falsos_negativos.py   # -> results/m3/falsos_negativos/
python scripts/figura_demonstracao.py        # -> results/m3/demonstracao.png

# opcional: retreinar o classificador (~1 min; o modelo já está versionado)
python scripts/treinar_classificador.py
# opcional: refazer a grade de B da M2 (~10 min)
python scripts/ajustar_parametros.py
```

Os tempos por imagem variam conforme o hardware. Todas as outras métricas
são determinísticas.
