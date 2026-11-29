# Vistoria Automática de Veículos — Detecção de Arranhões na Lataria

> Projeto Aplicado Longitudinal — Processamento de Imagens (PDI), 2026-02
> Etapa atual: **M3 — versão final** (tag `m3`)

## 1. Integrante

- Mateus Rachadel Lohn — [@Mateusrlohnn](https://github.com/Mateusrlohnn) (trabalho individual)

> **Não é um laudo de dano.** O sistema aponta regiões suspeitas para
> revisão humana; a ausência de marcação não garante que o painel está
> íntegro (ver [relatório §1](docs/relatorio_final.md#1-problema-contexto-objetivos-e-escopo-final)).

## 2. Problema

Locadoras precisam verificar, na devolução, se o carro voltou com avarias;
hoje isso é manual. O projeto investiga se técnicas clássicas de PDI
conseguem **localizar arranhões em uma foto próxima da lataria**,
distinguindo-os de reflexos, vãos entre peças e texturas.

## 3. Objetivos

- **Geral:** dada uma foto próxima de um painel, produzir as caixas e a
  máscara das regiões compatíveis com arranhão, com a descrição de cada
  região.
- **Específicos:** pipeline executável (realce → segmentação → morfologia →
  componentes → descritores → decisão); tratamento de reflexos e junções;
  comparação com o baseline da M1; ablações da morfologia e da decisão
  (regra × classificador); curva de sensibilidade do limiar (pedida na
  devolutiva da M2).

## 4. Entradas e saídas

| | Descrição |
|---|---|
| Entrada | foto colorida de um painel da lataria (qualquer resolução; reduzida a 640 px no maior lado) |
| Saída final | **foto com caixas** nos arranhões + `deteccoes.json` (coordenadas na resolução original) + máscara binária |
| Saída de avaliação | CSV de descritores por região (aprovada ou não, com o motivo), métricas contra a referência, painel com 8 etapas intermediárias |

## 5. Estágio atual e resultados

**Concluído (M3).** Fluxo completo da foto até as caixas, avaliado em 54
imagens de teste (743 arranhões) que não foram usadas para escolher
parâmetros:

| Config (teste) | Precisão | Recall | F1 [IC 95 %] | IoU | FP/imagem |
|---|---:|---:|---|---:|---:|
| A — baseline M1 (Canny) | 0,071 | **0,287** | **0,114** [0,080; 0,145] | 0,011 | 8,50 |
| **B — final (top-hat + regra)** | **0,170** | 0,030 | 0,050 [0,011; 0,095] | 0,017 | **1,54** |
| B_moderado — B com limiar p99,5 | 0,083 | 0,001 | 0,003 [0,000; 0,009] | 0,002 | 0,20 |
| C — B + Random Forest | 0,046 | 0,040 | 0,043 [0,017; 0,073] | 0,018 | 11,41 |

- B reduz os falsos positivos em 82 % e não perde arranhões nas regras de
  reflexo e junção, mas tem F1 menor que o baseline: **cada FP removido
  custou cerca de 0,5 arranhão não detectado**. B supera A nas fotos mais
  claras e nas mais saturadas, e com reflexo alto tem precisão 0,375
  (A: 0,074).
- **Sensibilidade (devolutiva da M2):** baixar o limiar não recupera
  recall. Nenhuma das 1296 configurações da grade passa de 0,09 de recall
  no ajuste. O "ajuste moderado" (critério fixado antes) ficou mais
  restritivo, não melhor.
- **Falsos negativos:** 84 % dos arranhões nem viram região candidata
  (92 % dos `tiny-scratch`), então o gargalo é o realce, não a regra.
- **Ablação do fechamento:** o fechamento linear orientado não melhorou o
  resultado; a elipse foi mantida.
- **Ablação da decisão:** com 14 regiões positivas no ajuste, o
  classificador perde para a regra na validação por blocos, então B ficou
  como sistema final.
- O experimento antes/depois com fotos próprias foi **retirado do escopo**
  (ver relatório §1).

Análise completa: [`docs/relatorio_final.md`](docs/relatorio_final.md).

## 6. Tecnologias

Python 3.14 · OpenCV 5.0 · scikit-image 0.26 · scikit-learn 1.8 · NumPy 2.4
· Matplotlib 3.10 · PyYAML · pytest · Jupyter. Versões fixas em
[`requirements.txt`](requirements.txt).

## 7. Estrutura

```text
projeto-vistoria-veiculos/
├── README.md
├── requirements.txt
├── configs/                     # configurações do pipeline (YAML)
│   ├── A_baseline_m1.yaml       #   A: Canny + dilatação + área (M1)
│   ├── B_proposto.yaml          #   B: ponto de partida da busca em grade
│   ├── B_ajustado.yaml          #   B: configuração FINAL (escolhida no ajuste)
│   ├── B_moderado.yaml          #   B com limiar p99,5 (curva de sensibilidade)
│   └── C_classificador.yaml     #   C: B com a regra trocada por Random Forest
├── models/classificador_C.joblib  # modelo de C (treinado só no ajuste)
├── src/
│   ├── pipeline.py              # pré-processamento, realce, reflexo, morfologia, decisão
│   ├── descritores.py           # descritores por região (unidades e cálculo)
│   ├── classificador.py         # decisão por Random Forest (config C)
│   ├── detectar.py              # CLI de uso final: foto -> caixas
│   ├── executar.py              # CLI de avaliação: config + conjunto -> métricas
│   ├── avaliacao.py             # IoU/Dice, precisão/recall/F1 por região
│   ├── data.py                  # leitura de imagens e polígonos (COCO)
│   └── visualizacao.py          # painéis de saídas intermediárias
├── scripts/
│   ├── preparar_dados.py        # filtra, recorta e divide o dataset
│   ├── ajustar_parametros.py    # M2: busca em grade de B (só ajuste)
│   ├── ablacao_fechamento.py    # M3: ablação do fechamento
│   ├── treinar_classificador.py # M3: validação por blocos + treino (só ajuste)
│   ├── analisar_resultados.py   # M2: análise A x B
│   ├── sensibilidade_limiar.py  # M3: curva de sensibilidade + B_moderado
│   ├── analise_final.py         # M3: tabela consolidada, IC, custo de FP, condições
│   ├── analise_falsos_negativos.py # M3: causa de cada arranhão perdido
│   └── figura_demonstracao.py   # M3: saída x verdade-terreno
├── data/
│   ├── catalogo.csv             # características de cada imagem usada
│   ├── split.csv                # ajuste / teste
│   ├── raw/                     # (não versionado) export da Roboflow
│   └── car_scratch/             # (não versionado) gerado por preparar_dados.py
├── results/
│   ├── m3/analise_final.md      # M3: todas as tabelas do relatório final
│   ├── m3/teste/                # M3: A, B, C no teste (métricas, descritores, máscaras)
│   ├── m3/casos/                # M3: painéis de C
│   ├── m3/falsos_negativos/     # M3: causas dos FN e recortes de riscos finos
│   ├── m3/demonstracao.png      # M3: saída x verdade-terreno
│   ├── sensibilidade/           # M3: curva do limiar e fronteira da grade
│   ├── ablacao_fechamento/      # M3: ajuste.csv, teste.csv
│   ├── classificador/           # M3: validação por blocos e resumo do treino
│   ├── deteccao/                # M3: exemplos de saída final (caixas)
│   ├── ajuste_B/                # M2: grade de parâmetros
│   ├── teste/                   # M2: experimento A x B
│   └── casos/                   # M2: painéis de sucesso e falha
├── notebooks/
│   ├── 01_experimento_preliminar.ipynb  # M1 (usava imagens removidas; ver commit 3f42cb6)
│   └── 02_pipeline_m2.ipynb             # demonstração do pipeline
├── tests/test_pipeline.py       # 11 testes com imagens sintéticas
└── docs/
    ├── relatorio_final.md       # relatório final (M3)
    ├── relatorio_m3.md          # índice (nome citado na devolutiva)
    ├── devolutiva_m2.md         # devolutiva do professor sobre a M2
    ├── diario_m3.md             # decisões da M3
    ├── relatorio_m2.md          # relatório parcial (M2)
    ├── diario_m2.md             # decisões da M2
    ├── proposta.md              # proposta (M1, revisada na M2)
    └── roteiro_video_m2.md
```

## 8. Dados

- **Dataset:** "Car scratch" v10 — PRISMAUTO, Roboflow Universe,
  licença **CC BY 4.0** —
  <https://universe.roboflow.com/prismauto/car-scratch-pizj9-uu3hr>.
- **Usado:** 67 fotos próximas da lataria (`IMG_5481`–`IMG_5667`, mesma
  câmera) com 921 polígonos de arranhão como referência. As outras 79
  imagens do export foram descartadas por licença ou origem incerta (também
  não foram usadas no treino).
- **Divisão:** 13 imagens de ajuste (parâmetros, ablação, treino do
  classificador) e 54 de teste (só avaliação), pela ordem de captura
  (`data/split.csv`).
- **Não versionado.** As imagens da M1 (Google Imagens, sem licença) foram
  removidas do repositório.

### Como obter

1. Criar conta gratuita em <https://roboflow.com> e abrir o link acima.
2. Aba **Dataset** → versão **v10** → **Download Dataset** → formato
   **COCO Segmentation** → *Download zip to computer*.
3. Extrair em `data/raw/car_scratch_v10/` (deve conter `train/` e `valid/`).
4. `python scripts/preparar_dados.py`

## 9. Instalação

```bash
git clone https://github.com/Mateusrlohnn/projeto-vistoria-veiculos.git
cd projeto-vistoria-veiculos
git checkout m3                 # versão final
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests          # 11 testes; não precisam do dataset
```

## 10. Execução

### Exemplo mínimo (uso final: foto → caixas)

```bash
python -m src.detectar --config configs/B_ajustado.yaml \
    --imagens data/car_scratch/IMG_5498.jpg --saida results/deteccao
```

Saída esperada: `IMG_5498: 13 regioes compativeis com arranhao` e, em
`results/deteccao/`, `IMG_5498_deteccoes.jpg` (caixas), `IMG_5498_mascara.png`
e `deteccoes.json`. Funciona com qualquer foto, sem anotação.

### Reproduzir a avaliação final

```bash
python scripts/preparar_dados.py                     # após baixar o zip (seção 8)
for c in A_baseline_m1 B_ajustado C_classificador; do
  python -m src.executar --config configs/$c.yaml --dados data/car_scratch \
      --conjunto teste --saida results/m3/teste/$c
done
python scripts/ablacao_fechamento.py --conjunto ajuste
python scripts/ablacao_fechamento.py --conjunto teste
python scripts/sensibilidade_limiar.py --conjunto ajuste   # curva + B_moderado (só ajuste)
python scripts/sensibilidade_limiar.py --conjunto teste    # registro
python scripts/sensibilidade_limiar.py --figura
python -m src.executar --config configs/B_moderado.yaml --dados data/car_scratch \
    --conjunto teste --saida results/m3/teste/B_moderado
python scripts/analise_final.py                      # -> results/m3/analise_final.md
python scripts/analise_falsos_negativos.py           # -> results/m3/falsos_negativos/
python scripts/figura_demonstracao.py                # -> results/m3/demonstracao.png

# opcionais
python scripts/treinar_classificador.py              # retreina C (~1 min; semente 42)
python scripts/ajustar_parametros.py                 # refaz a grade de B (~10 min)
```

Painel com as 8 etapas de uma imagem:

```bash
python -m src.executar --config configs/B_ajustado.yaml --dados data/car_scratch \
    --conjunto teste --ids IMG_5498 --figuras 1 --saida results/exemplo
```

## 11. Resultados

- **Relatório final:** [`docs/relatorio_final.md`](docs/relatorio_final.md)
  — protocolo, pipeline, baseline, ablações, tabela consolidada, sucessos e
  falhas, condições de aquisição, limitações e conclusão.
- **Tabelas:** [`results/m3/analise_final.md`](results/m3/analise_final.md).
- **Figuras:** `results/m3/demonstracao.png` (saída × verdade-terreno),
  `results/sensibilidade/` (curva e fronteira),
  `results/m3/falsos_negativos/exemplos.png` (riscos finos perdidos),
  `results/deteccao/` (caixas), `results/casos/` e `results/m3/casos/` (painéis).

## 12. Vídeos

- M1: <https://youtu.be/IxA_tRpA2tM>
- M2: <https://youtu.be/tvHNU4oYpIA>
- M3: *(atividade M3-B; link a incluir)*

## 13. Documentação

- [`docs/relatorio_final.md`](docs/relatorio_final.md) — relatório final (M3).
- [`docs/diario_m3.md`](docs/diario_m3.md) — decisões da M3.
- [`docs/devolutiva_m2.md`](docs/devolutiva_m2.md) — devolutiva da M2; resposta item a item no [relatório §10](docs/relatorio_final.md#10-evolução-m1--m2--m3-e-tratamento-do-feedback).
- [`docs/relatorio_m2.md`](docs/relatorio_m2.md) — relatório parcial da M2.
- [`docs/diario_m2.md`](docs/diario_m2.md) — decisões da M2.
- [`docs/proposta.md`](docs/proposta.md) — proposta técnica (revisada na M2).
- Evolução M1 → M2 → M3: [relatório final §10](docs/relatorio_final.md#10-evolução-m1--m2--m3-e-tratamento-do-feedback).

## 14. Uso de Inteligência Artificial

Na M1, usei uma ferramenta de IA generativa para estruturar a documentação.
Na M2 e na M3, usei o **Claude Code (Anthropic)** para planejamento,
código, execução dos experimentos e redação da documentação. Verifiquei
tudo com testes automatizados, reexecução dos comandos (A e B reproduzem a
M2 exatamente) e inspeção das saídas, e revisei e aprovei cada etapa.
Detalhes no [relatório final, §11](docs/relatorio_final.md#11-contribuições-e-uso-de-ia-generativa).
