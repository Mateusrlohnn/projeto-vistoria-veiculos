# Análise final (M3) — conjunto de teste

Gerado por `scripts/analise_final.py`. Teste: 54 imagens (`data/split.csv`), 743 instâncias de arranhão de referência. Nenhum parâmetro foi escolhido com estes dados.

## 1. Tabela consolidada

| config | precisão | recall | F1 | IC 95 % F1 | IoU médio | Dice médio | regiões preditas | VP | FP/imagem | tempo/imagem (ms) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| A — baseline (M1) | 0.071 | 0.287 | 0.114 | [0.080; 0.145] | 0.011 | 0.022 | 494 | 35 | 8.50 | 70 |
| B — regra (M2, final) | 0.170 | 0.030 | 0.050 | [0.011; 0.095] | 0.017 | 0.027 | 100 | 17 | 1.54 | 254 |
| C — B + classificador | 0.046 | 0.040 | 0.043 | [0.017; 0.073] | 0.018 | 0.031 | 646 | 30 | 11.41 | 315 |

IC por bootstrap de imagens (2000 reamostragens, semente 42). Tempo: média por imagem de `processar` (sem leitura de disco), Intel Core i5-10300H, 16 GB, Windows 10, Python 3.14, execução sequencial.

## 2. Diferenças pareadas de F1

| comparação | ΔF1 observado | IC 95 % | proporção de reamostragens com Δ > 0 |
|---|---:|---|---:|
| B_ajustado − A_baseline_m1 | -0.063 | [-0.114; -0.006] | 0.02 |
| C_classificador − B_ajustado | -0.007 | [-0.032; 0.016] | 0.28 |
| C_classificador − A_baseline_m1 | -0.070 | [-0.112; -0.026] | 0.00 |

## 3. Ablação do fechamento (só a operação `fechar` muda; resto = B)

| variante | F1 ajuste | F1 teste | recall teste | precisão teste | FP/imagem teste |
|---|---:|---:|---:|---:|---:|
| sem_fechamento | 0.053 | 0.033 | 0.019 | 0.144 | 1.98 |
| elipse_5 | 0.076 | 0.050 | 0.030 | 0.170 | 1.54 |
| quadrado_5 | 0.069 | 0.048 | 0.028 | 0.152 | 1.65 |
| linha_7 | 0.059 | 0.036 | 0.021 | 0.105 | 2.20 |
| linha_9 | 0.049 | 0.038 | 0.023 | 0.107 | 2.17 |
| linha_11 | 0.056 | 0.038 | 0.023 | 0.113 | 1.89 |
| linha_15 | 0.048 | 0.038 | 0.023 | 0.121 | 1.74 |

## 4. Classificador × regra na validação por blocos (ajuste)

294 regiões candidatas, 14 positivas; 4 blocos de captura; hiperparâmetros escolhidos: `{'max_depth': None, 'min_samples_leaf': 3, 'class_weight': 'balanced'}`, limiar 0.05.

| decisão | F1 médio ± desvio | precisão média | recall médio | FP/imagem |
|---|---|---:|---:|---:|
| regra (B) | 0.088 ± 0.050 | 0.243 | 0.098 | 4.71 |
| Random Forest (C) | 0.073 ± 0.048 | 0.077 | 0.103 | 10.10 |

Importância dos atributos (modelo final): textura_entorno 0.20, intensidade_media 0.14, saturacao_media 0.09, orientacao_abs 0.09, contraste_local 0.07, eixo_menor_px 0.05.

## 5. Recall por tipo de anotação

| config | tipo | detectadas | total | recall |
|---|---|---:|---:|---:|
| A_baseline_m1 | scratch | 132 | 385 | 0.343 |
| A_baseline_m1 | tiny-scratch | 81 | 357 | 0.227 |
| B_ajustado | scratch | 21 | 385 | 0.055 |
| B_ajustado | tiny-scratch | 1 | 357 | 0.003 |
| C_classificador | scratch | 29 | 385 | 0.075 |
| C_classificador | tiny-scratch | 1 | 357 | 0.003 |

## 6. Desempenho por condição de aquisição

Brilho = média do canal V (HSV); reflexo = fração de pixels com V ≥ 230 e S ≤ 40 (`data/catalogo.csv`). Grupos pequenos: leitura apenas descritiva.

| condição | imagens | F1 A | FP/img A | F1 B | FP/img B | F1 C | FP/img C |
|---|---:|---:|---:|---:|---:|---:|---:|
| brilho baixo (< 143) | 18 | 0.124 | 11.44 | 0.000 | 0.00 | 0.010 | 8.83 |
| brilho médio (143–161) | 18 | 0.131 | 7.11 | 0.018 | 0.67 | 0.027 | 10.89 |
| brilho alto (≥ 161) | 18 | 0.079 | 6.94 | 0.102 | 3.94 | 0.074 | 14.50 |
| reflexo ≤ mediana (0.0251) | 27 | 0.092 | 8.48 | 0.055 | 2.48 | 0.047 | 13.85 |
| reflexo > mediana (0.0251) | 27 | 0.132 | 8.52 | 0.044 | 0.59 | 0.033 | 8.96 |

## 7. Regiões candidatas por motivo de decisão

Pureza ≥ 0,5 = região sobre arranhão real.

| config | motivo | regiões | reais | % reais |
|---|---|---:|---:|---:|
| A_baseline_m1 | arranhao | 494 | 35 | 7.1 |
| A_baseline_m1 | area pequena | 34 | 4 | 11.8 |
| B_ajustado | area pequena | 3732 | 85 | 2.3 |
| B_ajustado | entorno texturizado | 877 | 14 | 1.6 |
| B_ajustado | pouco alongada | 818 | 16 | 2.0 |
| B_ajustado | arranhao | 100 | 17 | 17.0 |
| B_ajustado | reflexo | 24 | 0 | 0.0 |
| B_ajustado | juncao de pecas | 6 | 0 | 0.0 |
| C_classificador | area pequena | 3732 | 85 | 2.3 |
| C_classificador | classificador | 1179 | 17 | 1.4 |
| C_classificador | arranhao | 646 | 30 | 4.6 |

## 8. Imagens extremas (B_ajustado)

| id | IoU | detectadas/ref | VP | FP |
|---|---:|---:|---:|---:|
| IMG_5502 | 0.377 | 1/1 | 1 | 1 |
| IMG_5521 | 0.223 | 2/20 | 2 | 0 |
| IMG_5498 | 0.222 | 7/15 | 7 | 6 |
| IMG_5547 | 0.051 | 9/60 | 3 | 11 |
| IMG_5522 | 0.022 | 1/7 | 1 | 14 |
| IMG_5579 | 0.000 | 0/2 | 0 | 1 |
| IMG_5581 | 0.000 | 0/25 | 0 | 0 |
| IMG_5620 | 0.000 | 0/5 | 0 | 0 |
| IMG_5621 | 0.000 | 0/7 | 0 | 0 |
| IMG_5667 | 0.000 | 0/8 | 0 | 1 |
