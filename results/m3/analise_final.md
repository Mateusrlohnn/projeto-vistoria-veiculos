# Análise final (M3) — conjunto de teste

Gerado por `scripts/analise_final.py`. Teste: 54 imagens (`data/split.csv`), 743 instâncias de arranhão de referência. Nenhum parâmetro foi escolhido com estes dados.

## 1. Tabela consolidada

| config | precisão | recall | F1 | IC 95 % F1 | IoU médio | Dice médio | regiões preditas | VP | FP/imagem | tempo/imagem (ms) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| A — baseline (M1) | 0.071 | 0.287 | 0.114 | [0.080; 0.145] | 0.011 | 0.022 | 494 | 35 | 8.50 | 70 |
| B — regra (M2, final) | 0.170 | 0.030 | 0.050 | [0.011; 0.095] | 0.017 | 0.027 | 100 | 17 | 1.54 | 254 |
| B_moderado — B com limiar p99,5 | 0.083 | 0.001 | 0.003 | [0.000; 0.009] | 0.002 | 0.003 | 12 | 1 | 0.20 | 86 |
| C — B + classificador | 0.046 | 0.040 | 0.043 | [0.017; 0.073] | 0.018 | 0.031 | 646 | 30 | 11.41 | 315 |

IC por bootstrap de imagens (2000 reamostragens, semente 42). Tempo: média por imagem de `processar` (sem leitura de disco), Intel Core i5-10300H, 16 GB, Windows 10, Python 3.14, execução sequencial.

## 2. Diferenças pareadas de F1

| comparação | ΔF1 observado | IC 95 % | proporção de reamostragens com Δ > 0 |
|---|---:|---|---:|
| B_ajustado − A_baseline_m1 | -0.063 | [-0.114; -0.006] | 0.02 |
| B_moderado − B_ajustado | -0.048 | [-0.091; -0.009] | 0.00 |
| C_classificador − B_ajustado | -0.007 | [-0.032; 0.016] | 0.28 |
| C_classificador − A_baseline_m1 | -0.070 | [-0.112; -0.026] | 0.00 |

## 2b. Custo de reduzir falsos positivos (em relação a A)

Quantos arranhões detectados se perdem para cada falso positivo removido.

| config | FP removidos | detecções perdidas | detecções perdidas por FP removido | VP perdidos |
|---|---:|---:|---:|---:|
| B_ajustado | 376 | 191 | 0.51 | 18 |
| B_moderado | 448 | 212 | 0.47 | 34 |
| C_classificador | -157 | 183 | — (FP aumentou) | 5 |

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
| B_moderado | scratch | 1 | 385 | 0.003 |
| B_moderado | tiny-scratch | 0 | 357 | 0.000 |
| C_classificador | scratch | 29 | 385 | 0.075 |
| C_classificador | tiny-scratch | 1 | 357 | 0.003 |

## 6. Desempenho por condição de aquisição

Tercis do teste em `data/catalogo.csv`: brilho = média do canal V (HSV); saturação = média do canal S (proxy de cor: o conjunto é quase todo prata/cinza/branco, saturação baixa = cinza); reflexo = fração de pixels com V ≥ 230 e S ≤ 40. 18 imagens por grupo: leitura descritiva.

| condição | config | precisão | recall | F1 | IoU médio | Dice médio | FP/imagem |
|---|---|---:|---:|---:|---:|---:|---:|
| brilho baixo (< 143) (18) | A_baseline_m1 | 0.072 | 0.439 | 0.124 | 0.015 | 0.028 | 11.44 |
| brilho baixo (< 143) (18) | B_ajustado | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.00 |
| brilho baixo (< 143) (18) | B_moderado | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.00 |
| brilho baixo (< 143) (18) | C_classificador | 0.012 | 0.008 | 0.010 | 0.001 | 0.002 | 8.83 |
| brilho médio (143–161) (18) | A_baseline_m1 | 0.086 | 0.280 | 0.131 | 0.014 | 0.025 | 7.11 |
| brilho médio (143–161) (18) | B_ajustado | 0.143 | 0.009 | 0.018 | 0.021 | 0.030 | 0.67 |
| brilho médio (143–161) (18) | B_moderado | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.06 |
| brilho médio (143–161) (18) | C_classificador | 0.049 | 0.019 | 0.027 | 0.030 | 0.051 | 10.89 |
| brilho alto (≥ 161) (18) | A_baseline_m1 | 0.053 | 0.152 | 0.079 | 0.006 | 0.012 | 6.94 |
| brilho alto (≥ 161) (18) | B_ajustado | 0.174 | 0.072 | 0.102 | 0.030 | 0.051 | 3.94 |
| brilho alto (≥ 161) (18) | B_moderado | 0.091 | 0.004 | 0.007 | 0.005 | 0.010 | 0.56 |
| brilho alto (≥ 161) (18) | C_classificador | 0.065 | 0.087 | 0.074 | 0.022 | 0.039 | 14.50 |
| saturação baixo (< 24) (18) | A_baseline_m1 | 0.139 | 0.286 | 0.187 | 0.012 | 0.024 | 7.56 |
| saturação baixo (< 24) (18) | B_ajustado | 0.121 | 0.052 | 0.072 | 0.018 | 0.031 | 3.22 |
| saturação baixo (< 24) (18) | B_moderado | 0.091 | 0.004 | 0.008 | 0.005 | 0.010 | 0.56 |
| saturação baixo (< 24) (18) | C_classificador | 0.047 | 0.075 | 0.058 | 0.016 | 0.030 | 15.72 |
| saturação médio (24–33) (18) | A_baseline_m1 | 0.065 | 0.363 | 0.110 | 0.016 | 0.029 | 8.78 |
| saturação médio (24–33) (18) | B_ajustado | 0.250 | 0.009 | 0.017 | 0.021 | 0.030 | 0.33 |
| saturação médio (24–33) (18) | B_moderado | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.06 |
| saturação médio (24–33) (18) | C_classificador | 0.079 | 0.027 | 0.040 | 0.030 | 0.050 | 7.11 |
| saturação alto (≥ 33) (18) | A_baseline_m1 | 0.012 | 0.224 | 0.023 | 0.006 | 0.012 | 9.17 |
| saturação alto (≥ 33) (18) | B_ajustado | 0.269 | 0.026 | 0.048 | 0.012 | 0.020 | 1.06 |
| saturação alto (≥ 33) (18) | B_moderado | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.00 |
| saturação alto (≥ 33) (18) | C_classificador | 0.024 | 0.019 | 0.021 | 0.007 | 0.013 | 11.39 |
| reflexo baixo (< 0.016) (18) | A_baseline_m1 | 0.050 | 0.159 | 0.076 | 0.006 | 0.011 | 7.33 |
| reflexo baixo (< 0.016) (18) | B_ajustado | 0.108 | 0.045 | 0.063 | 0.017 | 0.029 | 3.22 |
| reflexo baixo (< 0.016) (18) | B_moderado | 0.111 | 0.003 | 0.007 | 0.005 | 0.010 | 0.44 |
| reflexo baixo (< 0.016) (18) | C_classificador | 0.033 | 0.062 | 0.043 | 0.007 | 0.013 | 16.39 |
| reflexo médio (0.016–0.034) (18) | A_baseline_m1 | 0.083 | 0.362 | 0.136 | 0.016 | 0.030 | 9.78 |
| reflexo médio (0.016–0.034) (18) | B_ajustado | 0.091 | 0.000 | 0.000 | 0.001 | 0.002 | 0.56 |
| reflexo médio (0.016–0.034) (18) | B_moderado | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.00 |
| reflexo médio (0.016–0.034) (18) | C_classificador | 0.055 | 0.023 | 0.032 | 0.026 | 0.042 | 9.61 |
| reflexo alto (≥ 0.034) (18) | A_baseline_m1 | 0.074 | 0.374 | 0.123 | 0.013 | 0.025 | 8.39 |
| reflexo alto (≥ 0.034) (18) | B_ajustado | 0.375 | 0.038 | 0.069 | 0.033 | 0.051 | 0.83 |
| reflexo alto (≥ 0.034) (18) | B_moderado | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.17 |
| reflexo alto (≥ 0.034) (18) | C_classificador | 0.063 | 0.030 | 0.041 | 0.020 | 0.037 | 8.22 |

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
| B_moderado | area pequena | 1185 | 27 | 2.3 |
| B_moderado | entorno texturizado | 328 | 10 | 3.0 |
| B_moderado | pouco alongada | 179 | 5 | 2.8 |
| B_moderado | arranhao | 12 | 1 | 8.3 |
| B_moderado | reflexo | 9 | 0 | 0.0 |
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
