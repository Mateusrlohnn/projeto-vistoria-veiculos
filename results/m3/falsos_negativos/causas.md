# Causas dos falsos negativos — B_ajustado no teste

Gerado por `scripts/analise_falsos_negativos.py`. Cada arranhão de referência é classificado pela etapa em que se perdeu (ver docstring do script).

| causa | scratch | tiny-scratch | total |
|---|---:|---:|---:|
| nao segmentado | 299 (78 %) | 327 (92 %) | 626 |
| rejeitado: area pequena | 27 (7 %) | 17 (5 %) | 44 |
| rejeitado: entorno texturizado | 27 (7 %) | 10 (3 %) | 37 |
| detectado | 21 (5 %) | 1 (0 %) | 22 |
| rejeitado: pouco alongada | 10 (3 %) | 2 (1 %) | 12 |
| coberto parcialmente | 1 (0 %) | 0 (0 %) | 1 |

Comprimento (diagonal da caixa, px a 640) dos arranhões, mediana por tipo e causa:

| tipo | detectados | não segmentados | rejeitados |
|---|---:|---:|---:|
| scratch | 13.4 (n=21) | 13.9 (n=299) | 11.4 (n=64) |
| tiny-scratch | 5.0 (n=1) | 3.6 (n=327) | 5.0 (n=29) |
