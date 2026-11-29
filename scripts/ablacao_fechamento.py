"""Ablacao do fechamento morfologico da configuracao B.

Pergunta tecnica: a forma do elemento estruturante do fechamento muda a
fragmentacao dos arranhoes (e com isso o recall) quando todo o resto do
pipeline fica fixo?

Parte de `configs/B_ajustado.yaml` e troca SOMENTE a operacao `fechar`
(segmentacao, reflexo e regra de decisao identicos). Variantes:
  - sem_fechamento        (remove o componente)
  - elipse_5              (configuracao da M2 = referencia)
  - quadrado_5
  - linha_L, L em {7, 9, 11, 15}  (uniao de fechamentos lineares em 8 angulos)

Rodar primeiro com --conjunto ajuste (escolha); o teste so e rodado depois de
congelar a escolha, para registrar o efeito em dados nao usados no ajuste.

Uso:
    python scripts/ablacao_fechamento.py --conjunto ajuste --saida results/ablacao_fechamento
"""
import argparse
import copy
import csv
import sys
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.avaliacao import avaliar_imagem, resumir  # noqa: E402
from src.data import carregar, ler_imagem  # noqa: E402
from src.executar import ler_split  # noqa: E402
from src.pipeline import processar  # noqa: E402

VARIANTES = {
    "sem_fechamento": None,
    "elipse_5": {"op": "fechar", "kernel": 5, "iter": 1, "forma": "elipse"},
    "quadrado_5": {"op": "fechar", "kernel": 5, "iter": 1, "forma": "quadrado"},
    "linha_7": {"op": "fechar", "kernel": 7, "iter": 1, "forma": "linha", "angulos": 8},
    "linha_9": {"op": "fechar", "kernel": 9, "iter": 1, "forma": "linha", "angulos": 8},
    "linha_11": {"op": "fechar", "kernel": 11, "iter": 1, "forma": "linha", "angulos": 8},
    "linha_15": {"op": "fechar", "kernel": 15, "iter": 1, "forma": "linha", "angulos": 8},
}


def config_variante(base, op):
    cfg = copy.deepcopy(base)
    morf = [o for o in cfg["morfologia"] if o["op"] != "fechar"]
    if op is not None:
        morf.append(op)
    cfg["morfologia"] = morf
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="configs/B_ajustado.yaml")
    p.add_argument("--dados", default="data/car_scratch")
    p.add_argument("--split", default="data/split.csv")
    p.add_argument("--conjunto", default="ajuste", choices=["ajuste", "teste"])
    p.add_argument("--saida", default="results/ablacao_fechamento")
    a = p.parse_args()

    base = yaml.safe_load(open(a.base, encoding="utf-8"))
    ids = ler_split(a.split, a.conjunto)
    amostras = [s for s in carregar(a.dados) if s.id in ids]
    print(f"{len(amostras)} imagens ({a.conjunto})")

    linhas = []
    for nome, op in VARIANTES.items():
        cfg = config_variante(base, op)
        met = []
        for s in amostras:
            r = processar(ler_imagem(s.caminho), cfg)
            sh = r["predicao"].shape
            insts = [cv2.resize(m, (sh[1], sh[0]), interpolation=cv2.INTER_NEAREST) for m in s.instancias]
            met.append(avaliar_imagem(r["predicao"], insts))
        res = resumir(met)
        linhas.append({"variante": nome, **{k: round(v, 4) if isinstance(v, float) else v
                                             for k, v in res.items()}})
        print(f"{nome:15s} P={res['precisao']:.3f} R={res['recall']:.3f} F1={res['f1']:.3f} "
              f"IoU={res['iou_medio']:.3f} FP/img={res['fp_por_imagem']:.2f}")

    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    with open(saida / f"{a.conjunto}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


if __name__ == "__main__":
    main()
