"""Saida final para o usuario: caixas delimitadoras dos arranhoes em uma foto.

Nao precisa de anotacao de referencia. Recebe uma ou mais imagens, aplica o
pipeline da configuracao escolhida e grava, para cada imagem:
    <saida>/<nome>_deteccoes.jpg   foto original com as caixas desenhadas
    <saida>/<nome>_mascara.png     mascara binaria no tamanho original
    <saida>/deteccoes.json         lista de caixas (coordenadas da foto ORIGINAL)

Uso:
    python -m src.detectar --config configs/B_ajustado.yaml --imagens data/car_scratch/IMG_5498.jpg \
        --saida results/deteccao
"""
import argparse
import json
from pathlib import Path

import cv2
import yaml

from .data import ler_imagem
from .pipeline import processar

COR = (0, 0, 255)  # BGR vermelho


def caixas(resultado):
    """Caixas das regioes aprovadas, convertidas para a resolucao original."""
    s = resultado["escala"]
    out = []
    for d in resultado["descritores"]:
        if not d["aprovada"]:
            continue
        x, y, w, h = d["bbox_xywh"]
        out.append({
            "x": round(x / s), "y": round(y / s), "w": max(1, round(w / s)), "h": max(1, round(h / s)),
            "comprimento_px": round(d["eixo_maior_px"] / s, 1),
            "alongamento": d["alongamento"],
            "prob_arranhao": d.get("prob_arranhao"),
        })
    return out


def desenhar(img, cxs, espessura=None):
    out = img.copy()
    e = espessura or max(2, round(max(img.shape[:2]) / 400))
    for i, c in enumerate(cxs, 1):
        cv2.rectangle(out, (c["x"], c["y"]), (c["x"] + c["w"], c["y"] + c["h"]), COR, e)
        cv2.putText(out, str(i), (c["x"], max(c["y"] - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * e, COR, max(1, e // 2), cv2.LINE_AA)
    return out


def detectar(caminho, cfg):
    img = ler_imagem(caminho)
    r = processar(img, cfg)
    mascara = cv2.resize(r["predicao"] * 255, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    cxs = caixas(r)
    return img, mascara, cxs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/B_ajustado.yaml")
    p.add_argument("--imagens", nargs="+", required=True)
    p.add_argument("--saida", default="results/deteccao")
    a = p.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    todas = {}
    for c in a.imagens:
        img, mascara, cxs = detectar(c, cfg)
        nome = Path(c).stem
        cv2.imwrite(str(saida / f"{nome}_deteccoes.jpg"), desenhar(img, cxs), [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(saida / f"{nome}_mascara.png"), mascara)
        todas[nome] = {"imagem": str(c), "config": cfg.get("nome"), "n_arranhoes": len(cxs), "caixas": cxs}
        print(f"{nome}: {len(cxs)} regioes compativeis com arranhao")
    (saida / "deteccoes.json").write_text(json.dumps(todas, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
