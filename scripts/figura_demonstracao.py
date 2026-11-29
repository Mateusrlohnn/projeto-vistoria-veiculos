"""Figura de demonstracao: saida do sistema x verdade-terreno, com interpretacao dos erros.

Para cada imagem: (1) o que o usuario recebe (caixas sobre a lataria) e
(2) a conferencia contra a referencia: contorno dos arranhoes de referencia
(verde-agua), caixa azul = acerto (VP), caixa laranja = falso positivo,
arranhao de referencia sem caixa = falso negativo.

Uso:
    python scripts/figura_demonstracao.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.avaliacao import avaliar_imagem, pureza_regioes  # noqa: E402
from src.data import carregar  # noqa: E402
from src.data import ler_imagem  # noqa: E402
from src.pipeline import processar  # noqa: E402

CASOS = {
    "IMG_5498": "sucesso parcial: riscos longos em pintura lisa achados; curtos perdidos",
    "IMG_5522": "falha de decisao: bordas de reflexo de ceu/galhos aprovadas como arranhao",
    "IMG_5581": "falha de segmentacao: para-choque curvo, arranhoes sutis nao viram candidatos",
}
AZUL, LARANJA, AGUA, VERM = (224, 125, 37), (48, 114, 244), (148, 184, 0), (0, 0, 220)  # BGR


def main():
    cfg = yaml.safe_load(open("configs/B_ajustado.yaml", encoding="utf-8"))
    amostras = {s.id: s for s in carregar("data/car_scratch") if s.id in CASOS}
    fig = Figure(figsize=(12, 4.3 * len(CASOS)))
    eixos = fig.subplots(len(CASOS), 2)
    for lin, (i, txt) in enumerate(CASOS.items()):
        s = amostras[i]
        r = processar(ler_imagem(s.caminho), cfg)
        sh = r["predicao"].shape
        insts = [cv2.resize(m, (sh[1], sh[0]), interpolation=cv2.INTER_NEAREST) for m in s.instancias]
        ref = np.zeros(sh, np.uint8)
        for m in insts:
            ref |= m
        pur = pureza_regioes(r["rotulos"], ref)
        met = avaliar_imagem(r["predicao"], insts)

        saida, conf = r["img"].copy(), r["img"].copy()
        cs, _ = cv2.findContours(ref, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(conf, cs, -1, AGUA, 1)
        n = 0
        for d in r["descritores"]:
            if not d["aprovada"]:
                continue
            n += 1
            x, y, w, h = d["bbox_xywh"]
            cv2.rectangle(saida, (x - 2, y - 2), (x + w + 2, y + h + 2), VERM, 2)
            cv2.putText(saida, str(n), (x, max(y - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, VERM, 1, cv2.LINE_AA)
            cor = AZUL if pur[d["rotulo"]] >= 0.5 else LARANJA
            cv2.rectangle(conf, (x - 2, y - 2), (x + w + 2, y + h + 2), cor, 2)

        eixos[lin, 0].imshow(cv2.cvtColor(saida, cv2.COLOR_BGR2RGB))
        eixos[lin, 0].set_title(f"{i} - saida do sistema: {n} regioes marcadas", fontsize=10)
        eixos[lin, 1].imshow(cv2.cvtColor(conf, cv2.COLOR_BGR2RGB))
        eixos[lin, 1].set_title(f"conferencia: {met['detectadas']}/{met['n_ref']} arranhoes achados, "
                                f"{met['vp']} VP, {met['fp']} FP\n{txt}", fontsize=9)
        for ax in eixos[lin]:
            ax.axis("off")
    fig.suptitle("Demonstracao da configuracao final (B) no conjunto de teste\n"
                 "direita: contorno verde-agua = referencia; caixa azul = acerto; caixa laranja = falso positivo; "
                 "contorno sem caixa = falso negativo", fontsize=10)
    fig.tight_layout()
    out = Path("results/m3/demonstracao.png")
    fig.savefig(out, dpi=95)
    print(f"gravado {out}")


if __name__ == "__main__":
    main()
