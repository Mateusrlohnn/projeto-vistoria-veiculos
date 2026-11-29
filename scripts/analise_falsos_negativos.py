"""Por que a configuracao final perde arranhoes? Causa de cada falso negativo.

Para cada arranhao de referencia NAO detectado (cobertura < 30 % da predicao
dilatada 3 px, mesma regra de src/avaliacao.py) no conjunto de teste,
classifica a causa pela etapa em que ele se perdeu:

  - "nao segmentado": as regioes candidatas (apos morfologia) cobrem < 30 %
    do arranhao -> perdido no realce/limiar/morfologia;
  - "rejeitado: <motivo>": as candidatas cobrem >= 30 %, mas foram rejeitadas;
    o motivo e o da regiao que mais cobre o arranhao (area pequena,
    pouco alongada, entorno texturizado, ...);
  - "coberto parcialmente": a regiao principal foi aprovada, mas cobre < 30 %.

Saidas (results/m3/falsos_negativos/):
  instancias.csv   uma linha por arranhao de referencia (detectado ou nao, causa)
  causas.md        tabela de causas por tipo de anotacao
  exemplos.png     recortes de arranhoes perdidos, finos (tiny-scratch) e comuns

Uso:
    python scripts/analise_falsos_negativos.py --config configs/B_ajustado.yaml
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analisar_resultados import instancias_por_tipo  # noqa: E402
from src.data import ler_imagem  # noqa: E402
from src.executar import ler_split  # noqa: E402
from src.pipeline import processar  # noqa: E402

TOL, COB = 3, 0.3
SE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TOL + 1,) * 2)
VERDE, VERMELHO, AMARELO = (0, 200, 0), (0, 0, 255), (0, 215, 255)  # BGR


def causa(m, r):
    """Classifica um arranhao (mascara 0/1 na escala do pipeline)."""
    pred_d = cv2.dilate(r["predicao"], SE)
    if pred_d[m == 1].mean() >= COB:
        return "detectado", None
    cand_d = cv2.dilate((r["rotulos"] > 0).astype(np.uint8), SE)
    if cand_d[m == 1].mean() < COB:
        return "nao segmentado", None
    # regiao candidata que mais cobre o arranhao (com tolerancia)
    mm = cv2.dilate(m, SE)
    rot = r["rotulos"][mm == 1]
    rot = rot[rot > 0]
    principal = Counter(rot.tolist()).most_common(1)[0][0]
    d = next(d for d in r["descritores"] if d["rotulo"] == principal)
    if d["aprovada"]:  # regiao aprovada, mas cobre < 30 % do arranhao
        return "coberto parcialmente", d
    return f"rejeitado: {d['motivo']}", d


def recorte(r, m, lado=96):
    """Recorte centrado no arranhao: foto + contorno da referencia (verde),
    candidatas rejeitadas (amarelo) e predicao (vermelho). Ampliado 3x."""
    ys, xs = np.nonzero(m)
    cy, cx = int(ys.mean()), int(xs.mean())
    h, w = m.shape
    y0 = int(np.clip(cy - lado // 2, 0, h - lado))
    x0 = int(np.clip(cx - lado // 2, 0, w - lado))
    sl = (slice(y0, y0 + lado), slice(x0, x0 + lado))
    foto = r["img"][sl].copy()
    big = lambda im: cv2.resize(im, (lado * 3, lado * 3), interpolation=cv2.INTER_NEAREST)
    a = big(foto)
    b = big(foto)
    for masc, cor in [((r["rotulos"] > 0).astype(np.uint8) & (1 - r["predicao"]), AMARELO),
                      (r["predicao"], VERMELHO), (m, VERDE)]:
        cs, _ = cv2.findContours(big(masc[sl].astype(np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(b, cs, -1, cor, 2)
    return np.hstack([a, np.full((lado * 3, 6, 3), 255, np.uint8), b])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/B_ajustado.yaml")
    p.add_argument("--dados", default="data/car_scratch")
    p.add_argument("--split", default="data/split.csv")
    p.add_argument("--saida", default="results/m3/falsos_negativos")
    a = p.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    ids = sorted(ler_split(a.split, "teste"))
    por_img = instancias_por_tipo(a.dados)
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)

    linhas, exemplos = [], []
    for i in ids:
        r = processar(ler_imagem(Path(a.dados) / f"{i}.jpg"), cfg)
        sh = r["predicao"].shape
        for k, (tipo, m0) in enumerate(por_img.get(i, [])):
            m = cv2.resize(m0, (sh[1], sh[0]), interpolation=cv2.INTER_NEAREST)
            if not m.any():
                continue
            c, d = causa(m, r)
            ys, xs = np.nonzero(m)
            comp = float(np.hypot(np.ptp(xs) + 1, np.ptp(ys) + 1))
            linhas.append({"id": i, "instancia": k, "tipo": tipo, "area_px": int(m.sum()),
                           "comprimento_px": round(comp, 1), "causa": c,
                           "regiao_area_px": d["area_px"] if d else "",
                           "regiao_alongamento": d["alongamento"] if d else ""})
            if c != "detectado":
                exemplos.append((tipo, c, comp, i, k, r, m))

    with open(saida / "instancias.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    tipos = sorted({l["tipo"] for l in linhas})
    causas = [c for c, _ in Counter(l["causa"] for l in linhas).most_common()]
    out = [f"# Causas dos falsos negativos — {cfg.get('nome')} no teste", "",
           "Gerado por `scripts/analise_falsos_negativos.py`. Cada arranhão de referência é classificado "
           "pela etapa em que se perdeu (ver docstring do script).", "",
           "| causa | " + " | ".join(tipos) + " | total |", "|---|" + "---:|" * (len(tipos) + 1)]
    for c in causas:
        cel = [sum(1 for l in linhas if l["causa"] == c and l["tipo"] == t) for t in tipos]
        out.append(f"| {c} | " + " | ".join(f"{n} ({100 * n / sum(1 for l in linhas if l['tipo'] == t):.0f} %)"
                                             for n, t in zip(cel, tipos)) + f" | {sum(cel)} |")
    out += ["", "Comprimento (diagonal da caixa, px a 640) dos arranhões, mediana por tipo e causa:", "",
            "| tipo | detectados | não segmentados | rejeitados |", "|---|---:|---:|---:|"]
    for t in tipos:
        def med(f):
            v = [l["comprimento_px"] for l in linhas if l["tipo"] == t and f(l["causa"])]
            return f"{np.median(v):.1f} (n={len(v)})" if v else "-"
        out.append(f"| {t} | {med(lambda c: c == 'detectado')} | {med(lambda c: c == 'nao segmentado')} | "
                   f"{med(lambda c: c.startswith('rejeitado'))} |")
    (saida / "causas.md").write_text("\n".join(out) + "\n", encoding="utf-8")

    # figura: para cada tipo, um exemplo de cada uma das 3 causas mais frequentes daquele tipo
    # (o de maior comprimento, para ser visivel no recorte) -> escolha deterministica
    from matplotlib.figure import Figure
    sel = []
    for t in tipos:
        cs = [c for c, _ in Counter(e[1] for e in exemplos if e[0] == t).most_common(3)]
        for c in cs:
            sel.append(max((e for e in exemplos if e[0] == t and e[1] == c), key=lambda e: e[2]))
    fig = Figure(figsize=(12, 2.9 * ((len(sel) + 1) // 2)))
    eixos = fig.subplots((len(sel) + 1) // 2, 2).ravel()
    for ax, (t, c, comp, i, k, r, m) in zip(eixos, sel):
        ax.imshow(cv2.cvtColor(recorte(r, m), cv2.COLOR_BGR2RGB))
        ax.set_title(f"{i} · {t} · {comp:.0f} px · {c}", fontsize=9)
        ax.axis("off")
    for ax in eixos[len(sel):]:
        ax.axis("off")
    fig.suptitle("Arranhões perdidos pela configuração final (teste). Recorte 96×96 px a 640, ampliado 3×.\n"
                 "Esquerda: foto. Direita: referência (verde), candidatas rejeitadas (amarelo), predição (vermelho).",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(saida / "exemplos.png", dpi=100)
    print((saida / "causas.md").read_text(encoding="utf-8").encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
