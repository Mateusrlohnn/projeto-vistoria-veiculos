"""Curva de sensibilidade do limiar de segmentacao de B e escolha de B_moderado.

Atende ao experimento final recomendado na devolutiva da M2: "analise de ganho
de precisao versus perda de revocacao e curva simples de sensibilidade do
parametro", com "ajuste moderado que preserve revocacao sem reabrir o conjunto
de teste".

Parametro variado: `limiar` (percentil da resposta top-hat/black-hat). E o
parametro que mais controla a fragmentacao (relatorio final, secao 7.3).
Todo o resto de `configs/B_ajustado.yaml` fica fixo.

CRITERIO DE ESCOLHA DE B_moderado (definido antes de rodar, so no ajuste):
    entre os percentis cujo FP/imagem no AJUSTE seja <= 50 % do FP/imagem do
    baseline A no AJUSTE, escolher o de MAIOR RECALL; desempate: maior F1.
Justificativa: mantem a reducao de falsos positivos que motivou B (pelo menos
metade dos FP de A) e gasta o resto da "folga" em revocacao.

Uso:
    python scripts/sensibilidade_limiar.py --conjunto ajuste   # curva + escolha -> configs/B_moderado.yaml
    python scripts/sensibilidade_limiar.py --conjunto teste    # so registra a curva (nao escolhe nada)
    python scripts/sensibilidade_limiar.py --figura            # graficos (curva + fronteira da grade da M2)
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

PERCENTIS = [90, 92, 94, 95, 96, 97, 98, 98.5, 99, 99.5]
FRACAO_FP_MAX = 0.5
SAIDA = Path("results/sensibilidade")


def avaliar(cfg, amostras, imagens):
    met = []
    for s in amostras:
        r = processar(imagens[s.id], cfg)
        sh = r["predicao"].shape
        insts = [cv2.resize(m, (sh[1], sh[0]), interpolation=cv2.INTER_NEAREST) for m in s.instancias]
        met.append(avaliar_imagem(r["predicao"], insts))
    return resumir(met)


def arred(res):
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}


def rodar(a):
    base = yaml.safe_load(open(a.base, encoding="utf-8"))
    baseline = yaml.safe_load(open(a.baseline, encoding="utf-8"))
    ids = ler_split(a.split, a.conjunto)
    amostras = [s for s in carregar(a.dados) if s.id in ids]
    imagens = {s.id: ler_imagem(s.caminho) for s in amostras}
    print(f"{len(amostras)} imagens ({a.conjunto})")

    res_a = avaliar(baseline, amostras, imagens)
    linhas = [{"config": "A_baseline_m1", "percentil": "", **arred(res_a)}]
    for p in PERCENTIS:
        cfg = copy.deepcopy(base)
        cfg["limiar"] = f"p{p}"
        res = avaliar(cfg, amostras, imagens)
        linhas.append({"config": "B", "percentil": p, **arred(res)})
        print(f"p{p:<5} P={res['precisao']:.3f} R={res['recall']:.3f} F1={res['f1']:.3f} "
              f"IoU={res['iou_medio']:.3f} FP/img={res['fp_por_imagem']:.2f}")

    SAIDA.mkdir(parents=True, exist_ok=True)
    with open(SAIDA / f"{a.conjunto}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    if a.conjunto != "ajuste":
        return
    teto = FRACAO_FP_MAX * res_a["fp_por_imagem"]
    validos = [l for l in linhas[1:] if l["fp_por_imagem"] <= teto]
    if not validos:
        raise SystemExit("nenhum percentil atende ao criterio de FP")
    m = max(validos, key=lambda l: (l["recall"], l["f1"]))
    print(f"A no ajuste: FP/img={res_a['fp_por_imagem']:.2f} -> teto {teto:.2f}; escolhido p{m['percentil']}")

    cfg = copy.deepcopy(base)
    cfg["nome"] = "B_moderado"
    cfg["limiar"] = f"p{m['percentil']}"
    with open(a.saida_config, "w", encoding="utf-8") as fh:
        fh.write("# Gerado por scripts/sensibilidade_limiar.py: igual a B_ajustado, exceto o limiar.\n"
                 f"# Criterio (so no AJUSTE): maior recall com FP/imagem <= {FRACAO_FP_MAX:.0%} do baseline A "
                 f"({res_a['fp_por_imagem']:.2f} -> teto {teto:.2f}).\n")
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)


CORES = {"precisao": "#257de0", "recall": "#f47230", "f1": "#00b894"}  # slots 1-3 da paleta validada
TINTA, TINTA2, GRADE = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _eixo(ax):
    ax.grid(axis="y", color=GRADE, lw=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#bdbdbd")
    ax.tick_params(colors=TINTA2, labelsize=8)


def figura():
    """Curva de sensibilidade (ajuste x teste) e fronteira recall x FP da grade da M2."""
    from matplotlib.figure import Figure

    def ler(conj):
        with open(SAIDA / f"{conj}.csv", encoding="utf-8") as f:
            ls = list(csv.DictReader(f))
        return ls[0], ls[1:]

    escolhido = float(yaml.safe_load(open("configs/B_moderado.yaml", encoding="utf-8"))["limiar"][1:])
    fig = Figure(figsize=(11, 6.4))
    eixos = fig.subplots(2, 2, sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for col, conj in enumerate(["ajuste", "teste"]):
        a, ls = ler(conj)
        x = [float(l["percentil"]) for l in ls]
        top, bot = eixos[0, col], eixos[1, col]
        for k, c in CORES.items():
            y = [float(l[k]) for l in ls]
            top.plot(x, y, "o-", color=c, lw=2, ms=4, label=k)
            top.annotate(k, (x[0], y[0]), xytext=(-5, 0), textcoords="offset points",
                         color=TINTA, fontsize=8, va="center", ha="right")
        top.axhline(float(a["f1"]), color=CORES["f1"], ls=":", lw=1.2)
        top.annotate(f"F1 de A = {float(a['f1']):.3f}", (93, float(a["f1"])), xytext=(0, 3),
                     textcoords="offset points", color=TINTA2, fontsize=7.5)
        y = [float(l["fp_por_imagem"]) for l in ls]
        bot.plot(x, y, "s-", color=TINTA2, lw=2, ms=4)
        bot.axhline(float(a["fp_por_imagem"]), color=TINTA2, ls=":", lw=1.2)
        bot.annotate(f"FP/img de A = {float(a['fp_por_imagem']):.2f}", (x[0], float(a["fp_por_imagem"])),
                     xytext=(0, 3), textcoords="offset points", color=TINTA2, fontsize=7.5)
        for ax in (top, bot):
            _eixo(ax)
            ax.axvline(98, color="#9c9c9c", ls="--", lw=1)
            ax.axvline(escolhido, color=TINTA, ls="-", lw=1)
            ax.set_ylim(bottom=0)
        ytop = bot.get_ylim()[1]
        bot.text(98, ytop * 0.95, "B (p98) ", ha="right", va="top", fontsize=8, color=TINTA2)
        bot.text(escolhido, ytop * 0.70, f"B_moderado (p{escolhido:g}) ", ha="right", va="top", fontsize=8, color=TINTA)
        top.set_title(f"{conj} ({a['imagens']} imagens) - " + ("escolha" if conj == "ajuste" else "so registro"),
                      fontsize=10, color=TINTA)
        top.set_ylabel("valor da metrica", fontsize=9, color=TINTA2)
        bot.set_ylabel("FP por imagem", fontsize=9, color=TINTA2)
        bot.set_xlabel("percentil do limiar (maior = mais restritivo)", fontsize=9, color=TINTA2)
    eixos[0, 0].legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0.08, 1))
    for ax in eixos.ravel():
        ax.set_xlim(88.3, 100)
    fig.suptitle("Sensibilidade de B ao limiar de segmentacao (pontilhado = baseline A)", fontsize=12, color=TINTA)
    fig.tight_layout()
    fig.savefig(SAIDA / "curva_sensibilidade.png", dpi=110)

    # fronteira recall x FP/imagem nas 1296 configuracoes da grade da M2 (ajuste)
    with open("results/ajuste_B/grade.csv", encoding="utf-8") as f:
        g = [(float(l["fp_por_imagem"]), float(l["recall"])) for l in csv.DictReader(f)]
    a, _ = ler("ajuste")
    fr, melhor = [], -1
    for fp, r in sorted(g, key=lambda t: (t[0], -t[1])):
        if r > melhor:
            melhor = r
            fr.append((fp, r))
    fig = Figure(figsize=(7.5, 4.6))
    ax = fig.subplots()
    _eixo(ax)
    ax.grid(axis="x", color=GRADE, lw=0.8)
    ax.scatter([t[0] for t in g], [t[1] for t in g], s=10, color="#b6d5f8", lw=0, label="configuracoes da grade (1296)")
    ax.plot([t[0] for t in fr], [t[1] for t in fr], "o-", color="#257de0", lw=2, ms=4, label="fronteira (melhor recall p/ cada FP)")
    pontos = {"A (baseline)": (float(a["fp_por_imagem"]), float(a["recall"])),
              "B (escolhida por F1)": (4.5385, 0.0506)}
    for nome, (fp, r) in pontos.items():
        ax.scatter([fp], [r], s=60, color="#f47230", edgecolor="white", lw=2, zorder=5)
        ax.annotate(nome, (fp, r), xytext=(6, 4), textcoords="offset points", fontsize=8, color=TINTA)
    ax.set_xlabel("FP por imagem (ajuste)", fontsize=9, color=TINTA2)
    ax.set_ylabel("recall por regiao (ajuste)", fontsize=9, color=TINTA2)
    ax.set_ylim(0, 0.27)
    ax.set_xlim(left=0)
    ax.legend(fontsize=8, frameon=False, loc="center right")
    ax.set_title("Custo de reduzir FP: nenhuma configuracao de B alcanca o recall de A", fontsize=10, color=TINTA)
    fig.tight_layout()
    fig.savefig(SAIDA / "fronteira_grade_ajuste.png", dpi=110)
    with open(SAIDA / "fronteira_grade_ajuste.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["fp_por_imagem", "recall"])
        w.writerows([(round(fp, 4), round(r, 4)) for fp, r in fr])
    print(f"gravado {SAIDA}/curva_sensibilidade.png e fronteira_grade_ajuste.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="configs/B_ajustado.yaml")
    p.add_argument("--baseline", default="configs/A_baseline_m1.yaml")
    p.add_argument("--dados", default="data/car_scratch")
    p.add_argument("--split", default="data/split.csv")
    p.add_argument("--conjunto", default="ajuste", choices=["ajuste", "teste"])
    p.add_argument("--saida-config", default="configs/B_moderado.yaml")
    p.add_argument("--figura", action="store_true")
    a = p.parse_args()
    figura() if a.figura else rodar(a)


if __name__ == "__main__":
    main()
