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
    python scripts/sensibilidade_limiar.py --figura            # grafico a partir dos dois CSV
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


def figura():
    from matplotlib.figure import Figure

    def ler(conj):
        with open(SAIDA / f"{conj}.csv", encoding="utf-8") as f:
            ls = list(csv.DictReader(f))
        return ls[0], ls[1:]

    fig = Figure(figsize=(11, 4.2))
    eixos = fig.subplots(1, 2)
    cores = {"precisao": "#2a6fdb", "recall": "#d9480f", "f1": "#2b8a3e"}
    escolhido = yaml.safe_load(open("configs/B_moderado.yaml", encoding="utf-8"))["limiar"][1:]
    for ax, conj in zip(eixos, ["ajuste", "teste"]):
        a, ls = ler(conj)
        x = [float(l["percentil"]) for l in ls]
        for k, c in cores.items():
            ax.plot(x, [float(l[k]) for l in ls], "o-", color=c, label=k, lw=1.8, ms=4)
            ax.axhline(float(a[k]), color=c, ls=":", lw=1)
        ax.axvline(98, color="0.5", ls="--", lw=1)
        ax.axvline(float(escolhido), color="0.2", ls="-", lw=1)
        ax.text(98, ax.get_ylim()[1] * 0.97, " B", color="0.4", va="top", fontsize=9)
        ax.text(float(escolhido), ax.get_ylim()[1] * 0.90, " B_moderado", color="0.2", va="top", fontsize=9)
        ax2 = ax.twinx()
        ax2.plot(x, [float(l["fp_por_imagem"]) for l in ls], "s--", color="0.55", ms=3, lw=1, label="FP/imagem")
        ax2.axhline(float(a["fp_por_imagem"]), color="0.55", ls=":", lw=1)
        ax2.set_ylabel("FP por imagem", color="0.4")
        ax.set_xlabel("percentil do limiar (maior = mais restritivo)")
        ax.set_title(f"{conj} ({a['imagens']} imagens)" + (" - escolha" if conj == "ajuste" else " - so registro"))
        ax.set_ylim(bottom=0)
        ax2.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        if conj == "ajuste":
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    fig.suptitle("Sensibilidade de B ao limiar (pontilhado = baseline A)", fontsize=12)
    fig.tight_layout()
    fig.savefig(SAIDA / "curva_sensibilidade.png", dpi=110)
    print(f"gravado {SAIDA / 'curva_sensibilidade.png'}")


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
