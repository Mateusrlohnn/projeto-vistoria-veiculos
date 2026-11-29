"""Analise consolidada da M3 (gera results/m3/analise_final.md).

Le:
  results/m3/teste/<config>/       saidas de src.executar no conjunto de teste
  results/ablacao_fechamento/      ablacao do fechamento (ajuste e teste)
  results/classificador/           validacao por blocos do classificador (ajuste)
  data/catalogo.csv                condicoes de aquisicao por imagem

Produz:
  1. tabela consolidada A x B x B_moderado x C no teste, com intervalo de confianca de 95 %
     do F1 por bootstrap sobre imagens (2000 reamostragens, semente 42);
  2. diferenca pareada de F1 entre configuracoes (mesmo bootstrap) e custo de reduzir FP;
  3. ablacao do fechamento (ajuste x teste);
  4. classificador x regra na validacao por blocos (ajuste);
  5. recall por tipo de anotacao;
  6. P/R/F1/IoU/Dice por condicao de aquisicao (tercis de brilho, saturacao e reflexo);
  7. regioes por motivo de decisao;
  8. imagens extremas da configuracao final.

Uso:
    python scripts/analise_final.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analisar_resultados import instancias_por_tipo, recall_por_tipo, remocoes_por_regra  # noqa: E402

RAIZ = Path("results/m3/teste")
CONFIGS = {"A_baseline_m1": "A — baseline (M1)", "B_ajustado": "B — regra (M2, final)",
           "B_moderado": "B_moderado — B com limiar p99,5", "C_classificador": "C — B + classificador"}
FINAL = "B_ajustado"
SEMENTE, N_BOOT = 42, 2000


def ler_csv(c):
    with open(c, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f1_de(linhas):
    n_ref = sum(int(l["n_ref"]) for l in linhas)
    det = sum(int(l["detectadas"]) for l in linhas)
    n_pred = sum(int(l["n_pred"]) for l in linhas)
    vp = sum(int(l["vp"]) for l in linhas)
    p = vp / n_pred if n_pred else 0.0
    r = det / n_ref if n_ref else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0, p, r


def bootstrap(por_cfg):
    """Reamostra IMAGENS (mesmos indices para todas as configs -> comparacao pareada)."""
    rng = np.random.default_rng(SEMENTE)
    n = len(next(iter(por_cfg.values())))
    amostras = {c: [] for c in por_cfg}
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        for c, linhas in por_cfg.items():
            amostras[c].append(f1_de([linhas[i] for i in idx])[0])
    return {c: np.array(v) for c, v in amostras.items()}


def ic(v):
    return f"[{np.percentile(v, 2.5):.3f}; {np.percentile(v, 97.5):.3f}]"


def main():
    out = ["# Análise final (M3) — conjunto de teste", "",
           "Gerado por `scripts/analise_final.py`. Teste: 54 imagens (`data/split.csv`), "
           "743 instâncias de arranhão de referência. Nenhum parâmetro foi escolhido com estes dados.", ""]

    por_cfg = {}
    for c in CONFIGS:
        linhas = sorted(ler_csv(RAIZ / c / "metricas_por_imagem.csv"), key=lambda l: l["id"])
        por_cfg[c] = linhas
    ids = [[l["id"] for l in v] for v in por_cfg.values()]
    assert all(i == ids[0] for i in ids), "configs avaliadas em imagens diferentes"
    boot = bootstrap(por_cfg)

    out += ["## 1. Tabela consolidada", "",
            "| config | precisão | recall | F1 | IC 95 % F1 | IoU médio | Dice médio | regiões preditas | VP | FP/imagem | tempo/imagem (ms) |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for c, nome in CONFIGS.items():
        r = json.loads((RAIZ / c / "resumo.json").read_text(encoding="utf-8"))["resumo"]
        out.append(f"| {nome} | {r['precisao']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {ic(boot[c])} | "
                   f"{r['iou_medio']:.3f} | {r['dice_medio']:.3f} | {r['regioes_preditas']} | {r['vp']} | "
                   f"{r['fp_por_imagem']:.2f} | {r['tempo_medio_ms']:.0f} |")
    out += ["", "IC por bootstrap de imagens (2000 reamostragens, semente 42). Tempo: média por imagem "
            "de `processar` (sem leitura de disco), Intel Core i5-10300H, 16 GB, Windows 10, "
            "Python 3.14, execução sequencial.", ""]

    out += ["## 2. Diferenças pareadas de F1", "",
            "| comparação | ΔF1 observado | IC 95 % | proporção de reamostragens com Δ > 0 |",
            "|---|---:|---|---:|"]
    for a, b in [("B_ajustado", "A_baseline_m1"), ("B_moderado", "B_ajustado"),
                 ("C_classificador", "B_ajustado"), ("C_classificador", "A_baseline_m1")]:
        d = boot[a] - boot[b]
        obs = f1_de(por_cfg[a])[0] - f1_de(por_cfg[b])[0]
        out.append(f"| {a} − {b} | {obs:+.3f} | {ic(d)} | {(d > 0).mean():.2f} |")
    out.append("")

    out += ["## 2b. Custo de reduzir falsos positivos (em relação a A)", "",
            "Quantos arranhões detectados se perdem para cada falso positivo removido.", "",
            "| config | FP removidos | detecções perdidas | detecções perdidas por FP removido | VP perdidos |",
            "|---|---:|---:|---:|---:|"]
    tot = {c: {k: sum(int(l[k]) for l in v) for k in ("fp", "detectadas", "vp")} for c, v in por_cfg.items()}
    for c in CONFIGS:
        if c == "A_baseline_m1":
            continue
        dfp = tot["A_baseline_m1"]["fp"] - tot[c]["fp"]
        ddet = tot["A_baseline_m1"]["detectadas"] - tot[c]["detectadas"]
        razao = f"{ddet / dfp:.2f}" if dfp > 0 else "— (FP aumentou)"
        out.append(f"| {c} | {dfp} | {ddet} | {razao} | {tot['A_baseline_m1']['vp'] - tot[c]['vp']} |")
    out.append("")

    out += ["## 3. Ablação do fechamento (só a operação `fechar` muda; resto = B)", "",
            "| variante | F1 ajuste | F1 teste | recall teste | precisão teste | FP/imagem teste |",
            "|---|---:|---:|---:|---:|---:|"]
    aj = {l["variante"]: l for l in ler_csv("results/ablacao_fechamento/ajuste.csv")}
    te = {l["variante"]: l for l in ler_csv("results/ablacao_fechamento/teste.csv")}
    for v in aj:
        out.append(f"| {v} | {float(aj[v]['f1']):.3f} | {float(te[v]['f1']):.3f} | {float(te[v]['recall']):.3f} | "
                   f"{float(te[v]['precisao']):.3f} | {float(te[v]['fp_por_imagem']):.2f} |")
    out.append("")

    tr = json.loads(Path("results/classificador/resumo_treino.json").read_text(encoding="utf-8"))
    cc, cr = tr["cv_classificador"], tr["cv_regra_B"]
    out += ["## 4. Classificador × regra na validação por blocos (ajuste)", "",
            f"{tr['regioes_candidatas']} regiões candidatas, {tr['positivas']} positivas; "
            f"{tr['k_blocos']} blocos de captura; hiperparâmetros escolhidos: `{tr['hiperparametros']}`, "
            f"limiar {tr['limiar']}.", "",
            "| decisão | F1 médio ± desvio | precisão média | recall médio | FP/imagem |", "|---|---|---:|---:|---:|",
            f"| regra (B) | {cr['f1_medio']:.3f} ± {cr['f1_desvio']:.3f} | {cr['precisao_media']:.3f} | "
            f"{cr['recall_medio']:.3f} | {cr['fp_por_imagem_medio']:.2f} |",
            f"| Random Forest (C) | {cc['f1_medio']:.3f} ± {cc['f1_desvio']:.3f} | {cc['precisao_media']:.3f} | "
            f"{cc['recall_medio']:.3f} | {cc['fp_por_imagem_medio']:.2f} |", "",
            "Importância dos atributos (modelo final): " +
            ", ".join(f"{k} {v:.2f}" for k, v in list(tr["importancia_atributos"].items())[:6]) + ".", ""]

    por_img = instancias_por_tipo("data/car_scratch")
    out += ["## 5. Recall por tipo de anotação", "", "| config | tipo | detectadas | total | recall |",
            "|---|---|---:|---:|---:|"]
    for c in CONFIGS:
        for t, (d, n) in recall_por_tipo(RAIZ / c, por_img).items():
            out.append(f"| {c} | {t} | {d} | {n} | {d / n:.3f} |")
    out.append("")

    cat = {l["id"]: l for l in ler_csv("data/catalogo.csv")}
    ids_t = [l["id"] for l in por_cfg[FINAL]]
    grupos = {}
    for attr, nome in [("brilho_medio", "brilho"), ("saturacao_media", "saturação"), ("frac_reflexo", "reflexo")]:
        v = np.array([float(cat[i][attr]) for i in ids_t])
        t1, t2 = np.percentile(v, [100 / 3, 200 / 3])
        fmt = (lambda x: f"{x:.3f}") if attr == "frac_reflexo" else (lambda x: f"{x:.0f}")
        grupos[f"{nome} baixo (< {fmt(t1)})"] = v < t1
        grupos[f"{nome} médio ({fmt(t1)}–{fmt(t2)})"] = (v >= t1) & (v < t2)
        grupos[f"{nome} alto (≥ {fmt(t2)})"] = v >= t2
    out += ["## 6. Desempenho por condição de aquisição", "",
            "Tercis do teste em `data/catalogo.csv`: brilho = média do canal V (HSV); saturação = média do "
            "canal S (proxy de cor: o conjunto é quase todo prata/cinza/branco, saturação baixa = cinza); "
            "reflexo = fração de pixels com V ≥ 230 e S ≤ 40. 18 imagens por grupo: leitura descritiva.", "",
            "| condição | config | precisão | recall | F1 | IoU médio | Dice médio | FP/imagem |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for nome, m in grupos.items():
        for c in CONFIGS:
            sel = [l for l, k in zip(por_cfg[c], m) if k]
            f1, pr, rc = f1_de(sel)
            pos = [l for l in sel if int(l["n_ref"]) > 0]
            iou = np.mean([float(l["iou"]) for l in pos]) if pos else 0.0
            dice = np.mean([float(l["dice"]) for l in pos]) if pos else 0.0
            fp = np.mean([int(l["fp"]) for l in sel])
            out.append(f"| {nome} ({int(m.sum())}) | {c} | {pr:.3f} | {rc:.3f} | {f1:.3f} | {iou:.3f} | "
                       f"{dice:.3f} | {fp:.2f} |")
    out.append("")

    out += ["## 7. Regiões candidatas por motivo de decisão", "",
            "Pureza ≥ 0,5 = região sobre arranhão real.", "",
            "| config | motivo | regiões | reais | % reais |", "|---|---|---:|---:|---:|"]
    for c in CONFIGS:
        for mot, (n, reais) in sorted(remocoes_por_regra(RAIZ / c).items(), key=lambda x: -x[1][0]):
            out.append(f"| {c} | {mot} | {n} | {reais} | {100 * reais / n:.1f} |")
    out.append("")

    linhas = sorted(por_cfg[FINAL], key=lambda l: float(l["iou"]), reverse=True)
    out += [f"## 8. Imagens extremas ({FINAL})", "", "| id | IoU | detectadas/ref | VP | FP |", "|---|---:|---:|---:|---:|"]
    for l in linhas[:5] + linhas[-5:]:
        out.append(f"| {l['id']} | {float(l['iou']):.3f} | {l['detectadas']}/{l['n_ref']} | {l['vp']} | {l['fp']} |")

    (Path("results/m3") / "analise_final.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"gravado results/m3/analise_final.md ({len(out)} linhas)")


if __name__ == "__main__":
    main()
