"""Treina o classificador de regioes usando SOMENTE o conjunto de ajuste.

Protocolo:
  1. roda a segmentacao de `configs/B_ajustado.yaml` nas 13 imagens de ajuste e
     guarda as regioes que passam no pre-filtro de tamanho (mesmo de B);
  2. validacao cruzada por BLOCOS DE CAPTURA (k = 4 blocos de imagens
     consecutivas): imagens vizinhas na sequencia sao quase iguais, entao
     separar por bloco evita que a mesma cena esteja no treino e na validacao;
  3. para cada combinacao de hiperparametros da Random Forest e cada limiar
     de probabilidade, calcula as MESMAS metricas do pipeline (precisao/recall/F1
     por regiao) nas imagens de validacao de cada dobra;
  4. escolhe a combinacao de maior F1 medio nas dobras (desempate: menor
     desvio); a regra manual de B e avaliada nas mesmas dobras como referencia;
  5. treina o modelo final em todas as imagens de ajuste e salva
     `models/classificador_C.joblib` e `configs/C_classificador.yaml`.

O conjunto de teste nao e lido por este script.

Uso:
    python scripts/treinar_classificador.py
"""
import argparse
import copy
import csv
import itertools
import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.avaliacao import avaliar_imagem, pureza_regioes, resumir  # noqa: E402
from src.classificador import ATRIBUTOS, matriz, passa_prefiltro  # noqa: E402
from src.data import carregar, ler_imagem  # noqa: E402
from src.executar import ler_split  # noqa: E402
from src.pipeline import processar, regiao_aprovada  # noqa: E402

SEMENTE = 42
K_BLOCOS = 4
GRADE = {
    "max_depth": [3, 5, None],
    "min_samples_leaf": [1, 3, 10],
    "class_weight": ["balanced", None],
}
LIMIARES = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]


def blocos(ids, k):
    """Divide ids ordenados por captura em k blocos contiguos."""
    ids = sorted(ids)
    return [list(b) for b in np.array_split(ids, k)]


def preparar(amostras, cfg):
    """Por imagem: rotulos, instancias de referencia, candidatos (pre-filtro), y."""
    dados = {}
    for s in amostras:
        r = processar(ler_imagem(s.caminho), cfg)
        sh = r["rotulos"].shape
        insts = [cv2.resize(m, (sh[1], sh[0]), interpolation=cv2.INTER_NEAREST) for m in s.instancias]
        ref = np.zeros(sh, np.uint8)
        for m in insts:
            ref |= m
        pur = pureza_regioes(r["rotulos"], ref)
        cand = [d for d in r["descritores"] if passa_prefiltro(d, cfg["filtros"])[0]]
        y = np.array([pur[d["rotulo"]] >= 0.5 for d in cand], dtype=int)
        dados[s.id] = {"rotulos": r["rotulos"], "insts": insts, "cand": cand, "y": y,
                       "todos": r["descritores"]}
    return dados


def metricas(dados, ids, aprovados_por_img):
    met = []
    for i in ids:
        pred = np.isin(dados[i]["rotulos"], aprovados_por_img[i]).astype(np.uint8)
        met.append(avaliar_imagem(pred, dados[i]["insts"]))
    return resumir(met)


def novo_modelo(hp):
    return RandomForestClassifier(n_estimators=300, random_state=SEMENTE, n_jobs=-1, **hp)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="configs/B_ajustado.yaml")
    p.add_argument("--dados", default="data/car_scratch")
    p.add_argument("--split", default="data/split.csv")
    p.add_argument("--saida", default="results/classificador")
    p.add_argument("--modelo", default="models/classificador_C.joblib")
    p.add_argument("--config", default="configs/C_classificador.yaml")
    a = p.parse_args()

    base = yaml.safe_load(open(a.base, encoding="utf-8"))
    ids = ler_split(a.split, "ajuste")
    amostras = [s for s in carregar(a.dados) if s.id in ids]
    dados = preparar(amostras, base)
    dobras = blocos(dados.keys(), K_BLOCOS)
    n = sum(len(d["y"]) for d in dados.values())
    pos = sum(int(d["y"].sum()) for d in dados.values())
    print(f"{len(dados)} imagens de ajuste, {n} regioes candidatas, {pos} positivas; dobras: {dobras}")

    # referencia: regra manual de B nas mesmas dobras (nao treina, so avalia)
    regra = []
    for val in dobras:
        aprov = {i: [d["rotulo"] for d in dados[i]["todos"] if regiao_aprovada(d, base["filtros"])[0]]
                 for i in val}
        regra.append(metricas(dados, val, aprov))

    linhas = []
    for vals in itertools.product(*GRADE.values()):
        hp = dict(zip(GRADE, vals))
        por_limiar = {t: [] for t in LIMIARES}
        for val in dobras:
            treino = [i for i in dados if i not in val]
            X = np.vstack([matriz(dados[i]["cand"]) for i in treino])
            y = np.concatenate([dados[i]["y"] for i in treino])
            m = novo_modelo(hp).fit(X, y)
            prob = {i: m.predict_proba(matriz(dados[i]["cand"]))[:, 1] if dados[i]["cand"] else []
                    for i in val}
            for t in LIMIARES:
                aprov = {i: [d["rotulo"] for d, pr in zip(dados[i]["cand"], prob[i]) if pr >= t] for i in val}
                por_limiar[t].append(metricas(dados, val, aprov))
        for t, res in por_limiar.items():
            f1 = [r["f1"] for r in res]
            linhas.append({**{k: str(v) for k, v in hp.items()}, "limiar": t,
                           "f1_medio": round(float(np.mean(f1)), 4), "f1_desvio": round(float(np.std(f1)), 4),
                           "precisao_media": round(float(np.mean([r["precisao"] for r in res])), 4),
                           "recall_medio": round(float(np.mean([r["recall"] for r in res])), 4),
                           "fp_por_imagem_medio": round(float(np.mean([r["fp_por_imagem"] for r in res])), 3)})
        print(f"{hp} ok")

    linhas.sort(key=lambda l: (-l["f1_medio"], l["f1_desvio"]))
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    with open(saida / "cv_ajuste.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    melhor = linhas[0]
    hp = {k: (None if melhor[k] == "None" else (int(melhor[k]) if melhor[k].isdigit() else melhor[k]))
          for k in GRADE}
    X = np.vstack([matriz(d["cand"]) for d in dados.values()])
    y = np.concatenate([d["y"] for d in dados.values()])
    modelo = novo_modelo(hp).fit(X, y)
    Path(a.modelo).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, a.modelo, compress=3)

    cfg = copy.deepcopy(base)
    cfg["nome"] = "C_classificador"
    cfg["decisao"] = {"tipo": "classificador", "modelo": a.modelo, "limiar": melhor["limiar"]}
    with open(a.config, "w", encoding="utf-8") as fh:
        fh.write("# Gerado por scripts/treinar_classificador.py: mesma segmentacao e pre-filtro de B_ajustado;\n"
                 "# a regra manual e substituida por Random Forest escolhida por validacao por blocos no AJUSTE.\n"
                 "# Em modo classificador, so area_min e area_max_frac de `filtros` sao usados.\n")
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)

    f1_regra = [r["f1"] for r in regra]
    resumo = {
        "semente": SEMENTE, "k_blocos": K_BLOCOS, "dobras": dobras,
        "regioes_candidatas": n, "positivas": pos, "atributos": ATRIBUTOS,
        "hiperparametros": hp, "limiar": melhor["limiar"],
        "cv_classificador": {k: melhor[k] for k in ("f1_medio", "f1_desvio", "precisao_media",
                                                     "recall_medio", "fp_por_imagem_medio")},
        "cv_regra_B": {"f1_medio": round(float(np.mean(f1_regra)), 4),
                       "f1_desvio": round(float(np.std(f1_regra)), 4),
                       "precisao_media": round(float(np.mean([r["precisao"] for r in regra])), 4),
                       "recall_medio": round(float(np.mean([r["recall"] for r in regra])), 4),
                       "fp_por_imagem_medio": round(float(np.mean([r["fp_por_imagem"] for r in regra])), 3)},
        "importancia_atributos": dict(sorted(
            zip(ATRIBUTOS, [round(float(v), 4) for v in modelo.feature_importances_]),
            key=lambda x: -x[1])),
    }
    (saida / "resumo_treino.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: resumo[k] for k in ("hiperparametros", "limiar", "cv_classificador", "cv_regra_B")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
