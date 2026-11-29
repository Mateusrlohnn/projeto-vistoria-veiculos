"""Decisao por classificador supervisionado sobre os descritores das regioes.

Substitui APENAS a regra manual de decisao (alongamento, reflexo, textura do
entorno, juncao). A segmentacao e o pre-filtro de tamanho (area_min,
area_max_frac) sao os mesmos da configuracao B, para que a comparacao
B (regra) x C (classificador) isole a etapa de decisao.

Rotulo de treino: regiao candidata com pureza_ref >= 0.5, isto e, pelo menos
metade dos seus pixels cai sobre um arranhao de referencia (dilatado 3 px) —
o mesmo criterio de verdadeiro positivo usado na avaliacao.
"""
from pathlib import Path

import joblib
import numpy as np

ATRIBUTOS = [
    "area_px", "perimetro_px", "eixo_maior_px", "eixo_menor_px", "alongamento",
    "excentricidade", "solidez", "circularidade", "orientacao_abs", "intensidade_media",
    "comprimento_frac", "contraste_local", "textura_entorno", "saturacao_media",
    "frac_reflexo", "toca_borda",
]


def vetor(d):
    """Vetor de atributos de uma regiao (dict de `extrair_descritores`)."""
    v = dict(d)
    v["orientacao_abs"] = abs(float(d["orientacao_graus"]))  # simetria +-90 graus
    v["toca_borda"] = float(d["toca_borda"] in (True, "True", 1, "1"))
    return [float(v[a]) for a in ATRIBUTOS]


def matriz(descritores):
    return np.array([vetor(d) for d in descritores], dtype=float).reshape(-1, len(ATRIBUTOS))


def passa_prefiltro(d, f):
    """Mesmo portao de tamanho da regra de B (as regioes minusculas sao ruido)."""
    if d["area_px"] < f.get("area_min", 0):
        return False, "area pequena"
    if "area_max_frac" in f and d["area_frac"] > f["area_max_frac"]:
        return False, "area grande"
    return True, ""


def carregar_modelo(caminho):
    caminho = Path(caminho)
    if not caminho.exists():
        raise FileNotFoundError(
            f"modelo {caminho} nao encontrado; rode scripts/treinar_classificador.py")
    return joblib.load(caminho)


_CACHE = {}


def decidir(descritores, cfg_decisao, filtros):
    """Preenche `aprovada`, `motivo` e `prob_arranhao` em cada descritor."""
    caminho = cfg_decisao["modelo"]
    if caminho not in _CACHE:
        _CACHE[caminho] = carregar_modelo(caminho)
    modelo = _CACHE[caminho]
    limiar = cfg_decisao.get("limiar", 0.5)

    cand = []
    for d in descritores:
        ok, motivo = passa_prefiltro(d, filtros)
        d["prob_arranhao"] = None
        if ok:
            cand.append(d)
        else:
            d["aprovada"], d["motivo"] = False, motivo
    if cand:
        prob = modelo.predict_proba(matriz(cand))[:, 1]
        for d, p in zip(cand, prob):
            d["prob_arranhao"] = round(float(p), 3)
            d["aprovada"] = bool(p >= limiar)
            d["motivo"] = "arranhao" if d["aprovada"] else "classificador"
