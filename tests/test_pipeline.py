"""Testes minimos do pipeline com imagens sinteticas (nao dependem do dataset).

    python -m pytest tests
"""
import cv2
import numpy as np
import pytest
import yaml

from src.avaliacao import avaliar_imagem, iou_dice, resumir
from src.pipeline import aplicar_morfologia, processar, regiao_aprovada


def imagem_sintetica():
    """Lataria cinza com textura leve, um risco claro fino e um reflexo branco circular."""
    rng = np.random.default_rng(0)
    img = np.full((480, 640, 3), (90, 90, 95), np.uint8)
    img += rng.integers(0, 12, img.shape, dtype=np.uint8)
    cv2.line(img, (100, 100), (400, 180), (170, 170, 175), 2)
    cv2.circle(img, (500, 350), 40, (255, 255, 255), -1)
    ref = np.zeros((480, 640), np.uint8)
    cv2.line(ref, (100, 100), (400, 180), 1, 5)
    return img, ref


def carregar_cfg(nome):
    with open(f"configs/{nome}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_iou_dice_caso_conhecido():
    a = np.zeros((10, 10), np.uint8)
    b = np.zeros((10, 10), np.uint8)
    a[:, :4] = 1   # 40 px
    b[:, 2:6] = 1  # 40 px, intersecao 20
    iou, dice = iou_dice(a, b)
    assert iou == pytest.approx(20 / 60)
    assert dice == pytest.approx(0.5)


def test_iou_imagem_negativa_sem_predicao():
    vazio = np.zeros((5, 5), np.uint8)
    assert iou_dice(vazio, vazio) == (1.0, 1.0)


def test_avaliar_conta_falso_positivo():
    ref = np.zeros((50, 50), np.uint8)
    ref[10, 5:40] = 1
    pred = ref.copy()
    pred[40:45, 40:45] = 1  # regiao longe da referencia
    m = avaliar_imagem(pred, [ref])
    assert (m["detectadas"], m["n_pred"], m["vp"], m["fp"]) == (1, 2, 1, 1)
    r = resumir([m])
    assert r["precisao"] == pytest.approx(0.5) and r["recall"] == pytest.approx(1.0)


def test_fechamento_reconecta_risco_fragmentado():
    m = np.zeros((20, 40), np.uint8)
    m[10, 5:18] = 1
    m[10, 20:35] = 1  # buraco de 2 px
    out = aplicar_morfologia(m, [{"op": "fechar", "kernel": 5, "forma": "quadrado"}])
    assert out[10, 18] == 1 and out[10, 19] == 1


def test_regra_rejeita_regiao_compacta_e_juncao():
    base = {"area_px": 200, "area_frac": 0.001, "alongamento": 1.2, "solidez": 0.9,
            "frac_reflexo": 0.0, "textura_entorno": 5.0, "toca_borda": False, "comprimento_frac": 0.05}
    f = {"area_min": 15, "alongamento_min": 2.5, "juncao_comp_frac": 0.15}
    assert regiao_aprovada(base, f) == (False, "pouco alongada")
    juncao = {**base, "alongamento": 30, "toca_borda": True, "comprimento_frac": 0.6}
    assert regiao_aprovada(juncao, f) == (False, "juncao de pecas")
    risco = {**base, "alongamento": 8}
    assert regiao_aprovada(risco, f) == (True, "arranhao")


def test_config_b_ignora_reflexo_e_acha_risco():
    img, ref = imagem_sintetica()
    r = processar(img, carregar_cfg("B_ajustado"))
    m = avaliar_imagem(r["predicao"], [ref])
    assert m["detectadas"] == 1
    assert m["fp"] == 0
    # o reflexo foi detectado pela mascara HSV
    assert r["reflexo"][350, 500] == 1


def test_fechamento_linear_reconecta_sem_engordar():
    m = np.zeros((40, 60), np.uint8)
    m[20, 5:25] = 1
    m[20, 28:50] = 1  # lacuna de 3 px ao longo do traco
    out = aplicar_morfologia(m, [{"op": "fechar", "kernel": 9, "forma": "linha", "angulos": 8}])
    assert out[20, 25:28].all()          # lacuna fechada
    assert out[18:23, 10].sum() == 1      # traco continua com 1 px de largura
    assert (out >= m).all()               # fechamento nao remove pixels


def test_classificador_c_carrega_e_decide():
    """Config C usa o modelo versionado; toda regiao recebe decisao e motivo."""
    img, ref = imagem_sintetica()
    r = processar(img, carregar_cfg("C_classificador"))
    assert r["descritores"]
    for d in r["descritores"]:
        assert d["motivo"] in {"arranhao", "classificador", "area pequena", "area grande"}
        if d["motivo"] in {"arranhao", "classificador"}:
            assert 0.0 <= d["prob_arranhao"] <= 1.0
    assert set(np.unique(r["predicao"])) <= {0, 1}


def test_classificador_modelo_ausente_da_erro_claro():
    cfg = carregar_cfg("C_classificador")
    cfg["decisao"]["modelo"] = "models/nao_existe.joblib"
    img, _ = imagem_sintetica()
    with pytest.raises(FileNotFoundError, match="treinar_classificador"):
        processar(img, cfg)


def test_caixas_na_resolucao_original():
    """Imagem 2x maior que lado_max: a caixa volta para a escala original e cobre o risco."""
    from src.detectar import caixas
    img, _ = imagem_sintetica()
    grande = cv2.resize(img, (1280, 960), interpolation=cv2.INTER_NEAREST)
    r = processar(grande, carregar_cfg("B_ajustado"))
    assert r["escala"] == pytest.approx(0.5)
    cxs = caixas(r)
    assert len(cxs) == 1
    c = cxs[0]
    # risco original vai de (200, 200) a (800, 360) na imagem 1280x960
    assert c["x"] <= 205 and c["x"] + c["w"] >= 795
    assert c["y"] <= 205 and c["y"] + c["h"] >= 355


def test_b_moderado_so_muda_o_limiar():
    """E4: B_moderado deve diferir de B_ajustado apenas no limiar (comparacao controlada)."""
    b, m = carregar_cfg("B_ajustado"), carregar_cfg("B_moderado")
    diff = {k for k in set(b) | set(m) if b.get(k) != m.get(k)}
    assert diff == {"nome", "limiar"}
