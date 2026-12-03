"""
Testes Unitários da Sprint 6 — Entregáveis 2, 3, 4 e 5
======================================================
Segue o padrão em português dos demais arquivos em `tests/` e executa offline
em poucos segundos em CPU.
"""

import os
import sys

_RAIZ_PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _RAIZ_PROJETO not in sys.path:
    sys.path.insert(0, _RAIZ_PROJETO)

import numpy as np
import pandas as pd
import pytest
import tiktoken
import torch
import torch.nn.functional as F

from src.finetuning import (
    DatasetInstrucoes,
    DatasetSpam,
    atribuir_parametro,
    avaliar_classificador,
    calcular_metricas_classificacao,
    carregar_pesos_no_gpt,
    classificar_texto,
    colar_lote_instrucoes,
    criar_dataset_balanceado,
    extrair_texto_resposta,
    formatar_instrucao,
    montar_config_gpt_pretreinado,
    pontuar_resposta,
    preparar_modelo_classificacao,
)
from src.gpt.gpt_model import GPTModel


def _criar_mini_gpt_e_pesos_sinteticos():
    """Gera um `GPTModel` reduzido (`qkv_bias=True`) e um dicionário `params` compatível."""
    cfg = {
        "vocab_size": 200,
        "context_length": 16,
        "emb_dim": 32,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
        "qkv_bias": True,
    }
    rng = np.random.default_rng(42)
    d = cfg["emb_dim"]
    blocos = []
    for _ in range(cfg["n_layers"]):
        blocos.append({
            "attn": {
                "c_attn": {
                    "w": rng.standard_normal((d, 3 * d)).astype(np.float32),
                    "b": rng.standard_normal((3 * d,)).astype(np.float32),
                },
                "c_proj": {
                    "w": rng.standard_normal((d, d)).astype(np.float32),
                    "b": rng.standard_normal((d,)).astype(np.float32),
                },
            },
            "mlp": {
                "c_fc": {
                    "w": rng.standard_normal((d, 4 * d)).astype(np.float32),
                    "b": rng.standard_normal((4 * d,)).astype(np.float32),
                },
                "c_proj": {
                    "w": rng.standard_normal((4 * d, d)).astype(np.float32),
                    "b": rng.standard_normal((d,)).astype(np.float32),
                },
            },
            "ln_1": {"g": np.ones((d,), dtype=np.float32), "b": np.zeros((d,), dtype=np.float32)},
            "ln_2": {"g": np.ones((d,), dtype=np.float32), "b": np.zeros((d,), dtype=np.float32)},
        })

    params = {
        "wte": rng.standard_normal((cfg["vocab_size"], d)).astype(np.float32),
        "wpe": rng.standard_normal((cfg["context_length"], d)).astype(np.float32),
        "g": np.ones((d,), dtype=np.float32),
        "b": np.zeros((d,), dtype=np.float32),
        "blocks": blocos,
    }
    return GPTModel(cfg), cfg, params


# ══════════════════════════════════════════════════════════════════════════════
# ENTREGÁVEL 2 — CARREGAMENTO DE PESOS PRÉ-TREINADOS
# ══════════════════════════════════════════════════════════════════════════════
def test_montar_config_gpt_pretreinado_ativa_qkv_bias_e_contexto_1024():
    cfg = montar_config_gpt_pretreinado("124M")
    assert cfg["qkv_bias"] is True
    assert cfg["context_length"] == 1024
    assert cfg["emb_dim"] == 768
    assert cfg["n_layers"] == 12
    assert cfg["n_heads"] == 12


def test_atribuir_parametro_copia_valores_e_rejeita_formato_incompativel():
    param = torch.nn.Parameter(torch.zeros(3, 4))
    arr = np.ones((3, 4), dtype=np.float32) * 3.5
    novo = atribuir_parametro(param, arr)
    assert torch.allclose(novo.data, torch.full((3, 4), 3.5))

    with pytest.raises(ValueError):
        atribuir_parametro(param, np.ones((4, 3), dtype=np.float32))


def test_carregar_pesos_no_gpt_associa_componentes_e_weight_tying():
    model, cfg, params = _criar_mini_gpt_e_pesos_sinteticos()
    carregar_pesos_no_gpt(model, params)

    fc_esperado = torch.tensor(params["blocks"][0]["mlp"]["c_fc"]["w"].T)
    assert torch.allclose(model.trf_blocks[0].ff.layers[0].weight, fc_esperado)

    q_w, k_w, v_w = np.split(params["blocks"][1]["attn"]["c_attn"]["w"], 3, axis=-1)
    assert torch.allclose(model.trf_blocks[1].att.W_query.weight, torch.tensor(q_w.T))
    assert torch.allclose(model.trf_blocks[1].att.W_key.weight, torch.tensor(k_w.T))
    assert torch.allclose(model.trf_blocks[1].att.W_value.weight, torch.tensor(v_w.T))

    assert torch.allclose(model.tok_emb.weight, model.out_head.weight)

    entrada = torch.randint(0, cfg["vocab_size"], (2, 8))
    logits = model(entrada)
    assert logits.shape == (2, 8, cfg["vocab_size"])


# ══════════════════════════════════════════════════════════════════════════════
# ENTREGÁVEIS 3 E 4 — CLASSIFICAÇÃO E AVALIAÇÃO
# ══════════════════════════════════════════════════════════════════════════════
def test_criar_dataset_balanceado_iguala_classes():
    df = pd.DataFrame({
        "Label": ["ham"] * 10 + ["spam"] * 3,
        "Text": [f"mensagem {i}" for i in range(13)],
    })
    bal = criar_dataset_balanceado(df, seed=42)
    assert len(bal) == 6
    assert set(bal["Label"].tolist()) == {0, 1}
    assert (bal["Label"] == 0).sum() == (bal["Label"] == 1).sum() == 3


def test_dataset_spam_aplica_padding_50256_e_truncamento():
    tokenizer = tiktoken.get_encoding("gpt2")
    df = pd.DataFrame({
        "Label": [0, 1],
        "Text": ["Hi", "Congratulations you won a free prize call right now today"],
    })
    ds_auto = DatasetSpam(df, tokenizer=tokenizer, max_length=None)
    x0, y0 = ds_auto[0]
    x1, y1 = ds_auto[1]
    assert x0.shape == x1.shape == (ds_auto.max_length,)
    assert x0[-1].item() == 50256
    assert y0.item() == 0 and y1.item() == 1

    ds_trunc = DatasetSpam(df, tokenizer=tokenizer, max_length=4)
    xt, _ = ds_trunc[1]
    assert xt.shape == (4,)


def test_preparar_modelo_classificacao_congela_e_adapta_camadas():
    model, _, _ = _criar_mini_gpt_e_pesos_sinteticos()
    info = preparar_modelo_classificacao(model, num_classes=2, descongelar_ultimo_bloco=True)

    assert all(not p.requires_grad for p in model.tok_emb.parameters())
    assert all(not p.requires_grad for p in model.pos_emb.parameters())
    assert all(not p.requires_grad for p in model.trf_blocks[0].parameters())

    assert all(p.requires_grad for p in model.trf_blocks[-1].parameters())
    assert all(p.requires_grad for p in model.final_norm.parameters())
    assert all(p.requires_grad for p in model.out_head.parameters())
    assert model.out_head.out_features == 2
    assert info["treinaveis_params"] < info["total_params"]


def test_calcular_metricas_classificacao_e_inferencia_textual():
    # VP=3, VN=2, FP=1, FN=2 -> total=8
    reais = [1, 1, 1, 0, 0, 0, 1, 1]
    preditos = [1, 1, 1, 0, 0, 1, 0, 0]
    m = calcular_metricas_classificacao(reais, preditos)

    assert m["matriz_confusao"] == {"VP": 3, "VN": 2, "FP": 1, "FN": 2}
    assert pytest.approx(m["acuracia"]) == 5 / 8
    assert pytest.approx(m["precisao"]) == 3 / 4
    assert pytest.approx(m["revocacao"]) == 3 / 5
    assert pytest.approx(m["f1_score"]) == 2 * (0.75 * 0.6) / (0.75 + 0.6)

    cfg_bpe = {
        "vocab_size": 50257, "context_length": 32, "emb_dim": 32,
        "n_heads": 4, "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True,
    }
    modelo_cls = GPTModel(cfg_bpe)
    preparar_modelo_classificacao(modelo_cls, num_classes=2)
    tok = tiktoken.get_encoding("gpt2")

    pred = classificar_texto("Win a free phone now!", modelo_cls, tok, torch.device("cpu"), max_length=12)
    assert pred["classe_id"] in (0, 1)
    assert pytest.approx(pred["probabilidades"]["ham"] + pred["probabilidades"]["spam"], rel=1e-5) == 1.0

    df = pd.DataFrame({"Label": [0, 1], "Text": ["hello friend", "free cash winner"]})
    loader = torch.utils.data.DataLoader(DatasetSpam(df, tok, max_length=10), batch_size=2)
    aval = avaliar_classificador(modelo_cls, loader, torch.device("cpu"), tokenizer=tok)
    assert 0.0 <= aval["acuracia"] <= 1.0 and aval["num_amostras"] == 2


# ══════════════════════════════════════════════════════════════════════════════
# ENTREGÁVEL 5 — INSTRUCTION FINE-TUNING
# ══════════════════════════════════════════════════════════════════════════════
def test_formatar_instrucao_com_e_sem_campo_input():
    com_input = {"instruction": "Translate to Portuguese.", "input": "Good morning", "output": "Bom dia"}
    sem_input = {"instruction": "Define Ohm's law.", "input": "", "output": "V = R * I"}

    txt_com = formatar_instrucao(com_input)
    txt_sem = formatar_instrucao(sem_input)

    assert "### Instruction:\nTranslate to Portuguese." in txt_com
    assert "### Input:\nGood morning" in txt_com
    assert "### Input:" not in txt_sem


def test_colar_lote_instrucoes_preserva_primeiro_eos_e_mascara_padding_com_menos_100():
    lote = [
        [0, 1, 2, 3, 4],
        [5, 6],
    ]
    inputs, targets = colar_lote_instrucoes(lote, pad_token_id=50256, ignore_index=-100)

    assert inputs.shape == targets.shape == (2, 5)
    assert targets[0].tolist() == [1, 2, 3, 4, 50256]
    assert targets[1].tolist() == [6, 50256, -100, -100, -100]

    logits_falsos = torch.randn(2, 5, 50257)
    perda = F.cross_entropy(logits_falsos.flatten(0, 1), targets.flatten())
    assert torch.isfinite(perda)


def test_dataset_instrucoes_e_extracao_de_resposta():
    tok = tiktoken.get_encoding("gpt2")
    amostra = [{"instruction": "Say hello.", "input": "", "output": "Hello!"}]
    ds = DatasetInstrucoes(amostra, tok)
    assert len(ds) == 1 and isinstance(ds[0], list) and len(ds[0]) > 5

    prompt = formatar_instrucao(amostra[0])
    gerado = prompt + "\n\n### Response:\nHello!<|endoftext|>"
    assert extrair_texto_resposta(gerado, prompt) == "Hello!"


def test_pontuar_resposta_exata_parcial_e_vazia():
    """Response Evaluation: exata = 1 só quando os tokens normalizados coincidem."""
    igual = pontuar_resposta("The circuit was tested.", "the circuit was tested")
    assert igual["exata"] == 1.0
    assert igual["f1_tokens"] == pytest.approx(1.0)

    parcial = pontuar_resposta("The circuit works", "The circuit was tested")
    assert parcial["exata"] == 0.0
    # 2 tokens em comum: precisão 2/3, revocação 2/4 -> F1 = 4/7
    assert parcial["f1_tokens"] == pytest.approx(4 / 7)

    assert pontuar_resposta("", "algo")["f1_tokens"] == 0.0
