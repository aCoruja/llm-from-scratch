"""
Sprint 6 — Entregável 2: Carregamento de Pesos Pré-Treinados (Cap. 5, Seção 5.5)
================================================================================
Carrega os pesos oficiais do GPT-2 (OpenAI) na arquitetura `GPTModel` construída
nas Sprints 2, 3 e 4, associando cada tensor pré-treinado ao componente correspondente:

  - `wte`                       -> `gpt.tok_emb.weight` e `gpt.out_head.weight` (weight tying)
  - `wpe`                       -> `gpt.pos_emb.weight`
  - `blocks[b].attn.c_attn`     -> dividido em 3 (Q, K, V) e transposto (.T) para
                                   `W_query`, `W_key`, `W_value` da `MultiHeadAttention`
  - `blocks[b].attn.c_proj`     -> transposto (.T) para `att.out_proj`
  - `blocks[b].mlp.c_fc`        -> transposto (.T) para `ff.layers[0]`
  - `blocks[b].mlp.c_proj`      -> transposto (.T) para `ff.layers[2]`
  - `blocks[b].ln_1`, `ln_2`    -> `norm1` e `norm2` (`scale` e `shift`)
  - `g`, `b`                    -> `gpt.final_norm` (`scale` e `shift`)
"""

from __future__ import annotations

import json
import math
import os
import sys
import urllib.request

_RAIZ_PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _RAIZ_PROJETO not in sys.path:
    sys.path.insert(0, _RAIZ_PROJETO)

import numpy as np
import tiktoken
import torch
import torch.nn as nn

from src.generation.generate import (
    generate,
    generate_text_simple,
    next_token_distribution,
    text_to_token_ids,
    token_ids_to_text,
)
from src.gpt.config import GPT_CONFIG_124M
from src.gpt.gpt_model import GPTModel, count_parameters
from src.tokenizer.dataset import create_dataloader_v1
from src.training.loss import calc_loss_loader, calc_perplexity

PASTA_DADOS_PADRAO = os.path.join(_RAIZ_PROJETO, "data")

ESPECIFICACOES_GPT2 = {
    "124M":  {"emb_dim": 768,  "n_layers": 12, "n_heads": 12, "hf_repo": "openai-community/gpt2"},
    "355M":  {"emb_dim": 1024, "n_layers": 24, "n_heads": 16, "hf_repo": "openai-community/gpt2-medium"},
    "774M":  {"emb_dim": 1280, "n_layers": 36, "n_heads": 20, "hf_repo": "openai-community/gpt2-large"},
    "1558M": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25, "hf_repo": "openai-community/gpt2-xl"},
}


def montar_config_gpt_pretreinado(tamanho_modelo: str = "124M", drop_rate: float = 0.0) -> dict:
    """
    Monta o dicionário `cfg` compatível com os pesos pré-treinados do GPT-2.

    Ajustes necessários sobre o `GPT_CONFIG_124M` da Sprint 4:
      1. `qkv_bias = True`: o GPT-2 oficial usa bias nas projeções Q, K e V.
      2. `context_length = 1024`: a matriz `wpe` pré-treinada possui 1024 posições.
      3. `drop_rate = 0.0` durante inferência e ajuste fino.
    """
    if tamanho_modelo not in ESPECIFICACOES_GPT2:
        raise ValueError(
            f"tamanho_modelo={tamanho_modelo!r} inválido. Opções: {list(ESPECIFICACOES_GPT2)}."
        )
    spec = ESPECIFICACOES_GPT2[tamanho_modelo]
    cfg = dict(GPT_CONFIG_124M)
    cfg.update({
        "context_length": 1024,
        "emb_dim": spec["emb_dim"],
        "n_layers": spec["n_layers"],
        "n_heads": spec["n_heads"],
        "drop_rate": drop_rate,
        "qkv_bias": True,
    })
    return cfg


def atribuir_parametro(destino: nn.Parameter, origem) -> nn.Parameter:
    """
    Valida estritamente se o formato de `origem` coincide com `destino` e
    devolve um `nn.Parameter` preservando `dtype` e `device`.
    """
    tensor_origem = torch.as_tensor(origem, dtype=destino.dtype, device=destino.device)
    if destino.shape != tensor_origem.shape:
        raise ValueError(
            f"Incompatibilidade de dimensões ao carregar pesos: "
            f"esperado {tuple(destino.shape)}, recebido {tuple(tensor_origem.shape)}"
        )
    return nn.Parameter(tensor_origem.clone())


def carregar_pesos_no_gpt(gpt: GPTModel, params: dict) -> GPTModel:
    """
    Associa cada parâmetro pré-treinado de `params` ao módulo correspondente da
    arquitetura `GPTModel` desenvolvida nas Sprints 2, 3 e 4.
    """
    gpt.pos_emb.weight = atribuir_parametro(gpt.pos_emb.weight, params["wpe"])
    gpt.tok_emb.weight = atribuir_parametro(gpt.tok_emb.weight, params["wte"])

    for b in range(len(params["blocks"])):
        bloco_params = params["blocks"][b]
        bloco_trf = gpt.trf_blocks[b]

        # 1. Projeções Q, K e V da MultiHeadAttention (Sprint 3)
        q_w, k_w, v_w = np.split(bloco_params["attn"]["c_attn"]["w"], 3, axis=-1)
        bloco_trf.att.W_query.weight = atribuir_parametro(bloco_trf.att.W_query.weight, q_w.T)
        bloco_trf.att.W_key.weight = atribuir_parametro(bloco_trf.att.W_key.weight, k_w.T)
        bloco_trf.att.W_value.weight = atribuir_parametro(bloco_trf.att.W_value.weight, v_w.T)

        q_b, k_b, v_b = np.split(bloco_params["attn"]["c_attn"]["b"], 3, axis=-1)
        bloco_trf.att.W_query.bias = atribuir_parametro(bloco_trf.att.W_query.bias, q_b)
        bloco_trf.att.W_key.bias = atribuir_parametro(bloco_trf.att.W_key.bias, k_b)
        bloco_trf.att.W_value.bias = atribuir_parametro(bloco_trf.att.W_value.bias, v_b)

        # 2. Projeção linear de saída da atenção
        bloco_trf.att.out_proj.weight = atribuir_parametro(
            bloco_trf.att.out_proj.weight, bloco_params["attn"]["c_proj"]["w"].T
        )
        bloco_trf.att.out_proj.bias = atribuir_parametro(
            bloco_trf.att.out_proj.bias, bloco_params["attn"]["c_proj"]["b"]
        )

        # 3. Rede FeedForward (Sprint 4: layers[0] = expansão 4x, layers[2] = contração)
        bloco_trf.ff.layers[0].weight = atribuir_parametro(
            bloco_trf.ff.layers[0].weight, bloco_params["mlp"]["c_fc"]["w"].T
        )
        bloco_trf.ff.layers[0].bias = atribuir_parametro(
            bloco_trf.ff.layers[0].bias, bloco_params["mlp"]["c_fc"]["b"]
        )
        bloco_trf.ff.layers[2].weight = atribuir_parametro(
            bloco_trf.ff.layers[2].weight, bloco_params["mlp"]["c_proj"]["w"].T
        )
        bloco_trf.ff.layers[2].bias = atribuir_parametro(
            bloco_trf.ff.layers[2].bias, bloco_params["mlp"]["c_proj"]["b"]
        )

        # 4. Camadas Pre-LayerNorm (`scale` = gamma, `shift` = beta)
        bloco_trf.norm1.scale = atribuir_parametro(bloco_trf.norm1.scale, bloco_params["ln_1"]["g"])
        bloco_trf.norm1.shift = atribuir_parametro(bloco_trf.norm1.shift, bloco_params["ln_1"]["b"])
        bloco_trf.norm2.scale = atribuir_parametro(bloco_trf.norm2.scale, bloco_params["ln_2"]["g"])
        bloco_trf.norm2.shift = atribuir_parametro(bloco_trf.norm2.shift, bloco_params["ln_2"]["b"])

    # 5. LayerNorm final e Language Model Head (weight tying com `wte`)
    gpt.final_norm.scale = atribuir_parametro(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = atribuir_parametro(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight = atribuir_parametro(gpt.out_head.weight, params["wte"])

    return gpt


def _baixar_arquivo(url: str, destino: str, url_backup: str | None = None) -> None:
    """Realiza download com escrita atômica e fallback para mirror secundário."""
    if os.path.exists(destino) and os.path.getsize(destino) > 0:
        return

    def _transferir(alvo: str) -> None:
        req = urllib.request.Request(alvo, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            baixado = 0
            temp = destino + ".part"
            with open(temp, "wb") as f_out:
                while True:
                    bloco = resp.read(1024 * 64)
                    if not bloco:
                        break
                    f_out.write(bloco)
                    baixado += len(bloco)
            os.replace(temp, destino)
            mb = baixado / (1024 * 1024)
            total_mb = total / (1024 * 1024) if total else mb
            print(f"  [OK] {os.path.basename(destino)} baixado ({mb:.1f}/{total_mb:.1f} MB)")

    try:
        _transferir(url)
    except Exception as erro_primario:
        if url_backup is not None:
            print(f"  [Aviso] URL primária falhou ({erro_primario}); tentando mirror...")
            _transferir(url_backup)
        else:
            raise


def _ler_pesos_ckpt_tensorflow(caminho_ckpt: str, settings: dict) -> dict:
    """Extrai o dicionário `params` de um checkpoint TensorFlow da OpenAI."""
    import tensorflow as tf

    params = {"blocks": [{} for _ in range(settings["n_layer"])]}
    for nome, _ in tf.train.list_variables(caminho_ckpt):
        array_var = np.squeeze(tf.train.load_variable(caminho_ckpt, nome))
        partes = nome.split("/")[1:]  # remove prefixo 'model/'

        dicionario_alvo = params
        if partes[0].startswith("h"):
            indice_camada = int(partes[0][1:])
            dicionario_alvo = params["blocks"][indice_camada]

        for chave in partes[1:-1]:
            dicionario_alvo = dicionario_alvo.setdefault(chave, {})

        dicionario_alvo[partes[-1]] = array_var

    return params


def _ler_pesos_bin_pytorch(caminho_bin: str, spec: dict) -> tuple[dict, dict]:
    """
    Converte o `pytorch_model.bin` oficial da OpenAI para a mesma estrutura
    `(settings, params)` do checkpoint TensorFlow (fallback caso `tensorflow`
    não esteja instalado no ambiente).
    """
    try:
        sd = torch.load(caminho_bin, map_location="cpu", weights_only=True)
    except TypeError:
        sd = torch.load(caminho_bin, map_location="cpu")

    def _obter(chave: str) -> np.ndarray:
        tensor = sd.get(chave, sd.get(f"transformer.{chave}"))
        if tensor is None:
            raise KeyError(f"Parâmetro {chave!r} ausente no arquivo de pesos.")
        return tensor.detach().cpu().numpy()

    d = spec["emb_dim"]
    n_layer = spec["n_layers"]
    settings = {
        "n_vocab": 50257,
        "n_ctx": 1024,
        "n_embd": d,
        "n_head": spec["n_heads"],
        "n_layer": n_layer,
    }

    blocos = []
    for b in range(n_layer):
        c_attn_w = _obter(f"h.{b}.attn.c_attn.weight")
        if c_attn_w.shape == (3 * d, d):
            c_attn_w = c_attn_w.T

        c_fc_w = _obter(f"h.{b}.mlp.c_fc.weight")
        if c_fc_w.shape == (4 * d, d):
            c_fc_w = c_fc_w.T

        mlp_proj_w = _obter(f"h.{b}.mlp.c_proj.weight")
        if mlp_proj_w.shape == (d, 4 * d):
            mlp_proj_w = mlp_proj_w.T

        blocos.append({
            "attn": {
                "c_attn": {"w": c_attn_w, "b": _obter(f"h.{b}.attn.c_attn.bias")},
                "c_proj": {"w": _obter(f"h.{b}.attn.c_proj.weight"), "b": _obter(f"h.{b}.attn.c_proj.bias")},
            },
            "mlp": {
                "c_fc": {"w": c_fc_w, "b": _obter(f"h.{b}.mlp.c_fc.bias")},
                "c_proj": {"w": mlp_proj_w, "b": _obter(f"h.{b}.mlp.c_proj.bias")},
            },
            "ln_1": {"g": _obter(f"h.{b}.ln_1.weight"), "b": _obter(f"h.{b}.ln_1.bias")},
            "ln_2": {"g": _obter(f"h.{b}.ln_2.weight"), "b": _obter(f"h.{b}.ln_2.bias")},
        })

    params = {
        "wte": _obter("wte.weight"),
        "wpe": _obter("wpe.weight"),
        "g": _obter("ln_f.weight"),
        "b": _obter("ln_f.bias"),
        "blocks": blocos,
    }
    return settings, params


def baixar_e_carregar_gpt2(
    tamanho_modelo: str = "124M",
    pasta_modelos: str = PASTA_DADOS_PADRAO,
) -> tuple[dict, dict]:
    """
    Baixa e carrega os pesos oficiais do GPT-2 (`124M`, `355M`, `774M` ou `1558M`).
    Usa TensorFlow se disponível (como no livro) ou fallback nativo em PyTorch.
    """
    if tamanho_modelo not in ESPECIFICACOES_GPT2:
        raise ValueError(f"Tamanho inválido: {tamanho_modelo!r}. Use {list(ESPECIFICACOES_GPT2)}.")

    os.makedirs(pasta_modelos, exist_ok=True)
    spec = ESPECIFICACOES_GPT2[tamanho_modelo]

    try:
        import tensorflow as _tf  # noqa: F401
        tem_tf = True
    except ImportError:
        tem_tf = False

    if tem_tf:
        prefixo = f"gpt2_{tamanho_modelo}_"
        arquivos = [
            "checkpoint", "encoder.json", "hparams.json",
            "model.ckpt.data-00000-of-00001", "model.ckpt.index",
            "model.ckpt.meta", "vocab.bpe",
        ]
        url_base = "https://openaipublic.blob.core.windows.net/gpt-2/models"
        url_mirror = "https://f001.backblazeb2.com/file/LLMs-from-scratch/gpt2"

        try:
            for arq in arquivos:
                _baixar_arquivo(
                    f"{url_base}/{tamanho_modelo}/{arq}",
                    os.path.join(pasta_modelos, prefixo + arq),
                    f"{url_mirror}/{tamanho_modelo}/{arq}",
                )
            with open(os.path.join(pasta_modelos, f"{prefixo}hparams.json"), "r", encoding="utf-8") as f:
                settings = json.load(f)
            params = _ler_pesos_ckpt_tensorflow(
                os.path.join(pasta_modelos, f"{prefixo}model.ckpt"), settings
            )
            return settings, params
        except Exception as erro_tf:
            print(f"  [Aviso] Falha ao ler checkpoint TF ({erro_tf}); usando fallback PyTorch...")

    caminho_bin = os.path.join(pasta_modelos, f"gpt2_{tamanho_modelo}_pytorch_model.bin")
    url_hf = f"https://huggingface.co/{spec['hf_repo']}/resolve/main/pytorch_model.bin"
    print(f"Carregando pesos pré-treinados GPT-2 ({tamanho_modelo})...")
    _baixar_arquivo(url_hf, caminho_bin)
    return _ler_pesos_bin_pytorch(caminho_bin, spec)


def carregar_gpt_pretreinado(
    tamanho_modelo: str = "124M",
    device: torch.device | str | None = None,
    drop_rate: float = 0.0,
    pasta_modelos: str = PASTA_DADOS_PADRAO,
) -> tuple[GPTModel, dict]:
    """Instancia `GPTModel`, carrega os pesos pré-treinados e ativa o modo `eval()`."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)

    cfg = montar_config_gpt_pretreinado(tamanho_modelo=tamanho_modelo, drop_rate=drop_rate)
    _, params = baixar_e_carregar_gpt2(tamanho_modelo=tamanho_modelo, pasta_modelos=pasta_modelos)

    model = GPTModel(cfg)
    carregar_pesos_no_gpt(model, params)
    model.to(device)
    model.eval()
    return model, cfg


def obter_tabela_mapeamento_pesos(emb_dim: int = 768) -> list[dict]:
    """Retorna a tabela documentando a associação entre pesos pré-treinados e `GPTModel`."""
    ff_dim = 4 * emb_dim
    return [
        {
            "origem_openai": "params['wte']",
            "formato_origem": f"(50257, {emb_dim})",
            "destino_gptmodel": "gpt.tok_emb.weight",
            "transformacao": "Cópia direta (tabela de embeddings BPE)",
        },
        {
            "origem_openai": "params['wpe']",
            "formato_origem": f"(1024, {emb_dim})",
            "destino_gptmodel": "gpt.pos_emb.weight",
            "transformacao": "Cópia direta (posições aprendidas 0..1023)",
        },
        {
            "origem_openai": "blocks[b]['attn']['c_attn']['w']",
            "formato_origem": f"({emb_dim}, {3 * emb_dim})",
            "destino_gptmodel": "trf_blocks[b].att.W_{query,key,value}.weight",
            "transformacao": "np.split(3, axis=-1) + transposição (.T)",
        },
        {
            "origem_openai": "blocks[b]['attn']['c_attn']['b']",
            "formato_origem": f"({3 * emb_dim},)",
            "destino_gptmodel": "trf_blocks[b].att.W_{query,key,value}.bias",
            "transformacao": "np.split(3, axis=-1) (exige qkv_bias=True)",
        },
        {
            "origem_openai": "blocks[b]['attn']['c_proj']['w' / 'b']",
            "formato_origem": f"({emb_dim}, {emb_dim}) / ({emb_dim},)",
            "destino_gptmodel": "trf_blocks[b].att.out_proj.{weight,bias}",
            "transformacao": "Transposição (.T) no peso; bias direto",
        },
        {
            "origem_openai": "blocks[b]['mlp']['c_fc']['w' / 'b']",
            "formato_origem": f"({emb_dim}, {ff_dim}) / ({ff_dim},)",
            "destino_gptmodel": "trf_blocks[b].ff.layers[0].{weight,bias}",
            "transformacao": f"Transposição (.T) -> ({ff_dim}, {emb_dim})",
        },
        {
            "origem_openai": "blocks[b]['mlp']['c_proj']['w' / 'b']",
            "formato_origem": f"({ff_dim}, {emb_dim}) / ({emb_dim},)",
            "destino_gptmodel": "trf_blocks[b].ff.layers[2].{weight,bias}",
            "transformacao": f"Transposição (.T) -> ({emb_dim}, {ff_dim})",
        },
        {
            "origem_openai": "blocks[b]['ln_1' / 'ln_2']['g' / 'b']",
            "formato_origem": f"({emb_dim},)",
            "destino_gptmodel": "trf_blocks[b].norm{1,2}.{scale,shift}",
            "transformacao": "g -> scale (gamma), b -> shift (beta)",
        },
        {
            "origem_openai": "params['g'] / params['b']",
            "formato_origem": f"({emb_dim},)",
            "destino_gptmodel": "gpt.final_norm.{scale,shift}",
            "transformacao": "Cópia direta na LayerNorm final",
        },
        {
            "origem_openai": "params['wte']",
            "formato_origem": f"(50257, {emb_dim})",
            "destino_gptmodel": "gpt.out_head.weight",
            "transformacao": "Weight Tying (compartilha matriz com tok_emb)",
        },
    ]


def calcular_entropia_proximo_token(model: GPTModel, idx: torch.Tensor, context_size: int) -> float:
    """Calcula a entropia de Shannon H(p) = -sum p_i ln(p_i) da distribuição do próximo token."""
    with torch.no_grad():
        logits = model(idx[:, -context_size:])[:, -1, :]
        probs = torch.softmax(logits, dim=-1)
        log_probs = torch.log_softmax(logits, dim=-1)
        entropia = -(probs * log_probs).sum(dim=-1).item()
    return float(entropia)


def comparar_aleatorio_vs_pretreinado(
    tamanho_modelo: str = "124M",
    prompts: list[str] | None = None,
    caminho_corpus: str | None = None,
    max_new_tokens: int = 35,
    device: torch.device | str | None = None,
    pasta_modelos: str = PASTA_DADOS_PADRAO,
    seed: int = 123,
) -> dict:
    """
    Demonstração completa do Entregável 2:
    compara quantitativamente (perda, perplexidade, entropia, top-5 tokens) e
    qualitativamente (geração de texto) um `GPTModel` com pesos aleatórios contra
    o mesmo `GPTModel` carregado com pesos pré-treinados do GPT-2.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)

    if prompts is None:
        prompts = [
            "Every effort moves you",
            "Artificial intelligence and neural networks can",
            "In an electronic circuit, a resistor is used to",
        ]

    if caminho_corpus is None:
        caminho_corpus = os.path.join(PASTA_DADOS_PADRAO, "the-verdict.txt")

    tokenizer = tiktoken.get_encoding("gpt2")
    cfg = montar_config_gpt_pretreinado(tamanho_modelo=tamanho_modelo, drop_rate=0.0)

    # 1. Modelo com pesos inicializados aleatoriamente
    torch.manual_seed(seed)
    modelo_aleatorio = GPTModel(cfg).to(device)
    modelo_aleatorio.eval()

    # 2. Modelo com pesos pré-treinados carregados na mesma arquitetura
    modelo_pretreinado, _ = carregar_gpt_pretreinado(
        tamanho_modelo=tamanho_modelo, device=device, drop_rate=0.0, pasta_modelos=pasta_modelos
    )

    total_params, tied_params = count_parameters(modelo_pretreinado)

    # 3. Avaliação quantitativa no corpus `the-verdict.txt` (reutilizando Sprints 2 e 5)
    if os.path.exists(caminho_corpus):
        with open(caminho_corpus, "r", encoding="utf-8") as f:
            texto_corpus = f.read()
    else:
        texto_corpus = (
            "Every effort moves you forward when learning deep neural networks and "
            "transformer language models from scratch. " * 30
        )

    loader_aval = create_dataloader_v1(
        texto_corpus, batch_size=4, max_length=128, stride=128, shuffle=False, drop_last=False
    )
    perda_aleatoria = calc_loss_loader(loader_aval, modelo_aleatorio, device, num_batches=5)
    perda_pretreinada = calc_loss_loader(loader_aval, modelo_pretreinado, device, num_batches=5)

    ids_sonda = text_to_token_ids(prompts[0], tokenizer).to(device)
    entropia_aleatoria = calcular_entropia_proximo_token(
        modelo_aleatorio, ids_sonda, cfg["context_length"]
    )
    entropia_pretreinada = calcular_entropia_proximo_token(
        modelo_pretreinado, ids_sonda, cfg["context_length"]
    )

    vals_aleat, idx_aleat = next_token_distribution(
        modelo_aleatorio, ids_sonda, cfg["context_length"], k_show=5
    )
    vals_pret, idx_pret = next_token_distribution(
        modelo_pretreinado, ids_sonda, cfg["context_length"], k_show=5
    )

    top5_aleatorio = [
        {"token": tokenizer.decode([i]), "prob": round(float(p), 6)}
        for p, i in zip(vals_aleat.tolist(), idx_aleat.tolist())
    ]
    top5_pretreinado = [
        {"token": tokenizer.decode([i]), "prob": round(float(p), 6)}
        for p, i in zip(vals_pret.tolist(), idx_pret.tolist())
    ]

    # 4. Comparação qualitativa de geração (reutilizando `generate_text_simple` e `generate` da Sprint 4)
    geracoes = []
    for prompt in prompts:
        ids = text_to_token_ids(prompt, tokenizer).to(device)

        saida_aleat_greedy = generate_text_simple(
            modelo_aleatorio, ids.clone(), max_new_tokens=max_new_tokens, context_size=cfg["context_length"]
        )
        saida_pret_greedy = generate_text_simple(
            modelo_pretreinado, ids.clone(), max_new_tokens=max_new_tokens, context_size=cfg["context_length"]
        )

        torch.manual_seed(seed)
        saida_pret_amostrada = generate(
            modelo_pretreinado,
            ids.clone(),
            max_new_tokens=max_new_tokens,
            context_size=cfg["context_length"],
            temperature=0.8,
            top_k=25,
            eos_id=50256,
        )

        geracoes.append({
            "prompt": prompt,
            "aleatorio_greedy": token_ids_to_text(saida_aleat_greedy.cpu(), tokenizer),
            "pretreinado_greedy": token_ids_to_text(saida_pret_greedy.cpu(), tokenizer),
            "pretreinado_topk_temp": token_ids_to_text(saida_pret_amostrada.cpu(), tokenizer),
        })

    return {
        "tamanho_modelo": tamanho_modelo,
        "total_params": total_params,
        "tied_params": tied_params,
        "perda_uniforme_teorica": math.log(cfg["vocab_size"]),
        "aleatorio": {
            "loss": perda_aleatoria,
            "perplexity": calc_perplexity(perda_aleatoria),
            "entropia_nats": entropia_aleatoria,
            "top5_proximo_token": top5_aleatorio,
        },
        "pretreinado": {
            "loss": perda_pretreinada,
            "perplexity": calc_perplexity(perda_pretreinada),
            "entropia_nats": entropia_pretreinada,
            "top5_proximo_token": top5_pretreinado,
        },
        "tabela_mapeamento": obter_tabela_mapeamento_pesos(cfg["emb_dim"]),
        "geracoes": geracoes,
    }


def exibir_relatorio_entregavel2(res: dict) -> None:
    """Exibe no terminal o relatório completo do Entregável 2."""
    print("\n" + "=" * 78)
    print(" ENTREGÁVEL 2 — CARREGAMENTO DE PESOS PRÉ-TREINADOS (GPT-2)")
    print("=" * 78)
    print(f"Modelo carregado           : GPT-2 ({res['tamanho_modelo']})")
    print(f"Parâmetros totais no módulo: {res['total_params']:,}")
    print(f"Parâmetros com weight tying: {res['tied_params']:,}")

    print("\n--- Mapeamento de Parâmetros (OpenAI -> GPTModel das Sprints 2 a 4) ---")
    for linha in res["tabela_mapeamento"]:
        print(
            f"  {linha['origem_openai']:<38} -> "
            f"{linha['destino_gptmodel']:<42} [{linha['transformacao']}]"
        )

    print("\n--- Comparação Quantitativa: Pesos Aleatórios vs. Pesos Pré-Treinados ---")
    print(f"  Limite teórico uniforme ln(50257) : {res['perda_uniforme_teorica']:.4f}")
    print(
        f"  Pesos Aleatórios   | Loss: {res['aleatorio']['loss']:7.4f} | "
        f"PPL: {res['aleatorio']['perplexity']:10.2f} | "
        f"Entropia: {res['aleatorio']['entropia_nats']:.2f} nats"
    )
    print(
        f"  Pesos Pré-Treinados| Loss: {res['pretreinado']['loss']:7.4f} | "
        f"PPL: {res['pretreinado']['perplexity']:10.2f} | "
        f"Entropia: {res['pretreinado']['entropia_nats']:.2f} nats"
    )

    print("\n--- Top-5 Candidatos ao Próximo Token (Prompt 1) ---")
    print(
        "  Aleatório    :",
        ", ".join(f"{t['token']!r} (p={t['prob']:.5f})" for t in res["aleatorio"]["top5_proximo_token"]),
    )
    print(
        "  Pré-treinado :",
        ", ".join(f"{t['token']!r} (p={t['prob']:.4f})" for t in res["pretreinado"]["top5_proximo_token"]),
    )

    print("\n--- Comparação Qualitativa de Geração de Texto ---")
    for g in res["geracoes"]:
        print(f"\n  Prompt                    : {g['prompt']!r}")
        print(f"  [Aleatório - Greedy]      : {g['aleatorio_greedy']!r}")
        print(f"  [Pré-Treinado - Greedy]   : {g['pretreinado_greedy']!r}")
        print(f"  [Pré-Treinado - T=0.8,k=25]: {g['pretreinado_topk_temp']!r}")


if __name__ == "__main__":
    relatorio = comparar_aleatorio_vs_pretreinado()
    exibir_relatorio_entregavel2(relatorio)
