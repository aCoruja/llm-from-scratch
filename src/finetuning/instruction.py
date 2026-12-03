"""
Sprint 6 — Entregável 5: Fine-Tuning para Seguir Instruções (Cap. 7)
====================================================================
Adapta o modelo GPT-2 pré-treinado para compreender instruções em linguagem
natural (`instruction`, `input`, `output`) e responder como um assistente:

  - Formatação no padrão Alpaca (`formatar_instrucao` + `### Response:`);
  - `DatasetInstrucoes` e `colar_lote_instrucoes` com padding dinâmico por lote,
    deslocamento causal de 1 token, preservação do primeiro `<|endoftext|>` (50256)
    e mascaramento dos demais tokens de padding com `ignore_index = -100`;
  - Reutilização direta de `calc_loss_batch`, `calc_loss_loader` e `calc_perplexity`
    da Sprint 5 (`src/training/loss.py`) e `generate` da Sprint 4 (`src/generation/generate.py`).
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from functools import partial

_RAIZ_PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _RAIZ_PROJETO not in sys.path:
    sys.path.insert(0, _RAIZ_PROJETO)

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

from src.finetuning.pretrained_weights import PASTA_DADOS_PADRAO, carregar_gpt_pretreinado
from src.generation.generate import generate, text_to_token_ids, token_ids_to_text
from src.gpt.gpt_model import GPTModel
from src.training.loss import calc_loss_batch, calc_loss_loader, calc_perplexity

URL_DADOS_INSTRUCOES = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/"
    "main/ch07/01_main-chapter-code/instruction-data.json"
)


# ══════════════════════════════════════════════════════════════════════════════
# 1. ESTRUTURA E FORMATAÇÃO DO DATASET DE INSTRUÇÕES
# ══════════════════════════════════════════════════════════════════════════════
def baixar_e_carregar_instrucoes(
    caminho_arquivo: str | None = None,
    url: str = URL_DADOS_INSTRUCOES,
) -> list[dict]:
    """Localiza ou baixa `instruction-data.json` (1.100 exemplos de instruções)."""
    if caminho_arquivo is None:
        os.makedirs(PASTA_DADOS_PADRAO, exist_ok=True)
        caminho_arquivo = os.path.join(PASTA_DADOS_PADRAO, "instruction-data.json")

    if not os.path.exists(caminho_arquivo):
        os.makedirs(os.path.dirname(os.path.abspath(caminho_arquivo)), exist_ok=True)
        print("Baixando conjunto de dados de instruções (Cap. 7)...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            conteudo = resp.read().decode("utf-8")
        with open(caminho_arquivo, "w", encoding="utf-8") as f_out:
            f_out.write(conteudo)

    with open(caminho_arquivo, "r", encoding="utf-8") as f:
        return json.load(f)


def formatar_instrucao(registro: dict) -> str:
    """
    Converte um registro (`instruction`, `input`) para o template Alpaca.
    Quando `input` está vazio, omite o bloco `### Input:`.
    """
    texto_instrucao = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{registro['instruction']}"
    )
    texto_entrada = f"\n\n### Input:\n{registro['input']}" if registro.get("input") else ""
    return texto_instrucao + texto_entrada


def formatar_resposta_alvo(registro: dict) -> str:
    """Formata a seção `### Response:` com a saída esperada."""
    return f"\n\n### Response:\n{registro['output']}"


def dividir_dados_instrucoes(
    dados: list[dict],
    fracao_treino: float = 0.85,
    fracao_teste: float = 0.10,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Particiona os registros em Treino (85%), Validação (5%) e Teste (10%)."""
    tam_treino = int(len(dados) * fracao_treino)
    tam_teste = int(len(dados) * fracao_teste)

    dados_treino = dados[:tam_treino]
    dados_teste = dados[tam_treino : tam_treino + tam_teste]
    dados_val = dados[tam_treino + tam_teste :]
    return dados_treino, dados_val, dados_teste


# ══════════════════════════════════════════════════════════════════════════════
# 2. DATASET E ORGANIZAÇÃO DE LOTES COM MÁSCARA (-100)
# ══════════════════════════════════════════════════════════════════════════════
class DatasetInstrucoes(Dataset):
    """Pré-tokeniza as instruções completas (prompt + resposta esperada)."""

    def __init__(self, dados: list[dict], tokenizer, incluir_tam_prompt: bool = False):
        self.dados = dados
        self.incluir_tam_prompt = incluir_tam_prompt
        self.encoded_texts: list[list[int]] = []
        self.tamanhos_prompt: list[int] = []

        for reg in dados:
            cabecalho = formatar_instrucao(reg) + "\n\n### Response:\n"
            texto_completo = cabecalho + str(reg["output"])
            self.encoded_texts.append(tokenizer.encode(texto_completo))
            self.tamanhos_prompt.append(len(tokenizer.encode(cabecalho)))

    def __len__(self) -> int:
        return len(self.dados)

    def __getitem__(self, idx: int):
        if self.incluir_tam_prompt:
            return self.encoded_texts[idx], self.tamanhos_prompt[idx]
        return self.encoded_texts[idx]


def colar_lote_instrucoes(
    lote: list,
    pad_token_id: int = 50256,
    ignore_index: int = -100,
    comprimento_maximo: int | None = 1024,
    mascarar_prompt: bool = False,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Função de colação personalizada (Cap. 7, Listing 7.5):
      1. Adiciona um token `<|endoftext|>` (50256) ao final de cada exemplo;
      2. Faz padding dinâmico até a maior sequência do lote atual;
      3. Constrói `inputs = padded[:-1]` e `targets = padded[1:]`;
      4. Mantém apenas o PRIMEIRO `50256` em `targets` (para ensinar parada por EOS)
         e substitui os demais tokens de padding por `-100` (`ignore_index`).
    """
    tem_tam_prompt = len(lote) > 0 and isinstance(lote[0], tuple)
    sequencias = [item[0] for item in lote] if tem_tam_prompt else lote
    tamanhos_prompt = [item[1] for item in lote] if tem_tam_prompt else [0] * len(lote)

    max_len_lote = max(len(seq) + 1 for seq in sequencias)
    lista_inputs, lista_targets = [], []

    for seq, tam_p in zip(sequencias, tamanhos_prompt):
        nova_seq = list(seq) + [pad_token_id]
        preenchida = nova_seq + [pad_token_id] * (max_len_lote - len(nova_seq))

        inputs = torch.tensor(preenchida[:-1], dtype=torch.long)
        targets = torch.tensor(preenchida[1:], dtype=torch.long)

        mascara_pad = targets == pad_token_id
        indices = torch.nonzero(mascara_pad).squeeze(-1)
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        if mascarar_prompt and tam_p > 1:
            targets[: tam_p - 1] = ignore_index

        if comprimento_maximo is not None:
            inputs = inputs[:comprimento_maximo]
            targets = targets[:comprimento_maximo]

        lista_inputs.append(inputs)
        lista_targets.append(targets)

    return torch.stack(lista_inputs).to(device), torch.stack(lista_targets).to(device)


def criar_dataloaders_instrucoes(
    dados: list[dict],
    tokenizer,
    batch_size: int = 8,
    comprimento_maximo: int = 1024,
    mascarar_prompt: bool = False,
    device: torch.device | str = "cpu",
    seed: int = 123,
) -> tuple[DataLoader, DataLoader, DataLoader, tuple[list[dict], list[dict], list[dict]]]:
    """Cria os `DataLoader`s de treino, validação e teste para instruction fine-tuning."""
    dados_treino, dados_val, dados_teste = dividir_dados_instrucoes(dados)

    fn_colacao = partial(
        colar_lote_instrucoes,
        pad_token_id=50256,
        ignore_index=-100,
        comprimento_maximo=comprimento_maximo,
        mascarar_prompt=mascarar_prompt,
        device=device,
    )

    ds_treino = DatasetInstrucoes(dados_treino, tokenizer, incluir_tam_prompt=mascarar_prompt)
    ds_val = DatasetInstrucoes(dados_val, tokenizer, incluir_tam_prompt=mascarar_prompt)
    ds_teste = DatasetInstrucoes(dados_teste, tokenizer, incluir_tam_prompt=mascarar_prompt)

    gerador = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        ds_treino, batch_size=batch_size, collate_fn=fn_colacao,
        shuffle=True, drop_last=True, num_workers=0, generator=gerador,
    )
    val_loader = DataLoader(
        ds_val, batch_size=batch_size, collate_fn=fn_colacao,
        shuffle=False, drop_last=False, num_workers=0,
    )
    test_loader = DataLoader(
        ds_teste, batch_size=batch_size, collate_fn=fn_colacao,
        shuffle=False, drop_last=False, num_workers=0,
    )
    return train_loader, val_loader, test_loader, (dados_treino, dados_val, dados_teste)


# ══════════════════════════════════════════════════════════════════════════════
# 3. GERAÇÃO DE RESPOSTAS E TREINAMENTO DE INSTRUÇÕES
# ══════════════════════════════════════════════════════════════════════════════
def extrair_texto_resposta(texto_gerado: str, texto_prompt: str) -> str:
    """Extrai apenas o conteúdo gerado após `### Response:`, limpando marcadores extras."""
    continuacao = texto_gerado[len(texto_prompt):]
    if "### Response:" in continuacao:
        continuacao = continuacao.split("### Response:", 1)[1]
    for marcador_parada in ("\n\n### Instruction:", "\n\n### Input:", "<|endoftext|>"):
        if marcador_parada in continuacao:
            continuacao = continuacao.split(marcador_parada, 1)[0]
    return continuacao.strip()


def gerar_resposta_instrucao(
    registro: dict,
    model: GPTModel,
    tokenizer,
    device: torch.device,
    max_new_tokens: int = 128,
) -> str:
    """Formata o prompt da instrução e gera a resposta parando em `<|endoftext|>` (50256)."""
    model.eval()
    prompt = formatar_instrucao(registro)
    idx = text_to_token_ids(prompt, tokenizer).to(device)

    ids_saida = generate(
        model=model,
        idx=idx,
        max_new_tokens=max_new_tokens,
        context_size=model.cfg["context_length"],
        temperature=0.0,
        eos_id=50256,
    )
    texto_completo = token_ids_to_text(ids_saida.cpu(), tokenizer)
    return extrair_texto_resposta(texto_completo, prompt)


def _normalizar_tokens(texto: str) -> list[str]:
    """Minúsculas, remove pontuação nas bordas e separa por espaço."""
    pontuacao = ".,;:!?\"'()[]{}"
    return [t.strip(pontuacao) for t in texto.lower().split() if t.strip(pontuacao)]


def pontuar_resposta(resposta: str, esperado: str) -> dict:
    """
    Response Evaluation automática (sem LLM juiz): compara a resposta gerada com
    a resposta de referência por correspondência exata normalizada e F1 de tokens
    (sobreposição de palavras, como no SQuAD).
    """
    r_tok = _normalizar_tokens(resposta)
    e_tok = _normalizar_tokens(esperado)
    exata = float(r_tok == e_tok and len(e_tok) > 0)
    if not r_tok or not e_tok:
        return {"exata": exata, "f1_tokens": 0.0}

    restantes = list(e_tok)
    comuns = 0
    for tok in r_tok:
        if tok in restantes:
            restantes.remove(tok)
            comuns += 1
    if comuns == 0:
        return {"exata": exata, "f1_tokens": 0.0}
    precisao = comuns / len(r_tok)
    revocacao = comuns / len(e_tok)
    return {"exata": exata, "f1_tokens": 2 * precisao * revocacao / (precisao + revocacao)}


def avaliar_respostas(
    registros: list[dict],
    model: GPTModel,
    tokenizer,
    device: torch.device,
    max_new_tokens: int = 80,
) -> dict:
    """Gera respostas para `registros` e agrega correspondência exata e F1 de tokens."""
    respostas, notas = [], []
    for reg in registros:
        resposta = gerar_resposta_instrucao(reg, model, tokenizer, device, max_new_tokens)
        respostas.append(resposta)
        notas.append(pontuar_resposta(resposta, str(reg["output"])))
    n = max(1, len(notas))
    return {
        "num_exemplos": len(notas),
        "exata_media": sum(x["exata"] for x in notas) / n,
        "f1_tokens_medio": sum(x["f1_tokens"] for x in notas) / n,
        "respostas": respostas,
        "notas": notas,
    }


def treinar_modelo_instrucoes(
    model: GPTModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int = 2,
    eval_freq: int = 25,
    eval_iter: int = 5,
    exemplo_amostra: dict | None = None,
    tokenizer=None,
) -> dict:
    """Executa o loop de instruction fine-tuning reutilizando `src/training/loss.py`."""
    train_losses, val_losses, passos = [], [], []
    passo_global = -1

    for epoch in range(1, num_epochs + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(xb, yb, model, device)
            loss.backward()
            optimizer.step()
            passo_global += 1

            if passo_global % eval_freq == 0:
                tr_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
                va_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
                train_losses.append(tr_loss)
                val_losses.append(va_loss)
                passos.append(passo_global)
                print(
                    f"  Época {epoch:02d} (Passo {passo_global:04d}) | "
                    f"Treino Loss: {tr_loss:.4f} (PPL {calc_perplexity(tr_loss):6.2f}) | "
                    f"Val Loss: {va_loss:.4f} (PPL {calc_perplexity(va_loss):6.2f})"
                )
                model.train()

        if exemplo_amostra is not None and tokenizer is not None:
            amostra = gerar_resposta_instrucao(
                exemplo_amostra, model, tokenizer, device, max_new_tokens=64
            )
            print(f">>> [Fim Época {epoch:02d}] Amostra de resposta: {amostra!r}")

    return {"passos": passos, "train_losses": train_losses, "val_losses": val_losses}


def executar_pipeline_instrucoes(
    tamanho_modelo: str = "124M",
    num_epochs: int = 2,
    batch_size: int = 8,
    lr: float = 5e-5,
    weight_decay: float = 0.1,
    max_amostras: int | None = None,
    num_exemplos_aval: int = 8,
    num_aval_respostas: int | None = None,
    device: torch.device | str | None = None,
    pasta_dados: str = PASTA_DADOS_PADRAO,
    seed: int = 123,
) -> dict:
    """Executa ponta a ponta o Entregável 5 e registra respostas antes e depois."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    tokenizer = tiktoken.get_encoding("gpt2")

    dados = baixar_e_carregar_instrucoes(
        caminho_arquivo=os.path.join(pasta_dados, "instruction-data.json")
    )
    total_disponivel = len(dados)
    com_input = sum(1 for item in dados if item.get("input"))

    if max_amostras is not None and max_amostras < len(dados):
        dados = dados[:max_amostras]

    train_loader, val_loader, test_loader, (dados_treino, dados_val, dados_teste) = (
        criar_dataloaders_instrucoes(
            dados=dados, tokenizer=tokenizer, batch_size=batch_size,
            comprimento_maximo=1024, device="cpu", seed=seed,
        )
    )

    model, _ = carregar_gpt_pretreinado(
        tamanho_modelo=tamanho_modelo, device=device, drop_rate=0.0, pasta_modelos=pasta_dados
    )

    # Avaliação ANTES do instruction fine-tuning
    val_loss_antes = calc_loss_loader(val_loader, model, device, num_batches=5)
    test_loss_antes = calc_loss_loader(test_loader, model, device, num_batches=5)
    registros_aval = dados_teste if num_aval_respostas is None else dados_teste[:num_aval_respostas]
    aval_antes = avaliar_respostas(registros_aval, model, tokenizer, device)

    exemplos_teste = dados_teste[: min(num_exemplos_aval, len(dados_teste))]
    exemplos_extras = [
        {
            "instruction": "Convert the active sentence to passive.",
            "input": "The engineer tested the electronic circuit.",
            "output": "The electronic circuit was tested by the engineer.",
        },
        {
            "instruction": "Give three synonyms for the word 'fast'.",
            "input": "",
            "output": "Quick, rapid, swift.",
        },
    ]
    exemplos_demo = exemplos_teste + exemplos_extras

    respostas_antes = [
        gerar_resposta_instrucao(reg, model, tokenizer, device, max_new_tokens=80)
        for reg in exemplos_demo
    ]

    # Ajuste fino para seguir instruções
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    t0 = time.time()
    historico = treinar_modelo_instrucoes(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=num_epochs,
        eval_freq=max(1, len(train_loader) // 3),
        eval_iter=5,
        exemplo_amostra=dados_val[0] if dados_val else None,
        tokenizer=tokenizer,
    )
    tempo_s = time.time() - t0

    # Avaliação DEPOIS do instruction fine-tuning
    val_loss_depois = calc_loss_loader(val_loader, model, device, num_batches=5)
    test_loss_depois = calc_loss_loader(test_loader, model, device, num_batches=5)
    aval_depois = avaliar_respostas(registros_aval, model, tokenizer, device)

    respostas_depois = [
        gerar_resposta_instrucao(reg, model, tokenizer, device, max_new_tokens=80)
        for reg in exemplos_demo
    ]

    comparacoes = []
    for reg, r_antes, r_depois in zip(exemplos_demo, respostas_antes, respostas_depois):
        comparacoes.append({
            "instrucao": reg["instruction"],
            "entrada": reg.get("input", ""),
            "resposta_esperada": reg["output"],
            "antes_finetuning": r_antes,
            "depois_finetuning": r_depois,
        })

    caminho_saida = os.path.join(pasta_dados, "instruction-responses.json")
    with open(caminho_saida, "w", encoding="utf-8") as f:
        json.dump(comparacoes, f, indent=2, ensure_ascii=False)

    return {
        "meta_dados": {
            "total_disponivel": total_disponivel,
            "com_campo_input": com_input,
            "sem_campo_input": total_disponivel - com_input,
            "total_usado": len(dados),
            "tam_treino": len(dados_treino),
            "tam_validacao": len(dados_val),
            "tam_teste": len(dados_teste),
        },
        "hiperparametros": {
            "tamanho_modelo": tamanho_modelo,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "tempo_s": tempo_s,
        },
        "metricas": {
            "val_loss_antes": val_loss_antes,
            "val_ppl_antes": calc_perplexity(val_loss_antes),
            "test_loss_antes": test_loss_antes,
            "test_ppl_antes": calc_perplexity(test_loss_antes),
            "val_loss_depois": val_loss_depois,
            "val_ppl_depois": calc_perplexity(val_loss_depois),
            "test_loss_depois": test_loss_depois,
            "test_ppl_depois": calc_perplexity(test_loss_depois),
            "respostas_num_exemplos": aval_depois["num_exemplos"],
            "respostas_exata_antes": aval_antes["exata_media"],
            "respostas_exata_depois": aval_depois["exata_media"],
            "respostas_f1_antes": aval_antes["f1_tokens_medio"],
            "respostas_f1_depois": aval_depois["f1_tokens_medio"],
        },
        "avaliacao_teste": [
            {
                "instrucao": reg["instruction"],
                "entrada": reg.get("input", ""),
                "resposta_esperada": reg["output"],
                "antes": ra, "f1_antes": na["f1_tokens"],
                "depois": rd, "f1_depois": nd["f1_tokens"],
            }
            for reg, ra, na, rd, nd in zip(
                registros_aval, aval_antes["respostas"], aval_antes["notas"],
                aval_depois["respostas"], aval_depois["notas"],
            )
        ],
        "historico": historico,
        "comparacoes": comparacoes,
        "arquivo_respostas": caminho_saida,
    }


def exibir_relatorio_entregavel5(res: dict) -> None:
    """Exibe no terminal o relatório completo do Entregável 5."""
    dm = res["meta_dados"]
    m = res["metricas"]

    print("\n" + "=" * 78)
    print(" ENTREGÁVEL 5 — INSTRUCTION FINE-TUNING (SEGUIR INSTRUÇÕES)")
    print("=" * 78)
    print(
        f"Dataset `instruction-data.json`: {dm['total_disponivel']} exemplos "
        f"({dm['com_campo_input']} com campo 'input', {dm['sem_campo_input']} sem 'input')"
    )
    print(
        f"Partição utilizada ({dm['total_usado']}): "
        f"Treino={dm['tam_treino']} | Validação={dm['tam_validacao']} | Teste={dm['tam_teste']}"
    )
    print(f"Teste Inédito ANTES  | Loss: {m['test_loss_antes']:.4f} | PPL: {m['test_ppl_antes']:.2f}")
    print(f"Teste Inédito DEPOIS | Loss: {m['test_loss_depois']:.4f} | PPL: {m['test_ppl_depois']:.2f}")
    print(
        f"Response Evaluation ({m['respostas_num_exemplos']} instruções de teste): "
        f"F1 de tokens {m['respostas_f1_antes']:.3f} -> {m['respostas_f1_depois']:.3f} | "
        f"Exata {m['respostas_exata_antes']:.1%} -> {m['respostas_exata_depois']:.1%}"
    )

    print("\n--- Comparação de Respostas em Instruções Inéditas (Antes vs. Depois) ---")
    for i, item in enumerate(res["comparacoes"], start=1):
        print(f"\n[{i}] Instrução : {item['instrucao']}")
        if item["entrada"]:
            print(f"    Entrada   : {item['entrada']}")
        print(f"    Esperado  : {item['resposta_esperada']!r}")
        print(f"    ANTES     : {item['antes_finetuning']!r}")
        print(f"    DEPOIS    : {item['depois_finetuning']!r}")


if __name__ == "__main__":
    resultado = executar_pipeline_instrucoes()
    exibir_relatorio_entregavel5(resultado)
