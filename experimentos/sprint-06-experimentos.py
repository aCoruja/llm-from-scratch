"""
Sprint 6 — Execução dos Entregáveis 2, 3, 4 e 5 com registro dos resultados
============================================================================
Roda, em sequência, os três pipelines de `src/finetuning/` e grava os números
reais em `experimentos/resultados/sprint-06-dados.json` e as curvas em
`experimentos/resultados/figuras/`:

  1. Entregável 2  — pesos aleatórios vs. pesos pré-treinados do GPT-2 (124M);
  2. Entregáveis 3 e 4 — fine-tuning de classificação (spam) e avaliação no teste;
  3. Entregável 5  — instruction fine-tuning e avaliação das respostas.

Os pesos do GPT-2 (~500 MB) e as bases (SMS Spam Collection, instruction-data.json)
são baixados na primeira execução para `data/` (ignorados pelo git).

Uso:
    PYTHONPATH=. python experimentos/sprint-06-experimentos.py
    PYTHONPATH=. python experimentos/sprint-06-experimentos.py --so classificacao
    PYTHONPATH=. python experimentos/sprint-06-experimentos.py --device cpu
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _RAIZ not in sys.path:
    sys.path.insert(0, _RAIZ)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.finetuning import (
    comparar_aleatorio_vs_pretreinado,
    executar_pipeline_classificacao,
    executar_pipeline_instrucoes,
    exibir_relatorio_entregavel2,
    exibir_relatorio_entregaveis_3_4,
    exibir_relatorio_entregavel5,
)

RESULT_DIR = os.path.join(_RAIZ, "experimentos", "resultados")
FIG_DIR = os.path.join(RESULT_DIR, "figuras")
DATA_JSON = os.path.join(RESULT_DIR, "sprint-06-dados.json")


def _carregar_existente() -> dict:
    if os.path.exists(DATA_JSON):
        with open(DATA_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _salvar(dados: dict) -> None:
    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(DATA_JSON, "w", encoding="utf-8") as f:
        json.dump(dados, f, indent=2, ensure_ascii=False)


def _figura_classificacao(res: dict) -> None:
    h = res["historico"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(h["train_losses"], label="treino", marker="o")
    ax1.plot(h["val_losses"], label="validação", marker="s")
    ax1.set_title("Fine-tuning de classificação — perda")
    ax1.set_xlabel("avaliação (2 por época)")
    ax1.set_ylabel("cross-entropy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    epocas = range(1, len(h["train_accs"]) + 1)
    ax2.plot(epocas, [a * 100 for a in h["train_accs"]], label="treino", marker="o")
    ax2.plot(epocas, [a * 100 for a in h["val_accs"]], label="validação", marker="s")
    ax2.axhline(res["antes"]["teste"]["acuracia"] * 100, ls="--", c="gray", label="teste antes")
    ax2.axhline(res["depois"]["teste"]["acuracia"] * 100, ls=":", c="k", label="teste depois")
    ax2.set_title("Acurácia por época")
    ax2.set_xlabel("época")
    ax2.set_ylabel("acurácia (%)")
    ax2.set_ylim(0, 105)
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "sprint-06-classificacao.png"), dpi=120)
    plt.close(fig)


def _figura_instrucoes(res: dict) -> None:
    h = res["historico"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(h["passos"], h["train_losses"], label="treino", marker="o")
    ax.plot(h["passos"], h["val_losses"], label="validação", marker="s")
    ax.set_title("Instruction fine-tuning — perda")
    ax.set_xlabel("passo de otimização")
    ax.set_ylabel("cross-entropy (tokens não mascarados)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "sprint-06-instrucoes.png"), dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--so", choices=["pesos", "classificacao", "instrucoes"], default=None,
                        help="executa apenas uma etapa (as demais permanecem no JSON)")
    parser.add_argument("--device", default=None, help="cuda | cpu (padrão: cuda se disponível)")
    parser.add_argument("--batch-instrucoes", type=int, default=8)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(FIG_DIR, exist_ok=True)
    dados = _carregar_existente()
    dados["ambiente"] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
    }

    if args.so in (None, "pesos"):
        torch.manual_seed(123)
        t0 = time.time()
        res = comparar_aleatorio_vs_pretreinado(device=device)
        res["tempo_s"] = time.time() - t0
        exibir_relatorio_entregavel2(res)
        dados["entregavel2"] = res
        _salvar(dados)

    if args.so in (None, "classificacao"):
        res = executar_pipeline_classificacao(device=device, num_epochs=5, batch_size=8)
        exibir_relatorio_entregaveis_3_4(res)
        _figura_classificacao(res)
        dados["entregaveis3e4"] = res
        _salvar(dados)

    if args.so in (None, "instrucoes"):
        res = executar_pipeline_instrucoes(
            device=device, num_epochs=2, batch_size=args.batch_instrucoes
        )
        exibir_relatorio_entregavel5(res)
        _figura_instrucoes(res)
        dados["entregavel5"] = res
        _salvar(dados)

    print(f"\nResultados gravados em {os.path.relpath(DATA_JSON, _RAIZ)}")


if __name__ == "__main__":
    main()
