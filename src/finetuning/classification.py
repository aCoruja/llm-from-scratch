"""
Sprint 6 — Entregáveis 3 e 4: Fine-Tuning para Classificação e Avaliação (Cap. 6)
=================================================================================
Adapta o modelo GPT-2 pré-treinado para classificação binária de mensagens
(`spam` = 1 vs. `ham` / não spam = 0) e avalia o desempenho em dados inéditos:

  Entregável 3:
    - Preparação e balanceamento da base SMS Spam Collection;
    - `DatasetSpam` com truncamento e padding à direita via `<|endoftext|>` (50256);
    - Congelamento (`requires_grad = False`), substituição de `model.out_head` por
      `nn.Linear(emb_dim, 2)` e liberação seletiva de `trf_blocks[-1]` e `final_norm`;
    - Função `classificar_texto` para inferência direta sobre qualquer frase.

  Entregável 4:
    - Avaliação antes e depois do fine-tuning em conjunto de teste inédito (20%);
    - Acurácia, Precisão, Revocação (Recall), F1-Score, Matriz de Confusão e erros.
"""

from __future__ import annotations

import os
import sys
import time
import urllib.request
import zipfile

_RAIZ_PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _RAIZ_PROJETO not in sys.path:
    sys.path.insert(0, _RAIZ_PROJETO)

import pandas as pd
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.finetuning.pretrained_weights import PASTA_DADOS_PADRAO, carregar_gpt_pretreinado
from src.gpt.gpt_model import GPTModel

URL_SPAM_ZIP = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
URL_SPAM_BACKUP = (
    "https://f001.backblazeb2.com/file/LLMs-from-scratch/sms_spam_collection/SMSSpamCollection.tsv"
)
MAPA_ROTULOS = {"ham": 0, "spam": 1}
ID_PARA_ROTULO = {0: "ham (não spam)", 1: "spam"}


# ══════════════════════════════════════════════════════════════════════════════
# 1. PREPARAÇÃO, PRÉ-PROCESSAMENTO E LOTES DE DADOS
# ══════════════════════════════════════════════════════════════════════════════
def baixar_e_carregar_spam(pasta_dados: str = PASTA_DADOS_PADRAO) -> pd.DataFrame:
    """Localiza ou baixa a base SMS Spam Collection e retorna um `DataFrame`."""
    os.makedirs(pasta_dados, exist_ok=True)
    caminho_tsv = os.path.join(pasta_dados, "SMSSpamCollection.tsv")
    caminho_alt = os.path.join(pasta_dados, "SMSSpamCollection")

    if os.path.exists(caminho_alt) and not os.path.exists(caminho_tsv):
        caminho_tsv = caminho_alt

    if not os.path.exists(caminho_tsv):
        caminho_zip = os.path.join(pasta_dados, "sms_spam_collection.zip")
        try:
            print("Baixando conjunto de dados SMS Spam Collection (UCI)...")
            req = urllib.request.Request(URL_SPAM_ZIP, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(caminho_zip, "wb") as f_out:
                f_out.write(resp.read())
            with zipfile.ZipFile(caminho_zip, "r") as zf:
                with zf.open("SMSSpamCollection") as f_in, open(caminho_tsv, "wb") as f_dst:
                    f_dst.write(f_in.read())
            os.remove(caminho_zip)
        except Exception as erro:
            print(f"  [Aviso] Falha na URL UCI ({erro}); baixando do mirror...")
            req = urllib.request.Request(URL_SPAM_BACKUP, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(caminho_tsv, "wb") as f_dst:
                f_dst.write(resp.read())

    return pd.read_csv(caminho_tsv, sep="\t", header=None, names=["Label", "Text"], encoding="utf-8")


def criar_dataset_balanceado(df: pd.DataFrame, seed: int = 123) -> pd.DataFrame:
    """Subamostra a classe majoritária (`ham`) para igualar a quantidade de `spam`."""
    df_spam = df[df["Label"] == "spam"]
    df_ham = df[df["Label"] == "ham"]

    ham_amostrado = df_ham.sample(len(df_spam), random_state=seed)
    df_balanceado = pd.concat([ham_amostrado, df_spam], ignore_index=True)
    df_balanceado["Label"] = df_balanceado["Label"].map(MAPA_ROTULOS)
    return df_balanceado


def dividir_dados_aleatoriamente(
    df: pd.DataFrame,
    fracao_treino: float = 0.70,
    fracao_validacao: float = 0.10,
    seed: int = 123,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Embaralha e particiona o dataset em Treino (70%), Validação (10%) e Teste (20%)."""
    embaralhado = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    fim_treino = int(len(embaralhado) * fracao_treino)
    fim_val = fim_treino + int(len(embaralhado) * fracao_validacao)

    df_treino = embaralhado.iloc[:fim_treino].reset_index(drop=True)
    df_val = embaralhado.iloc[fim_treino:fim_val].reset_index(drop=True)
    df_teste = embaralhado.iloc[fim_val:].reset_index(drop=True)
    return df_treino, df_val, df_teste


class DatasetSpam(Dataset):
    """
    Dataset PyTorch para classificação de textos com truncamento e padding uniforme.
    Usa `<|endoftext|>` (`pad_token_id = 50256`) à direita para padronizar o lote.
    """

    def __init__(
        self,
        fonte_dados: str | pd.DataFrame,
        tokenizer,
        max_length: int | None = None,
        pad_token_id: int = 50256,
    ):
        if isinstance(fonte_dados, pd.DataFrame):
            self.data = fonte_dados.reset_index(drop=True)
        else:
            self.data = pd.read_csv(fonte_dados)

        self.pad_token_id = pad_token_id
        self.encoded_texts = [tokenizer.encode(str(texto)) for texto in self.data["Text"]]

        if max_length is None:
            self.max_length = self._maior_comprimento()
        else:
            self.max_length = max_length
            self.encoded_texts = [seq[:self.max_length] for seq in self.encoded_texts]

        self.encoded_texts = [
            seq + [self.pad_token_id] * (self.max_length - len(seq))
            for seq in self.encoded_texts
        ]

    def _maior_comprimento(self) -> int:
        if not self.encoded_texts:
            return 1
        return max(1, max(len(seq) for seq in self.encoded_texts))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = torch.tensor(self.encoded_texts[idx], dtype=torch.long)
        rotulo = torch.tensor(int(self.data.iloc[idx]["Label"]), dtype=torch.long)
        return ids, rotulo


def criar_dataloaders_spam(
    pasta_dados: str = PASTA_DADOS_PADRAO,
    batch_size: int = 8,
    seed: int = 123,
    max_amostras: int | None = None,
    tokenizer=None,
) -> tuple[DataLoader, DataLoader, DataLoader, DatasetSpam, dict]:
    """Prepara a base balanceada, salva os CSVs em `data/` e retorna os `DataLoader`s."""
    if tokenizer is None:
        tokenizer = tiktoken.get_encoding("gpt2")

    df_bruto = baixar_e_carregar_spam(pasta_dados=pasta_dados)
    contagem_bruta = df_bruto["Label"].value_counts().to_dict()

    df_bal = criar_dataset_balanceado(df_bruto, seed=seed)
    if max_amostras is not None and max_amostras < len(df_bal):
        df_bal = df_bal.sample(max_amostras, random_state=seed).reset_index(drop=True)

    df_treino, df_val, df_teste = dividir_dados_aleatoriamente(df_bal, seed=seed)

    df_treino.to_csv(os.path.join(pasta_dados, "spam_train.csv"), index=False)
    df_val.to_csv(os.path.join(pasta_dados, "spam_validation.csv"), index=False)
    df_teste.to_csv(os.path.join(pasta_dados, "spam_test.csv"), index=False)

    ds_treino = DatasetSpam(df_treino, tokenizer=tokenizer, max_length=None)
    ds_val = DatasetSpam(df_val, tokenizer=tokenizer, max_length=ds_treino.max_length)
    ds_teste = DatasetSpam(df_teste, tokenizer=tokenizer, max_length=ds_treino.max_length)

    gerador = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        ds_treino, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0, generator=gerador
    )
    val_loader = DataLoader(ds_val, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
    test_loader = DataLoader(ds_teste, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)

    meta = {
        "total_bruto": len(df_bruto),
        "contagem_bruta": contagem_bruta,
        "total_balanceado": len(df_bal),
        "tam_treino": len(ds_treino),
        "tam_validacao": len(ds_val),
        "tam_teste": len(ds_teste),
        "max_length": ds_treino.max_length,
        "batch_size": batch_size,
    }
    return train_loader, val_loader, test_loader, ds_treino, meta


# ══════════════════════════════════════════════════════════════════════════════
# 2. CONGELAMENTO DE PARÂMETROS E ADAPTAÇÃO DE `out_head`
# ══════════════════════════════════════════════════════════════════════════════
def preparar_modelo_classificacao(
    model: GPTModel,
    num_classes: int = 2,
    descongelar_ultimo_bloco: bool = True,
    seed: int = 123,
) -> dict:
    """
    Adapta o `GPTModel` para classificação:
      1. Congela todos os parâmetros (`requires_grad = False`);
      2. Substitui `model.out_head` por `nn.Linear(emb_dim, num_classes)`;
      3. Descongela `model.trf_blocks[-1]` e `model.final_norm` para ajuste fino.
    """
    device = next(model.parameters()).device

    for param in model.parameters():
        param.requires_grad = False

    torch.manual_seed(seed)
    model.out_head = nn.Linear(
        in_features=model.cfg["emb_dim"], out_features=num_classes
    ).to(device)

    if descongelar_ultimo_bloco:
        for param in model.trf_blocks[-1].parameters():
            param.requires_grad = True
        for param in model.final_norm.parameters():
            param.requires_grad = True

    total = sum(p.numel() for p in model.parameters())
    treinaveis = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total_params": total,
        "treinaveis_params": treinaveis,
        "congelados_params": total - treinaveis,
        "percentual_treinavel": 100.0 * treinaveis / total,
        "out_head_params": sum(p.numel() for p in model.out_head.parameters()),
        "ultimo_bloco_params": sum(
            p.numel() for p in model.trf_blocks[-1].parameters() if p.requires_grad
        ),
        "final_norm_params": sum(
            p.numel() for p in model.final_norm.parameters() if p.requires_grad
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. TREINAMENTO, MÉTRICAS E AVALIAÇÃO (ENTREGÁVEIS 3 E 4)
# ══════════════════════════════════════════════════════════════════════════════
def calcular_perda_lote_classificacao(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model: GPTModel,
    device: torch.device,
) -> torch.Tensor:
    """Calcula a entropia cruzada usando os logits da última posição temporal (`[:, -1, :]`)."""
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)[:, -1, :]
    return F.cross_entropy(logits, target_batch)


def calcular_perda_loader_classificacao(
    data_loader: DataLoader,
    model: GPTModel,
    device: torch.device,
    num_batches: int | None = None,
) -> float:
    """Calcula a perda média de classificação em um `DataLoader`."""
    model.eval()
    if len(data_loader) == 0:
        return float("nan")

    soma_perda = 0.0
    n_lotes = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    with torch.no_grad():
        for i, (xb, yb) in enumerate(data_loader):
            if i >= n_lotes:
                break
            soma_perda += calcular_perda_lote_classificacao(xb, yb, model, device).item()
    return soma_perda / n_lotes


def calcular_acuracia_loader(
    data_loader: DataLoader,
    model: GPTModel,
    device: torch.device,
    num_batches: int | None = None,
) -> float:
    """Calcula a fração de acertos de classificação em um `DataLoader`."""
    model.eval()
    if len(data_loader) == 0:
        return float("nan")

    acertos, total_exemplos = 0, 0
    n_lotes = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    with torch.no_grad():
        for i, (xb, yb) in enumerate(data_loader):
            if i >= n_lotes:
                break
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)[:, -1, :]
            predicoes = torch.argmax(logits, dim=-1)
            total_exemplos += predicoes.shape[0]
            acertos += (predicoes == yb).sum().item()

    return acertos / total_exemplos if total_exemplos > 0 else 0.0


def calcular_metricas_classificacao(rotulos_reais: list[int], rotulos_preditos: list[int]) -> dict:
    """
    Calcula Matriz de Confusão (`VP`, `VN`, `FP`, `FN`), Acurácia, Precisão,
    Revocação (Recall) e F1-Score para a classe positiva (`1` = spam).
    """
    if len(rotulos_reais) != len(rotulos_preditos):
        raise ValueError("rotulos_reais e rotulos_preditos devem ter o mesmo tamanho.")
    total = len(rotulos_reais)
    if total == 0:
        return {
            "acuracia": 0.0, "precisao": 0.0, "revocacao": 0.0, "f1_score": 0.0,
            "matriz_confusao": {"VP": 0, "VN": 0, "FP": 0, "FN": 0},
        }

    vp = sum(1 for r, p in zip(rotulos_reais, rotulos_preditos) if r == 1 and p == 1)
    vn = sum(1 for r, p in zip(rotulos_reais, rotulos_preditos) if r == 0 and p == 0)
    fp = sum(1 for r, p in zip(rotulos_reais, rotulos_preditos) if r == 0 and p == 1)
    fn = sum(1 for r, p in zip(rotulos_reais, rotulos_preditos) if r == 1 and p == 0)

    acuracia = (vp + vn) / total
    precisao = vp / (vp + fp) if (vp + fp) > 0 else 0.0
    revocacao = vp / (vp + fn) if (vp + fn) > 0 else 0.0
    f1_score = (
        2.0 * precisao * revocacao / (precisao + revocacao)
        if (precisao + revocacao) > 0
        else 0.0
    )

    return {
        "acuracia": acuracia,
        "precisao": precisao,
        "revocacao": revocacao,
        "f1_score": f1_score,
        "matriz_confusao": {"VP": vp, "VN": vn, "FP": fp, "FN": fn},
    }


def avaliar_classificador(
    model: GPTModel,
    data_loader: DataLoader,
    device: torch.device,
    tokenizer=None,
    max_exemplos_erro: int = 5,
) -> dict:
    """Avalia o classificador em dados não vistos e coleta exemplos de erro."""
    model.eval()
    reais, preditos = [], []
    soma_perda = 0.0
    erros = []

    with torch.no_grad():
        for xb, yb in data_loader:
            xb_dev, yb_dev = xb.to(device), yb.to(device)
            logits = model(xb_dev)[:, -1, :]
            soma_perda += F.cross_entropy(logits, yb_dev).item()

            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

            for seq, r_val, p_val, prob_vec in zip(xb.cpu(), yb.cpu(), preds.cpu(), probs.cpu()):
                r_int = int(r_val.item())
                p_int = int(p_val.item())
                reais.append(r_int)
                preditos.append(p_int)

                if r_int != p_int and len(erros) < max_exemplos_erro and tokenizer is not None:
                    ids_limpos = [i for i in seq.tolist() if i != 50256]
                    erros.append({
                        "texto": tokenizer.decode(ids_limpos),
                        "real": ID_PARA_ROTULO[r_int],
                        "predito": ID_PARA_ROTULO[p_int],
                        "prob_spam": round(float(prob_vec[1].item()), 4),
                    })

    metricas = calcular_metricas_classificacao(reais, preditos)
    metricas["loss"] = soma_perda / len(data_loader) if len(data_loader) > 0 else float("nan")
    metricas["num_amostras"] = len(reais)
    metricas["exemplos_erro"] = erros
    return metricas


def treinar_classificador(
    model: GPTModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int = 5,
    eval_freq: int = 50,
    eval_iter: int = 5,
) -> dict:
    """Rotina de treinamento supervisionado para classificação de textos."""
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    exemplos_vistos, passo_global = 0, -1

    for epoch in range(1, num_epochs + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = calcular_perda_lote_classificacao(xb, yb, model, device)
            loss.backward()
            optimizer.step()

            exemplos_vistos += xb.shape[0]
            passo_global += 1

            if passo_global % eval_freq == 0:
                tr_loss = calcular_perda_loader_classificacao(train_loader, model, device, eval_iter)
                va_loss = calcular_perda_loader_classificacao(val_loader, model, device, eval_iter)
                train_losses.append(tr_loss)
                val_losses.append(va_loss)
                print(
                    f"  Época {epoch:02d} (Passo {passo_global:04d}) | "
                    f"Treino Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f}"
                )
                model.train()

        tr_acc = calcular_acuracia_loader(train_loader, model, device, num_batches=eval_iter)
        va_acc = calcular_acuracia_loader(val_loader, model, device)
        train_accs.append(tr_acc)
        val_accs.append(va_acc)
        print(
            f">>> Fim da Época {epoch:02d}/{num_epochs:02d} | "
            f"Acurácia Treino: {tr_acc * 100:6.2f}% | Acurácia Validação: {va_acc * 100:6.2f}%"
        )

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "exemplos_vistos": exemplos_vistos,
    }


def classificar_texto(
    texto: str,
    model: GPTModel,
    tokenizer,
    device: torch.device,
    max_length: int,
    pad_token_id: int = 50256,
) -> dict:
    """Recebe um texto arbitrário e devolve a classificação predita e probabilidades."""
    model.eval()
    ids = tokenizer.encode(texto)
    limite_modelo = model.cfg["context_length"]
    comp_efetivo = max(1, min(max_length, limite_modelo))

    ids = ids[:comp_efetivo]
    ids += [pad_token_id] * (comp_efetivo - len(ids))
    tensor_entrada = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor_entrada)[:, -1, :]
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        classe_id = int(torch.argmax(probs).item())

    return {
        "texto": texto,
        "classe_id": classe_id,
        "rotulo": ID_PARA_ROTULO[classe_id],
        "confianca": float(probs[classe_id].item()),
        "probabilidades": {
            "ham": float(probs[0].item()),
            "spam": float(probs[1].item()),
        },
    }


def executar_pipeline_classificacao(
    tamanho_modelo: str = "124M",
    num_epochs: int = 5,
    batch_size: int = 8,
    lr: float = 5e-5,
    weight_decay: float = 0.1,
    max_amostras: int | None = None,
    device: torch.device | str | None = None,
    pasta_dados: str = PASTA_DADOS_PADRAO,
    seed: int = 123,
) -> dict:
    """Executa integralmente os Entregáveis 3 e 4 (antes e depois do fine-tuning)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    tokenizer = tiktoken.get_encoding("gpt2")

    train_loader, val_loader, test_loader, ds_treino, meta_dados = criar_dataloaders_spam(
        pasta_dados=pasta_dados, batch_size=batch_size, seed=seed,
        max_amostras=max_amostras, tokenizer=tokenizer,
    )

    model, _ = carregar_gpt_pretreinado(
        tamanho_modelo=tamanho_modelo, device=device, drop_rate=0.0, pasta_modelos=pasta_dados
    )
    info_congelamento = preparar_modelo_classificacao(
        model, num_classes=2, descongelar_ultimo_bloco=True, seed=seed
    )

    # Entregável 4 — Avaliação ANTES do ajuste fino
    antes_treino = avaliar_classificador(model, train_loader, device)
    antes_val = avaliar_classificador(model, val_loader, device)
    antes_teste = avaliar_classificador(model, test_loader, device, tokenizer=tokenizer)

    textos_exemplo = [
        "You are a winner you have been specially selected to receive $1000 cash or a $2000 award!",
        "Hey, just wanted to check if we are still meeting at the lab at 2pm to review the circuit.",
        "URGENT! Your mobile number has won a FREE prize. Call 09061701461 now to claim!",
        "Can you send me the notes from today's artificial intelligence lecture when you get home?",
    ]
    pred_antes = [
        classificar_texto(t, model, tokenizer, device, max_length=ds_treino.max_length)
        for t in textos_exemplo
    ]

    # Entregável 3 — Fine-tuning apenas dos parâmetros descongelados
    params_treinaveis = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params_treinaveis, lr=lr, weight_decay=weight_decay)

    t0 = time.time()
    historico = treinar_classificador(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=num_epochs,
        eval_freq=max(1, len(train_loader) // 2),
        eval_iter=5,
    )
    tempo_s = time.time() - t0

    # Entregável 4 — Avaliação DEPOIS do ajuste fino (mesmo conjunto de teste inédito)
    depois_treino = avaliar_classificador(model, train_loader, device)
    depois_val = avaliar_classificador(model, val_loader, device)
    depois_teste = avaliar_classificador(model, test_loader, device, tokenizer=tokenizer)

    pred_depois = [
        classificar_texto(t, model, tokenizer, device, max_length=ds_treino.max_length)
        for t in textos_exemplo
    ]

    return {
        "meta_dados": meta_dados,
        "info_congelamento": info_congelamento,
        "hiperparametros": {
            "tamanho_modelo": tamanho_modelo,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "tempo_s": tempo_s,
        },
        "historico": historico,
        "antes": {"treino": antes_treino, "validacao": antes_val, "teste": antes_teste},
        "depois": {"treino": depois_treino, "validacao": depois_val, "teste": depois_teste},
        "predicoes_amostra": {"antes": pred_antes, "depois": pred_depois},
    }


def exibir_relatorio_entregaveis_3_4(res: dict) -> None:
    """Exibe no terminal o relatório detalhado dos Entregáveis 3 e 4."""
    dm = res["meta_dados"]
    ic = res["info_congelamento"]
    b_te = res["antes"]["teste"]
    a_te = res["depois"]["teste"]

    print("\n" + "=" * 78)
    print(" ENTREGÁVEIS 3 E 4 — FINE-TUNING E AVALIAÇÃO DE CLASSIFICAÇÃO (SPAM)")
    print("=" * 78)
    print(
        f"Base bruta : {dm['total_bruto']} msgs {dm['contagem_bruta']} -> "
        f"Balanceada: {dm['total_balanceado']} msgs"
    )
    print(
        f"Partição   : Treino={dm['tam_treino']} | Validação={dm['tam_validacao']} | "
        f"Teste (inédito)={dm['tam_teste']} | max_length={dm['max_length']} tokens"
    )
    print(
        f"Parâmetros : Total={ic['total_params']:,} | Congelados={ic['congelados_params']:,} | "
        f"Treináveis={ic['treinaveis_params']:,} ({ic['percentual_treinavel']:.2f}%)"
    )
    print(
        f"  └─ trf_blocks[-1]: {ic['ultimo_bloco_params']:,} | "
        f"final_norm: {ic['final_norm_params']:,} | out_head: {ic['out_head_params']:,}"
    )

    print("\n--- Conjunto de Teste Inédito (Antes vs. Depois do Fine-Tuning) ---")
    print("| Métrica            | Antes do Ajuste | Depois do Ajuste | Variação       |")
    print("|:-------------------|----------------:|-----------------:|---------------:|")
    for titulo, chave, mult, sufixo in [
        ("Acurácia", "acuracia", 100.0, "%"),
        ("Precisão (Spam)", "precisao", 100.0, "%"),
        ("Revocação (Recall)", "revocacao", 100.0, "%"),
        ("F1-Score", "f1_score", 100.0, "%"),
        ("Perda (Loss)", "loss", 1.0, ""),
    ]:
        v0 = b_te[chave] * mult
        v1 = a_te[chave] * mult
        print(f"| {titulo:<18} | {v0:14.2f}{sufixo} | {v1:15.2f}{sufixo} | {v1 - v0:+13.2f}{sufixo} |")

    cm0 = b_te["matriz_confusao"]
    cm1 = a_te["matriz_confusao"]
    print(f"\nMatriz de Confusão (Teste) ANTES : VN={cm0['VN']}, FP={cm0['FP']}, FN={cm0['FN']}, VP={cm0['VP']}")
    print(f"Matriz de Confusão (Teste) DEPOIS: VN={cm1['VN']}, FP={cm1['FP']}, FN={cm1['FN']}, VP={cm1['VP']}")

    print("\n--- Inferência em Textos de Exemplo (Antes vs. Depois) ---")
    for pa, pd_ in zip(res["predicoes_amostra"]["antes"], res["predicoes_amostra"]["depois"]):
        print(f"\n  Texto : {pd_['texto']!r}")
        print(f"  Antes : {pa['rotulo']:<15} (confiança={pa['confianca'] * 100:5.1f}%)")
        print(f"  Depois: {pd_['rotulo']:<15} (confiança={pd_['confianca'] * 100:5.1f}%)")


if __name__ == "__main__":
    resultado = executar_pipeline_classificacao()
    exibir_relatorio_entregaveis_3_4(resultado)
