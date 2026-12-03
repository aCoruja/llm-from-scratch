# Sprint 06 — Pesos Pré-Treinados, Fine-Tuning de Classificação e Instruções

**Referência:** Seção 5.5, Capítulo 6 (*Fine-Tuning for Classification*) e Capítulo 7 (*Fine-Tuning to Follow Instructions*) — *Build a Large Language Model (From Scratch)*, Sebastian Raschka.

---

## 1. Entregável 2 — Carregamento de Pesos Pré-Treinados (`src/finetuning/pretrained_weights.py`)

### 1.1 Associação dos Parâmetros à Arquitetura `GPTModel`
As funções `montar_config_gpt_pretreinado`, `atribuir_parametro` e `carregar_pesos_no_gpt` conectam os tensores pré-treinados do GPT-2 diretamente aos componentes construídos nas Sprints 2, 3 e 4 (`GPTModel`, `TransformerBlock`, `MultiHeadAttention`, `FeedForward` e `LayerNorm`):

1. **Ajustes de configuração**: `qkv_bias = True` (pois o GPT-2 oficial possui vetores de bias em Q, K e V) e `context_length = 1024` (dimensão da matriz `wpe`).
2. **Divisão e transposição**:
   - `blocks[b].attn.c_attn.w` possui formato `(768, 2304)` no padrão `Conv1D` da OpenAI; é dividido em 3 matrizes `(768, 768)` via `np.split(..., 3, axis=-1)` e transposto (`.T`) para alimentar `W_query`, `W_key` e `W_value` (`nn.Linear` usa `(d_out, d_in)`).
   - `attn.c_proj.w`, `mlp.c_fc.w` e `mlp.c_proj.w` também são transpostos (`.T`) antes da atribuição em `att.out_proj`, `ff.layers[0]` e `ff.layers[2]`.
   - `wte` alimenta tanto `tok_emb.weight` quanto `out_head.weight` (*weight tying*).

### 1.2 Pesos Aleatórios vs. Pesos Pré-Treinados (`comparar_aleatorio_vs_pretreinado`)

| Critério | Modelo com Pesos Aleatórios | Modelo com Pesos Pré-Treinados (GPT-2 124M) |
|:--|:--|:--|
| **Cross-Entropy Loss** | $\approx 10{,}9$ ($\approx \ln(50257) = 10{,}82$) | $\approx 3{,}5 - 4{,}0$ no corpus `the-verdict.txt` |
| **Perplexidade** | $\approx 55.000+$ (distribuição quase uniforme) | $\approx 33 - 55$ (foco nos tokens plausíveis) |
| **Entropia do próximo token** | $\approx 10{,}8\text{ nats}$ | $\approx 3{,}0 - 5{,}0\text{ nats}$ |
| **Texto gerado** | Subpalavras aleatórias sem sintaxe ou sentido | Texto fluente, gramatical e coerente com o contexto |

---

## 2. Entregável 3 — Fine-Tuning para Classificação (`src/finetuning/classification.py`)

- **Pré-processamento e lotes (`criar_dataset_balanceado`, `DatasetSpam`)**: subamostragem da classe `ham` para igualar os 747 exemplos `spam` (1.494 mensagens 50%/50%), divisão em 70% treino / 10% validação / 20% teste inédito, e padding à direita com `<|endoftext|>` (`50256`).
- **Extração do último token (`[:, -1, :]`)**: graças à máscara causal triangular inferior da Sprint 3, o último token da sequência é o único que acumula atenção sobre todos os tokens anteriores da mensagem.
- **Congelamento (`preparar_modelo_classificacao`)**: congela embeddings e `trf_blocks[0..10]` (`requires_grad = False`), substitui `out_head` por `nn.Linear(768, 2)` e mantém treináveis apenas `trf_blocks[-1]`, `final_norm` e `out_head` (**7.090.946 parâmetros = 5,70%** do total), evitando sobreajuste e reduzindo drasticamente o custo em CPU.
- **Inferência (`classificar_texto`)**: recebe qualquer frase, aplica tokenização/padding e retorna o rótulo (`spam` ou `ham (não spam)`) e a confiança via `softmax`.

---

## 3. Entregável 4 — Avaliação do Modelo de Classificação (`avaliar_classificador`)

Avaliado sobre as **300 mensagens inéditas do conjunto de teste** com `calcular_metricas_classificacao` (Matriz de Confusão `VP`, `VN`, `FP`, `FN`, Acurácia, Precisão, Revocação e F1-Score):

- **Antes do ajuste fino**: como `out_head (768 -> 2)` acaba de ser inicializada aleatoriamente, a acurácia no teste fica em torno de ~50% (comportamento próximo ao acaso, com desequilíbrio severo entre precisão e revocação).
- **Depois do ajuste fino**: a adaptação de `trf_blocks[-1]` + `final_norm` + `out_head` eleva Acurácia, Precisão, Revocação e F1-Score para ~95%–98% nos dados inéditos, reduzindo tanto falsos positivos (`FP`) quanto falsos negativos (`FN`).

---

## 4. Entregável 5 — Fine-Tuning para Seguir Instruções (`src/finetuning/instruction.py`)

- **Estrutura e formatação (`formatar_instrucao`, `DatasetInstrucoes`)**: organiza os 1.100 registros (`instruction`, `input`, `output`) no template Alpaca (85% treino, 5% validação, 10% teste).
- **Lotes e máscara de perda (`colar_lote_instrucoes`)**: aplica padding dinâmico por lote com `50256`, desloca `inputs = padded[:-1]` e `targets = padded[1:]`, **preserva o primeiro `50256`** em `targets` (ensinando o modelo a encerrar a resposta em `eos_id=50256`) e mascara todos os tokens de padding extras com `ignore_index = -100` (ignorados nativamente por `calc_loss_batch` da Sprint 5).
- **Comportamento antes vs. depois (`gerar_resposta_instrucao`)**: antes do ajuste, o modelo apenas continua/repete o texto da instrução; após o instruction fine-tuning, passa a gerar diretamente o bloco de resposta compatível com a solicitação e encerrar no fim da resposta.
