# Sprint 06 — Pesos Pré-Treinados, Fine-Tuning de Classificação e Instruções

**Referência:** Seção 5.5, Capítulo 6 (*Fine-Tuning for Classification*) e Capítulo 7 (*Fine-Tuning to Follow Instructions*) — *Build a Large Language Model (From Scratch)*, Sebastian Raschka.

> **Resultados medidos.** Os números desta página vêm da execução de
> [`experimentos/sprint-06-experimentos.py`](../../experimentos/sprint-06-experimentos.py)
> (GPU RTX 2050, semente 123). O relatório completo, com análise, está em
> [`experimentos/resultados/sprint-06-experimentos.md`](../../experimentos/resultados/sprint-06-experimentos.md)
> e os dados brutos em [`sprint-06-dados.json`](../../experimentos/resultados/sprint-06-dados.json).

## Mapa dos entregáveis

| Entregável | Descrição | Arquivos |
|:--|:--|:--|
| **1 — Glossário** | 14 termos de fine-tuning e adaptação | [`glossario/glossario.md`](../../glossario/glossario.md#capítulos-6-e-7--fine-tuning-e-adaptação-de-modelos-sprint-6), [`GLOSSARIOFINALVITORIAMATHEUS.pdf`](../../glossario/GLOSSARIOFINALVITORIAMATHEUS.pdf) |
| **2 — Pesos pré-treinados** | Carregar GPT-2 no `GPTModel`; aleatório × pré-treinado | [`src/finetuning/pretrained_weights.py`](../../src/finetuning/pretrained_weights.py) |
| **3 — Classificação** | Spam × não spam com camadas congeladas | [`src/finetuning/classification.py`](../../src/finetuning/classification.py) |
| **4 — Avaliação** | Acurácia, precisão, revocação, F1 no teste inédito | [`src/finetuning/classification.py`](../../src/finetuning/classification.py) (`avaliar_classificador`) |
| **5 — Instruções** | Instruction fine-tuning e avaliação de respostas | [`src/finetuning/instruction.py`](../../src/finetuning/instruction.py) |
| Testes | 11 testes offline dos três módulos | [`tests/test_finetuning.py`](../../tests/test_finetuning.py) |

### Como reproduzir

```bash
PYTHONPATH=. python experimentos/sprint-06-experimentos.py                    # tudo (~10 min em GPU)
PYTHONPATH=. python experimentos/sprint-06-experimentos.py --so classificacao  # uma etapa
pytest tests/test_finetuning.py
```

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
| **Cross-Entropy Loss** (`the-verdict.txt`) | 10,99 (acima de $\ln(50257) = 10{,}82$) | **3,98** |
| **Perplexidade** | 59 088 (distribuição quase uniforme) | **53,3** |
| **Entropia do próximo token** | 10,66 nats | 3,94 nats |
| **Top-1 após `"Every effort moves you"`** | `'arcity'` (p = 0,0002) | `' forward'` (p = 0,17) |
| **Texto gerado (greedy)** | `arcity warrQu motivateYS Coreints kernel…` | ` forward. The first step is to understand the importance of your work.` |

A arquitetura é a mesma nos dois casos; só os números mudam. O modelo
pré-treinado escreve bem, mas ainda repete frases no greedy e não executa
tarefas — é o ponto de partida para os Entregáveis 3 e 5.

---

## 2. Entregável 3 — Fine-Tuning para Classificação (`src/finetuning/classification.py`)

- **Pré-processamento e lotes (`criar_dataset_balanceado`, `DatasetSpam`)**: subamostragem da classe `ham` para igualar os 747 exemplos `spam` (1.494 mensagens 50%/50%), divisão em 70% treino / 10% validação / 20% teste inédito, e padding à direita com `<|endoftext|>` (`50256`).
- **Extração do último token (`[:, -1, :]`)**: graças à máscara causal triangular inferior da Sprint 3, o último token da sequência é o único que acumula atenção sobre todos os tokens anteriores da mensagem.
- **Congelamento (`preparar_modelo_classificacao`)**: congela embeddings e `trf_blocks[0..10]` (`requires_grad = False`), substitui `out_head` por `nn.Linear(768, 2)` e mantém treináveis apenas `trf_blocks[-1]`, `final_norm` e `out_head` (**7.090.946 parâmetros = 5,70%** do total), evitando sobreajuste e reduzindo drasticamente o custo em CPU.
- **Inferência (`classificar_texto`)**: recebe qualquer frase, aplica tokenização/padding e retorna o rótulo (`spam` ou `ham (não spam)`) e a confiança via `softmax`.

---

## 3. Entregável 4 — Avaliação do Modelo de Classificação (`avaliar_classificador`)

Avaliado sobre as **300 mensagens inéditas do conjunto de teste** com `calcular_metricas_classificacao` (Matriz de Confusão `VP`, `VN`, `FP`, `FN`, Acurácia, Precisão, Revocação e F1-Score):

| Métrica (teste, 300 msgs) | Antes do ajuste | Depois do ajuste |
|:--|--:|--:|
| Acurácia | 50,33 % | **95,67 %** |
| Precisão (spam) | 50,33 % | 96,62 % |
| Revocação (spam) | 100,00 % | 94,70 % |
| F1-score | 66,96 % | **95,65 %** |
| Matriz (VN / FP / FN / VP) | 0 / 149 / 0 / 151 | 144 / 5 / 8 / 143 |

- **Antes do ajuste**: a cabeça `768 → 2` aleatória classifica **tudo** como spam. A revocação de 100 % é ilusória; a acurácia de 50 % é o acaso numa base balanceada.
- **Depois do ajuste** (5 épocas, 107 s): treino 95,3 %, validação 95,3 %, teste 95,7 % — valores próximos, sem sobreajuste. Os erros restantes são spams curtos ou em tom de conversa e mensagens legítimas que imitam correntes.
- **Limitação observada**: `"You are a winner … receive $1000 cash"` foi classificada como `ham` (51,6 %). Sem telefone e com dólares (a base é britânica), a frase foge da distribuição de treino.

---

## 4. Entregável 5 — Fine-Tuning para Seguir Instruções (`src/finetuning/instruction.py`)

- **Estrutura e formatação (`formatar_instrucao`, `DatasetInstrucoes`)**: organiza os 1.100 registros (`instruction`, `input`, `output`) no template Alpaca (85% treino, 5% validação, 10% teste).
- **Lotes e máscara de perda (`colar_lote_instrucoes`)**: aplica padding dinâmico por lote com `50256`, desloca `inputs = padded[:-1]` e `targets = padded[1:]`, **preserva o primeiro `50256`** em `targets` (ensinando o modelo a encerrar a resposta em `eos_id=50256`) e mascara todos os tokens de padding extras com `ignore_index = -100` (ignorados nativamente por `calc_loss_batch` da Sprint 5).
- **Treino**: todos os 163 M parâmetros, 2 épocas, lote de 4 (limite dos 4 GB da GPU), 137 s.
- **Avaliação de respostas (`pontuar_resposta`, `avaliar_respostas`)**: F1 de tokens e correspondência exata contra a resposta de referência nas 110 instruções de teste (o livro usa um LLM juiz; aqui a métrica é local e determinística).

| Métrica (110 instruções de teste) | Antes | Depois |
|:--|--:|--:|
| Perda / perplexidade | 4,20 / 67,0 | **0,79 / 2,20** |
| F1 de tokens médio | 0,111 | **0,555** |
| Correspondência exata | 0,0 % | 9,1 % |

| Instrução | Antes | Depois |
|:--|:--|:--|
| *Rewrite the sentence using a simile.* — "The car is very fast." | `### Output: The car is very fast. ### Error: The car is very fast…` | "The car is as fast as a horse." |
| *Name the author of 'Pride and Prejudice'.* | `### Description: The author … is a young man…` | "The author of 'Pride and Prejudice' is Robert Frost." ✗ |

- **Antes**: o modelo trata o prompt como texto a continuar — inventa seções, repete a entrada e não para.
- **Depois**: responde direto, no formato pedido, e para no `<|endoftext|>`. Mas erra fatos que o GPT-2 124M não sabe: o ajuste ensina *como* responder, não *o que* responder. A validação estabiliza em 0,80 na 2.ª época enquanto o treino segue caindo — início de memorização.

---

## 5. Conclusões

1. Carregar pesos na mesma arquitetura leva a perda de 10,99 para 3,98 sem nenhum passo de treino; o pré-treinamento é a parte cara, a adaptação custa minutos.
2. A compatibilidade com o GPT-2 oficial exigiu só `qkv_bias=True`, `context_length=1024` e transposições: os módulos das Sprints 2–4 reproduzem o modelo real.
3. Congelar 94 % dos parâmetros bastou para 95,7 % de acurácia na classificação.
4. Instruction fine-tuning muda o comportamento, não o conhecimento; um modelo maior (355M) seria o próximo passo.
5. Correções feitas nesta entrega: números estimados substituídos por medidos; teste instável de atenção (`test_comparacao_com_e_sem_escala`) tornado determinístico; avaliação automática de respostas adicionada; artefatos baixados (pesos, bases) excluídos do git.
