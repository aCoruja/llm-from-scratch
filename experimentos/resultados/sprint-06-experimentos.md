# Relatório Técnico — Pesos Pré-Treinados, Fine-Tuning e Avaliação

> **Sprint 06 — Capítulos 5.5, 6 e 7** (*Build a Large Language Model (From Scratch)*)
> Entregáveis 2 (pesos pré-treinados), 3 e 4 (classificação e avaliação) e 5 (instruções)

---

## 1. Objetivo e protocolo

Este relatório registra os números **medidos** na execução dos pipelines de
[`src/finetuning/`](../../src/finetuning/). Todos os valores foram produzidos por
[`experimentos/sprint-06-experimentos.py`](../sprint-06-experimentos.py) e estão,
em forma bruta, em [`sprint-06-dados.json`](sprint-06-dados.json); as curvas estão
em [`figuras/`](figuras/).

| Item | Valor |
|:--|:--|
| Modelo base | GPT-2 124M (pesos oficiais da OpenAI) carregado no `GPTModel` das Sprints 2–4 |
| Tokenizador | BPE GPT-2 (`tiktoken`), V = 50 257 |
| Dispositivo | NVIDIA GeForce RTX 2050 (4 GB) · PyTorch 2.15.0+cu132 · Python 3.11 |
| Semente | 123 |
| Otimizador | AdamW, lr = 5·10⁻⁵, weight decay = 0,1 |

Reprodução:

```bash
PYTHONPATH=. python experimentos/sprint-06-experimentos.py            # tudo
PYTHONPATH=. python experimentos/sprint-06-experimentos.py --so pesos  # só uma etapa
```

---

## 2. Entregável 2 — Pesos aleatórios × pesos pré-treinados

A **mesma** instância de arquitetura (`GPTModel` com `qkv_bias=True` e
`context_length=1024`) foi avaliada duas vezes: com a inicialização aleatória do
PyTorch e após `carregar_pesos_no_gpt`, que associa cada tensor do checkpoint
oficial ao módulo correspondente (tabela completa no
[README da sprint](../../sprints/Sprint-6/README.md#11-associação-dos-parâmetros-à-arquitetura-gptmodel)).

### 2.1 Medidas no corpus `the-verdict.txt` (5 lotes de 4 × 128 tokens)

| Critério | Pesos aleatórios | Pesos pré-treinados |
|:--|--:|--:|
| Cross-entropy | **10,99** | **3,98** |
| Perplexidade | 59 088 | 53,3 |
| Entropia do próximo token (`"Every effort moves you"`) | 10,66 nats | 3,94 nats |
| Top-1 do próximo token | `'arcity'` (p = 0,0002) | `' forward'` (p = 0,17) |

O limite de uma distribuição uniforme é ln(50 257) = 10,82. O modelo aleatório
fica **acima** desse limite: ele não só não sabe nada, como é levemente
"confiante no erro". Com os pesos pré-treinados a perplexidade cai três ordens
de grandeza: em vez de hesitar entre ~59 mil tokens, o modelo hesita entre ~53.

### 2.2 Geração (greedy, 35 tokens)

| Prompt | Pesos aleatórios | Pesos pré-treinados |
|:--|:--|:--|
| `Every effort moves you` | `arcity warrQu motivateYS Coreints kernel…` | ` forward. The first step is to understand the importance of your work. The second step is…` |
| `In an electronic circuit, a resistor is used to` | `Sword accessoryiege Maine fits Attributes…` | ` hold the current in the circuit. The resistor is connected to a capacitor…` |

**Interpretação.** A arquitetura é idêntica nos dois casos: toda a diferença está
nos números. O texto pré-treinado é gramatical e coerente com o tema, mas o
greedy já mostra o vício de repetição estudado na Sprint 5 ("The second step is
to understand the importance of your work"), e o conteúdo técnico é
superficial ("capacitor-type resistor"). O modelo sabe *escrever*, mas não foi
ensinado a *executar uma tarefa*, que é o que os Entregáveis 3 e 5 fazem.

---

## 3. Entregável 3 — Fine-tuning para classificação (spam × não spam)

### 3.1 Dados e lotes

| Etapa | Resultado |
|:--|:--|
| Base bruta (SMS Spam Collection, UCI) | 5 572 mensagens: 4 825 `ham`, 747 `spam` (13,4 % spam) |
| Balanceamento por subamostragem do `ham` | 1 494 mensagens (747 + 747) |
| Partição 70/10/20 | treino 1 045 · validação 149 · **teste 300** |
| Padding | à direita com `<|endoftext|>` (50256) até 120 tokens (maior mensagem do treino) |
| Lotes | 8 mensagens → tensores `(8, 120)` e rótulos `(8,)`; 130 lotes por época |

### 3.2 Adaptação da saída e congelamento

| Componente | Parâmetros | Estado |
|:--|--:|:--|
| Embeddings + `trf_blocks[0..10]` | 117 350 400 | congelados (`requires_grad=False`) |
| `trf_blocks[11]` | 7 087 872 | treinável |
| `final_norm` | 1 536 | treinável |
| `out_head`: `nn.Linear(768, 2)` (novo) | 1 538 | treinável |
| **Total** | **124 441 346** | **7 090 946 treináveis (5,70 %)** |

O `out_head` de 768 → 50 257 foi trocado por 768 → 2. A predição usa apenas o
último token (`logits[:, -1, :]`): pela máscara causal, só ele atende a todos os
tokens da mensagem.

### 3.3 Treinamento (5 épocas, 107 s na GPU)

![Perda e acurácia](figuras/sprint-06-classificacao.png)

| Época | Acurácia treino* | Acurácia validação |
|:--:|--:|--:|
| 1 | 90,0 % | 88,6 % |
| 2 | 82,5 % | 87,2 % |
| 3 | 87,5 % | 83,9 % |
| 4 | 92,5 % | 94,0 % |
| 5 | 92,5 % | **95,3 %** |

\* estimada em 5 lotes (40 mensagens), por isso varia em degraus de 2,5 %.

A perda de validação cai de 2,39 para 0,16 sem voltar a subir: não há sinal de
sobreajuste em 5 épocas, porque 94 % dos parâmetros não podem se mover.

---

## 4. Entregável 4 — Avaliação no conjunto de teste inédito (300 mensagens)

### 4.1 Antes × depois

| Métrica | Antes do ajuste | Depois do ajuste | Variação |
|:--|--:|--:|--:|
| Acurácia | 50,33 % | **95,67 %** | +45,3 p.p. |
| Precisão (spam) | 50,33 % | 96,62 % | +46,3 p.p. |
| Revocação (spam) | 100,00 % | 94,70 % | −5,3 p.p. |
| F1-score | 66,96 % | **95,65 %** | +28,7 p.p. |
| Perda | 2,52 | 0,13 | −2,39 |

| Matriz de confusão | VN | FP | FN | VP |
|:--|--:|--:|--:|--:|
| Antes | 0 | 149 | 0 | 151 |
| Depois | 144 | 5 | 8 | 143 |

Acurácias finais: treino 95,3 % · validação 95,3 % · teste 95,7 %. Os três
valores próximos confirmam que o modelo generaliza e não decorou o treino.

### 4.2 Análise

- **Antes do ajuste o modelo não classifica.** A cabeça `768 → 2` recém-criada
  tem pesos aleatórios e, para esta semente, empurra **toda** mensagem para
  `spam`. Por isso a revocação é 100 % e a precisão é igual à proporção de spam
  no teste (151/300): a acurácia de 50 % é exatamente o acaso numa base
  balanceada. Esse caso mostra por que a acurácia isolada não basta, e por que
  a revocação "perfeita" antes do ajuste não significa nada.
- **Depois do ajuste** os erros ficam equilibrados (5 FP, 8 FN). O modelo é um
  pouco mais conservador: deixa passar mais spam do que bloqueia mensagens
  legítimas, o que num filtro real é a direção menos danosa.
- **Erros do modelo ajustado** (amostra do teste):
  - spam não detectado: `"Filthy stories and GIRLS waiting for your"` (p_spam = 0,007), curta, sem número de telefone nem prêmio, que são os padrões mais frequentes do spam da base;
  - spam não detectado: `"Hello. We need some posh birds and chaps to user trial prods…"` (p_spam = 0,014), escrita em tom de conversa;
  - falso positivo: a corrente `"Do u konw waht is rael FRIENDSHIP…"` (p_spam = 0,85), que imita o estilo de spam em cadeia;
  - falso positivo: `"Chinatown got porridge, claypot rice…"` (p_spam = 0,50), no limite da decisão.
- **Frases escritas por nós** (fora da base):

  | Texto | Antes | Depois |
  |:--|:--|:--|
  | `URGENT! Your mobile number has won a FREE prize. Call 09061701461…` | spam (99,4 %) | spam (99,4 %) |
  | `Can you send me the notes from today's artificial intelligence lecture…` | spam (99,5 %) | **ham (93,9 %)** |
  | `Hey, just wanted to check if we are still meeting at the lab at 2pm…` | spam (99,5 %) | **ham (82,1 %)** |
  | `You are a winner you have been specially selected to receive $1000 cash…` | spam (99,5 %) | **ham (51,6 %)** ✗ |

  O último é um erro claro e instrutivo: sem número de telefone, sem "call"/"txt"
  e com valores em dólar (a base é britânica, com libras), a mensagem fica longe
  da distribuição de treino e o modelo fica indeciso (48 % × 52 %). Mil
  mensagens de um único país e época limitam o que o classificador aprende.

---

## 5. Entregável 5 — Instruction fine-tuning

### 5.1 Dados e lotes

| Item | Valor |
|:--|:--|
| Base | `instruction-data.json` (Cap. 7): 1 100 registros, 325 com `input`, 775 sem |
| Partição 85/5/10 | treino 935 · validação 55 · **teste 110** |
| Formato | template Alpaca: `### Instruction:` / `### Input:` (se houver) / `### Response:` |
| Lotes | 4 exemplos, padding **dinâmico** até o maior exemplo do lote; alvos deslocados em 1; primeiro `50256` mantido como sinal de fim; demais posições de padding = `-100` |
| Parâmetros treinados | **todos** (163 M, `out_head` separado do `tok_emb`) |
| Treino | 2 épocas, 466 passos, **137 s** na GPU |

O lote foi reduzido de 8 para 4 exemplos para caber nos 4 GB da GPU (os
estados do AdamW de 163 M parâmetros ocupam sozinhos ~2,6 GB).

### 5.2 Curva de perda

![Perda do instruction fine-tuning](figuras/sprint-06-instrucoes.png)

| Passo | 0 | 77 | 154 | 231 | 308 | 385 | 462 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Treino | 3,20 | 0,76 | 0,63 | 0,60 | 0,63 | 0,42 | 0,35 |
| Validação | 3,12 | 0,96 | 0,89 | 0,83 | 0,82 | 0,80 | 0,80 |

A maior parte do ganho vem nos primeiros 77 passos, quando o modelo aprende o
**formato** da resposta. Na segunda época a perda de treino continua caindo
(0,63 → 0,35) mas a de validação estaciona em 0,80: começa a memorização, e uma
terceira época provavelmente não ajudaria.

### 5.3 Avaliação antes × depois (110 instruções de teste)

| Métrica | Antes | Depois |
|:--|--:|--:|
| Perda no teste | 4,20 | **0,79** |
| Perplexidade no teste | 67,0 | **2,20** |
| F1 de tokens médio (resposta × referência) | 0,111 | **0,555** |
| Correspondência exata | 0,0 % | 9,1 % |
| Respostas com F1 ≥ 0,99 | 0 | 10 |
| Respostas com F1 = 0 | — | 13 |

A **Response Evaluation** usa F1 de tokens (sobreposição de palavras entre a
resposta gerada e a de referência) e correspondência exata
(`pontuar_resposta`, `avaliar_respostas`). O livro usa um LLM juiz (Llama 3);
aqui preferimos uma métrica local, determinística e sem dependências. Ela
**subestima** respostas corretas escritas com outras palavras e **superestima**
respostas no formato certo com o fato errado, por isso é lida junto com os
exemplos abaixo.

### 5.4 Exemplos (greedy, até 80 tokens)

| Instrução | Esperado | Antes | Depois |
|:--|:--|:--|:--|
| Rewrite the sentence using a simile. *The car is very fast.* | The car is as fast as lightning. | `### Output: The car is very fast. ### Error: The car is very fast…` | **The car is as fast as a horse.** |
| Rewrite the sentence. *The lecture was delivered in a clear manner.* | The lecture was delivered clearly. | repete a frase em laço | The lecture was given in a clear manner. |
| What type of cloud is typically associated with thunderstorms? | …is cumulonimbus. | `Thunderstorms are the most common type of thunderstorm…` | …is a cirrus-like cirrus. ✗ |
| Name the author of 'Pride and Prejudice'. | Jane Austen. | `### Description: The author… is a young man…` | …is Robert Frost. ✗ |
| Identify the correct spelling: 'recieve' or 'receive'. | …is 'receive'. | repete a instrução | The correct spelling is 'recieve'. ✗ |
| Convert the active sentence to passive. *The engineer tested the electronic circuit.* | The electronic circuit was tested by the engineer. | repete a entrada com `### Error:` | The circuit was very noisy. ✗ |

### 5.5 Análise

- **O que o ajuste ensinou: o comportamento de assistente.** Antes, o GPT-2
  trata o prompt como um documento a continuar: inventa seções (`### Output:`,
  `### Error:`), repete a entrada em laço e nunca para. Depois, **todas** as
  respostas começam direto no conteúdo, seguem a forma pedida ("The type of
  cloud … is …", "The correct spelling is …") e terminam no `<|endoftext|>`.
  Isso é o que a perda (4,20 → 0,79) e o F1 (0,11 → 0,56) capturam.
- **O que o ajuste não ensinou: conhecimento.** Austen virou Robert Frost,
  cumulonimbus virou cirrus, Cl virou CHCl₂, e a grafia errada foi escolhida.
  O instruction fine-tuning com 935 exemplos **não acrescenta fatos**: ele
  ensina *como* responder com o que o modelo já sabe, e o GPT-2 124M sabe pouco.
  O livro recomenda o GPT-2 355M para este capítulo justamente por isso; com
  4 GB de GPU o 124M foi o limite prático.
- **Tarefas de transformação de texto** (símile, reescrita) saem melhor que
  perguntas factuais, porque a resposta está quase toda na entrada.
- **Comparação com a classificação.** No Entregável 3 bastou treinar 5,7 % dos
  parâmetros para chegar a 95,7 % de acurácia: a tarefa tem duas saídas e o
  sinal está em palavras-chave. Seguir instruções exige gerar texto livre, por
  isso todos os parâmetros foram treinados e o resultado ainda é parcial.

---

## 6. Conclusões da Sprint 6

1. **Construir × adaptar.** Treinar do zero na Sprint 5 levou o modelo a uma
   perda de validação ~6 em um corpus de 5 mil tokens; carregar os pesos do
   GPT-2 na mesma arquitetura leva a 3,98 sem nenhum passo de treino. O
   pré-treinamento em larga escala é a parte cara; adaptar custa minutos.
2. **A arquitetura implementada é compatível com o GPT-2 real.** O carregamento
   exigiu apenas `qkv_bias=True`, `context_length=1024` e transposições, o que
   confirma que os módulos das Sprints 2–4 reproduzem fielmente o modelo.
3. **Congelar camadas funciona** para tarefas simples: 7 M de 124 M parâmetros
   bastaram para 95,7 % de acurácia, em 107 s.
4. **Instruction fine-tuning muda o comportamento, não o conhecimento.** O
   modelo passou a responder no formato e a parar, mas erra fatos que o modelo
   base não sabia.
5. **Métricas precisam de contexto.** Revocação de 100 % antes do ajuste e
   F1 de tokens alto em respostas factualmente erradas mostram que nenhum número
   isolado substitui a análise dos exemplos.
