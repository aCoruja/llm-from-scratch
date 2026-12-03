# Glossário

Glossário cumulativo do semestre. Cada entrada apresenta: termo original, equivalente em
português, definição, função no modelo de linguagem, relações com outros conceitos e um
exemplo conceitual ou computacional — conforme os campos definidos no [README](../README.md#glossário-técnico).

## Capítulo 1 — Understanding Large Language Models

Ver `docs/` e `sprints/sprint-01/` para o material da Sprint 1. Entradas em formato de
tabela para este capítulo serão migradas para cá em uma sprint futura.

## Capítulo 2 — Working with Text Data

> Fonte: Sprint 2. PDF compilado com o mesmo conteúdo em
> [`docs/sprint-02/Glossario_Capitulo2.pdf`](../docs/sprint-02/Glossario_Capitulo2.pdf).

### Tokenization (Tokenização)

| Campo | Conteúdo |
|:--|:--|
| Definição | Processo de dividir uma sequência contínua de texto em unidades menores e discretas — os tokens — que podem ser palavras, partes de palavras, sinais de pontuação ou até bytes individuais. |
| Função | Primeira etapa do pipeline: transforma uma *string* (que a rede não sabe processar) em uma sequência de unidades discretas, mapeáveis para números. |
| Relações | Precede a construção do [Vocabulary](#vocabulary-vocabulário) e a conversão para [Token ID](#token-id-identificador-do-token). No GPT, é feita por [Byte Pair Encoding (BPE)](#byte-pair-encoding-bpe), não pela versão simples baseada em regex. |
| Exemplo | `"Hello, do you like tea?"` → `["Hello", ",", "do", "you", "like", "tea", "?"]` (regex). |

### Token

| Campo | Conteúdo |
|:--|:--|
| Definição | Unidade mínima produzida pela tokenização — palavra inteira, subpalavra ou sinal de pontuação. Nunca um conceito semântico completo por si só. |
| Função | Unidade de trabalho de todo o pipeline: o texto passa a ser manipulado como sequência de tokens, cada um associado a um Token ID e depois a um vetor de embedding. |
| Relações | Um token não carrega significado por si — isso só surge quando seu Token ID é convertido em vetor pela camada de embedding. |
| Exemplo | Em `"the sunlit terraces"`, o BPE do GPT-2 produz `["the", " sun", "lit", " terr", "aces"]` — `"sunlit"` e `"terraces"` viram subpalavras. |

### Corpus

| Campo | Conteúdo |
|:--|:--|
| Definição | Conjunto de texto bruto usado como fonte de dados, para construir o vocabulário, extrair sequências de treinamento ou pré-treinar o modelo. |
| Função | Matéria-prima da Sprint: sem corpus não há tokens, vocabulário nem sequências de treinamento. |
| Relações | Alimenta a [Tokenization](#tokenization-tokenização); seu tamanho em tokens determina quantas amostras de [Input–target pair](#inputtarget-pair-par-entradaalvo-sequência-de-treinamento) podem ser extraídas para um dado contexto. |
| Exemplo | Corpus usado nesta sprint: *The Verdict* (Edith Wharton, domínio público) — 20.479 caracteres, 5.145 tokens BPE. Corpus de domínio próprio (eletrônica, em português) ainda pendente — ver nota em `data/README.md`. |

### Vocabulary (Vocabulário)

| Campo | Conteúdo |
|:--|:--|
| Definição | Conjunto de todos os tokens distintos reconhecidos por um tokenizador, organizado como dicionário token → Token ID único. |
| Função | Define o espaço discreto sobre o qual o modelo opera: todo token de entrada precisa existir no vocabulário (ou cair em token especial); todo token de saída é, na verdade, um índice desse vocabulário. |
| Relações | Construído a partir dos tokens únicos de um [Corpus](#corpus); define o tamanho da tabela de [Token embedding](#embedding-representação-vetorial-densa) e do vetor de *logits* da camada final. |
| Exemplo | No corpus *The Verdict*: 1.130 entradas (1.132 com os tokens especiais). No vocabulário BPE do GPT-2, fixo: 50.257 entradas. |

### Token ID (identificador do token)

| Campo | Conteúdo |
|:--|:--|
| Definição | Número inteiro que representa um token dentro do vocabulário — o índice da linha correspondente na tabela de vocabulário. |
| Função | Única representação numérica bruta do texto antes da camada de embedding; índice de consulta (*lookup*) na tabela de token embeddings. |
| Relações | Obtido a partir de um [Token](#token) via o [Vocabulary](#vocabulary-vocabulário); não deve ser confundido com representação semântica — IDs próximos não implicam tokens relacionados. |
| Exemplo | `"Hello"` → Token ID `15496` no vocabulário BPE do GPT-2 (`tiktoken`, `encoding="gpt2"`). |

### Special tokens (Tokens especiais)

| Campo | Conteúdo |
|:--|:--|
| Definição | Tokens artificiais adicionados ao vocabulário para tratar casos que a tokenização normal não resolve: `<\|unk\|>` (palavra fora do vocabulário) e `<\|endoftext\|>` (fronteira entre documentos concatenados). |
| Função | `<\|unk\|>` evita falha diante de palavra nunca vista; `<\|endoftext\|>` evita que o modelo aprenda associações espúrias entre o fim de um texto e o início do próximo. |
| Relações | Entradas adicionais no [Vocabulary](#vocabulary-vocabulário); o [BPE](#byte-pair-encoding-bpe), por lidar com qualquer string, normalmente dispensa `<\|unk\|>`, mas mantém `<\|endoftext\|>`. |
| Exemplo | `"Hello, do you like tea?"` contra vocabulário que não conhece `"Hello"` → `["<\|unk\|>", ",", "do", "you", "like", "tea", "?"]`. |

### Byte Pair Encoding (BPE) — Codificação por Pares de Bytes

| Campo | Conteúdo |
|:--|:--|
| Definição | Algoritmo de tokenização em nível de subpalavra que constrói seu vocabulário mesclando iterativamente os pares de caracteres/bytes mais frequentes de um corpus de treinamento. |
| Função | Tokenizador efetivamente usado pelo GPT. Por operar em subpalavras (e, no limite, bytes), representa qualquer string de entrada sem nunca precisar de `<\|unk\|>`. |
| Relações | Substitui, na prática, a [Tokenization](#tokenization-tokenização) + [Vocabulary](#vocabulary-vocabulário) caseiras; implementado via `tiktoken` (`encoding="gpt2"`), vocabulário fixo de 50.257 tokens. |
| Exemplo | `"Akwirw ier"` → `["Ak", "w", "ir", "w", " ", "ier"]`, seis subpalavras que recombinadas reconstroem a string original. |

### Sliding window (Janela deslizante)

| Campo | Conteúdo |
|:--|:--|
| Definição | Técnica de amostragem que percorre a sequência de Token IDs com uma janela de tamanho fixo (`max_length`), avançando `stride` posições a cada passo, para extrair múltiplas subsequências de treinamento. |
| Função | Transforma um corpus (sequência longa de tokens) em um conjunto de exemplos de tamanho fixo, prontos para compor lotes. |
| Relações | Produz os pares de [Input–target pair](#inputtarget-pair-par-entradaalvo-sequência-de-treinamento); `stride` controla a sobreposição entre janelas e, junto com o [Context length](#context-length-tamanho-do-contexto), determina o total de amostras. |
| Exemplo | Com `max_length=4` e `stride=4`, o corpus de teste (5.145 tokens BPE) produz 1.286 amostras; com `stride=1`, cerca de 5.141. |

### Input–target pair (Par entrada/alvo, sequência de treinamento)

| Campo | Conteúdo |
|:--|:--|
| Definição | Par de sequências de mesmo tamanho em que o alvo é a entrada deslocada em uma posição para a direita. |
| Função | Implementa, de forma automática, a tarefa de auto-supervisão do LLM ("prever o próximo token"), sem rotulação manual — o próprio texto fornece o rótulo. |
| Relações | Gerado pela [Sliding window](#sliding-window-janela-deslizante); consumido pelo [DataLoader](#dataloader-carregador-de-dados), que agrupa em [Batch](#batch-lote). |
| Exemplo | IDs `[40, 367, 2885, 1464]`: entrada = `[40, 367, 2885]`, alvo = `[367, 2885, 1464]`. Em texto: entrada = `"I HAD always"`, alvo = `" HAD always thought"`. |

### Context length (Tamanho do contexto)

| Campo | Conteúdo |
|:--|:--|
| Definição | Número máximo de tokens que uma amostra de entrada contém simultaneamente, e por extensão, quantos tokens anteriores o modelo consegue considerar ao prever o próximo. |
| Função | Determina a dimensão da sequência de entrada e da tabela de [Positional embedding](#positional-embedding-embedding-posicional). |
| Relações | Parâmetro central da [Sliding window](#sliding-window-janela-deslizante); contexto maior → menos amostras para um corpus fixo (com `stride` acompanhando o contexto). |
| Exemplo | Contexto 4 → 1.286 amostras; contexto 128 → 40 amostras, no mesmo corpus. |

### Dataset (`torch.utils.data.Dataset`)

| Campo | Conteúdo |
|:--|:--|
| Definição | Estrutura que encapsula o acesso a um conjunto de amostras — aqui, `GPTDatasetV1`, que aplica a janela deslizante sobre o corpus tokenizado e expõe cada par (entrada, alvo) por índice. |
| Função | Padroniza o armazenamento/acesso aos dados, permitindo que o `DataLoader` os agrupe em lotes de forma genérica. |
| Relações | Implementa a interface exigida pelo [DataLoader](#dataloader-carregador-de-dados) (`__len__`, `__getitem__`). |
| Exemplo | `GPTDatasetV1(text, tokenizer, max_length=8, stride=8)` produz `len(dataset) == 643` para o corpus de teste. |

### DataLoader (carregador de dados)

| Campo | Conteúdo |
|:--|:--|
| Definição | Componente do PyTorch (`torch.utils.data.DataLoader`) que envolve um `Dataset` e organiza suas amostras em lotes, podendo embaralhar a ordem a cada época. |
| Função | Interface final entre os dados preparados e o laço de treinamento: entrega, a cada iteração, um lote `(entrada, alvo)` pronto para a rede. |
| Relações | Consome um [Dataset](#dataset-torchutilsdatadataset); `batch_size` define o tamanho do [Batch](#batch-lote); `drop_last` controla o descarte do último lote incompleto. |
| Exemplo | `create_dataloader_v1(text, batch_size=8, max_length=4, stride=4)` produz lotes com `inputs.shape == (8, 4)`. |

### Batch (Lote)

| Campo | Conteúdo |
|:--|:--|
| Definição | Conjunto de `batch_size` amostras de entrada (e seus alvos) agrupadas em um único tensor, processadas em uma passagem da rede. |
| Função | Explora paralelismo de hardware e estabiliza a estimativa do gradiente no treinamento. |
| Relações | Produzido pelo [DataLoader](#dataloader-carregador-de-dados); é o primeiro eixo dos tensores de [Embedding](#embedding-representação-vetorial-densa), na forma `(batch_size, context_length, output_dim)`. |
| Exemplo | `batch_size=8`, `max_length=4` → lote de entrada `(8, 4)`; após embedding com `output_dim=256` → `(8, 4, 256)`. |

### Embedding (Representação vetorial densa)

| Campo | Conteúdo |
|:--|:--|
| Definição | Vetor de números reais, de dimensão fixa (`output_dim`), que representa um token em um espaço vetorial contínuo. Ao contrário do Token ID, seus valores são aprendidos no treinamento. |
| Função | Permite que a rede opere sobre representações contínuas e diferenciáveis, sobre as quais operações vetoriais fazem sentido geométrico. |
| Relações | Produzido a partir de um [Token ID](#token-id-identificador-do-token) por uma [Embedding layer](#embedding-layer-camada-de-embedding-nnembedding); somado ao [Positional embedding](#positional-embedding-embedding-posicional) forma o [Input embedding](#input-embedding-embedding-de-entrada-token--posição). |
| Exemplo | Com `output_dim=256`, cada Token ID vira um vetor de 256 números reais em vez do escalar original. |

### Embedding layer (Camada de embedding, `nn.Embedding`)

| Campo | Conteúdo |
|:--|:--|
| Definição | Camada que funciona como tabela de consulta de dimensão `(vocab_size, output_dim)`: dado um Token ID, retorna a linha correspondente. Valores treináveis, inicializados aleatoriamente. |
| Função | Ponte entre o mundo discreto dos Token IDs e o mundo contínuo em que a rede opera. Equivalente a multiplicar um vetor *one-hot* pela matriz de pesos, mas implementado como indexação direta. |
| Relações | Instanciada com `vocab_size` igual ao tamanho do [Vocabulary](#vocabulary-vocabulário); sua saída, somada à de uma segunda `nn.Embedding` indexada por posição, forma o [Input embedding](#input-embedding-embedding-de-entrada-token--posição). |
| Exemplo | `nn.Embedding(50257, 256)` → 50.257 × 256 = 12.865.792 parâmetros treináveis. |

### Positional embedding (Embedding posicional)

| Campo | Conteúdo |
|:--|:--|
| Definição | Vetor, de mesma dimensão do token embedding, que codifica exclusivamente a posição do token na sequência (0, 1, 2, …). Neste projeto: posicionamento absoluto e aprendido, via segunda `nn.Embedding` indexada por posição. |
| Função | Resolve a limitação da camada de embedding pura, que gera o mesmo vetor para o mesmo token não importa a posição. Sem isso, a sequência seria vista como um conjunto (*bag of tokens*), não ordenada. |
| Relações | Somado ao [Token embedding](#embedding-representação-vetorial-densa) para formar o [Input embedding](#input-embedding-embedding-de-entrada-token--posição); tabela de tamanho `(context_length, output_dim)`. |
| Exemplo | Token ID 40 na posição 0 e na posição 2 recebem, após a soma, vetores diferentes (`vetor_pos0 != vetor_pos2`), verificado em `src/embeddings/embeddings.py`. |

### Input embedding (Embedding de entrada, token + posição)

| Campo | Conteúdo |
|:--|:--|
| Definição | Soma elemento a elemento entre o token embedding de cada posição e o positional embedding correspondente. Vetor final que representa cada token ao entrar nos blocos do Transformer. |
| Função | Entrada literal da arquitetura GPT — ponto de saída desta Sprint e ponto de entrada da Sprint 3 (mecanismo de atenção). |
| Relações | Resultado de Token embedding + Positional embedding; forma `(batch_size, context_length, output_dim)`, a mesma esperada pela primeira camada de *self-attention*. |
| Exemplo | Para `batch_size=8`, `context_length=4`, `output_dim=256`: input embedding tem forma `(8, 4, 256)`. |

## Capítulos 3 a 5 — Atenção, arquitetura GPT e pré-treinamento

> As entradas das Sprints 3, 4 e 5 estão nos PDFs cumulativos
> [`Glossariomatheusevitoriacapitulo1234.pdf`](Glossariomatheusevitoriacapitulo1234.pdf) e
> [`GlossariomatheusevitoriacapituloSPRINT5.pdf`](GlossariomatheusevitoriacapituloSPRINT5.pdf).
> A versão final e completa de todo o semestre (Capítulos 1 a 7) é
> [`GLOSSARIOFINALVITORIAMATHEUS.pdf`](GLOSSARIOFINALVITORIAMATHEUS.pdf).

## Capítulos 6 e 7 — Fine-tuning e adaptação de modelos (Sprint 6)

> Fonte: Sprint 6. As mesmas entradas, com mais detalhes, estão nos Capítulos 6 e 7 de
> [`GLOSSARIOFINALVITORIAMATHEUS.pdf`](GLOSSARIOFINALVITORIAMATHEUS.pdf). Os exemplos
> citam o código em [`src/finetuning/`](../src/finetuning/) e os resultados medidos em
> [`experimentos/resultados/sprint-06-experimentos.md`](../experimentos/resultados/sprint-06-experimentos.md).

### Fine-Tuning (Ajuste fino)

| Campo | Conteúdo |
|:--|:--|
| Definição | Continuação do treinamento de um modelo já pré-treinado, com um conjunto de dados menor e rotulado, para especializá-lo em uma tarefa ou comportamento. |
| Função | Aproveita o conhecimento linguístico geral adquirido no pré-treinamento e o direciona para um objetivo específico com custo muito menor que treinar do zero. |
| Relações | Parte de [Pretrained Weights](#pretrained-weights-pesos-pré-treinados); é a etapa prática do [Transfer Learning](#transfer-learning-aprendizado-por-transferência); divide-se em [Classification Fine-Tuning](#classification-fine-tuning-ajuste-fino-para-classificação) e [Instruction Fine-Tuning](#instruction-fine-tuning-ajuste-fino-por-instruções), ambos casos de [Supervised Fine-Tuning](#supervised-fine-tuning-sft-ajuste-fino-supervisionado). |
| Exemplo | O GPT-2 124M, que só completava texto, passa a classificar SMS como spam após 5 épocas sobre ~1 000 mensagens rotuladas (`executar_pipeline_classificacao`). |

### Pretrained Weights (Pesos pré-treinados)

| Campo | Conteúdo |
|:--|:--|
| Definição | Valores dos parâmetros de um modelo obtidos em um pré-treinamento prévio, em geral sobre um corpus muito grande, e distribuídos para reutilização. |
| Função | Substituem a inicialização aleatória: o modelo já começa sabendo gramática, vocabulário e fatos gerais, reduzindo a perda inicial de ~10,9 para ~3–4. |
| Relações | Precisam ser associados tensor a tensor à arquitetura implementada (`carregar_pesos_no_gpt`); ponto de partida do [Fine-Tuning](#fine-tuning-ajuste-fino) e do [Transfer Learning](#transfer-learning-aprendizado-por-transferência). |
| Exemplo | `params["blocks"][b]["attn"]["c_attn"]["w"]` `(768, 2304)` é dividido em três e transposto para `W_query`, `W_key` e `W_value` do `MultiHeadAttention` da Sprint 3. |

### Transfer Learning (Aprendizado por transferência)

| Campo | Conteúdo |
|:--|:--|
| Definição | Estratégia de reutilizar o conhecimento aprendido em uma tarefa-fonte (prever o próximo token em texto geral) para resolver outra tarefa-alvo (classificar, seguir instruções). |
| Função | Viabiliza bons resultados com poucos dados rotulados e pouco poder computacional. |
| Relações | Materializado pelo [Fine-Tuning](#fine-tuning-ajuste-fino) sobre [Pretrained Weights](#pretrained-weights-pesos-pré-treinados), frequentemente com [Frozen Layers](#frozen-layers-camadas-congeladas). |
| Exemplo | As representações internas que o GPT-2 aprendeu sobre a web servem para separar spam de mensagens comuns treinando apenas ~5,7 % dos parâmetros. |

### Classification Fine-Tuning (Ajuste fino para classificação)

| Campo | Conteúdo |
|:--|:--|
| Definição | Fine-tuning em que a saída do modelo deixa de ser uma distribuição sobre o vocabulário e passa a ser uma distribuição sobre um conjunto fixo de classes. |
| Função | Transforma um modelo gerativo em um classificador de textos (rótulo discreto por entrada). |
| Relações | Exige um [Classification Head](#classification-head-cabeçote-de-classificação); costuma usar [Frozen Layers](#frozen-layers-camadas-congeladas); medido por [Classification Accuracy](#classification-accuracy-acurácia-de-classificação) no [Evaluation Dataset](#evaluation-dataset-conjunto-de-avaliação). |
| Exemplo | `preparar_modelo_classificacao(model, num_classes=2)` + `treinar_classificador(...)` sobre a base SMS Spam Collection balanceada. |

### Instruction Fine-Tuning (Ajuste fino por instruções)

| Campo | Conteúdo |
|:--|:--|
| Definição | Fine-tuning gerativo em que o modelo aprende a produzir a resposta esperada para uma instrução em linguagem natural, mantendo o objetivo de prever o próximo token. |
| Função | Aproxima o comportamento do modelo ao de um assistente conversacional: em vez de continuar o texto, ele responde ao pedido e para. |
| Relações | Usa um [Instruction Dataset](#instruction-dataset-conjunto-de-instruções) formatado em template (Alpaca); mantém o `out_head` do vocabulário (diferente do [Classification Head](#classification-head-cabeçote-de-classificação)); avaliado por [Response Evaluation](#response-evaluation-avaliação-de-respostas). |
| Exemplo | `executar_pipeline_instrucoes()` treina o GPT-2 124M por 2 épocas sobre 935 pares instrução/resposta. |

### Classification Head (Cabeçote de classificação)

| Campo | Conteúdo |
|:--|:--|
| Definição | Camada linear final que projeta o vetor oculto (`emb_dim`) no número de classes da tarefa, substituindo a camada de saída do vocabulário. |
| Função | Produz os *logits* das classes; o `argmax` deles é a classe predita. |
| Relações | Substitui o `out_head` (768 → 50 257) do GPT; recebe apenas o vetor do **último token** (`[:, -1, :]`), único que enxerga toda a sequência por causa da máscara causal; sempre faz parte dos [Trainable Parameters](#trainable-parameters-parâmetros-treináveis). |
| Exemplo | `model.out_head = nn.Linear(768, 2)` — 1 538 parâmetros, inicializados aleatoriamente. |

### Frozen Layers (Camadas congeladas)

| Campo | Conteúdo |
|:--|:--|
| Definição | Camadas cujos parâmetros têm `requires_grad = False`: participam do *forward*, mas não recebem gradiente nem são atualizadas pelo otimizador. |
| Função | Preservam o conhecimento pré-treinado, reduzem memória e tempo de treino e diminuem o risco de sobreajuste com poucos dados. |
| Relações | Complementares aos [Trainable Parameters](#trainable-parameters-parâmetros-treináveis); a escolha de quais camadas congelar é decisão central do [Classification Fine-Tuning](#classification-fine-tuning-ajuste-fino-para-classificação). |
| Exemplo | Embeddings e `trf_blocks[0..10]` congelados; só `trf_blocks[11]`, `final_norm` e o novo `out_head` treinam. |

### Trainable Parameters (Parâmetros treináveis)

| Campo | Conteúdo |
|:--|:--|
| Definição | Subconjunto dos parâmetros do modelo com `requires_grad = True`, os únicos ajustados durante o treinamento. |
| Função | Determina a capacidade de adaptação e o custo do fine-tuning; só eles são passados ao otimizador. |
| Relações | Somados às [Frozen Layers](#frozen-layers-camadas-congeladas) totalizam o modelo; no [Instruction Fine-Tuning](#instruction-fine-tuning-ajuste-fino-por-instruções) deste projeto todos os parâmetros são treináveis. |
| Exemplo | `sum(p.numel() for p in model.parameters() if p.requires_grad)` → 7 090 946 de 124 441 346 (5,70 %). |

### Supervised Fine-Tuning — SFT (Ajuste fino supervisionado)

| Campo | Conteúdo |
|:--|:--|
| Definição | Fine-tuning com pares entrada → saída rotulados por pessoas (ou curadoria), minimizando a perda entre a saída do modelo e o rótulo. |
| Função | Ensina explicitamente o comportamento desejado, ao contrário do pré-treinamento, que é auto-supervisionado em texto bruto. |
| Relações | Engloba o [Classification Fine-Tuning](#classification-fine-tuning-ajuste-fino-para-classificação) (rótulo = classe) e o [Instruction Fine-Tuning](#instruction-fine-tuning-ajuste-fino-por-instruções) (rótulo = resposta). |
| Exemplo | `(mensagem, 1)` para spam; `(instrução, resposta esperada)` para instruções. |

### Instruction Dataset (Conjunto de instruções)

| Campo | Conteúdo |
|:--|:--|
| Definição | Coleção de exemplos com três campos: `instruction` (o pedido), `input` (contexto opcional) e `output` (resposta esperada). |
| Função | Fornece os pares supervisionados do [Instruction Fine-Tuning](#instruction-fine-tuning-ajuste-fino-por-instruções). |
| Relações | Cada registro é formatado no template Alpaca (`### Instruction:`, `### Input:`, `### Response:`) por `formatar_instrucao`; dividido em treino/validação/teste (85/5/10 %). |
| Exemplo | `{"instruction": "Convert the active sentence to passive.", "input": "The engineer tested the circuit.", "output": "The circuit was tested by the engineer."}` |

### Training Batch (Lote de treinamento)

| Campo | Conteúdo |
|:--|:--|
| Definição | Grupo de exemplos processados juntos em um passo de otimização; no fine-tuning, os exemplos têm tamanhos diferentes e precisam ser padronizados. |
| Função | Permite paralelismo e estimativas de gradiente mais estáveis. |
| Relações | Montado pelo `DataLoader` com uma *collate function*: padding com `<|endoftext|>` (50256) e, nas instruções, alvos deslocados em 1 e tokens de padding extras trocados por `-100` (ignorados pela perda). Ver [Batch](#batch-lote). |
| Exemplo | `colar_lote_instrucoes` padroniza o lote ao maior exemplo **daquele lote** (padding dinâmico), em vez de ao maior de todo o dataset. |

### Classification Accuracy (Acurácia de classificação)

| Campo | Conteúdo |
|:--|:--|
| Definição | Fração de exemplos cuja classe predita (`argmax` dos logits) coincide com o rótulo real: `(VP + VN) / total`. |
| Função | Métrica principal e mais direta do desempenho do classificador. |
| Relações | Calculada no [Evaluation Dataset](#evaluation-dataset-conjunto-de-avaliação); em bases desbalanceadas pode enganar, por isso é complementada por precisão, revocação e F1-score (`calcular_metricas_classificacao`). |
| Exemplo | Base balanceada 50/50: um modelo que chuta sempre a mesma classe obtém ~50 % de acurácia. |

### Evaluation Dataset (Conjunto de avaliação)

| Campo | Conteúdo |
|:--|:--|
| Definição | Dados separados que **não** participam do treinamento, usados apenas para medir o desempenho final do modelo. |
| Função | Estima como o modelo se comporta em textos inéditos e revela sobreajuste. |
| Relações | Distinto do conjunto de validação (usado durante o treino para acompanhar a perda); base da [Classification Accuracy](#classification-accuracy-acurácia-de-classificação) e da [Response Evaluation](#response-evaluation-avaliação-de-respostas). |
| Exemplo | 20 % das mensagens de spam (`data/spam_test.csv`) e 10 % das instruções ficam reservadas para teste. |

### Response Evaluation (Avaliação de respostas)

| Campo | Conteúdo |
|:--|:--|
| Definição | Avaliação da qualidade das respostas geradas pelo modelo ajustado com instruções, comparando-as com a resposta de referência. |
| Função | Mede se o modelo realmente segue as instruções, algo que a perda sozinha não captura. |
| Relações | Pode ser manual, por métricas automáticas de sobreposição ou por um LLM juiz (o livro usa Llama 3 via Ollama). Este projeto usa F1 de tokens e correspondência exata (`pontuar_resposta`, `avaliar_respostas`). |
| Exemplo | Esperado `"The circuit was tested by the engineer."`; antes do ajuste o modelo repete a instrução (F1 baixo); depois responde a frase na voz passiva (F1 alto). |
