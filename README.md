<div align="center">

# Projeto LLM

### Construção de um *Large Language Model* From Scratch

**Universidade do Oeste de Santa Catarina — Campus de Joaçaba**
Área das Ciências Exatas e Tecnológicas

![Status](https://img.shields.io/badge/status-conclu%C3%ADdo-brightgreen)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Entrega](https://img.shields.io/badge/entrega%20final-03%2F12%2F2026-orange)

</div>

---

<div align="center">

| | |
|:--|:--|
| **Curso** | Engenharia de Computação |
| **Componente Curricular** | Inteligência Artificial e Sistemas Inteligentes |
| **Professor** | Kleyton Hoffmann |
| **Período Letivo** | 2026/2 |
| **Acadêmicos** | Vitoria Aparecida Vendausen<br>Matheus Dapper Alves Leite |

</div>

---

## Sumário

| | |
|:--|:--|
| [Sobre o projeto](#sobre-o-projeto) | [Cronograma e progresso](#cronograma-e-progresso) |
| [Objetivo](#objetivo) | [Glossário técnico](#glossário-técnico) |
| [Corpus e recorte](#corpus-e-recorte) | [Experimentos](#experimentos) |
| [Além do livro](#além-do-livro) | [Resultados finais](#resultados-finais) |
| [Escopo e delimitações](#escopo-e-delimitações) | [Reprodutibilidade](#reprodutibilidade) |
| [Pipeline](#pipeline) | [Uso de IA generativa](#uso-de-ia-generativa) |
| [Estrutura do repositório](#estrutura-do-repositório) | [Referência principal](#referência-principal) |
| [Metodologia por sprint](#metodologia-por-sprint) | |

---

## Sobre o projeto

Este repositório documenta a construção incremental de um modelo de linguagem baseado na arquitetura *Transformer*, implementado a partir de seus componentes fundamentais.

O princípio orientador é a **implementação progressiva**: cada componente é construído, testado e compreendido individualmente antes de ser integrado ao conjunto. Até a Sprint 5 o modelo é treinado do zero; na Sprint 6, os pesos oficiais do GPT-2 são carregados **na arquitetura implementada aqui** para estudar *fine-tuning*. Nenhuma biblioteca de modelos prontos (Hugging Face `transformers`) nem serviço de inferência via API é usado — o objetivo é compreender os mecanismos internos, e não consumir uma abstração pronta.

> **Estado: projeto concluído (03/12/2026).** As seis sprints foram entregues; 62 testes unitários passam (`pytest tests/`).

O desenvolvimento acompanha, capítulo a capítulo, a obra de referência de Sebastian Raschka, em Python com PyTorch.

## Objetivo

> **Geral.** Compreender os fundamentos computacionais dos modelos de linguagem por meio da implementação incremental dos principais componentes de uma arquitetura baseada em *Transformer*.

**Específicos:**

- Implementar mecanismos de tokenização e preparação de dados textuais
- Compreender e implementar representações vetoriais e *embeddings*
- Implementar mecanismos de atenção e *self-attention*
- Construir os componentes de uma arquitetura GPT
- Treinar o modelo, analisando funções de perda e comportamento do treinamento
- Realizar geração de texto com o modelo desenvolvido
- Aplicar estratégias de *fine-tuning*
- Analisar criticamente resultados, limitações e comportamento do modelo

## Corpus e recorte

A arquitetura é definida pela obra de referência; o **corpus é escolha deste projeto**, e é ele que lhe confere identidade.

| Etapa | Conjunto de dados | Volume |
|:--|:--|:--|
| Tokenização, atenção, pré-treinamento (Sprints 2–5) | `data/the-verdict.txt` (*The Verdict*, Edith Wharton, domínio público) | 20 479 caracteres · 5 145 tokens BPE |
| Pesos pré-treinados (Sprint 6) | Checkpoint oficial GPT-2 124M (OpenAI) | 124 M parâmetros, treinados no WebText |
| Fine-tuning de classificação (Sprint 6) | SMS Spam Collection (UCI) | 5 572 mensagens → 1 494 balanceadas |
| Instruction fine-tuning (Sprint 6) | `instruction-data.json` (Cap. 7 da obra) | 1 100 pares instrução/resposta |

**Sobre o domínio de eletrônica.** O plano inicial previa um corpus próprio de texto técnico de eletrônica em português. Ele não foi consolidado a tempo; para manter os resultados comparáveis com a obra de referência, os experimentos usaram os conjuntos acima. O domínio aparece nos testes qualitativos (prompts sobre circuitos e resistores na Sprint 6) e fica registrado como trabalho futuro: um conjunto de instruções de eletrônica em português aproveitaria diretamente o pipeline de `src/finetuning/instruction.py`.

As bases da Sprint 6 e os pesos do GPT-2 (~500 MB) são baixados automaticamente para `data/` na primeira execução e não são versionados.

## Além do livro

A obra de referência fornece a arquitetura e o roteiro de implementação. Este repositório acrescenta:

| Contribuição | Onde se registra |
|:--|:--|
| **Corpus próprio** e análise de seu impacto sobre o modelo | `data/` e `sprints/*/analise.md` |
| **Experimentos comparativos** não previstos na obra | `experimentos/` |
| **Glossário técnico cumulativo**, com relações entre conceitos | `glossario/` |
| **Testes unitários** por componente | `tests/` |
| **Análise crítica** de resultados, limitações e falhas observadas | `sprints/*/analise.md` |
| **Domínio de aplicação** para o *fine-tuning* | `src/finetuning/` |

A reprodução integral de código disponível na obra ou em repositórios públicos não constitui, por si, desenvolvimento da atividade. O trabalho está no que se decide, se mede e se interpreta.

## Escopo e delimitações

**Implementação integralmente em software.** Todo o projeto é desenvolvido em Python com PyTorch, conforme a linguagem adotada pela obra de referência. **Não há aceleração em hardware dedicado neste escopo** — a implementação de componentes em FPGA foi avaliada e deixada fora do ciclo inicial.

A razão é de prioridade, não de viabilidade. O projeto é incremental e semanal: cada sprint depende da anterior, e a compreensão arquitetural tem precedência sobre otimização de desempenho. Recursos investidos em descrição de hardware seriam subtraídos das semanas dedicadas aos mecanismos de atenção, núcleo conceitual da arquitetura.

**Reavaliação prevista.** Concluídas as Sprints 1 a 5 dentro do cronograma, a implementação de um bloco isolado em Verilog poderá ser incorporada como **experimento comparativo de custo computacional**, contrastando latência e vazão contra a execução em CPU — extensão opcional sobre componente já funcional, não requisito.

**Escala do modelo.** Dimensões compatíveis com os recursos computacionais disponíveis. O objetivo não é competir com modelos comerciais de larga escala, mas compreender experimentalmente os fundamentos de sua construção.

**Sem APIs e sem bibliotecas de modelos prontos.** O recurso a pesos pré-treinados restringe-se ao que a obra de referência prevê no contexto de *fine-tuning* (Sprint 6): os tensores do GPT-2 são lidos e copiados um a um para os módulos implementados nas Sprints 2 a 4.

**Avaliação de respostas.** O livro usa um LLM juiz (Llama 3 via Ollama) para pontuar as respostas do Capítulo 7. Este projeto usa métricas automáticas locais (F1 de tokens e correspondência exata), sem dependência de outro modelo.

## Pipeline

```
   Texto
     │
     ├─▶ Tokenização ──────────────▶ Token IDs
     │                                   │
     │                                   ▼
     │                              Embeddings
     │                                   │
     │                                   ▼
     │                        Positional Embeddings
     │                                   │
     │                                   ▼
     │                        Multi-Head Attention
     │                                   │
     │                                   ▼
     │                          Transformer Blocks
     │                                   │
     │                                   ▼
     │                                  GPT
     │                                   │
     │                    ┌──────────────┴──────────────┐
     │                    ▼                             ▼
     └───────────▶  Treinamento              Geração de Texto
                          │
                          ▼
              Pesos pré-treinados (GPT-2)
                          │
              ┌───────────┴────────────┐
              ▼                        ▼
   Fine-tuning de classificação   Instruction fine-tuning
        (spam × não spam)          (seguir instruções)
```

Cada etapa corresponde a um módulo independente do repositório, com testes próprios e registro de experimentos.

## Estrutura do repositório

```
projeto-llm/
├── src/
│   ├── tokenizer/          # Cap. 2 — tokenização, vocabulário, Token IDs
│   ├── embeddings/         # Cap. 2 — embeddings e positional embeddings
│   ├── attention/          # Cap. 3 — self-attention, causal, multi-head
│   ├── transformer/        # Cap. 4 — layer norm, feed-forward, residuais
│   ├── gpt/                # Cap. 4 — modelo GPT integrado
│   ├── training/           # Cap. 5 — laço de treinamento, perda, otimizadores
│   ├── generation/         # Cap. 5 — estratégias de geração de texto
│   ├── finetuning/         # Cap. 5.5, 6 e 7 — pesos GPT-2, classificação, instruções
│   └── pipeline.py         # integração dos componentes das Sprints 2–4
├── sprints/
│   ├── sprint-01/
│   │   ├── notas.md        # Notas de leitura orientada
│   │   ├── analise.md      # Análise dos resultados da sprint
│   │   └── README.md       # Como reproduzir os experimentos
│   └── ...
├── glossario/
│   ├── glossario.md        # Glossário cumulativo (markdown)
│   └── GLOSSARIOFINALVITORIAMATHEUS.pdf   # versão final completa (Caps. 1–7)
├── experimentos/
│   ├── notebooks/
│   ├── sprint-05-experimentos.py
│   ├── sprint-06-experimentos.py
│   └── resultados/         # Métricas, curvas de perda, comparativos
├── data/                   # Corpus de treinamento
├── tests/                  # Testes unitários por componente
├── docs/                   # Relatório técnico e diagramas
└── requirements.txt
```

Cada diretório em `src/` mantém documentação própria explicando o componente, suas escolhas de implementação e os experimentos realizados sobre ele.

## Metodologia por sprint

<div align="center">

**Leitura → Glossário → Quiz → Implementação → Experimentação → Análise**

</div>

| Etapa | Registro no repositório |
|:--|:--|
| **Leitura orientada** | Notas em `sprints/sprint-NN/notas.md` |
| **Glossário técnico** | Entradas acrescidas a `glossario/glossario.md` |
| **Quiz** | Avaliação individual, sem artefato no repositório |
| **Implementação** | Código em `src/`, com testes em `tests/` |
| **Experimentação** | *Notebooks* e resultados em `experimentos/` |
| **Análise** | Discussão em `sprints/sprint-NN/analise.md` |

Os componentes implementados em sprints anteriores são reutilizados e integrados nas seguintes, de modo que o repositório reflita a evolução acumulada do modelo.

## Cronograma e progresso

| Data | Sprint | Cap. | Foco | Estado |
|:--|:--|:--|:--|:--:|
| 30/07 | 0 | — | Ambiente, Git, PyTorch, estrutura do repositório | ✅ |
| 06/08 | 1 | 1 | Introdução aos LLMs, glossário, mapa conceitual GPT | ✅ |
| 13/08 | 1 | 1 | Discussão técnica e **entrega da Sprint 1** | ✅ |
| 20/08 | 2 | 2 | Tokenização, vocabulário, Token IDs | ✅ |
| 27/08 | 2 | 2 | Embeddings, positional embeddings, DataLoader e **entrega da Sprint 2** | ✅ |
| 03/09 | 3 | 3 | Mecanismos de atenção, *self-attention* | ✅ |
| 10/09 | 3 | 3 | *Scaled dot-product* e *causal attention* | ✅ |
| 17/09 | 3 | 3 | *Multi-head attention* e comparativos | ✅ |
| 24/09 | 3 | 3 | Integração da atenção e **entrega da Sprint 3** | ✅ |
| 15/10 | 4 | 4 | *Transformer block*, *layer norm*, *feed-forward* | ✅ |
| 22/10 | 4 | 4 | Conexões residuais e construção do GPT | ✅ |
| 29/10 | 4 | 4 | Inferência, geração e **entrega da Sprint 4** | ✅ |
| 05/11 | 5 | 5 | Treinamento, função de perda, otimizadores | ✅ |
| 12/11 | 5 | 5 | Avaliação do treinamento e hiperparâmetros e **entrega da Sprint 5** | ✅ |
| 19/11 | 6 | 6 e 7 | *Fine-tuning* e integração final | ✅ |
| **03/12** | — | — | **Entrega final**: repositório, glossário, relatório | ✅ |

## Glossário técnico

O glossário é **cumulativo** e mantido em `glossario/glossario.md`. Cada entrada apresenta:

| Campo | Conteúdo |
|:--|:--|
| Termo original | Denominação em inglês |
| Equivalente | Tradução ou termo técnico em português |
| Definição | Descrição concisa do conceito |
| Função | Papel desempenhado no modelo de linguagem |
| Relações | Conexões com outros conceitos da arquitetura |
| Exemplo | Ilustração conceitual, matemática ou computacional |

O propósito não é traduzir terminologia, mas registrar o **papel funcional** de cada conceito dentro da arquitetura.

## Experimentos

Cada componente implementado é acompanhado de experimentação sobre parâmetros, configurações ou dados, observando o impacto sobre comportamento, desempenho ou custo computacional.

Os resultados são registrados em `experimentos/resultados/` e **discutidos** — gráficos e valores numéricos sem interpretação não constituem análise.

| Componente | Variável investigada | Sprint |
|:--|:--|:--:|
| Tokenizador | Tamanho de vocabulário e taxa de compressão | 2 |
| Tokenizador | Segmentação por caractere *versus* BPE no corpus adotado | 2 |
| Embeddings | Dimensionalidade e efeito sobre a perda | 2 |
| Atenção | Número de cabeças e custo computacional | 3 |
| Transformer | Profundidade e estabilidade do treinamento | 4 |
| Treinamento | Taxa de aprendizado, tamanho de lote, agendamento | 5 |
| Geração | Temperatura, *top-k* e diversidade do texto gerado | 5 |
| Pesos | Aleatórios × pré-treinados: perda, perplexidade, entropia, geração | 6 |
| Classificação | Congelamento de camadas; métricas antes × depois do ajuste | 6 |
| Instruções | Perda e qualidade das respostas antes × depois do ajuste | 6 |

## Resultados finais

O semestre percorreu os sete capítulos da obra: do tokenizador ao GPT completo, do treino do zero ao *fine-tuning* de um modelo pré-treinado. Os números abaixo foram medidos na Sprint 6; detalhes em [`experimentos/resultados/sprint-06-experimentos.md`](experimentos/resultados/sprint-06-experimentos.md) e [`sprints/Sprint-6/README.md`](sprints/Sprint-6/README.md).

| Etapa | Antes | Depois |
|:--|--:|--:|
| **Pesos pré-treinados** — perda em `the-verdict.txt` | 10,99 (aleatório) | **3,98** (GPT-2 124M) |
| **Classificação de spam** — acurácia no teste (300 msgs) | 50,3 % | **95,7 %** (F1 95,7 %) |
| **Seguir instruções** — perda no teste (110 instruções) | 4,20 | **0,79** |
| **Seguir instruções** — F1 de tokens das respostas | 0,11 | **0,56** |

**O que se aprendeu.** Construir e pré-treinar um modelo é a parte cara: em 5 mil tokens o GPT treinado do zero apenas memoriza (Sprint 5). Carregar pesos pré-treinados na mesma arquitetura dá, sem treino algum, um modelo fluente. Adaptá-lo custa minutos: treinando só 5,7 % dos parâmetros ele vira um classificador de spam com 95,7 % de acurácia; treinando todos por 2 épocas ele passa a responder instruções no formato de um assistente — embora, no tamanho de 124M, ainda erre fatos que nunca soube.

**Limitações.** Corpus próprio de eletrônica não consolidado; GPT-2 124M (o maior que coube em 4 GB de GPU); avaliação de respostas por sobreposição de palavras, sem LLM juiz; uma única semente por experimento.

## Reprodutibilidade

```bash
git clone https://github.com/aCoruja/llm-from-scratch.git
cd llm-from-scratch

python3.11 -m venv .venv            # testado com Python 3.11
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pytest tests/                       # verifica os componentes implementados (62 testes)

# Sprint 6: baixa GPT-2 e as bases, roda os três pipelines e grava os resultados
PYTHONPATH=. python experimentos/sprint-06-experimentos.py
```

Na Sprint 6 o uso de GPU é recomendado (o instruction fine-tuning treina os 163 M parâmetros); em CPU todo o processo funciona, porém mais devagar. O `tensorflow` é opcional: sem ele, os pesos do GPT-2 são lidos do `pytorch_model.bin` oficial.

Cada sprint possui instruções próprias em `sprints/sprint-NN/README.md`, permitindo reproduzir isoladamente os experimentos correspondentes.

## Uso de IA generativa

Ferramentas de IA generativa foram empregadas como apoio ao desenvolvimento — interpretação de erros, esclarecimento conceitual e revisão de documentação — conforme facultado pelo plano da disciplina.

Todo código, análise e resultado presente neste repositório foi compreendido e é passível de explicação, alteração e extensão por seu autor, em conformidade com os critérios de arguição estabelecidos.

## Referência principal

RASCHKA, Sebastian. *Build a Large Language Model (From Scratch)*. Manning Publications.

---

<div align="center">
<sub>Unoesc · Campus de Joaçaba · 2026/2</sub>
</div>
