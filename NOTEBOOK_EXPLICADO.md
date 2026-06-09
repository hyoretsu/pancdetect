# PANCDetect — guia do notebook para iniciante

Este documento explica, parte por parte, o que o notebook `pancdetect.ipynb` faz.
É escrito assumindo que você está **começando em Python e em IA**. Cada seção do
notebook tem um título (`## 1.`, `## 2.`, ...); aqui seguimos a mesma numeração.

No fim há um **glossário** com os termos técnicos (embedding, atenção, AUROC, etc.).

---

## O que é o projeto, em uma frase

Reproduzir o modelo do artigo **PANCDetect**, que tenta prever **risco de câncer de
pâncreas** a partir do histórico de saúde de um paciente (diagnósticos, procedimentos,
medicamentos ao longo do tempo). O modelo é uma rede neural do tipo **Transformer**.

Não é para uso clínico — é um exercício de reprodução de artigo para a disciplina.

---

## Antes de começar: como rodar um notebook

Um **notebook** é uma sequência de **células**. Cada célula tem código Python e é
executada apertando `Shift+Enter`. As células compartilham memória: uma variável criada
na célula 4 existe na célula 10. Por isso a **ordem importa** — rode de cima para baixo
(menu *Run All* faz isso de uma vez).

Quando uma célula termina, o valor da **última linha** é mostrado abaixo dela
(ex.: a célula da Config mostra o objeto `cfg`). `print(...)` também aparece abaixo.

**Pré-requisitos do notebook:**

1. Um arquivo `.env` na pasta do projeto com `OPENAI_API_KEY=sk-...` (sua chave da
   OpenAI). É usada para transformar texto em números (ver §2). Custa ~US$0,02 por
   milhão de tokens — barato para este tamanho.
2. Internet (baixa o dataset público e a tabela de códigos ICD-9).
3. Idealmente uma GPU (acelera o treino), mas roda em CPU também (mais devagar).

---

## Células de cabeçalho (antes da §1)

- **Avisos / configuração** — instruções de como rodar e configurar a chave.
- **Hiperparâmetros não especificados no artigo** — uma tabela honesta separando o que
  o artigo *define* (ex.: taxa de aprendizado `1e-4`) do que *não define* e eu tive que
  escolher (ex.: tamanho da rede). Isso é importante numa reprodução: deixa claro o que
  é "do artigo" e o que é "escolha minha".
- **Célula de instalação** (`!uv pip install ...`) — o `!` no começo roda um comando de
  terminal, não Python. Instala as bibliotecas (torch, pandas, etc.).
- **Célula de imports** — traz as bibliotecas para o notebook e fixa a **semente
  aleatória** (`SEED = 42`). Fixar a semente faz o resultado ser **reprodutível**: rodar
  de novo dá os mesmos números. Também escolhe rodar na GPU (`cuda`) se houver.

---

## §1. Configuração

Define a classe `Config` (um `@dataclass` — uma forma enxuta de guardar um monte de
ajustes juntos). O objeto `cfg` carrega todos os números que o resto do notebook usa:

- **Do artigo**: `embed_dim=1536` (tamanho do vetor de texto), `lr=1e-4` (passo de
  aprendizado), `epochs=10` (quantas vezes o modelo vê os dados), `batch_size=128`
  (quantos pacientes processa por vez), `pred_window_months=6` (prever PANC com 6 meses
  de antecedência).
- **Escolhas minhas** (o artigo não diz): `d_model=128` (tamanho interno da rede),
  `n_heads=4`, número de camadas, `dropout`, etc.

Mudar um valor aqui muda o comportamento do notebook inteiro — é o painel de controle.

---

## §2. Backend de embedding

Uma rede neural só entende **números**, não texto. Um código de diagnóstico como
"Diabetes tipo 2" precisa virar uma lista de números (um **vetor**). Essa conversão é o
**embedding**.

Usamos o modelo `text-embedding-3-small` da OpenAI: você manda um texto, ele devolve um
vetor de **1536 números** que captura o "significado" daquele texto. Textos parecidos
geram vetores parecidos.

A classe `EmbeddingBackend`:

- Lê a chave da OpenAI do `.env`.
- Tem um **cache em disco** (`tmp/emb_*.pkl`): como o mesmo texto sempre gera o mesmo
  vetor, guardamos o resultado para **não pagar a API duas vezes** pelo mesmo código.
- `embed(textos)` devolve os vetores, chamando a API só para os textos ainda não vistos.

A última linha (`embedder.embed([...]).shape`) é um teste rápido: se a chave funciona,
mostra `(2, 1536)` — 2 textos, 1536 números cada.

---

## §3. Dados: CMS DE-SynPUF (OMOP CDM)

O artigo usou dados reais de pacientes (MarketScan), que exigem credenciamento e levam
semanas para liberar. No lugar usamos o **DE-SynPUF**: dados de planos de saúde
**sintéticos** (gerados artificialmente a partir de distribuições reais), públicos, sem
burocracia, mas no **mesmo formato** (claims médicos). Bom o bastante para testar a
arquitetura — não para conclusões clínicas.

Esta seção foi quebrada em várias células pequenas:

1. **Constantes + classe `Patient` + `_download`** — endereços dos arquivos, os códigos
   ICD-9 de câncer de pâncreas (`157.x`), e uma função que baixa um arquivo só na 1ª vez
   (depois lê do disco). `Patient` guarda os eventos de uma pessoa, sexo, local e o
   **rótulo** (1 = teve PANC, 0 = não teve).
2. **`load_icd9_descriptions`** — baixa uma tabela que traduz código ICD-9 → texto
   ("250.00" → "Diabetes mellitus..."). Esse texto é o que vai para o embedding.
3. **`build_omop_cohort`** — o coração da preparação dos dados. Para cada paciente:
   - **Casos** = quem tem diagnóstico de PANC. A **data de referência** é o 1º
     diagnóstico de PANC.
   - **Controles** = quem nunca teve PANC (escolhidos na proporção 1 caso : 5 controles).
   - Junta todos os eventos (diagnóstico/procedimento/medicamento) e, para cada um,
     calcula **quantos meses antes da referência** ele ocorreu e a **idade** do paciente.
   - **Anti-vazamento**: o próprio código de PANC nunca entra como entrada — senão o
     modelo "trapaceia" vendo a resposta.
4. **`load_synpuf_cohort`** — baixa as tabelas grandes (condições, procedimentos,
   medicamentos, pessoas) e chama `build_omop_cohort`.
5. **Execução** — `cohort = load_synpuf_cohort(n_cases=200)` monta de fato a lista de
   pacientes. `n_cases=200` usa um subconjunto pequeno para testar rápido; tire o
   argumento para usar tudo.

A seção também lista, em markdown, os **5 desvios** em relação ao artigo (dados
sintéticos, sem exames de laboratório, etc.) — honestidade científica.

---

## §4. Mascaramento de intervalo único + Dataset

Aqui os dados viram o formato que a rede consome.

1. **Pré-embedding** — pega **todos os códigos únicos** da coorte e gera seus vetores de
   uma vez. Assim a API não é chamada dentro do loop de treino (seria lento e caro).
2. **`PancDataset`** — uma classe que entrega um paciente por vez. Ela aplica a
   **máscara de intervalo único**: joga fora eventos que ocorreram **dentro da janela**
   de predição (ex.: últimos 6 meses). Motivo: se queremos prever com 6 meses de
   antecedência, não podemos usar o que aconteceu nesses 6 meses finais (seria
   "ver o futuro").
3. **`collate_fn`** — junta vários pacientes num **batch** (lote). Pacientes têm números
   diferentes de eventos; para virar uma tabela retangular, completa-se com zeros
   (**padding**) e marca-se onde é padding (**máscara**). Aqui mora uma correção
   importante (comentada no código): se uma modalidade fica 100% vazia, a GPU gera `NaN`
   ("não é número") e quebra tudo — então garantimos ao menos 1 posição válida.
4. **Divisão 8:1:1** — separa a coorte em **treino** (80%, o modelo aprende),
   **validação** (10%, escolhemos o melhor modelo) e **teste** (10%, medimos o resultado
   final, nunca visto durante o treino). Os `DataLoader` entregam os batches.

---

## §5. Modelo

A rede neural em si, espelhando a Figura 2A do artigo. Quebrada em 4 células, dos blocos
menores ao modelo completo:

1. **`TimeEmbedding`** — transforma (meses antes, idade) em dois vetores que **modulam**
   os tokens (técnica chamada **FiLM**: `token * escala + deslocamento`). Serve para a
   rede saber *quando* cada evento aconteceu, não só *o quê*.
2. **`SelfAttnBlock`** (self-attention) — deixa os eventos de **uma mesma modalidade**
   "conversarem entre si" e pesarem quais são relevantes. (Ver *atenção* no glossário.)
3. **`CrossAttnBlock`** (cross-attention) — deixa os **diagnósticos** (a "pergunta")
   olharem para **procedimentos + medicamentos** (o "contexto"), cruzando modalidades.
4. **`PANCDetect`** — o modelo completo, que encaixa tudo:
   - projeta cada vetor de 1536 → 128 dimensões;
   - aplica o tempo (FiLM) e a self-attention por modalidade;
   - aplica a cross-attention (diagnóstico atende procedimento+medicamento);
   - resume tudo num **vetor do paciente** (média dos tokens);
   - junta com sexo e localização (features que não mudam no tempo);
   - passa por uma camada final que produz um **logit**: um número onde maior = mais
     risco.
   A última linha conta os **parâmetros** (~2 milhões de números que serão aprendidos).

---

## §6. Métricas: AUROC + AUPRG

Como medir se o modelo é bom. Como há muito mais controles que casos (desbalanceado),
acurácia simples engana. Usamos duas métricas (as do artigo):

- **AUROC** — probabilidade de o modelo dar nota maior a um caso do que a um controle
  sorteados ao acaso. 0,5 = chute; 1,0 = perfeito. (`roc_auc_score` do scikit-learn.)
- **AUPRG** (precision-recall-gain) — versão robusta a desbalanceamento, métrica de
  destaque do artigo. A função `precision_recall_gain` calcula isso na mão.

A função `evaluate` roda o modelo sobre um conjunto e devolve as duas métricas.

---

## §7. Treino

Treina **um modelo do zero por janela** de predição `{6, 12, 24, 36, 60}` meses — a janela
muda a máscara de §4, logo cada janela é um problema distinto. São 5 treinos completos.

- **`build_loaders`** — monta treino/val/teste para uma janela específica.
- **`train_window`** — o **loop de aprendizado**: `AdamW` é o otimizador (ajusta os
  parâmetros), `BCEWithLogitsLoss` é a função de perda (erro num problema sim/não); a cada
  **época** o modelo prevê, mede o erro e ajusta (`loss.backward()` + `optimizer.step()`),
  avalia a validação e **guarda o melhor modelo**. Imprime o **progresso por época**
  prefixado com a janela (ex.: `[ 6 meses] época  1 ...`). Devolve as previsões no teste.
- **Sweep** — roda `train_window` para cada janela e guarda tudo em `window_results`.

> Dica: deixe `n_cases` pequeno na §3 enquanto testa, para os 5 treinos não demorarem.
> Confirme que tem GPU/tempo antes de rodar tudo.

---

## §8. Resultados: AUROC + AUPRG por janela

Reproduz a **figura de resultados** do artigo a partir das previsões em `window_results`
(§7). Quebrada em 2 células:

1. **Helpers de curva** (`roc_xy`, `prg_xy`, `curve_band`, `metric_ci`) — calculam os
   pontos das curvas e os **intervalos de confiança de 95%** por **bootstrap**
   (reamostragem).
2. **Gráfico** — desenha dois painéis lado a lado:
   - **A (AUROC)**: curva ROC de cada janela;
   - **B (AUPRG)**: curva precision-recall-gain de cada janela.
   Cada curva traz a banda de IC 95% sombreada. Espera-se desempenho menor em janelas
   maiores — prever mais cedo é mais difícil.

---

## Próximos passos (última seção)

Lista o que faltaria para chegar ao artigo "de verdade": dados reais, exames de
laboratório, fine-tuning, escala em várias GPUs. Não é código, é um roteiro.

---

# Glossário

- **Vetor / array** — uma lista de números. A unidade básica que redes neurais manipulam.
- **Embedding** — transformar algo (um texto) num vetor de números que captura
  significado. Textos parecidos → vetores próximos.
- **Token** — cada item de entrada (aqui, um evento clínico) depois de virar vetor.
- **Batch (lote)** — um grupo de exemplos processados juntos, por eficiência.
- **Padding** — completar com zeros para que exemplos de tamanhos diferentes formem uma
  tabela retangular. A **máscara** diz quais posições são padding (para ignorá-las).
- **Atenção (attention)** — mecanismo central do Transformer: cada token olha para os
  outros e decide quanto "peso" dar a cada um. *Self*-attention = dentro do mesmo grupo;
  *cross*-attention = entre dois grupos diferentes.
- **FiLM** — modular um vetor multiplicando por uma "escala" e somando um "deslocamento".
  Aqui injeta a informação de tempo nos tokens.
- **MLP** — *multi-layer perceptron*, uma pilha de camadas lineares com não-linearidade;
  o tijolo mais simples de rede neural.
- **Logit** — a saída crua do modelo (um número real). Passado por uma **sigmoid** vira
  probabilidade entre 0 e 1.
- **Parâmetros / pesos** — os números internos que o modelo ajusta ao aprender.
- **Época (epoch)** — uma passada completa por todos os dados de treino.
- **Otimizador (AdamW)** — o algoritmo que ajusta os pesos para reduzir o erro.
- **Função de perda (loss)** — mede o quão errada está a previsão; o treino tenta
  minimizá-la. `BCEWithLogitsLoss` é a padrão para problemas sim/não.
- **Treino / validação / teste** — dados para aprender / escolher o melhor modelo / medir
  o resultado final (este nunca é visto durante o treino).
- **AUROC** — qualidade do ranqueamento; 0,5 = chute, 1,0 = perfeito.
- **AUPRG** — variante robusta a classes desbalanceadas (poucos casos, muitos controles).
- **Bootstrap** — reamostrar os dados com reposição várias vezes para estimar incerteza
  (o **intervalo de confiança de 95%**).
- **Coorte** — o conjunto de pacientes do estudo (casos + controles).
- **Caso / controle** — quem tem o desfecho (PANC) / quem não tem.
- **Vazamento (leakage)** — quando informação da resposta "vaza" para a entrada e infla o
  resultado de forma enganosa. Evitamos removendo o código de PANC e mascarando a janela.
- **GPU / CUDA** — placa de vídeo usada para acelerar os cálculos da rede.
- **NaN** — "not a number", um valor inválido que, se aparece, contamina e quebra o
  cálculo.
