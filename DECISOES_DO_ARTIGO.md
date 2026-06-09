# Decisões do notebook que vêm direto do artigo

Tudo aqui **não foi escolha minha** — é o que o artigo PANCDetect
(medRxiv 2025.10.03.25337210) **define explicitamente**, e que o notebook apenas segue.
Cada item traz a **citação exata** (com número de linha do PDF) e **onde aparece no
notebook**.

> Para os parâmetros que o artigo **não** especifica (e que eu tive que inventar), veja a
> tabela no topo do notebook e o `NOTEBOOK_EXPLICADO.md`. Este arquivo é só o que é
> rastreável ao artigo.

Convenção: "L156" = linha 156 do PDF.

---

## 1. Coorte: casos, controles, proporção 1:5

**O que o notebook faz** ([build_omop_cohort](pancdetect.ipynb), §3): casos = pacientes
com diagnóstico de PANC; controles = sem PANC; mantém `nº_casos × 5` controles.

> "we identified corresponding matched control patients, by applying a **1:5 matching
> strategy** based on sex, age, and geographic location (Supplementary Fig. 1) to mitigate
> the substantial class imbalance." — **L121–123**

- A proporção **1:5** é do artigo.
- O matching por sexo/idade/local é do artigo (no notebook é simplificado: mantém a
  contagem 1:5 mas sem parear — ver desvios).

---

## 2. Rótulo PANC por código de diagnóstico

**O que o notebook faz**: marca caso quem tem ICD de câncer de pâncreas (`157.x`).

> "We identified 113,518 individuals diagnosed with PANC based on the diagnosis codes
> listed in Supplementary Table 1." — **L116–117**

(O artigo usa ICD-10; o notebook usa ICD-9 por causa do DE-SynPUF — esse ponto é desvio,
não item daqui. Mas *rotular por código de diagnóstico* é do artigo.)

---

## 3. Data de referência dos controles

**O que o notebook faz**: para controle, referência = última condição registrada (fim da
observação).

> "For non-PANC controls, the reference date was defined as the **end of their observation
> period**, and their records were truncated backward from this time point using the same
> prediction intervals." — **L162–164**

---

## 4. Mascaramento de intervalo único (descartar eventos da janela)

**O que o notebook faz** ([PancDataset](pancdetect.ipynb), §4): joga fora todo evento
ocorrido dentro de N meses antes da referência; mantém só os mais antigos.

> "we adopted a **single-interval prediction design**. When predicting 'PANC diagnosis
> within N months', **all EHR information on visits occurring within the N-month interval
> before the PANC diagnosis was masked** and only earlier EHR information was retained." —
> **L156–159**

> "We **truncated the clinical trajectories** according to different predefined prediction
> intervals N (N=6-, 12-, 24-, 36-, 60- month)." — **L160–162**

Razão (também do artigo):

> "This strategy is essential to **reduce the risk of data leakage from prodromal symptoms**
> very close to the diagnosis date." — **L164–166**

---

## 5. Janelas de predição {6, 12, 24, 36, 60} meses

**O que o notebook faz** (§7, `WINDOWS = [6, 12, 24, 36, 60]`).

> "predefined prediction windows (6, 12, 24, 36, and 60 months)." — **L478** (legenda Fig. 2)
> também **L161–162**.

---

## 6. Um modelo por janela (varredura)

**O que o notebook faz** (§7, `train_window` roda para cada janela).

> "**For each prediction interval setting**, we obtained the model that achieved the minimum
> validation loss on the validation set, and then we evaluated its predictive ability on the
> ... hold-out test set." — **L210–212**

---

## 7. Embeddings: text-embedding-3-small, descrições textuais, congelado

**O que o notebook faz** ([EmbeddingBackend](pancdetect.ipynb), §2).

> "standardized textual descriptions of medical codes are encoded using the **OpenAI
> text-embedding-3-small** model to generate dense semantic representations." — **L132–134**

O modelo é congelado (embeddings determinísticos) — é a premissa do artigo (LLM usado só
como extrator de features, não treinado).

---

## 8. Modalidades variantes no tempo + marcadores temporais

**O que o notebook faz**: diagnóstico/procedimento/medicamento, cada evento com (data,
idade).

> "Time-varying information includes EHR clinical events such as **diagnoses, procedures,
> and medications**, each annotated with **temporal markers such as visit date and patient
> age** at that visit." — **L129–131**

---

## 9. Embedding de tempo (ordem + intervalos irregulares)

**O que o notebook faz** ([TimeEmbedding](pancdetect.ipynb), §5; FiLM `escala·x + desloc`).

> "These embeddings are combined with positional embeddings to **capture temporal order and
> irregular intervals** after linear projection." — **L134–135**

A forma `Scale · x + Shift` está desenhada na **Fig. 2A** (página 27: "Scale", "Shift" após
Time Embedding).

---

## 10. Self-attention por modalidade + cross-attention (dx = query)

**O que o notebook faz** ([SelfAttnBlock](pancdetect.ipynb)/[CrossAttnBlock](pancdetect.ipynb), §5).

> "three modalities, namely diagnoses, procedures, and medications, are modeled through
> **self-attention blocks to capture intra-modality dependencies**. **Cross-attention**
> mechanisms are then applied, **using diagnosis events as queries and procedure and
> medication events as key–value inputs**." — **L144–147**

---

## 11. Fusão tardia: MLP de fusão + concat com features invariantes → risco

**O que o notebook faz** ([PANCDetect](pancdetect.ipynb), §5): pooling → vetor do paciente →
concat com sexo/local → MLP → logit.

> "The resulting multimodal representations are concatenated and passed through a **fusion
> multilayer perceptron (MLP)** to construct longitudinal patient representations, which are
> subsequently **combined with time-invariant features to predict pancreatic cancer risk**."
> — **L149–152**

> "Other time-invariant features (e.g., **sex and geographic location**) are mapped into
> dense representations using a **feed-forward layer** before being concatenated with the
> longitudinal sequence representations." — **L139–141**

Confirma também a Fig. 2A: "Concat" → "MLP" → "PANC risk".

---

## 12. Divisão 8:1:1 (treino / validação / teste)

**O que o notebook faz** (§4).

> "Patients with valid longitudinal trajectories ... are randomly split into training,
> validation, and test sets in an **8:1:1 ratio**." — **L168–169**

---

## 13. Função de perda: BCEWithLogits

**O que o notebook faz** (§7, `nn.BCEWithLogitsLoss()`).

> "The model was trained using the **binary cross-entropy loss with logits**." — **L169–170**

---

## 14. Otimizador AdamW, lr 1e-4, weight decay

**O que o notebook faz** (§7).

> "optimized with **AdamW (initial learning rate of 10⁻⁴, weight decay applied)**." —
> **L170**

(O artigo aplica weight decay mas **não dá o valor** — o valor `1e-2` no notebook é escolha
minha; a *existência* do weight decay é do artigo.)

---

## 15. 10 épocas, batch 128

**O que o notebook faz** (§1, `epochs=10`, `batch_size=128`).

> "All training experiments were performed on 4 NVIDIA A40 GPUs for **10 epochs** with a
> **batch size of 128**." — **L171–172**

---

## 16. Seleção do modelo: menor loss de validação

**O que o notebook faz** (§7 guarda o melhor estado por validação).

> "we obtained the model that achieved the **minimum validation loss** on the validation
> set." — **L210–211**

---

## 17. Métricas: AUROC + AUPRG

**O que o notebook faz** (§6, `roc_auc_score` + `precision_recall_gain`).

> "Model performance was primarily assessed using ... (1) the area under the **receiver
> operating characteristic curve (AUROC)**, (2) the area under the **precision-recall-gain
> curve (AUPRG)**." — **L172–174**

A definição de AUPRG segue Flach & Kull, NeurIPS 2015 — referência **26** do artigo (L174,
L418–419).

---

## 18. IC 95% via 200 bootstraps

**O que o notebook faz** (§8, `metric_ci`/`curve_band`, `n_boot=200`, percentis 2.5/97.5).

> "For each metric, we used the **95% confidence interval (CI) estimated via 200 bootstrap
> resamples**." — **L176–177**

---

## 19. Baseline = vetor zero (era do Integrated Gradients)

> "We defined the baseline as a **zero embedding vector**, representing the absence of any
> clinical information." — **L185–186**

(Relevante só se reativar a análise de IG, removida da §8 a seu pedido. Citado para
registro.)

---

## 20. Queda de desempenho com janelas maiores (esperada)

**O que o notebook reproduz** (§8: 6m melhor, cai até 60m; no seu caso colapsa por span
curto).

> "The AUROC and AUPRG **decrease as the prediction period gets longer, as expected**." —
> **L214–215**

> "longer exclusion intervals tend to exclude a much larger number of patients and truncate
> the available trajectories, resulting in shorter and potentially less informative input
> sequences. This increases the difficulty of the prediction task over a long period of
> time." — **L317–319**

---

## Resumo: o que é "do artigo" vs "meu"

| Categoria | Do artigo (este arquivo) | Escolha minha (ver topo do notebook) |
|-----------|--------------------------|--------------------------------------|
| Coorte | proporção 1:5, casos/controles, ref. dos controles | matching aleatório (não pareado) |
| Máscara | single-interval, janelas {6,...,60}, anti-vazamento | — |
| Embedding | text-embedding-3-small, descrições, congelado | dim. interna, projeção 1536→128 |
| Arquitetura | self/cross-attention, fusão tardia, MLP, FiLM | d_model, nº cabeças, nº camadas, dropout |
| Treino | BCEWithLogits, AdamW lr 1e-4, 10 épocas, batch 128 | valor do weight decay (1e-2) |
| Seleção | menor loss de validação | — |
| Métricas | AUROC, AUPRG, IC 95% por 200 bootstraps | — |
