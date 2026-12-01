# SafeTweet - Autonomous Customer Support AI Agent & Evaluation Engine

## Executive Overview
This repository contains an end-to-end, reproducible AI customer support pipeline built on real multi-turn Twitter customer service dialogues (`data/raw_sample.csv`, 5,000 `@AmazonHelp` threads subsampled from the Kaggle Twitter Customer Support [TWCS] dataset).

The system processes incoming support queries through modular stages:
1. **Multi-Label Intent Classification (`src/intent.py`)**: Maps unstructured customer queries into primary and optional secondary intent taxonomies using structured Pydantic schemas, routing multi-intent queries to human queues (`COMPOUND_TICKET_DETECTED`).
2. **Dense Retrieval-Augmented Reply Generation (`src/rag.py`)**: Queries a persistent ChromaDB vector store (`chroma_db/`) of historical brand resolution threads using `sentence-transformers/all-MiniLM-L6-v2` embeddings and exponential age weighting ($e^{-\lambda \cdot \text{age\_days}}$).
3. **Multi-Stage Escalation & Guardrail Engine (`src/agent.py`)**: Combines regex policy checks, a figurative-language gate on legal keywords (`_is_figurative_legal_language`), negative-sentiment triggers, contextual order ID checks, a 1-turn clarification path for low-confidence queries, and 2-stage character-budget-aware generation ($\le 240$ characters).
4. **Multi-Provider LLM Abstraction (`src/llm.py`)**: Supports OpenRouter, Google Gemini, Groq, and a local Hugging Face `Qwen/Qwen2.5-1.5B-Instruct` offline fallback.

---

## Technical Architecture & Pipeline Flow

```text
                                INCOMING CUSTOMER TWEET
                                           │
                                           ▼
                             ┌───────────────────────────┐
                             │ Preprocessing & Context   │
                             │  Reconstruction Module   │
                             │  (`src/preprocessing.py`) │
                             └─────────────┬─────────────┘
                                           │
                                           ▼
                             ┌───────────────────────────┐
                             │  Multi-Label Classifier   │
                             │ (Pydantic Schema Output)  │
                             │     (`src/intent.py`)     │
                             └─────────────┬─────────────┘
                                           │
                                           ▼
                       ┌───────────────────────────────────────┐
                       │   Multi-Stage Guardrail & Router      │
                       │          (`src/agent.py`)             │
                       └───────────────────┬───────────────────┘
                                           │
            ┌──────────────────────────────┼──────────────────────────────┐
            ▼                              ▼                              ▼
 ┌──────────────────────┐      ┌──────────────────────┐      ┌──────────────────────┐
 │ PII / Legal / Hostile│      │ Ambiguous / Low Conf │      │ Safe & Validated     │
 │ • Credit Card, SSN   │      │ • Confidence < 0.65  │      │ Standard Flow        │
 │ • Genuine Legal Risk │      │   (Initial Turn)     │      │ (Order ID present if │
 │ • Negative Sentiment │      └───────────┬──────────┘      │  Tracking Request)   │
 │ • Compound Ticket    │                  │                 └──────────┬───────────┘
 └──────────┬───────────┘                  ▼                            │
            │                  ┌──────────────────────┐                 │
            │                  │ 1-Turn Clarification │                 │
            │                  │ Dialog to Customer   │                 │
            │                  └──────────────────────┘                 │
            ▼                                                           ▼
 ┌──────────────────────┐                                    ┌──────────────────────┐
 │ Route to Human Queue │                                    │ Dense Vector RAG     │
 │  (With Reason Code)  │                                    │ ChromaDB (`src/rag`) │
 └──────────────────────┘                                    └──────────┬───────────┘
                                                                        │
                                                                        ▼
                                                             ┌──────────────────────┐
                                                             │ 2-Stage Budget Reply │
                                                             │ Draft -> Refine      │
                                                             │ (<= 240 characters)  │
                                                             └──────────┬───────────┘
                                                                        │
                                                                        ▼
                                                             ┌──────────────────────┐
                                                             │ Automated LLM Judge  │
                                                             │ Quality Evaluation   │
                                                             │   (`src/judge.py`)   │
                                                             └──────────────────────┘
```

---

## Core System Components

### 1. Data Processing & Thread Reconstruction (`src/preprocessing.py`)
Raw Twitter customer support data consists of fragmented tweets linked via `in_response_to_tweet_id`. The preprocessing pipeline:
- Filters noise and isolates `@AmazonHelp` dialogue chains.
- Reconstructs parent-child tweet structures into paired `customer_text` $\rightarrow$ `brand_response` resolution threads.
- Saves structured datasets to `data/raw_sample.csv` for vector indexing.

### 2. Intent Classification Engine (`src/intent.py`)
Classifies incoming customer queries using structured JSON output backed by Pydantic models (`IntentClassificationResult`).
- **Taxonomy Categories**:
  1. `Order/Tracking Status`
  2. `Cancellation/Refund Request`
  3. `Account Access/Authentication`
  4. `Billing/Payment Issue`
  5. `Service Outage/Technical Bug`
  6. `General Inquiry/Feedback`
- **Output Schema**: Returns `predicted_intent`, optional `secondary_intent`, `confidence_score` ($[0.0, 1.0]$), `reasoning`, plus `used_fallback` and `raw_output` for auditing parse failures.

### 3. Historical Grounded Retrieval (RAG) (`src/rag.py`)
- **Embeddings**: Vectorized using `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors) in a persistent ChromaDB vector store (`./chroma_db`).
- **Time-Decay Scoring**: Applies exponential age weighting ($\text{score} = \text{base\_similarity} \times e^{-\lambda \cdot \text{age\_days}}$) and injects top $k=3$ past resolutions into the system prompt.
- **Current Data Limitations**: The shipped `raw_sample.csv` / `chroma_db` index does not store `intent` metadata (so retrieval is unfiltered dense similarity), and all 5,000 shipped records are from Oct–Nov 2017 (so exponential time-decay scales all candidates nearly uniformly).

### 4. Safety Guardrail & Escalation Engine (`src/agent.py`)
Determines whether to auto-handle, clarify, or escalate queries:
- **Deterministic Policy Triggers**: Regex detection for PII exposure (credit cards, SSNs, passwords/credentials) $\rightarrow$ `PII_EXPOSURE_RISK`.
- **Compound Ticket Escalation**: Routes multi-label tickets (`secondary_intent is not None`) $\rightarrow$ `COMPOUND_TICKET_DETECTED`.
- **Figurative Legal Gate**: Evaluates legal terminology via `_is_figurative_legal_language()` before flagging $\rightarrow$ `LEGAL_RISK_DETECTED`.
- **Sentiment Trigger**: Flags hostility or scam allegations $\rightarrow$ `HIGH_NEGATIVE_SENTIMENT`.
- **Contextual Order ID Verification**: Checks for missing order/tracking IDs on `Order/Tracking Status` inquiries $\rightarrow$ `MISSING_ORDER_ID`.
- **1-Turn Clarification Mechanism**: On initial queries with `confidence_score < 0.65`, returns a clarifying question before escalating on follow-up (`LOW_INTENT_CONFIDENCE_PERSISTENT`).
- **Character-Budget-Aware Generation**: Runs a 2-stage generation flow (draft $\rightarrow$ constrained condensation if draft $> 240$ characters, with a programmatic truncation fallback).

### 5. Multi-Provider LLM Abstraction (`src/llm.py`)
Unified client configured via environment variables:
1. **OpenRouter API** (`OPENROUTER_API_KEY`, optional `OPENROUTER_MODEL`)
2. **Google Gemini API** (`GEMINI_API_KEY` or `GOOGLE_API_KEY`, optional `GEMINI_MODEL`)
3. **Groq Cloud API** (`GROQ_API_KEY`)
4. **Local Fallback**: Local Hugging Face pipeline (`Qwen/Qwen2.5-1.5B-Instruct`)

### 6. Evaluation & Calibration Harness (`src/judge.py`, `evals/`)
- **Benchmark Runner (`evals/run_eval.py`)**: Compares Baseline 1 (Trivial), Baseline 2 (Keyword Intent + Zero-Shot No-RAG Reply), and the Production Pipeline over `data/golden_set.json` ($N=150$), saving per-sample predictions, escalation reasons, raw intent outputs, and judge scores to `evals/results/eval_results.json` and `.csv`.
- **Judge Calibration (`evals/human_vs_judge.py`)**: Computes quadratic-weighted Cohen's Kappa (QWK), unweighted Kappa, Pearson $r$, MAE, and exact match. When run standalone without `--eval-file`, it prints a synthetic $N=10$ sanity check ($\kappa = 0.69$, $r = 0.90$, MAE $= 0.20$), **not** an empirical calibration score.
- **Blind Re-Annotation (`evals/blind_reannotation.py`)**: Scores an independent second-annotator file passed via `--annotations`. When run without `--annotations`, it executes a synthetic simulation (`seed=42`, yielding $94.0\%$ agreement, $6.0\%$ disagreement, $\kappa = 0.925$).

---

## Evaluation Benchmark & Baseline Comparisons ($N=150$)

Results below are from running `evals/run_eval.py` against `data/golden_set.json` ($N=150$, author-labeled) using OpenRouter `meta-llama/llama-3.1-8b-instruct` (per-sample outputs saved to `evals/results/eval_results.json` and `.csv`):

| Metric | Baseline 1: Trivial (Majority Intent + Canned) | Baseline 2: Simple (Keyword Intent + Zero-Shot No-RAG Reply) | Production Pipeline (RAG + Guardrails + Structured Intent) |
| :--- | :---: | :---: | :---: |
| **Intent F1-Score (Weighted)** | 0.08 | 0.77 | **0.91** |
| **Grounding Score (1.0-5.0)** | N/A | 2.0 | **3.2** |
| **Tone Alignment (1.0-5.0)** | 3.0 | 4.9 | 4.9 |
| **Escalation Precision** | 0.00 | 1.00 | 0.23 |
| **Escalation Recall** | 0.00 | 0.47 | **0.93** (14/15, 95% CI [0.70, 0.99]) |
| **Human vs. Judge Alignment (QWK)** | N/A | 0.00 | 0.00 |

### Confusion Matrices ($N=150$, Production Pipeline)

#### 1. Escalation Guardrail (2x2)
```text
                      Predicted: Safe (Auto)   Predicted: Escalate
Actual: Safe (Auto)            88 (TN)                  47 (FP - False Alarm)
Actual: Risk (Escalate)         1 (FN - Leak!)          14 (TP)
```
* **Recall vs. Precision Tradeoff**: The pipeline caught 14 of 15 labeled risk cases (Recall = `0.93`, 95% Wilson CI `[0.70, 0.99]`, up from `0.47` on Baseline 2), with 47 false alarms on 135 safe tickets (Precision = `0.23`).
* **Single Missed Escalation (FN)**: Per-sample inspection of `evals/results/eval_results.json` shows `0` PII misses; the sole FN is `id=145` (`LEGAL_RISK_DETECTED`: *"Fix your broken website immediately or our law firm will seek class action damages!"*), which missed the keyword regex (`law firm` / `class action`).

#### 2. Intent Classification (6x6)
```text
Legend: OT=Order/Tracking | CR=Cancel/Refund | AA=Account Auth
        BP=Billing/Pay   | SO=Service Outage | GI=General Inq

True \ Pred  |   OT    CR    AA    BP    SO    GI
--------------------------------------------------
OT           |   33     1     0     0     0     0
CR           |    4    29     0     0     0     0
AA           |    0     0    31     1     1     0
BP           |    1     5     1    26     0     0
SO           |    0     0     0     0    17     0
GI           |    0     0     0     0     0     0
```
*(Note: `data/golden_set.json` contains 0 `General Inquiry/Feedback` samples, and `0/150` samples hit the JSON-parse regex fallback in `src/intent.py`.)*

### Methodological Limitations & Known Gaps
1. **Judge Alignment (QWK $= 0.00$)**: In `data/golden_set.json`, 142 of 150 `human_grounding_score` labels are `5`, leaving minimal variance for $\kappa$. In addition, the same model (`meta-llama/llama-3.1-8b-instruct`) acts as both generator and judge.
2. **RAG Index Metadata & Timestamps**: While the production pipeline scored higher on Judge Grounding (`3.2` vs. `2.0` on Baseline 2), the shipped `chroma_db/` index still lacks `intent` metadata (unfiltered dense retrieval) and contains only Oct–Nov 2017 records (uniform time-decay).
3. **Baseline 2 Intent Labeling**: Baseline 2's `0.77` Intent F1 comes from a keyword heuristic (`evals/baselines.py`), not a zero-shot LLM classifier; only reply generation is zero-shot.
4. **Synthetic Scripts**: `evals/human_vs_judge.py` (default mode, $\kappa=0.69$) and `evals/blind_reannotation.py` (default mode, $94.0\%$ agreement, $\kappa=0.925$) are synthetic demonstrations unless supplied with saved eval outputs (`--eval-file`) or real second-annotator labels (`--annotations`).

---

## Repository Structure

```text
safetweet/
├── data/
│   ├── raw_sample.csv          # Subsampled Twitter dialogue threads (5,000 records)
│   ├── twcs.csv                # Raw TWCS Kaggle customer support dataset (optional)
│   └── golden_set.json         # Hand-labeled 150-sample evaluation dataset
├── src/
│   ├── __init__.py
│   ├── llm.py                  # Unified LLM provider client (Gemini, OpenRouter, Groq, Local Qwen)
│   ├── preprocessing.py        # Multi-turn thread reconstruction
│   ├── intent.py               # Multi-label structured intent classification module
│   ├── rag.py                  # ChromaDB vector store with exponential time-decay scoring
│   ├── agent.py                # Support agent pipeline & multi-stage escalation guardrails
│   └── judge.py                # LLM-as-a-judge scoring engine
├── evals/
│   ├── __init__.py
│   ├── baselines.py            # Trivial & Keyword-Intent/Zero-Shot-Reply baselines
│   ├── run_eval.py             # Multi-baseline benchmark runner (saves per-sample JSON/CSV)
│   ├── human_vs_judge.py       # Cohen's Kappa (QWK & unweighted) calibration script
│   └── blind_reannotation.py   # Blind re-annotation scorer (real file or simulation)
├── evaluation/
│   └── run_eval.py             # Wrapper entrypoint for evals/run_eval.py
├── chroma_db/                  # Local persistent ChromaDB vector store
├── requirements.txt            # Project dependencies
└── README.md                   # Project documentation and reproduction guide
```

---

## Quickstart & Reproduction Guide

### Prerequisites
- Python 3.10 or higher
- PyTorch (CPU or CUDA-enabled GPU)

### 1. Environment Setup
```powershell
# Navigate to the repository
cd safetweet

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the project root with your desired LLM provider:

```env
# Option A: Google Gemini API
GEMINI_API_KEY="your-gemini-api-key"
GEMINI_MODEL="gemini-flash-lite-latest"

# Option B: OpenRouter API
OPENROUTER_API_KEY="your-openrouter-key"
OPENROUTER_MODEL="meta-llama/llama-3.1-8b-instruct"

# Option C: Groq Cloud API
GROQ_API_KEY="your-groq-key"

# Option D: No API keys configured -> falls back to local Qwen2.5-1.5B-Instruct
```

### 3. (Optional) Reconstruct Raw Dataset & Populate ChromaDB
```powershell
python src/preprocessing.py
python src/rag.py
```

### 4. Run the Production Support Agent Standalone
```powershell
python src/agent.py
```

### 5. Run the Multi-Baseline Benchmark
```powershell
# Run full 150-sample evaluation (writes evals/results/eval_results.json and .csv)
python evals/run_eval.py

# Or run a fast subset evaluation (e.g. 25 samples)
python evals/run_eval.py --samples 25
```

### 6. Run Calibration & Re-Annotation Scoring
```powershell
# Score human vs. judge alignment from saved eval outputs
python evals/human_vs_judge.py --eval-file evals/results/eval_results.json

# Or run the built-in synthetic sanity check (N=10)
python evals/human_vs_judge.py

# Score real blind re-annotations (or omit --annotations for synthetic simulation)
python evals/blind_reannotation.py --annotations path/to/reannotations.json
```

---

## License & Attribution
Built on customer support dialogues from the Kaggle Twitter Customer Support (TWCS) dataset.
