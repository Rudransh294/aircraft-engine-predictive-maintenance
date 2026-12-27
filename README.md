<div align="center">

<img src="docs/media/banner.svg" alt="AeroEngine AI — Aircraft Engine Predictive Maintenance" width="900" />

# AeroEngine AI

**Uncertainty-aware engine health prediction meets evidence-grounded maintenance intelligence.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![FAISS](https://img.shields.io/badge/Retrieval-FAISS%20%2B%20BM25-2563eb) ![Gemini](https://img.shields.io/badge/LLM-Gemini-6366f1) ![Dataset](https://img.shields.io/badge/NASA-C--MAPSS-475569)

[Overview](#overview) · [Demo](#system-preview) · [Architecture](#architecture) · [Benchmarks](#evaluation) · [Quick start](#local-setup)

</div>

## Overview

Research prototype combining time-series deep learning with evidence-grounded maintenance assistance. It estimates Remaining Useful Life (RUL) from turbofan sensor telemetry and uses hybrid retrieval and Gemini to explain predictions and answer maintenance questions.

## System preview

<div align="center">
<img src="docs/media/workflow.gif" alt="Animated illustration of engine telemetry analysis and maintenance retrieval" width="900" />
</div>

*Animated workflow illustration, not a recording of the running application or live inference. A hosted interactive demo is not currently available.*

## At a glance

| 13.62 cycles | 10.23 cycles | 90.46% | 99.63% |
|:---:|:---:|:---:|:---:|
| Ensemble RMSE | Ensemble MAE | Reported RAG correctness | Reported RAG faithfulness |

See [evaluation](#evaluation) for test scope, independent validation and caveats.

## Architecture

```mermaid
flowchart TD
    A[Web interface] --> B{Engine telemetry?}
    B -->|Yes| C[Sensor mapping and validation]
    C --> D[TCN ensemble: 40 and 60 cycles]
    D --> E[RUL, uncertainty, OOD checks and sensor explanations]
    E --> F[Maintenance query builder]
    B -->|No| G[Maintenance query]
    F --> H[Hybrid retrieval]
    G --> H
    H --> I[FAISS and BM25]
    I --> J[Reciprocal Rank Fusion]
    J --> K[Cross-encoder reranking]
    K --> L[Gemini and citation validation]
    L --> M[Response]
    M --> N[Conversation memory and reviewed feedback]
```

## Technical highlights

- PyTorch TCN with causal dilated convolutions, residual blocks, temporal attention and multi-window inference.
- NASA C-MAPSS FD001, 125-cycle capped RUL evaluation, conformal intervals and distribution checks.
- Dense BAAI/bge-base-en-v1.5 embeddings with FAISS and sparse BM25 retrieval; weighted RRF (k=60, equal weights), 20 fused candidates and cross-encoder/ms-marco-MiniLM-L-6-v2 reranking to 8 evidence chunks.
- Gemini answer generation, citation validation, PDF attachments, SQLite conversation memory and controlled feedback review. Feedback does not imply automatic retraining.

## Evaluation

Saved FD001 test predictions (100 engines); RMSE and MAE calculated from the supplied error columns, in cycles:

| Model / target | RMSE | MAE |
|---|---:|---:|
| Single TCN v2, capped | 13.94 | 10.37 |
| Multi-window ensemble, capped | 13.62 | 10.23 |
| Multi-window ensemble, uncapped | 14.97 | 11.30 |

The saved calibration report records 87% empirical coverage for standard nominal 90% intervals and 94% for standard nominal 95% intervals. Coverage varies by degradation stage.

The active retrieval configuration records a combined knowledge base of 1,932 chunks (1,599 FAA and 333 predictive-maintenance chunks). Reported regression results on 54 answerable questions: 90.46% correctness, 90.74% completeness and 99.63% faithfulness. Independent validation on 13 answerable questions reports 75.38% correctness and 100% faithfulness. These are historical configuration-reported metrics, not independently reproduced results; the original evaluation question sets are not supplied.

## Repository layout

| Directory | Responsibility |
|---|---|
| `tcn_optimized/` | Model architecture, inference, weights, calibration and saved predictions |
| `tcn_rag_integration/` | Input validation, OOD detection, explanations and orchestration |
| `rag_improved/` | Retrieval, Gemini, citation validation and Flask UI |
| `conversation_memory/` | Conversation persistence and document attachments |
| `self_learning/` | Reviewed feedback, correction memory and model version management |
| `docs/` | File guide and asset setup |

See [the detailed file guide](docs/file-guide.md) for individual modules.

## Local setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

The supplied requirements describe a Python 3.13 / macOS Apple Silicon environment. Dependency versions are minimum bounds, not a reproducible lockfile. Set your Gemini API key and a strong unique admin token in `.env`. Restore the knowledge-base assets using [the asset guide](docs/assets.md) before launching:

```bash
python rag_improved/web_chat.py
```

Open http://127.0.0.1:5050. First use may download embedding and reranking models. The sample engine CSV is in `tcn_rag_integration/`. Dataset-dependent features require separately obtained NASA C-MAPSS FD001 files and a local `DATA_DIR` setting in `tcn_optimized/tcn_core.py`.

## Limitations and responsible use

This is an academic research prototype, not certified maintenance or airworthiness software. FD001 results do not establish performance on real aircraft or other operating regimes. Do not use predictions or generated answers as maintenance authorization. The app is intended for local use; its admin authentication and upload handling require security review before network deployment. Model checkpoints and pickle files must only be loaded from trusted sources.

## Acknowledgements and licensing

NASA C-MAPSS; FAA Aviation Maintenance Technician Handbook – Powerplant (FAA-H-8083-32B); Remadna (2022–2023), *Deep Learning for Predictive Maintenance* (as identified in the supplied chunk metadata); and the upstream open-source libraries and models. No repository-wide license is asserted pending contributor and third-party rights review.
