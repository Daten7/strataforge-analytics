# StrataForge

A research-grounded, leakage-guarded data science platform where users upload local datasets, automatically validate both file format and internal content, explore compatibility across **11 classifications and 62 executable data models**, run transparent models with interactive diagnostics, and download reproducible outputs.

## Key Capabilities

- **4-Layer Universal File & Content Validator**
  - Verifies extensions **and** binary signatures/magic bytes (`.csv`, `.tsv`, `.xlsx`, `.xls`, `.json`, `.jsonl`, `.parquet`, `.feather`, `.docx`, `.pdf`, `.txt`, `.md`, `.py` pandas scripts, `.sqlite`).
  - Blocks spoofed files, corrupted archives, and unsafe `.pkl` deserialization exploits.
  - Safely inspects Python/pandas (`.py`) files via static AST parsing (zero arbitrary code execution) and extracts inline `pd.DataFrame({...})` literals.
  - Evaluates **Global Model Eligibility** (*"Can this file be applied to any model at all?"*) and **Per-Model Data Contracts** (*"Can this file be applied to the selected model?"*).
- **11 Scientific Classifications · 62 Executable Models**
  1. Supervised Learning — Regression (13 models)
  2. Supervised Learning — Classification (12 models)
  3. Unsupervised Learning — Clustering & Segmentation (6 models)
  4. Dimensionality Reduction & Manifold Learning (5 models)
  5. Anomaly & Outlier Detection (4 models)
  6. Time Series Analysis & Forecasting (5 models)
  7. Statistical Modeling, Hypothesis Testing & Econometrics (6 models)
  8. Natural Language Processing (NLP) & Text Analytics (5 models)
  9. Association Rules & Market Basket Analysis (2 models)
  10. Survival Analysis & Reliability Modeling (2 models)
  11. AutoML & Multi-Model Benchmark Arenas (2 arenas)
- **Research-Backed Safeguards**
  - **Data Cascade Audit** (*Sambasivan et al., ACM CHI 2021*) — Data Readiness Score (0–100), missingness, zero-variance, duplicate, and ID column checks.
  - **Leakage Guard Engine** (*Kapoor & Narayanan, Patterns 2023*) — Train-only preprocessing pipelines, chronological time-series splits, target-leakage alerts, and Leakage Audits.
  - **Automated Transparency** — Standardized **Model Cards** (*Mitchell et al., FAT\* 2019*) and **Dataset Datasheets** (*Gebru et al., CACM 2021*).
  - **Zero Vendor Lock-In** — Download output `.csv`, Executive `.html` report, `.json` metrics, `.md` Model Card, and reproducible `.py` pipeline code.
- **Onboarding, Plain-Language Docs & Legal Governance**
  - Interactive 4-step First-Visit Quick Guide.
  - Simple & Advanced plain-language Documentation.
  - Built-in Terms & Conditions, User Rights & Responsibilities, PII Scanner, AI Disclaimers, and one-click Session Data Purge.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Then open `http://localhost:8000`.

## Running Tests

```bash
pytest -v
```
