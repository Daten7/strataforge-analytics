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

## Technology Stack

StrataForge is intentionally built with a lightweight, zero-build-step frontend and a scientific Python backend:

| Layer | Technologies Used | Purpose |
| --- | --- | --- |
| **Backend & Web API** | Python 3.10+, **FastAPI**, **Uvicorn** (ASGI), **Pydantic**, `python-multipart` | REST API, static UI hosting, request schema validation, multipart uploads, OpenAPI docs (`/docs`) |
| **Frontend & UI** | **HTML5**, **CSS3** (custom design tokens), **Vanilla JavaScript (ES6+)** | Zero-bundler single-page workbench (no Node.js / React / build step required) |
| **Data Visualization** | Custom HiDPI **HTML5 Canvas** engine (`static/js/charts.js`) | Zero-dependency diagnostic charts (scatter, residual, ROC, confusion matrix, heatmaps, bar, multi-line, forecast) |
| **Typography** | Google Fonts (`Newsreader`, `Plus Jakarta Sans`, `IBM Plex Mono`) with system fallbacks | Editorial scientific UI styling |
| **Data Ingestion & Parsing** | `pandas`, `numpy`, `pyarrow`, `openpyxl`, `xlrd`, `python-docx`, `pypdf`, `chardet`, stdlib `sqlite3` / `ast` / `zipfile` | 4-layer binary signature verification, multi-format parsing, encoding detection, static Python AST extraction |
| **ML, Statistics & Modeling** | `scikit-learn`, `xgboost`, `lightgbm`, `statsmodels`, `scipy`, `lifelines`, `mlxtend` | 62 executable models across 11 scientific classifications inside leak-free pipelines |
| **Testing & Packaging** | `pytest`, `httpx` (via FastAPI `TestClient`), PEP 621 `pyproject.toml`, `requirements.txt` | Automated end-to-end API, validation, and model execution test suite |

## Architecture & Data Flow

```text
Browser UI (HTML5 / CSS3 / Vanilla JS / Canvas Charts)
        │  HTTP JSON & multipart/form-data
        ▼
FastAPI Server (app/main.py, served by Uvicorn via run.py)
  ├── 4-Layer Validator (app/validator.py)   → Magic bytes, parsing, PII/Data Cascade audit, Data Contracts
  ├── Model Catalog (app/models_catalog.py)  → 11 classifications, 62 model specs & preconditions
  ├── Execution Engine (app/engine.py)       → Train-only pipelines, chronological splits, Model Cards, Python export
  ├── Exporters (app/exports.py)             → CSV, HTML executive report, JSON, Markdown Model Card, Python script
  └── Session Store (app/session_store.py)   → Per-browser datasets & runs in RAM (zero external DB; idle expiry; instant Purge Data)
```

## Prerequisites

- **Python 3.10+** (*Python 3.10–3.12 recommended* so scientific packages such as `scipy`, `pyarrow`, `xgboost`, and `lightgbm` install from prebuilt wheels without compiling from source).
- **Git** *(optional — direct ZIP download steps are provided below for each OS)*.
- A modern web browser (Chrome, Edge, Firefox, or Safari).

---

## Quick Start

Choose your operating system for step-by-step download and setup instructions:

- [Windows](#windows)
- [macOS](#macos)
- [Linux](#linux)

### Windows

> Works on **Windows 10 / 11** using **PowerShell** (recommended) or **Command Prompt (`cmd.exe`)**.

#### 1. Install Prerequisites

Install Python 3.12 (and optionally Git) via **winget** in PowerShell:

```powershell
winget install Python.Python.3.12
winget install Git.Git
```

*(Alternatively, download the official installer from [python.org/downloads/windows](https://www.python.org/downloads/windows/) and make sure to check **"Add python.exe to PATH"** during installation. Restart your terminal afterward.)*

#### 2. Download StrataForge

**Option A — Clone with Git:**

```powershell
git clone https://github.com/Daten7/strataforge-analytics.git
cd strataforge-analytics
```

**Option B — Download ZIP (no Git required):**

```powershell
Invoke-WebRequest -Uri "https://github.com/Daten7/strataforge-analytics/archive/refs/heads/main.zip" -OutFile "strataforge.zip"
Expand-Archive -Path "strataforge.zip" -DestinationPath "."
cd strataforge-analytics-main
```

*(Or download the ZIP directly from [GitHub](https://github.com/Daten7/strataforge-analytics/archive/refs/heads/main.zip), right-click → **Extract All...**, and open PowerShell or Command Prompt inside the extracted folder.)*

#### 3. Create a Virtual Environment, Install Dependencies & Run

**Using PowerShell (Recommended):**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python run.py
```

> **PowerShell Execution Policy Note:** If `Activate.ps1` fails with *"running scripts is disabled on this system"*, allow scripts for your current terminal session only and activate again:
>
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> .\.venv\Scripts\Activate.ps1
> ```

**Using Command Prompt (`cmd.exe`):**

```cmd
py -3 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python run.py
```

#### 4. Open StrataForge

Open your browser and go to **`http://localhost:8000`** *(use `localhost` or `127.0.0.1` on Windows rather than `0.0.0.0`)*.

---

### macOS

> Works on both **Apple Silicon (M1/M2/M3/M4)** and **Intel** Macs.

#### 1. Install Prerequisites

Using [Homebrew](https://brew.sh/) (recommended):

```bash
brew install python@3.12 git libomp
```

> **Why `libomp`?** `xgboost` and `lightgbm` depend on the OpenMP runtime (`libomp.dylib`) on macOS. Installing `libomp` upfront prevents import errors when running tree-based models.
>
> *(If you prefer the [python.org macOS installer](https://www.python.org/downloads/macos/) instead of Homebrew Python, also install Xcode Command Line Tools with `xcode-select --install` and install `libomp` via Homebrew if XGBoost/LightGBM reports a missing `libomp.dylib`.)*

#### 2. Download StrataForge

**Option A — Clone with Git:**

```bash
git clone https://github.com/Daten7/strataforge-analytics.git
cd strataforge-analytics
```

**Option B — Download ZIP (no Git required):**

```bash
curl -L https://github.com/Daten7/strataforge-analytics/archive/refs/heads/main.zip -o strataforge.zip
unzip strataforge.zip
cd strataforge-analytics-main
```

#### 3. Create a Virtual Environment, Install Dependencies & Run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python run.py
```

*(If your default `python3 --version` is already 3.10+, you can use `python3 -m venv .venv` instead of `python3.12`.)*

#### 4. Open StrataForge

Open **`http://localhost:8000`** in your browser (or run `open http://localhost:8000` in another terminal tab).

---

### Linux

> Covers **Ubuntu/Debian**, **Fedora/RHEL**, and **Arch Linux**.

#### 1. Install Prerequisites

Install Python, `venv`, `pip`, Git, and OpenMP runtime (`libgomp`, used by `xgboost`/`lightgbm`) for your distribution:

**Ubuntu / Debian:**

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git curl unzip libgomp1
```

**Fedora / RHEL / CentOS:**

```bash
sudo dnf install -y python3 python3-pip git curl unzip libgomp
```

**Arch Linux:**

```bash
sudo pacman -S --needed python python-pip git curl unzip gcc-libs
```

#### 2. Download StrataForge

**Option A — Clone with Git:**

```bash
git clone https://github.com/Daten7/strataforge-analytics.git
cd strataforge-analytics
```

**Option B — Download ZIP (no Git required):**

```bash
curl -L https://github.com/Daten7/strataforge-analytics/archive/refs/heads/main.zip -o strataforge.zip
unzip strataforge.zip
cd strataforge-analytics-main
```

#### 3. Create a Virtual Environment, Install Dependencies & Run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python run.py
```

#### 4. Open StrataForge

Open **`http://localhost:8000`** in your browser.

---

## Everyday Usage & Configuration

- **Stop the server:** Press `Ctrl + C` in the terminal.
- **Exit the virtual environment:** Run `deactivate`.
- **Restart later:** You do not need to reinstall packages. Just navigate into the project folder, reactivate `.venv`, and run `python run.py`.
- **Interactive API Docs & Health Check:** While running, FastAPI exposes interactive Swagger UI at `http://localhost:8000/docs` and a health check at `http://localhost:8000/api/health`.
- **Custom Host & Port:** By default, `run.py` listens only on your own machine (`HOST=127.0.0.1`) on `PORT=8000`. Change the port if `8000` is busy, or set `HOST=0.0.0.0` to deliberately share the app on your network (see [Security, Privacy & Known Limitations](#security-privacy--known-limitations) first):
  - **Windows (PowerShell):**
    ```powershell
    $env:PORT="8080"; python run.py
    ```
  - **Windows (Command Prompt):**
    ```cmd
    set "PORT=8080" && python run.py
    ```
  - **macOS / Linux:**
    ```bash
    PORT=8080 python run.py
    ```
- **Session & Memory Limits:** Optional environment variables tune the in-memory store: `STRATAFORGE_SESSION_TTL_MINUTES` (idle minutes before a session is erased, default `120`), `STRATAFORGE_MAX_DATASETS` / `STRATAFORGE_MAX_RUNS` (kept per session, default `10` / `50`), `STRATAFORGE_MAX_SESSIONS` (default `100`), and `STRATAFORGE_MAX_STORE_MB` (total memory budget, default `2048`; least recently used data is evicted first).
- **Cross-Origin Access:** The bundled UI needs no CORS. To let a web app on another origin call the API, list its origins in `STRATAFORGE_CORS_ORIGINS` (comma-separated).

## Supported Formats & Built-in Sample Datasets

- **Supported Formats (17 extensions):** `.csv`, `.tsv`, `.xlsx`, `.xlsm`, `.xls`, `.json`, `.jsonl`, `.ndjson`, `.parquet`, `.feather`, `.docx` *(table or text-corpus extraction)*, `.pdf`, `.txt`, `.md`, `.py` *(safe static AST extraction of inline `pd.DataFrame({...})`)*, `.sqlite`, `.db`.
- **Explicitly Blocked Formats (security):** `.pkl`, `.pickle`, `.exe`, `.sh`, `.bat`, `.dll`, `.zip` *(extract archives before uploading individual files)*.
- **Built-in Sample Datasets (7):**
  1. `housing_regression` — Urban Housing Market (`.csv`)
  2. `customer_churn` — Telecom Customer Churn (`.csv`)
  3. `retail_timeseries` — Monthly Retail Revenue (`.csv`)
  4. `research_abstracts_nlp` — Scientific Abstracts Corpus (`.csv`)
  5. `market_basket` — Grocery Market Baskets (`.csv`)
  6. `clinical_survival` — Clinical Retention & Survival (`.csv`)
  7. `pandas_script_sample` — Python Pandas DataFrame Script (`.py`)

## REST API Reference

Interactive OpenAPI documentation is available at `http://localhost:8000/docs` while running.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Health check returning service status and version |
| `GET` | `/api/meta` | Platform brand metadata, supported/blocked formats, and built-in sample catalog |
| `GET` | `/api/catalog` | Full taxonomy of 11 classifications and 62 model specifications |
| `GET` | `/api/governance` | Terms, user rights & responsibilities, and peer-reviewed literature citations |
| `POST` | `/api/upload` | Upload and run 4-layer validation on a local dataset (optional `sheet_name`, `docx_mode`) |
| `POST` | `/api/datasets/{dataset_id}/reparse` | Switch Excel sheet, SQLite table, or Word `.docx` table/text extraction mode |
| `POST` | `/api/samples/{sample_id}` | Load and validate one of the 7 built-in sample datasets |
| `POST` | `/api/validate-model` | Evaluate per-model Data Contract compatibility and Leakage Guard alerts |
| `POST` | `/api/run` | Execute a validated model and return metrics, charts, Model Card, Leakage Audit, and Python code |
| `GET` | `/api/runs/{run_id}/download/{fmt}` | Export run outputs (`fmt`: `csv`, `html`, `json`, `modelcard`, or `python`) |
| `DELETE` | `/api/session/purge` | Immediately erase the caller's in-memory datasets and model runs (Right to Erasure) |

Datasets and runs belong to the browser session that created them, identified by the `sf_session` cookie the server sets on first visit. API clients other than a browser must keep and resend that cookie (e.g. `requests.Session()` or `curl -c/-b`).

## Running Tests

Make sure your virtual environment is activated, then run:

```bash
pytest -v
```

Or invoke `pytest` directly from the virtual environment without activating:

- **Windows:** `.\.venv\Scripts\pytest -v`
- **macOS / Linux:** `./.venv/bin/pytest -v`

## Troubleshooting

| Operating System | Issue | Fix |
| --- | --- | --- |
| **Windows** | `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in PowerShell, then re-run `.\.venv\Scripts\Activate.ps1`. |
| **Windows** | `'python' is not recognized` | Use `py -3` instead of `python`, or re-run the Python installer with **"Add python.exe to PATH"** checked and reopen your terminal. |
| **Windows** | Windows Defender Firewall prompt on startup | Only happens with `HOST=0.0.0.0`; the default (`127.0.0.1`) listens on your local machine only. |
| **macOS** | `XGBoostError` or `OSError: Library not loaded: libomp.dylib` | Install OpenMP via Homebrew: `brew install libomp`. |
| **Linux** | `ensurepip is not available` when creating `.venv` | On Ubuntu/Debian, install the venv module: `sudo apt install -y python3-venv`. |
| **Linux** | `libgomp.so.1: cannot open shared object file` | Install OpenMP (`libgomp1` on Ubuntu/Debian, `libgomp` on Fedora/RHEL, `gcc-libs` on Arch). |
| **All OS** | `Address already in use` on port `8000` | Start the server on a different port (see [Everyday Usage & Configuration](#everyday-usage--configuration)). |

## Security, Privacy & Known Limitations

- **Ephemeral, Per-Session Storage:** Datasets and model runs live strictly in server RAM, kept separately for each browser session (HttpOnly, SameSite=Lax `sf_session` cookie). One visitor cannot read, download, or purge another's data. Data is erased via **Purge Data** (`DELETE /api/session/purge`, which affects only your own session), after 2 hours of inactivity, or on server restart. Total memory use is capped (see *Session & Memory Limits* above).
- **File-Size Limit:** Uploads are capped at **50 MB per file** (enforced both during upload buffering and Layer-1 validation).
- **Safe Script Inspection:** `.py` files are parsed exclusively via Python's static `ast` module — arbitrary code is never executed, and `.pkl`/`.pickle`/executable uploads are rejected upfront.
- **Network Binding:** `run.py` defaults to `HOST=127.0.0.1`, so only your own machine can reach it. Setting `HOST=0.0.0.0` exposes it to your network, and the server prints a warning on startup when you do.
- **No Built-In Authentication:** Session isolation keeps visitors' data apart, but anyone who can reach the server can use it. Put an authenticating reverse proxy in front of it before deploying to shared infrastructure.
- **Forecast Intervals:** All 95% forecast intervals are genuine prediction intervals. ARIMA and SARIMA use statsmodels' analytic intervals; Holt-Winters simulates 1,000 future paths from the fitted model; Lag-Feature ML refits from up to 8 past forecast origins and sizes each step's interval from the errors actually observed at that step (Student-t multiplier). The method used is shown with every forecast.

## Documentation & Project Structure

- **[`docs/LITERATURE_REVIEW_AND_GOVERNANCE.md`](docs/LITERATURE_REVIEW_AND_GOVERNANCE.md)** — Peer-reviewed literature foundation (Data Cascades, Leakage Guard, Schema Validation, Model Cards, Datasheets) and legal/regulatory governance rationale.
- **In-App Documentation & Governance** — Once running at `http://localhost:8000`, open the **Documentation**, **Model Taxonomy**, and **Terms & Rights** tabs in the web interface for interactive plain-language guides.

```text
strataforge-analytics/
├── app/                   # FastAPI backend, 4-layer validator, 62-model engine, exports & governance
├── static/                # Zero-build frontend UI, HiDPI Canvas charts, and in-app documentation
├── docs/                  # Research literature review & governance documentation
├── tests/                 # End-to-end automated test suite (pytest)
├── pyproject.toml         # PEP 621 project metadata, Python constraint & pytest config
├── requirements.txt       # Pinned minimum Python dependencies
├── LICENSE                # MIT License
└── run.py                 # Local server entry point (HOST / PORT configurable)
```

## License

Released under the [MIT License](LICENSE).
