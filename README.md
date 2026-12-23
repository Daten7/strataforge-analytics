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
  - **Zero Vendor Lock-In** — Download output `.csv`, Executive `.html` report, `.json` metrics, `.md` Model Card, reproducible `.py` pipeline code, the same code as a Jupyter notebook (`.ipynb`), the trained model with a scoring script, and a **Reproducibility Bundle** (`.zip`: the script plus the exact data it reads, pinned library versions, expected metrics and checksums).
  - **Accounts & Audit Log** — Sign-in required; anyone can create an account and start right away, administrators can disable or delete any account, and sign-ins, uploads, model runs and account changes are recorded.
- **Projects, Comparison & Tuning**
  - Save runs to named projects and return to them later; nothing is kept unless you save it.
  - Compare up to five runs side by side; the best score is marked only when the runs share the same data, target and test rows.
  - Tune regression and classification settings by random search, cross-validated on the training rows only.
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
  ├── Exporters also build the Reproducibility Bundle (.zip)
  ├── Accounts (app/auth.py)                 → Self-managed accounts (SQLite, scrypt hashes), sign-in throttling, reset codes, audit log
  ├── Email (app/mailer.py)                  → Optional SMTP: reset codes, address confirmation, security notices
  ├── Session Store (app/session_store.py)   → Per-sign-in datasets & runs in RAM (idle expiry; instant Purge Data; erased at sign-out)
  └── Project Store (app/projects.py)        → Runs people chose to save (SQLite + files), kept until they delete them; optional encryption (app/encryption.py)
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

Open your browser and go to **`http://localhost:8000`** *(use `localhost` or `127.0.0.1` on Windows rather than `0.0.0.0`)*. On the very first start, sign in with the one-time administrator password printed in the terminal (see [First Sign-In & Managing Accounts](#first-sign-in--managing-accounts)).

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

Open **`http://localhost:8000`** in your browser (or run `open http://localhost:8000` in another terminal tab). On the very first start, sign in with the one-time administrator password printed in the terminal (see [First Sign-In & Managing Accounts](#first-sign-in--managing-accounts)).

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

Open **`http://localhost:8000`** in your browser. On the very first start, sign in with the one-time administrator password printed in the terminal (see [First Sign-In & Managing Accounts](#first-sign-in--managing-accounts)).

---

## First Sign-In & Managing Accounts

StrataForge requires signing in. Anyone can **create their own account** from the sign-in screen and use it immediately; no approval is needed. Administrators manage accounts afterwards (disable, delete, reset passwords, change roles).

- **First start:** if no accounts exist, the server creates an administrator named `admin` with a random one-time password and prints it **once** in the terminal. Sign in with it at `http://localhost:8000`; you will be asked to choose your own password (at least 12 characters) before continuing. No default password is ever shipped.
- **Choosing the first administrator yourself:** set `STRATAFORGE_ADMIN_USERNAME` and `STRATAFORGE_ADMIN_PASSWORD` before the first start (used only while no account exists).
- **Self sign-up:** on the sign-in screen, choose **Create an account**. New accounts are ordinary users; only an administrator can make someone an administrator. To limit abuse, one network address can create at most 5 accounts per hour (`STRATAFORGE_SIGNUPS_PER_HOUR`). Set `STRATAFORGE_ALLOW_SIGNUP=0` to turn self sign-up off.
- **Adding people yourself:** in the app, open **Admin** (administrators only) and create an account. A one-time password is shown once; share it privately. The person must replace it at first sign-in, so administrators never know anyone's real password.
- **From the command line** (works while the server runs; changes apply immediately):
  ```bash
  python manage_users.py list
  python manage_users.py create j.smith            # prints a one-time password
  python manage_users.py create ops --admin
  python manage_users.py reset-password j.smith    # also how to recover a lost admin password
  python manage_users.py disable j.smith
  python manage_users.py audit --limit 100
  ```
- **Your profile:** select your name at the top right to change your username, email or password, pick a light or dark theme, or delete your account (each account change asks for your current password). The only active administrator must make someone else an administrator before deleting their account.
- **Email and forgotten passwords:** an email address is optional. Once confirmed with a mailed code, it can be used to sign in and to reset a forgotten password with a one-time code (valid 15 minutes, single use). This needs a mail server:

  | Variable | Meaning |
  | :--- | :--- |
  | `STRATAFORGE_SMTP_HOST` | SMTP server, e.g. `smtp.gmail.com`. Email is off until this is set |
  | `STRATAFORGE_SMTP_PORT` | Default `587` (`465` with `ssl`) |
  | `STRATAFORGE_SMTP_SECURITY` | `starttls` (default), `ssl`, or `none` (only for a relay on the same machine) |
  | `STRATAFORGE_SMTP_USERNAME`, `STRATAFORGE_SMTP_PASSWORD` | Mail account sign-in. Gmail needs an [app password](https://support.google.com/accounts/answer/185833), not your normal one. Never commit it |
  | `STRATAFORGE_MAIL_FROM` | Sender address (default: the SMTP username) |

  To try it without a mail server, set `STRATAFORGE_MAIL_CONSOLE=1`: messages, codes included, are printed in the server's terminal. Do not use that on a shared server. Without email, a forgotten password is reset by an administrator or with `manage_users.py`.
- Accounts and the audit log are stored in `data/strataforge_auth.db` (change with `STRATAFORGE_AUTH_DB`). The folder is git-ignored; back it up and keep it private.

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
- **Session & Memory Limits:** Optional environment variables tune sign-ins and the in-memory store: `STRATAFORGE_SESSION_TTL_MINUTES` (idle minutes before you are signed out and your data erased, default `120`), `STRATAFORGE_SESSION_MAX_HOURS` (sign-in lifetime even when active, default `12`), `STRATAFORGE_MAX_DATASETS` / `STRATAFORGE_MAX_RUNS` (kept per session, default `10` / `50`), `STRATAFORGE_MAX_SESSIONS` (default `100`), and `STRATAFORGE_MAX_STORE_MB` (total memory budget, default `2048`; least recently used data is evicted first).
- **Saved Projects:** Stored in `data/projects` (move it with `STRATAFORGE_PROJECTS_DIR`). Each account may save 500 MB (`STRATAFORGE_MAX_PROJECT_MB`), and all accounts together 10 GB (`STRATAFORGE_MAX_ALL_PROJECTS_MB`). Back this folder up together with the accounts database: projects belong to an account's internal id, so neither is useful without the other.
- **Encryption Key:** Runs saved with encryption use one server key, created on first use in `keys/projects.key` (never committed to git). **Back it up somewhere separate from `data/`: if it is lost, every encrypted run is lost.** On a real server, keep it off the data disk: set `STRATAFORGE_ENCRYPTION_KEY` from a secret manager (64 hexadecimal characters, e.g. from `python -c "import secrets; print(secrets.token_hex(32))"`), or point `STRATAFORGE_ENCRYPTION_KEY_FILE` to another location. Do not change the key once runs are encrypted.
- **Abuse & Resource Limits:** Each account may run 20 models and make 20 uploads per minute, with at most 2 model runs in progress (`STRATAFORGE_RUNS_PER_MINUTE`, `STRATAFORGE_UPLOADS_PER_MINUTE`, `STRATAFORGE_CONCURRENT_RUNS_PER_USER`), and hold 5 simultaneous sign-ins (`STRATAFORGE_MAX_SIGNINS_PER_USER`; the oldest is signed out). Uploads may unpack to at most 300 MB (`STRATAFORGE_MAX_UNPACKED_MB`) and 30 million cells (`STRATAFORGE_MAX_CELLS`); PDFs are limited to 1,000 pages (`STRATAFORGE_MAX_PDF_PAGES`) and `.py` scripts to 5 MB.
- **HTTPS & Reverse Proxies:** When the app is served over HTTPS by a reverse proxy, set `STRATAFORGE_SECURE_COOKIES=1` so the sign-in cookie is only ever sent over HTTPS. The proxy must pass the original `Host` (or `X-Forwarded-Host`) header, or browsers' sign-in and upload requests are refused as cross-site. Sign-in throttling uses the client address from `X-Forwarded-For` when the proxy runs on the same machine; for a proxy elsewhere, set uvicorn's `FORWARDED_ALLOW_IPS` to its address.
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
| `GET` | `/api/health` | Health check returning service status and version (no sign-in needed) |
| `POST` | `/api/auth/login` | Sign in with `{"username", "password"}`; sets the `sf_session` cookie |
| `POST` | `/api/auth/register` | Create your own account (`username`, `password`, optional `email`) and sign in straight away |
| `POST` | `/api/auth/forgot-password` | Email a one-time reset code (`identifier`: username or confirmed email); same answer whether or not the account exists |
| `POST` | `/api/auth/reset-password` | Set a new password with the code (`identifier`, `code`, `new_password`) |
| `GET` | `/api/account` | Your profile |
| `POST` | `/api/account/username`, `/api/account/email` | Change your username (`new_username`) or email (`email`, empty to remove); both need `current_password` |
| `POST` | `/api/account/email/confirm` | Confirm a new email with its `code` |
| `POST` | `/api/account/delete` | Delete your own account and its saved projects (`current_password`) |
| `POST` | `/api/auth/logout` | Sign out and erase the session's unsaved data |
| `GET` | `/api/auth/me` | The signed-in account |
| `POST` | `/api/auth/change-password` | Change your password (`current_password`, `new_password`) |
| `GET` | `/api/meta` | Platform brand metadata, supported/blocked formats, and built-in sample catalog |
| `GET` | `/api/catalog` | Full taxonomy of 11 classifications and 62 model specifications |
| `GET` | `/api/governance` | Terms, user rights & responsibilities, and peer-reviewed literature citations |
| `POST` | `/api/upload` | Upload and run 4-layer validation on a local dataset (optional `sheet_name`, `docx_mode`) |
| `POST` | `/api/datasets/{dataset_id}/reparse` | Switch Excel sheet, SQLite table, or Word `.docx` table/text extraction mode |
| `POST` | `/api/samples/{sample_id}` | Load and validate one of the 7 built-in sample datasets |
| `POST` | `/api/validate-model` | Evaluate per-model Data Contract compatibility and Leakage Guard alerts |
| `POST` | `/api/run` | Execute a validated model and return metrics, charts, Model Card, Leakage Audit, and Python code (`tune_trials`: 1–50 to tune the settings first) |
| `GET` | `/api/runs`, `/api/runs/{run_id}` | This sign-in's unsaved runs, or one of them |
| `GET` | `/api/datasets/{dataset_id}/table.csv` | The parsed (or, for documents, extracted) table exactly as the models see it |
| `GET` | `/api/runs/{run_id}/download/{fmt}` | Export run outputs (`fmt`: `csv`, `html`, `json`, `modelcard`, `python`, `notebook`, `model` for the trained model, or `bundle` for the reproducibility `.zip`) |
| `GET`, `POST` | `/api/projects` | List your projects, or create one (`name`) |
| `GET`, `POST`, `DELETE` | `/api/projects/{project_id}` | A project with its runs; rename it (`name`); delete it with everything in it |
| `POST` | `/api/projects/{project_id}/runs` | Save a run of this sign-in (`run_id`, optional `note`, `encrypt`: default `true`) |
| `GET`, `DELETE` | `/api/projects/{project_id}/runs/{run_id}` | A saved run's full results; delete it |
| `GET` | `/api/projects/{project_id}/runs/{run_id}/download/{fmt}` | The same exports as above, for a saved run |
| `POST` | `/api/projects/{project_id}/datasets/{dataset_id}/open` | Load a saved data file into the Workbench again |
| `DELETE` | `/api/session/purge` | Immediately erase the caller's in-memory datasets and unsaved runs (Right to Erasure); saved projects are kept |
| `GET`, `POST`, `DELETE` | `/api/admin/users…` | Administrators: list, create, reset password, enable/disable, change role, delete accounts |
| `GET` | `/api/admin/audit` | Administrators: recent audit events (`limit`, `username`) |

Every endpoint except `/api/health`, `/api/auth/login`, `/api/auth/register`, `/api/auth/forgot-password` and `/api/auth/reset-password` requires signing in. Unsaved datasets and runs belong to the sign-in that created them; projects belong to the account. API clients sign in first and then resend the `sf_session` cookie, for example:

```python
import requests
s = requests.Session()
s.post("http://localhost:8000/api/auth/login", json={"username": "j.smith", "password": "..."}).raise_for_status()
print(s.get("http://localhost:8000/api/catalog").json()["total_models"])
```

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

- **Ephemeral Unless Saved:** Datasets and model runs live in server RAM only, kept separately for each sign-in. One person cannot read, download, or purge another's data. Data is erased via **Purge Data** (`DELETE /api/session/purge`, which affects only your own data), when you sign out, after 2 hours of inactivity, or on server restart. Total memory use is capped (see *Session & Memory Limits* above).
- **Saved Projects:** Saving a run writes its data file, results, output table and trained model to the server's disk, readable only by its owner through the app. Users choose whether to encrypt each saved run (AES-256-GCM, on by default); project names, dates and sizes stay readable. Encryption protects backups and copies of the data folder, and stolen disks if the key is stored elsewhere. It does **not** hide data from whoever runs the server, because the app needs the key to open files for their owner. They are erased when the owner deletes the run or project, or when the account is deleted.
- **Trained Models:** Downloaded models are `joblib` files, which can run code when loaded. The server only writes them and never loads one. Only open model files from people you trust.
- **File-Size Limit:** Uploads are capped at **50 MB per file** (enforced both during upload buffering and Layer-1 validation).
- **Safe Script Inspection:** `.py` files are parsed exclusively via Python's static `ast` module — arbitrary code is never executed, and `.pkl`/`.pickle`/executable uploads are rejected upfront.
- **Network Binding:** `run.py` defaults to `HOST=127.0.0.1`, so only your own machine can reach it. Setting `HOST=0.0.0.0` exposes it to your network, and the server prints a warning on startup when you do.
- **Authentication & Accounts:** Every API call except the health check and sign-in requires an account, and anyone can create their own ordinary account (rate-limited per address; only administrators grant admin rights, and there is no default password). Passwords are stored as salted **scrypt** hashes. Sign-in errors are generic (they never reveal whether an account exists), and repeated failures are throttled per account name and per address. Sign-ins use a random server-side token in an HttpOnly, SameSite=Strict cookie, expire after 2 hours idle or 12 hours in total, and are rotated on password change. Disabling, deleting or resetting an account signs it out at once. Requests from other websites that try to change state are refused, and pages cannot be framed.
- **Self Sign-Up Safeguards:** New accounts are always ordinary users. One network address can create at most 5 accounts per hour, common or all-digit passwords are refused, and administrators can disable or delete any account at once (`STRATAFORGE_ALLOW_SIGNUP=0` turns sign-up off).
- **Resource Limits:** Request bodies are capped before they are read (about 51 MB for uploads, 1 MB elsewhere). Excel and Word files are checked for "decompression bombs" before parsing: anything that unpacks beyond 300 MB, or is compressed more than 100x, is refused, as are Parquet/Feather files holding more than 30 million cells and PDFs over 1,000 pages. File parsing runs off the main event loop, so one large upload does not stall other users. Model runs and uploads are rate-limited per account (see *Abuse & Resource Limits* above).
- **Browser Protections:** A Content Security Policy allows only the site's own scripts (so injected markup cannot run), blocks framing and plugins, and API responses are never cached. Strict-Transport-Security is sent when served over HTTPS.
- **Dependencies:** Minimum versions in `requirements.txt` exclude releases with published vulnerabilities in the libraries that handle untrusted input (`pypdf`, `python-multipart`, `starlette`, `pyarrow`, `lightgbm`). Re-check periodically with `pip install pip-audit && pip-audit -r requirements.txt`.
- **Audit Log:** Sign-ins (including failures), uploads (file name and size), model runs, purges and account changes are recorded with account, time and address, so misuse can be traced. File contents are never logged. Administrators can review it under **Admin** or with `python manage_users.py audit`.
- **Exposing It Beyond Your Machine:** Passwords travel with each sign-in, so serve the app over **HTTPS** (a reverse proxy such as Caddy or nginx) whenever it is reachable from other machines, and set `STRATAFORGE_SECURE_COOKIES=1`.
- **Reproducibility Bundle:** For every run you can download a `.zip` holding `pipeline.py`, the exact data it reads, `requirements.txt` pinned to the library versions the platform used, `expected_results.json` and `SHA256SUMS`. Tabular files are included byte-for-byte. For `.docx`, `.pdf` and `.py` sources the script reads the table StrataForge extracted, so it is included as `extracted_table.csv` (with the original document alongside), and the script runs with no manual steps. For unsaved runs it is built from data still in memory, so download it before purging or signing out.
- **Forecast Intervals:** All 95% forecast intervals are genuine prediction intervals. ARIMA and SARIMA use statsmodels' analytic intervals; Holt-Winters simulates 1,000 future paths from the fitted model; Lag-Feature ML refits from up to 8 past forecast origins and sizes each step's interval from the errors actually observed at that step (Student-t multiplier). The method used is shown with every forecast.

## Documentation & Project Structure

- **[`docs/LITERATURE_REVIEW_AND_GOVERNANCE.md`](docs/LITERATURE_REVIEW_AND_GOVERNANCE.md)** — Peer-reviewed literature foundation (Data Cascades, Leakage Guard, Schema Validation, Model Cards, Datasheets) and legal/regulatory governance rationale.
- **In-App Documentation & Governance** — Once running at `http://localhost:8000`, open the **Docs**, **Models**, and **Terms & Rights** tabs in the web interface for interactive plain-language guides.

```text
strataforge-analytics/
├── app/                   # FastAPI backend, 4-layer validator, 62-model engine, exports & governance
├── static/                # Zero-build frontend UI, HiDPI Canvas charts, and in-app documentation
├── docs/                  # Research literature review & governance documentation
├── tests/                 # End-to-end automated test suite (pytest)
├── pyproject.toml         # PEP 621 project metadata, Python constraint & pytest config
├── requirements.txt       # Pinned minimum Python dependencies
├── LICENSE                # MIT License
├── manage_users.py        # Account administration from the command line
└── run.py                 # Local server entry point (HOST / PORT configurable)
```

## License

Released under the [MIT License](LICENSE).
