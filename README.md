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
- **Custom Host & Port:** By default, `run.py` binds to `HOST=0.0.0.0` and `PORT=8000`. Override them if port `8000` is busy or if you want to restrict access strictly to localhost (`127.0.0.1`):
  - **Windows (PowerShell):**
    ```powershell
    $env:HOST="127.0.0.1"; $env:PORT="8080"; python run.py
    ```
  - **Windows (Command Prompt):**
    ```cmd
    set "HOST=127.0.0.1" && set "PORT=8080" && python run.py
    ```
  - **macOS / Linux:**
    ```bash
    HOST=127.0.0.1 PORT=8080 python run.py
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
| **Windows** | Windows Defender Firewall prompt on startup | Start with `$env:HOST="127.0.0.1"; python run.py` so the server only listens on your local machine. |
| **macOS** | `XGBoostError` or `OSError: Library not loaded: libomp.dylib` | Install OpenMP via Homebrew: `brew install libomp`. |
| **Linux** | `ensurepip is not available` when creating `.venv` | On Ubuntu/Debian, install the venv module: `sudo apt install -y python3-venv`. |
| **Linux** | `libgomp.so.1: cannot open shared object file` | Install OpenMP (`libgomp1` on Ubuntu/Debian, `libgomp` on Fedora/RHEL, `gcc-libs` on Arch). |
| **All OS** | `Address already in use` on port `8000` | Start the server on a different port (see [Everyday Usage & Configuration](#everyday-usage--configuration)). |

## Documentation & Project Structure

- **[`docs/LITERATURE_REVIEW_AND_GOVERNANCE.md`](docs/LITERATURE_REVIEW_AND_GOVERNANCE.md)** — Peer-reviewed literature foundation (Data Cascades, Leakage Guard, Schema Validation, Model Cards, Datasheets) and legal/regulatory governance rationale.
- **In-App Documentation & Governance** — Once running at `http://localhost:8000`, open the **Documentation**, **Model Taxonomy**, and **Terms & Rights** tabs in the web interface for interactive plain-language guides.

```text
strataforge-analytics/
├── app/                   # FastAPI backend, 4-layer validator, 62-model engine, exports & governance
├── static/                # Frontend web UI, charts, and in-app plain-language documentation
├── docs/                  # Research literature review & governance documentation
├── tests/                 # End-to-end automated test suite (pytest)
├── requirements.txt       # Python dependencies
└── run.py                 # Local server entry point (HOST / PORT configurable)
```
