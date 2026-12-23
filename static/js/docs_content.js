/**
 * Plain-language documentation covering simple first-time workflows and complex scientific modeling.
 */
window.renderDocumentation = function renderDocumentation(container) {
  container.innerHTML = `
    <nav class="docs-toc" aria-label="Documentation table of contents">
      <h3>Contents</h3>
      <a href="#doc-quickstart">1. Quickstart (Simple Tasks)</a>
      <a href="#doc-formats">2. Supported Files &amp; Validation</a>
      <a href="#doc-choosing">3. Choosing a Data Model</a>
      <a href="#doc-advanced">4. Advanced Workflows</a>
      <a href="#doc-leakage">5. Leakage Guard &amp; Data Cascades</a>
      <a href="#doc-exports">6. Exporting Results &amp; Code</a>
      <a href="#doc-troubleshooting">7. Fixing Common Errors</a>
      <a href="#doc-stack">8. Technology Stack &amp; System Limits</a>
    </nav>

    <article class="docs-article">
      <h2 id="doc-quickstart">1. Quickstart: Simple Tasks in 4 Steps</h2>
      <p>If this is your first time using the platform, you can go from raw file to downloadable insights in under two minutes — no coding required:</p>
      <ol>
        <li><strong>Input Your Data:</strong> On the <em>Workbench</em> tab, click <strong>Select File from Computer</strong> (or drag a file into the drop zone). Want to practice first? Click any built-in sample dataset on the right.</li>
        <li><strong>Check the Validation Report:</strong> Immediately after upload, the platform runs a 4-layer inspection and tells you whether your file is valid, scores its <em>Data Readiness (0–100)</em>, scans for private personal data (PII), and shows how many of the 62 models can run on it.</li>
        <li><strong>Pick a Model &amp; Configure:</strong> Filter models by classification or select <em>Compatible Only</em>. Click a model to verify its Data Contract, confirm the target/date/text column if needed, and click <strong>Validate &amp; Apply Model</strong>.</li>
        <li><strong>Inspect &amp; Download:</strong> Review the plain-English summary, diagnostic charts, and prediction table. Click any export button to download the output <code>.csv</code>, executive <code>.html</code> report, metrics <code>.json</code>, standardized Model Card <code>.md</code>, reproducible Python script <code>.py</code>, or the <strong>Reproducibility Bundle</strong> <code>.zip</code> (script plus data, ready to run).</li>
      </ol>

      <h2 id="doc-formats">2. Supported File Formats &amp; How Validation Works</h2>
      <p>Unlike basic tools that only check a file's extension, this platform validates <strong>both the extension and the actual content inside the file</strong> across four layers:</p>
      <ul>
        <li><strong>Layer 1 — Extension &amp; Binary Signature:</strong> Verifies magic bytes so corrupted files, renamed executables, or binary files disguised as <code>.csv</code> are rejected safely. Unsafe Python <code>.pkl</code>/<code>.pickle</code> files are blocked to prevent arbitrary code execution.</li>
        <li><strong>Layer 2 — Structure &amp; Language Extraction:</strong>
          <ul>
            <li><strong>Tabular files</strong> (<code>.csv</code>, <code>.tsv</code>, <code>.xlsx</code>, <code>.xls</code>, <code>.json</code>, <code>.jsonl</code>, <code>.parquet</code>, <code>.feather</code>, <code>.sqlite</code>): Auto-detects encoding and delimiters, lists multi-sheet Excel tabs or SQLite tables, and verifies non-empty rows.</li>
            <li><strong>Word &amp; Document files</strong> (<code>.docx</code>, <code>.pdf</code>, <code>.txt</code>, <code>.md</code>): For <code>.docx</code>, automatically detects structured tables (for tabular modeling) <em>or</em> extracts paragraphs as a text corpus (for NLP) — and lets you toggle between modes!</li>
            <li><strong>Python / Pandas Scripts</strong> (<code>.py</code>): Inspected safely using Python's static Abstract Syntax Tree (<code>ast</code>) with zero arbitrary code execution. Inline literal <code>pd.DataFrame({...})</code> definitions are extracted directly into runnable tables; scripts referencing external files receive clear instructions to upload the data file.</li>
          </ul>
        </li>
        <li><strong>Layer 3 — Data Quality, Leakage &amp; PII Audit:</strong> Flags high missingness, zero-variance constant columns, duplicate rows, ID-like columns, and suspected Personal Identifiable Information (emails, phones, IDs).</li>
        <li><strong>Layer 4 — Global &amp; Per-Model Compatibility:</strong> Checks upfront whether your file can be applied to <em>any</em> model at all, and checks every Data Contract rule of your chosen model before running.</li>
      </ul>

      <h2 id="doc-choosing">3. Plain-English Model Selection Guide (11 Classifications)</h2>
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>Your Goal</th>
              <th>Classification</th>
              <th>What Your Data Needs</th>
              <th>Recommended Starter Model</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Predict a continuous number (price, sales, score)</td>
              <td><strong>Regression</strong></td>
              <td>Tabular data + 1 numeric target column</td>
              <td>Linear Regression or Random Forest Regressor</td>
            </tr>
            <tr>
              <td>Predict a category (Yes/No, churn, class)</td>
              <td><strong>Classification</strong></td>
              <td>Tabular data + 1 categorical target (2–25 classes)</td>
              <td>Logistic Regression or Random Forest Classifier</td>
            </tr>
            <tr>
              <td>Group similar records without labels</td>
              <td><strong>Clustering</strong></td>
              <td>2+ numeric columns (no target required)</td>
              <td>K-Means or DBSCAN</td>
            </tr>
            <tr>
              <td>Compress many columns into 2D/components</td>
              <td><strong>Dimensionality Reduction</strong></td>
              <td>2+ numeric columns (NMF requires values &ge; 0)</td>
              <td>PCA or t-SNE</td>
            </tr>
            <tr>
              <td>Spot unusual, extreme, or fraudulent rows</td>
              <td><strong>Anomaly Detection</strong></td>
              <td>1+ numeric columns</td>
              <td>Isolation Forest</td>
            </tr>
            <tr>
              <td>Forecast future dates or inspect seasonality</td>
              <td><strong>Time Series</strong></td>
              <td>1 date/timestamp column + 1 numeric value column</td>
              <td>Seasonal Decomposition &rarr; Holt-Winters / ARIMA</td>
            </tr>
            <tr>
              <td>Test hypotheses, p-values, or OLS significance</td>
              <td><strong>Statistics &amp; Econometrics</strong></td>
              <td>Numeric &amp;/or grouping categorical columns</td>
              <td>Descriptive Suite, Welch T-Test, ANOVA, or OLS</td>
            </tr>
            <tr>
              <td>Analyze themes, keywords, or classify text</td>
              <td><strong>NLP &amp; Text Analytics</strong></td>
              <td>A text column or <code>.docx</code> / <code>.pdf</code> / <code>.txt</code> file</td>
              <td>TF-IDF Analysis or LDA Topic Modeling</td>
            </tr>
            <tr>
              <td>Discover items frequently bought together</td>
              <td><strong>Association Rules</strong></td>
              <td>3+ binary (0/1) item columns or item-list column</td>
              <td>Apriori or FP-Growth</td>
            </tr>
            <tr>
              <td>Analyze time-to-event with censored subjects</td>
              <td><strong>Survival Analysis</strong></td>
              <td>1 non-negative duration column + 1 binary (0/1) event column</td>
              <td>Kaplan-Meier or Cox PH</td>
            </tr>
            <tr>
              <td>Compare many algorithms automatically</td>
              <td><strong>AutoML Arenas</strong></td>
              <td>Tabular data + numeric or categorical target</td>
              <td>AutoML Regression or Classification Arena</td>
            </tr>
          </tbody>
        </table>
      </div>

      <h2 id="doc-advanced">4. Advanced Workflows &amp; Hyperparameter Control</h2>
      <h3>Customizing Feature Selection</h3>
      <p>When configuring any supervised, clustering, or anomaly model, uncheck identifier columns (like <code>customer_id</code>) or post-outcome columns that would not be known at prediction time. The validator highlights ID-like and constant columns automatically.</p>
      <h3>Tuning Settings Automatically</h3>
      <p>For regression and classification models with adjustable settings, tick <strong>Tune these settings for me</strong>. StrataForge tries 10 to 50 combinations, starting with yours, and keeps the best by cross-validation on the <em>training rows only</em>. The held-out test rows are scored once at the end. The search stops starting new combinations after about 45 seconds; every combination tried is listed under <strong>Diagnostics &amp; Drivers</strong>.</p>
      <h3>Projects and Comparing Runs</h3>
      <p>Click <strong>Save to project</strong> on a result to keep it. A saved run includes its data file, outputs and trained model, and stays under <strong>Projects</strong> until you delete it. <strong>This session</strong> lists the runs you have not saved. Tick two to five runs to see their results, settings and data side by side. The best score is marked only when the runs share the same data, target and test rows, because other scores cannot be ranked fairly.</p>
      <h3>Encrypting Saved Runs</h3>
      <p>When you save a run, <strong>Encrypt this run</strong> is already ticked. If someone steals or copies the saved files, they cannot read them without the server's key. You will not notice a difference: your runs open, compare and download as usual. Project names, dates and file sizes are not encrypted, and neither are files you download.</p>
      <p>You can untick it. Anyone who gets hold of those files could then read them and, to the extent the law allows, StrataForge is not liable for the theft of files you chose to save unencrypted.</p>
      <p><strong>Can anyone else see my projects?</strong> Not through the app: other users and administrators cannot open them. As with most online services, the people who run the server have the technical ability to reach data on it, because the server must read your data to analyze it. For highly confidential data, your organization can run its own copy.</p>
      <h3>Multi-Sheet Workbooks &amp; Word Table vs. Text Mode</h3>
      <p>When you upload an <code>.xlsx</code> workbook with multiple tabs or a <code>.sqlite</code> database with multiple tables, a selector appears in the Validation header so you can switch sheets cleanly. For <code>.docx</code> files containing tables, you can toggle between <strong>Table Extraction</strong> and <strong>Text Corpus Extraction</strong>.</p>
      <h3>Strict Domain Models (Poisson, Multinomial NB, NMF)</h3>
      <p>Certain mathematical models have strict domain preconditions — for example, <em>Poisson GLM</em> requires non-negative target counts (&ge; 0), and <em>Multinomial Naive Bayes</em> and <em>NMF</em> require non-negative features. Our validator enforces these constraints proactively before execution and recommends compatible alternatives whenever a precondition fails.</p>

      <h2 id="doc-leakage">5. Scientific Rigor: Preventing Data Cascades &amp; Leakage</h2>
      <p>Based on landmark research by <strong>Sambasivan et al. (ACM CHI 2021)</strong> and <strong>Kapoor &amp; Narayanan (Patterns 2023)</strong>, two silent pitfalls undermine most no-code data science tools: <em>Data Cascades</em> and <em>Data Leakage</em>. Here is how this platform prevents both:</p>
      <ul>
        <li><strong>Strict Train-Only Preprocessing:</strong> Missing-value imputation, feature scaling, and one-hot encoding are wrapped inside <code>scikit-learn</code> Pipelines fitted strictly on training folds — never on the full dataset.</li>
        <li><strong>Chronological Time-Series Splits:</strong> Forecasting models always reserve the most recent timestamps for holdout evaluation rather than randomly shuffling future dates into training.</li>
        <li><strong>Automatic Leakage Alerts:</strong> Duplicate rows, ID-like predictors, and near-perfect target correlations (|r| &gt; 0.985) trigger explicit warnings in the Leakage Guard Audit.</li>
        <li><strong>Standardized Documentation Artifacts:</strong> Every dataset produces a <em>Dataset Datasheet</em> (Gebru et al., 2021) and every run produces a <em>Model Card</em> (Mitchell et al., 2019).</li>
      </ul>

      <h2 id="doc-exports">6. Downloading Outputs &amp; Avoiding Vendor Lock-In</h2>
      <p>After any model finishes, these download options appear at the top of the Results panel:</p>
      <ul>
        <li><strong>Output Table (.csv):</strong> Your dataset enriched with predictions, probabilities, residuals, cluster labels, anomaly scores, latent components, forecasts, or discovered rules.</li>
        <li><strong>Executive Report (.html):</strong> A self-contained printable report with KPIs, tables, Leakage Audit, Model Card, and Python code.</li>
        <li><strong>Full Results Package (.json):</strong> Structured machine-readable payload for downstream engineering pipelines.</li>
        <li><strong>Model Card (.md):</strong> Ready-to-commit Markdown transparency card documenting intended use, metrics, and caveats.</li>
        <li><strong>Reproducible Python Script (.py):</strong> Clean open-source code so you own your workflow with zero lock-in.</li>
        <li><strong>Notebook (.ipynb):</strong> The same code as a Jupyter notebook. Keep your data file next to it, or use the bundle, which has both.</li>
        <li><strong>Trained Model (.zip):</strong> For regression, classification and AutoML runs: the fitted pipeline (<code>model.joblib</code>), a <code>predict.py</code> script that scores a CSV of new rows, and the library versions it needs. Models over 100 MB are not offered. A joblib file can run code when loaded, so only open model files from people you trust.</li>
        <li><strong>Reproducibility Bundle (.zip):</strong> The Python script and notebook together with the exact data it reads, a <code>requirements.txt</code> pinned to the library versions used, the expected metrics, and SHA-256 checksums. Unzip it and run <code>python pipeline.py</code>: no editing needed. For Word, PDF and Python sources the bundle includes the table StrataForge extracted (<code>extracted_table.csv</code>) next to your original document. For unsaved runs, download it before purging or signing out, because it is built from data still in memory.</li>
      </ul>
      <p>You can also download the parsed table itself (<strong>Download Parsed / Extracted Table (.csv)</strong> in the Validation report) to see exactly what the models received.</p>

      <h2 id="doc-troubleshooting">7. Fixing Common Validation Errors</h2>
      <ul>
        <li><strong>"Content mismatch / binary null bytes":</strong> Your file extension does not match its true format (for example, an Excel file renamed to <code>.csv</code>). Save or export in the matching format.</li>
        <li><strong>"Requires categorical target with 2–25 classes":</strong> Your chosen target column is continuous (too many unique numbers). Switch to a <em>Regression</em> model or bin your target into categories.</li>
        <li><strong>"Pickle files blocked":</strong> For security, export pandas DataFrames with <code>df.to_parquet("data.parquet")</code> or <code>df.to_csv("data.csv", index=False)</code> instead of <code>.pkl</code>.</li>
        <li><strong>"No frequent itemsets found":</strong> In Apriori / FP-Growth, lower the <em>Min Support</em> parameter (e.g., from 0.15 to 0.05) and re-run.</li>
      </ul>

      <h2 id="doc-stack">8. Technology Stack &amp; System Limits</h2>
      <p>StrataForge runs locally with a scientific Python backend and a zero-build-step browser interface:</p>
      <ul>
        <li><strong>Backend &amp; API:</strong> Python 3.10+, FastAPI, Uvicorn (ASGI), and Pydantic (interactive OpenAPI docs available at <code>/docs</code>).</li>
        <li><strong>Frontend &amp; Charts:</strong> Vanilla HTML5, CSS3, ES6+ JavaScript, and a custom zero-dependency HiDPI HTML5 Canvas scientific charting engine.</li>
        <li><strong>Data Ingestion:</strong> <code>pandas</code>, <code>numpy</code>, <code>pyarrow</code>, <code>openpyxl</code>, <code>xlrd</code>, <code>python-docx</code>, <code>pypdf</code>, <code>chardet</code>, and Python stdlib <code>sqlite3</code> / <code>ast</code>.</li>
        <li><strong>Modeling &amp; Statistics:</strong> <code>scikit-learn</code>, <code>xgboost</code>, <code>lightgbm</code>, <code>statsmodels</code>, <code>scipy</code>, <code>lifelines</code>, and <code>mlxtend</code>.</li>
        <li><strong>Operational Limits:</strong> Uploads are capped at <strong>50 MB per file</strong>. Uploaded datasets and model runs are kept in server memory only, separately for each sign-in, unless you save a run to a project. They are cleared when you click <strong>Purge Data</strong>, when you sign out, after 2 hours of inactivity, or on server restart. Each sign-in keeps your 10 most recent datasets and 50 most recent model runs. Saved projects are stored on the server's disk, up to 500 MB per account unless the server is configured otherwise.</li>
        <li><strong>Accounts &amp; Security:</strong> Signing in is required. Anyone can create an account from the sign-in screen and start immediately; administrators can disable or delete any account. Select your name at the top right to open <strong>your profile</strong>, where you can change your username, email and password, choose a light or dark theme, or delete your account. A confirmed email also works for signing in and for resetting a forgotten password with a one-time code (when the server is set up to send email). Passwords set by an administrator are one-time and must be replaced at first sign-in. Passwords are stored as salted scrypt hashes, repeated failed sign-ins are slowed down, and sign-ins expire after 2 hours idle or 12 hours in total. Sign-ins, uploads (file name and size, never contents), model runs and account changes are recorded in an audit log that administrators can review under <strong>Admin</strong>.</li>
      </ul>
    </article>
  `;
};
