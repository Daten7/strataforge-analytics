# Literature Review & Governance Research for the Data Science Platform

This research report synthesizes peer-reviewed literature in human-centered machine learning, data validation, reproducibility, and regulatory compliance to differentiate this platform from existing no-code/AutoML tools and solve documented problems in the data science community.

---

## 1. Documented Gaps in the Data Science & AutoML Community

### 1.1 Data Cascades — Undervaluing Data Validation Before Modeling
- **Source**: Sambasivan, N., Kapania, S., Highfill, H., Akrong, D., Paritosh, P., & Aroyo, L. M. (2021). *"Everyone wants to do the model work, not the data work": Data Cascades in High-Stakes AI.* Proceedings of the 2021 CHI Conference on Human Factors in Computing Systems (ACM CHI '21). [Google Research](https://research.google/pubs/everyone-wants-to-do-the-model-work-not-the-data-work-data-cascades-in-high-stakes-ai/)
- **Finding**: Across interviews with 53 AI practitioners globally (including West/East Africa, India, and the US), **92% experienced "data cascades"**—compounding downstream failures caused by unchecked data quality defects early in the workflow.
- **Platform Innovation**: Data ingestion is gated by a **4-Layer Universal File & Content Validator** that runs *before* modeling, scoring data readiness (0–100) and scanning for missingness, constant features, duplicate rows, mixed types, corrupted file signatures, and structural mismatches.

### 1.2 Data Leakage & the Reproducibility Crisis
- **Source**: Kapoor, S., & Narayanan, A. (2023). *Leakage and the Reproducibility Crisis in Machine-Learning-Based Science.* Patterns, 4(9), 100804. [PubMed / PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/)
- **Finding**: Surveying ML-based science across **17 fields**, the authors documented **294 papers compromised by data leakage** (e.g., fitting imputers/scalers before train-test splits, duplicate rows spanning splits, illegitimate predictor features, and random splits on time-series data). They proposed structured **Model Info Sheets** to explicitly audit leakage vectors.
- **Platform Innovation**: A built-in **Leakage Guard Engine** automatically:
  1. Wraps all imputation, scaling, and encoding strictly inside `scikit-learn` `Pipeline` / `ColumnTransformer` objects fit *only* on training folds.
  2. Enforces chronological train/test splits for time-series models.
  3. Flags duplicate rows, ID-like high-cardinality columns, and suspicious near-perfect target correlations ($|r| > 0.98$).
  4. Emits a downloadable **Leakage & Reproducibility Audit** on every run.

### 1.3 Schema-Based Precondition Validation ("Unit Tests for ML Data")
- **Source**: Breck, E., Polyzotis, N., Roy, S., Whang, S. E., & Zinkevich, M. (2019). *Data Validation for Machine Learning.* Proceedings of SysML / MLSys 2019 (Google TFX / TFDV). [MLSys PDF](https://mlsys.org/Conferences/2019/doc/2019/167.pdf)
- **Finding**: Implicit assumptions between data and model code (e.g., passing negative numbers to log/Poisson models or single-class targets to classifiers) cause silent failures or cryptic runtime errors. Inferring schemas and validating constraints proactively eliminates wasted debugging hours.
- **Platform Innovation**: Every model across all 11 classifications declares an explicit **Data Contract** (required modality, minimum rows/features, target type, non-negativity, temporal index, transaction/survival columns). Upon upload, the platform evaluates **Global Eligibility** (can the file be modeled at all?) and **Per-Model Compatibility** (Ready / Needs Configuration / Incompatible) with actionable remediation advice.

### 1.4 Black-Box Mistrust, Explainability & Vendor Lock-In
- **Sources**:
  - Crisan, A., & Fiore-Gartland, B. (2021). *Fits and Starts: Enterprise Use of AutoML and the Role of Humans in the Loop.* ACM CHI '21. [arXiv](https://arxiv.org/pdf/2101.04296)
  - Hong, S. R., Hullman, J., & Bertini, E. (2020). *Human Factors in Model Interpretability: Industry Practices, Challenges, and Needs.* Proc. ACM Hum.-Comput. Interact. (CSCW). [Northwestern MU Collective](https://mucollective.northwestern.edu/files/2020-cscw-interpretable.pdf)
  - Sundberg, L., & Holmström, J. (2023). *Democratizing artificial intelligence: How no-code AI can leverage machine learning operations.* Business Horizons / DiVA. [DiVA Fulltext](https://www.diva-portal.org/smash/get/diva2:1751678/FULLTEXT02.pdf)
- **Finding**: Accuracy scores alone do not establish practitioner trust. Users distrust opaque AutoML pipelines, fear "automating bad decisions," and worry about **vendor lock-in**.
- **Platform Innovation**: Every model run produces interactive diagnostic charts, global feature importance/coefficients, plain-English interpretation, and an **auto-generated reproducible Python script** (`pandas` + `scikit-learn`/`statsmodels`) so users can inspect, audit, and export their entire pipeline freely.

### 1.5 Standardized Transparency Artifacts
- **Sources**:
  - Mitchell, M., Wu, S., Zaldivar, A., et al. (2019). *Model Cards for Model Reporting.* ACM FAT* '19.
  - Gebru, T., Morgenstern, J., Vecchione, B., et al. (2021). *Datasheets for Datasets.* Communications of the ACM, 64(12).
- **Platform Innovation**: Every uploaded dataset automatically generates a **Dataset Datasheet**, and every completed model run automatically generates a downloadable **Model Card** (Markdown, JSON, and standalone HTML report).

---

## 2. Legal & Governance Research: Should Terms, Conditions, Rights & Responsibilities Be Included?

### Verdict: **Yes — Essential for a Responsible Data Science Platform**

Authoritative regulatory frameworks and industry standards confirm that a data science platform accepting user-uploaded files **should** include explicit Terms & Conditions, User Rights & Responsibilities, Privacy Notices, and AI/Model Disclaimers:

- **EU AI Act (Regulation (EU) 2024/1689)**: Establishes transparency obligations, prohibits unacceptable-risk practices (e.g., social scoring, manipulative profiling), and imposes strict oversight requirements on high-risk AI applications (healthcare, credit, employment, law enforcement). [European Commission AI Act](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai)
- **GDPR (EU 2016/679) & Data Protection Frameworks** (including CCPA and national acts such as Ghana's Data Protection Act, 2012 — Act 843): Clarify Data Controller vs. Data Processor roles, lawful basis for processing personal data, data minimization, and the right to erasure.
- **NIST AI Risk Management Framework (AI RMF 1.0)**: Emphasizes transparency, accountability, data privacy, and human-in-the-loop governance across the AI lifecycle.
- **Industry Benchmarks** (JADBio, DNAnexus, Databricks, Google Cloud AutoML): Standardize explicit clauses on data ownership, acceptable use, security boundaries, and limitation of liability for statistical outputs.

### Essential Governance Clauses Included in Our Platform
1. **User Data & Output Ownership**: Users retain 100% ownership and intellectual property rights over uploaded datasets, trained outputs, predictions, and exported code.
2. **Ephemeral Processing & Right to Erasure**: Datasets are kept only for the active session unless the user saves a run to a project, are never used to train external models, and can be permanently deleted by the user at any time.
3. **User Responsibilities (Controller Duty & PII Screening)**: Users warrant they have lawful authority to analyze uploaded data and should avoid uploading unredacted sensitive PII. Technically reinforced by our **Automated PII & Sensitive Column Scanner**.
4. **Acceptable Use Policy (AUP)**: Prohibits malicious file uploads (e.g., executable payloads, pickle deserialization exploits), unlawful surveillance, and prohibited AI practices.
5. **Statistical & AI Decision-Support Disclaimer**: Clarifies that model outputs are probabilistic analytical aids, not guaranteed predictions, and require qualified human review before high-stakes medical, legal, financial, or safety-critical decisions.
6. **Platform Rights & Transparency Commitments**: Commits to open methodological reporting (Model Cards, Leakage Audits, reproducible code) and outlines reasonable service boundaries.
