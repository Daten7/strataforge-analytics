"""Legal Framework, Terms & Conditions, User Rights & Responsibilities, and Research Citations.

Grounded in regulatory standards (EU AI Act Regulation 2024/1689, GDPR, NIST AI RMF 1.0,
and global data protection principles) and peer-reviewed data science literature.
"""

from __future__ import annotations

from typing import Any, Dict

GOVERNANCE_CONTENT: Dict[str, Any] = {
    "last_updated": "2026-12-23",
    "summary_verdict": (
        "Yes — including explicit Terms & Conditions, User Rights & Responsibilities, Privacy Notices, "
        "and Statistical/AI Disclaimers is strongly recommended and considered best practice under "
        "the EU AI Act (Regulation 2024/1689), GDPR, NIST AI RMF 1.0, and modern data science platform standards."
    ),
    "sections": [
        {
            "id": "terms_of_use",
            "title": "1. Terms and Conditions of Use",
            "badge": "Binding Service Terms",
            "items": [
                {
                    "heading": "Scope of Platform",
                    "body": (
                        "This platform provides interactive data validation, statistical testing, machine learning, "
                        "time-series forecasting, natural language processing, and transparent model reporting tools "
                        "for analytical, educational, research, and business decision-support workflows."
                    ),
                },
                {
                    "heading": "Acceptance & Lawful Use",
                    "body": (
                        "By uploading data or running analytical models, you agree to use the platform solely for lawful "
                        "purposes and in compliance with applicable local, national, and international data protection laws "
                        "(including GDPR, CCPA, HIPAA where applicable, and national Data Protection Acts)."
                    ),
                },
                {
                    "heading": "No-Warranty Analytical Basis",
                    "body": (
                        "All algorithms, validation scores, forecasts, and statistical tests are provided on an 'as-is' "
                        "analytical basis. Accuracy on historical samples does not guarantee future real-world performance."
                    ),
                },
            ],
        },
        {
            "id": "user_rights",
            "title": "2. Your Rights & Data Ownership",
            "badge": "User Protections",
            "items": [
                {
                    "heading": "100% Ownership of Your Data & Outputs",
                    "body": (
                        "You retain full ownership and intellectual property rights over every file you upload, "
                        "every model result, every prediction table, every Model Card, and every generated Python script. "
                        "The platform claims zero ownership over your data or derived insights."
                    ),
                },
                {
                    "heading": "Zero External Model Training on Your Data",
                    "body": (
                        "Uploaded datasets are never used to train external foundation models, never sold, and never "
                        "shared with third parties. Processing is strictly isolated to your own signed-in session."
                    ),
                },
                {
                    "heading": "Right to Transparency & Portability (No Vendor Lock-In)",
                    "body": (
                        "Every model execution includes a standardized Model Card (Mitchell et al., 2019), Dataset Datasheet "
                        "(Gebru et al., 2021), Leakage Audit, and reproducible open-source Python code so you can freely "
                        "inspect, audit, and migrate your work anywhere."
                    ),
                },
                {
                    "heading": "Right to Immediate Erasure",
                    "body": (
                        "You may permanently delete any uploaded dataset and its derived session results immediately using "
                        "the one-click 'Purge Data' control in the workspace. Signing out also erases them. Runs you choose to "
                        "save in a project are kept on the server, with their data file, until you delete the run, the "
                        "project or your account."
                    ),
                },
                {
                    "heading": "Who Can Reach Your Data",
                    "body": (
                        "Your projects open only for you. Other users and administrators cannot open them in the app, "
                        "and nothing is saved unless you choose to save it. As with most online services, the server has to read "
                        "your data to analyze it, so the people who run the server have the technical ability to reach it, even "
                        "when it is encrypted. That is how the platform can train your models and reopen your work. You stay in "
                        "control: save only what you need, keep encryption on, and delete anything at any time. For highly "
                        "confidential data, your organization can run its own copy, so that only your own people run the server."
                    ),
                },
            ],
        },
        {
            "id": "user_responsibilities",
            "title": "3. User Responsibilities (Data Controller Obligations)",
            "badge": "User Duties",
            "items": [
                {
                    "heading": "Lawful Acquisition & Consent",
                    "body": (
                        "You act as the Data Controller for all uploaded files. You are responsible for ensuring you possess "
                        "the legal right, license, or data-subject consent to analyze the data you upload."
                    ),
                },
                {
                    "heading": "Choosing Whether to Encrypt Saved Runs",
                    "body": (
                        "Encryption is switched on whenever you save a run, and we recommend keeping it on. It makes stolen or "
                        "copied files unreadable without the server's key. If you switch it off, you accept that risk: to the "
                        "extent the law allows, StrataForge is not liable for loss caused by the theft or copying of files you "
                        "chose to save unencrypted. This does not limit any rights the law gives you."
                    ),
                },
                {
                    "heading": "Minimizing & Anonymizing Personal Data (PII)",
                    "body": (
                        "Before uploading, remove or pseudonymize direct personal identifiers (emails, phone numbers, "
                        "national IDs, financial account numbers, protected health records) unless legally authorized. "
                        "Our Automated PII Scanner assists you by flagging suspected PII columns, but legal responsibility "
                        "remains with the uploader."
                    ),
                },
                {
                    "heading": "Human-in-the-Loop Oversight for High-Stakes Decisions",
                    "body": (
                        "Aligned with the EU AI Act and NIST AI RMF, you must never rely solely on automated model outputs "
                        "for high-stakes medical diagnoses, legal rulings, credit/employment denials, or safety-critical "
                        "decisions without independent domain-expert validation and fairness auditing."
                    ),
                },
                {
                    "heading": "File Safety & Acceptable Use",
                    "body": (
                        "Do not upload malicious executables, corrupted exploits, or unsafe serialized payloads (e.g., raw "
                        "Python pickle exploits). Prohibited uses include unlawful surveillance, discriminatory profiling, "
                        "or social scoring prohibited under EU AI Act Article 5."
                    ),
                },
            ],
        },
        {
            "id": "platform_responsibilities",
            "title": "4. Platform Rights & Engineering Commitments",
            "badge": "Platform Duties",
            "items": [
                {
                    "heading": "Proactive Security & Safe Ingestion",
                    "body": (
                        "The platform enforces magic-byte file verification, blocks unsafe deserialization (.pkl/.exe), "
                        "and inspects Python/pandas scripts via static AST parsing without executing arbitrary code."
                    ),
                },
                {
                    "heading": "Access Control & Accountability",
                    "body": (
                        "Only signed-in account holders can use the platform; anyone may create an account. To deter and "
                        "investigate misuse, an audit log records sign-ins, uploads (file name and size, never contents), "
                        "model runs and account changes with the account, time and network address. Administrators can "
                        "disable or delete any account at once."
                    ),
                },
                {
                    "heading": "Your Account & Email Address",
                    "body": (
                        "You can change your username, email and password, or delete your account, at any time from your "
                        "profile. An email address is optional; it is used only for signing in, password reset codes and "
                        "security notices, and is visible to administrators. Deleting your account removes your username, "
                        "email and password; the audit log keeps its record of past activity."
                    ),
                },
                {
                    "heading": "Scientific Integrity & Leakage Prevention",
                    "body": (
                        "The platform commits to leak-free train/test preprocessing pipelines, chronological time-series "
                        "splits, honest reporting of limitations, and clear rejection of incompatible data-model pairings."
                    ),
                },
                {
                    "heading": "Operational Safeguards",
                    "body": (
                        "The platform reserves the right to enforce reasonable file-size limits (50 MB per file), compute "
                        "timeouts, and format checks to maintain stability and prevent abuse."
                    ),
                },
            ],
        },
    ],
    "literature_references": [
        {
            "authors": "Sambasivan, N., Kapania, S., Highfill, H., Akrong, D., Paritosh, P., & Aroyo, L. M. (2021)",
            "title": "“Everyone wants to do the model work, not the data work”: Data Cascades in High-Stakes AI",
            "venue": "ACM CHI 2021",
            "how_applied": "Drives our mandatory 4-Layer Data Validation & Data Readiness Score prior to model execution.",
        },
        {
            "authors": "Kapoor, S., & Narayanan, A. (2023)",
            "title": "Leakage and the Reproducibility Crisis in Machine-Learning-Based Science",
            "venue": "Patterns, 4(9), 100804",
            "how_applied": "Drives our Leakage Guard Engine (strict in-fold pipelines, chronological splits, duplicate/ID/correlation alerts, and Leakage Audit sheets).",
        },
        {
            "authors": "Breck, E., Polyzotis, N., Roy, S., Whang, S. E., & Zinkevich, M. (2019)",
            "title": "Data Validation for Machine Learning (TFDV)",
            "venue": "MLSys / SysML 2019",
            "how_applied": "Drives explicit per-model Data Contracts and global/per-model compatibility checks.",
        },
        {
            "authors": "Mitchell, M., Wu, S., Zaldivar, A., et al. (2019)",
            "title": "Model Cards for Model Reporting",
            "venue": "ACM FAT* 2019",
            "how_applied": "Auto-generates a downloadable 9-section Model Card for every trained model.",
        },
        {
            "authors": "Gebru, T., Morgenstern, J., Vecchione, B., et al. (2021)",
            "title": "Datasheets for Datasets",
            "venue": "Communications of the ACM, 64(12)",
            "how_applied": "Auto-generates a structured Dataset Datasheet upon every file ingestion.",
        },
        {
            "authors": "Crisan, A., & Fiore-Gartland, B. (2021); Hong et al. (2020)",
            "title": "Enterprise Use of AutoML & Human Factors in Model Interpretability",
            "venue": "ACM CHI 2021 / CSCW 2020",
            "how_applied": "Drives interactive diagnostic charts, feature importance explainability, plain-English summaries, and open Python code export.",
        },
        {
            "authors": "European Union (2024) & NIST (2023)",
            "title": "EU AI Act (Regulation 2024/1689), GDPR, and NIST AI Risk Management Framework (AI RMF 1.0)",
            "venue": "Regulatory & Governance Standards",
            "how_applied": "Drives our built-in PII Scanner, Terms & Conditions, Rights & Responsibilities, and High-Stakes Disclaimers.",
        },
    ],
}
