"""Built-in realistic sample datasets across every data modality for instant testing & onboarding."""

from __future__ import annotations

import io
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


SAMPLE_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "housing_regression",
        "name": "Urban Housing Market (.csv)",
        "filename": "urban_housing_market.csv",
        "modality": "Tabular — Regression, Statistics, Clustering, PCA, Anomaly, AutoML",
        "description": "180 residential properties with floor area, rooms, age, neighborhood tier, distance to transit, and sale price.",
        "recommended_model": "random_forest_regressor",
    },
    {
        "id": "customer_churn",
        "name": "Telecom Customer Churn (.csv)",
        "filename": "telecom_customer_churn.csv",
        "modality": "Tabular — Classification, Chi-Square, T-Test, ANOVA, AutoML",
        "description": "220 customer accounts with tenure, monthly charges, support tickets, contract plan, and churn outcome.",
        "recommended_model": "random_forest_classifier",
    },
    {
        "id": "retail_timeseries",
        "name": "Monthly Retail Revenue (.csv)",
        "filename": "monthly_retail_revenue.csv",
        "modality": "Time Series — Decomposition, Holt-Winters, ARIMA, SARIMA, Lag ML",
        "description": "48 months of retail sales with upward growth trend and clear annual seasonal peaks.",
        "recommended_model": "holt_winters",
    },
    {
        "id": "research_abstracts_nlp",
        "name": "Scientific Abstracts Corpus (.csv)",
        "filename": "scientific_abstracts_corpus.csv",
        "modality": "Text & NLP — TF-IDF, LDA/NMF Topics, Text Clustering, Text Classification",
        "description": "36 labeled research summaries spanning Climate Science, Biomedical AI, and Renewable Energy.",
        "recommended_model": "lda_topic_modeling",
    },
    {
        "id": "market_basket",
        "name": "Grocery Market Baskets (.csv)",
        "filename": "grocery_market_baskets.csv",
        "modality": "Transactional — Apriori & FP-Growth Association Rules",
        "description": "120 checkout baskets encoded as binary product indicators (bread, milk, coffee, eggs, butter, fruit, etc.).",
        "recommended_model": "apriori_rules",
    },
    {
        "id": "clinical_survival",
        "name": "Clinical Retention & Survival (.csv)",
        "filename": "clinical_retention_survival.csv",
        "modality": "Survival — Kaplan-Meier & Cox Proportional Hazards",
        "description": "140 right-censored observations with follow-up duration, event flag, age, treatment arm, and biomarker score.",
        "recommended_model": "kaplan_meier",
    },
    {
        "id": "pandas_script_sample",
        "name": "Python Pandas DataFrame Script (.py)",
        "filename": "energy_efficiency_pandas.py",
        "modality": "Python/Pandas Language Ingestion — Safe AST Static Extraction",
        "description": "Demonstrates safe static inspection and extraction of an inline `pd.DataFrame({...})` from Python code.",
        "recommended_model": "ols_econometrics",
    },
]


def generate_sample_bytes(sample_id: str) -> Tuple[str, bytes]:
    """Generate deterministic, realistic sample file bytes."""
    rng = np.random.default_rng(42)

    if sample_id == "housing_regression":
        n = 180
        sqft = rng.normal(1850, 480, n).clip(650, 4200).round(0)
        bedrooms = np.clip((sqft / 520 + rng.normal(0, 0.6, n)).round(), 1, 6).astype(int)
        age_years = rng.integers(0, 45, n)
        transit_km = rng.gamma(2.2, 1.4, n).round(2)
        neighborhood = rng.choice(["Central", "Suburban", "Waterfront", "Hillside"], n, p=[0.3, 0.35, 0.15, 0.2])
        tier_bonus = pd.Series(neighborhood).map({"Central": 55000, "Suburban": 15000, "Waterfront": 110000, "Hillside": 40000}).values
        price = (
            75000
            + sqft * 185
            + bedrooms * 14000
            - age_years * 1650
            - transit_km * 7200
            + tier_bonus
            + rng.normal(0, 22000, n)
        ).clip(80000, None).round(0)
        # Inject a couple realistic anomalies and 2% missing values
        price[5] = price[5] * 1.9
        sqft_col = sqft.astype(float)
        sqft_col[12] = np.nan
        sqft_col[44] = np.nan
        df = pd.DataFrame({
            "floor_area_sqft": sqft_col,
            "bedrooms": bedrooms,
            "building_age_years": age_years,
            "distance_to_transit_km": transit_km,
            "neighborhood": neighborhood,
            "sale_price_usd": price,
        })
        return "urban_housing_market.csv", df.to_csv(index=False).encode("utf-8")

    if sample_id == "customer_churn":
        n = 220
        tenure = rng.integers(1, 60, n)
        monthly = rng.uniform(25, 125, n).round(2)
        tickets = rng.poisson(1.8, n)
        contract = rng.choice(["Month-to-Month", "One-Year", "Two-Year"], n, p=[0.5, 0.3, 0.2])
        region = rng.choice(["North", "South", "East", "West"], n)
        contract_risk = pd.Series(contract).map({"Month-to-Month": 1.3, "One-Year": -0.4, "Two-Year": -1.2}).values
        logit = -1.1 - 0.045 * tenure + 0.022 * monthly + 0.45 * tickets + contract_risk
        prob = 1 / (1 + np.exp(-logit))
        churn = np.where(rng.random(n) < prob, "Yes", "No")
        df = pd.DataFrame({
            "tenure_months": tenure,
            "monthly_charge_usd": monthly,
            "support_tickets": tickets,
            "contract_type": contract,
            "region": region,
            "churned": churn,
        })
        return "telecom_customer_churn.csv", df.to_csv(index=False).encode("utf-8")

    if sample_id == "retail_timeseries":
        dates = pd.date_range("2022-01-01", periods=48, freq="MS")
        t = np.arange(48)
        seasonal = 18000 * np.sin(2 * np.pi * t / 12 - 0.5) + 9000 * np.cos(4 * np.pi * t / 12)
        trend = 110000 + 1650 * t
        revenue = (trend + seasonal + rng.normal(0, 3200, 48)).round(2)
        orders = (revenue / 82 + rng.normal(0, 25, 48)).round(0).astype(int)
        df = pd.DataFrame({
            "month_date": dates.strftime("%Y-%m-%d"),
            "monthly_revenue_usd": revenue,
            "order_volume": orders,
        })
        return "monthly_retail_revenue.csv", df.to_csv(index=False).encode("utf-8")

    if sample_id == "research_abstracts_nlp":
        records = [
            ("Climate", "Satellite observations reveal accelerating glacier retreat and coastal sea level rise across polar basins driven by ocean warming."),
            ("Climate", "Regional drought frequency and soil moisture deficits intensify agricultural water stress under prolonged heatwave anomalies."),
            ("Climate", "Atmospheric carbon dioxide concentrations correlate strongly with surface temperature anomalies and shifting monsoon rainfall patterns."),
            ("Climate", "Forest reforestation and wetland restoration sequester atmospheric carbon while stabilizing watershed biodiversity and flood resilience."),
            ("Climate", "Coral reef bleaching events increase markedly during marine heatwaves, threatening coastal fisheries and marine ecosystems."),
            ("Climate", "Permafrost thaw in arctic tundra releases methane gas, creating positive climate feedback loops in global warming models."),
            ("Climate", "Urban heat islands amplify nighttime temperatures in metropolitan areas, requiring green infrastructure and reflective roofing."),
            ("Climate", "Ocean acidification reduces carbonate availability for shellfish and plankton communities throughout tropical and temperate seas."),
            ("Climate", "Climate ensemble projections evaluate precipitation extremes, river basin flooding, and long-term agricultural crop yield risks."),
            ("Climate", "Wildfire smoke plumes degrade regional air quality and deposit black carbon aerosols onto mountain snowpack."),
            ("Climate", "Coastal mangrove rehabilitation buffers storm surges and protects vulnerable delta communities against tropical cyclones."),
            ("Climate", "Paleoclimate ice core measurements document historical greenhouse gas cycles and abrupt atmospheric temperature transitions."),
            ("Biomedical", "Deep neural networks detect diabetic retinopathy and retinal lesions from fundus photographs with clinical diagnostic accuracy."),
            ("Biomedical", "Machine learning triage models predict hospital readmission risk using electronic health records and laboratory biomarkers."),
            ("Biomedical", "Genomic sequencing pipelines identify cancer driver mutations and guide targeted oncology immunotherapy protocols."),
            ("Biomedical", "Preventing data leakage in clinical predictive models ensures reliable external validation across independent hospital cohorts."),
            ("Biomedical", "Wearable electrocardiogram sensors enable continuous arrhythmia monitoring and early atrial fibrillation alerts in patients."),
            ("Biomedical", "Protein folding algorithms accelerate drug discovery by predicting ligand binding affinity for therapeutic molecular targets."),
            ("Biomedical", "Radiology convolutional models assist clinicians in lung nodule screening from low-dose computed tomography scans."),
            ("Biomedical", "Clinical trial survival analysis evaluates treatment efficacy and hazard ratios while accounting for right-censored patient follow-up."),
            ("Biomedical", "Natural language processing extracts adverse drug reactions and clinical phenotypes from unstructured physician notes."),
            ("Biomedical", "Antibiotic resistance surveillance combines microbial genomics with epidemiological modeling across regional clinics."),
            ("Biomedical", "Fairness auditing in healthcare algorithms detects demographic performance disparities before clinical deployment."),
            ("Biomedical", "Biomarker panel regression models forecast sepsis onset hours earlier in intensive care unit patients."),
            ("Energy", "Grid-scale lithium iron phosphate battery storage smooths intermittent solar photovoltaic generation during evening demand peaks."),
            ("Energy", "Offshore wind turbine arrays increase renewable electricity capacity factor through taller towers and aerodynamic rotor blades."),
            ("Energy", "Smart microgrids integrate rooftop solar inverters, demand response forecasting, and peer-to-peer local energy trading."),
            ("Energy", "Green hydrogen electrolysis powered by surplus wind and solar energy decarbonizes heavy industrial steel production."),
            ("Energy", "Time-series load forecasting optimizes utility power dispatch and reduces spinning reserve fuel consumption."),
            ("Energy", "Perovskite tandem solar cells achieve higher photovoltaic conversion efficiency while lowering manufacturing energy costs."),
            ("Energy", "Electric vehicle smart charging schedules shift overnight grid demand away from congested urban distribution transformers."),
            ("Energy", "Geothermal district heating systems provide steady low-carbon baseload thermal energy for municipal building networks."),
            ("Energy", "Transmission line expansion and high-voltage direct current interconnectors balance renewable generation across regions."),
            ("Energy", "Predictive maintenance sensors on wind turbine gearboxes detect bearing vibrations before costly mechanical failure."),
            ("Energy", "Building heat pump retrofits paired with thermal insulation substantially reduce winter heating electricity demand."),
            ("Energy", "Energy storage arbitrage optimization models schedule battery charge and discharge cycles under dynamic electricity tariffs."),
        ]
        df = pd.DataFrame(records, columns=["domain", "abstract_text"])
        return "scientific_abstracts_corpus.csv", df.to_csv(index=False).encode("utf-8")

    if sample_id == "market_basket":
        n = 120
        bread = rng.binomial(1, 0.58, n)
        butter = np.where(bread == 1, rng.binomial(1, 0.72, n), rng.binomial(1, 0.15, n))
        milk = np.where(bread == 1, rng.binomial(1, 0.68, n), rng.binomial(1, 0.30, n))
        eggs = np.where(milk == 1, rng.binomial(1, 0.64, n), rng.binomial(1, 0.22, n))
        coffee = rng.binomial(1, 0.45, n)
        sugar = np.where(coffee == 1, rng.binomial(1, 0.70, n), rng.binomial(1, 0.12, n))
        fruit = rng.binomial(1, 0.42, n)
        yogurt = np.where(fruit == 1, rng.binomial(1, 0.65, n), rng.binomial(1, 0.18, n))
        df = pd.DataFrame({
            "bread": bread,
            "butter": butter,
            "milk": milk,
            "eggs": eggs,
            "coffee": coffee,
            "sugar": sugar,
            "fresh_fruit": fruit,
            "yogurt": yogurt,
        })
        return "grocery_market_baskets.csv", df.to_csv(index=False).encode("utf-8")

    if sample_id == "clinical_survival":
        n = 140
        age = rng.normal(58, 11, n).clip(25, 85).round(1)
        biomarker = rng.normal(4.2, 1.5, n).clip(0.5, 9.5).round(2)
        treatment = rng.choice(["Standard", "Therapy_B"], n)
        treat_num = np.where(treatment == "Therapy_B", 1, 0)
        hazard = np.exp(-3.4 + 0.03 * (age - 55) + 0.35 * biomarker - 0.65 * treat_num)
        true_time = rng.exponential(1.0 / hazard).clip(1.0, 60.0)
        censor_time = rng.uniform(12.0, 58.0, n)
        duration = np.minimum(true_time, censor_time).round(1)
        event = (true_time <= censor_time).astype(int)
        df = pd.DataFrame({
            "duration_months": duration,
            "event_observed": event,
            "patient_age": age,
            "biomarker_index": biomarker,
            "treatment_arm": treatment,
        })
        return "clinical_retention_survival.csv", df.to_csv(index=False).encode("utf-8")

    if sample_id == "pandas_script_sample":
        script = '''"""Sample Python/pandas dataset script for safe AST static extraction."""
import pandas as pd

data = {
    "insulation_r_value": [12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 15, 19, 23, 27, 32, 13, 17, 21, 25, 29],
    "window_area_m2": [18, 22, 15, 20, 25, 14, 19, 21, 16, 12, 24, 17, 20, 15, 13, 26, 21, 18, 16, 14],
    "solar_panels_kw": [0, 2, 3, 4, 5, 6, 4, 7, 8, 9, 1, 3, 5, 6, 10, 0, 2, 4, 6, 8],
    "annual_heating_kwh": [9800, 9100, 7800, 7500, 7200, 5900, 6100, 5400, 4700, 3900, 8900, 7300, 6300, 5100, 3600, 9950, 8100, 6700, 5600, 4400],
}

df = pd.DataFrame(data)
'''
        return "energy_efficiency_pandas.py", script.encode("utf-8")

    raise ValueError(f"Unknown sample_id: {sample_id}")
