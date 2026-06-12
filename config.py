"""
NEO Data Quality Auditor - Configuration Module
Centralized thresholds and parameters for quality checks and bias detection.
"""

# ──────────────────────────────────────────
# Quality Check Thresholds
# ──────────────────────────────────────────

QUALITY_THRESHOLDS = {
    # Missing values: fraction threshold to flag a column
    "missing_value_threshold": 0.05,       # 5% missing → warn; >10% → critical
    "missing_value_critical": 0.10,        # >10% → critical severity

    # Duplicate rows
    "duplicate_threshold": 0.01,           # 1% duplicates → warn

    # Out-of-range: z-score or IQR multiplier
    "outlier_iqr_multiplier": 1.5,         # Standard IQR outlier fence multiplier
    "outlier_zscore_threshold": 3.0,       # Z-score beyond 3σ → outlier

    # Format/Pattern validation
    "email_regex": r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$",
    "phone_regex": r"^\+?1?\d{10,15}$",
    "date_formats": ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%B %d, %Y"],

    # Uniqueness / Cardinality
    "high_cardinality_ratio": 0.95,        # Ratio of unique values > 95% → high cardinality
    "low_cardinality_ratio": 0.01,         # Ratio of unique values < 1% → low cardinality

    # Skewness / Kurtosis
    "skewness_threshold": 1.0,             # |skew| > 1 → significantly skewed
    "kurtosis_threshold": 3.0,             # |excess kurtosis| > 3 → heavy tails

    # Cross-column consistency
    "consistency_tolerance": 0.95,         # At least 95% of rows must satisfy consistency rules
}

# ──────────────────────────────────────────
# Bias Detection Parameters
# ──────────────────────────────────────────

BIAS_PARAMS = {
    # Demographic parity: ratio of positive outcome rates across groups
    # Values between 0.8 and 1.25 are generally acceptable (80% rule)
    "demographic_parity_ratio_lower": 0.8,
    "demographic_parity_ratio_upper": 1.25,

    # Disparate impact threshold (same as 80% rule)
    "disparate_impact_lower": 0.8,
    "disparate_impact_upper": 1.25,

    # Minimum group size for statistical significance
    "min_group_size": 30,

    # Default sensitive attributes pattern (columns to auto-detect)
    "sensitive_keywords": [
        "gender", "race", "ethnicity", "age", "sex",
        "marital.status", "income", "education",
        "nationality", "religion", "disability",
    ],
}

# ──────────────────────────────────────────
# Dashboard Settings
# ──────────────────────────────────────────

DASHBOARD_CONFIG = {
    "app_title": "NEO Data Quality Auditor AI",
    "app_icon": "📊",
    "page_layout": "wide",
    "theme_color": "#1E88E5",
    "warning_color": "#FFA000",
    "critical_color": "#D32F2F",
    "success_color": "#388E3C",
    "quality_score_ranges": {
        "good": 80,
        "fair": 60,
        "poor": 40,
        "bad": 0,
    },
    "max_file_size_mb": 200,
}

# ──────────────────────────────────────────
# File Paths
# ──────────────────────────────────────────

import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DEMO_DATA_PATH = os.path.join(DATA_DIR, "demo_data.csv")