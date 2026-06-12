"""
NEO Data Quality Auditor AI
Automated data quality auditing system with bias detection and lineage tracking.
"""

from .quality_checks import (
    run_all_quality_checks,
    calculate_quality_score,
    check_missing_values,
    check_duplicates,
    check_data_type_inconsistencies,
    check_out_of_range_values,
    check_format_pattern_violations,
    check_outliers_iqr_zscore,
    check_uniqueness_cardinality,
    check_cross_column_consistency,
    check_skewness_kurtosis,
)

from .bias_detector import (
    run_all_bias_checks,
    demographic_parity_ratio,
    disparate_impact,
    group_fairness_summary,
)

from .lineage_tracker import LineageTracker

from .ai_suggestions import (
    generate_suggestions,
    summarize_suggestions,
)

from .demo_data import generate_demo_data

__version__ = "1.0.0"
__all__ = [
    # Quality checks
    "run_all_quality_checks",
    "calculate_quality_score",
    "check_missing_values",
    "check_duplicates",
    "check_data_type_inconsistencies",
    "check_out_of_range_values",
    "check_format_pattern_violations",
    "check_outliers_iqr_zscore",
    "check_uniqueness_cardinality",
    "check_cross_column_consistency",
    "check_skewness_kurtosis",
    # Bias detection
    "run_all_bias_checks",
    "demographic_parity_ratio",
    "disparate_impact",
    "group_fairness_summary",
    # Lineage
    "LineageTracker",
    # AI Suggestions
    "generate_suggestions",
    "summarize_suggestions",
    # Demo
    "generate_demo_data",
]