"""
NEO Data Quality Auditor - AI Suggestions Engine

Maps detected quality issues and bias findings to actionable cleaning
suggestions with severity, effort level, and step-by-step instructions.
"""

from typing import Dict, List, Any, Optional


def _suggest_for_missing_values(check_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate suggestions for missing values issues."""
    suggestions = []
    affected = check_result.get("affected_columns", [])
    metrics = check_result.get("metrics", {})
    total_missing = metrics.get("total_missing_cells", 0)

    if not affected:
        return suggestions

    # Determine effort based on number of affected columns
    if len(affected) <= 2:
        effort = "easy"
    elif len(affected) <= 5:
        effort = "medium"
    else:
        effort = "hard"

    severity = check_result.get("severity", "warning")

    # Per-column suggestions
    sample_vals = check_result.get("sample_values", {})
    for col in affected[:5]:  # Limit to top 5
        col_info = sample_vals.get(col, {})
        missing_ratio = col_info.get("missing_ratio", 0)

        if missing_ratio and missing_ratio > 0.4:
            strategy = "Consider dropping this column (high missing rate)"
        elif missing_ratio and missing_ratio > 0.1:
            strategy = "Impute with median (numeric) or mode (categorical)"
        else:
            strategy = "Impute with median/mode or drop rows with missing values"

        suggestions.append({
            "issue": f"Missing values in '{col}' ({col_info.get('missing_count', '?')} missing)",
            "severity": severity,
            "effort": effort,
            "steps": [
                f"Inspect column '{col}' — missing ratio: {missing_ratio:.1%}" if missing_ratio else f"Inspect column '{col}'",
                strategy,
                "Validate that imputation doesn't introduce bias",
                "Document the imputation rationale",
            ],
            "category": "missing_values",
            "affected_column": col,
        })

    if total_missing > 0 and len(suggestions) > 1:
        suggestions.append({
            "issue": f"Overall: {total_missing} missing cells across dataset",
            "severity": severity,
            "effort": effort,
            "steps": [
                "Review all columns with missing values",
                "Consider if missingness is MCAR, MAR, or MNAR",
                "Apply column-appropriate imputation strategies",
                "Re-run quality check after imputation",
            ],
            "category": "missing_values",
            "affected_column": "__all__",
        })

    return suggestions


def _suggest_for_duplicates(check_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate suggestions for duplicate rows."""
    suggestions = []
    metrics = check_result.get("metrics", {})
    dup_count = metrics.get("duplicate_count", 0)

    if dup_count == 0:
        return suggestions

    suggestions.append({
        "issue": f"{dup_count} duplicate rows detected",
        "severity": check_result.get("severity", "info"),
        "effort": "easy",
        "steps": [
            f"Review {dup_count} duplicate rows to confirm they are true duplicates",
            "Use df.drop_duplicates() to remove them",
            "Check if duplicates indicate data entry errors or valid repeats",
            "Document rationale for removal or retention",
        ],
        "category": "duplicates",
        "affected_column": "__all__",
    })

    return suggestions


def _suggest_for_type_inconsistencies(check_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate suggestions for data type inconsistencies."""
    suggestions = []
    affected = check_result.get("affected_columns", [])
    sample_vals = check_result.get("sample_values", {})

    for col in affected:
        col_info = sample_vals.get(col, {})
        mixed_types = col_info.get("mixed_types", {})
        if mixed_types:
            type_str = ", ".join([f"{t}: {c}" for t, c in mixed_types.items()])
            suggestions.append({
                "issue": f"Mixed data types in '{col}': {type_str}",
                "severity": check_result.get("severity", "warning"),
                "effort": "easy",
                "steps": [
                    f"Inspect column '{col}' for mixed types",
                    "Use pd.to_numeric() or .astype() to standardize type",
                    "Handle values that fail type conversion (coerce errors)",
                    "Verify the column has a single, consistent type afterward",
                ],
                "category": "type_inconsistency",
                "affected_column": col,
            })

    return suggestions


def _suggest_for_out_of_range(check_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate suggestions for out-of-range values."""
    suggestions = []
    affected = check_result.get("affected_columns", [])
    sample_vals = check_result.get("sample_values", {})

    for col in affected:
        col_vals = sample_vals.get(col, [])
        suggestions.append({
            "issue": f"Out-of-range values in '{col}' ({len(col_vals)} samples found)",
            "severity": check_result.get("severity", "warning"),
            "effort": "medium",
            "steps": [
                f"Inspect extreme values in '{col}'",
                "Define valid range based on domain knowledge",
                "Clip or cap outliers to valid range",
                "Flag extreme values for manual review",
            ],
            "category": "out_of_range",
            "affected_column": col,
        })

    return suggestions


def _suggest_for_format_violations(check_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate suggestions for format/pattern violations."""
    suggestions = []
    affected = check_result.get("affected_columns", [])
    sample_vals = check_result.get("sample_values", {})

    for col in affected:
        col_vals = sample_vals.get(col, [])
        suggestions.append({
            "issue": f"Format violations in '{col}' ({len(col_vals)} invalid samples)",
            "severity": check_result.get("severity", "warning"),
            "effort": "medium",
            "steps": [
                f"Review invalid values in '{col}'",
                "Apply regex validation to filter invalid entries",
                "Attempt auto-correction for common pattern errors",
                "Flag uncorrectable values for manual review",
            ],
            "category": "format_violation",
            "affected_column": col,
        })

    return suggestions


def _suggest_for_outliers(check_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate suggestions for outliers."""
    suggestions = []
    affected = check_result.get("affected_columns", [])
    sample_vals = check_result.get("sample_values", {})

    for col in affected:
        col_vals = sample_vals.get(col, [])
        suggestions.append({
            "issue": f"Statistical outliers in '{col}' ({len(col_vals)} samples)",
            "severity": check_result.get("severity", "warning"),
            "effort": "medium",
            "steps": [
                f"Analyze outlier values in '{col}' using IQR and Z-score methods",
                "Determine if outliers are errors or legitimate extreme values",
                "Consider winsorization (capping at percentiles)",
                "Document outlier handling approach",
            ],
            "category": "outlier",
            "affected_column": col,
        })

    return suggestions


def _suggest_for_cardinality(check_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate suggestions for cardinality issues."""
    suggestions = []
    affected = check_result.get("affected_columns", [])
    sample_vals = check_result.get("sample_values", {})

    for col in affected:
        col_info = sample_vals.get(col, {})
        issue_type = col_info.get("issue", "unknown")
        unique_count = col_info.get("unique_count", 0)

        if issue_type == "high_cardinality":
            suggestions.append({
                "issue": f"High cardinality in '{col}': {unique_count} unique values",
                "severity": "info",
                "effort": "easy",
                "steps": [
                    f"Consider if '{col}' is an ID column (may need to be excluded)",
                    "If categorical, group rare categories into 'Other'",
                    "Consider feature hashing for high-cardinality features",
                ],
                "category": "high_cardinality",
                "affected_column": col,
            })
        elif issue_type == "low_cardinality":
            suggestions.append({
                "issue": f"Low cardinality in '{col}': only {unique_count} unique values",
                "severity": "info",
                "effort": "easy",
                "steps": [
                    f"Column '{col}' has very few unique values",
                    "Verify this is expected (e.g., binary flag, categorical)",
                    "Consider one-hot encoding for ML models",
                ],
                "category": "low_cardinality",
                "affected_column": col,
            })

    return suggestions


def _suggest_for_consistency(check_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate suggestions for cross-column consistency."""
    suggestions = []
    issues = check_result.get("sample_values", [])

    if isinstance(issues, list):
        for issue in issues:
            issue_type = issue.get("type", "unknown")
            cols = issue.get("columns", [])

            if issue_type == "high_correlation":
                suggestions.append({
                    "issue": f"Nearly duplicate columns: {', '.join(cols)} (r={issue.get('correlation', '?')})",
                    "severity": "info",
                    "effort": "easy",
                    "steps": [
                        f"Columns {' and '.join(cols)} are nearly perfectly correlated",
                        "Consider dropping one to reduce multicollinearity",
                        "Verify they aren't accidentally duplicated data",
                    ],
                    "category": "consistency",
                    "affected_column": cols,
                })
            elif issue_type == "negative_values":
                suggestions.append({
                    "issue": f"Negative values in '{', '.join(cols)}' ({issue.get('count', 0)} occurrences)",
                    "severity": "warning",
                    "effort": "easy",
                    "steps": [
                        f"Inspect negative values in {', '.join(cols)}",
                        "Determine if negatives are valid or data entry errors",
                        "Consider absolute value transformation if appropriate",
                    ],
                    "category": "consistency",
                    "affected_column": cols,
                })

    return suggestions


def _suggest_for_skewness(check_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate suggestions for skewness/kurtosis issues."""
    suggestions = []
    affected = check_result.get("affected_columns", [])
    sample_vals = check_result.get("sample_values", {})

    for col in affected:
        col_info = sample_vals.get(col, {})
        skew = col_info.get("skewness")
        kurt = col_info.get("kurtosis")

        issues = []
        if skew:
            issues.append(f"skew={skew}")
        if kurt:
            issues.append(f"kurtosis={kurt}")

        if issues:
            suggestions.append({
                "issue": f"Distribution issue in '{col}': {', '.join(issues)}",
                "severity": check_result.get("severity", "info"),
                "effort": "medium",
                "steps": [
                    f"Inspect distribution of '{col}'",
                    "Consider log transformation for right-skewed data",
                    "Consider Box-Cox or Yeo-Johnson transformation",
                    "Re-evaluate after transformation",
                ],
                "category": "distribution",
                "affected_column": col,
            })

    return suggestions


def _suggest_for_bias(bias_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate suggestions for bias findings."""
    suggestions = []
    metric = bias_result.get("metric", "")
    sensitive_col = bias_result.get("sensitive_column", "")
    flagged_groups = bias_result.get("flagged_groups", [])

    if metric == "demographic_parity_ratio" and flagged_groups:
        suggestions.append({
            "issue": (
                f"Demographic parity violation in '{sensitive_col}': "
                f"groups {', '.join(flagged_groups)} fall outside acceptable range"
            ),
            "severity": "warning",
            "effort": "hard",
            "steps": [
                f"Review positive outcome rates across '{sensitive_col}' groups",
                "Investigate root causes of outcome disparity",
                "Consider bias mitigation techniques (re-weighting, relabeling)",
                "Document fairness analysis for stakeholder review",
                "Implement monitoring to track fairness over time",
            ],
            "category": "bias_demographic_parity",
            "affected_column": sensitive_col,
        })

    if metric == "disparate_impact" and bias_result.get("metrics", {}).get("passes_threshold") is False:
        suggestions.append({
            "issue": (
                f"Disparate impact detected in '{sensitive_col}' "
                f"(DI ratio: {bias_result.get('metrics', {}).get('disparate_impact_ratio', '?')})"
            ),
            "severity": "warning",
            "effort": "hard",
            "steps": [
                f"Disparate impact ratio {bias_result.get('metrics', {}).get('disparate_impact_ratio', '?')}",
                "Review business process for potential bias in '{sensitive_col}'",
                "Consider algorithmic fairness interventions",
                "Consult with domain experts on acceptable thresholds",
            ],
            "category": "bias_disparate_impact",
            "affected_column": sensitive_col,
        })

    return suggestions


# ──────────────────────────────────────────
# Main Suggestion Engine
# ──────────────────────────────────────────

SUGGESTION_MAP = {
    "Missing Values": _suggest_for_missing_values,
    "Duplicate Rows": _suggest_for_duplicates,
    "Data Type Inconsistencies": _suggest_for_type_inconsistencies,
    "Out-of-Range Values": _suggest_for_out_of_range,
    "Format / Pattern Violations": _suggest_for_format_violations,
    "Outlier Detection (IQR / Z-Score)": _suggest_for_outliers,
    "Uniqueness / Cardinality": _suggest_for_cardinality,
    "Cross-Column Consistency": _suggest_for_consistency,
    "Skewness / Kurtosis Distribution": _suggest_for_skewness,
}


def generate_suggestions(
    quality_results: List[Dict[str, Any]],
    bias_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Generate structured cleaning suggestions from quality and bias results.

    Args:
        quality_results: List of quality check result dicts.
        bias_results: List of bias check result dicts.

    Returns:
        List of suggestion dicts with issue, severity, effort, steps, category.
    """
    suggestions = []

    # Generate from quality checks
    for result in quality_results:
        check_name = result.get("check_name", "")
        handler = SUGGESTION_MAP.get(check_name)
        if handler:
            try:
                suggestions.extend(handler(result))
            except Exception:
                pass

    # Generate from bias checks
    for result in bias_results:
        try:
            suggestions.extend(_suggest_for_bias(result))
        except Exception:
            pass

    # Sort by severity
    severity_order = {"critical": 0, "warning": 1, "info": 2}
    suggestions.sort(
        key=lambda s: severity_order.get(s.get("severity", "info"), 99)
    )

    return suggestions


def summarize_suggestions(suggestions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate a summary of all suggestions."""
    categories = {}
    severities = {"critical": 0, "warning": 0, "info": 0}
    efforts = {"easy": 0, "medium": 0, "hard": 0}

    for s in suggestions:
        cat = s.get("category", "other")
        categories[cat] = categories.get(cat, 0) + 1

        sev = s.get("severity", "info")
        severities[sev] = severities.get(sev, 0) + 1

        eff = s.get("effort", "medium")
        efforts[eff] = efforts.get(eff, 0) + 1

    return {
        "total_suggestions": len(suggestions),
        "categories": categories,
        "severity_counts": severities,
        "effort_counts": efforts,
    }