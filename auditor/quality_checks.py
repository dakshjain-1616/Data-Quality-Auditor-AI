"""
NEO Data Quality Auditor - 9 Quality Checks Module

Each check returns a structured dictionary:
{
    "check_name": str,
    "status": "pass" | "warn" | "fail",
    "severity": "info" | "warning" | "critical",
    "affected_columns": list[str],
    "details": str,
    "sample_values": dict or list,
    "metrics": dict,
}
"""

import re
from datetime import datetime
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from typing import Dict, List, Any, Optional

from config import QUALITY_THRESHOLDS as T


def check_missing_values(df: pd.DataFrame) -> Dict[str, Any]:
    """Check 1: Detect missing values in each column."""
    total_rows = len(df)
    missing_counts = df.isnull().sum()
    missing_ratios = missing_counts / total_rows

    flagged_cols = missing_ratios[missing_ratios > 0].to_dict()
    critical_cols = []
    warning_cols = []

    for col, ratio in flagged_cols.items():
        if ratio > T["missing_value_critical"]:
            critical_cols.append(col)
        elif ratio > T["missing_value_threshold"]:
            warning_cols.append(col)

    affected = critical_cols + warning_cols

    if critical_cols:
        status = "fail"
        severity = "critical"
    elif warning_cols:
        status = "warn"
        severity = "warning"
    else:
        status = "pass"
        severity = "info"

    # Sample values from missing columns
    sample_values = {}
    for col in affected:
        missing_mask = df[col].isnull()
        sample_indices = df.index[missing_mask][:5].tolist()
        sample_values[col] = {
            "missing_count": int(missing_counts[col]),
            "missing_ratio": round(float(missing_ratios[col]), 4),
            "sample_indices": sample_indices,
        }

    return {
        "check_name": "Missing Values",
        "check_id": 1,
        "status": status,
        "severity": severity,
        "affected_columns": affected,
        "details": (
            f"Found {len(affected)} columns with missing values. "
            f"{len(critical_cols)} critical, {len(warning_cols)} warning."
        ),
        "sample_values": sample_values,
        "metrics": {
            "total_missing_cells": int(missing_counts.sum()),
            "total_missing_ratio": round(float(missing_counts.sum() / (total_rows * len(df.columns))), 4) if total_rows * len(df.columns) > 0 else 0.0,
            "columns_with_missing": len(affected),
        },
    }


def check_duplicates(df: pd.DataFrame) -> Dict[str, Any]:
    """Check 2: Detect duplicate rows."""
    total_rows = len(df)
    duplicate_mask = df.astype(str).duplicated(keep="first")
    duplicate_count = duplicate_mask.sum()
    duplicate_ratio = duplicate_count / total_rows if total_rows > 0 else 0

    if duplicate_ratio > T["duplicate_threshold"]:
        status = "fail"
        severity = "warning"
    elif duplicate_count > 0:
        status = "warn"
        severity = "info"
    else:
        status = "pass"
        severity = "info"

    # Sample duplicate indices
    dup_indices = df.index[duplicate_mask][:5].tolist() if duplicate_count > 0 else []

    return {
        "check_name": "Duplicate Rows",
        "check_id": 2,
        "status": status,
        "severity": severity,
        "affected_columns": ["__all__"],
        "details": (
            f"Found {duplicate_count} duplicate rows "
            f"({duplicate_ratio:.2%} of data)."
        ),
        "sample_values": {"duplicate_indices": dup_indices},
        "metrics": {
            "duplicate_count": int(duplicate_count),
            "duplicate_ratio": round(float(duplicate_ratio), 4),
            "total_rows": int(total_rows),
        },
    }


def check_data_type_inconsistencies(df: pd.DataFrame) -> Dict[str, Any]:
    """Check 3: Detect mixed types within columns."""
    issues = {}
    for col in df.columns:
        inferred_types = df[col].apply(type).value_counts()
        if len(inferred_types) > 1:
            # Multiple types found in one column
            dominant_type = inferred_types.index[0]
            dominant_count = inferred_types.iloc[0]
            other_types = inferred_types.iloc[1:].to_dict()
            type_names = {str(t): int(c) for t, c in other_types.items()}
            issues[col] = {
                "dominant_type": str(dominant_type.__name__),
                "dominant_count": int(dominant_count),
                "mixed_types": type_names,
            }

    affected = list(issues.keys())

    if len(affected) > 3:
        status = "fail"
        severity = "warning"
    elif affected:
        status = "warn"
        severity = "warning"
    else:
        status = "pass"
        severity = "info"

    return {
        "check_name": "Data Type Inconsistencies",
        "check_id": 3,
        "status": status,
        "severity": severity,
        "affected_columns": affected,
        "details": (
            f"Found {len(affected)} columns with mixed data types."
        ),
        "sample_values": issues,
        "metrics": {
            "columns_with_mixed_types": len(affected),
            "total_columns": len(df.columns),
        },
    }


def check_out_of_range_values(df: pd.DataFrame) -> Dict[str, Any]:
    """Check 4: Detect values outside expected ranges using IQR."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    issues = {}

    for col in numeric_cols:
        col_data = df[col].dropna()
        if len(col_data) < 10:
            continue
        Q1 = col_data.quantile(0.25)
        Q3 = col_data.quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - T["outlier_iqr_multiplier"] * IQR
        upper = Q3 + T["outlier_iqr_multiplier"] * IQR
        out_of_range = col_data[(col_data < lower) | (col_data > upper)]
        if len(out_of_range) > 0:
            issues[col] = {
                "count": int(len(out_of_range)),
                "ratio": round(float(len(out_of_range) / len(col_data)), 4),
                "range": [round(float(lower), 2), round(float(upper), 2)],
                "min_value": round(float(col_data.min()), 2),
                "max_value": round(float(col_data.max()), 2),
                "sample_values": out_of_range.head(5).tolist(),
            }

    affected = list(issues.keys())

    if affected:
        # Check severity based on proportion
        max_ratio = max(v["ratio"] for v in issues.values())
        if max_ratio > 0.05:
            severity = "critical"
            status = "fail"
        else:
            severity = "warning"
            status = "warn"
    else:
        severity = "info"
        status = "pass"

    return {
        "check_name": "Out-of-Range Values",
        "check_id": 4,
        "status": status,
        "severity": severity,
        "affected_columns": affected,
        "details": (
            f"Found {sum(v['count'] for v in issues.values())} values "
            f"outside expected range across {len(affected)} columns."
        ),
        "sample_values": {
            col: v["sample_values"] for col, v in issues.items()
        },
        "metrics": {
            "columns_with_outliers": len(affected),
            "total_outliers": sum(v["count"] for v in issues.values()),
        },
    }


def check_format_pattern_violations(df: pd.DataFrame) -> Dict[str, Any]:
    """Check 5: Detect format/pattern violations (email, phone, date)."""
    issues = {}
    email_re = re.compile(T["email_regex"])
    phone_re = re.compile(T["phone_regex"])

    for col in df.columns:
        # Skip numeric columns — only check string/object columns for format patterns
        if not pd.api.types.is_string_dtype(df[col]) and df[col].dtype not in ('object', 'string'):
            continue

        # Handle NaN/NA values safely by converting to string and filtering
        col_clean = df[col].dropna().astype(str)
        if len(col_clean) == 0:
            continue

        sample_vals = col_clean.head(20).tolist()

        # Email detection heuristic
        at_sign_count = sum(1 for v in sample_vals if "@" in v)
        if at_sign_count > len(sample_vals) * 0.3:
            # This column looks like emails
            invalid = col_clean[~col_clean.str.match(email_re)]
            if len(invalid) > 0:
                issues[col] = {
                    "pattern": "email",
                    "invalid_count": int(len(invalid)),
                    "invalid_ratio": round(float(len(invalid) / len(col_clean)), 4),
                    "sample_invalid": invalid.head(5).tolist(),
                }

        # Phone detection heuristic
        digit_only = [re.sub(r"\D", "", v) for v in sample_vals]
        long_digit_count = sum(1 for d in digit_only if len(d) >= 7)
        if long_digit_count > len(sample_vals) * 0.3:
            invalid = col_clean[~col_clean.str.match(phone_re)]
            if len(invalid) > 0:
                issues[col] = {
                    "pattern": "phone",
                    "invalid_count": int(len(invalid)),
                    "invalid_ratio": round(float(len(invalid) / len(col_clean)), 4),
                    "sample_invalid": invalid.head(5).tolist(),
                }

        # Date detection heuristic
        date_pattern = re.compile(
            r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
        )
        date_match_count = sum(1 for v in sample_vals if date_pattern.search(v))
        if date_match_count > len(sample_vals) * 0.3:
            invalid_dates = []
            for v in col_clean:
                if date_pattern.search(v):
                    parsed = False
                    for fmt in T["date_formats"]:
                        try:
                            datetime.strptime(v, fmt)
                            parsed = True
                            break
                        except (ValueError, TypeError):
                            continue
                    if not parsed:
                        invalid_dates.append(v)
            if invalid_dates:
                issues[col] = {
                    "pattern": "date",
                    "invalid_count": len(invalid_dates),
                    "invalid_ratio": round(float(len(invalid_dates) / len(col_clean)), 4),
                    "sample_invalid": invalid_dates[:5],
                }

    affected = list(issues.keys())

    if affected:
        worst_ratio = max(v["invalid_ratio"] for v in issues.values())
        if worst_ratio > 0.1:
            status = "fail"
            severity = "critical"
        else:
            status = "warn"
            severity = "warning"
    else:
        status = "pass"
        severity = "info"

    return {
        "check_name": "Format / Pattern Violations",
        "check_id": 5,
        "status": status,
        "severity": severity,
        "affected_columns": affected,
        "details": (
            f"Found {len(affected)} columns with format/pattern violations "
            f"(email, phone, or date formats)."
        ),
        "sample_values": {
            col: issues[col].get("sample_invalid", [])
            for col in affected
        },
        "metrics": {
            "columns_with_violations": len(affected),
            "violations_by_pattern": {
                issues[c]["pattern"]: issues[c]["invalid_count"]
                for c in affected
            },
        },
    }


def check_outliers_iqr_zscore(df: pd.DataFrame) -> Dict[str, Any]:
    """Check 6: Outlier detection using IQR and Z-score methods."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    issues = {}

    for col in numeric_cols:
        col_data = df[col].dropna()
        if len(col_data) < 10:
            continue

        # Z-score method
        z_scores = np.abs(scipy_stats.zscore(col_data, nan_policy="omit"))
        zscore_outliers = np.sum(z_scores > T["outlier_zscore_threshold"])

        # IQR method
        Q1 = col_data.quantile(0.25)
        Q3 = col_data.quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - T["outlier_iqr_multiplier"] * IQR
        upper = Q3 + T["outlier_iqr_multiplier"] * IQR
        iqr_outliers = ((col_data < lower) | (col_data > upper)).sum()

        total_outliers = max(zscore_outliers, iqr_outliers)
        outlier_ratio = total_outliers / len(col_data)

        if outlier_ratio > 0.01:  # >1% outliers
            outlier_vals = col_data[
                (np.abs(scipy_stats.zscore(col_data, nan_policy="omit"))
                 > T["outlier_zscore_threshold"])
            ]
            issues[col] = {
                "zscore_outliers": int(zscore_outliers),
                "iqr_outliers": int(iqr_outliers),
                "outlier_ratio": round(float(outlier_ratio), 4),
                "sample_outliers": outlier_vals.head(5).tolist(),
            }

    affected = list(issues.keys())

    if affected:
        max_ratio = max(v["outlier_ratio"] for v in issues.values())
        if max_ratio > 0.05:
            status = "fail"
            severity = "critical"
        else:
            status = "warn"
            severity = "warning"
    else:
        status = "pass"
        severity = "info"

    return {
        "check_name": "Outlier Detection (IQR / Z-Score)",
        "check_id": 6,
        "status": status,
        "severity": severity,
        "affected_columns": affected,
        "details": (
            f"Found {len(affected)} columns with significant outliers."
        ),
        "sample_values": {
            col: issues[col]["sample_outliers"] for col in affected
        },
        "metrics": {
            "columns_with_outliers": len(affected),
            "total_outliers": sum(v["zscore_outliers"] for v in issues.values()),
            "outlier_methods": ["IQR", "Z-Score"],
        },
    }


def check_uniqueness_cardinality(df: pd.DataFrame) -> Dict[str, Any]:
    """Check 7: Uniqueness and cardinality analysis."""
    total_rows = len(df)
    issues = {}

    for col in df.columns:
        unique_count = df[col].nunique(dropna=False)
        unique_ratio = unique_count / total_rows if total_rows > 0 else 0

        if unique_ratio > T["high_cardinality_ratio"]:
            issues[col] = {
                "issue": "high_cardinality",
                "unique_count": int(unique_count),
                "unique_ratio": round(float(unique_ratio), 4),
                "detail": "Nearly all values are unique (potential ID column or key)",
            }
        elif unique_ratio < T["low_cardinality_ratio"] and unique_count > 0:
            issues[col] = {
                "issue": "low_cardinality",
                "unique_count": int(unique_count),
                "unique_ratio": round(float(unique_ratio), 4),
                "detail": "Very few unique values (potential constant or categorical)",
            }

    affected = list(issues.keys())
    high_card = [c for c in affected if issues[c]["issue"] == "high_cardinality"]
    low_card = [c for c in affected if issues[c]["issue"] == "low_cardinality"]

    if high_card and not low_card:
        status = "warn"
        severity = "info"
    elif low_card:
        status = "warn"
        severity = "info"
    else:
        status = "pass"
        severity = "info"

    return {
        "check_name": "Uniqueness / Cardinality",
        "check_id": 7,
        "status": status,
        "severity": severity,
        "affected_columns": affected,
        "details": (
            f"High cardinality: {len(high_card)} columns. "
            f"Low cardinality: {len(low_card)} columns."
        ),
        "sample_values": {
            col: {
                "issue": issues[col]["issue"],
                "unique_count": issues[col]["unique_count"],
            }
            for col in affected
        },
        "metrics": {
            "high_cardinality_columns": len(high_card),
            "low_cardinality_columns": len(low_card),
            "avg_cardinality": round(
                float(df.select_dtypes(include=[np.number]).nunique().mean()),
                2,
            ) if len(df.select_dtypes(include=[np.number]).columns) > 0 else 0,
        },
    }


def check_cross_column_consistency(df: pd.DataFrame) -> Dict[str, Any]:
    """Check 8: Cross-column consistency checks."""
    issues = []

    # Rule 1: If a column contains sum/aggregate info, check consistency
    # (e.g., total = part1 + part2)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Rule 2: Check for columns with same info but different formats
    # (e.g., dates in different formats)
    str_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()

    # Rule 3: Check for columns that should have 1:1 mapping
    for i, col1 in enumerate(df.columns):
        for j, col2 in enumerate(df.columns):
            if j <= i:
                continue
            # Check if two columns are perfectly correlated (possible duplicate)
            if col1 in numeric_cols and col2 in numeric_cols:
                corr = df[[col1, col2]].dropna().corr().iloc[0, 1]
                if abs(corr) > 0.99 and abs(corr) < 1.0:
                    issues.append({
                        "type": "high_correlation",
                        "columns": [col1, col2],
                        "correlation": round(float(corr), 4),
                        "detail": f"Columns '{col1}' and '{col2}' are nearly perfectly correlated (r={corr:.3f})",
                    })

    # Rule 4: Check for contradictory conditional values
    # (e.g., age < 0 but has children)
    for col in numeric_cols:
        neg_count = (df[col] < 0).sum()
        if neg_count > 0:
            issues.append({
                "type": "negative_values",
                "columns": [col],
                "count": int(neg_count),
                "detail": f"Column '{col}' has {neg_count} negative values",
            })

    affected = list(set(
        col for issue in issues for col in issue["columns"]
    ))

    if len(issues) > 2:
        status = "warn"
        severity = "warning"
    elif issues:
        status = "warn"
        severity = "info"
    else:
        status = "pass"
        severity = "info"

    return {
        "check_name": "Cross-Column Consistency",
        "check_id": 8,
        "status": status,
        "severity": severity,
        "affected_columns": affected,
        "details": f"Found {len(issues)} consistency issues across columns.",
        "sample_values": issues,
        "metrics": {
            "consistency_issues": len(issues),
            "issue_types": list(set(i["type"] for i in issues)),
        },
    }


def check_skewness_kurtosis(df: pd.DataFrame) -> Dict[str, Any]:
    """Check 9: Skewness and kurtosis distribution checks."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    issues = {}

    for col in numeric_cols:
        col_data = df[col].dropna()
        if len(col_data) < 10:
            continue
        skew = scipy_stats.skew(col_data)
        kurt = scipy_stats.kurtosis(col_data)  # excess kurtosis

        col_issues = {}
        if abs(skew) > T["skewness_threshold"]:
            col_issues["skewness"] = round(float(skew), 3)
        if abs(kurt) > T["kurtosis_threshold"]:
            col_issues["kurtosis"] = round(float(kurt), 3)

        if col_issues:
            issues[col] = col_issues

    affected = list(issues.keys())

    if affected:
        skew_count = sum(1 for v in issues.values() if "skewness" in v)
        kurt_count = sum(1 for v in issues.values() if "kurtosis" in v)
        if skew_count + kurt_count > len(numeric_cols) * 0.3:
            status = "warn"
            severity = "warning"
        else:
            status = "warn"
            severity = "info"
    else:
        status = "pass"
        severity = "info"

    return {
        "check_name": "Skewness / Kurtosis Distribution",
        "check_id": 9,
        "status": status,
        "severity": severity,
        "affected_columns": affected,
        "details": (
            f"Skewed: {sum(1 for v in issues.values() if 'skewness' in v)} cols. "
            f"High kurtosis: {sum(1 for v in issues.values() if 'kurtosis' in v)} cols."
        ),
        "sample_values": {
            col: {
                k: v for k, v in vals.items()
            }
            for col, vals in issues.items()
        },
        "metrics": {
            "skewed_columns": sum(1 for v in issues.values() if "skewness" in v),
            "high_kurtosis_columns": sum(1 for v in issues.values() if "kurtosis" in v),
        },
    }


# ──────────────────────────────────────────
# Aggregate Runner
# ──────────────────────────────────────────

ALL_CHECKS = [
    check_missing_values,
    check_duplicates,
    check_data_type_inconsistencies,
    check_out_of_range_values,
    check_format_pattern_violations,
    check_outliers_iqr_zscore,
    check_uniqueness_cardinality,
    check_cross_column_consistency,
    check_skewness_kurtosis,
]


def run_all_quality_checks(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Run all 9 quality checks on the DataFrame.

    Returns a list of structured result dictionaries, one per check.
    """
    results = []
    for check_fn in ALL_CHECKS:
        try:
            result = check_fn(df)
            results.append(result)
        except Exception as e:
            results.append({
                "check_name": check_fn.__name__.replace("check_", "").replace("_", " ").title(),
                "check_id": ALL_CHECKS.index(check_fn) + 1,
                "status": "error",
                "severity": "warning",
                "affected_columns": [],
                "details": f"Check failed with error: {str(e)}",
                "sample_values": {},
                "metrics": {"error": str(e)},
            })
    return results


def calculate_quality_score(results: List[Dict[str, Any]]) -> float:
    """Calculate overall data quality score (0-100)."""
    if not results:
        return 100.0

    score = 100.0
    penalties = {
        "fail": {"critical": 10, "warning": 8, "info": 3},
        "warn": {"critical": 5, "warning": 3, "info": 2},
        "pass": {"critical": 0, "warning": 0, "info": 0},
        "error": {"critical": 3, "warning": 2, "info": 1},
    }

    for r in results:
        status = r.get("status", "pass")
        severity = r.get("severity", "info")
        penalty = penalties.get(status, {}).get(severity, 0)
        score -= penalty

    return max(0.0, round(score, 1))

