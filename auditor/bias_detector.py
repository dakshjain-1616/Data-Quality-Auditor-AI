"""
NEO Data Quality Auditor - Bias Detection Module

Detects demographic bias using:
- Demographic Parity Ratio (DPR)
- Disparate Impact (DI)
- Group fairness metrics across specified sensitive attributes
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple

from config import BIAS_PARAMS as BP


def _auto_detect_sensitive_columns(df: pd.DataFrame) -> List[str]:
    """Auto-detect columns that may represent sensitive attributes."""
    sensitive_cols = []
    for col in df.columns:
        col_lower = col.lower().replace("_", ".").replace(" ", ".")
        for keyword in BP["sensitive_keywords"]:
            if keyword in col_lower:
                sensitive_cols.append(col)
                break
    return sensitive_cols


def _find_target_column(df: pd.DataFrame) -> Optional[str]:
    """Heuristically find a target/outcome column for bias analysis.
    
    Prefers binary columns (nunique==2) that match target keywords first,
    then falls back to keyword matches with up to 20 unique values,
    then falls back to the first numeric column.
    """
    target_keywords = [
        "target", "label", "outcome", "approved", "decision", "score",
        "result", "class", "prediction", "response", "rating", "income",
        "salary", "admitted", "hired", "promoted", "default",
    ]
    
    binary_candidates = []
    multiclass_candidates = []
    
    for col in df.columns:
        col_lower = col.lower().replace("_", "").replace(" ", "")
        for kw in target_keywords:
            if kw in col_lower:
                unique_vals = df[col].nunique(dropna=False)
                if unique_vals == 2:
                    binary_candidates.append(col)
                elif unique_vals <= 20:
                    multiclass_candidates.append(col)
                break  # Only count the first keyword match per column
    
    # Prefer binary columns (nunique==2) over multi-class ones
    if binary_candidates:
        return binary_candidates[0]
    if multiclass_candidates:
        return multiclass_candidates[0]
    
    # Fall back to first numeric column
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        return numeric_cols[0]
    return None


def _binarize_target(df: pd.DataFrame, target_col: str) -> pd.Series:
    """Convert target to binary favorable/unfavorable."""
    y = df[target_col]
    if y.dtype == "object" or y.dtype.name == "category":
        # If categorical, treat most common value as favorable
        most_common = y.mode().iloc[0] if len(y.mode()) > 0 else y.iloc[0]
        return (y == most_common).astype(int)
    else:
        # If binary (0/1), treat 1 as favorable directly
        if y.nunique() == 2 and set(y.dropna().unique()) <= {0, 1}:
            return y.astype(int)
        # If numeric, treat values above median as favorable
        median = y.median()
        return (y >= median).astype(int)


def _validate_group(group_series: pd.Series, min_size: int) -> bool:
    """Check if group has minimum size for statistical validity."""
    return len(group_series.dropna()) >= min_size


def demographic_parity_ratio(
    df: pd.DataFrame,
    sensitive_col: str,
    target_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Calculate demographic parity ratio across groups.

    DPR = P(Y=1 | Group=A) / P(Y=1 | Group=B)
    Acceptable range: 0.8 - 1.25 (80% rule)
    """
    if target_col is None:
        target_col = _find_target_column(df)
        if target_col is None:
            return {
                "metric": "demographic_parity_ratio",
                "sensitive_column": sensitive_col,
                "status": "error",
                "details": "No target/outcome column found for bias analysis.",
                "groups": {},
            }

    y = _binarize_target(df, target_col)
    groups = df[sensitive_col].dropna()

    group_rates = {}
    reference_group = None
    reference_rate = None

    for group_val in groups.unique():
        mask = groups == group_val
        group_y = y.loc[groups[mask].index]
        if not _validate_group(group_y, BP["min_group_size"]):
            continue
        group_rate = group_y.mean()
        group_rates[str(group_val)] = {
            "count": int(len(group_y)),
            "positive_rate": round(float(group_rate), 4),
            "positive_count": int(group_y.sum()),
        }
        if reference_group is None or group_rate > reference_rate if reference_rate is not None else True:
            reference_group = str(group_val)
            reference_rate = group_rate

    # Calculate DPR against the highest-rate group
    parity_ratios = {}
    for g, info in group_rates.items():
        if reference_rate and reference_rate > 0:
            pr = info["positive_rate"] / reference_rate
        else:
            pr = 1.0
        parity_ratios[g] = round(float(pr), 4)

    # Determine if bias exists
    flagged_groups = []
    for g, pr in parity_ratios.items():
        if pr < BP["demographic_parity_ratio_lower"] or pr > BP["demographic_parity_ratio_upper"]:
            flagged_groups.append(g)

    if flagged_groups:
        status = "fail"
        severity = "warning"
    else:
        status = "pass"
        severity = "info"

    return {
        "metric": "demographic_parity_ratio",
        "sensitive_column": sensitive_col,
        "target_column": target_col,
        "status": status,
        "severity": severity,
        "reference_group": reference_group,
        "details": (
            f"Groups with potential bias: {len(flagged_groups)}. "
            f"Acceptable DPR range: [{BP['demographic_parity_ratio_lower']}, "
            f"{BP['demographic_parity_ratio_upper']}]"
        ),
        "groups": group_rates,
        "parity_ratios": parity_ratios,
        "flagged_groups": flagged_groups,
        "metrics": {
            "num_groups": len(group_rates),
            "min_parity_ratio": min(parity_ratios.values()) if parity_ratios else 1.0,
            "max_parity_ratio": max(parity_ratios.values()) if parity_ratios else 1.0,
            "flagged_groups_count": len(flagged_groups),
        },
    }


def disparate_impact(
    df: pd.DataFrame,
    sensitive_col: str,
    target_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Calculate disparate impact ratio.

    DI = min(P(Y=1|Group)) / max(P(Y=1|Group))
    Values < 0.8 indicate adverse impact.
    """
    if target_col is None:
        target_col = _find_target_column(df)
        if target_col is None:
            return {
                "metric": "disparate_impact",
                "sensitive_column": sensitive_col,
                "status": "error",
                "details": "No target/outcome column found for bias analysis.",
                "groups": {},
            }

    y = _binarize_target(df, target_col)
    groups = df[sensitive_col].dropna()

    group_rates = {}
    for group_val in groups.unique():
        mask = groups == group_val
        group_y = y.loc[groups[mask].index]
        if not _validate_group(group_y, BP["min_group_size"]):
            continue
        rate = group_y.mean()
        group_rates[str(group_val)] = round(float(rate), 4)

    if len(group_rates) < 2:
        return {
            "metric": "disparate_impact",
            "sensitive_column": sensitive_col,
            "status": "pass",
            "severity": "info",
            "details": "Insufficient groups for disparate impact analysis.",
            "groups": group_rates,
        }

    min_rate = min(group_rates.values())
    max_rate = max(group_rates.values())
    di_ratio = min_rate / max_rate if max_rate > 0 else 1.0

    if di_ratio < BP["disparate_impact_lower"]:
        status = "fail"
        severity = "warning"
    else:
        status = "pass"
        severity = "info"

    return {
        "metric": "disparate_impact",
        "sensitive_column": sensitive_col,
        "target_column": target_col,
        "status": status,
        "severity": severity,
        "details": (
            f"Disparate Impact Ratio: {di_ratio:.4f}. "
            f"Threshold: {BP['disparate_impact_lower']}. "
            f"{'Adverse impact detected!' if di_ratio < BP['disparate_impact_lower'] else 'No adverse impact.'}"
        ),
        "groups": group_rates,
        "metrics": {
            "disparate_impact_ratio": round(float(di_ratio), 4),
            "min_group_rate": round(float(min_rate), 4),
            "max_group_rate": round(float(max_rate), 4),
            "passes_threshold": di_ratio >= BP["disparate_impact_lower"],
        },
    }


def group_fairness_summary(
    df: pd.DataFrame,
    sensitive_col: str,
    target_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute comprehensive group fairness metrics."""
    if target_col is None:
        target_col = _find_target_column(df)
        if target_col is None:
            return {
                "metric": "group_fairness_summary",
                "sensitive_column": sensitive_col,
                "status": "error",
                "details": "No target column found.",
            }

    y = _binarize_target(df, target_col)
    groups = df[sensitive_col].dropna()

    group_stats = {}
    total_positive_rate = y.mean()

    for group_val in groups.unique():
        mask = groups == group_val
        group_y = y.loc[groups[mask].index]
        if not _validate_group(group_y, BP["min_group_size"]):
            continue

        group_rate = group_y.mean()
        representation = len(group_y) / len(y)
        std_err = np.sqrt(group_rate * (1 - group_rate) / len(group_y))

        group_stats[str(group_val)] = {
            "count": int(len(group_y)),
            "representation": round(float(representation), 4),
            "positive_rate": round(float(group_rate), 4),
            "positive_count": int(group_y.sum()),
            "std_error": round(float(std_err), 4),
            "diff_from_population": round(float(group_rate - total_positive_rate), 4),
        }

    return {
        "metric": "group_fairness_summary",
        "sensitive_column": sensitive_col,
        "target_column": target_col,
        "status": "pass" if len(group_stats) > 0 else "error",
        "severity": "info",
        "details": (
            f"Fairness analysis across {len(group_stats)} groups in '{sensitive_col}'."
        ),
        "groups": group_stats,
        "metrics": {
            "num_groups": len(group_stats),
            "population_positive_rate": round(float(total_positive_rate), 4),
            "min_group_rate": round(float(min(g["positive_rate"] for g in group_stats.values())), 4) if group_stats else 0,
            "max_group_rate": round(float(max(g["positive_rate"] for g in group_stats.values())), 4) if group_stats else 0,
        },
    }


def run_all_bias_checks(
    df: pd.DataFrame,
    sensitive_columns: Optional[List[str]] = None,
    target_column: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Run all bias checks on detected or specified sensitive columns.

    Args:
        df: Input DataFrame
        sensitive_columns: List of sensitive attribute column names.
                           If None, auto-detect.
        target_column: Target/outcome column. If None, auto-detect.

    Returns:
        List of bias check result dictionaries.
    """
    if sensitive_columns is None:
        sensitive_columns = _auto_detect_sensitive_columns(df)

    if not sensitive_columns:
        return [{
            "metric": "no_sensitive_columns",
            "status": "pass",
            "severity": "info",
            "details": "No sensitive demographic columns detected in the dataset.",
        }]

    results = []
    for col in sensitive_columns:
        results.append(demographic_parity_ratio(df, col, target_column))
        results.append(disparate_impact(df, col, target_column))
        results.append(group_fairness_summary(df, col, target_column))

    return results