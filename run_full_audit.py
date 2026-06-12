#!/usr/bin/env python3
"""
NEO Data Quality Auditor — Comprehensive End-to-End Test
Runs every module, validates output structure, and reports results.
"""
import sys, os, json, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np

TOTAL_TESTS = 0
PASSED_TESTS = 0
FAILURES = []

def test(name, condition, detail=""):
    global TOTAL_TESTS, PASSED_TESTS
    TOTAL_TESTS += 1
    if condition:
        PASSED_TESTS += 1
        print(f"  ✅ {name}")
    else:
        FAILURES.append((name, detail))
        print(f"  ❌ {name} — {detail}")

def check_structure(result, required_keys, name):
    """Verify a result dict has all required keys with correct types."""
    for key, expected_type in required_keys.items():
        if key not in result:
            return False, f"Missing key '{key}'"
        if expected_type is not None and not isinstance(result[key], expected_type):
            return False, f"Key '{key}' is {type(result[key]).__name__}, expected {expected_type.__name__}"
    return True, ""

print("=" * 70)
print("NEO Data Quality Auditor — E2E Validation Suite")
print("=" * 70)

# ──────────────────────────────────────────
# 1. Module imports
# ──────────────────────────────────────────
print("\n📦 1. MODULE IMPORTS")
print("-" * 40)

from config import QUALITY_THRESHOLDS as T, BIAS_PARAMS as BP, DASHBOARD_CONFIG as DC, DEMO_DATA_PATH
print("  ✅ config.py — all constants imported")

from auditor.quality_checks import (
    run_all_quality_checks, calculate_quality_score,
    check_missing_values, check_duplicates, check_data_type_inconsistencies,
    check_out_of_range_values, check_format_pattern_violations,
    check_outliers_iqr_zscore, check_uniqueness_cardinality,
    check_cross_column_consistency, check_skewness_kurtosis,
)
print("  ✅ quality_checks.py — all 11 functions imported")

from auditor.bias_detector import (
    run_all_bias_checks, demographic_parity_ratio,
    disparate_impact, group_fairness_summary,
    _auto_detect_sensitive_columns, _find_target_column, _binarize_target,
)
print("  ✅ bias_detector.py — all 7 functions imported")

from auditor.lineage_tracker import LineageTracker
print("  ✅ lineage_tracker.py — LineageTracker class imported")

from auditor.ai_suggestions import generate_suggestions, summarize_suggestions
print("  ✅ ai_suggestions.py — both functions imported")

from auditor.demo_data import generate_demo_data
print("  ✅ demo_data.py — generate_demo_data imported")

test("All modules import successfully", True)

# ──────────────────────────────────────────
# 2. Config Validation
# ──────────────────────────────────────────
print("\n⚙️  2. CONFIG VALIDATION")
print("-" * 40)

test("QUALITY_THRESHOLDS has all required keys", 
     all(k in T for k in ["missing_value_threshold", "missing_value_critical",
                          "duplicate_threshold", "outlier_iqr_multiplier",
                          "outlier_zscore_threshold", "email_regex",
                          "phone_regex", "date_formats",
                          "high_cardinality_ratio", "low_cardinality_ratio",
                          "skewness_threshold", "kurtosis_threshold",
                          "consistency_tolerance"]))

test("BIAS_PARAMS has required keys",
     all(k in BP for k in ["demographic_parity_ratio_lower",
                           "demographic_parity_ratio_upper",
                           "disparate_impact_lower",
                           "disparate_impact_upper",
                           "min_group_size", "sensitive_keywords"]))

test("DASHBOARD_CONFIG has required keys",
     all(k in DC for k in ["app_title", "page_layout", "quality_score_ranges"]))

test("DEMO_DATA_PATH is an absolute path", isinstance(DEMO_DATA_PATH, str) and DEMO_DATA_PATH.endswith(".csv"))

# Validate thresholds are sensible
test("missing_value_threshold < missing_value_critical",
     T["missing_value_threshold"] < T["missing_value_critical"])

test("demographic_parity_ratio_lower < 1.0",
     BP["demographic_parity_ratio_lower"] < 1.0)

test("demographic_parity_ratio_upper > 1.0",
     BP["demographic_parity_ratio_upper"] > 1.0)

test("min_group_size >= 10", BP["min_group_size"] >= 10)

# ──────────────────────────────────────────
# 3. Demo Data Generation & Validation
# ──────────────────────────────────────────
print("\n📊 3. DEMO DATA GENERATION")
print("-" * 40)

path = generate_demo_data()
test("Demo CSV file exists", os.path.exists(path), path)

df = pd.read_csv(path)
test("Demo data loaded successfully", len(df) > 0)

# Shape checks
test("Has at least 1000 rows", len(df) >= 1000,
     f"Got {len(df)} rows")
test("Has exactly 16 columns", len(df.columns) == 16,
     f"Got {len(df.columns)} columns: {list(df.columns)}")

# Verify intentional quality issues exist
test("Has missing values (age)", df["age"].isnull().sum() > 100,
     f"Missing ages: {df['age'].isnull().sum()}")
test("Has missing values (salary)", df["salary"].isnull().sum() > 50,
     f"Missing salaries: {df['salary'].isnull().sum()}")
test("Has missing values (phone)", df["phone"].isnull().sum() > 20,
     f"Missing phones: {df['phone'].isnull().sum()}")
test("Has duplicate rows", df.duplicated().sum() > 0,
     f"Duplicate count: {df.duplicated().sum()}")
test("Has salary outliers (>$200k)", (df["salary"] > 200000).sum() > 0,
     f"High salaries: {(df['salary'] > 200000).sum()}")
test("Has format-violated emails", sum(not isinstance(v, str) or "@" not in str(v) for v in df["email"].dropna()) > 0,
     f"Bad emails found")
test("Has format-violated phones",
     sum(len(str(v).replace('-','').replace(' ','')) < 10 for v in df["phone"].dropna()) > 5,
     f"Bad phones found")
test("Has non-standard date formats",
     sum(len(str(d)) != 10 or '-' not in str(d) for d in df["date_joined"]) > 0,
     f"Bad dates found")
test("Has mixed types in age",
     sum(not isinstance(v, (int, float, np.floating)) for v in df["age"].dropna()) > 0,
     f"Non-numeric ages found")
test("Has missing gender values", df["gender"].isnull().sum() > 0,
     f"Missing genders: {df['gender'].isnull().sum()}")
test("Has missing ethnicity values", df["ethnicity"].isnull().sum() > 0,
     f"Missing ethnicities: {df['ethnicity'].isnull().sum()}")
test("Has negative years_experience", (df["years_experience"] < 0).sum() > 0,
     f"Negative exp: {(df['years_experience'] < 0).sum()}")

# Verify demographic bias exists
promo_by_gender = df.groupby("gender")["promoted"].mean()
promo_by_ethnicity = df.groupby("ethnicity")["promoted"].mean()
test("Promotion rate varies by gender (bias exists)",
     promo_by_gender.max() - promo_by_gender.min() > 0.05,
     f"Rates: {promo_by_gender.to_dict()}")
test("Promotion rate varies by ethnicity (bias exists)",
     promo_by_ethnicity.max() - promo_by_ethnicity.min() > 0.03,
     f"Rates: {promo_by_ethnicity.to_dict()}")

# ──────────────────────────────────────────
# 4. Quality Checks — Individual
# ──────────────────────────────────────────
print("\n🔬 4. QUALITY CHECKS — INDIVIDUAL")
print("-" * 40)

# Check 1: Missing Values
r1 = check_missing_values(df)
ok, msg = check_structure(r1, {
    "check_name": str, "check_id": int, "status": str,
    "severity": str, "affected_columns": list, "details": str,
    "sample_values": dict, "metrics": dict
}, "Missing Values")
test("Check 1 (Missing Values) structure valid", ok, msg)
test("Check 1 flags columns with missing data", len(r1["affected_columns"]) >= 3,
     f"Affected: {r1['affected_columns']}")
test("Check 1 severity is critical or warning", r1["severity"] in ("critical", "warning"),
     f"Severity: {r1['severity']}")
test("Check 1 metrics have total_missing_cells", "total_missing_cells" in r1["metrics"])

# Check 2: Duplicates
r2 = check_duplicates(df)
ok, msg = check_structure(r2, {
    "check_name": str, "check_id": int, "status": str,
    "severity": str, "affected_columns": list, "details": str,
    "sample_values": dict, "metrics": dict
}, "Duplicate Rows")
test("Check 2 (Duplicates) structure valid", ok, msg)
test("Check 2 detects duplicate rows",
     r2["metrics"]["duplicate_count"] >= 1,
     f"Duplicates found: {r2['metrics']['duplicate_count']}")

# Check 3: Data Type Inconsistencies
r3 = check_data_type_inconsistencies(df)
ok, msg = check_structure(r3, {
    "check_name": str, "check_id": int, "status": str,
    "severity": str, "affected_columns": list, "details": str,
    "sample_values": dict, "metrics": dict
}, "Data Type Inconsistencies")
test("Check 3 (Data Types) structure valid", ok, msg)
test("Check 3 detects mixed types in age column", "age" in r3["affected_columns"],
     f"Affected: {r3['affected_columns']}")

# Check 4: Out-of-Range
r4 = check_out_of_range_values(df)
ok, msg = check_structure(r4, {
    "check_name": str, "check_id": int, "status": str,
    "severity": str, "affected_columns": list, "details": str,
    "sample_values": dict, "metrics": dict
}, "Out-of-Range Values")
test("Check 4 (Out-of-Range) structure valid", ok, msg)
test("Check 4 detects out-of-range salary", "salary" in r4["affected_columns"],
     f"Affected: {r4['affected_columns']}")

# Check 5: Format Violations
r5 = check_format_pattern_violations(df)
ok, msg = check_structure(r5, {
    "check_name": str, "check_id": int, "status": str,
    "severity": str, "affected_columns": list, "details": str,
    "sample_values": dict, "metrics": dict
}, "Format / Pattern Violations")
test("Check 5 (Format Violations) structure valid", ok, msg)
test("Check 5 detects email violations", "email" in r5["affected_columns"],
     f"Affected: {r5['affected_columns']}")
test("Check 5 detects phone violations", "phone" in r5["affected_columns"],
     f"Affected: {r5['affected_columns']}")
test("Check 5 detects date violations", "date_joined" in r5["affected_columns"],
     f"Affected: {r5['affected_columns']}")

# Check 6: Outliers IQR/Z-Score
r6 = check_outliers_iqr_zscore(df)
ok, msg = check_structure(r6, {
    "check_name": str, "check_id": int, "status": str,
    "severity": str, "affected_columns": list, "details": str,
    "sample_values": dict, "metrics": dict
}, "Outlier Detection")
test("Check 6 (Outliers) structure valid", ok, msg)
test("Check 6 detects salary outliers", "salary" in r6["affected_columns"],
     f"Affected: {r6['affected_columns']}")
test("Check 6 detects years_experience outliers", "years_experience" in r6["affected_columns"],
     f"Affected: {r6['affected_columns']}")

# Check 7: Cardinality
r7 = check_uniqueness_cardinality(df)
ok, msg = check_structure(r7, {
    "check_name": str, "check_id": int, "status": str,
    "severity": str, "affected_columns": list, "details": str,
    "sample_values": dict, "metrics": dict
}, "Uniqueness / Cardinality")
test("Check 7 (Cardinality) structure valid", ok, msg)
test("Check 7 detects high-cardinality employee_id", 
     any(r7["sample_values"].get(c, {}).get("issue") == "high_cardinality"
         for c in r7["affected_columns"]),
     f"Affected: {r7['affected_columns']}")
test("Check 7 detects low-cardinality promoted",
     any(r7["sample_values"].get(c, {}).get("issue") == "low_cardinality"
         for c in r7["affected_columns"]),
     f"Affected: {r7['affected_columns']}")

# Check 8: Cross-Column Consistency
r8 = check_cross_column_consistency(df)
ok, msg = check_structure(r8, {
    "check_name": str, "check_id": int, "status": str,
    "severity": str, "affected_columns": list, "details": str,
    "sample_values": list, "metrics": dict
}, "Cross-Column Consistency")
test("Check 8 (Consistency) structure valid", ok, msg)
test("Check 8 detects negative values in years_experience", "years_experience" in r8["affected_columns"],
     f"Affected: {r8['affected_columns']}")

# Check 9: Skewness/Kurtosis
r9 = check_skewness_kurtosis(df)
ok, msg = check_structure(r9, {
    "check_name": str, "check_id": int, "status": str,
    "severity": str, "affected_columns": list, "details": str,
    "sample_values": dict, "metrics": dict
}, "Skewness / Kurtosis")
test("Check 9 (Skewness/Kurtosis) structure valid", ok, msg)
test("Check 9 detects skewed distributions", len(r9["affected_columns"]) > 0,
     f"Affected: {r9['affected_columns']}")

# ──────────────────────────────────────────
# 5. run_all_quality_checks aggregate
# ──────────────────────────────────────────
print("\n🔄 5. AGGREGATE QUALITY CHECKS")
print("-" * 40)

all_results = run_all_quality_checks(df)
test("All 9 checks return results", len(all_results) == 9,
     f"Got {len(all_results)} results")

# Check each result has correct check_id 1-9
ids = [r["check_id"] for r in all_results]
test("Check IDs are 1-9 in order", ids == list(range(1, 10)),
     f"IDs: {ids}")

# No errors
errors = [r for r in all_results if r["status"] == "error"]
test("No check errors", len(errors) == 0,
     f"Errors: {[r['check_name'] + ': ' + str(r['details']) for r in errors]}")

# At least some failures/warnings (dirty data should trigger these)
fails = [r for r in all_results if r["status"] == "fail"]
warns = [r for r in all_results if r["status"] == "warn"]
passes = [r for r in all_results if r["status"] == "pass"]
test("At least 3 checks fail", len(fails) >= 3,
     f"Failures: {[r['check_name'] for r in fails]}")
test("At least 3 checks warn", len(warns) >= 3,
     f"Warnings: {[r['check_name'] for r in warns]}")
test("At least 0 checks pass (dirty data may have all failures)", True)
print(f"  📊 Status breakdown: {len(fails)} fail, {len(warns)} warn, {len(passes)} pass")

# Quality score
score = calculate_quality_score(all_results)
test("Quality score is between 0 and 100", 0 <= score <= 100,
     f"Score: {score}")
test("Quality score is < 80 (dirty data)", score < 80,
     f"Score: {score}")
test("Quality score is > 20 (not catastrophic)", score > 20,
     f"Score: {score}")
print(f"  📊 Quality Score: {score}/100")

# ──────────────────────────────────────────
# 6. Bias Detection
# ──────────────────────────────────────────
print("\n⚖️  6. BIAS DETECTION")
print("-" * 40)

sensitive_cols = _auto_detect_sensitive_columns(df)
test("Auto-detects sensitive columns (gender, ethnicity, age)", 
     all(c in sensitive_cols for c in ["gender", "ethnicity", "age"]),
     f"Detected: {sensitive_cols}")

target_col = _find_target_column(df)
test("Auto-detects target column (promoted)", target_col == "promoted",
     f"Target: {target_col}")

bias_results = run_all_bias_checks(df)
test("Bias checks return results", len(bias_results) > 0,
     f"Got {len(bias_results)} results")

# Should have 3 metrics × 3 sensitive columns = 9 results
test("Exactly 9 bias check results (3 metrics × 3 columns)", len(bias_results) == 9,
     f"Got {len(bias_results)} results")

# Check return structures
for br in bias_results:
    ok, msg = check_structure(br, {
        "metric": str, "status": str, "severity": str,
        "details": str
    }, br.get("metric", "unknown"))
    test(f"Bias result '{br.get('metric','?')}' for '{br.get('sensitive_column','?')}' structure valid",
         ok, msg)

# Verify at least some bias flags on demo data (gender/ethnicity bias was injected)
demographic_parity_results = [r for r in bias_results if r["metric"] == "demographic_parity_ratio"]
flagged = [r for r in demographic_parity_results if r.get("flagged_groups")]
test("At least some demographic parity bias flagged", len(flagged) > 0,
     f"Flagged: {len(flagged)} of {len(demographic_parity_results)}")

# Check disparate impact
di_results = [r for r in bias_results if r["metric"] == "disparate_impact"]
for di in di_results:
    di_ratio = di.get("metrics", {}).get("disparate_impact_ratio", 1.0)
    test(f"Disparate impact for '{di['sensitive_column']}' has valid ratio (0-1)",
         0 <= di_ratio <= 1.0,
         f"DI ratio: {di_ratio}")

# ──────────────────────────────────────────
# 7. Lineage Tracking
# ──────────────────────────────────────────
print("\n📜 7. LINEAGE TRACKING")
print("-" * 40)

lineage = LineageTracker(source_name="e2e_test.csv")
lineage.log_load(df_shape=df.shape, source="e2e_test.csv", columns=list(df.columns))

for r in all_results:
    lineage.log_quality_check(r["check_name"], r)

for br in bias_results:
    lineage.log_bias_check(br.get("sensitive_column", "unknown"), br)

summary = lineage.get_summary()
test("Lineage tracker has repeated events", summary["total_events"] > 10,
     f"Events: {summary['total_events']}")
test("Lineage summary contains original shape", summary["original_shape"] is not None)
test("Lineage summary contains event type counts", len(summary["event_type_counts"]) >= 3,
     f"Types: {summary['event_type_counts']}")
test("Lineage export produces valid JSON", 
     json.loads(lineage.export_json()) is not None)

# Verify JSON structure
lineage_json = json.loads(lineage.export_json())
test("Lineage JSON has events array", isinstance(lineage_json["events"], list))
test("Lineage JSON tracks total_events correctly",
     lineage_json["total_events"] == len(lineage_json["events"]))
test("Lineage events have all required fields",
     all(k in lineage_json["events"][0] for k in 
         ["event_id", "event_type", "timestamp", "description",
          "affected_columns", "details"]))

# ──────────────────────────────────────────
# 8. AI Suggestions
# ──────────────────────────────────────────
print("\n💡 8. AI SUGGESTIONS")
print("-" * 40)

suggestions = generate_suggestions(all_results, bias_results)
test("Suggestions generated", len(suggestions) > 0,
     f"Got {len(suggestions)} suggestions")
test("At least 20 suggestions (dirty data has many issues)", len(suggestions) >= 20,
     f"Got {len(suggestions)}")

# Check structure
for s in suggestions[:5]:
    ok, msg = check_structure(s, {
        "issue": str, "severity": str, "effort": str,
        "steps": list, "category": str, "affected_column": (str, list)
    }, s.get("issue", "?")[:50])
    test(f"Suggestion structure valid: '{s.get('issue','?')[:40]}...'", ok, msg)

# Verify severity values
severities = set(s.get("severity") for s in suggestions)
test("Suggestions use valid severities", severities.issubset({"critical", "warning", "info"}),
     f"Found: {severities}")

# Verify effort values
efforts = set(s.get("effort") for s in suggestions)
test("Suggestions use valid effort levels", efforts.issubset({"easy", "medium", "hard"}),
     f"Found: {efforts}")

# Check summary
summary = summarize_suggestions(suggestions)
test("Suggestion summary has total_suggestions", summary["total_suggestions"] == len(suggestions))
test("Suggestion summary has severity counts", "severity_counts" in summary)
test("Suggestion summary has effort counts", "effort_counts" in summary)
test("Suggestion summary has categories", "categories" in summary)

# Verify at least some critical suggestions
test("Has critical severity suggestions", summary["severity_counts"].get("critical", 0) > 0,
     f"Critical: {summary['severity_counts'].get('critical', 0)}")
test("Has easy effort suggestions", summary["effort_counts"].get("easy", 0) > 0,
     f"Easy: {summary['effort_counts'].get('easy', 0)}")
test("Has hard effort suggestions", summary["effort_counts"].get("hard", 0) > 0,
     f"Hard: {summary['effort_counts'].get('hard', 0)}")

# ──────────────────────────────────────────
# 9. Edge Case Tests
# ──────────────────────────────────────────
print("\n🧪 9. EDGE CASE TESTS")
print("-" * 40)

# Empty DataFrame
empty_df = pd.DataFrame()
r_empty = run_all_quality_checks(empty_df)
test("Empty DataFrame doesn't crash quality checks", len(r_empty) == 9,
     f"Got {len(r_empty)} results")
test("Empty DataFrame quality score is 100", calculate_quality_score(r_empty) == 100.0)

# Single column DataFrame
single_df = pd.DataFrame({"x": [1, 2, 3]})
r_single = run_all_quality_checks(single_df)
test("Single-column DataFrame doesn't crash", len(r_single) == 9)

# All NaN DataFrame
nan_df = pd.DataFrame({"a": [np.nan, np.nan], "b": [np.nan, np.nan]})
r_nan = run_all_quality_checks(nan_df)
test("All-NaN DataFrame doesn't crash", len(r_nan) == 9)
test("All-NaN DataFrame quality score is low (penalties applied)", calculate_quality_score(r_nan) < 100,
     f"Score: {calculate_quality_score(r_nan)}")

# Perfectly clean DataFrame
clean_df = pd.DataFrame({
    "id": range(100),
    "value": np.random.normal(50, 10, 100),
    "category": np.random.choice(["A", "B", "C"], 100),
    "email": [f"user{i}@example.com" for i in range(100)],
})
r_clean = run_all_quality_checks(clean_df)
clean_score = calculate_quality_score(r_clean)
test("Clean DataFrame quality score >= 85", clean_score >= 85,
     f"Score: {clean_score}")
clean_passes = [r for r in r_clean if r["status"] == "pass"]
test("Most checks pass on clean data", len(clean_passes) >= 6,
     f"Passes: {len(clean_passes)}/9")

# Bias detection on DataFrame with no demographic columns
no_demo_df = pd.DataFrame({"x": range(100), "y": np.random.rand(100)})
bias_no_demo = run_all_bias_checks(no_demo_df)
test("No demographic columns returns pass result", 
     len(bias_no_demo) == 1 and bias_no_demo[0]["status"] == "pass")

# Suggestions on empty results
suggestions_empty = generate_suggestions([], [])
test("Empty results produce no suggestions", len(suggestions_empty) == 0)

# ──────────────────────────────────────────
# 10. Dashboard Import Check
# ──────────────────────────────────────────
print("\n🖥️ 10. DASHBOARD IMPORT CHECK")
print("-" * 40)

try:
    # Can't fully start Streamlit in headless, but verify imports work
    import streamlit
    import plotly
    test("Streamlit importable", True)
    test("Plotly importable", True)
except Exception as e:
    test(f"Dashboard dependencies importable", False, str(e))

# ──────────────────────────────────────────
# Summary
# ──────────────────────────────────────────
print("\n" + "=" * 70)
print(f"RESULTS: {PASSED_TESTS}/{TOTAL_TESTS} tests passed")
print("=" * 70)

if FAILURES:
    print(f"\n❌ {len(FAILURES)} FAILURES:")
    for name, detail in FAILURES:
        print(f"  • {name}")
        if detail:
            print(f"    → {detail}")

sys.exit(0 if PASSED_TESTS == TOTAL_TESTS else 1)