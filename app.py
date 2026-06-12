"""
NEO Data Quality Auditor AI - Streamlit Dashboard
Main entry point for the interactive dashboard.
"""

import os
import json
import tempfile
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    DASHBOARD_CONFIG as DC,
    DEMO_DATA_PATH,
)
from auditor.quality_checks import run_all_quality_checks, calculate_quality_score
from auditor.bias_detector import run_all_bias_checks
from auditor.lineage_tracker import LineageTracker
from auditor.ai_suggestions import generate_suggestions, summarize_suggestions
from auditor.demo_data import generate_demo_data

# ──────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────

st.set_page_config(
    page_title=DC["app_title"],
    page_icon=DC["app_icon"],
    layout=DC["page_layout"],
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(f"""
<style>
    .quality-score {{ font-size: 3rem; font-weight: bold; text-align: center; }}
    .metric-card {{ padding: 1rem; border-radius: 0.5rem; background: #f0f2f6; }}
    .severity-critical {{ color: {DC['critical_color']}; }}
    .severity-warning {{ color: {DC['warning_color']}; }}
    .severity-info {{ color: {DC['success_color']}; }}
    .stProgress > div > div > div > div {{ background-color: {DC['theme_color']}; }}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────
# Session State
# ──────────────────────────────────────────

def init_session_state():
    """Initialize session state variables."""
    if "df" not in st.session_state:
        st.session_state.df = None
    if "quality_results" not in st.session_state:
        st.session_state.quality_results = None
    if "bias_results" not in st.session_state:
        st.session_state.bias_results = None
    if "lineage" not in st.session_state:
        st.session_state.lineage = None
    if "suggestions" not in st.session_state:
        st.session_state.suggestions = None
    if "quality_score" not in st.session_state:
        st.session_state.quality_score = None
    if "data_source" not in st.session_state:
        st.session_state.data_source = None
    if "analysis_done" not in st.session_state:
        st.session_state.analysis_done = False


init_session_state()


# ──────────────────────────────────────────
# Data Loading Functions
# ──────────────────────────────────────────

@st.cache_data
def load_csv(uploaded_file) -> Optional[pd.DataFrame]:
    """Load CSV from uploaded file."""
    try:
        df = pd.read_csv(uploaded_file)
        return df
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")
        return None


def run_full_analysis(df: pd.DataFrame, source_name: str):
    """Run all quality checks, bias analysis, lineage tracking, and suggestions."""
    # Initialize lineage tracker
    lineage = LineageTracker(source_name=source_name)
    lineage.log_load(df_shape=df.shape, source=source_name, columns=list(df.columns))

    # Run quality checks
    with st.spinner("Running 9 quality checks..."):
        quality_results = run_all_quality_checks(df)
        quality_score = calculate_quality_score(quality_results)
        for result in quality_results:
            lineage.log_quality_check(result["check_name"], result)

    # Run bias detection
    with st.spinner("Analyzing demographic bias..."):
        bias_results = run_all_bias_checks(df)
        for result in bias_results:
            sensitive_col = result.get("sensitive_column", "unknown")
            lineage.log_bias_check(sensitive_col, result)

    # Generate suggestions
    with st.spinner("Generating AI cleaning suggestions..."):
        suggestions = generate_suggestions(quality_results, bias_results)

    # Store in session state
    st.session_state.df = df
    st.session_state.quality_results = quality_results
    st.session_state.bias_results = bias_results
    st.session_state.lineage = lineage
    st.session_state.suggestions = suggestions
    st.session_state.quality_score = quality_score
    st.session_state.data_source = source_name
    st.session_state.analysis_done = True


def run_analysis_with_demo_data():
    """Load demo data and run analysis."""
    if not os.path.exists(DEMO_DATA_PATH):
        with st.spinner("Generating demo data..."):
            generate_demo_data()
    df = pd.read_csv(DEMO_DATA_PATH)
    run_full_analysis(df, "demo_data.csv")


# ──────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/quality--v1.png", width=80)
    st.title("NEO Data Quality Auditor")
    st.markdown("---")

    # File upload
    st.subheader("📂 Upload Data")
    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
        help=f"Max file size: {DC['max_file_size_mb']}MB",
    )

    col1, col2 = st.columns(2)
    with col1:
        analyze_btn = st.button("🔍 Analyze", type="primary", use_container_width=True)
    with col2:
        demo_btn = st.button("📊 Use Demo Data", use_container_width=True)

    if analyze_btn and uploaded_file is not None:
        df = load_csv(uploaded_file)
        if df is not None:
            run_full_analysis(df, uploaded_file.name)

    if demo_btn:
        run_analysis_with_demo_data()

    # Show data summary if loaded
    if st.session_state.df is not None:
        st.markdown("---")
        st.subheader("📋 Data Summary")
        df = st.session_state.df
        st.write(f"**Rows:** {df.shape[0]:,}")
        st.write(f"**Columns:** {df.shape[1]}")
        st.write(f"**Memory:** {df.memory_usage(deep=True).sum() / 1024:.1f} KB")

        if st.session_state.quality_score is not None:
            st.markdown("---")
            score = st.session_state.quality_score
            color = (
                DC["success_color"] if score >= 80
                else DC["warning_color"] if score >= 60
                else DC["critical_color"]
            )
            st.markdown(
                f"<div style='text-align:center;'><span style='font-size:2rem;font-weight:bold;color:{color}'>{score}</span>"
                f"<br/><span style='font-size:0.9rem;'>Quality Score</span></div>",
                unsafe_allow_html=True,
            )

        # Export button
        if st.session_state.lineage is not None:
            st.markdown("---")
            if st.button("📥 Export Lineage JSON", use_container_width=True):
                json_str = st.session_state.lineage.export_json()
                st.download_button(
                    "Download lineage.json",
                    data=json_str,
                    file_name="lineage_audit_trail.json",
                    mime="application/json",
                )


# ──────────────────────────────────────────
# Main Content Area
# ──────────────────────────────────────────

if not st.session_state.analysis_done:
    # Welcome screen
    st.title("📊 NEO Data Quality Auditor AI")
    st.markdown("""
    Welcome! This tool performs comprehensive **automated data quality auditing** on any CSV dataset.

    ### 🔍 Features
    - **9 Quality Checks**: Missing values, duplicates, data types, outliers, format violations, cardinality, consistency, skewness
    - **Bias Detection**: Demographic parity, disparate impact, group fairness metrics
    - **Data Lineage**: Full audit trail of all analysis steps with timestamps
    - **AI Suggestions**: Actionable cleaning recommendations with effort levels

    ### 🚀 Get Started
    - **Upload a CSV** using the sidebar
    - Click **"Use Demo Data"** to try with a pre-built dataset containing intentional quality issues
    - Click **"Analyze"** to run all checks
    """)

    # Preview image description
    st.info("ℹ️ Upload a file or click 'Use Demo Data' to begin.")

else:
    # Main tabs
    tab_overview, tab_checks, tab_bias, tab_lineage, tab_suggestions = st.tabs([
        "📊 Overview",
        "🔬 Quality Checks",
        "⚖️ Bias Report",
        "📜 Lineage",
        "💡 AI Suggestions",
    ])

    # ── TAB 1: Overview Dashboard ──
    with tab_overview:
        st.header("Data Quality Overview")

        score = st.session_state.quality_score
        quality_results = st.session_state.quality_results
        bias_results = st.session_state.bias_results
        suggestions = st.session_state.suggestions
        df = st.session_state.df

        # Quality score gauge
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            # Determine color
            if score >= 80:
                color = DC["success_color"]
                label = "Good"
            elif score >= 60:
                color = DC["warning_color"]
                label = "Fair"
            elif score >= 40:
                color = DC["critical_color"]
                label = "Poor"
            else:
                color = "#B71C1C"
                label = "Critical"

            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=score,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": f"Quality Score — {label}", "font": {"size": 18}},
                delta={"reference": 80, "increasing": {"color": DC["success_color"]}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": color},
                    "steps": [
                        {"range": [0, 40], "color": "#FFCDD2"},
                        {"range": [40, 60], "color": "#FFECB3"},
                        {"range": [60, 80], "color": "#C8E6C9"},
                        {"range": [80, 100], "color": "#A5D6A7"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": 80,
                    },
                },
            ))
            fig.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)

        # Summary metrics row
        st.subheader("Summary Metrics")
        mc1, mc2, mc3, mc4 = st.columns(4)

        with mc1:
            pass_count = sum(1 for r in quality_results if r["status"] == "pass")
            total = len(quality_results)
            st.metric("✅ Checks Passed", f"{pass_count}/{total}")

        with mc2:
            total_issues = sum(
                len(r.get("affected_columns", []))
                for r in quality_results
                if r["status"] in ("fail", "warn")
            )
            st.metric("⚠️ Issues Found", total_issues)

        with mc3:
            bias_flags = sum(
                1 for r in bias_results
                if r.get("status") == "fail"
            )
            st.metric("⚖️ Bias Flags", bias_flags)

        with mc4:
            st.metric("💡 Suggestions", len(suggestions))

        # Check status summary bar chart
        st.subheader("Quality Check Results")
        check_names = [r["check_name"] for r in quality_results]
        statuses = [r["status"] for r in quality_results]
        status_colors = {
            "pass": DC["success_color"],
            "warn": DC["warning_color"],
            "fail": DC["critical_color"],
            "error": "#9E9E9E",
        }

        fig = px.bar(
            x=check_names,
            y=[1] * len(check_names),
            color=statuses,
            color_discrete_map=status_colors,
            text=statuses,
            labels={"x": "Quality Check", "y": ""},
            title="Check Status Overview",
            height=250,
        )
        fig.update_layout(
            showlegend=True,
            xaxis_tickangle=-45,
            yaxis_visible=False,
            yaxis_showticklabels=False,
        )
        fig.update_traces(textposition="inside", textfont_size=11)
        st.plotly_chart(fig, use_container_width=True)

        # Data preview
        with st.expander("📄 Data Preview (First 100 Rows)"):
            st.dataframe(df.head(100), use_container_width=True)

    # ── TAB 2: Per-Check Drill-Down ──
    with tab_checks:
        st.header("Quality Check Drill-Down")

        quality_results = st.session_state.quality_results
        df = st.session_state.df

        # Selector for checks
        check_names = [r["check_name"] for r in quality_results]
        selected_check = st.selectbox("Select a quality check to inspect:", check_names)

        # Find the selected check result
        result = next(r for r in quality_results if r["check_name"] == selected_check)

        # Status badges
        status = result["status"]
        severity = result["severity"]
        if status == "pass":
            st.success(f"✅ **PASS** — {result['details']}")
        elif status == "warn":
            st.warning(f"⚠️ **WARN** ({severity}) — {result['details']}")
        elif status == "fail":
            st.error(f"❌ **FAIL** ({severity}) — {result['details']}")
        else:
            st.info(f"ℹ️ **{status.upper()}** — {result['details']}")

        # Metrics
        if result.get("metrics"):
            st.subheader("Metrics")
            metrics = result["metrics"]
            # Show metrics in columns
            metric_items = list(metrics.items())
            cols = st.columns(min(len(metric_items), 4))
            for i, (key, val) in enumerate(metric_items):
                with cols[i % len(cols)]:
                    st.metric(key.replace("_", " ").title(), val)

        # Sample values
        if result.get("sample_values") and result["sample_values"]:
            st.subheader("Sample Values / Details")

            affected = result.get("affected_columns", [])
            sample_vals = result["sample_values"]

            # Check-specific visualization
            check_id = result.get("check_id", 0)

            if check_id == 1 and affected:  # Missing values
                # Bar chart of missing counts
                missing_data = []
                for col, info in sample_vals.items():
                    if isinstance(info, dict) and "missing_count" in info:
                        missing_data.append({
                            "Column": col,
                            "Missing Count": info["missing_count"],
                            "Missing Ratio": info.get("missing_ratio", 0),
                        })
                if missing_data:
                    df_miss = pd.DataFrame(missing_data)
                    fig = px.bar(
                        df_miss, x="Column", y="Missing Count",
                        color="Missing Ratio",
                        color_continuous_scale="Reds",
                        title="Missing Values by Column",
                        text_auto=True,
                    )
                    st.plotly_chart(fig, use_container_width=True)

            elif check_id == 2:  # Duplicates
                dup_info = sample_vals.get("duplicate_indices", [])
                if dup_info:
                    st.write(f"Sample duplicate row indices: {dup_info[:10]}")

            elif check_id == 6:  # Outliers
                # Box plots for outlier columns
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                outlier_cols = [c for c in affected if c in numeric_cols]
                if outlier_cols:
                    fig = px.box(
                        df, y=outlier_cols[:3],
                        title="Outlier Distribution (IQR Method)",
                        points="outliers",
                    )
                    st.plotly_chart(fig, use_container_width=True)

            elif check_id == 9:  # Skewness
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                skew_cols = [c for c in affected if c in numeric_cols and c in sample_vals]
                if skew_cols:
                    n_cols = min(len(skew_cols), 4)
                    fig = px.histogram(
                        df, x=skew_cols[0] if n_cols == 1 else skew_cols[0],
                        marginal="box",
                        title=f"Distribution: {skew_cols[0]}",
                    )
                    st.plotly_chart(fig, use_container_width=True)

            elif check_id == 4:  # Out-of-range
                for col, vals in sample_vals.items():
                    st.write(f"**{col}:** {vals}")

            elif check_id == 7:  # Cardinality
                for col, info in sample_vals.items():
                    if isinstance(info, dict):
                        st.write(f"**{col}:** {info.get('issue', '?')} — {info.get('unique_count', '?')} unique values")

            elif check_id == 8:  # Consistency
                st.json(sample_vals)

            else:
                st.json(sample_vals)

    # ── TAB 3: Bias Report ──
    with tab_bias:
        st.header("Bias Detection Report")

        bias_results = st.session_state.bias_results
        df = st.session_state.df

        if not bias_results:
            st.info("No bias analysis results. Ensure your dataset has demographic columns.")
        else:
            # Check if we have actual results vs no-sensitive-columns
            no_sensitive = any(
                r.get("metric") == "no_sensitive_columns" for r in bias_results
            )
            if no_sensitive:
                st.warning("No sensitive demographic columns detected. Add columns like Gender, Race, Ethnicity, Age, etc.")
            else:
                # Overview metrics
                total_flagged = sum(
                    1 for r in bias_results
                    if r.get("flagged_groups") and r["metric"] == "demographic_parity_ratio"
                )

                mc1, mc2, mc3 = st.columns(3)
                with mc1:
                    st.metric("Bias Tests Run", len(bias_results))
                with mc2:
                    st.metric("Potential Bias Flags", total_flagged)
                with mc3:
                    sensitive_cols = list(set(
                        r.get("sensitive_column", "")
                        for r in bias_results
                        if r.get("sensitive_column")
                    ))
                    st.metric("Sensitive Attributes", len(sensitive_cols))

                # Show per-attribute results
                for result in bias_results:
                    metric = result.get("metric", "")
                    sensitive_col = result.get("sensitive_column", "")

                    if not sensitive_col:
                        continue

                    with st.expander(
                        f"📊 {sensitive_col} — {metric.replace('_', ' ').title()}",
                        expanded=result.get("status") == "fail",
                    ):
                        if result.get("status") == "error":
                            st.error(result.get("details", "Error in bias check"))
                            continue

                        # Status
                        r_status = result.get("status", "pass")
                        if r_status == "fail":
                            st.error(f"⚠️ **{result.get('details', 'Bias detected')}**")
                        else:
                            st.success(f"✅ {result.get('details', 'No bias detected')}")

                        # Groups data
                        groups = result.get("groups", {})
                        if groups:
                            groups_df = pd.DataFrame(groups).T
                            groups_df.index.name = "Group"
                            groups_df = groups_df.reset_index()

                            # Plot group rates
                            if "positive_rate" in groups_df.columns:
                                fig = px.bar(
                                    groups_df,
                                    x="Group",
                                    y="positive_rate",
                                    title=f"Positive Outcome Rate by Group — {sensitive_col}",
                                    color="positive_rate",
                                    color_continuous_scale="RdYlGn",
                                    text_auto=".2%",
                                    labels={"positive_rate": "Positive Rate"},
                                )
                                fig.add_hline(
                                    y=groups_df["positive_rate"].mean(),
                                    line_dash="dash",
                                    line_color="gray",
                                    annotation_text="Average",
                                )
                                st.plotly_chart(fig, use_container_width=True)

                            # Parity ratios
                            if "parity_ratios" in result:
                                parity = result["parity_ratios"]
                                st.subheader("Demographic Parity Ratios")
                                parity_df = pd.DataFrame([
                                    {"Group": g, "Parity Ratio": pr}
                                    for g, pr in parity.items()
                                ])
                                fig = px.bar(
                                    parity_df,
                                    x="Group",
                                    y="Parity Ratio",
                                    title="Demographic Parity Ratio by Group",
                                    color="Parity Ratio",
                                    color_continuous_scale="RdYlGn",
                                    range_color=[0.5, 1.5],
                                )
                                fig.add_hline(
                                    y=0.8, line_dash="dash", line_color="red",
                                    annotation_text="Lower threshold (0.8)"
                                )
                                fig.add_hline(
                                    y=1.25, line_dash="dash", line_color="red",
                                    annotation_text="Upper threshold (1.25)"
                                )
                                st.plotly_chart(fig, use_container_width=True)

                            # Full table
                            st.subheader("Group Details")
                            st.dataframe(groups_df, use_container_width=True)

    # ── TAB 4: Lineage Timeline ──
    with tab_lineage:
        st.header("Data Lineage & Audit Trail")

        lineage = st.session_state.lineage

        if lineage:
            # Summary
            summary = lineage.get_summary()
            mc1, mc2, mc3, mc4 = st.columns(4)
            with mc1:
                st.metric("Total Events", summary["total_events"])
            with mc2:
                st.metric("Original Rows", summary["original_shape"][0] if summary["original_shape"] else 0)
            with mc3:
                st.metric("Current Rows", summary["current_shape"][0] if summary["current_shape"] else 0)
            with mc4:
                st.metric("Source", summary["source_name"])

            # Event type breakdown
            event_types = summary.get("event_type_counts", {})
            fig = px.pie(
                names=list(event_types.keys()),
                values=list(event_types.values()),
                title="Event Type Distribution",
                hole=0.4,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Timeline visualization
            st.subheader("Event Timeline")
            events = lineage.events
            timeline_df = pd.DataFrame([
                {
                    "Event ID": e["event_id"],
                    "Type": e["event_type"],
                    "Description": e["description"],
                    "Timestamp": e["timestamp"][:19],
                    "Columns": ", ".join(e["affected_columns"]) if e["affected_columns"] else "-",
                    "Rows Before": e["rows_before"] if e["rows_before"] else "-",
                    "Rows After": e["rows_after"] if e["rows_after"] else "-",
                }
                for e in events
            ])
            st.dataframe(timeline_df, use_container_width=True, height=400)

            # Export options
            col1, col2 = st.columns(2)
            with col1:
                if st.button("📥 Download Lineage as JSON"):
                    json_str = lineage.export_json()
                    st.download_button(
                        "Download lineage.json",
                        data=json_str,
                        file_name="lineage_audit_trail.json",
                        mime="application/json",
                    )

        else:
            st.info("No lineage data available. Run an analysis first.")

    # ── TAB 5: AI Suggestions ──
    with tab_suggestions:
        st.header("AI-Powered Cleaning Suggestions")

        suggestions = st.session_state.suggestions

        if suggestions:
            # Summary
            summary = summarize_suggestions(suggestions)

            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                st.metric("Total Suggestions", summary["total_suggestions"])
            with mc2:
                critical = summary["severity_counts"].get("critical", 0)
                st.metric("🚨 Critical", critical)
            with mc3:
                warning = summary["severity_counts"].get("warning", 0)
                st.metric("⚠️ Warnings", warning)

            # Effort and category charts
            col1, col2 = st.columns(2)
            with col1:
                effort_counts = summary.get("effort_counts", {})
                fig = px.pie(
                    names=list(effort_counts.keys()),
                    values=list(effort_counts.values()),
                    title="Effort Distribution",
                    hole=0.4,
                    color=list(effort_counts.keys()),
                    color_discrete_map={
                        "easy": DC["success_color"],
                        "medium": DC["warning_color"],
                        "hard": DC["critical_color"],
                    },
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                cat_counts = summary.get("categories", {})
                fig = px.bar(
                    x=list(cat_counts.keys()),
                    y=list(cat_counts.values()),
                    title="Issues by Category",
                    labels={"x": "Category", "y": "Count"},
                    color=list(cat_counts.values()),
                    color_continuous_scale="Viridis",
                    text_auto=True,
                )
                fig.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)

            # Filter controls
            st.subheader("Suggestions")
            filter_severity = st.multiselect(
                "Filter by severity:",
                ["critical", "warning", "info"],
                default=["critical", "warning"],
            )
            filter_effort = st.multiselect(
                "Filter by effort level:",
                ["easy", "medium", "hard"],
                default=["easy", "medium", "hard"],
            )

            filtered_suggestions = [
                s for s in suggestions
                if s.get("severity") in filter_severity
                and s.get("effort") in filter_effort
            ]

            # Display suggestions as expandable cards
            for i, suggestion in enumerate(filtered_suggestions):
                severity = suggestion.get("severity", "info")
                effort = suggestion.get("effort", "medium")
                category = suggestion.get("category", "other")
                issue = suggestion.get("issue", "Unknown issue")

                severity_icon = {
                    "critical": "🚨",
                    "warning": "⚠️",
                    "info": "ℹ️",
                }.get(severity, "ℹ️")

                effort_label = {"easy": "🟢 Easy", "medium": "🟡 Medium", "hard": "🔴 Hard"}

                with st.expander(
                    f"{severity_icon} [{severity.upper()}] [{effort_label.get(effort, effort)}] {issue}",
                    expanded=(severity == "critical"),
                ):
                    steps = suggestion.get("steps", [])
                    for j, step in enumerate(steps, 1):
                        st.write(f"**{j}.** {step}")

        else:
            st.info("No suggestions generated. Run an analysis first.")


# ──────────────────────────────────────────
# Footer
# ──────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;font-size:0.8rem;'>"
    "NEO Data Quality Auditor AI — Automated Data Quality, Bias Detection & Lineage Tracking"
    "</div>",
    unsafe_allow_html=True,
)