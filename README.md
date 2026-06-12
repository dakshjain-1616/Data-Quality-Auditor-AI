# NEO Data Quality Auditor AI

<p align="center">
  <strong>Built autonomously by <a href="https://heyneo.com"><strong>NEO</strong></a> — Your Autonomous AI Engineering Agent</strong><br>
  <a href="https://marketplace.visualstudio.com/items?itemName=NeoResearchInc.heyneo"><img src="https://img.shields.io/badge/VS_Code-Extension-007ACC?style=flat-square&logo=visualstudiocode" alt="VS Code Extension"></a>
  <a href="https://marketplace.cursorapi.com/items/?itemName=NeoResearchInc.heyneo"><img src="https://img.shields.io/badge/Cursor-Extension-6C47FF?style=flat-square&logo=cursor" alt="Cursor Extension"></a>
  <a href="https://docs.heyneo.ai/neo-mcp"><img src="https://img.shields.io/badge/MCP-Server-00d4aa?style=flat-square" alt="NEO MCP"></a>
  <a href="https://github.com/NeoResearchInc"><img src="https://img.shields.io/badge/GitHub-NeoResearch-181717?style=flat-square&logo=github" alt="NEO GitHub"></a>
</p>

> **Automated data quality auditing** — Detect inconsistencies, bias, missing values, and format issues in any CSV dataset. Real-time monitoring dashboard with AI-powered cleaning suggestions and data lineage tracking.

---

## 📊 Visual Reports

<p align="center">
  <a href="docs/quality_score.svg"><img src="docs/quality_score.svg" width="280" alt="Data Quality Score"></a>
  <a href="docs/bias_overview.svg"><img src="docs/bias_overview.svg" width="280" alt="Bias Detection Overview"></a>
</p>
<p align="center">
  <a href="docs/gender_age_bias.svg"><img src="docs/gender_age_bias.svg" width="280" alt="Gender & Age Bias Analysis"></a>
  <a href="docs/ethnicity_bias.svg"><img src="docs/ethnicity_bias.svg" width="280" alt="Ethnicity Bias Analysis"></a>
</p>

---

## 🚨 The Problem

**60% of businesses cite poor data quality as the primary reason for AI failures.** Dirty data leads to misleading insights, wasted resources, and failed ML models. Most teams lack easy-to-use tooling that surfaces *what's wrong* and *what to do about it*.

## ✅ What It Does

| Feature | Description |
|---------|-------------|
| **9 Quality Checks** | Missing values, duplicates, data types, out-of-range, format violations, outliers, cardinality, cross-column consistency, distribution skew |
| **AI Cleaning Suggestions** | Rule-based engine maps every detected issue to actionable steps with severity, effort level, and category |
| **Bias Detection** | Demographic parity ratio, disparate impact, and group fairness metrics across sensitive attributes |
| **Data Lineage** | Event-sourced audit trail tracking every analysis step with timestamps and column-level changes |
| **Real-Time Dashboard** | Interactive Streamlit UI with quality score gauge, drill-downs, and exportable reports |

## 📦 Installation

```bash
# Clone or navigate to the project
cd NEO-Data-Quality-Auditor-AI

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Requirements

- Python 3.9+
- pandas, numpy, scipy, scikit-learn
- Streamlit, Plotly
- python-dotenv

## 🚀 Usage

### Start the Dashboard

```bash
source venv/bin/activate
streamlit run app.py
```

This opens a web browser with the interactive dashboard.

### Walkthrough

1. **Upload a CSV** — Use the sidebar to upload any CSV file, or click **"Use Demo Data"** to load a pre-built dataset with intentional quality issues (missing values, outliers, format violations, demographic bias).

2. **Overview Tab** — See your overall data quality score (0–100), pass/fail breakdown per check, and summary metrics.

3. **Quality Checks Tab** — Drill into each of the 9 checks with interactive visualizations (bar charts for missing values, box plots for outliers, histograms for distributions).

4. **Bias Report Tab** — Review demographic parity ratios and disparate impact metrics across sensitive attributes like gender, ethnicity, and age.

5. **Lineage Tab** — View the full audit trail of every analysis step with timestamps and event type breakdown.

6. **AI Suggestions Tab** — Get actionable cleaning recommendations filtered by severity and effort level, with step-by-step instructions.

### Command-Line Usage

You can also use the modules programmatically:

```python
import pandas as pd
from auditor.quality_checks import run_all_quality_checks, calculate_quality_score
from auditor.bias_detector import run_all_bias_checks
from auditor.ai_suggestions import generate_suggestions

# Load data
df = pd.read_csv("your_data.csv")

# Run all 9 quality checks
results = run_all_quality_checks(df)
score = calculate_quality_score(results)
print(f"Quality Score: {score}")

# Run bias detection
bias_results = run_all_bias_checks(df)
print(f"Bias checks run: {len(bias_results)}")

# Get cleaning suggestions
suggestions = generate_suggestions(results, bias_results)
for s in suggestions:
    print(f"[{s['severity']}] {s['issue']} — Effort: {s['effort']}")
```

## 🔬 The 9 Quality Checks

| # | Check | What It Detects |
|---|-------|-----------------|
| 1 | **Missing Values** | Null/NaN counts and ratios per column, critical vs warning thresholds |
| 2 | **Duplicate Rows** | Exact duplicate records with sample indices |
| 3 | **Data Type Inconsistencies** | Mixed types within a column (e.g., strings in numeric columns) |
| 4 | **Out-of-Range Values** | Values outside expected min/max bounds |
| 5 | **Format/Pattern Violations** | Invalid emails, phone numbers, and dates using regex patterns |
| 6 | **Outlier Detection** | IQR method and Z-score analysis for numerical anomalies |
| 7 | **Uniqueness/Cardinality** | High vs low cardinality detection |
| 8 | **Cross-Column Consistency** | Logical contradictions between related columns |
| 9 | **Skewness/Kurtosis** | Distribution shape analysis for numeric columns |

## ⚖️ Bias Detection Metrics

| Metric | Description | Threshold |
|--------|-------------|-----------|
| **Demographic Parity Ratio** | P(positive outcome \| group) / P(positive outcome \| reference) | 0.8 – 1.25 |
| **Disparate Impact** | Ratio of selection rates between groups | ≥ 0.8 (four-fifths rule) |
| **Group Fairness Summary** | Per-group statistics with representation rates and standard errors | |

## 🧬 Data Lineage

The lineage tracker logs every analysis step:

- **Load events** — Original row count, column list, source filename
- **Quality check events** — Per-check results with affected columns
- **Bias check events** — Per-attribute bias metrics
- **Export** — Download the full audit trail as JSON

## 📁 Project Structure

```
NEO-Data-Quality-Auditor-AI/
├── app.py                      # Streamlit dashboard (main entry point)
├── config.py                   # Thresholds and configuration
├── requirements.txt            # Python dependencies
├── docs/                       # SVG infographics
│   ├── quality_score.svg       # Data quality gauge (43/100)
│   ├── bias_overview.svg       # Bias detection overview
│   ├── gender_age_bias.svg     # Gender & age bias analysis
│   └── ethnicity_bias.svg      # Ethnicity bias details
├── auditor/
│   ├── __init__.py             # Package exports
│   ├── quality_checks.py       # 9 quality check functions
│   ├── bias_detector.py        # Demographic parity, disparate impact, fairness
│   ├── lineage_tracker.py      # Event-sourced data lineage tracker
│   ├── ai_suggestions.py       # Rule-based cleaning suggestion engine
│   └── demo_data.py            # Demo data generator with intentional issues
├── data/
│   └── demo_data.csv           # Generated demo dataset
└── README.md
```

## 🧪 Running Tests

```bash
source venv/bin/activate
python -c "
from auditor.quality_checks import run_all_quality_checks, calculate_quality_score
from auditor.bias_detector import run_all_bias_checks
from auditor.ai_suggestions import generate_suggestions
import pandas as pd

# Generate and test with demo data
from auditor.demo_data import generate_demo_data
generate_demo_data()
df = pd.read_csv('data/demo_data.csv')

# Run full audit
quality = run_all_quality_checks(df)
score = calculate_quality_score(quality)
bias = run_all_bias_checks(df)
suggestions = generate_suggestions(quality, bias)

print(f'Quality Score: {score}')
print(f'Bias checks: {len(bias)}')
print(f'Suggestions: {len(suggestions)}')
"
```

## 📊 Dashboard Screenshots

*(Launch the dashboard with `streamlit run app.py` to see it live)*

- **Overview**: Quality score gauge (0–100), check pass/fail bar chart, summary metrics
- **Quality Checks**: Per-check drill-down with interactive Plotly visualizations
- **Bias Report**: Demographic parity ratio charts, group fairness breakdown
- **Lineage**: Event timeline with event type distribution pie chart
- **AI Suggestions**: Expandable suggestion cards with severity filters and effort labels

## 🛠 Configuration

Edit `config.py` to tune:

- `QUALITY_THRESHOLDS` — Missing value thresholds, outlier Z-score cutoff, email/phone regex patterns
- `BIAS_PARAMS` — Demographic parity range, min group size, sensitive column keywords
- `DASHBOARD_CONFIG` — App title, colors, max file size

## 📄 License

MIT