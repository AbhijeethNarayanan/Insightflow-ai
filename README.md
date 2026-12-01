# InsightFlow AI — AI-Powered Business Intelligence Copilot

InsightFlow AI is a local-first, five-layer Business Intelligence copilot built with **Python, Streamlit, DuckDB, Pandas, Plotly, Scikit-learn, SQLite, ReportLab, and the official Google Gen AI SDK (`google-genai`)**.

Upload messy CSV or multi-sheet Excel workbooks to automatically profile data quality, approve non-destructive cleaning transforms, explore interactive dashboards, ask natural-language questions via validated query plans, detect anomalies, run chronologically validated forecasts, simulate what-if scenarios, and export executive PDF briefings.

## Key Capabilities
- **Non-Destructive Ingestion & Profiling:** CSV & multi-sheet `.xlsx`/`.xlsm` uploads, automatic type inference, IQR/Z-score outlier checks, transparent 0–100 quality score, and user-approved cleaning logs (original raw data is never mutated).
- **Automated BI Dashboard:** Dynamically detects business columns (without fabricating sales KPIs on non-sales datasets), computes exact revenue/profit/margin/AOV metrics, and renders interactive Plotly charts with date, category, and region filters.
- **Safe AI Data Analyst:** Translates natural-language questions into allowlisted **Structured Analytical Query Plans** (never executing raw AI-generated Python or unrestricted SQL), enforces a Business Semantic Layer with ambiguity clarification, and supports 3 explicit Privacy Tiers (`strict`, `schema_only`, `approved_sample`).
- **ML Analytics Lab:** Isolation Forest + Z-score anomaly detection, chronologically validated forecasting comparing Naive / Seasonal Naive / Moving Average baselines against regularized trend+seasonality regression with 80%/95% empirical intervals, and deterministic accounting what-if simulations.
- **Executive PDF Reports & Audit Trail:** Generates downloadable multi-page PDF reports grounded in verified calculations, backed by a per-session SQLite audit log.

## Quick Start (Windows PowerShell)
```powershell
# 1. Create and activate Python 3.11+ virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements-dev.txt

# 3. Configure your Gemini API key (never commit .env)
Copy-Item .env.example .env
notepad .env

# 4. Run automated tests and the 50-question evaluation benchmark
pytest -v
python eval\run_eval.py

# 5. Launch the 10-view Streamlit application
streamlit run app.py
```

## Architecture & Portfolio Docs
- **Project Status & Honest Review:** `PROJECT_STATUS.md`
- **Deployment, Resume Bullets, Demo Script & Interview Q&A:** `docs/PORTFOLIO_AND_DEPLOYMENT.md`
- **Sample Datasets:** `eval/datasets/sample_retail_sales.csv`, `eval/datasets/sample_multi_sheet.xlsx`, `eval/datasets/sample_retail_24m.csv`, `eval/datasets/sample_saas_metrics.csv`
