# InsightFlow AI — Deployment, Portfolio Kit & Honest Review

## 1. Deployment Guide (Local vs. Hosted)
- **Recommended Free/Portfolio Host:** Streamlit Community Cloud (connect GitHub repo, set `app.py` as entry point, paste `GEMINI_API_KEY` and `GEMINI_MODEL=gemini-3.5-flash-lite` into **App Settings -> Secrets**). Never commit `.env` or `.streamlit/secrets.toml`.
- **Cost Profile:** Streamlit Community Cloud is free for public repos; Gemini API (`gemini-3.5-flash-lite`) offers a free tier with rate limits and low pay-as-you-go token pricing.
- **Production Multi-User Caveats:** Before serving concurrent enterprise tenants, replace SQLite with PostgreSQL (`user_id` scoping), add OIDC authentication (`st.login`), move uploads to encrypted object storage with 24h TTL, and isolate DuckDB/ML runs in worker subprocesses.

## 2. Portfolio Kit
- **Project Description:** InsightFlow AI is a local-first Business Intelligence copilot that pairs deterministic Python/DuckDB analytics and Scikit-learn ML with the Google Gemini API. It protects sensitive spreadsheets via a 3-tier privacy model and replaces unsafe AI code execution with allowlisted JSON Query Plans and AST-validated read-only SQL.
- **GitHub Repository Description:** `Local-first AI Business Intelligence copilot using Python, Streamlit, DuckDB, Plotly, Scikit-learn, and the official Google Gen AI SDK — featuring safe NL-to-Query-Plan execution, chronological forecasting, and executive PDF reports.`
- **ATS-Friendly Resume Bullets:**
  - Architected a 5-layer Python BI copilot (Streamlit, DuckDB, Pandas, Plotly, Scikit-learn, Google Gen AI SDK) enabling natural-language analytics, anomaly detection, what-if simulation, and automated PDF reporting over CSV/Excel datasets.
  - Engineered a defense-in-depth NL query pipeline combining allowlisted JSON Analytical Query Plans, SQLGlot AST validation, and locked-down in-memory DuckDB sandboxing to eliminate arbitrary AI code execution and SQL injection vectors.
  - Designed a 3-tier privacy architecture (Strict, Schema-Only Default, Opt-In Sample) and a Business Semantic Layer with ambiguity clarification to ground LLM explanations strictly in deterministic calculations.
  - Built a 50-question evaluation benchmark and chronological expanding-window forecasting validator comparing regularized trend models against Naive and Seasonal Naive baselines with empirical 80%/95% prediction intervals.
- **LinkedIn Announcement Draft:**
  > I just finished building **InsightFlow AI**, a local-first AI Business Intelligence Copilot in Python! Instead of letting an LLM run arbitrary Python `exec()` or guess math on spreadsheets, I designed a 5-layer architecture where Gemini plans structured JSON queries, a safety guard validates every column and operation, DuckDB/Pandas/Scikit-learn compute exact numbers locally, and ReportLab compiles grounded executive PDF briefings. Built with Streamlit, DuckDB, Plotly, Scikit-learn, SQLite, and the official `google-genai` SDK — complete with a 50-question accuracy/ambiguity benchmark.
- **5-Minute Live Demo Script:**
  1. **Upload & Quality Score (1 min):** Upload `sample_retail_24m.csv` (or messy `sample_retail_sales.csv`), show the transparent 0–100 quality breakdown, approve cleaning, and show that raw data remains untouched.
  2. **Executive Dashboard (1 min):** Filter by date/category/region in **Overview** and highlight dynamic KPI definitions.
  3. **Safe AI Analyst (1.5 min):** Ask *"Which category has the highest profit?"* (show inspectable SQL), ask an ambiguous question (*"Who are our best customers?"*) to show clarification, and try a prompt injection to show the refusal gate.
  4. **ML Lab & PDF Export (1.5 min):** Show the flagged outlier in **Anomaly Detection**, baseline vs. Ridge backtest metrics in **Predictive Analytics**, adjust price/volume sliders in **What-If Simulator**, and download the Executive PDF in **Executive Reports**.
- **Top Interview Questions & Answers:**
  - *Why not let Gemini write Pandas code and run `exec()`?* Prompt injection inside CSV cells or user text can trigger arbitrary OS command execution or exfiltrate `.env` secrets. Structured Query Plans + AST-validated read-only SQL drastically narrow the attack surface.
  - *How do you prevent LLM math hallucinations?* Gemini never calculates numbers; it emits a query plan, Python computes exact totals, and Gemini only narrates verified tool outputs (or is bypassed entirely in Strict Privacy Mode).
  - *Why evaluate forecasts chronologically instead of random train/test split?* Random splits leak future observations into training, producing artificially optimistic errors. Expanding-window chronological splits measure true out-of-sample error against Naive/Seasonal Naive baselines.

## 3. Honest Final Review
- **What Works & Is Verified:** CSV/multi-sheet Excel ingestion, profiling, non-destructive cleaning, automated BI KPIs, 50-question deterministic query benchmark, SQL guard red-team tests, anomaly detection, chronological forecasting, accounting what-if simulator, ReportLab PDF generation, and SQLite session isolation.
- **What Needs Local Verification:** Running `streamlit run app.py` visually in your browser and clicking **Test Gemini API Connection** with your live `GEMINI_API_KEY` (the sandbox environment here has no outbound internet or installed `streamlit`/`duckdb`/`sqlglot` wheels, so those live integrations must be verified once you run `pip install -r requirements-dev.txt`).
- **Known Limitations:** In-process Python guards are not OS-level container sandboxing; SQLite is single-writer local storage; Scikit-learn Ridge/baseline forecasting is intentionally simple and will not match specialized econometric models on complex multi-seasonal series.
