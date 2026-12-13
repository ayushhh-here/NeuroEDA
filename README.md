# NeuroEDA

<div align="center">

<br/>

> **An automated Exploratory Data Analysis agent built with Python, Pandas, Plotly, Gradio, and NVIDIA NIM**

[![CI Checks](https://github.com/ayushhh-here/NeuroEDA/actions/workflows/ci.yml/badge.svg)](https://github.com/ayushhh-here/NeuroEDA/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?logo=render&logoColor=white)](https://neuroeda.onrender.com)

<br/>

</div>

---

## What is NeuroEDA?

Data Scientists and Analysts spend 40–60% of their time on Exploratory Data Analysis — writing the same profiling boilerplate for every new dataset, checking nulls and outliers by hand, plotting distributions, and copying numbers into summary reports.

Most LLM data tools either ask the model to hallucinate insights from a handful of sample rows or skip deterministic statistical checks altogether.

NeuroEDA is my ground-up implementation of an empirical-first EDA pipeline — built with Python, Pandas, Plotly, Gradio, `fpdf2`, and NVIDIA NIM LLMs. Every uploaded CSV, Excel, or TSV file goes through a deterministic statistical profiler first (IQR outliers, Fisher-Pearson skewness, multicollinearity, imputation recommendations, and a data quality score), and only those verified numbers are grounded into the LLM prompt for narrative insights, testable hypotheses, annotated visualizations, and multi-format exports.

---

## Architecture

```
                      ┌──────────────────────────┐
   Dataset Upload ─▶  │        Gradio UI         │
   (CSV/XLSX/TSV)     │  (Instant preview, types,│
                      │   target picker & reset) │
                      └────────────┬─────────────┘
                                   │  Click "Analyze My Dataset"
                                   ▼
                      ┌──────────────────────────┐
                      │   Deterministic Profiler │
                      │     (Pandas + NumPy)     │
                      │                          │
                      │  schema & imputation rec │
                      │  IQR outliers & skewness │
                      │  correlations & r>=0.80  │
                      └────────────┬─────────────┘
                                   │  serialized statistical profile
                                   ▼
                      ┌──────────────────────────┐
                      │     NVIDIA NIM API       │
                      │                          │
                      │  1. 5-section insights   │
                      │  2. 5 business hypotheses│
                      └────────────┬─────────────┘
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
     ┌──────────────────────────┐   ┌──────────────────────────┐
     │   Visualization Engine   │   │     Multi-Format Export  │
     │    (Plotly + Kaleido)    │   │     (fpdf2 + CSV + MD)   │
     │                          │   │                          │
     │  skewness histograms     │   │  formatted PDF report    │
     │  IQR outlier boxplots    │──▶│  cleaned CSV (IDs drop)  │
     │  heatmap & OLS scatter   │   │  raw Markdown summary    │
     └──────────────────────────┘   └──────────────────────────┘
```

**Deterministic statistics first. Grounded AI narration second. Zero hallucinated metrics.**

```mermaid
flowchart LR
    User([User Upload]) -->|CSV / XLSX / TSV| UI["Gradio Web UI<br/>(Instant Preview + Target Picker)"]
    UI -->|df_clean| PROF["Statistical Profiler<br/>(IQR, Skewness, Correlations, Imputation)"]
    PROF -->|profile text| LLM1["NVIDIA NIM API<br/>(5-Section EDA Insights)"]
    LLM1 -->|profile + insights| LLM2["NVIDIA NIM API<br/>(5 Business Hypotheses)"]
    PROF -->|outliers + skew_dict| VIZ["Plotly + Kaleido<br/>(Histograms, Boxplots, Heatmap, OLS Scatter)"]
    LLM2 --> EX["Export Layer"]
    VIZ -->|PNG charts| EX
    EX --> PDF[(PDF Report)]
    EX --> CSV[(Cleaned CSV)]
    EX --> MD[(Markdown Summary)]
```

| Stage | Engine / Tool | Role |
|---|---|---|
| Instant Preview (`preview_dataset`) | Pandas + Gradio | Runs immediately on file upload — calculates rows, columns, missing-cell %, memory footprint, 0–100% Data Quality Score, 5-row raw preview, column data types accordion, and auto-populates the target column dropdown. |
| Statistical Profiler (`profile_dataframe`) | Pandas + NumPy | Computes numeric summary stats, missing-value imputation recommendations, Tukey's IQR outlier bounds, Fisher-Pearson skewness & transform advice, top correlations, multicollinearity pairs (`|r| >= 0.80`), categorical cardinality, and duplicate counts. |
| AI Insights & Hypotheses | OpenAI SDK + NVIDIA NIM (`nvidia/nemotron-3.5-lightning-30b-a3b` / fallback) | Two sequential LLM calls grounded strictly in the serialized statistical profile, optional target column, and user-supplied business goal. |
| Visualization Engine (`generate_visualizations`) | Plotly Express + `statsmodels` + `kaleido` | Renders up to 6 skewness-annotated histograms (with Mean/Median vertical markers), up to 4 IQR outlier boxplots, up to 3 categorical bar charts, a correlation heatmap, and a target-correlation OLS scatter plot. |
| Report & Data Export (`generate_pdf_report`) | `fpdf2` + Python I/O | Packages everything into a styled PDF report (with wide numeric grid tables and embedded PNGs), a cleaned CSV (identifier columns dropped), and a `.md` summary file. |

> Notice that the stages inside `run_eda_agent()` execute **sequentially** (`profiling -> LLM insights -> LLM hypotheses -> chart rendering -> PDF/CSV/MD export`), so `gr.Progress()` reports exact stage progress and any exception surfaces the exact failing stage (`Error while <stage>`).

**Why deterministic profiling before calling the LLM?**
Sending raw CSV rows directly to an LLM breaks down quickly: context limits overflow on medium datasets, token costs spike, and models routinely miscalculate means, quartiles, and correlations. By computing exact statistics in Pandas/NumPy first and injecting the serialized profile into the prompt, the LLM acts as an analytical narrator over verified numbers rather than a calculator.

**Why NVIDIA NIM with automatic `404/410` model fallback?**
NVIDIA hosts open-weight models behind an OpenAI-compatible REST endpoint (`https://integrate.api.nvidia.com/v1`), allowing the standard `openai` Python client to work by swapping `base_url` and `api_key`. Because serverless NIM endpoints rotate or degrade over time (for example, `meta/llama-3.1-8b-instruct` returning HTTP `410 Gone` after deprecation), `call_nvidia_llm()` automatically rolls over from `NVIDIA_MODEL` (`nvidia/nemotron-3.5-lightning-30b-a3b` by default, with thinking tokens disabled for direct output) across active Nemotron/Mistral/GLM/Gemma models (plus optional `GROQ_API_KEY` fallback). Keeping `api_key = NVIDIA_API_KEY or "not_set"` also lets the Gradio UI and offline profiler tests initialize cleanly without crashing if a developer hasn't exported a key yet.

**Why Plotly + Kaleido + `fpdf2` instead of static Matplotlib?**
Plotly Express produces cleaner defaults (`plotly_white`), supports built-in `statsmodels` OLS trendlines for target scatter plots, and exports crisp PNGs via `kaleido==0.2.1` that `fpdf2` embeds directly alongside real `pdf.table()` grid tables.

> **Reliability Note (SOLVED):** Real-world Kaggle/enterprise files routinely broke early versions with `UnicodeDecodeError`, `statsmodels` OLS crashes on NaN slices, illegal chart filenames from column names like `Price/SqFt`, or `fpdf2` Latin-1 encoding errors on LLM Unicode punctuation. `load_dataset_safely()` now chains `utf-8 -> latin1 -> cp1252`, scatter plots filter NaNs and require `>= 3` non-constant points before fitting OLS, `sanitize_filename()` strips unsafe path characters, and `sanitize_for_pdf()` normalizes Unicode arrows/dashes/checkmarks before PDF output.

---

## Features

| Feature | Description |
|---|---|
| Instant dataset preview | Health-check cards (rows, columns, missing cells, memory, 0–100% quality rating) and 5-row preview immediately upon file upload |
| Column data types panel | Collapsible schema inspector displaying inferred Pandas dtypes for every column right inside the preview panel |
| Multi-format ingestion | Reads `.csv`, `.xlsx`, `.xls`, `.tsv`, and `.tab` files with automatic `utf-8 -> latin1 -> cp1252` encoding fallback |
| Dynamic target selection | Auto-populates a target column dropdown on upload (with smart auto-detection for `Survived`, `SalePrice`, `target`) to drive coloring and scatter trends |
| Goal-conditioned analysis | Optional business goal input steers both the 5-section LLM narrative insights and the 5 generated hypotheses |
| Data quality health score | Computes a 0–100% score penalized by missingness (`1.5x`) and duplicate rows (`2.0x`), rendered in preview, status banner, and reports |
| Missing value recommender | Suggests per-column imputation strategies: Drop/flag (`>= 50%` missing), outlier-robust Median, Mean, or Mode |
| Statistical outlier engine | Applies Tukey's `1.5 x IQR` rule to report exact outlier counts, percentages, IQR values, and normal range bounds per numeric feature |
| Multicollinearity detection | Flags highly correlated feature pairs (`|r| >= 0.80` High, `|r| >= 0.90` Severe) with PCA/pruning guidance |
| Feature skewness advisor | Computes Fisher-Pearson skewness and recommends `np.log1p`, `sqrt`, reflection, or Yeo-Johnson transforms for skewed distributions |
| Skewness-annotated histograms | Numeric histograms include skewness scores in titles plus non-overlapping dashed Mean and solid Median vertical reference lines |
| Outlier boxplots & heatmaps | Auto-generates IQR outlier boxplots (top 4 anomalous columns), categorical bar charts (low-cardinality), correlation heatmap, and OLS target scatter plot |
| Multi-format exports | Downloads a structured PDF report (with cover telemetry & grid stats tables), cleaned CSV (identifier columns dropped), and raw `.md` summary |
| Execution runtime telemetry | Tracks wall-clock pipeline execution via `time.perf_counter()` and stamps runtime on the status banner and PDF cover page |
| One-click reset | Dedicated `Reset All` button clears uploaded files, preview panels, target dropdowns, insights, charts, and download links without reloading |
| CI/CD pipeline | GitHub Actions workflow checking dependency installation, Python syntax compilation, and offline profiler smoke assertions on every push |

---

## Tech Stack

| Layer | Technology | Why This Choice |
|---|---|---|
| Runtime | Python 3.10+ | Standard ecosystem for data profiling, statistical analysis, and LLM tooling |
| Web UI | Gradio (`>=4.0.0`) | Rapid interactive file upload, progress bars, tabbed gallery/exports, and instant preview callbacks without frontend boilerplate |
| Data & Stats | Pandas + NumPy | Fast tabular ingestion, `describe()`, IQR quantiles, Fisher-Pearson skewness, and correlation matrices |
| LLM Client | OpenAI SDK (`>=1.0.0`) + NVIDIA NIM | Connects to NVIDIA's OpenAI-compatible endpoint (`nvidia/nemotron-3.5-lightning-30b-a3b` with multi-model & Groq fallback) |
| Visualization | Plotly Express (`<7.0.0`) + `statsmodels` + `kaleido==0.2.1` | High-clarity charts, OLS regression trendlines, and reliable PNG rendering for PDF embedding |
| PDF Generation | `fpdf2` (`>=2.7.6`) | Pure-Python PDF builder with custom headers/footers, embedded charts, and structured `pdf.table()` grids |
| Spreadsheets | `openpyxl` (`>=3.1.0`) | Enables `.xlsx` and `.xls` Excel workbook support alongside CSV and TSV |

> **Note:** `kaleido` is intentionally pinned to `0.2.1` alongside `plotly<7.0.0` in `requirements.txt` because Plotly `7.x` dropped `kaleido` v0 support and `kaleido 1.x` requires a separate Chrome install. On Apple Silicon Macs, if `pip` hits build friction, run `pip install kaleido==0.2.1 --no-cache-dir` inside a fresh virtual environment.

---

## Project Structure

```
NeuroEDA/
│
├── .github/workflows/
│   └── ci.yml                      # GitHub Actions CI (install, py_compile, offline profiler smoke test)
│
├── assets/
│   ├── gradio-ui.png               # Gradio web interface screenshot
│   ├── sample-charts.png           # Sample Plotly visualizations (histogram, boxplot, heatmap, bar)
│   └── smoke-checks.svg            # CI syntax & offline profiler check output preview
│
├── app.py                          # Main application — profiler, LLM calls, Plotly charts, PDF/CSV/MD export, Gradio UI
├── NeuroEDA-nvidia-api.ipynb       # Original Jupyter notebook used for experimentation and prototyping
├── requirements.txt                # Python dependencies (incl. pinned kaleido==0.2.1)
├── packages.txt                    # System apt libs for headless Kaleido PNG export on Linux/Spaces
├── Dockerfile                      # Container build for Render / Docker hosting (Python 3.11 + Kaleido deps)
├── .dockerignore
├── .gitignore
├── LICENSE                         # MIT
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10+ (CI runs on Python 3.11)
- A free NVIDIA API key from [build.nvidia.com](https://build.nvidia.com)

### 1. Clone the repository

```bash
git clone https://github.com/ayushhh-here/NeuroEDA.git
cd NeuroEDA
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Set your NVIDIA API key in the terminal before launching the app:

```bash
# Linux / macOS
export NVIDIA_API_KEY="nvapi-xxxxxxxxxxxx"

# Windows (PowerShell)
$env:NVIDIA_API_KEY="nvapi-xxxxxxxxxxxx"
```

| Variable | Default | Where | Purpose |
|---|---|---|---|
| `NVIDIA_API_KEY` | `""` (`"not_set"` fallback for UI boot) | `app.py` | Authenticates requests to NVIDIA NIM |
| `NVIDIA_MODEL` | `nvidia/nemotron-3.5-lightning-30b-a3b` | `app.py` | Overrides the default NVIDIA NIM model ID (with automatic fallback chain) |
| `GROQ_API_KEY` | `""` (optional) | `app.py` | Optional Groq API key (`api.groq.com/openai/v1`) used as automatic fallback if NVIDIA NIM fails |
| `GRADIO_ANALYTICS_ENABLED` | `"False"` (in CI) | `.github/workflows/ci.yml` | Disables Gradio telemetry during automated CI runs |
| `PORT` / `GRADIO_SERVER_PORT` | `7860` | `app.py` | Port override for Hugging Face Spaces, Render, or Docker hosting |
| `SPACE_ID` | unset locally | `app.py` | Auto-switches `server_name` to `0.0.0.0` when hosted on Hugging Face Spaces |

---

## Running the Project

Launch the Gradio web server from the repository root:

```bash
python app.py
```

Or run via Docker / deploy directly on **Render** (`Language: Docker` with `NVIDIA_API_KEY` set in Environment Variables):

```bash
docker build -t neuroeda .
docker run -p 7860:7860 -e NVIDIA_API_KEY="nvapi-xxxxxxxxxxxx" neuroeda
```

Open the local URL printed by Gradio (typically `http://127.0.0.1:7860`) and follow the flow:

1. **Upload** any `.csv`, `.xlsx`, `.xls`, `.tsv`, or `.tab` dataset — the **Instant Dataset Preview & Health Check** panel immediately displays shape, missing cells, memory usage, quality score, the first 5 rows, and column dtypes.
2. *(Optional)* Pick a **Target Column** from the dynamically populated dropdown (or keep auto-detection) and enter a domain-specific **Analysis Goal**.
3. Click **Analyze My Dataset** to run the pipeline.
4. Explore results across three tabs:
   - **Insights & Profile** — status banner (with quality score, skewness summary, and runtime), full statistical profile, 5-section AI analysis, and 5 business hypotheses.
   - **Visualizations** — gallery of generated histograms, outlier boxplots, bar charts, correlation heatmap, and OLS target scatter plot.
   - **Export & Downloads** — download the **PDF Report**, **Cleaned CSV** (`id` / `passengerid` dropped), or **Markdown Summary (`.md`)**.
5. Click **Reset All** anytime to clear all inputs, previews, and outputs back to default.

![NeuroEDA Gradio Web UI](assets/gradio-ui.png)

**Sample Auto-Generated Visualizations** (skewness-annotated histogram with Mean/Median lines, IQR outlier boxplot, correlation heatmap, and target-grouped bar chart):

![Auto-Generated Visualizations](assets/sample-charts.png)

### Datasets Tested & Typical Use Cases

| Dataset | Rows × Columns | Task Type | Notes |
|---|---|---|---|
| Titanic | 891 × 12 | Binary Classification | Auto-detects `Survived`; flags skewed `Fare`, `Age` outliers & missing-value imputation |
| House Prices (Kaggle) | 1,460 × 81 | Regression | Auto-detects `SalePrice`; renders wide stats grid table in PDF and caps per-column charts cleanly |
| Netflix Shows | ~8,800 × 12 | Categorical / Mixed | Exercises encoding fallbacks, categorical value counts, and missingness recommendations |

> **Chart Cap Note:** To keep galleries and PDF reports readable on wide datasets (like House Prices' 80+ columns), the visualization engine caps per-column plots to the first **6** numeric histograms, top **4** outlier-heavy boxplots, and first **3** low-cardinality (`<= 15` unique) categorical bar charts. The statistical profile and correlation heatmap still evaluate all numeric columns.

---

## Running Checks & Tests

Verify syntax compilation and run the same offline profiler & UI import smoke test used by GitHub Actions (no `NVIDIA_API_KEY` required):

```bash
python -m py_compile app.py

python - <<'EOF'
import pandas as pd
import app

df = pd.DataFrame({
    "age": [22, 25, 29, 31, 35, 28, 24, 30, 120, None],
    "income": [30000, 32000, 35000, 36000, 38000, 34000, 31000, 35500, 400000, 33000],
    "city": ["A", "B", "A", "C", "B", "A", "C", "B", "A", "B"],
})

profile = app.profile_dataframe(df)
assert "DATASET OVERVIEW" in profile
assert "FEATURE SKEWNESS" in profile

outliers = app.compute_iqr_outliers(df)
assert "age" in outliers and "income" in outliers

skew = app.analyze_feature_skewness(df)
assert skew["income"]["category"] == "Highly Skewed"

recs = app.recommend_imputation_strategies(df, outliers)
assert "age" in recs
print("All offline smoke checks passed!")
EOF
```

![NeuroEDA Offline Smoke Checks](assets/smoke-checks.svg)

---

## What I Learned Building This

**Grounding LLMs with deterministic statistics**
Prompting an LLM directly with sample CSV rows leads to plausible-sounding hallucinations. Computing exact quartiles, IQR bounds, Fisher-Pearson skewness, and Pearson correlations in Pandas first — then feeding that structured text profile to Llama 3.1 — turned the model into a reliable analytical explainer instead of a flaky calculator.

**Handling messy real-world encodings and file paths**
Real datasets rarely arrive as clean UTF-8 CSVs. Files fail with `UnicodeDecodeError` (requiring a `utf-8 -> latin1 -> cp1252` fallback chain), contain double extensions like `2024.csv.backup.csv` (breaking naive `.replace(".csv", "")` instead of `os.path.splitext`), or include column names like `Price/SqFt` that silently crash `fig.write_image()` unless sanitized into safe filenames first.

**PDF typography and wide-table layout pitfalls**
Dumping `df.describe().to_string()` into `fpdf2`'s `multi_cell` wraps horribly once a dataset has more than ~5 numeric columns, and core Helvetica throws or prints `?` on LLM-generated Unicode arrows (`→`), smart quotes, and emojis. Splitting numeric stats out into a real `pdf.table()` grid and mapping Unicode characters via `sanitize_for_pdf()` fixed both issues cleanly.

**Guardrails around statistical edge cases**
Passing NaNs or constant columns into `px.scatter(..., trendline="ols")` throws `statsmodels` fitting errors, and running `.mean()` on string target columns throws `TypeError`. Explicitly checking numeric types, dropping NaN pairs, and verifying `>= 3` non-constant points before enabling OLS trendlines prevented runtime crashes on arbitrary user uploads.

**Gradio UX ergonomics and stage-aware error reporting**
Users shouldn't wait 20 seconds just to see if their file uploaded properly or wonder where a run failed if an API rate limit hits. Adding instant upload previews (`preview_dataset`), stage-tagged exception messages (`stage = "..."`), `time.perf_counter()` telemetry, and a one-click `Reset All` handler made the app feel like a cohesive tool rather than a wrapper script.

---

## Known Limitations

Being upfront about what this project doesn't do (yet), rather than overstating it:

- ~~No deterministic outlier detection in the profiler~~ **[SOLVED]**: Added Tukey's `1.5 x IQR` engine computing outlier counts, percentages, and bounds, fed into both the LLM prompt and boxplots.
- ~~Hardcoded target column detection (`Survived`, `SalePrice`, `target`)~~ **[SOLVED]**: Added a dynamic target dropdown populated on upload while retaining auto-detection as a fallback.
- ~~CSV-only upload support~~ **[SOLVED]**: Added `.xlsx`, `.xls`, `.tsv`, and `.tab` ingestion with multi-encoding fallbacks.
- ~~No automated CI checks~~ **[SOLVED]**: Added a GitHub Actions workflow checking dependency installs, `py_compile`, and offline profiler smoke checks on every push.
- Sequential LLM calls (`insights` then `hypotheses`) run one after another rather than concurrently, adding noticeable wall-clock latency depending on NVIDIA API response times.
- `app.py` is currently structured as a single ~1,400-line module; splitting profiling, charting, PDF generation, and UI into separate modules would improve maintainability.
- No persistent database or analysis history across browser refreshes — exports live in temporary directories for the current session only.
- CI currently runs an inline smoke script rather than a dedicated `pytest` suite covering chart generation and PDF export end-to-end.

---

## Roadmap

- [x] User-provided analysis goal (free-text prompt conditioning LLM insights & hypotheses)
- [x] Statistical IQR outlier engine + boxplot visualizations
- [x] Dynamic target column dropdown selector populated on upload
- [x] Support for Excel (`.xlsx`/`.xls`) and TSV file uploads with encoding fallbacks
- [x] Data quality health score, missing-value imputation recommender, multicollinearity risk alerts, and feature skewness advisor
- [x] Cleaned CSV and Markdown (`.md`) summary exports alongside the PDF report
- [x] CI/CD pipeline with GitHub Actions
- [ ] Dedicated `pytest` unit & integration test suite (`tests/`)
- [ ] Modularize `app.py` into `profiler/`, `viz/`, `export/`, and `ui/` packages
- [x] Deploy live demo ([neuroeda.onrender.com](https://neuroeda.onrender.com))
- [ ] Time-series detection & trend decomposition module
- [ ] Interactive HTML report export alongside PDF

---

## License

MIT — use it, fork it, break it, learn from it. See [LICENSE](./LICENSE) for details.

---

<div align="center">

Built by [ayushhh-here](https://github.com/ayushhh-here) · 3rd year B.Tech · NIT Agartala

*cheers !!!*

</div>
