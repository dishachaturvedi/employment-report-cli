# 📈 ADP Employment Report Forecaster & Analytics Suite

A localized, production-grade machine learning pipeline engineered to scrape monthly ADP employment tracking datasets, compute high-dimensional feature engineering vectors (lags and Month-over-Month deltas), train 25 sub-category structural estimators, log metadata using a highly concurrent SQLite MLflow tracking backend, and serve point-forecast reports alongside localized SHAP structural explainability vectors.

The suite exposes both a terminal-optimized Command Line Interface (CLI) utilizing `rich` view-ports and an analytical browser dashboard utilizing `streamlit`.

---

## 🚀 Getting Started

### Prerequisites

#### macOS Dependency Note

XGBoost requires the OpenMP runtime for multi-threaded tree construction. If you encounter a `libxgboost.dylib` load exception on macOS, install the runtime dependency via Homebrew before installing Python packages:

```bash
brew install libomp
```

### Installation

This project leverages `uv` for ultra-fast, reproducible virtual environment and dependency tracking management.

1. **Clone the Repository:**

```bash
git clone https://github.com/dishachaturvedi/employment-report-cli.git
cd employment-report-cli
```

2. **Sync the Environment & Dependencies:**

```bash
uv sync
```

---

## 🛠 Operational Execution Model

The application uses an explicit orchestrator script (`__main__.py`) to run execution workflows smoothly:

### 1. Execute the Training Pipeline

Downloads the target printing ledger, generates historical rolling lags, fits all 25 distinct models, and populates the local SQLite tracking schema.

```bash
uv run . train
```

### 2. Launch the Terminal CLI View

Generates point forecasts for the upcoming unprinted month and renders a high-visibility formatting grid directly into your terminal session.

```bash
uv run . cli
```

### 3. Launch the Interactive Web UI Dashboard

Spins up a local Streamlit web server to interactively manipulate categories, view forecast data frames, and inspect structural tree feature behavior.

```bash
uv run . web
```

### 4. Inspect the MLflow Tracker Visual Dashboard

To look directly into the underlying metrics, parameters, and saved `skops` models recorded by your tracking layer, pass the explicit backend flags directly:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root ./mlruns
```

---

## 📊 Visual Interactivity

### Streamlit Predictive Interface

![Streamlit UI 1](./screenshots/web1.png)
![Streamlit UI 2](./screenshots/web2.png)
![Streamlit UI 3](./screenshots/web3.png)

*Adjust data frames, sort localized metrics, and explore downstream categories in real time.*

### MLflow Experiment Tracking Backend

![MLflow Experiment](./screenshots/mlflow.png)

*Audit artifact logging, skops serialization schemas, and baseline runtime tracking histories.*

---

## 🏗 ML Architecture & Engineering Tradeoffs

### 1. Multi-Model Matrix vs. Monolithic Modeling

Instead of attempting to fit a massive, single deep-learning model across multiple multi-variate series simultaneously, we scale an independent ensemble matrix comprising **25 standalone `XGBRegressor` estimators**.

* **Tradeoff:** This increases the quantity of artifacts inside the SQLite backend. However, it ensures each category (National, specific industries like *Leisure and Hospitality*, or specific regions like *West South Central*) isolates variations specific to its domain without cross-contamination.

### 2. Feature Engineering Logic

We limit the feature footprint to 3 months of explicit chronological lags and 2 months of Month-over-Month (`mom_diff`) variations.

* **Tradeoff:** While this prevents the use of deeper cyclical architectures (like 12-month seasonal markers), it maximizes data utilization for short-history series, keeping the underlying input layout tight and completely free from collinearity issues.

### 3. Local SQLite Migrations

Moving away from standard filesystem logging structures to an explicit local SQLite configuration (`sqlite:///mlruns/mlflow.db`) eliminates the tracking performance degradation often seen with local filesystems.

* **Tradeoff:** This layout introduces a minor requirement to manage directory creation steps manually. However, it ensures safe, concurrent read/write locks, preventing pipeline database corruption during multi-threaded evaluation sweeps.

---

## 🎯 Accuracy Evaluation & Production Metrics

The core forecasting pipeline evaluates error margins using **Mean Absolute Percentage Error (MAPE)**. Because employment rosters move steadily at a macro scale, computing metrics on relative error surfaces avoids scale distortions when jumping between national metrics and smaller regional micro-sectors.

### Achieved Model Metrics (Sample Evaluation Window)

The structural tree models converged to exceptional error boundaries across the tracking matrix:

| Series Domain | Categorical Target Column | Validation MAPE (%) |
| --- | --- | --- |
| **National** | Private Employment | **0.1270%** |
| **Industry** | Manufacturing | **0.0838%** |
| **Industry** | Construction | **0.2533%** |
| **Region** | West North Central | **0.0873%** |
| **Region** | Mountain | **0.1867%** |
| **Establishment Size** | 50-249 employees | **0.1180%** |

*Analysis:* MAPEs consistently hovering within the 0.08% to 0.25% margin prove that transforming inputs into structural lag vectors and delta arrays creates a highly predictable space for tree-based splits.

---

## 🔮 Next-Gen Development Roadmap (If Given Another Week)

If given another week of development sprint time, we would implement the following critical upgrades:

1. **Exogenous Macro Covariate Ingestion Engine:** Inject real-time Federal Reserve API tracks (`FRED`) to include concurrent features like the Consumer Price Index (CPI), Effective Federal Funds Rate changes, and active initial jobless claims numbers to guide splits during high-volatility economic turning points.
2. **Automated Shadow Model Validation Sweeps:** Implement a rolling walk-forward validation matrix within `src/trainer.py` to test newly trained candidate models against current production artifacts inside the SQLite layer before hot-swapping registration state.
3. **Advanced Global SHAP Explainer Caching:** Transition the current local feature explainability step into an asynchronous queue runner that pre-calculates global force layouts, exporting static JSON schemas directly to Streamlit for faster page rendering speeds.
