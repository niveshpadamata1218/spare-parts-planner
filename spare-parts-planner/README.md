# AeroSpare Planner

An enterprise-style Streamlit decision-support application for aircraft spare-parts demand forecasting, maintenance prioritization, regional vendor selection, and simulated replenishment approval.

## Problem

Manufacturing and aviation maintenance teams need to balance equipment readiness, inventory carrying cost, uncertain supplier lead time, and maintenance urgency.

## Solution

AeroSpare Planner combines chronological machine-learning forecasts with documented business rules. It provides role-specific views for managers, maintenance planners, stores teams, and procurement officers. All purchase orders are explicitly simulated and stored locally.

## Features

- 12,960-record deterministic synthetic aviation spare-parts dataset
- Next-month demand forecasting with `RandomForestRegressor`
- Next-period stockout probability with `RandomForestClassifier`
- Configurable 0–100 weighted priority score
- Maintenance work queue with persisted status
- Regional vendor ranking and reorder-date simulation
- SQLite-backed mock purchase orders and audit trail
- Role-specific navigation and a four-role dashboard

## Stack

Python 3.11+, Streamlit, Pandas, NumPy, Scikit-learn, Plotly, SQLite, and Joblib-compatible pipelines.

## Project Structure

```text
app.py
requirements.txt
README.md
pages_info.md
data/
  spare_parts.csv
  vendors.csv
  generate_synthetic_data.py
src/
  preprocessing.py
  models.py
  prioritization.py
  vendor_logic.py
  explainability.py
  recommendations.py
  database.py
tests/
```

## Installation

```bash
cd spare-parts-planner
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 data/generate_synthetic_data.py
```

## Run

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

## AI Methodology

The demand model uses shifted demand lags, shifted rolling demand and inventory statistics, cyclical month features, lead time, flight cycles, part class, and location. Training covers January 2018–December 2022 and testing covers January–December 2023. The stockout model predicts the next-period stockout indicator and uses class balancing.

The source dataset has no receipts column. Inventory validation is therefore limited to issue/demand proxy residuals and is clearly labelled as such. Current-period closing inventory is never used as a predictor.

## Priority Formula

- 30% predicted stockout probability
- 20% forecast demand trend
- 15% historical stockout frequency
- 15% lead-time risk
- 15% inverse normalized available inventory
- 5% part-class weight

Categories are Low 0–39, Medium 40–59, High 60–79, and Critical 80–100.

## Vendor Ranking

Vendor score combines 40% reliability, 30% lead-time performance, 20% regional match, and 10% cost performance. Part-class specialty adds a 3-point bonus. A regional specialist is ranked above an alternate-region supplier on equal score inputs.

## Reorder Simulation

The application uses a reference date of 14 December 2026. It estimates shortage timing from current available inventory and monthly forecast demand, subtracts selected vendor lead time to recommend an order date, and adds ETA. Historical 2023 records are not presented as live inventory.

## Five-Minute Demonstration

1. Open Manager / Plant Head Overview and identify the highest risks.
2. Switch to Maintenance Planner and review the top work queue.
3. Open Stores / Inventory Manager and inspect replenishment alerts.
4. Open Procurement & Vendors and select P-101 / Loc-1 if it appears in the recommendations.
5. Review ranked vendors and confirm the mock approval checkbox.
6. Approve the mock reorder, then return to inventory or overview to verify ON ORDER and ETA.

## Testing

```bash
pytest -q
```

## Limitations

- All data and assets are synthetic or illustrative.
- No real supplier integration or real purchase order is created.
- The received quantity is unavailable in the source inventory schema.
- Priority weights are configurable business rules, not learned coefficients.
- Authentication and production authorization are outside scope.
