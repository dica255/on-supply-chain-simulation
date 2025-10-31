# monte_carlo_app/app.py
from __future__ import annotations
from pathlib import Path
import traceback

import numpy as np
import pandas as pd
import streamlit as st

# --- Import your simulation utilities from mc.py ---
# (as provided in your message)
from mc import load_sku_params, simulate_inventory_paths

# ============ Paths & Data Loading ============

# Project root: .../my-case  (app.py is .../my-case/monte_carlo_app/app.py)
BASE_DIR = Path(__file__).resolve().parent.parent
ORDERS_PATH = BASE_DIR / "orders.csv"
SHIPMENTS_PATH = BASE_DIR / "shipment.csv"

def ensure_inputs_exist() -> None:
    missing = []
    if not ORDERS_PATH.exists():
        missing.append(str(ORDERS_PATH))
    if not SHIPMENTS_PATH.exists():
        missing.append(str(SHIPMENTS_PATH))
    if missing:
        st.error(
            "Error loading data: file(s) not found:\n" + "\n".join(missing)
            + "\n\nTip: Launch Streamlit from the project root and keep CSVs in my-case/."
        )
        st.stop()

@st.cache_data(show_spinner=False)
def load_base_params_df() -> pd.DataFrame:
    """Return a DataFrame of base parameters per SKU from orders/shipment CSVs."""
    df = pd.DataFrame(load_sku_params(ORDERS_PATH, SHIPMENTS_PATH))
    # Convert list of dataclasses to DataFrame if needed
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame([p.__dict__ for p in df])
    return df

# ============ UI ============

st.set_page_config(page_title="Supply Chain Monte Carlo — Demand & Supply Variability", layout="wide")

st.title("Supply Chain Monte Carlo — Demand & Supply Variability")
st.write(
    "Adjust assumptions for demand upside and variability vs. supply cadence and variability, then run Monte Carlo "
    "to estimate probability of stockout, sales at risk, revenue at risk, probability of overstock, and "
    "most-likely stockout month."
)

with st.expander("Data source & debug info", expanded=False):
    st.write("**Project root**:", str(BASE_DIR))
    st.write("**Orders CSV**:", str(ORDERS_PATH))
    st.write("**Shipments CSV**:", str(SHIPMENTS_PATH))
    st.write("**Root directory contents:**")
    try:
        st.code("\n".join(sorted(p.name for p in BASE_DIR.iterdir())))
    except Exception as e:
        st.warning(f"Could not list directory: {e}")

# Load data
try:
    ensure_inputs_exist()
    base_df = load_base_params_df()
except Exception as e:
    st.error(f"Error loading data: {e}\n\n{traceback.format_exc()}")
    st.stop()

if base_df.empty:
    st.warning("No SKUs found in orders/shipment files.")
    st.stop()

# ============ Controls ============

left, mid, right = st.columns([1.2, 1, 1.2])

with left:
    st.subheader("Select SKUs")
    all_skus = list(base_df["sku"].astype(str).sort_values())
    selected_skus = st.multiselect(
        "SKUs to simulate",
        options=all_skus,
        default=all_skus,
        help="Pick one or more SKUs for the Monte Carlo run."
    )

with mid:
    st.subheader("Horizon & Variability")
    horizon_days = st.slider("Horizon (days)", min_value=30, max_value=360, step=30, value=180)
    monthly_growth_pct = st.slider("Monthly demand growth (%)", min_value=-20, max_value=60, step=2, value=10)
    demand_cv = st.slider("Demand variability (CV)", min_value=0.0, max_value=0.8, step=0.05, value=0.20)
    supply_cv = st.slider("Supply variability (CV)", min_value=0.0, max_value=0.8, step=0.05, value=0.10)

with right:
    st.subheader("Simulation Settings")
    iterations = st.number_input("Iterations", min_value=100, max_value=10000, step=100, value=1000)
    overstock_doc_threshold = st.number_input("Overstock Days-of-Cover threshold", min_value=0.0, step=5.0, value=30.0)

st.markdown("---")

# ASP inputs (optional) to convert SAR -> Revenue at Risk
asp_cols = st.columns(len(selected_skus) if selected_skus else 1)
asp_map: dict[str, float] = {}
if selected_skus:
    st.subheader("Optional: ASP per SKU (to estimate Revenue at Risk)")
    for i, sku in enumerate(selected_skus):
        with asp_cols[i]:
            asp_map[sku] = st.number_input(f"ASP — {sku}", min_value=0.0, step=1.0, value=0.0)

# ============ Run Simulation ============

run_col, _ = st.columns([1,3])
with run_col:
    run_btn = st.button("Run Monte Carlo", type="primary")

if run_btn:
    if not selected_skus:
        st.warning("Please select at least one SKU.")
        st.stop()

    # Filter base params to selected SKUs
    params_df = base_df[base_df["sku"].isin(selected_skus)].copy()
    if params_df.empty:
        st.warning("Selected SKUs not found in the base parameters.")
        st.stop()

    # Show base params snapshot
    with st.expander("Base parameters derived from data (per SKU)", expanded=False):
        st.dataframe(
            params_df.rename(columns={
                "sku": "SKU",
                "initial_inventory": "Initial Inventory (units)",
                "base_demand_per_day": "Base Demand / Day",
                "supply_per_day": "Supply / Day",
            }),
            use_container_width=True
        )

    # Convert monthly growth % → decimal
    monthly_growth = monthly_growth_pct / 100.0

    results = []
    for _, row in params_df.iterrows():
        res = simulate_inventory_paths(
            params=row,
            horizon_days=horizon_days,
            monthly_demand_growth=monthly_growth,
            demand_cv=demand_cv,
            supply_cv=supply_cv,
            iterations=int(iterations),
            overstock_doc_threshold=float(overstock_doc_threshold),
        )
        # Optional Revenue at Risk if ASP provided
        sku = row["sku"]
        asp = float(asp_map.get(sku, 0.0) or 0.0)
        if asp > 0:
            res["avg_revenue_at_risk"] = res["avg_sales_at_risk"] * asp
            res["p90_revenue_at_risk"] = res["p90_sales_at_risk"] * asp
        results.append(res)

    if not results:
        st.warning("No results produced. Check selections and try again.")
        st.stop()

    out_df = pd.DataFrame(results)

    # Formatting / ordering
    cols_order = [
        "sku",
        "oos_probability",
        "most_likely_stockout_month",
        "avg_sales_at_risk",
        "p90_sales_at_risk",
        "prob_overstock_end",
        "iterations",
    ]
    if "avg_revenue_at_risk" in out_df.columns:
        cols_order.insert(4, "avg_revenue_at_risk")
        cols_order.insert(6, "p90_revenue_at_risk")

    for c in ["oos_probability", "prob_overstock_end"]:
        if c in out_df.columns:
            out_df[c] = (out_df[c] * 100).round(1)  # to % display

    # Present
    st.subheader("Simulation Results")
    st.dataframe(
        out_df[cols_order].rename(columns={
            "sku": "SKU",
            "oos_probability": "OOS Probability (%)",
            "most_likely_stockout_month": "Most Likely Stockout Month",
            "avg_sales_at_risk": "Avg Sales at Risk (units)",
            "avg_revenue_at_risk": "Avg Revenue at Risk",
            "p90_sales_at_risk": "P90 Sales at Risk (units)",
            "p90_revenue_at_risk": "P90 Revenue at Risk",
            "prob_overstock_end": "Prob Overstock at End (%)",
            "iterations": "Iterations",
        }),
        use_container_width=True
    )

    # Download
    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download results as CSV",
        data=csv_bytes,
        file_name="mc_results.csv",
        mime="text/csv",
    )

    st.success("Monte Carlo completed.")

# Footer note (light guidance for users)
st.caption(
    "Notes: Velocity and supply rates are inferred from case data. Results are illustrative; calibrate with historical signal, "
    "lead-time variability, and channel mix for production use."
)

