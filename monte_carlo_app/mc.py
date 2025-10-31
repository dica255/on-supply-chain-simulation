
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd

@dataclass
class SkuParams:
    sku: str
    initial_inventory: float
    base_demand_per_day: float
    supply_per_day: float

def _load_base_params(orders_csv: str | Path, ship_csv: str | Path) -> pd.DataFrame:
    orders = pd.read_csv(orders_csv)
    ship = pd.read_csv(ship_csv)

    orders["order_datetime"] = pd.to_datetime(orders["order_datetime"], errors="coerce")
    ship["delivery_date"] = pd.to_datetime(ship["delivery_date"], errors="coerce")

    orders["quantity"] = pd.to_numeric(orders["quantity"], errors="coerce").fillna(0.0)
    ship["quantity"] = pd.to_numeric(ship["quantity"], errors="coerce").fillna(0.0)

    demand_tot = orders.groupby("sku", as_index=False)["quantity"].sum().rename(columns={"quantity":"total_ordered_to_date"})
    supply_tot = ship.groupby("sku", as_index=False)["quantity"].sum().rename(columns={"quantity":"total_supplied_to_date"})
    totals = demand_tot.merge(supply_tot, on="sku", how="outer").fillna(0.0)
    totals["initial_inventory"] = totals["total_supplied_to_date"] - totals["total_ordered_to_date"]

    orders_daily = (orders.assign(date=orders["order_datetime"].dt.floor("D"))
                           .groupby(["sku","date"], as_index=False)["quantity"].sum())
    def last_ma7(frame: pd.DataFrame) -> float:
        f = frame.sort_values("date").copy()
        if f.empty:
            return 0.0
        full = pd.DataFrame({"date": pd.date_range(f["date"].min(), f["date"].max(), freq="D")})
        m = full.merge(f, on="date", how="left").fillna({"quantity":0.0})
        return float(m["quantity"].rolling(7, min_periods=1).mean().iloc[-1])

    base_dem = orders_daily.groupby("sku").apply(last_ma7).rename("base_demand_per_day").reset_index()

    ship_daily = (ship.assign(date=ship["delivery_date"].dt.floor("D"))
                       .groupby(["sku","date"], as_index=False)["quantity"].sum())
    if ship_daily.empty:
        base_sup = pd.DataFrame({"sku": [], "supply_per_day": []})
    else:
        max_date = ship_daily["date"].max()
        cutoff = max_date - pd.Timedelta(days=29)
        recent = ship_daily[ship_daily["date"] >= cutoff]
        recent_rate = recent.groupby("sku")["quantity"].sum() / max((max_date - cutoff).days + 1, 1)
        overall_rate = ship_daily.groupby("sku")["quantity"].sum() / max((ship_daily["date"].max() - ship_daily["date"].min()).days + 1, 1)
        base_sup = recent_rate.rename("supply_per_day").reset_index()
        if base_sup.empty:
            base_sup = overall_rate.rename("supply_per_day").reset_index()

    params = totals.merge(base_dem, on="sku", how="left").merge(base_sup, on="sku", how="left")
    params["base_demand_per_day"] = params["base_demand_per_day"].fillna(0.0)
    params["supply_per_day"] = params["supply_per_day"].fillna(0.0)
    return params[["sku","initial_inventory","base_demand_per_day","supply_per_day"]]

def load_sku_params(orders_csv: str | Path, ship_csv: str | Path, sku_filter: List[str] | None=None):
    df = _load_base_params(orders_csv, ship_csv)
    if sku_filter:
        df = df[df["sku"].isin(sku_filter)]
    return [SkuParams(row.sku, row.initial_inventory, row.base_demand_per_day, row.supply_per_day)
            for row in df.itertuples(index=False)]

def simulate_inventory_paths(
    params: SkuParams,
    horizon_days: int = 180,
    monthly_demand_growth: float = 0.0,
    demand_cv: float = 0.2,
    supply_cv: float = 0.1,
    iterations: int = 1000,
    overstock_doc_threshold: float = 30.0,
):
    """Monte Carlo simulation for a single SKU.

    demand_cv / supply_cv are coefficients of variation (std = mean * cv) for daily demand/supply.
    Returns a dict with summary metrics.
    """
    month_len = 30
    oos_flags = []
    oos_days = []
    sar_values = []
    end_inventory = []

    inv0 = params.initial_inventory
    d0 = params.base_demand_per_day
    s = params.supply_per_day

    rng = np.random.default_rng()

    for _ in range(iterations):
        inv = inv0
        d_rate = d0
        oos_day = None
        sar = 0.0

        for day in range(1, horizon_days + 1):
            if day % month_len == 1 and day > 1:
                d_rate *= (1.0 + monthly_demand_growth)

            d_mean = d_rate
            d_sd = abs(d_mean) * demand_cv
            demand = max(0.0, rng.normal(d_mean, d_sd))

            s_mean = s
            s_sd = abs(s_mean) * supply_cv
            supply = max(0.0, rng.normal(s_mean, s_sd))

            inv = inv + supply - demand

            if inv < 0 and oos_day is None:
                oos_day = day
                sar += -inv
            elif inv < 0:
                sar += -inv

        oos_flags.append(oos_day is not None)
        oos_days.append(oos_day if oos_day is not None else np.nan)
        sar_values.append(sar)
        end_inventory.append(inv)

    oos_prob = float(np.mean(oos_flags)) if iterations > 0 else 0.0
    avg_sar = float(np.mean(sar_values)) if iterations > 0 else 0.0
    p90_sar = float(np.nanpercentile(sar_values, 90)) if iterations > 0 else 0.0

    if horizon_days > 0:
        final_demand_rate = d0 * ((1.0 + monthly_demand_growth) ** (horizon_days // month_len))
        final_demand_rate = max(final_demand_rate, 1e-6)
        end_doc = np.array(end_inventory) / final_demand_rate
        prob_overstock = float(np.mean(end_doc > overstock_doc_threshold))
    else:
        prob_overstock = 0.0

    valid_oos_days = np.array([d for d in oos_days if not np.isnan(d)])
    if valid_oos_days.size > 0:
        bins = np.arange(0, horizon_days + month_len, month_len)
        hist, edges = np.histogram(valid_oos_days, bins=bins)
        idx = int(np.argmax(hist))
        most_likely_stockout_month = int(np.ceil(edges[idx+1] / month_len))
    else:
        most_likely_stockout_month = None

    return {
        "sku": params.sku,
        "oos_probability": oos_prob,
        "avg_sales_at_risk": avg_sar,
        "p90_sales_at_risk": p90_sar,
        "prob_overstock_end": prob_overstock,
        "most_likely_stockout_month": most_likely_stockout_month,
        "iterations": iterations,
    }
