"""Week 6 deep-dive analytics for the supplied B2B marketplace datasets.

Run from project root:
    python src/deep_dive.py

This analysis deliberately separates customer profiles, B2B orders and product
catalogue because the supplied files have no valid shared customer/product keys.
It does not create a lead-conversion model or claim lead-scoring performance.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "outputs" / "week6_deep_dive"
FIG_DIR = OUT_DIR / "figures"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT_DIR / name, index=False)


def _cramers_v(table: pd.DataFrame) -> float:
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    denom = n * min(r - 1, k - 1)
    return float(np.sqrt(chi2 / denom)) if denom > 0 else float("nan")


def _epsilon_squared(h: float, n: int, groups: int) -> float:
    if n <= groups:
        return float("nan")
    return float(max(0.0, (h - groups + 1) / (n - groups)))


def _wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    lo, hi = proportion_confint(k, n, method="wilson")
    return float(lo), float(hi)


def _cohort_period_index(order_period: pd.Period, cohort_period: pd.Period) -> int:
    return int(order_period.ordinal - cohort_period.ordinal)


def _add_test(rows: list[dict], name: str, method: str, statistic: float,
              p_value: float, effect_name: str, effect_size: float,
              null_hypothesis: str, interpretation: str) -> None:
    rows.append({
        "test": name,
        "method": method,
        "statistic": float(statistic),
        "p_value": float(p_value),
        "effect_size_name": effect_name,
        "effect_size": float(effect_size),
        "null_hypothesis": null_hypothesis,
        "interpretation_at_5pct": interpretation,
    })


def run_analysis(project_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    global PROJECT_ROOT, RAW_DIR, OUT_DIR, FIG_DIR
    PROJECT_ROOT = Path(project_root).resolve()
    RAW_DIR = PROJECT_ROOT / "data" / "raw"
    OUT_DIR = PROJECT_ROOT / "outputs" / "week6_deep_dive"
    FIG_DIR = OUT_DIR / "figures"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    customer_path = RAW_DIR / "da_customer_profiles.csv"
    product_path = RAW_DIR / "da_product_catalogue.csv"
    orders_path = RAW_DIR / "da_b2b_orders.csv"
    for path in [customer_path, product_path, orders_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required source file not found: {path}")

    customers = pd.read_csv(customer_path)
    products = pd.read_csv(product_path)
    orders = pd.read_csv(orders_path)

    customers["First_Purchase_Date"] = pd.to_datetime(customers["First_Purchase_Date"], errors="coerce")
    customers["Last_Purchase_Date"] = pd.to_datetime(customers["Last_Purchase_Date"], errors="coerce")
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")

    # ------------------------------------------------------------------
    # 1. Data quality and scope assessment
    # ------------------------------------------------------------------
    customer_date_anomaly = customers["Last_Purchase_Date"] < customers["First_Purchase_Date"]
    orders["calculated_value_inr"] = orders["quantity_units"] * orders["unit_price_inr"]
    value_mismatch = (orders["calculated_value_inr"] - orders["total_value_inr"]).abs() > 0.01
    return_over_order = orders["return_qty"] > orders["quantity_units"]
    quality_rows = [
        ["customer_profiles", "records", len(customers), "informational", "Customer profile row count"],
        ["product_catalogue", "records", len(products), "informational", "Product catalogue row count"],
        ["b2b_orders", "records", len(orders), "informational", "B2B order row count"],
        ["customer_profiles", "missing_cells", int(customers.isna().sum().sum()), "pass" if not customers.isna().any().any() else "review", "Missing values across all customer columns"],
        ["product_catalogue", "missing_cells", int(products.isna().sum().sum()), "pass" if not products.isna().any().any() else "review", "Missing values across all product columns"],
        ["b2b_orders", "missing_cells", int(orders.isna().sum().sum()), "pass" if not orders.isna().any().any() else "review", "Missing values across all order columns"],
        ["customer_profiles", "duplicate_rows", int(customers.duplicated().sum()), "pass" if not customers.duplicated().any() else "review", "Fully duplicated customer rows"],
        ["product_catalogue", "duplicate_rows", int(products.duplicated().sum()), "pass" if not products.duplicated().any() else "review", "Fully duplicated product rows"],
        ["b2b_orders", "duplicate_rows", int(orders.duplicated().sum()), "pass" if not orders.duplicated().any() else "review", "Fully duplicated order rows"],
        ["customer_profiles", "purchase_date_order_anomalies", int(customer_date_anomaly.sum()), "review" if customer_date_anomaly.any() else "pass", "Last purchase date is earlier than first purchase date"],
        ["b2b_orders", "return_qty_gt_order_qty", int(return_over_order.sum()), "review" if return_over_order.any() else "pass", "Returned quantity exceeds ordered quantity"],
        ["b2b_orders", "total_value_mismatches", int(value_mismatch.sum()), "pass" if not value_mismatch.any() else "review", "total_value_inr versus quantity_units × unit_price_inr (1 paise tolerance)"],
        ["b2b_orders", "duplicate_order_ids", int(orders["order_id"].duplicated().sum()), "pass" if not orders["order_id"].duplicated().any() else "review", "Duplicate order IDs"],
        ["b2b_orders", "unique_buyers", int(orders["buyer_id"].nunique()), "informational", "Distinct buyer IDs in B2B order data"],
        ["b2b_orders", "unique_sellers", int(orders["seller_id"].nunique()), "informational", "Distinct seller IDs in B2B order data"],
        ["customer_profiles", "churn_positive_labels", int(customers["Churned"].sum()), "review", "Only six positive churn labels; avoid predictive claims"],
        ["customer_profiles", "positive_churn_rows_with_date_anomaly", int((customers["Churned"].eq(1) & customer_date_anomaly).sum()), "review", "Positive churn labels coinciding with chronology anomaly"],
    ]
    quality = pd.DataFrame(quality_rows, columns=["dataset", "check", "value", "status", "definition"])
    _save_csv(quality, "data_quality_checks.csv")

    # ------------------------------------------------------------------
    # 2. Buyer-level RFM segmentation on B2B orders
    # ------------------------------------------------------------------
    as_of_date = orders["order_date"].max().normalize() + pd.Timedelta(days=1)
    rfm = orders.groupby("buyer_id").agg(
        last_order_date=("order_date", "max"),
        frequency_orders=("order_id", "nunique"),
        monetary_value_inr=("total_value_inr", "sum"),
        average_order_value_inr=("total_value_inr", "mean"),
        categories_purchased=("category", "nunique"),
        sellers_used=("seller_id", "nunique"),
    ).reset_index()
    rfm["recency_days"] = (as_of_date - rfm["last_order_date"]).dt.days
    # Rank-first qcut ensures deterministic, near-equal quintiles even with ties.
    rfm["R_score"] = pd.qcut(rfm["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F_score"] = pd.qcut(rfm["frequency_orders"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["M_score"] = pd.qcut(rfm["monetary_value_inr"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["RFM_score"] = rfm[["R_score", "F_score", "M_score"]].sum(axis=1)
    rfm["segment"] = np.select(
        [rfm["RFM_score"] >= 13, rfm["RFM_score"] >= 10, rfm["RFM_score"] >= 7, rfm["RFM_score"] >= 5],
        ["Champions", "Loyal / High Value", "Potential", "At Risk"],
        default="Hibernating",
    )
    rfm["monetary_value_crore"] = rfm["monetary_value_inr"] / 10_000_000
    _save_csv(rfm, "buyer_rfm_segments.csv")

    segment_summary = rfm.groupby("segment", observed=True).agg(
        buyers=("buyer_id", "nunique"),
        total_b2b_revenue_inr=("monetary_value_inr", "sum"),
        median_revenue_per_buyer_inr=("monetary_value_inr", "median"),
        mean_recency_days=("recency_days", "mean"),
        median_orders_per_buyer=("frequency_orders", "median"),
        mean_categories_per_buyer=("categories_purchased", "mean"),
    ).reset_index()
    segment_summary["buyer_share_pct"] = 100 * segment_summary["buyers"] / rfm["buyer_id"].nunique()
    segment_summary["revenue_share_pct"] = 100 * segment_summary["total_b2b_revenue_inr"] / rfm["monetary_value_inr"].sum()
    _save_csv(segment_summary, "rfm_segment_summary.csv")

    # ------------------------------------------------------------------
    # 3. Quarterly acquisition cohorts and repeat activity
    # ------------------------------------------------------------------
    cohort_orders = orders[["buyer_id", "order_date", "order_id", "total_value_inr"]].copy()
    cohort_orders["order_quarter"] = cohort_orders["order_date"].dt.to_period("Q")
    first_quarter = cohort_orders.groupby("buyer_id")["order_quarter"].min().rename("cohort_quarter")
    cohort_orders = cohort_orders.join(first_quarter, on="buyer_id")
    cohort_orders["quarter_index"] = [
        _cohort_period_index(order_q, cohort_q)
        for order_q, cohort_q in zip(cohort_orders["order_quarter"], cohort_orders["cohort_quarter"])
    ]
    cohort_counts = cohort_orders.groupby(["cohort_quarter", "quarter_index"])["buyer_id"].nunique().unstack(fill_value=0)
    cohort_sizes = cohort_orders.groupby("cohort_quarter")["buyer_id"].nunique()
    cohort_rates = cohort_counts.div(cohort_sizes, axis=0)
    cohort_rates.index = cohort_rates.index.astype(str)
    cohort_counts.index = cohort_counts.index.astype(str)
    cohort_counts.to_csv(OUT_DIR / "quarterly_cohort_active_buyers.csv")
    cohort_rates.to_csv(OUT_DIR / "quarterly_cohort_retention_rates.csv")

    last_quarter = orders["order_date"].max().to_period("Q")
    cohort_summary_rows = []
    for cohort_period, size in cohort_sizes.items():
        row = {"cohort_quarter": str(cohort_period), "cohort_size": int(size)}
        for k in [1, 2, 3, 4]:
            available = (last_quarter.ordinal - cohort_period.ordinal) >= k
            row[f"q_plus_{k}_retention_pct"] = round(float(cohort_rates.loc[str(cohort_period), k] * 100), 2) if available and k in cohort_rates.columns else np.nan
            row[f"q_plus_{k}_observable"] = bool(available)
        cohort_summary_rows.append(row)
    cohort_summary = pd.DataFrame(cohort_summary_rows)
    _save_csv(cohort_summary, "quarterly_cohort_summary.csv")

    pooled_cohort_retention = []
    for k in [1, 2, 3, 4]:
        eligible = [q for q in cohort_sizes.index if (last_quarter.ordinal - q.ordinal) >= k]
        numerator = sum(int(cohort_counts.loc[str(q), k]) for q in eligible if k in cohort_counts.columns)
        denominator = sum(int(cohort_sizes.loc[q]) for q in eligible)
        pooled_cohort_retention.append({
            "quarter_after_acquisition": k,
            "eligible_cohorts": len(eligible),
            "buyers_in_eligible_cohorts": denominator,
            "active_buyers_in_followup_quarter": numerator,
            "pooled_repeat_activity_rate_pct": 100 * numerator / denominator if denominator else np.nan,
            "definition": "Share of cohort buyers placing at least one order in the exact follow-up quarter; reactivation is counted; later cohorts excluded until observable.",
        })
    pooled_retention = pd.DataFrame(pooled_cohort_retention)
    _save_csv(pooled_retention, "pooled_quarterly_retention.csv")

    # ------------------------------------------------------------------
    # 4. Category, payment-term, annual and monthly performance
    # ------------------------------------------------------------------
    orders["year"] = orders["order_date"].dt.year
    orders["month"] = orders["order_date"].dt.to_period("M").astype(str)
    category = orders.groupby("category").agg(
        orders=("order_id", "nunique"),
        unique_buyers=("buyer_id", "nunique"),
        gmv_inr=("total_value_inr", "sum"),
        average_order_value_inr=("total_value_inr", "mean"),
        median_order_value_inr=("total_value_inr", "median"),
        on_time_rate=("on_time_delivery", "mean"),
        average_delivery_days=("delivery_days", "mean"),
        ordered_units=("quantity_units", "sum"),
        returned_units=("return_qty", "sum"),
    ).reset_index()
    category["gmv_share_pct"] = 100 * category["gmv_inr"] / category["gmv_inr"].sum()
    category["return_unit_rate_pct"] = 100 * category["returned_units"] / category["ordered_units"]
    category["on_time_rate_pct"] = 100 * category["on_time_rate"]
    _save_csv(category.sort_values("gmv_inr", ascending=False), "category_performance.csv")

    payment = orders.groupby("payment_terms").agg(
        orders=("order_id", "nunique"),
        gmv_inr=("total_value_inr", "sum"),
        average_order_value_inr=("total_value_inr", "mean"),
        on_time_rate=("on_time_delivery", "mean"),
        average_delivery_days=("delivery_days", "mean"),
        ordered_units=("quantity_units", "sum"),
        returned_units=("return_qty", "sum"),
    ).reset_index()
    payment["on_time_rate_pct"] = 100 * payment["on_time_rate"]
    payment["return_unit_rate_pct"] = 100 * payment["returned_units"] / payment["ordered_units"]
    _save_csv(payment, "payment_terms_performance.csv")

    monthly = orders.groupby("month").agg(
        orders=("order_id", "nunique"),
        unique_buyers=("buyer_id", "nunique"),
        gmv_inr=("total_value_inr", "sum"),
        average_order_value_inr=("total_value_inr", "mean"),
        on_time_rate=("on_time_delivery", "mean"),
        average_delivery_days=("delivery_days", "mean"),
    ).reset_index()
    _save_csv(monthly, "monthly_performance.csv")

    annual = orders.groupby("year").agg(
        orders=("order_id", "nunique"),
        unique_buyers=("buyer_id", "nunique"),
        unique_sellers=("seller_id", "nunique"),
        gmv_inr=("total_value_inr", "sum"),
        average_order_value_inr=("total_value_inr", "mean"),
        median_order_value_inr=("total_value_inr", "median"),
        on_time_rate=("on_time_delivery", "mean"),
        average_delivery_days=("delivery_days", "mean"),
        ordered_units=("quantity_units", "sum"),
        returned_units=("return_qty", "sum"),
    ).reset_index()
    annual["return_unit_rate_pct"] = 100 * annual["returned_units"] / annual["ordered_units"]
    annual["on_time_rate_pct"] = 100 * annual["on_time_rate"]
    if len(annual) >= 2:
        annual["gmv_yoy_change_pct"] = annual["gmv_inr"].pct_change() * 100
        annual["orders_yoy_change_pct"] = annual["orders"].pct_change() * 100
    _save_csv(annual, "annual_performance.csv")

    # ------------------------------------------------------------------
    # 5. Product catalogue profitability and inventory segmentation
    # ------------------------------------------------------------------
    products["gross_margin_pct"] = 100 * (products["MRP"] - products["COGS"]) / products["MRP"]
    products["stock_cover_months"] = products["Stock_Units"] / products["Avg_Monthly_Sales"].replace(0, np.nan)
    products["margin_band"] = pd.cut(
        products["gross_margin_pct"], bins=[-np.inf, 30, 50, 70, np.inf],
        labels=["Low (<30%)", "Moderate (30-50%)", "High (50-70%)", "Very high (>70%)"],
        right=False,
    ).astype(str)
    products["stock_status"] = pd.cut(
        products["stock_cover_months"], bins=[-np.inf, 1, 2, 4, np.inf],
        labels=["Critical (<=1 month)", "Low (>1-2 months)", "Healthy (>2-4 months)", "High (>4 months)"],
        right=True,
    ).astype(str)
    _save_csv(products, "product_inventory_segmentation.csv")

    inventory_category = products.groupby("Category").agg(
        products=("Product_ID", "nunique"),
        mean_gross_margin_pct=("gross_margin_pct", "mean"),
        median_gross_margin_pct=("gross_margin_pct", "median"),
        stock_units=("Stock_Units", "sum"),
        average_monthly_sales_units=("Avg_Monthly_Sales", "sum"),
    ).reset_index()
    inventory_category["aggregate_stock_cover_months"] = inventory_category["stock_units"] / inventory_category["average_monthly_sales_units"]
    _save_csv(inventory_category, "product_category_inventory_summary.csv")

    # ------------------------------------------------------------------
    # 6. Statistical tests and effect sizes (exploratory)
    # ------------------------------------------------------------------
    tests: list[dict] = []
    cat_value_groups = [g["total_value_inr"].to_numpy() for _, g in orders.groupby("category")]
    cat_delivery_groups = [g["delivery_days"].to_numpy() for _, g in orders.groupby("category")]
    kw_value = stats.kruskal(*cat_value_groups)
    kw_delivery = stats.kruskal(*cat_delivery_groups)
    _add_test(tests, "Order value distribution across categories", "Kruskal-Wallis H",
              kw_value.statistic, kw_value.pvalue, "epsilon-squared",
              _epsilon_squared(kw_value.statistic, len(orders), len(cat_value_groups)),
              "Order value distributions are equal across categories.",
              "No statistically significant difference detected at alpha=0.05." if kw_value.pvalue >= .05 else "Evidence of a difference across categories at alpha=0.05.")
    _add_test(tests, "Delivery days across categories", "Kruskal-Wallis H",
              kw_delivery.statistic, kw_delivery.pvalue, "epsilon-squared",
              _epsilon_squared(kw_delivery.statistic, len(orders), len(cat_delivery_groups)),
              "Delivery-day distributions are equal across categories.",
              "No statistically significant difference detected at alpha=0.05." if kw_delivery.pvalue >= .05 else "Evidence of a difference across categories at alpha=0.05.")

    pay_table = pd.crosstab(orders["payment_terms"], orders["on_time_delivery"])
    pay_chi = stats.chi2_contingency(pay_table)
    _add_test(tests, "On-time delivery association with payment terms", "Chi-square independence",
              pay_chi.statistic, pay_chi.pvalue, "Cramer's V", _cramers_v(pay_table),
              "Payment terms and on-time delivery are independent.",
              "No statistically significant association detected at alpha=0.05." if pay_chi.pvalue >= .05 else "Evidence of an association at alpha=0.05.")

    category_table = pd.crosstab(orders["category"], orders["on_time_delivery"])
    category_chi = stats.chi2_contingency(category_table)
    _add_test(tests, "On-time delivery association with order category", "Chi-square independence",
              category_chi.statistic, category_chi.pvalue, "Cramer's V", _cramers_v(category_table),
              "Category and on-time delivery are independent.",
              "No statistically significant association detected at alpha=0.05." if category_chi.pvalue >= .05 else "Evidence of an association at alpha=0.05.")

    year_values = sorted(orders["year"].unique())
    if len(year_values) >= 2:
        y0, y1 = year_values[-2], year_values[-1]
        g0, g1 = orders.loc[orders.year == y0], orders.loc[orders.year == y1]
        mw_value = stats.mannwhitneyu(g0["total_value_inr"], g1["total_value_inr"], alternative="two-sided")
        value_rank_biserial = 2 * mw_value.statistic / (len(g0) * len(g1)) - 1
        _add_test(tests, f"Order value distribution: {y0} vs {y1}", "Mann-Whitney U",
                  mw_value.statistic, mw_value.pvalue, "rank-biserial correlation", value_rank_biserial,
                  "Order value distributions are equal between years.",
                  "No statistically significant difference detected at alpha=0.05." if mw_value.pvalue >= .05 else "Evidence of a difference between years at alpha=0.05.")

        mw_delivery = stats.mannwhitneyu(g0["delivery_days"], g1["delivery_days"], alternative="two-sided")
        delivery_rank_biserial = 2 * mw_delivery.statistic / (len(g0) * len(g1)) - 1
        _add_test(tests, f"Delivery days distribution: {y0} vs {y1}", "Mann-Whitney U",
                  mw_delivery.statistic, mw_delivery.pvalue, "rank-biserial correlation", delivery_rank_biserial,
                  "Delivery-day distributions are equal between years.",
                  "No statistically significant difference detected at alpha=0.05." if mw_delivery.pvalue >= .05 else "Evidence of a difference between years at alpha=0.05.")

        year_table = pd.crosstab(orders["year"], orders["on_time_delivery"])
        year_chi = stats.chi2_contingency(year_table)
        _add_test(tests, f"On-time delivery association with year ({y0} vs {y1})", "Chi-square independence",
                  year_chi.statistic, year_chi.pvalue, "Cramer's V", _cramers_v(year_table),
                  "Year and on-time delivery are independent.",
                  "No statistically significant difference detected at alpha=0.05." if year_chi.pvalue >= .05 else "Evidence of a difference between years at alpha=0.05.")

    spearman = stats.spearmanr(orders["total_value_inr"], orders["delivery_days"])
    _add_test(tests, "Order value and delivery days association", "Spearman rank correlation",
              spearman.statistic, spearman.pvalue, "Spearman rho", spearman.statistic,
              "There is no monotonic association between order value and delivery days.",
              "No statistically significant monotonic association detected at alpha=0.05." if spearman.pvalue >= .05 else "Evidence of a monotonic association at alpha=0.05.")

    test_df = pd.DataFrame(tests)
    test_df["bh_q_value"] = multipletests(test_df["p_value"], method="fdr_bh")[1]
    test_df["significant_after_bh_5pct"] = test_df["bh_q_value"] < 0.05
    _save_csv(test_df, "statistical_tests.csv")

    # ------------------------------------------------------------------
    # 7. Customer profile diagnostics (not linked to B2B buyer IDs)
    # ------------------------------------------------------------------
    customer_channel = customers.groupby("Acquisition_Channel").agg(
        customers=("Customer_ID", "nunique"),
        revenue_inr=("Total_Revenue", "sum"),
        mean_revenue_inr=("Total_Revenue", "mean"),
        mean_orders=("Total_Orders", "mean"),
        churned_customers=("Churned", "sum"),
        churn_rate=("Churned", "mean"),
    ).reset_index()
    customer_channel["churn_rate_pct"] = 100 * customer_channel["churn_rate"]
    _save_csv(customer_channel, "customer_profile_channel_summary.csv")
    customer_diagnostics = pd.DataFrame([
        {"metric": "customer_profiles", "value": len(customers), "note": "Separate customer profile extract; not joinable to B2B buyer_id."},
        {"metric": "churned_labels", "value": int(customers["Churned"].sum()), "note": "Only 6 positives (3.0%); highly imbalanced."},
        {"metric": "churn_positive_labels_with_date_anomaly", "value": int((customers["Churned"].eq(1) & customer_date_anomaly).sum()), "note": "2 of 6 positive labels also have last purchase before first purchase."},
        {"metric": "purchase_date_order_anomalies", "value": int(customer_date_anomaly.sum()), "note": "42 records require source-system correction or business explanation."},
    ])
    _save_csv(customer_diagnostics, "customer_profile_diagnostics.csv")

    # ------------------------------------------------------------------
    # 8. Headline KPIs and buyer concentration
    # ------------------------------------------------------------------
    total_gmv = float(orders["total_value_inr"].sum())
    total_units = int(orders["quantity_units"].sum())
    return_units = int(orders["return_qty"].sum())
    total_buyers = int(orders["buyer_id"].nunique())
    sorted_buyers = rfm.sort_values("monetary_value_inr", ascending=False)
    concentration = {
        f"top_{n}_buyer_revenue_share_pct": float(sorted_buyers.head(n)["monetary_value_inr"].sum() / total_gmv * 100)
        for n in [10, 20, 30]
    }
    year_rows = annual.set_index("year")
    ontime_all = int(orders["on_time_delivery"].sum())
    ontime_lo, ontime_hi = _wilson(ontime_all, len(orders))
    product_margin_mean = float(products["gross_margin_pct"].mean())
    stock_coverage = float(products["Stock_Units"].sum() / products["Avg_Monthly_Sales"].sum())
    churn_positive_with_issue = int((customers["Churned"].eq(1) & customer_date_anomaly).sum())

    kpis = [
        ["B2B orders", len(orders), "orders", "Order extract row count"],
        ["Unique B2B buyers", total_buyers, "buyers", "Distinct buyer_id values"],
        ["Unique sellers", int(orders["seller_id"].nunique()), "sellers", "Distinct seller_id values"],
        ["Order history start", str(orders["order_date"].min().date()), "date", "Earliest order date"],
        ["Order history end", str(orders["order_date"].max().date()), "date", "Latest order date"],
        ["Total B2B GMV", total_gmv, "INR", "Sum of total_value_inr"],
        ["Average order value", float(orders["total_value_inr"].mean()), "INR", "Mean order value"],
        ["Median order value", float(orders["total_value_inr"].median()), "INR", "Median order value"],
        ["On-time delivery rate", float(orders["on_time_delivery"].mean() * 100), "%", "Share with on_time_delivery = 1"],
        ["On-time rate Wilson CI lower", ontime_lo * 100, "%", "95% Wilson interval lower bound"],
        ["On-time rate Wilson CI upper", ontime_hi * 100, "%", "95% Wilson interval upper bound"],
        ["Average delivery days", float(orders["delivery_days"].mean()), "days", "Mean delivery_days"],
        ["Weighted return unit rate", return_units / total_units * 100, "%", "Sum return_qty / sum quantity_units"],
        ["RFM as-of date", str(as_of_date.date()), "date", "Day after latest observed B2B order"],
        ["Product count", len(products), "products", "Product catalogue row count"],
        ["Mean product gross margin", product_margin_mean, "%", "Simple arithmetic mean of product-level (MRP - COGS) / MRP across 50 SKUs; no unit-sales weighting available"],
        ["Aggregate stock cover", stock_coverage, "months", "Total stock units / total average monthly sales units"],
        ["Customer profile churn rate", float(customers["Churned"].mean() * 100), "%", "Only 6 positive labels among 200 profile records"],
        ["Customer purchase-date anomalies", int(customer_date_anomaly.sum()), "records", "Last purchase date precedes first purchase date"],
        ["Positive churn labels with date anomaly", churn_positive_with_issue, "records", "2 of 6 churn positives coincide with chronology issue"],
    ]
    for key, val in concentration.items():
        kpis.append([key.replace("_", " "), val, "%", "Share of total B2B order value contributed by top buyers by cumulative monetary value"])
    for _, row in annual.iterrows():
        kpis.extend([
            [f"{int(row['year'])} GMV", float(row["gmv_inr"]), "INR", "Annual total order value"],
            [f"{int(row['year'])} on-time delivery rate", float(row["on_time_rate_pct"]), "%", "Annual share of orders on time"],
            [f"{int(row['year'])} orders", int(row["orders"]), "orders", "Annual order count"],
        ])
    kpi_df = pd.DataFrame(kpis, columns=["metric", "value", "unit", "definition"])
    _save_csv(kpi_df, "deep_dive_kpis.csv")

    # ------------------------------------------------------------------
    # 9. Visualisations
    # ------------------------------------------------------------------
    plt.rcParams.update({"figure.figsize": (10, 5.5), "axes.titlesize": 13, "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "figure.dpi": 130})

    # RFM revenue share
    seg_plot = segment_summary.sort_values("total_b2b_revenue_inr", ascending=True)
    fig, ax = plt.subplots()
    ax.barh(seg_plot["segment"], seg_plot["total_b2b_revenue_inr"] / 10_000_000)
    ax.set_title("B2B Revenue by RFM Buyer Segment")
    ax.set_xlabel("Cumulative B2B order value (INR crore)")
    ax.set_ylabel("Buyer segment")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout(); fig.savefig(FIG_DIR / "rfm_segment_revenue.png", bbox_inches="tight"); plt.close(fig)

    # Category GMV
    cat_plot = category.sort_values("gmv_inr", ascending=True)
    fig, ax = plt.subplots()
    ax.barh(cat_plot["category"], cat_plot["gmv_inr"] / 10_000_000)
    ax.set_title("B2B Gross Merchandise Value by Category")
    ax.set_xlabel("GMV (INR crore)")
    ax.set_ylabel("Category")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout(); fig.savefig(FIG_DIR / "category_gmv.png", bbox_inches="tight"); plt.close(fig)

    # Quarterly cohort heatmap
    heat = cohort_rates.copy()
    heat.columns = [f"Q+{int(c)}" for c in heat.columns]
    fig, ax = plt.subplots(figsize=(11, 5.8))
    im = ax.imshow(heat.to_numpy() * 100, aspect="auto", cmap="Blues", vmin=0, vmax=100)
    ax.set_title("Quarterly Buyer Cohort Repeat-Activity Rate")
    ax.set_xlabel("Quarters since first order quarter")
    ax.set_ylabel("Acquisition cohort")
    ax.set_xticks(range(len(heat.columns)), heat.columns)
    ax.set_yticks(range(len(heat.index)), heat.index)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            val = heat.iloc[i, j]
            if pd.notna(val) and (j == 0 or val > 0):
                ax.text(j, i, f"{val:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if val > .55 else "black")
    fig.colorbar(im, ax=ax, label="Active buyers as % of cohort")
    fig.tight_layout(); fig.savefig(FIG_DIR / "quarterly_cohort_heatmap.png", bbox_inches="tight"); plt.close(fig)

    # Annual business trend
    fig, ax1 = plt.subplots()
    ax1.plot(monthly["month"], monthly["gmv_inr"] / 10_000_000, marker="o", label="Monthly GMV")
    ax1.set_title("Monthly B2B GMV Trend")
    ax1.set_ylabel("GMV (INR crore)")
    ax1.set_xlabel("Month")
    ax1.tick_params(axis="x", rotation=60)
    ax1.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(FIG_DIR / "monthly_gmv_trend.png", bbox_inches="tight"); plt.close(fig)

    # On-time performance by year
    annual_plot = annual.copy()
    fig, ax = plt.subplots()
    ax.bar(annual_plot["year"].astype(str), annual_plot["on_time_rate_pct"])
    ax.set_ylim(0, 100)
    ax.set_title("On-Time Delivery Rate by Year")
    ax.set_xlabel("Year")
    ax.set_ylabel("On-time delivery (%)")
    for i, val in enumerate(annual_plot["on_time_rate_pct"]):
        ax.text(i, val + 1, f"{val:.1f}%", ha="center")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(FIG_DIR / "on_time_by_year.png", bbox_inches="tight"); plt.close(fig)

    # Product stock coverage
    inv_plot = products.sort_values("stock_cover_months", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(inv_plot["Product_ID"], inv_plot["stock_cover_months"])
    ax.axvline(1, linestyle="--", linewidth=1, label="1 month")
    ax.axvline(2, linestyle="--", linewidth=1, label="2 months")
    ax.axvline(4, linestyle="--", linewidth=1, label="4 months")
    ax.set_title("Product Stock Coverage (Months)")
    ax.set_xlabel("Stock units / average monthly sales units")
    ax.set_ylabel("Product ID")
    ax.legend()
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout(); fig.savefig(FIG_DIR / "product_stock_coverage.png", bbox_inches="tight"); plt.close(fig)

    # Buyer concentration curve
    buyer_values = sorted_buyers["monetary_value_inr"].to_numpy()
    cumulative = np.cumsum(buyer_values) / buyer_values.sum()
    buyer_pct = np.arange(1, len(buyer_values) + 1) / len(buyer_values) * 100
    fig, ax = plt.subplots()
    ax.plot(buyer_pct, cumulative * 100, label="Cumulative revenue share")
    ax.plot([0, 100], [0, 100], linestyle="--", label="Equal contribution benchmark")
    ax.set_title("B2B Buyer Revenue Concentration")
    ax.set_xlabel("Cumulative share of buyers (ranked by revenue)")
    ax.set_ylabel("Cumulative share of revenue")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(FIG_DIR / "buyer_revenue_concentration.png", bbox_inches="tight"); plt.close(fig)

    # ------------------------------------------------------------------
    # 10. SQLite tables/views and source manifest
    # ------------------------------------------------------------------
    db_path = OUT_DIR / "week6_deep_dive.db"
    with sqlite3.connect(db_path) as con:
        customers.to_sql("customer_profiles", con, if_exists="replace", index=False)
        products.to_sql("product_catalogue", con, if_exists="replace", index=False)
        orders.to_sql("b2b_orders", con, if_exists="replace", index=False)
        rfm.to_sql("buyer_rfm_segments", con, if_exists="replace", index=False)
        segment_summary.to_sql("rfm_segment_summary", con, if_exists="replace", index=False)
        category.to_sql("category_performance", con, if_exists="replace", index=False)
        payment.to_sql("payment_terms_performance", con, if_exists="replace", index=False)
        cohort_summary.to_sql("quarterly_cohort_summary", con, if_exists="replace", index=False)
        test_df.to_sql("statistical_tests", con, if_exists="replace", index=False)
        con.executescript((PROJECT_ROOT / "sql" / "week6_deep_dive_views.sql").read_text(encoding="utf-8"))

    manifest = {
        "analysis": "Week 6 B2B marketplace deep-dive",
        "analysis_version": "1.0.0",
        "as_of_date_for_rfm": str(as_of_date.date()),
        "source_files": {
            p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
            for p in [customer_path, product_path, orders_path]
        },
        "row_counts": {"customer_profiles": len(customers), "product_catalogue": len(products), "b2b_orders": len(orders)},
        "created_outputs": [
            "buyer_rfm_segments.csv", "rfm_segment_summary.csv", "quarterly_cohort_active_buyers.csv",
            "quarterly_cohort_retention_rates.csv", "quarterly_cohort_summary.csv", "pooled_quarterly_retention.csv",
            "category_performance.csv", "payment_terms_performance.csv", "monthly_performance.csv",
            "annual_performance.csv", "product_inventory_segmentation.csv", "product_category_inventory_summary.csv",
            "statistical_tests.csv", "customer_profile_channel_summary.csv", "customer_profile_diagnostics.csv",
            "data_quality_checks.csv", "deep_dive_kpis.csv", "week6_deep_dive.db",
        ],
        "limitations": [
            "Customer_ID and buyer_id use different identifier systems; no customer-to-order join is made.",
            "Orders have no Product_ID; product catalogue is analysed separately.",
            "No lead-level industry, company size, enquiry type, response time, RFQ count, or conversion target was supplied.",
            "Customer churn has only six positive labels and 42 purchase-date chronology anomalies; no churn model is trained.",
            "Quarterly cohort retention measures activity in the exact follow-up quarter and includes reactivation.",
        ],
    }
    (OUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "orders": orders,
        "customers": customers,
        "products": products,
        "rfm": rfm,
        "segment_summary": segment_summary,
        "cohort_rates": cohort_rates,
        "cohort_summary": cohort_summary,
        "pooled_retention": pooled_retention,
        "category": category,
        "payment": payment,
        "monthly": monthly,
        "annual": annual,
        "product_inventory": products,
        "inventory_category": inventory_category,
        "tests": test_df,
        "quality": quality,
        "kpis": kpi_df,
    }


if __name__ == "__main__":
    result = run_analysis()
    print("Week 6 deep-dive analysis complete.")
    print(f"Output directory: {OUT_DIR}")
    print(f"B2B orders: {len(result['orders'])}; unique buyers: {result['orders']['buyer_id'].nunique()}")
    print(f"RFM segments: {len(result['segment_summary'])}; statistical tests: {len(result['tests'])}")
