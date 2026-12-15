"""Repeatable Week 3 data pipeline for the supplied B2B marketplace datasets.

Run from the project root:
    python src/pipeline.py

The pipeline preserves source records, adds derived fields in processed copies,
creates baseline and data-quality CSVs, monthly/category summaries, and a SQLite DB.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
SQL_FILE = ROOT / "sql" / "views.sql"

FILES = {
    "customers": "da_customer_profiles.csv",
    "products": "da_product_catalogue.csv",
    "orders": "da_b2b_orders.csv",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pct(numerator: float, denominator: float) -> float:
    return float(numerator / denominator * 100) if denominator else float("nan")


def load_sources() -> dict[str, pd.DataFrame]:
    data: dict[str, pd.DataFrame] = {}
    for key, filename in FILES.items():
        path = RAW / filename
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")
        data[key] = pd.read_csv(path)
    return data


def transform_sources(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    customers = data["customers"].copy()
    products = data["products"].copy()
    orders = data["orders"].copy()

    for col in ["First_Purchase_Date", "Last_Purchase_Date"]:
        customers[col] = pd.to_datetime(customers[col], errors="coerce")
    customers["purchase_date_order_valid"] = (
        customers["First_Purchase_Date"].notna()
        & customers["Last_Purchase_Date"].notna()
        & (customers["Last_Purchase_Date"] >= customers["First_Purchase_Date"])
    )
    customers["purchase_tenure_days"] = (
        customers["Last_Purchase_Date"] - customers["First_Purchase_Date"]
    ).dt.days

    products["gross_profit_per_unit"] = products["MRP"] - products["COGS"]
    products["gross_margin_pct"] = (
        (products["MRP"] - products["COGS"]) / products["MRP"].replace(0, pd.NA) * 100
    )
    products["inventory_months_cover"] = (
        products["Stock_Units"] / products["Avg_Monthly_Sales"].replace(0, pd.NA)
    )

    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    orders["return_qty_exceeds_order_qty"] = orders["return_qty"] > orders["quantity_units"]
    orders["return_rate_pct"] = (
        orders["return_qty"] / orders["quantity_units"].replace(0, pd.NA) * 100
    )
    orders["order_month"] = orders["order_date"].dt.to_period("M").astype(str)

    return {"customers": customers, "products": products, "orders": orders}


def build_metrics(raw: dict[str, pd.DataFrame], transformed: dict[str, pd.DataFrame]) -> pd.DataFrame:
    c, p, o = raw["customers"], transformed["products"], transformed["orders"]
    oc = transformed["orders"]
    metrics: list[dict[str, Any]] = []

    def add(domain: str, metric: str, value: Any, unit: str, definition: str) -> None:
        metrics.append({"domain": domain, "metric": metric, "value": value,
                        "unit": unit, "definition": definition})

    # Customer-profile baselines
    add("customers", "customer_profiles", len(c), "records", "Number of customer profile rows.")
    add("customers", "churned_customers", int(c["Churned"].sum()), "customers", "Count where Churned = 1.")
    add("customers", "customer_churn_rate", pct(c["Churned"].sum(), len(c)), "%", "Churned profiles divided by all profiles.")
    add("customers", "churn_label_positive_share", pct(c["Churned"].sum(), len(c)), "%", "Positive-label prevalence; only six positive examples are present.")
    add("customers", "total_customer_reported_orders", int(c["Total_Orders"].sum()), "orders", "Sum of Total_Orders in customer profile data.")
    add("customers", "customer_reported_revenue_total", float(c["Total_Revenue"].sum()), "INR", "Sum of Total_Revenue in customer profile data.")
    add("customers", "average_customer_reported_revenue", float(c["Total_Revenue"].mean()), "INR/customer", "Mean Total_Revenue per customer profile.")
    add("customers", "purchase_date_sequence_violations", int((~transformed["customers"]["purchase_date_order_valid"]).sum()), "records", "Last purchase date is earlier than first purchase date or one of the dates is unparseable.")

    # Product catalogue baselines
    add("products", "catalogue_products", len(p), "products", "Number of product catalogue rows.")
    add("products", "average_product_gross_margin", float(p["gross_margin_pct"].mean()), "%", "Unweighted mean of (MRP - COGS) / MRP across products; not sales-weighted.")
    add("products", "total_stock_units", int(p["Stock_Units"].sum()), "units", "Sum of Stock_Units across catalogue.")
    add("products", "total_average_monthly_sales", int(p["Avg_Monthly_Sales"].sum()), "units/month", "Sum of Avg_Monthly_Sales across catalogue.")
    add("products", "aggregate_inventory_months_cover", float(p["Stock_Units"].sum() / p["Avg_Monthly_Sales"].sum()), "months", "Total stock units divided by total average monthly sales.")
    add("products", "average_product_inventory_months_cover", float(p["inventory_months_cover"].mean()), "months", "Unweighted mean of product-level stock / average monthly sales.")

    # B2B order baselines
    add("orders", "b2b_order_records", len(o), "orders", "Number of B2B order rows.")
    add("orders", "unique_buyers", int(o["buyer_id"].nunique()), "buyers", "Distinct buyer_id values.")
    add("orders", "unique_sellers", int(o["seller_id"].nunique()), "sellers", "Distinct seller_id values.")
    add("orders", "total_order_value", float(o["total_value_inr"].sum()), "INR", "Sum of total_value_inr.")
    add("orders", "average_order_value", float(o["total_value_inr"].mean()), "INR/order", "Mean total_value_inr per order.")
    add("orders", "median_order_value", float(o["total_value_inr"].median()), "INR/order", "Median total_value_inr per order.")
    add("orders", "on_time_delivery_rate", pct(o["on_time_delivery"].sum(), len(o)), "%", "Orders marked on_time_delivery = 1 divided by all orders.")
    add("orders", "repeat_buyer_order_share", pct(o["repeat_buyer"].sum(), len(o)), "%", "Orders marked repeat_buyer = 1 divided by all orders.")
    add("orders", "average_delivery_days", float(o["delivery_days"].mean()), "days", "Mean delivery_days per order.")
    add("orders", "weighted_return_quantity_rate", pct(o["return_qty"].sum(), o["quantity_units"].sum()), "%", "Total returned quantity divided by total ordered quantity.")
    add("orders", "orders_with_any_return_share", pct((o["return_qty"] > 0).sum(), len(o)), "%", "Orders with return_qty > 0 divided by all orders.")
    add("orders", "return_quantity_exceeds_order_quantity", int((oc["return_qty_exceeds_order_qty"]).sum()), "orders", "Rows where return_qty is greater than quantity_units.")
    add("orders", "order_date_start", str(oc["order_date"].min().date()), "date", "Earliest parsed order date.")
    add("orders", "order_date_end", str(oc["order_date"].max().date()), "date", "Latest parsed order date.")
    add("orders", "unique_order_dates", int(oc["order_date"].nunique()), "dates", "Number of distinct calendar dates with orders.")

    # Lead-scoring readiness is deliberately not inferred from other labels.
    add("lead_scoring_readiness", "lead_level_rows_available", 0, "records", "No lead-level dataset was supplied; available data are customer profiles, product catalogue, and orders.")
    add("lead_scoring_readiness", "required_lead_predictor_fields_available", 0, "of 5 fields", "Industry, company size, enquiry type, response time, and RFQ count are not present as lead-level fields.")
    add("lead_scoring_readiness", "lead_conversion_target_available", "No", "yes/no", "No verified lead-conversion outcome label is present.")
    add("lead_scoring_readiness", "lead_model_auc", "Not calculable", "AUC", "Cannot train/test a lead conversion classifier without lead rows and conversion labels.")
    add("lead_scoring_readiness", "lead_false_positive_rate_at_score_60", "Not calculable", "%", "Cannot evaluate a lead-score threshold without a valid lead model and labelled test set.")

    return pd.DataFrame(metrics)


def build_quality_report(raw: dict[str, pd.DataFrame], transformed: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for domain, frame in raw.items():
        id_col = {"customers": "Customer_ID", "products": "Product_ID", "orders": "order_id"}[domain]
        rows.extend([
            {"dataset": domain, "check": "row_count", "issue_count": len(frame), "status": "INFO", "detail": f"{len(frame)} source rows."},
            {"dataset": domain, "check": "missing_cells", "issue_count": int(frame.isna().sum().sum()), "status": "PASS" if frame.isna().sum().sum() == 0 else "REVIEW", "detail": "Total missing cells across all columns."},
            {"dataset": domain, "check": "duplicate_rows", "issue_count": int(frame.duplicated().sum()), "status": "PASS" if frame.duplicated().sum() == 0 else "REVIEW", "detail": "Fully duplicated rows."},
            {"dataset": domain, "check": f"duplicate_{id_col}", "issue_count": int(frame[id_col].duplicated().sum()), "status": "PASS" if frame[id_col].duplicated().sum() == 0 else "REVIEW", "detail": f"Duplicate values in key candidate {id_col}."},
        ])
    c = transformed["customers"]
    o = transformed["orders"]
    rows.extend([
        {"dataset": "customers", "check": "invalid_purchase_date_sequence", "issue_count": int((~c["purchase_date_order_valid"]).sum()), "status": "REVIEW", "detail": "Last_Purchase_Date precedes First_Purchase_Date (42 records). Preserve and investigate; do not silently rewrite."},
        {"dataset": "customers", "check": "positive_churn_labels", "issue_count": int(raw["customers"]["Churned"].sum()), "status": "REVIEW", "detail": "Only six positive churn labels (3%); severe class imbalance for any churn model."},
        {"dataset": "orders", "check": "return_quantity_exceeds_order_quantity", "issue_count": int(o["return_qty_exceeds_order_qty"].sum()), "status": "REVIEW", "detail": "Two orders have return_qty greater than quantity_units."},
        {"dataset": "customer_order_join", "check": "matching_customer_buyer_ids", "issue_count": len(set(raw["customers"]["Customer_ID"]) & set(raw["orders"]["buyer_id"])), "status": "BLOCKED", "detail": "Customer_ID and buyer_id use different identifier formats and have no shared IDs; no supported join key."},
        {"dataset": "product_order_join", "check": "product_key_present_in_orders", "issue_count": int("Product_ID" in raw["orders"].columns or "product_id" in raw["orders"].columns), "status": "BLOCKED", "detail": "No product ID/key is present in the B2B orders data; catalogue cannot be linked to orders at product level."},
        {"dataset": "orders", "check": "date_coverage", "issue_count": 0, "status": "INFO", "detail": f"Order history spans {o['order_date'].min().date()} to {o['order_date'].max().date()} (nearly two calendar years, not a 12-month lead history)."},
    ])
    return pd.DataFrame(rows)


def build_aggregations(transformed: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    o = transformed["orders"].copy()
    monthly = o.groupby("order_month", dropna=False).agg(
        order_count=("order_id", "count"),
        total_order_value_inr=("total_value_inr", "sum"),
        average_order_value_inr=("total_value_inr", "mean"),
        on_time_delivery_rate_pct=("on_time_delivery", lambda x: x.mean() * 100),
        repeat_buyer_order_share_pct=("repeat_buyer", lambda x: x.mean() * 100),
        quantity_units=("quantity_units", "sum"),
        return_qty=("return_qty", "sum"),
        average_delivery_days=("delivery_days", "mean"),
    ).reset_index()
    by_category = o.groupby("category", dropna=False).agg(
        order_count=("order_id", "count"),
        total_order_value_inr=("total_value_inr", "sum"),
        average_order_value_inr=("total_value_inr", "mean"),
        on_time_delivery_rate_pct=("on_time_delivery", lambda x: x.mean() * 100),
        repeat_buyer_order_share_pct=("repeat_buyer", lambda x: x.mean() * 100),
    ).reset_index().sort_values("total_order_value_inr", ascending=False)
    return monthly, by_category


def run_pipeline() -> dict[str, Any]:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    raw = load_sources()
    transformed = transform_sources(raw)

    for key, frame in transformed.items():
        frame.to_csv(PROCESSED / f"{key}_processed.csv", index=False)

    metrics = build_metrics(raw, transformed)
    quality = build_quality_report(raw, transformed)
    monthly, by_category = build_aggregations(transformed)
    metrics.to_csv(OUTPUTS / "baseline_metrics.csv", index=False)
    quality.to_csv(OUTPUTS / "data_quality_report.csv", index=False)
    monthly.to_csv(OUTPUTS / "monthly_order_metrics.csv", index=False)
    by_category.to_csv(OUTPUTS / "category_order_metrics.csv", index=False)

    # Load transformed datasets to SQLite and apply reusable SQL views.
    db_path = OUTPUTS / "analytics.db"
    with sqlite3.connect(db_path) as con:
        for key, frame in transformed.items():
            frame.to_sql(key, con, if_exists="replace", index=False)
        if SQL_FILE.exists():
            con.executescript(SQL_FILE.read_text(encoding="utf-8"))

    manifest = {
        "pipeline_version": "1.0.0",
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "inputs": {filename: {"sha256": sha256(RAW / filename), "rows": len(raw[key]), "columns": len(raw[key].columns)} for key, filename in FILES.items()},
        "outputs": [
            "data/processed/customers_processed.csv",
            "data/processed/products_processed.csv",
            "data/processed/orders_processed.csv",
            "outputs/baseline_metrics.csv",
            "outputs/data_quality_report.csv",
            "outputs/monthly_order_metrics.csv",
            "outputs/category_order_metrics.csv",
            "outputs/analytics.db",
        ],
        "note": "No lead scoring model is trained: lead-level predictor fields and conversion labels are absent.",
    }
    (OUTPUTS / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"metrics": metrics, "quality": quality, "monthly": monthly, "category": by_category, "manifest": manifest}


if __name__ == "__main__":
    result = run_pipeline()
    print("Pipeline completed successfully.")
    print(f"Baseline metrics: {len(result['metrics'])} rows")
    print(f"Data quality checks: {len(result['quality'])} rows")
    print(f"Monthly summaries: {len(result['monthly'])} rows")
    print("Outputs written to outputs/ and data/processed/")
