-- Reusable SQLite views created after the Python pipeline loads the tables.
DROP VIEW IF EXISTS v_order_baseline;
CREATE VIEW v_order_baseline AS
SELECT
    COUNT(*) AS order_count,
    COUNT(DISTINCT buyer_id) AS unique_buyers,
    COUNT(DISTINCT seller_id) AS unique_sellers,
    SUM(total_value_inr) AS total_order_value_inr,
    AVG(total_value_inr) AS average_order_value_inr,
    AVG(on_time_delivery * 1.0) * 100 AS on_time_delivery_rate_pct,
    AVG(repeat_buyer * 1.0) * 100 AS repeat_buyer_order_share_pct,
    AVG(delivery_days) AS average_delivery_days,
    SUM(return_qty) * 100.0 / NULLIF(SUM(quantity_units), 0) AS weighted_return_quantity_rate_pct
FROM orders;

DROP VIEW IF EXISTS v_customer_baseline;
CREATE VIEW v_customer_baseline AS
SELECT
    COUNT(*) AS customer_profiles,
    SUM(Churned) AS churned_customers,
    AVG(Churned * 1.0) * 100 AS customer_churn_rate_pct,
    SUM(Total_Orders) AS total_customer_reported_orders,
    SUM(Total_Revenue) AS customer_reported_revenue_inr
FROM customers;

DROP VIEW IF EXISTS v_product_baseline;
CREATE VIEW v_product_baseline AS
SELECT
    COUNT(*) AS catalogue_products,
    AVG((MRP - COGS) * 100.0 / NULLIF(MRP, 0)) AS average_product_gross_margin_pct,
    SUM(Stock_Units) AS total_stock_units,
    SUM(Avg_Monthly_Sales) AS total_average_monthly_sales,
    SUM(Stock_Units) * 1.0 / NULLIF(SUM(Avg_Monthly_Sales), 0) AS aggregate_inventory_months_cover
FROM products;

DROP VIEW IF EXISTS v_monthly_order_metrics;
CREATE VIEW v_monthly_order_metrics AS
SELECT
    strftime('%Y-%m', order_date) AS order_month,
    COUNT(*) AS order_count,
    SUM(total_value_inr) AS total_order_value_inr,
    AVG(total_value_inr) AS average_order_value_inr,
    AVG(on_time_delivery * 1.0) * 100 AS on_time_delivery_rate_pct,
    AVG(repeat_buyer * 1.0) * 100 AS repeat_buyer_order_share_pct
FROM orders
GROUP BY strftime('%Y-%m', order_date)
ORDER BY order_month;
