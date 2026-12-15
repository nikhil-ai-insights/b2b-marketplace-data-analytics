-- Reusable views over Week 6 analytical tables in week6_deep_dive.db.
DROP VIEW IF EXISTS v_week6_buyer_segment_value;
CREATE VIEW v_week6_buyer_segment_value AS
SELECT segment,
       COUNT(DISTINCT buyer_id) AS buyers,
       ROUND(SUM(monetary_value_inr), 2) AS total_revenue_inr,
       ROUND(AVG(recency_days), 2) AS avg_recency_days,
       ROUND(AVG(frequency_orders), 2) AS avg_orders_per_buyer
FROM buyer_rfm_segments
GROUP BY segment;

DROP VIEW IF EXISTS v_week6_category_delivery;
CREATE VIEW v_week6_category_delivery AS
SELECT category,
       COUNT(*) AS orders,
       ROUND(SUM(total_value_inr), 2) AS gmv_inr,
       ROUND(100.0 * AVG(on_time_delivery), 2) AS on_time_pct,
       ROUND(AVG(delivery_days), 2) AS avg_delivery_days
FROM b2b_orders
GROUP BY category;

DROP VIEW IF EXISTS v_week6_payment_delivery;
CREATE VIEW v_week6_payment_delivery AS
SELECT payment_terms,
       COUNT(*) AS orders,
       ROUND(100.0 * AVG(on_time_delivery), 2) AS on_time_pct,
       ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
       ROUND(SUM(total_value_inr), 2) AS gmv_inr
FROM b2b_orders
GROUP BY payment_terms;

DROP VIEW IF EXISTS v_week6_monthly_performance;
CREATE VIEW v_week6_monthly_performance AS
SELECT strftime('%Y-%m', order_date) AS order_month,
       COUNT(*) AS orders,
       COUNT(DISTINCT buyer_id) AS unique_buyers,
       ROUND(SUM(total_value_inr), 2) AS gmv_inr,
       ROUND(100.0 * AVG(on_time_delivery), 2) AS on_time_pct
FROM b2b_orders
GROUP BY strftime('%Y-%m', order_date)
ORDER BY order_month;
