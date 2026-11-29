-- Reporting views read by the Power BI dashboard.
-- Written in plain ANSI SQL so they run unchanged on SQL Server and SQLite.
-- All date math is done in Python during the load, so these views only aggregate.

-- On-time performance by purchase month
CREATE VIEW vw_monthly_performance AS
SELECT
    d.year,
    d.month,
    COUNT(*)                                          AS shipments,
    AVG(CASE WHEN f.is_late = 1 THEN 0.0 ELSE 1.0 END) AS on_time_rate,
    AVG(f.promised_days)                              AS avg_promised_days,
    AVG(f.transit_days)                               AS avg_transit_days,
    SUM(f.freight_total)                              AS freight_total
FROM fact_shipment f
JOIN dim_date d ON d.date_key = f.purchase_date_key
GROUP BY d.year, d.month;

-- Performance by origin -> destination state
CREATE VIEW vw_route_performance AS
SELECT
    r.route_id,
    r.origin_state,
    r.dest_state,
    r.is_intrastate,
    COUNT(*)                                          AS shipments,
    AVG(CASE WHEN f.is_late = 1 THEN 0.0 ELSE 1.0 END) AS on_time_rate,
    AVG(f.distance_km)                                AS avg_distance_km,
    AVG(f.transit_days)                               AS avg_transit_days,
    AVG(f.promised_days)                              AS avg_promised_days,
    SUM(f.freight_total) / NULLIF(SUM(f.weight_kg), 0) AS freight_per_kg
FROM fact_shipment f
JOIN dim_route r ON r.route_id = f.route_id
GROUP BY r.route_id, r.origin_state, r.dest_state, r.is_intrastate;

-- Seller handling performance (time from approval to carrier handoff)
CREATE VIEW vw_seller_performance AS
SELECT
    s.seller_id,
    s.state,
    COUNT(*)                                          AS shipments,
    AVG(CASE WHEN f.is_late = 1 THEN 1.0 ELSE 0.0 END) AS late_rate,
    AVG(f.handling_days)                              AS avg_handling_days,
    AVG(f.last_mile_days)                             AS avg_last_mile_days
FROM fact_shipment f
JOIN dim_seller s ON s.seller_id = f.seller_id
GROUP BY s.seller_id, s.state;

-- Where the time goes: handling vs last mile, for late vs on-time shipments
CREATE VIEW vw_late_breakdown AS
SELECT
    CASE WHEN f.is_late = 1 THEN 'Late' ELSE 'On time' END AS outcome,
    COUNT(*)              AS shipments,
    AVG(f.handling_days)  AS avg_handling_days,
    AVG(f.last_mile_days) AS avg_last_mile_days,
    AVG(f.promised_days)  AS avg_promised_days
FROM fact_shipment f
GROUP BY CASE WHEN f.is_late = 1 THEN 'Late' ELSE 'On time' END;

-- Customer impact: review score by how late (or early) the order arrived
CREATE VIEW vw_review_by_lateness AS
SELECT
    CASE
        WHEN f.days_late <= -7 THEN '1: 7+ days early'
        WHEN f.days_late <= 0  THEN '2: 0-6 days early'
        WHEN f.days_late <= 3  THEN '3: 1-3 days late'
        WHEN f.days_late <= 7  THEN '4: 4-7 days late'
        ELSE                        '5: 8+ days late'
    END                   AS lateness_bucket,
    COUNT(*)              AS shipments,
    AVG(f.review_score)   AS avg_review_score
FROM fact_shipment f
WHERE f.review_score IS NOT NULL
GROUP BY
    CASE
        WHEN f.days_late <= -7 THEN '1: 7+ days early'
        WHEN f.days_late <= 0  THEN '2: 0-6 days early'
        WHEN f.days_late <= 3  THEN '3: 1-3 days late'
        WHEN f.days_late <= 7  THEN '4: 4-7 days late'
        ELSE                        '5: 8+ days late'
    END;

-- Data-quality summary for the latest run
CREATE VIEW vw_dq_summary AS
SELECT rule_name, dq_action, COUNT(*) AS orders
FROM dq_issues
GROUP BY rule_name, dq_action;
