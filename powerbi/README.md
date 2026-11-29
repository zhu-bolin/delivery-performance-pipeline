# Power BI dashboard

The dashboard reads straight from the SQL Server database that `python -m dpp run` loads.
Build it in Power BI Desktop (Windows, free from the Microsoft Store).

## 1. Connect

1. **Home → Get data → SQL Server**
2. Server: `localhost` (or `localhost\SQLEXPRESS` for SQL Server Express). Database: `delivery`.
3. Choose **Import**, then select:
   - Tables: `fact_shipment`, `dim_date`, `dim_route`, `dim_seller`, `dq_issues`, `etl_runs`
   - Views: `vw_review_by_lateness`, `vw_late_breakdown`

## 2. Model

In **Model view**, create these relationships (all many-to-one, single direction):

| From (many)                          | To (one)              |
|--------------------------------------|-----------------------|
| `fact_shipment[purchase_date_key]`   | `dim_date[date_key]`  |
| `fact_shipment[route_id]`            | `dim_route[route_id]` |
| `fact_shipment[seller_id]`           | `dim_seller[seller_id]` |

Then select `dim_date` → **Table tools → Mark as date table** → column `date`.

## 3. Measures

Create a blank table named `_Measures` (Home → Enter data → OK) and add these with **New measure**:

```DAX
Shipments = COUNTROWS ( fact_shipment )

Late Shipments = CALCULATE ( [Shipments], fact_shipment[is_late] = TRUE () )

On-Time % = DIVIDE ( [Shipments] - [Late Shipments], [Shipments] )

Avg Promised Days = AVERAGE ( fact_shipment[promised_days] )

Avg Transit Days = AVERAGE ( fact_shipment[transit_days] )

Promise Buffer Days = [Avg Promised Days] - [Avg Transit Days]

Avg Handling Days = AVERAGE ( fact_shipment[handling_days] )

Avg Last-Mile Days = AVERAGE ( fact_shipment[last_mile_days] )

Freight per kg = DIVIDE ( SUM ( fact_shipment[freight_total] ), SUM ( fact_shipment[weight_kg] ) )

Avg Review = AVERAGE ( fact_shipment[review_score] )
```

Format `On-Time %` as a percentage with 1 decimal.

## 4. Pages

**Page 1 — Overview**
- Cards: `Shipments`, `On-Time %`, `Avg Transit Days`, `Promise Buffer Days`, `Avg Review`
- Line chart: X = `dim_date[date]` (month level), Y = `On-Time %`
- Column chart from `vw_review_by_lateness`: X = `lateness_bucket`, Y = `avg_review_score`
- Slicer: `dim_date[year]`

**Page 2 — Routes**
- Matrix: rows = `dim_route[origin_state]`, columns = `dim_route[dest_state]`, values = `On-Time %`.
  Turn on **conditional formatting → background color** to make it a heat map.
- Bar chart: Y = `dim_route[route_id]`, X = `On-Time %`, sorted ascending.
  Add a visual-level filter `Shipments >= 300` so tiny routes don't dominate.
- Slicer: `dim_route[is_intrastate]`

**Page 3 — Where the time goes**
- Clustered bar from `vw_late_breakdown`: Y = `outcome`, values = `avg_handling_days` and `avg_last_mile_days`
- Table of sellers: `dim_seller[seller_id]`, `dim_seller[state]`, `Shipments`, `On-Time %`, `Avg Handling Days`,
  filtered to `Shipments >= 50`, sorted by `On-Time %` ascending

**Page 4 — Data quality**
- Table from `dq_issues`: `rule_name`, `dq_action`, count of `order_id`
- Table from `etl_runs`: `started_at`, `rows_loaded`, `rows_rejected`, `rows_fixed`, `status`

## 5. Publish to the repo

Save the file as `powerbi/delivery_performance.pbix`, export screenshots of each page to
`powerbi/screenshots/`, and link them from the main README.
