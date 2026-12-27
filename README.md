# Last-Mile Delivery Performance Pipeline

How often does a shipment arrive by the date the customer was promised, and when it doesn't, where does the time go?

This project takes 99,441 real e-commerce orders (the public Olist dataset from Brazil, 2016–2018) through a tested Python ETL into a star schema, on SQL Server or SQLite. It logs every data-quality fix, builds reporting views and charts, and backtests a model that flags at-risk orders at the moment they are placed. [`powerbi/`](powerbi/README.md) has the measures and build steps for a Power BI dashboard. The dashboard file itself isn't in the repo.

The KPI definitions in this pipeline are catalogued and reconciled against other reports in a follow-up project, [kpi-catalog](https://github.com/zhu-bolin/kpi-catalog).

## Key findings

From 96,427 delivered shipments across 2,959 sellers and 408 state-to-state routes:

- **93.3% arrived on time, but the promises were long.** Customers were promised about 24 days on average, and the actual average was 12.5 days. Even with an 11-day buffer, 6,491 shipments still missed.
- **Most of the extra time comes after the hand-off to the carrier.** Late shipments took 27.1 days from hand-off to delivery, compared with 8.0 for on-time ones. That's about 19 of the 22 extra days. Sellers were slower too, at 5.6 vs 2.7 days. There are no scans between hand-off and delivery, so the data can't show where in that leg the time went, or why.
- **The busiest interstate lane is one of the worst.** São Paulo → Rio de Janeiro carried 8,154 shipments at 86% on-time, the third lowest of the 38 routes with at least 300 shipments. São Paulo → São Paulo carried 30,731 at 95%. Overall, interstate shipments run 92% on-time vs 96% within a state.
- **Late orders get much lower reviews.** The average review is 4.3/5 when an order arrives 7+ days early, 3.3 when it's 1–3 days late, and 1.7 when it's 8+ days late.
- **In the bad months, most routes got worse together.** On-time rate fell to 88% in Nov 2017 (the month of Black Friday), 86% in Feb 2018 and 81% in Mar 2018. Every other month from Jan 2017 to Aug 2018 was between 93% and 99%. In those three months, 78% to 90% of the routes with at least 30 shipments did worse than their own average in the other months. The data doesn't say what caused it.

![On-time rate by month](reports/monthly_on_time.png)
![Least reliable routes](reports/worst_routes.png)
![Review score by lateness](reports/reviews_by_lateness.png)

## Architecture

```mermaid
flowchart LR
    A[Olist CSVs] --> B[extract.py]
    B --> C[transform.py<br/>shipment timeline,<br/>distance, route]
    C --> D[quality.py<br/>10 rules:<br/>reject or null]
    D --> E[(SQL Server<br/>star schema)]
    D --> F[(dq_issues<br/>audit log)]
    E --> G[sql/views.sql]
    G --> H[Power BI dashboard]
    G --> I[report.py charts]
    E --> J[model.py<br/>late-delivery<br/>backtest]
```

**Schema** (one row per delivered order in the fact table):

| Table | Grain | Notes |
|---|---|---|
| `fact_shipment` | delivered order | timeline stages, freight, weight, distance, `days_late`, `is_late`, review |
| `dim_date` | calendar day | keyed by `yyyymmdd` |
| `dim_route` | origin state → destination state | `is_intrastate` flag |
| `dim_seller` | seller | city, state |
| `dq_issues` | order × rule broken | what was rejected or nulled, and why |
| `etl_runs` | pipeline run | row counts and status for every run; never dropped |

## Data quality

Raw timestamps are messy, so ten rules run before anything is loaded. Each rule either **rejects** the row (it can't be trusted for on-time measurement) or **nulls one field** (only one stage of the timeline is wrong). Every action is logged in `dq_issues`.

| Rule | Orders | Action |
|---|---:|---|
| carrier handoff logged before approval | 1,350 | null `handling_days` |
| seller or customer zip not geocodable | 479 | null `distance_km` |
| transit > 120 days | 43 | reject |
| delivered before carrier handoff | 23 | null `last_mile_days` |
| approval or carrier date missing | 16 | null affected stage |
| delivered date missing | 8 | reject |

Only 51 of 96,478 delivered orders are dropped. A blunter "drop anything weird" approach would have thrown away 1,911, mostly for a handling-time glitch that doesn't affect whether the order arrived on time.

## Late-delivery model

**Question:** at checkout, can we tell which orders will miss their promised date, so ops can watch them?

**Built to avoid leakage:**
- **Features known at purchase time only:** distance, weight, freight, items, promised days, states, and month/weekday.
- **Track records count only shipments already delivered before the order was placed:** seller and route late rates (smoothed), network late rate over the last 14 days, and order volume over the last 7 days. Tests in `tests/` check this.
- **Censoring handled:** the data is a snapshot, and late orders from its final weeks were still in transit, which makes recent months look too good. Orders placed within 45 days of the snapshot are excluded.
- **Rolling backtest:** three 3-month test windows, each trained on orders placed before it starts.

**Known issue: some outcomes leak into training.** 3.6% to 6.5% of the training orders hadn't been delivered yet when their test window starts, so for most of them nobody could know whether they'd be late. The model trains on the outcome anyway, which makes the scores below too good. The fix is to leave out the 45 days before each test window, as is already done at the end of the data, and any older order still undelivered. In a trial run with that change, logistic regression's lift fell from 1.2×, 2.1× and 2.2× to 1.1×, 1.7× and 2.0×. The code and the table still show the original run.

| Test window | Late rate | AUC-PR (lift over random) | AUC-ROC | Riskiest 10% catches |
|---|---:|---:|---:|---:|
| Nov 2017 – Feb 2018 | 9.1% | 0.11 (1.2×) | 0.55 | 14% of late orders |
| Feb – May 2018 | 12.0% | 0.25 (2.1×) | 0.72 | 25% |
| May – Aug 2018 | 3.9% | 0.09 (2.2×) | 0.73 | 22% |

*Logistic regression shown. Gradient boosting was about the same on average (1.8× lift) but better in the first window (1.7×) and worse in the last (1.5×). Full results are in `reports/model_metrics.json`.*

**What this says:** what's known at checkout gives a modest signal, about 2× better than random in the last two windows. In the first one, which includes Black Friday, logistic regression did little better than random. In the last window the strongest feature was the size of the promise window, followed by recent order volume and the recent late rate across the network. The model can rank orders for a closer look. It can't say why they'd be late, or what would prevent it.

## Run it

**Prerequisites:** Python 3.11+. For SQL Server: SQL Server 2022 Developer or Express (free) plus [ODBC Driver 18](https://learn.microsoft.com/sql/connect/odbc/download-odbc-driver-for-sql-server).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# put the Olist CSVs in data\raw\  (see data/README.md)

# Quick start with SQLite, no database setup needed:
$env:PYTHONPATH = "src"
python -m dpp all

# Load into SQL Server instead:
sqlcmd -S localhost\SQLEXPRESS -E -Q "CREATE DATABASE delivery"
$env:DPP_DB_URL = "mssql+pyodbc://@localhost\SQLEXPRESS/delivery?driver=ODBC+Driver+18+for+SQL+Server&trusted_connection=yes&TrustServerCertificate=yes"
python -m dpp all

pytest
```

Then build the dashboard by following [`powerbi/README.md`](powerbi/README.md).

## Limitations

- **One retailer's marketplace, not a carrier's network.** There are no scan events between handoff and delivery, so "last mile" here means the whole carrier leg.
- **Distances are straight lines** between zip-prefix centroids, not road distance.
- **Orders with several sellers** are attributed to the seller of the first item.

## Data

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), CC BY-NC-SA 4.0.
