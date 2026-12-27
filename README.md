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
- **Only outcomes known at the time:** an order goes into training once its promised date has passed. By then it has either arrived or it's late.
- **Rolling backtest:** three 3-month test windows, each trained on what was known when it starts.

| Test window | Late rate | Model | AUC-PR (lift over random) | AUC-ROC | Riskiest 10% catches |
|---|---:|---|---:|---:|---:|
| Nov 2017 – Feb 2018 | 9.1% | logistic regression | 0.10 (1.1×) | 0.52 | 13% of late orders |
| | | gradient boosting | 0.13 (1.4×) | 0.59 | 16% |
| Feb – May 2018 | 12.0% | logistic regression | 0.22 (1.8×) | 0.69 | 22% |
| | | gradient boosting | 0.28 (2.3×) | 0.71 | 29% |
| May – Aug 2018 | 3.9% | logistic regression | 0.08 (2.0×) | 0.72 | 20% |
| | | gradient boosting | 0.05 (1.4×) | 0.59 | 15% |

*Full results are in `reports/model_metrics_corrected.json`.*

**What this says:** what's known at checkout gives a modest signal, 1.1 to 2.3 times better than random depending on the quarter and the model. In the first window, which includes Black Friday, logistic regression can't be told apart from random (95% interval 0.97× to 1.30×). Neither model is reliably the better one: gradient boosting wins the first two windows and loses the last. In the last window the most useful feature was how long the promise was, then recent order volume. The model can rank orders for a closer look. It can't say why they'd be late, or what would prevent it.

### Correction (December 2026)

The first version trained on every order placed before a test window. For 1,997, 3,381 and 2,647 of them, nobody could have known yet whether they'd be late, so the scores were too good. The original run is still in `reports/model_metrics.json`.

| Lift over random | Nov – Feb | Feb – May | May – Aug |
|---|---:|---:|---:|
| Logistic regression, original | 1.21× | 2.06× | 2.19× |
| Logistic regression, corrected | 1.12× | 1.80× | 2.02× |
| Gradient boosting, original | 1.71× | 2.11× | 1.54× |
| Gradient boosting, corrected | 1.38× | 2.32× | 1.36× |

The test windows and their orders are the same in both, and so are the data files. The original code, run again on them, gives the original results exactly.

- **Why the scores moved.** The leaked orders were placed in the last few weeks before each window and were two to three times as likely to be late as the rest. Their outcomes only became known during the window, so training on them gave the model a look at how it would begin. Having fewer training orders isn't the reason. Trimming the original set to the corrected size at random left logistic regression at 1.19×, 2.06× and 2.19×.
- **Why gradient boosting went up in one window.** It moves by about 0.1 to 0.3 with the random seed alone. Over ten seeds that window averages 2.23× before and 2.29× after, which is no real change. The other two fall, from 1.69× to 1.48× and from 1.56× to 1.33×.
- **Why not train on delivered orders.** On-time orders are delivered sooner than late ones. Of the orders placed in the last 45 days before a window, 5% to 7% turned out late, but only 1.4% to 1.9% of the ones already delivered. Gradient boosting trained that way scores about the same as random in the first two windows (1.07× and 0.94×).
- **Why not leave a 45-day gap.** It throws away 3,381 to 4,845 outcomes that were already known, and it still lets in three that weren't, because some promises are longer than 45 days.

`scripts/compare_training_rules.py` runs all of these comparisons and writes `reports/training_rules.json`.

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

# Compare the ways of choosing training orders (about 3 minutes):
python scripts\compare_training_rules.py

# Load into SQL Server instead:
sqlcmd -S localhost\SQLEXPRESS -E -Q "CREATE DATABASE delivery"
$env:DPP_DB_URL = "mssql+pyodbc://@localhost\SQLEXPRESS/delivery?driver=ODBC+Driver+18+for+SQL+Server&trusted_connection=yes&TrustServerCertificate=yes"
python -m dpp all

pytest
```

`requirements.txt` has minimum versions. The corrected results were made with the exact versions in `requirements-lock.txt` on Python 3.13, from the Kaggle files. With those, the original code also gives `reports/model_metrics.json` and `reports/findings.json` value for value. [Olist's own repository](https://github.com/olist/work-at-olist-data) has a slightly different copy of the data, and on that one the lifts move by up to 0.04.

Then build the dashboard by following [`powerbi/README.md`](powerbi/README.md).

## Limitations

- **Only the SQLite build is tested.** The results here and the automatic tests use it. The SQL Server option runs the same code and views, but nothing in this repo checks it.
- **One retailer's marketplace, not a carrier's network.** There are no scan events between handoff and delivery, so "last mile" here means the whole carrier leg.
- **Distances are straight lines** between zip-prefix centroids, not road distance.
- **Orders with several sellers** are attributed to the seller of the first item.
- **Only delivered orders are counted.** Another 1,725 orders were past their promised date and still marked shipped or in progress when the data ends. Counting them as missed would make the on-time rate 91.6% instead of 93.3%. The three test windows leave out 338, 392 and 195 of them.
- **Recent order volume is counted from delivered orders too,** because the fact table has no others. That's 97% of all orders. In a one-time check, counting every order placed moved the lifts by 0.05 at most.
- **The data thins out before it ends.** The last delivery is a straggler on October 2, 2018, but all except 59 arrived by August 31. The 45-day margin is measured from the straggler, so the last week or so of the third window may be missing slow orders.

## Data

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), CC BY-NC-SA 4.0.
