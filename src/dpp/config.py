"""Settings shared by every pipeline step.

The database is chosen with the DPP_DB_URL environment variable, so the same
code loads into SQLite (default, zero setup) or SQL Server (what the dashboard
reads from). Example SQL Server URL for a local SQL Server Express install on
Windows using your Windows login:

    mssql+pyodbc://@localhost\\SQLEXPRESS/delivery?driver=ODBC+Driver+18+for+SQL+Server&trusted_connection=yes&TrustServerCertificate=yes
"""
import os
from pathlib import Path

DEFAULT_DB_URL = "sqlite:///delivery.db"
DEFAULT_DATA_DIR = Path("data/raw")
REPORTS_DIR = Path("reports")

# Data-quality thresholds (see quality.py)
MAX_REASONABLE_TRANSIT_DAYS = 120   # longer than this is almost certainly a bad timestamp

# Brazil's bounding box, used to drop mis-geocoded zip prefixes
BRAZIL_LAT = (-34.0, 6.0)
BRAZIL_LNG = (-74.0, -34.0)


def db_url() -> str:
    return os.environ.get("DPP_DB_URL", DEFAULT_DB_URL)
