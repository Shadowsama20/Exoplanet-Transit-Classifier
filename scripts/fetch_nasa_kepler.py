"""Download the Kepler Objects of Interest (KOI) table from the NASA Exoplanet Archive.

Queries the archive's TAP service for the cumulative KOI table, keeps only
CONFIRMED and FALSE POSITIVE dispositions, maps them to a binary label
(1 = CONFIRMED, 0 = FALSE POSITIVE) and writes data/kepler_data.csv.

Usage (from the project root):
    python -m scripts.fetch_nasa_kepler
"""

import logging
from datetime import datetime, timezone
from io import StringIO

import pandas as pd
import requests

from src.cli import run
from src.config import DATA_PATH as OUTPUT_PATH
from src.config import FEATURE_COLUMNS, GROUP_COLUMN
from src.reporting import sha256, write_json

logger = logging.getLogger(__name__)
DISPOSITION_COLUMN = "koi_disposition"
LABEL_MAP = {"CONFIRMED": 1, "FALSE POSITIVE": 0}

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
TIMEOUT_SECONDS = 120


def build_query() -> str:
    columns = ", ".join(FEATURE_COLUMNS + [GROUP_COLUMN, DISPOSITION_COLUMN])
    return f"select {columns} from cumulative"


def download_koi_table() -> pd.DataFrame:
    """Return the KOI cumulative table as a DataFrame, restricted to the needed columns."""
    response = requests.get(
        TAP_URL,
        params={"query": build_query(), "format": "csv"},
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return pd.read_csv(StringIO(response.text))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only CONFIRMED / FALSE POSITIVE rows, add a numeric label, drop the text column."""
    if GROUP_COLUMN not in df.columns:
        raise ValueError("NASA response is missing kepid star identifiers.")
    df = df[df[DISPOSITION_COLUMN].isin(LABEL_MAP)].copy()
    ids = pd.to_numeric(df[GROUP_COLUMN], errors="coerce")
    if ids.isna().any() or (ids <= 0).any() or (ids % 1 != 0).any():
        raise ValueError("Each labelled candidate must have a valid kepid star identifier.")
    df[GROUP_COLUMN] = ids.astype("int64")
    df["label"] = df[DISPOSITION_COLUMN].map(LABEL_MAP).astype(int)
    return df.drop(columns=[DISPOSITION_COLUMN]).reset_index(drop=True)


def main() -> None:
    raw = download_koi_table()
    logger.info("Downloaded %s KOI rows", len(raw))

    cleaned = clean(raw)
    logger.info("%s", cleaned["label"].value_counts().to_string())

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUTPUT_PATH, index=False)
    write_json(
        OUTPUT_PATH.with_suffix(".source.json"),
        {
            "url": TAP_URL,
            "query": build_query(),
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": sha256(OUTPUT_PATH),
            "raw_rows": len(raw),
            "labelled_rows": len(cleaned),
        },
    )
    logger.info("Wrote %s rows to %s", len(cleaned), OUTPUT_PATH)


if __name__ == "__main__":
    run(main)
