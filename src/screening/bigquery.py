"""Fetch candidate texts from BigQuery."""
from __future__ import annotations

from google.cloud import bigquery

from src.core.logger import get_logger

logger = get_logger(__name__)

QUERY = """\
SELECT text, agg_topic, agg_subtopic
FROM `supportiv-prod.analytics.topics`
WHERE
  roomid IN (
    SELECT DISTINCT rooms.roomid
    FROM `supportiv-prod.queries.users_past_users` users
    JOIN `supportiv-prod.queries.rooms_users` rooms
    USING (userId)
  )
  AND agg_topic IN (
    "Anxiety", "Depression", "Financial/SDOH",
    "Loneliness & Social Connection", "Stress & Overwhelm",
    "Suicide/Self-Harm"
  )
  AND LENGTH(text) > 100
ORDER BY FARM_FINGERPRINT(text)
"""


def fetch_texts(offset: int = 0, limit: int = 5000) -> list[dict]:
    """Fetch texts from BigQuery with deterministic ordering.

    Returns list of dicts with keys: text, agg_topic, agg_subtopic.
    """
    client = bigquery.Client()
    paginated = f"{QUERY}\nLIMIT {limit} OFFSET {offset}"
    logger.info(f"Fetching up to {limit} rows from BigQuery (offset={offset})")
    rows = list(client.query(paginated).result())
    logger.info(f"Fetched {len(rows)} rows")
    return [dict(row) for row in rows]
