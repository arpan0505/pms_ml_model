"""
PMS — PostgreSQL Database Helper
Provides connection pooling and query functions for the PMS application.

Update the DB_CONFIG dict below with your real credentials.
"""

import logging
import psycopg2
import psycopg2.extras
import pandas as pd

log = logging.getLogger("pms")

# ══════════════════════════════════════════════════════════════════════════════
# ▸ DATABASE CONNECTION CONFIG — UPDATE THESE WITH YOUR REAL CREDENTIALS
# ══════════════════════════════════════════════════════════════════════════════
DB_CONFIG = {
    "host":     "localhost",       # ← your DB host
    "port":     5432,              # ← your DB port
    "dbname":   "pms_for_assam",   # ← your database name
    "user":     "postgres",  # ← your DB username
    "password": "123456",  # ← your DB password
}
# ══════════════════════════════════════════════════════════════════════════════


def get_connection():
    """Create and return a new PostgreSQL connection."""
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        return conn
    except psycopg2.Error as e:
        log.error("Database connection failed: %s", e)
        raise


def search_roads(query: str, limit: int = 20) -> list[dict]:
    """
    Universal search — searches roads by district name, road code,
    road name, road number, etc. using jrdcn_with_road table.
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        # We INNER JOIN with the view to ensure we only suggest roads 
        # that actually have survey data.
        sql = """
            SELECT DISTINCT
                r.road_code,
                r.road_name,
                r.road_number,
                r.lkp_road_category,
                r.jrdcn_name,
                r.district
            FROM jrdcn_with_road r
            INNER JOIN (
                SELECT DISTINCT road_code 
                FROM pavement_conditon_with_avg_iri
            ) v ON r.road_code = v.road_code
            WHERE
                CAST(r.road_code AS TEXT) ILIKE %s
                OR r.road_name         ILIKE %s
                OR r.road_number       ILIKE %s
                OR r.jrdcn_name        ILIKE %s
                OR r.district          ILIKE %s
                OR r.lkp_road_category ILIKE %s
            ORDER BY r.road_name, r.road_code
            LIMIT %s
        """

        search_param = f"%{query}%"
        cur.execute(sql, (
            search_param, search_param, search_param,
            search_param, search_param, search_param,
            limit,
        ))

        rows = cur.fetchall()
        cur.close()
        return [dict(row) for row in rows]

    except psycopg2.Error as e:
        log.error("search_roads query failed: %s", e)
        return []
    finally:
        if conn:
            conn.close()


def fetch_road_data(road_code: str) -> pd.DataFrame:
    """
    Fetch all section-level data for a given road_code from the 
    integrated database view.
    """
    conn = None
    try:
        conn = get_connection()

        sql = """
            SELECT *
            FROM pavement_conditon_with_avg_iri
            WHERE road_code = %s
            ORDER BY rsci_from_chainage
        """

        df = pd.read_sql_query(sql, conn, params=(road_code,))
        log.info("  Fetched %d rows from DB view for road_code=%s", len(df), road_code)
        return df

    except psycopg2.Error as e:
        log.error("fetch_road_data query failed: %s", e)
        raise
    finally:
        if conn:
            conn.close()


def test_connection() -> bool:
    """Quick connectivity check — used at startup."""
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("SELECT 1")
        cur.close()
        conn.close()
        log.info("Database connection test: OK")
        return True
    except Exception as e:
        log.error("Database connection test FAILED: %s", e)
        return False
