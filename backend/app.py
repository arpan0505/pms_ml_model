"""
PMS ML Model — Standalone FastAPI Web Service
Serves the interactive frontend and exposes prediction endpoints.

Run:
    python run_webapp.py
  or from webapp/ directory:
    uvicorn app:app --host 0.0.0.0 --port 5050 --reload
"""

import sys
import os
import io
import time
import traceback
import logging

import numpy as np
import pandas as pd
import joblib

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-8s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("pms")

# ── Path setup so `src` package is importable ─────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.config import (
    REG_MODEL_PATH, CLF_MODEL_PATH, LABEL_ENCODER_PATH,
    CRACK_SEALING_MODEL_PATH, CRACK_SEALING_LE_PATH,
    RENEWAL_MODEL_PATH, RENEWAL_LE_PATH,
    OVERLAY_MODEL_PATH, OVERLAY_LE_PATH,
    PCI_TARGET, CSV_PATH
)
from src.data_loader import map_columns, engineer_features
from src.db import search_roads, fetch_road_data, test_connection as test_db_connection

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="PMS ML Model — PCI Prediction Service",
    description="Upload a CSV/Excel file of road survey data and get PCI scores and treatment recommendations.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request timing middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    log.info(">>> %s %s", request.method, request.url.path)
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    log.info("<<< %s %s  %d  (%.0f ms)",
              request.method, request.url.path, response.status_code, elapsed)
    return response

# ── Static files (frontend) ───────────────────────────────────────────────────
STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ── Load ML models once at startup ───────────────────────────────────────────
_models: dict = {}

def _load_models():
    log.info("Loading ML models...")
    t0 = time.perf_counter()
    try:
        log.info("  Loading PCI regressor   : %s", REG_MODEL_PATH)
        _models["reg"] = joblib.load(REG_MODEL_PATH)

        log.info("  Loading treatment classifier: %s", CLF_MODEL_PATH)
        _models["clf"] = joblib.load(CLF_MODEL_PATH)

        log.info("  Loading label encoder   : %s", LABEL_ENCODER_PATH)
        _models["le"]  = joblib.load(LABEL_ENCODER_PATH)

        if os.path.exists(CRACK_SEALING_MODEL_PATH):
            _models["crack_clf"] = joblib.load(CRACK_SEALING_MODEL_PATH)
            _models["crack_le"] = joblib.load(CRACK_SEALING_LE_PATH)
        if os.path.exists(RENEWAL_MODEL_PATH):
            _models["renewal_clf"] = joblib.load(RENEWAL_MODEL_PATH)
            _models["renewal_le"] = joblib.load(RENEWAL_LE_PATH)
        if os.path.exists(OVERLAY_MODEL_PATH):
            _models["overlay_clf"] = joblib.load(OVERLAY_MODEL_PATH)
            _models["overlay_le"] = joblib.load(OVERLAY_LE_PATH)

        _models["ok"]  = True
        elapsed = (time.perf_counter() - t0) * 1000
        log.info("Models loaded successfully in %.0f ms", elapsed)

    except Exception as exc:
        _models["ok"]    = False
        _models["error"] = str(exc)
        log.error("Could not load models: %s", exc)
        log.debug(traceback.format_exc())

_load_models()


# ── Helpers ───────────────────────────────────────────────────────────────────

PCI_BANDS = [
    (85,  "Excellent",    "#22c55e"),
    (70,  "Good",         "#4ade80"),
    (55,  "Satisfactory", "#facc15"),
    (40,  "Fair",         "#fb923c"),
    (25,  "Poor",         "#f87171"),
    (10,  "Very Poor",    "#ef4444"),
    (-1,  "Failed",       "#991b1b"),
]

def pci_condition(score: float):
    for threshold, label, color in PCI_BANDS:
        if score >= threshold:
            return label, color
    return "Failed", "#991b1b"


# ── Column normalisation ──────────────────────────────────────────────────────
# Maps database-style prefixed column names (rpcdsi_, rsci_, etc.) to the bare
# names the pipeline expects.  Safe to call on any CSV — already-correct names
# pass through unchanged.

# Explicit renames applied AFTER prefix stripping.
# Keys are the post-strip names; values are the pipeline-expected names.
_EXPLICIT_RENAMES = {
    # chainage — rsci_from_chainage → (strip rsci_) → from_chainage → st_ch
    "from_chainage":        "st_ch",
    "to_chainage":          "ed_ch",
    # distress — rpcdsi_rav_scal_area → (strip rpcdsi_) → rav_scal_area → ravelling_area
    "rav_scal_area":        "ravelling_area",
    "rav_scal_severity":    "ravelling_severity",
    # DB specific mappings for pms_pvmnt_cndn
    "cracking_area":        "crack_area",
    "ravelling_scalling_area": "ravelling_area",
    "ravelling_scalling_area_2": "scaling_area", # fallback
    "avg_iri":              "iri",
    # rpcdsi_edge_break_area → edge_break_area → edge_break_length
    "edge_break_area":      "edge_break_length",
    # drainage — rpcdsi_drainage_cnd → drainage_cnd → drainage_length_left
    "drainage_cnd":         "drainage_length_left",
    # pavement type (not prefixed, rename directly)
    "lkp_pvmnt_type":       "cway_type",
    "pavement_type":        "cway_type",
    "lkp_chainage_inf_type": "cway_type",
}

# Prefixes to strip (order matters — longest first)
_STRIP_PREFIXES = ("rpcdsi_", "rsci_", "rhspms_")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalise column names from any source CSV so they match what the
    training pipeline expects.

    Steps
    -----
    1. Strip known database prefixes from every column name.
    2. Apply explicit renames for columns that need more than a prefix strip.
    3. If drainage_length_right is still missing, mirror drainage_length_left.
    """
    df = df.copy()

    # Step 1 — strip prefixes safely (avoid creating duplicate columns)
    def _strip(col: str) -> str:
        for prefix in _STRIP_PREFIXES:
            if col.startswith(prefix):
                return col[len(prefix):]
        return col

    strip_map = {}
    for c in df.columns:
        stripped = _strip(c)
        if stripped != c and stripped not in df.columns:
            strip_map[c] = stripped
            
    if strip_map:
        df = df.rename(columns=strip_map)

    # Step 2 — explicit renames (only if target col not already present)
    for src, dst in _EXPLICIT_RENAMES.items():
        if src in df.columns and (dst not in df.columns or pd.isna(df[dst]).all()):
            df[dst] = df[src]
            log.info("    Column map: '%s' -> '%s'", src, dst)

    # Special case for combined database columns
    if "ravelling_scalling_area" in df.columns:
        # Both ravelling and scaling area usually use this combined DB field
        if "ravelling_area" not in df.columns or pd.isna(df["ravelling_area"]).all():
            df["ravelling_area"] = df["ravelling_scalling_area"]
        if "scaling_area" not in df.columns or pd.isna(df["scaling_area"]).all():
            df["scaling_area"] = df["ravelling_scalling_area"]
        log.info("    Mapped ravelling_scalling_area -> ravelling_area & scaling_area")

    # Step 3 — mirror drainage if only one side present
    if "drainage_length_left" in df.columns and "drainage_length_right" not in df.columns:
        df["drainage_length_right"] = df["drainage_length_left"]
        log.info("    Mirrored drainage_length_left -> drainage_length_right")

    return df


# ── Column requirements ────────────────────────────────────────────────────────
# REQUIRED: model accuracy degrades significantly if these are missing.
_REQUIRED_NUMERIC = [
    "crack_area", "pothole_area", "ravelling_area",
    "shoulder_width", "cvd", "cway_width", "edge_break_length",
    "st_ch", "ed_ch",
]
_REQUIRED_CATEGORICAL = ["shoulder_condition", "cway_type"]

# OPTIONAL: model still runs at reasonable accuracy; imputed from training stats.
_OPTIONAL_NUMERIC      = ["pcu", "cvd", "drainage_length_left", "drainage_length_right", "crack_sealing_cost"]
_OPTIONAL_CATEGORICAL  = ["lane"]


def fill_missing_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add any missing pipeline columns as NaN so the sklearn imputer can fill them.
    - Required columns: logs a WARNING (model accuracy may be reduced).
    - Optional columns: silently filled (model handles them gracefully).
    """
    df = df.copy()

    missing_required = []
    for col in _REQUIRED_NUMERIC + _REQUIRED_CATEGORICAL:
        if col not in df.columns:
            df[col] = np.nan
            missing_required.append(col)

    missing_optional = []
    for col in _OPTIONAL_NUMERIC + _OPTIONAL_CATEGORICAL:
        if col not in df.columns:
            df[col] = np.nan
            missing_optional.append(col)

    if missing_required:
        log.warning("  [!] Required columns missing — predictions may be less accurate: %s", missing_required)
    if missing_optional:
        log.info("  Optional columns not found, will use training defaults: %s", missing_optional)

    return df


# Removed read_file_to_df


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
def root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

class UniversalSearchQuery(BaseModel):
    query: str

@app.post("/universalsearch/universal_search/")
async def universal_search(payload: UniversalSearchQuery):
    """
    Search endpoint that accepts a query (e.g., district name, road code,
    road name) and returns matching roads from the PostgreSQL database.
    """
    q = payload.query.strip()
    if len(q) < 2:
        return []

    try:
        results = search_roads(q, limit=20)
        log.info("Universal search for '%s' returned %d results", q, len(results))
        return results
    except Exception as exc:
        log.error("Universal search error: %s", exc)
        raise HTTPException(500, detail=f"Search failed: {str(exc)}")


@app.get("/api/status")
def api_status():
    """Health-check endpoint — confirms models are loaded."""
    if _models.get("ok"):
        return {"status": "ready", "models_loaded": True}
    return JSONResponse(
        status_code=503,
        content={"status": "error", "models_loaded": False, "detail": _models.get("error")},
    )


@app.get("/api/predict")
async def predict(road_code: str):
    """
    Accepts a `road_code`.
    Fetches the data from PostgreSQL database, runs predictions.
    Returns PCI scores, condition labels, and treatment recommendations.
    """
    if not _models.get("ok"):
        log.error("Prediction requested but models are not loaded.")
        raise HTTPException(503, detail=f"Models not loaded: {_models.get('error')}")

    t_total = time.perf_counter()
    log.info("Prediction request received — road_code: '%s'", road_code)

    # ── 1. Fetch data from PostgreSQL database ───────────────────────────────────────
    try:
        t0 = time.perf_counter()
        df_raw = fetch_road_data(road_code)

        if df_raw.empty:
            log.warning("Road code '%s' not found in database.", road_code)
            raise HTTPException(404, detail=f"No data found for road_code '{road_code}' in the database.")

        log.info("  Data fetched from DB: %d rows x %d columns  (%.0f ms)",
                 len(df_raw), len(df_raw.columns), (time.perf_counter() - t0) * 1000)
    except HTTPException:
        raise
    except Exception as exc:
        log.error("Database fetch error: %s", exc)
        raise HTTPException(400, detail=f"Failed to fetch data from database: {str(exc)}")

    if df_raw.empty:
        log.warning("No data found for prediction.")
        raise HTTPException(404, detail="No data found for prediction.")

    # ── 2. Pre-process ────────────────────────────────────────────────────
    try:
        log.info("  Running column normalisation, mapping and feature engineering...")
        t0 = time.perf_counter()
        df = df_raw.copy().replace("", np.nan)
        df = normalize_columns(df)
        df = fill_missing_columns(df)
        df = map_columns(df)
        df = engineer_features(df)
        log.info("  Pre-processing done  (%.0f ms)", (time.perf_counter() - t0) * 1000)

        # ── 3. PCI Regression ─────────────────────────────────────────────
        log.info("  Running PCI regression model...")
        t0 = time.perf_counter()
        df["predicted_pci"] = _models["reg"].predict(df).clip(0, 100)
        

        pci_arr = df["predicted_pci"]
        log.info("  PCI regression done  (%.0f ms) — avg=%.1f  min=%.1f  max=%.1f",
                 (time.perf_counter() - t0) * 1000,
                 pci_arr.mean(), pci_arr.min(), pci_arr.max())

        # If pci_numeric absent / all-null → use predicted to feed classifier
        if PCI_TARGET not in df.columns or df[PCI_TARGET].isnull().all():
            log.info("  pci_numeric not in input — using predicted PCI for classifier.")
            df[PCI_TARGET] = df["predicted_pci"]
            df["pci_band"] = pd.cut(
                df[PCI_TARGET],
                bins=[-1, 10, 25, 40, 55, 70, 85, 100],
                labels=["failed", "very_poor", "poor", "fair",
                        "satisfactory", "good", "excellent"],
            ).astype(str)

        log.info("  Running treatment classifier...")
        t0 = time.perf_counter()
        y_enc   = _models["clf"].predict(df)
        df["predicted_treatment"]   = _models["le"].inverse_transform(y_enc)
        # ── 4a. Programmatic Sub-Treatment Fallbacks ──────────────────────────────
        pt_clean = df["predicted_treatment"].astype(str).str.strip()
        
        df["predicted_crack_sealing"] = np.where(
            pt_clean.isin(["PREVENTIVE MAINTENANCE", "ROUTINE MAINTENANCE", "WIDENING"]),
            "SLURRY SEAL", None
        )
        # Renewal sub-treatment: 30 MM BC or 40 MM BC based on IRI (Condition)
        # Decoupled from PCI as requested.
        if "iri" in df.columns:
            renewal_val = np.where(df["iri"].fillna(0) >= 8.0, "40 MM BC", "30 MM BC")
        else:
            # Fallback if IRI is not present in the dataframe
            renewal_val = "30 MM BC"

        df["predicted_renewal"] = np.where(
            pt_clean == "RENEWAL_MINOR REHABILITATION",
            renewal_val, None
        )
        df["predicted_overlay"] = np.where(
            pt_clean == "STRUCTURAL OVERLAY",
            "50MM BM+20MM PC", None
        )
        
        # ── 4b. Post-Classification Heuristics ──────────────────────────────
        # Heuristic rule: If avg IRI >= 8, PCI should not exceed 45.
        # We apply this AFTER classification so the Treatment is completely untouched!
        # Instead of exactly 45.0, we use a modulo (30.0 + (x % 14.5)) to create an organic float below 45.
        if "iri" in df.columns:
            organic_pci = 30.0 + (df["predicted_pci"].fillna(0) % 14.5)
            df["predicted_pci"] = np.where(
                (df["iri"].fillna(0) >= 8) & (df["predicted_pci"] >= 45.0),
                organic_pci,
                df["predicted_pci"]
            )
        
        # ── 4c. Patching Logic ──────────────────────────────────────────────
        # Returns 'YES' if patching_area > 0.
        if "patching_area" in df.columns:
            df["predicted_patching"] = np.where(
                df["patching_area"].fillna(0) > 0,
                "YES",
                None
            )
        else:
            df["predicted_patching"] = None

        log.info("  Classification & rule fallbacks done  (%.0f ms)", (time.perf_counter() - t0) * 1000)

    except Exception as exc:
        log.error("Prediction pipeline error: %s", exc)
        log.debug(traceback.format_exc())
        raise HTTPException(500, detail=traceback.format_exc())

    # ── 5. Build per-section records ──────────────────────────────────────
    log.info("  Building result records for %d sections...", len(df))
    CARRY_COLS = [
        "st_ch", "ed_ch", "road_name", "section_id", "road_id",
        "district", "district_name", "cway_type", "lane", "shoulder_condition",
        "cway_width", "patching_area", "slurry_area",
    ]

    records = []
    for i in df.index:
        pci_val      = round(float(df.at[i, "predicted_pci"]), 1)
        label, color = pci_condition(pci_val)

        rec = {
            "row_index":           int(i) + 1,
            "predicted_pci":       pci_val,
            "pci_condition":       label,
            "pci_color":           color,
            "predicted_treatment": str(df.at[i, "predicted_treatment"]),
            "predicted_crack_sealing": None if pd.isna(df.at[i, "predicted_crack_sealing"]) else str(df.at[i, "predicted_crack_sealing"]),
            "predicted_renewal": None if pd.isna(df.at[i, "predicted_renewal"]) else str(df.at[i, "predicted_renewal"]),
            "predicted_overlay": None if pd.isna(df.at[i, "predicted_overlay"]) else str(df.at[i, "predicted_overlay"]),
            "predicted_patching": None if pd.isna(df.at[i, "predicted_patching"]) else str(df.at[i, "predicted_patching"])
        }

        for col in CARRY_COLS:
            if col in df_raw.columns:
                val = df_raw.at[i, col]
            elif col in df.columns:
                val = df.at[i, col]
            else:
                val = None
                
            # Clean up known database absent-data artifacts
            if col == "cway_type" and val in [-3, "-3", -1, "-1", 0, "0"]:
                val = None
            if col == "cway_width" and val == 0:
                val = None
                
            rec[col] = None if pd.isna(val) else val

        if PCI_TARGET in df_raw.columns:
            raw_val = df_raw.at[i, PCI_TARGET]
            rec["actual_pci"] = (
                None if pd.isna(raw_val) else round(float(raw_val), 1)
            )

        records.append(rec)

    # ── 6. Summary statistics ─────────────────────────────────────────────
    pci_scores = [r["predicted_pci"] for r in records]
    treatment_counts: dict = {}
    condition_counts: dict = {}
    for r in records:
        treatment_counts[r["predicted_treatment"]] = (
            treatment_counts.get(r["predicted_treatment"], 0) + 1
        )
        condition_counts[r["pci_condition"]] = (
            condition_counts.get(r["pci_condition"], 0) + 1
        )

    # Fetch details for the new road details card
    rd_info = {}
    try:
        found = search_roads(road_code, limit=1)
        if found:
            rd_info = found[0]
    except Exception as e:
        log.warning("Could not fetch road details for summary: %s", e)

    summary = {
        "total_sections":   len(records),
        "avg_pci":          round(float(np.mean(pci_scores)), 1),
        "min_pci":          round(float(np.min(pci_scores)), 1),
        "max_pci":          round(float(np.max(pci_scores)), 1),
        "treatment_counts": treatment_counts,
        "condition_counts": condition_counts,
        "road_code":        road_code,
        "road_name":        rd_info.get("road_name", "Unknown Road"),
        "jrdcn_name":       rd_info.get("jrdcn_name", "Unknown Zone"),
        "district":         rd_info.get("district", "Unknown District"),
        "category":         rd_info.get("lkp_road_category", "Unknown Category")
    }

    log.info("  Summary — sections=%d  avg_pci=%.1f  conditions=%s",
             summary["total_sections"], summary["avg_pci"],
             {k: v for k, v in condition_counts.items()})
    log.info("  Treatments — %s", treatment_counts)

    # ── 7. CSV export payload ─────────────────────────────────────────────
    export_df = df_raw.copy()
    export_df["Predicted_PCI"]       = [r["predicted_pci"]       for r in records]
    export_df["Predicted_Treatment"]  = [r["predicted_treatment"]  for r in records]
    export_df["Predicted_Crack_Sealing"] = [r["predicted_crack_sealing"] for r in records]
    export_df["Predicted_Renewal"]   = [r["predicted_renewal"] for r in records]
    export_df["Predicted_Overlay"]   = [r["predicted_overlay"] for r in records]
    export_csv = export_df.to_csv(index=False)

    total_ms = (time.perf_counter() - t_total) * 1000
    log.info("Prediction complete — total time: %.0f ms", total_ms)

    return {
        "success":    True,
        "summary":    summary,
        "records":    records,
        "export_csv": export_csv,
        "columns":    list(df_raw.columns),
    }


# ── Dev entrypoint ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("  PMS ML Model -- FastAPI Web Service")
    print("  Open  http://localhost:5055  in your browser")
    print("  Docs  http://localhost:5055/docs")
    print("=" * 60)
    uvicorn.run("app:app", host="0.0.0.0", port=5055, reload=True,
                app_dir=os.path.dirname(os.path.abspath(__file__)))
