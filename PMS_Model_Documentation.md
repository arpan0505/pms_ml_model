# PMS ML Model — Technical Documentation

## Overview

This service accepts a road survey CSV or Excel file and runs two sequential ML models:

1. **PCI Regressor** — predicts a numeric Pavement Condition Index (0–100) for each road section
2. **Treatment Classifier** — recommends the appropriate maintenance treatment for each section

Both models are XGBoost pipelines trained on historical PMS survey data.

---

## Prediction Pipeline (Step-by-Step)

```mermaid
flowchart TD
    A[Upload CSV / Excel] --> B[Column Normalisation\nstrip rpcdsi_ rsci_ prefixes\nexplicit renames]
    B --> C[Column Alias Mapping\npci / rhspms_pci → pci_numeric]
    C --> D[Feature Engineering\nderived columns]
    D --> E[PCI Regression\nXGBoost Regressor]
    E --> F{pci_numeric\nin input?}
    F -- No --> G[Use Predicted PCI\nas classifier input]
    F -- Yes --> H[Use Actual PCI\nas classifier input]
    G --> I[Treatment Classification\nXGBoost Classifier]
    H --> I
    I --> J[Output: PCI Score\nCondition Label\nTreatment\nConfidence %]
```

---

## Model 1 — PCI Regression

### What it predicts
A continuous score between **0 and 100** representing the pavement condition of each road section.

### Algorithm
**XGBoost Regressor** with:
- 1000 estimators, learning rate 0.05, max depth 6
- Preprocessing: median imputation + RobustScaler on numerics, mode imputation + OneHotEncoder on categoricals
- Trained with early stopping (30 rounds) against a validation set

### PCI Condition Bands

| PCI Score | Condition Label | Action |
|-----------|----------------|--------|
| 85 – 100  | **Excellent**      | Routine maintenance only |
| 70 – 84   | **Good**           | Preventive treatment |
| 55 – 69   | **Satisfactory**   | Minor rehabilitation |
| 40 – 54   | **Fair**           | Moderate rehabilitation |
| 25 – 39   | **Poor**           | Major rehabilitation |
| 10 – 24   | **Very Poor**      | Reconstruction candidate |
| 0 – 9     | **Failed**         | Urgent reconstruction |

---

## Model 2 — Treatment Classification

### What it predicts
The recommended maintenance **treatment category** for each section (e.g. Crack Sealing, Resurfacing, Reconstruction, etc.)

### Algorithm
**XGBoost Classifier (multi-class softprob)** with:
- 2000 estimators, learning rate 0.03, max depth 7
- Balanced class weights to handle treatment imbalance
- Outputs a **confidence %** (max probability across all treatment classes)

### Key insight
The treatment classifier takes **PCI as an input feature**. If your CSV does not contain actual PCI scores, the model first predicts PCI via regression and feeds that into the classifier automatically.

---

## Required Input Columns

### Mandatory — Distress Areas *(numeric, in m²)*

| Standard Name | DB Alias (auto-mapped) | Description |
|---|---|---|
| `crack_area` | `rpcdsi_crack_area` | Total cracked surface area |
| `pothole_area` | `rpcdsi_pothole_area` | Total pothole surface area |
| `ravelling_area` | `rpcdsi_rav_scal_area` | Ravelling / scaling area |
| `edge_break_length` | `rpcdsi_edge_break_area` | Edge break area (used as proxy for length) |

> **Why needed:** These are the primary distress indicators. The model also auto-derives `total_distress_area`, `distress_density`, and log transforms from these four columns.

---

### Mandatory — Road Geometry *(numeric)*

| Standard Name | DB Alias (auto-mapped) | Description |
|---|---|---|
| `st_ch` | `rsci_from_chainage` | Start chainage of the section (metres) |
| `ed_ch` | `rsci_to_chainage` | End chainage of the section (metres) |
| `cway_width` | — | Carriageway width (metres) |
| `shoulder_width` | — | Shoulder width (metres) |

> **Why needed:** `st_ch` and `ed_ch` are used to calculate `section_length = ed_ch − st_ch`, which feeds the `distress_density` feature. `cway_width` captures road geometry directly used by the model.

---

### Mandatory — Traffic & Cost *(numeric)*

| Standard Name | DB Alias (auto-mapped) | Description |
|---|---|---|
| `pcu` | — | Passenger Car Units (daily traffic volume) |
| `cvd` | — | Commercial Vehicle Density |
| `crack_sealing_cost` | `rhspms_crack_sealing_cost` | Estimated crack sealing cost |
| `drainage_length_left` | `rpcdsi_drainage_cnd` | Drainage condition / length on left side |
| `drainage_length_right` | *(mirrored from left if absent)* | Drainage condition / length on right side |

> **Why needed:** Traffic volume (PCU, CVD) is a major factor in pavement deterioration rate and treatment selection. Cost features help calibrate treatment priority.

---

### Mandatory — Categorical

| Standard Name | DB Alias (auto-mapped) | Values | Description |
|---|---|---|---|
| `shoulder_condition` | — | Good / Fair / Poor / etc. | Physical state of the road shoulder |
| `cway_type` | `lkp_pvmnt_type`, `lkp_chainage_inf_type` | Flexible / Rigid / Gravel | Pavement type |
| `lane` | — | Single / Double / etc. | Number of lanes |

> **Why needed:** These categoricals are one-hot encoded and tell the model the structural context of the road — a rigid pavement fails differently to a flexible one.

---

### Optional — Will improve accuracy if present

| Standard Name | Aliases | Description |
|---|---|---|
| `pci_numeric` | `pci`, `rhspms_pci`, `PCI`, `pci_score` | Actual surveyed PCI score — if provided, used directly as classifier input instead of predicted PCI |
| `treatment` | `rhspms_treatment`, `Actual_Treatment` | Actual treatment label — only needed for training, ignored during inference |

---

## Auto-Derived (Engineered) Features

These are **calculated automatically** from the raw columns above — you do not need to provide them:

| Engineered Feature | Formula | Used by |
|---|---|---|
| `total_distress_area` | `crack_area + pothole_area + ravelling_area` | Both models |
| `section_length` | `ed_ch − st_ch` (clipped ≥ 0) | Both models |
| `distress_density` | `total_distress_area / section_length` | Both models |
| `crack_area_log` | `log1p(crack_area)` | Both models |
| `pothole_area_log` | `log1p(pothole_area)` | Both models |
| `pcu_log` | `log1p(pcu)` | Both models |
| `pci_band` | Binned PCI into 7 condition labels | Classifier only |

---

## Column Name Auto-Mapping

The service automatically normalises column names from database exports. You do **not** need to rename columns manually.

### Prefix stripping
| Prefix stripped | Example |
|---|---|
| `rpcdsi_` | `rpcdsi_crack_area` → `crack_area` |
| `rsci_` | `rsci_from_chainage` → `from_chainage` |
| `rhspms_` | `rhspms_pci` → `pci` |

### Explicit renames applied after stripping
| After strip → | Final name |
|---|---|
| `from_chainage` | `st_ch` |
| `to_chainage` | `ed_ch` |
| `rav_scal_area` | `ravelling_area` |
| `edge_break_area` | `edge_break_length` |
| `drainage_cnd` | `drainage_length_left` |
| `lkp_pvmnt_type` | `cway_type` |

---

## Missing Value Handling

The preprocessing pipeline handles missing values automatically:

| Column type | Strategy |
|---|---|
| Numeric | Filled with **median** of training data |
| Categorical | Filled with **most frequent** value from training data |

This means partially filled CSVs will still produce predictions — accuracy may be lower for rows with many missing values.

---

## Output Columns Added to Export

| Column | Description |
|---|---|
| `Predicted_PCI` | Model-predicted PCI score (0–100) |
| `PCI_Condition` | Condition label (Excellent / Good / … / Failed) |
| `Predicted_Treatment` | Recommended maintenance treatment |
| `Confidence_Pct` | Model confidence for the treatment prediction (%) |
