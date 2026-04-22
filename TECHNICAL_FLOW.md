# 🛣️ PMS Technical Architecture & Data Flow

This document provides a comprehensive technical breakdown of the **Pavement Management System (PMS)**, explaining how the AI, data, and engineering rules interact.

---

## 1. Core Architecture Strategy
The system uses a **Hybrid Inference Engine**. We do not rely 100% on Machine Learning because infrastructure engineering requires strict compliance with standards.

*   **Machine Learning (XGBoost)**: Handles complex, non-linear patterns like predicting the **PCI score** from distress and choosing the **Primary Treatment** (Renewal vs. Overlay).
*   **Engineering Heuristics (Deterministic)**: Handles high-stakes sub-treatments (like 30mm vs 40mm BC) using strict thresholds that engineers can verify.

---

## 2. The Backend Pipeline (The "Engine")

### 📥 Step 1: Intelligent Data Ingestion (`data_loader.py`)
When a road is searched, the system performs **Column Normalization**:
1.  **Prefix Stripping**: It automatically transforms database names like `rpcdsi_crack_area` into the standard `crack_area`.
2.  **Aliasing**: It uses a lookup table in `config.py` to map `aadt` → `pcu` or `width` → `cway_width`.
3.  **Feature Engineering**: It calculates the **Distress Density**:
    $$\text{Distress Density} = \frac{\text{Total Damage Area (SQM)}}{\text{Section Length (m)}}$$
    This normalization prevents a long road from appearing "worse" than a short road just because it has more total potholes.

### 🧠 Step 2: Dual-Task Prediction (`app.py`)
The pipeline runs in a serial chain:
1.  **Regression**: The `pci_regressor_new.joblib` predicts the score from 0-100.
2.  **Categorization**: The score is mapped to a condition band (e.g., "75" → "Good").
3.  **Classification**: The `treatment_classifier_new.joblib` takes the condition + distresses to pick a primary treatment (e.g., "RENEWAL").

### ⚖️ Step 3: Rule Interception
Before sending data to the UI, the **Rule Engine** intercepts the results:
*   **IRI Cap**: If $IRI \ge 8$, the PCI is mathematically capped at 45.0 to reflect structural failure.
*   **Renewal Sizing**: 
    - If $IRI \ge 8.0$: Suggest **40 MM BC**.
    - If $IRI < 8.0$: Suggest **30 MM BC**.
*   **Patching Check**: If `patching_area > 0`, a **"YES"** flag is generated.

---

## 3. The Frontend Interactivity (`app.js`)

The frontend is a **Single Page Application (SPA)** that uses an asynchronous orchestrator:

1.  **Orchestration**: `renderResults()` coordinates the entire UI refresh. It doesn't just fill a table; it updates the "Dominant Condition" KPI, redraws the Chart.js histogram, and recalculates the Treatment Breakdown bars.
2.  **Dynamic Filtering**: When you select a treatment from the dropdown, the JS filters the `allRecords` array in memory and triggers a `renderTable()` call instantly, without hitting the server again.
3.  **Conditional Rendering**: The table cells use a special "NA" handler. If the backend reports `null` for a measurement (like Slurry Area), the JS injected a custom-styled `<span class="na">` tag to keep the table professional.

---

## 4. Database Interaction (`db.py`)

The system uses **PostgreSQL Connection Pooling**:
*   **Universal Search**: Uses `ILIKE` with `%wildcards%` on road names, codes, and districts simultaneously, allowing for the "Google-like" search experience.
*   **Section Sorting**: Data is always fetched with `ORDER BY rsci_from_chainage`, ensuring that when the UI draws charts, the road "journey" flows correctly from start to finish.

---

## 5. Visual Aesthetics (`style.css`)
The UI follows **Modern Dashboard Principles**:
*   **Grid layout**: The layout uses `grid-template-columns: 2fr 1.2fr` to balance the wide treatment charts against the tall Road Details card.
*   **Micro-interactions**: Hovering over the Treatment bars shows a soft glow, and table rows highlight on hover to help track long data segments.
