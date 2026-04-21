import pandas as pd
import numpy as np

df = pd.read_csv(r"D:\Arpan\PMS with frontend\pms_ml_model\traning_files\meghalaya_data - 18-04-2026.csv")

labeled = df[df["rhspms_treatment"].notnull()].copy()
unlabeled = df[df["rhspms_treatment"].isnull()].copy()

print(f"Total: {len(df)}, Labeled: {len(labeled)}, Unlabeled: {len(unlabeled)}")

# ── 1. Are the cost columns also null? ─────────────────────────
print("\n" + "="*60)
print("  1. COST COLUMNS IN UNLABELED ROWS")
print("="*60)
cost_cols = [c for c in df.columns if "cost" in c.lower()]
print(f"Cost columns: {cost_cols}")
print("\nNull counts in UNLABELED rows:")
for c in cost_cols:
    n = unlabeled[c].isnull().sum()
    z = (unlabeled[c] == 0).sum()
    has_val = len(unlabeled) - n - z
    print(f"  {c:45s} null={n:5d}  zero={z:5d}  has_value={has_val:5d}")

print("\nNull counts in LABELED rows:")
for c in cost_cols:
    n = labeled[c].isnull().sum()
    z = (labeled[c] == 0).sum()
    has_val = len(labeled) - n - z
    print(f"  {c:45s} null={n:5d}  zero={z:5d}  has_value={has_val:5d}")

# ── 2. Are ALL rhspms_ columns null for unlabeled? ─────────────
print("\n" + "="*60)
print("  2. ALL RHSPMS COLUMNS IN UNLABELED ROWS")
print("="*60)
rhspms_cols = [c for c in df.columns if c.startswith("rhspms_")]
print(f"RHSPMS columns: {rhspms_cols}")
print("\nAll-null pattern check:")
all_rhspms_null = unlabeled[rhspms_cols].isnull().all(axis=1) | (unlabeled[rhspms_cols].apply(lambda x: x == 0 if x.dtype != object else x.isnull())).all(axis=1)
print(f"Rows where ALL rhspms_ columns are null/zero: {all_rhspms_null.sum()} / {len(unlabeled)}")

# simpler: check if ALL cost+treatment columns are null
treatment_system_cols = ["rhspms_treatment"] + cost_cols + ["rhspms_crack_sealing", "rhspms_renewal_minor_rehabilitation", "rhspms_structural_overlay", "rhspms_upgrading"]
unlabeled_all_sys_null = unlabeled[treatment_system_cols].isnull().all(axis=1)
print(f"Rows where ALL treatment system columns are null: {unlabeled_all_sys_null.sum()} / {len(unlabeled)}")

# ── 3. Do unlabeled rows have distress data? ──────────────────
print("\n" + "="*60)
print("  3. DISTRESS DATA COMPLETENESS IN UNLABELED ROWS")
print("="*60)
distress_cols = ["crack_area", "pothole_area", "ravelling_area", "iri", "patching_area",
                 "shoulder_width_left", "shoulder_width_right", "rutting_depth", "edge_break_length", "scaling_area"]
null_pcts = (unlabeled[distress_cols].isnull().sum() / len(unlabeled) * 100).round(1)
print("Null % per distress column in unlabeled:")
print(null_pcts.to_string())

# How many unlabeled rows have ALL distress data?
has_all_distress = unlabeled[distress_cols].notnull().all(axis=1).sum()
has_core_distress = unlabeled[["crack_area","pothole_area","ravelling_area","iri"]].notnull().all(axis=1).sum()
print(f"\nUnlabeled with ALL distress columns filled: {has_all_distress} / {len(unlabeled)}")
print(f"Unlabeled with core 4 distress columns filled: {has_core_distress} / {len(unlabeled)}")

# ── 4. PCI distribution comparison ───────────────────────────
print("\n" + "="*60)
print("  4. PCI COMPARISON: LABELED vs UNLABELED")
print("="*60)
print(f"Labeled PCI: mean={labeled['pci'].mean():.2f}, median={labeled['pci'].median():.2f}")
print(f"Unlabeled PCI: mean={unlabeled['pci'].mean():.2f}, median={unlabeled['pci'].median():.2f}")

# PCI band distribution
bins = [-200, 0, 10, 25, 40, 55, 70, 85, 100]
labels_b = ["<0", "0-10", "10-25", "25-40", "40-55", "55-70", "70-85", "85-100"]
print("\nPCI band distribution:")
print(f"{'Band':>10s} {'Labeled':>10s} {'Unlabeled':>10s}")
lab_bins = pd.cut(labeled["pci"], bins=bins, labels=labels_b).value_counts().sort_index()
unl_bins = pd.cut(unlabeled["pci"].dropna(), bins=bins, labels=labels_b).value_counts().sort_index()
for b in labels_b:
    lv = lab_bins.get(b, 0)
    uv = unl_bins.get(b, 0)
    print(f"{b:>10s} {lv:>10d} {uv:>10d}")

# ── 5. Can we INFER treatment from PCI for unlabeled rows? ────
print("\n" + "="*60)
print("  5. PCI-BASED PSEUDO-LABELING POTENTIAL")
print("="*60)
# From labeled data, the PCI ranges are very clear:
# UPGRADING: PCI = 0
# RECONSTRUCTION: PCI 16-20
# STRUCTURAL OVERLAY: PCI 20-40
# RENEWAL_MINOR REHAB: PCI 40-80
# PREVENTIVE MAINT: PCI 80-90
# ROUTINE MAINT: PCI 90-100
# WIDENING: spans 0-100 (ambiguous)

def pci_based_label(pci):
    if pd.isna(pci):
        return None
    if pci <= 0:
        return "UPGRADING"
    elif pci < 20:
        return "RECONSTRUCTION"
    elif pci < 40:
        return "STRUCTURAL OVERLAY"
    elif pci < 80:
        return "RENEWAL_MINOR REHABILITATION"
    elif pci < 90:
        return "PREVENTIVE MAINTENANCE"
    elif pci <= 100:
        return "ROUTINE MAINTENANCE"
    else:
        return None

# Test accuracy on LABELED data first
labeled["pci_pseudo"] = labeled["pci"].apply(pci_based_label)
match = (labeled["pci_pseudo"] == labeled["rhspms_treatment"])
# Exclude WIDENING (can't be predicted by PCI alone)
non_widening = labeled[labeled["rhspms_treatment"] != "WIDENING"]
match_no_w = (non_widening["pci_pseudo"] == non_widening["rhspms_treatment"])
print(f"PCI-rule accuracy on ALL labeled data: {match.mean()*100:.1f}%")
print(f"PCI-rule accuracy EXCLUDING Widening:  {match_no_w.mean()*100:.1f}%")

print("\nConfusion: PCI-rule vs actual (labeled data):")
ct = pd.crosstab(labeled["rhspms_treatment"], labeled["pci_pseudo"], margins=True)
print(ct.to_string())

# Apply to unlabeled
unlabeled["pci_pseudo"] = unlabeled["pci"].apply(pci_based_label)
print(f"\nPseudo-labels for unlabeled data:")
print(unlabeled["pci_pseudo"].value_counts().to_string())
print(f"Cannot label (PCI null or out of range): {unlabeled['pci_pseudo'].isnull().sum()}")

# ── 6. Road code overlap ─────────────────────────────────────
print("\n" + "="*60)
print("  6. ROAD CODE OVERLAP")
print("="*60)
lab_roads = set(labeled["road_code"].unique())
unl_roads = set(unlabeled["road_code"].unique())
both = lab_roads & unl_roads
only_lab = lab_roads - unl_roads
only_unl = unl_roads - lab_roads
print(f"Roads in labeled only:   {len(only_lab)}")
print(f"Roads in unlabeled only: {len(only_unl)}")
print(f"Roads in BOTH:           {len(both)}")
print(f"=> {len(both)} roads have SOME sections labeled, SOME not")
