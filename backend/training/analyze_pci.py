import pandas as pd
import numpy as np

df = pd.read_csv(r"D:\Arpan\PMS with frontend\pms_ml_model\traning_files\meghalaya_data - 18-04-2026.csv")

# PCI distribution per treatment class
labeled = df[df["rhspms_treatment"].notnull()].copy()
print("=== PCI stats per Treatment class ===")
stats = labeled.groupby("rhspms_treatment")["pci"].describe()[["count","mean","min","25%","50%","75%","max"]]
print(stats.to_string())

print("\n=== Unlabeled rows PCI distribution ===")
unlabeled = df[df["rhspms_treatment"].isnull()]
print(f"Total unlabeled: {len(unlabeled)}")
pci_ok = unlabeled["pci"].notnull().sum()
print(f"Unlabeled with PCI: {pci_ok}")
print("PCI stats for unlabeled:")
print(unlabeled["pci"].describe())

print("\n=== Input nulls in labeled vs unlabeled ===")
input_cols = ["crack_area","pothole_area","ravelling_area","iri","patching_area","shoulder_width_left","shoulder_width_right"]
print("Labeled null %:")
print((labeled[input_cols].isnull().sum() / len(labeled) * 100).round(1))
print("\nUnlabeled null %:")
print((unlabeled[input_cols].isnull().sum() / len(unlabeled) * 100).round(1))

print("\n=== PCI ranges for unlabeled ===")
bins = [-200, 0, 10, 25, 40, 55, 70, 85, 100]
labels_b = ["<0", "0-10", "10-25", "25-40", "40-55", "55-70", "70-85", "85-100"]
unlabeled_pci = unlabeled["pci"].dropna()
print(pd.cut(unlabeled_pci, bins=bins, labels=labels_b).value_counts().sort_index())
