"""
Dual-task training entry point.
  Task 1: PCI Regression     – predict PCI from distress features
  Task 2: Treatment Classification – predict treatment from distress + PCI
"""

import sys
import os

# Add both current and root directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
sys.path.append(current_dir)
sys.path.append(root_dir)

from src.config import CSV_PATH
from trainer import train_and_evaluate
from src.inference import predict_for_new_csv


def main():
    target_csv = sys.argv[1] if len(sys.argv) > 1 else CSV_PATH
    
    print(f"CSV: {target_csv}")
    print(f"File exists: {os.path.exists(target_csv)}\n")

    # Train both models (PCI regression + Treatment classification)
    # Set use_gpu=False if you don't have a CUDA-enabled GPU
    try:
        train_and_evaluate(target_csv, use_gpu=True)
    except Exception as e:
        print(f"\nGPU training failed ({e}), falling back to CPU...")
        train_and_evaluate(target_csv, use_gpu=False)

    # Run inference on the same CSV (for validation)
    output_dir = os.path.join(root_dir, "test_results")
    os.makedirs(output_dir, exist_ok=True)
    
    output_filename = f"output_with_preds_{os.path.basename(target_csv)}"
    output_path = os.path.join(output_dir, output_filename)
    
    predict_for_new_csv(target_csv, output_csv_path=output_path)


if __name__ == "__main__":
    main()