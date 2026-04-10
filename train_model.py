"""
Treatment classification entry point.
Predicts road treatment type from PCI + distress features.
"""

import sys
import os

# Add the current directory to sys.path to allow imports from src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.config import CSV_PATH
from src.trainer import train_and_evaluate
from src.inference import predict_for_new_csv


def main():
    # Train and evaluate treatment classifier
    # Set use_gpu=False if you don't have a CUDA-enabled GPU
    try:
        train_and_evaluate(CSV_PATH, use_gpu=True)
    except Exception as e:
        print(f"GPU training failed ({e}), falling back to CPU...")
        train_and_evaluate(CSV_PATH, use_gpu=False)

    # Inference on the same CSV (for validation)
    predict_for_new_csv(CSV_PATH)


if __name__ == "__main__":
    main()