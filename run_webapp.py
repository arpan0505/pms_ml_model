"""
Entrypoint for the PMS ML Model web service.
Run from the project root:
    python run_webapp.py
"""
import os
import sys
import uvicorn

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    print("=" * 60)
    print("  PMS ML Model — Pavement Condition Predictor")
    print("  Web UI  -> http://localhost:5055")
    print("  API     -> http://localhost:5055/api/predict")
    print("  Docs    -> http://localhost:5055/docs")
    print("=" * 60)
    uvicorn.run(
        "backend.app:app",
        host="0.0.0.0",
        port=5055,
        reload=False,
        log_level="info",
    )
