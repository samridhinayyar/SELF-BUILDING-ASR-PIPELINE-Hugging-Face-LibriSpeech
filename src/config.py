"""
src/config.py

Central, environment-overridable configuration for the ASR pipeline.
run.py sets these environment variables from CLI flags before importing
this module, so every setting below can be changed without editing code.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = os.environ.get("ASR_MODEL_NAME", "openai/whisper-small")

DATASET_NAME = os.environ.get("ASR_DATASET_NAME", "openslr/librispeech_asr")
DATASET_CONFIG = os.environ.get("ASR_DATASET_CONFIG", "clean")
DATASET_SPLIT = os.environ.get("ASR_DATASET_SPLIT", "test[:20]")

RESULTS_DIR = PROJECT_ROOT / "results"
PREDICTIONS_CSV = RESULTS_DIR / "predictions.csv"
DETAILED_PREDICTIONS_CSV = RESULTS_DIR / "detailed_predictions.csv"
ERROR_ANALYSIS_JSON = RESULTS_DIR / "error_analysis.json"
METRICS_JSON = RESULTS_DIR / "metrics.json"
REPORT_MD = RESULTS_DIR / "report.md"

SAMPLE_RATE = 16000
