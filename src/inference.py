"""
src/inference.py

Runs ASR inference over every sample in the dataset, timing each call,
and saves results/predictions.csv in the exact
"audio_id,ground_truth,prediction" format requested by the assignment.
"""

import re
import time

import pandas as pd
from tqdm import tqdm

from src.config import DATASET_SPLIT, PREDICTIONS_CSV
from src.utils import ok, section


def _guess_total(split_expr: str):
    """Best-effort sample count for the tqdm progress bar (e.g. "test[:20]"
    -> 20). Streaming datasets don't expose len(), so this is just for
    display; the loop below works fine even if this returns None."""
    match = re.match(r"^\s*[\w.]+\s*\[\s*:\s*(\d+)\s*\]\s*$", split_expr)
    return int(match.group(1)) if match else None


def _extract_ground_truth(sample) -> str:
    for key in ("text", "sentence", "transcription", "transcript"):
        value = sample.get(key) if hasattr(sample, "get") else None
        if value:
            return value
    return ""


def _extract_audio_id(sample, index: int) -> str:
    for key in ("id", "audio_id", "path"):
        value = sample.get(key) if hasattr(sample, "get") else None
        if value:
            return str(value)
    return f"{index:04d}"


def run_inference(asr_pipeline, dataset) -> pd.DataFrame:
    section("Running Inference")

    rows = []
    total = _guess_total(DATASET_SPLIT)
    progress = tqdm(enumerate(dataset), desc="Transcribing", unit="clip", total=total)

    for index, sample in progress:
        audio = sample["audio"]
        ground_truth = _extract_ground_truth(sample)
        audio_id = _extract_audio_id(sample, index)

        start = time.perf_counter()
        result = asr_pipeline(
            {"array": audio["array"], "sampling_rate": audio["sampling_rate"]}
        )
        latency = time.perf_counter() - start

        prediction = result["text"] if isinstance(result, dict) else str(result)

        rows.append(
            {
                "audio_id": audio_id,
                "ground_truth": ground_truth.strip().upper(),
                "prediction": prediction.strip().upper(),
                "latency": latency,
            }
        )

    detailed_df = pd.DataFrame(rows)

    detailed_df[["audio_id", "ground_truth", "prediction"]].to_csv(
        PREDICTIONS_CSV, index=False
    )

    ok(f"Saved predictions to: {PREDICTIONS_CSV}")
    ok(f"Processed {len(detailed_df)} samples.")

    return detailed_df
