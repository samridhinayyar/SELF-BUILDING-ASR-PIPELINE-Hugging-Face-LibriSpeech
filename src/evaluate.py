"""
src/evaluate.py

Computes Word Error Rate, Character Error Rate, latency statistics, and
detailed per-sample word-level error analysis, then saves
results/detailed_predictions.csv, results/error_analysis.json, and
results/metrics.json.
"""

import platform
import sys
from collections import Counter

import jiwer
import pandas as pd

from src.config import DETAILED_PREDICTIONS_CSV, ERROR_ANALYSIS_JSON, METRICS_JSON
from src.text_analysis import character_error_rate, normalize_text, word_error_rate, word_level_diff
from src.utils import ok, save_json, section


def _detect_device() -> str:
    try:
        import torch

        return "GPU (cuda)" if torch.cuda.is_available() else "CPU"
    except Exception:
        return "unknown"


def evaluate(detailed_df: pd.DataFrame) -> dict:
    section("Evaluating Predictions")

    records = []
    error_analysis = {}
    substitution_counter = Counter()

    total_substitutions = 0
    total_deletions = 0
    total_insertions = 0
    total_word_errors = 0
    exact_matches = 0

    references = []
    hypotheses = []

    for _, row in detailed_df.iterrows():
        reference = row["ground_truth"]
        hypothesis = row["prediction"]

        diff = word_level_diff(reference, hypothesis)
        sample_wer = word_error_rate(reference, hypothesis)
        sample_cer = character_error_rate(reference, hypothesis)

        references.append(reference)
        hypotheses.append(hypothesis)

        substitution_counter.update(diff["substitutions"])

        total_substitutions += len(diff["substitutions"])
        total_deletions += len(diff["deletions"])
        total_insertions += len(diff["insertions"])
        total_word_errors += diff["total_word_errors"]
        exact_matches += int(diff["exact_match"])

        records.append(
            {
                "audio_id": row["audio_id"],
                "ground_truth": reference,
                "prediction": hypothesis,
                "normalized_ground_truth": " ".join(diff["reference_words"]),
                "normalized_prediction": " ".join(diff["hypothesis_words"]),
                "exact_match": diff["exact_match"],
                "ground_truth_word_count": len(diff["reference_words"]),
                "prediction_word_count": len(diff["hypothesis_words"]),
                "correct_words_count": diff["correct_words"],
                "substitutions": len(diff["substitutions"]),
                "deletions": len(diff["deletions"]),
                "insertions": len(diff["insertions"]),
                "total_word_errors": diff["total_word_errors"],
                "sample_wer": sample_wer,
                "sample_cer": sample_cer,
                "latency": row["latency"],
            }
        )

        error_analysis[str(row["audio_id"])] = {
            "ground_truth": reference,
            "prediction": hypothesis,
            "substitutions": diff["substitutions"],
            "deletions": diff["deletions"],
            "insertions": diff["insertions"],
            "exact_match": diff["exact_match"],
            "sample_wer": sample_wer,
            "sample_cer": sample_cer,
        }

    full_df = pd.DataFrame(records)
    full_df.to_csv(DETAILED_PREDICTIONS_CSV, index=False)
    ok(f"Saved detailed predictions to: {DETAILED_PREDICTIONS_CSV}")

    save_json(ERROR_ANALYSIS_JSON, error_analysis)
    ok(f"Saved error analysis to: {ERROR_ANALYSIS_JSON}")

    # IMPORTANT: normalize before computing the headline WER/CER. The
    # per-sample metrics above (sample_wer/sample_cer/word_level_diff) all
    # run text through normalize_text() first (uppercase, strip
    # punctuation, collapse whitespace). Computing the overall WER/CER on
    # raw references/hypotheses instead would score punctuation and
    # whitespace differences as word errors that the per-sample numbers
    # and the substitution/deletion/insertion breakdown never counted,
    # making the headline WER inconsistent with its own error breakdown.
    normalized_references = [normalize_text(text) for text in references]
    normalized_hypotheses = [normalize_text(text) for text in hypotheses]

    overall_wer = jiwer.wer(normalized_references, normalized_hypotheses)
    overall_cer = jiwer.cer(normalized_references, normalized_hypotheses)

    worst_samples = (
        full_df.sort_values("sample_wer", ascending=False)
        .head(5)[["audio_id", "ground_truth", "prediction", "sample_wer"]]
        .to_dict(orient="records")
    )
    best_samples = (
        full_df.sort_values("sample_wer", ascending=True)
        .head(5)[["audio_id", "ground_truth", "prediction", "sample_wer"]]
        .to_dict(orient="records")
    )

    latencies = full_df["latency"]
    latency_stats = {
        "min": float(latencies.min()),
        "median": float(latencies.median()),
        "mean": float(latencies.mean()),
        "p95": float(latencies.quantile(0.95)),
        "max": float(latencies.max()),
    }

    top_substitutions = [
        {"error": pair, "count": count}
        for pair, count in substitution_counter.most_common(10)
    ]

    num_samples = len(full_df)

    metrics = {
        "num_samples": num_samples,
        "word_error_rate": overall_wer,
        "character_error_rate": overall_cer,
        "average_inference_latency": float(full_df["latency"].mean()),
        "total_inference_time": float(full_df["latency"].sum()),
        "latency_stats": latency_stats,
        "exact_match_count": exact_matches,
        "exact_match_rate": exact_matches / num_samples if num_samples else 0.0,
        "total_substitutions": total_substitutions,
        "total_deletions": total_deletions,
        "total_insertions": total_insertions,
        "total_word_errors": total_word_errors,
        "top_substitutions": top_substitutions,
        "worst_samples": worst_samples,
        "best_samples": best_samples,
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "device": _detect_device(),
        },
    }

    save_json(METRICS_JSON, metrics)
    ok(f"Saved metrics to: {METRICS_JSON}")

    return metrics
