"""
src/report.py

Generates the final Markdown evaluation report (results/report.md) from
the computed metrics dictionary.
"""

from src.config import DATASET_CONFIG, DATASET_NAME, DATASET_SPLIT, MODEL_NAME, REPORT_MD
from src.utils import ok, section


def _samples_table(samples) -> str:
    if not samples:
        return "_No samples available._"

    lines = [
        "| Audio ID | WER | Ground Truth | Prediction |",
        "|---|---|---|---|",
    ]
    for sample in samples:
        lines.append(
            "| {audio_id} | {wer:.2f} | {gt} | {pred} |".format(
                audio_id=sample["audio_id"],
                wer=sample["sample_wer"],
                gt=sample["ground_truth"],
                pred=sample["prediction"],
            )
        )
    return "\n".join(lines)


def _substitutions_table(top_substitutions) -> str:
    if not top_substitutions:
        return "_No substitution errors — every word was recognized correctly._"

    lines = [
        "| Reference -> Prediction | Occurrences |",
        "|---|---|",
    ]
    for item in top_substitutions:
        lines.append(f"| {item['error']} | {item['count']} |")
    return "\n".join(lines)


def generate_report(metrics: dict) -> None:
    section("Generating Report")

    worst_samples_md = _samples_table(metrics["worst_samples"])
    best_samples_md = _samples_table(metrics["best_samples"])
    substitutions_md = _substitutions_table(metrics.get("top_substitutions", []))
    env = metrics.get("environment", {})
    lat = metrics.get("latency_stats", {})

    report = f"""# ASR Evaluation Report

## Run Configuration

| Setting | Value |
|---|---|
| Model | {MODEL_NAME} |
| Dataset | {DATASET_NAME} |
| Dataset config | {DATASET_CONFIG} |
| Dataset split | {DATASET_SPLIT} |
| Samples processed | {metrics['num_samples']} |

## Run Environment

| Setting | Value |
|---|---|
| Python version | {env.get('python_version', 'n/a')} |
| Platform | {env.get('platform', 'n/a')} |
| Compute device | {env.get('device', 'n/a')} |

## Headline Metrics

| Metric | Value |
|---|---|
| Word Error Rate (WER) | {metrics['word_error_rate'] * 100:.2f}% |
| Character Error Rate (CER) | {metrics['character_error_rate'] * 100:.2f}% |
| Exact match rate | {metrics['exact_match_rate'] * 100:.2f}% |
| Exact match count | {metrics['exact_match_count']} / {metrics['num_samples']} |
| Average inference latency | {metrics['average_inference_latency']:.4f} s / sample |
| Total inference time | {metrics['total_inference_time']:.2f} s |

## Latency Distribution

| Statistic | Value |
|---|---|
| Min | {lat.get('min', 0):.4f} s |
| Median | {lat.get('median', 0):.4f} s |
| Mean | {lat.get('mean', 0):.4f} s |
| P95 | {lat.get('p95', 0):.4f} s |
| Max | {lat.get('max', 0):.4f} s |

## Error Breakdown

| Error type | Count |
|---|---|
| Substitutions | {metrics['total_substitutions']} |
| Deletions | {metrics['total_deletions']} |
| Insertions | {metrics['total_insertions']} |
| Total word errors | {metrics['total_word_errors']} |

## Metric Definitions

**Word Error Rate (WER)** measures word-level mistakes relative to the
ground truth transcript:

```text
WER = (Substitutions + Deletions + Insertions) / Number of Reference Words
```

**Character Error Rate (CER)** applies the same idea at the character
level, which catches near-miss spelling errors that WER treats as a total
miss.

**Latency** is the wall-clock time the model took to transcribe a single
audio clip, measured with a high-resolution performance counter around
the inference call. The distribution above (not just the average) shows
whether latency is consistent across samples or skewed by a few slow
outliers (audio length, first-call warmup, etc.).

## Most Common Substitution Errors

The word-pairs the model confused most often across all samples, useful
for spotting systematic mistakes (e.g. homophones, similar-sounding
words) rather than one-off errors.

{substitutions_md}

## Worst Performing Samples

The samples below had the highest per-sample WER, and are the best place
to start when auditing model mistakes.

{worst_samples_md}

## Best Performing Samples

The samples below had the lowest per-sample WER, useful as a sanity
check that the pipeline (model, decoding, normalization) is working
correctly end to end.

{best_samples_md}

## Detailed Outputs

Full per-sample results are available in:

- `results/predictions.csv` - audio_id, ground_truth, prediction
- `results/detailed_predictions.csv` - full per-sample breakdown
- `results/error_analysis.json` - word-level substitutions / deletions / insertions per sample

## Conclusion

This report was generated automatically by `python run.py`, using
{MODEL_NAME} on {metrics['num_samples']} samples from {DATASET_NAME}
({DATASET_SPLIT}), running on {env.get('device', 'n/a')}.
"""

    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text(report, encoding="utf-8")

    ok(f"Report saved to: {REPORT_MD}")
