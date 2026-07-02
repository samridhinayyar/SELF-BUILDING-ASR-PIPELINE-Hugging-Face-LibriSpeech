"""
src/load_data.py

Downloads and loads a public speech dataset (LibriSpeech ASR by default)
from the Hugging Face Hub, and resamples audio to the sample rate the
model expects.

IMPORTANT: this uses streaming=True. Non-streaming `load_dataset` on the
"clean" config of openslr/librispeech_asr has to resolve and download
every parquet shard of every split in that config (test, train.100,
train.360, validation - tens of GB) before it can slice out even a
handful of test examples, because slicing like "test[:20]" is applied
*after* the full split is materialized on disk. Streaming mode instead
opens the dataset as an iterable and only pulls the shards/rows actually
needed to yield the first N examples, which is what we want for a
20-50 sample evaluation run.
"""

import re

import datasets as _datasets_module
from datasets import Audio, load_dataset

from src.config import DATASET_CONFIG, DATASET_NAME, DATASET_SPLIT, SAMPLE_RATE
from src.utils import fail, info, ok, section

# Silence "Resolving data files: 100%|..." and similar bars that the
# `datasets` library prints itself. This has to run after `datasets` is
# imported (here, not in the outer runner) because the disable call only
# takes effect on the already-imported module's internal state.
try:
    _datasets_module.disable_progress_bars()
except AttributeError:
    try:
        _datasets_module.disable_progress_bar()
    except Exception:
        pass
try:
    _datasets_module.logging.set_verbosity_error()
except Exception:
    pass


def _parse_split_and_limit(split_expr: str):
    """Split "test[:20]" -> ("test", 20). Falls back to (split_expr, None)
    if the expression doesn't use the simple "<split>[:<n>]" slice form."""
    match = re.match(r"^\s*([\w.]+)\s*\[\s*:\s*(\d+)\s*\]\s*$", split_expr)
    if match:
        return match.group(1), int(match.group(2))
    return split_expr, None


def load_audio_dataset():
    section("Loading Dataset")

    base_split, limit = _parse_split_and_limit(DATASET_SPLIT)

    info(f"Dataset: {DATASET_NAME}")
    info(f"Config: {DATASET_CONFIG}")
    info(f"Split: {DATASET_SPLIT} (streaming, base split={base_split!r}, limit={limit})")

    try:
        dataset = load_dataset(
            DATASET_NAME,
            DATASET_CONFIG,
            split=base_split,
            streaming=True,
        )
    except Exception as error:
        fail(f"Could not stream '{DATASET_NAME}' ({DATASET_CONFIG}): {error}")
        info("If this is a repo-id error, try the namespaced, Parquet-converted")
        info("repo instead, e.g.:")
        info('  python run.py --dataset openslr/librispeech_asr --dataset-config clean')
        raise

    dataset = dataset.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))

    if limit is not None:
        dataset = dataset.take(limit)
        ok(f"Streaming dataset ready. Will pull the first {limit} samples on demand.")
    else:
        ok("Streaming dataset ready (no numeric limit parsed from split; will "
           "iterate the full split).")

    return dataset
