"""
run.py

Single-file, self-building ASR assignment project.

This one file does everything:
  1. Writes out a real modular project (src/, README.md, requirements.txt,
     research_report.md, paper.md) and repairs any file that goes missing
     or gets corrupted.
  2. Installs / verifies dependencies.
  3. Downloads and loads a Hugging Face speech model + processor
     (openai/whisper-small by default).
  4. Downloads and loads a public speech dataset (LibriSpeech ASR).
  5. Runs inference on N audio samples, timing each one.
  6. Computes WER, CER, latency stats, and detailed word-level error
     analysis (substitutions / deletions / insertions).
  7. Saves predictions.csv, detailed_predictions.csv, error_analysis.json,
     metrics.json, and report.md.
  8. Prints a clean, colorized progress log the whole way through.

Run:
    python run.py

Optional:
    python run.py --samples 50
    python run.py --split "test[:30]"
    python run.py --model facebook/wav2vec2-base-960h
    python run.py --skip-install
    python run.py --verbose
    python run.py --debug
    python run.py --no-color
"""

import argparse
import hashlib
import importlib
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path


# ============================================================================
# Terminal colors / logging helpers (used before src/ is guaranteed to exist)
# ============================================================================

class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"


def _supports_color() -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    return sys.stdout.isatty()


_COLOR = _supports_color()


def paint(text: str, color: str) -> str:
    if not _COLOR:
        return text
    return f"{color}{text}{Colors.RESET}"


# Visible width of the "[TAG]" column. Padding must be computed on the
# PLAIN text and only colored afterward - padding a string that already
# contains ANSI escape codes (e.g. f"{paint('[OK]', ...):>18}") counts the
# invisible escape bytes toward the width, so different tags end up
# misaligned by a few spaces depending on their length. This is why
# [CREATED] used to sit flush-left while [OK] sat one space in.
TAG_WIDTH = 11


def _log(tag: str, color: str, message: str) -> None:
    plain = f"[{tag}]".rjust(TAG_WIDTH)
    print(f"{paint(plain, color)} {message}")


def banner() -> None:
    title = "SELF-BUILDING ASR PIPELINE  ·  Hugging Face + LibriSpeech"
    width = len(title) + 4
    top = "╔" + "═" * width + "╗"
    mid = "║  " + title + "  ║"
    bot = "╚" + "═" * width + "╝"
    print(paint(top, Colors.MAGENTA + Colors.BOLD))
    print(paint(mid, Colors.MAGENTA + Colors.BOLD))
    print(paint(bot, Colors.MAGENTA + Colors.BOLD))
    print(paint(f"  Run started: {time.strftime('%Y-%m-%d %H:%M:%S')}", Colors.DIM))


_LAST_SECTION = {"title": None, "start": None}


def section(title: str) -> None:
    now = time.perf_counter()
    if _LAST_SECTION["start"] is not None:
        elapsed = now - _LAST_SECTION["start"]
        print(paint(f"  ✓ {_LAST_SECTION['title']} — done in {elapsed:.2f}s", Colors.DIM))

    width = 78
    bar = "─" * width
    print()
    print(paint(bar, Colors.CYAN))
    print(paint(f"  {title}", Colors.CYAN + Colors.BOLD))
    print(paint(bar, Colors.CYAN))

    _LAST_SECTION["title"] = title
    _LAST_SECTION["start"] = now


def ok(message: str) -> None:
    _log("OK", Colors.GREEN + Colors.BOLD, message)


def info(message: str) -> None:
    _log("INFO", Colors.BLUE + Colors.BOLD, message)


def warn(message: str) -> None:
    _log("WARN", Colors.YELLOW + Colors.BOLD, message)


def fail(message: str) -> None:
    _log("ERROR", Colors.RED + Colors.BOLD, message)


def created(message: str) -> None:
    _log("CREATED", Colors.MAGENTA + Colors.BOLD, message)


def repaired(message: str) -> None:
    _log("REPAIRED", Colors.YELLOW + Colors.BOLD, message)


def done(message: str) -> None:
    _log("DONE", Colors.GREEN + Colors.BOLD, message)


PROJECT_ROOT = Path(__file__).resolve().parent

IMPORT_CHECKS = {
    "transformers": "transformers",
    "datasets": "datasets",
    "torch": "torch",
    "torchaudio": "torchaudio",
    "librosa": "librosa",
    "soundfile": "soundfile",
    "pandas": "pandas",
    "numpy": "numpy",
    "jiwer": "jiwer",
    "accelerate": "accelerate",
    "tqdm": "tqdm",
}


# ============================================================================
# Generated project files
#
# NOTE: every .py file below is stored as a *raw* triple-quoted string
# (r'''...'''). This matters: without the `r` prefix, a sequence like
# \n or \s inside the generated source gets decoded by THIS file's own
# parser before it's ever written to disk, silently turning literal
# backslash-n into a real newline and corrupting the generated file
# (this was the cause of the original "unterminated f-string" crash in
# src/utils.py). Raw strings keep every backslash exactly as typed.
# ============================================================================

PROJECT_FILES = {}

PROJECT_FILES["requirements.txt"] = '''
transformers>=4.40.0
datasets>=2.19.0,<4.0.0
torch
torchaudio
librosa
soundfile
pandas
numpy
jiwer
accelerate
tqdm
'''

PROJECT_FILES["README.md"] = '''
# Reproducible ASR Inference & Evaluation Pipeline

A single-command, self-building pipeline that downloads a pretrained speech
model from Hugging Face, runs it on a public speech dataset, and reports
Word Error Rate, Character Error Rate, latency, and detailed per-sample
error analysis.

## What this project uses

```text
Model:          openai/whisper-small   (override with --model)
Dataset:        openslr/librispeech_asr (override with --dataset)
Dataset config: clean                  (override with --dataset-config)
Default split:  test[:20]              (override with --samples / --split)
```

## Run it

```bash
python run.py
```

That single command:

1. Writes out `README.md`, `requirements.txt`, `research_report.md`,
   `paper.md`, and every file under `src/` if they are missing, and
   repairs them if their content has been changed or corrupted.
2. Installs any missing dependencies from `requirements.txt`.
3. Downloads the model + processor/tokenizer from Hugging Face.
4. Downloads the dataset split from Hugging Face.
5. Runs inference, times every sample, and evaluates the predictions.
6. Writes everything to `results/`.

## Useful flags

```bash
python run.py --samples 50                       # run 50 samples instead of 20
python run.py --split "test[:30]"                 # use a custom HF split expression
python run.py --model facebook/wav2vec2-base-960h  # swap the model
python run.py --dataset openslr/librispeech_asr --dataset-config other
python run.py --skip-install                      # skip the pip install step
python run.py --verbose                           # show full pip output
python run.py --debug                             # show full tracebacks on failure
python run.py --no-color                          # disable ANSI colors
```

## Assignment requirements covered

**Part 1 - Research (20%)**
`research_report.md` is a 1-2 page write-up covering what problem Whisper
solves, how its architecture works, why it improves on prior approaches,
what data it was trained on, and its limitations. `paper.md` holds a short
citation and abstract.

**Part 2 - Hugging Face integration (40%)**
`src/load_model.py` downloads the pretrained model and its
processor/tokenizer via `transformers.pipeline`. `src/load_data.py`
downloads a public LibriSpeech split via `datasets.load_dataset`.
`src/inference.py` runs inference on 20-50 samples and saves
`results/predictions.csv` in the exact `audio_id,ground_truth,prediction`
format requested in the brief.

**Part 3 - Evaluation (30%)**
`src/evaluate.py` computes WER and CER (via `jiwer`), average inference
latency, sample counts, and full summary statistics, and writes
`results/predictions.csv`, `results/metrics.json`, and `results/report.md`
(plus a bonus `results/detailed_predictions.csv` and
`results/error_analysis.json` with word-level substitutions/deletions/
insertions per sample).

**Part 4 - Reproducibility (10%)**
The whole thing runs with `python run.py`. The repo contains `README.md`,
`requirements.txt`, `run.py`, `src/`, and `results/`.

## Project layout after running

```text
.
├── run.py
├── README.md
├── requirements.txt
├── research_report.md
├── paper.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── utils.py
│   ├── text_analysis.py
│   ├── load_model.py
│   ├── load_data.py
│   ├── inference.py
│   ├── evaluate.py
│   └── report.py
└── results/
    ├── predictions.csv
    ├── detailed_predictions.csv
    ├── error_analysis.json
    ├── metrics.json
    └── report.md
```

## Metrics explained

**Word Error Rate (WER)**

```text
WER = (Substitutions + Deletions + Insertions) / Number of Reference Words
```

**Character Error Rate (CER)** is the same idea at the character level, and
catches near-miss spelling errors that WER treats as a total miss.

**Latency** is wall-clock time per sample, measured around the model call.

## Notes

- The first run is slower because the model and dataset are downloaded and
  cached by Hugging Face.
- A GPU is used automatically if `torch.cuda.is_available()` is true,
  otherwise the pipeline falls back to CPU.
- Do not commit virtual environments, Hugging Face cache folders, or
  `__pycache__` directories.

## Limitations

- The default sample count (20) keeps runtime short for assignment
  purposes; raise it with `--samples` for a more statistically meaningful
  evaluation.
- This project performs inference and evaluation only - it does not
  fine-tune the model.
- Text normalization upper-cases and strips punctuation, so punctuation-only
  differences are ignored by the metrics.
'''

PROJECT_FILES["research_report.md"] = '''
# Research Report: Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)

**Paper:** Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., &
Sutskever, I. (2022). *Robust Speech Recognition via Large-Scale Weak
Supervision.* arXiv:2212.04356. Also published as Radford et al. (2023),
*Proceedings of the 40th International Conference on Machine Learning*,
PMLR 202:28492-28518.

## What problem does it solve?

Before Whisper, the strongest speech recognition systems were built by
pretraining a large encoder with self-supervised learning on unlabeled
audio (as in Wav2Vec2 and HuBERT), then fine-tuning that encoder on a
relatively small amount of labeled data for a specific benchmark such as
LibriSpeech. Those models achieve excellent scores on the benchmark they
were fine-tuned for, but their accuracy often drops sharply on audio that
differs from that benchmark's recording conditions, accents, background
noise, or vocabulary. Whisper's goal was to close that generalization gap:
to build a single speech recognition model that performs reliably across
many languages, accents, and acoustic environments without any
task-specific fine-tuning, by training directly on labeled data rather
than treating labeled data as a scarce fine-tuning resource.

## How does the architecture work?

Whisper is a standard Transformer encoder-decoder (sequence-to-sequence)
model, deliberately simple so that the model's capability comes from the
scale and diversity of its training data rather than from architectural
tricks. Audio is first resampled and converted into an 80-channel
log-magnitude Mel spectrogram computed over short overlapping windows.
That spectrogram is fed through a small stack of convolutional layers and
then into a Transformer encoder, which produces a sequence of contextual
audio representations. A Transformer decoder then attends to those
representations and autoregressively predicts a sequence of text tokens,
one at a time, conditioned on everything it has generated so far.

The distinctive part of Whisper is its multitask training format. Every
training example begins with special tokens that tell the decoder what to
do: which language the audio is in, whether to transcribe the audio in
its original language or translate it into English, and whether to
predict per-segment timestamps. A dedicated no-speech token lets the
model flag silent or non-speech segments during transcription. This lets
one model and one training run cover transcription, translation, and
language identification without training a separate model for each task.
Note that this no-speech token is a narrower mechanism than a general
voice-activity-detection system: tasks like standalone voice activity
detection, speaker classification, and diarization are not robustly
evaluated as primary Whisper capabilities unless the model is fine-tuned
or wrapped with additional systems for that purpose.

## Why is it better than previous approaches?

Prior self-supervised encoders like Wav2Vec2 and HuBERT learn strong
audio representations from unlabeled audio, but that representation still
needs a decoder trained (fine-tuned) on labeled transcripts before it can
produce readable text, and that fine-tuning step is what ties the model
to a particular dataset's style and conditions. Whisper instead scales up
the amount of *labeled* data directly, using 680,000 hours of audio paired
with transcripts scraped from the internet. Because this data is weakly
labeled (it was not manually verified with the care of a curated
benchmark like LibriSpeech), Whisper's authors applied automated
filtering heuristics to remove low-quality transcript pairs, machine-
generated captions, and mismatched language pairs. The resulting model
requires no fine-tuning to perform well on new datasets: in zero-shot
evaluations across many benchmarks, Whisper approaches human-level
accuracy and robustness (as the paper's own abstract puts it) while
remaining far more stable across out-of-distribution audio than
fine-tuned Wav2Vec2/HuBERT models, which tend to overfit to the acoustic
characteristics of their fine-tuning set.

### At a glance: Whisper vs. Wav2Vec2 vs. HuBERT

| Aspect | Wav2Vec2 | HuBERT | Whisper |
|---|---|---|---|
| Pretraining signal | Self-supervised contrastive prediction on unlabeled audio | Self-supervised masked prediction against k-means cluster targets (BERT-style) | Directly supervised on 680k hours of labeled (weakly) audio-transcript pairs |
| Needs task-specific fine-tuning for ASR? | Yes, on labeled data (e.g. LibriSpeech) | Yes, on labeled data | No — usable zero-shot out of the box |
| Robustness outside its fine-tuning domain | Degrades on accents/noise/domains unlike the fine-tuning set | Similar degradation pattern to Wav2Vec2 | Substantially more robust, due to training-data diversity rather than a curated benchmark |
| Multilingual / multitask support | Common released checkpoints (e.g. `wav2vec2-base-960h`) are fine-tuned on English LibriSpeech-style benchmarks and don't include built-in translation or timestamps, though multilingual Wav2Vec2 variants exist | Common released checkpoints follow the same English-benchmark fine-tuning pattern; no built-in translation or timestamps | 98 non-English languages plus English; transcription, translation-to-English, language ID, and timestamps from one released model |
| Relative compute cost | Lightweight | Lightweight | Heavier for the larger checkpoints; `whisper-small` keeps this manageable |

## What datasets were used?

Whisper was trained on 680,000 hours of audio and matched transcripts
collected from the internet. Per the official model card, about 65%
(438,000 hours) is English audio with English transcripts, about 18%
(126,000 hours) is non-English audio paired with English transcripts
(used for translation-to-English), and the remaining 17% (117,000 hours)
is non-English audio paired with same-language transcripts. That
non-English portion spans 98 different languages. This is in contrast to
Wav2Vec2 and HuBERT, whose self-supervised pretraining uses unlabeled
audio corpora (such as LibriVox-derived LibriLight) and are then
fine-tuned on much smaller labeled sets such as the 960-hour LibriSpeech
training set.

## What are its limitations?

- **Hallucination:** because the decoder is a fluent language model, it
  can generate plausible-sounding text that was not actually spoken,
  particularly during long silences or background noise, or on non-speech
  audio segments.
- **Compute cost:** the larger Whisper checkpoints are significantly more
  expensive to run than lighter fine-tuned encoders like the base
  Wav2Vec2/HuBERT models, which matters for latency-sensitive or
  on-device use cases.
- **Language identification errors:** for short or ambiguous audio clips,
  the model can select the wrong language token and transcribe the audio
  as gibberish in that language.
- **Repetition loops:** like other autoregressive decoders, Whisper can
  occasionally get stuck repeating a phrase, especially with greedy
  decoding.
- **Weak-label noise:** despite the filtering heuristics applied to the
  680,000-hour training set, some transcript pairs remain mismatched or
  low quality, which can leave subtle biases in the model's output.

## Why this project uses Whisper

`openai/whisper-small` is small enough to run inference with on a single
GPU (or even CPU, if slowly) in the time available for this assignment,
while still reflecting the zero-shot, no-fine-tuning design that makes
Whisper interesting to evaluate directly against a held-out LibriSpeech
split. `results/report.md`, generated by this same project, shows exactly
how that zero-shot design performs in practice — WER, CER, latency
distribution, and the most common substitution errors on that split.
'''

PROJECT_FILES["paper.md"] = '''
# Paper Reference

**Title:** Robust Speech Recognition via Large-Scale Weak Supervision

**Authors:** Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman,
Christine McLeavey, Ilya Sutskever

**Organization:** OpenAI. Preprint: arXiv:2212.04356 (2022). Published as
Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever,
I. (2023). *Proceedings of the 40th International Conference on Machine
Learning*, PMLR 202:28492-28518.

## One-paragraph abstract (in our own words)

The paper studies how far speech recognition accuracy can be pushed by
scaling up *weakly labeled* training data instead of relying on
self-supervised pretraining plus small-scale fine-tuning. The authors
train a single Transformer encoder-decoder, Whisper, on 680,000 hours of
multilingual and multitask audio-transcript pairs scraped from the web,
using a unified token format that also encodes language, translation, and
timestamp tasks. Evaluated zero-shot (no fine-tuning) across a wide range
of benchmarks, Whisper's error rates are far more consistent across
out-of-distribution audio than prior fine-tuned models, approaching human
-level robustness without ever being tuned to a specific dataset.

See `research_report.md` in this project for the full 1-2 page summary
covering the problem statement, architecture, comparison to prior work,
training data, and limitations, as required by the assignment brief.
'''

PROJECT_FILES["src/__init__.py"] = r'''
"""ASR pipeline package."""
'''

PROJECT_FILES["src/config.py"] = r'''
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
'''

PROJECT_FILES["src/utils.py"] = r'''
"""
src/utils.py

Shared helpers used across the pipeline: colorized console logging,
directory setup, and JSON I/O.
"""

import json
import os
import sys

from src.config import RESULTS_DIR


class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"


def _supports_color() -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    return sys.stdout.isatty()


_COLOR = _supports_color()


def paint(text: str, color: str) -> str:
    if not _COLOR:
        return text
    return f"{color}{text}{Colors.RESET}"


# Visible width of the "[TAG]" column, computed on the plain text before
# coloring - padding an already-colored string counts the invisible ANSI
# escape bytes toward the width and misaligns tags of different lengths.
TAG_WIDTH = 11


def _log(tag: str, color: str, message: str) -> None:
    plain = f"[{tag}]".rjust(TAG_WIDTH)
    print(f"{paint(plain, color)} {message}")


_LAST_SECTION = {"title": None, "start": None}


def section(title: str) -> None:
    import time as _time

    now = _time.perf_counter()
    if _LAST_SECTION["start"] is not None:
        elapsed = now - _LAST_SECTION["start"]
        print(paint(f"  ✓ {_LAST_SECTION['title']} — done in {elapsed:.2f}s", Colors.DIM))

    width = 78
    bar = "─" * width
    print()
    print(paint(bar, Colors.CYAN))
    print(paint(f"  {title}", Colors.CYAN + Colors.BOLD))
    print(paint(bar, Colors.CYAN))

    _LAST_SECTION["title"] = title
    _LAST_SECTION["start"] = now


def ok(message: str) -> None:
    _log("OK", Colors.GREEN + Colors.BOLD, message)


def info(message: str) -> None:
    _log("INFO", Colors.BLUE + Colors.BOLD, message)


def warn(message: str) -> None:
    _log("WARN", Colors.YELLOW + Colors.BOLD, message)


def fail(message: str) -> None:
    _log("ERROR", Colors.RED + Colors.BOLD, message)


def create_directories() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ok(f"Results directory ready: {RESULTS_DIR}")


def save_json(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, default=str)
'''

PROJECT_FILES["src/text_analysis.py"] = r'''
"""
src/text_analysis.py

Text normalization and word-level error analysis. WER/CER themselves are
computed with `jiwer` (the standard library for this); this module adds
the human-readable "which words were substituted / deleted / inserted"
breakdown that jiwer doesn't expose directly, using a word-level sequence
alignment (difflib.SequenceMatcher, i.e. the same family of algorithm as
a Levenshtein/edit-distance alignment).
"""

import re
from difflib import SequenceMatcher

import jiwer


def normalize_text(text: str) -> str:
    """Upper-case, strip punctuation, collapse whitespace."""
    if not text:
        return ""
    text = text.upper()
    text = re.sub(r"[^A-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def word_error_rate(reference: str, hypothesis: str) -> float:
    reference = normalize_text(reference)
    hypothesis = normalize_text(hypothesis)
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return jiwer.wer(reference, hypothesis)


def character_error_rate(reference: str, hypothesis: str) -> float:
    reference = normalize_text(reference)
    hypothesis = normalize_text(hypothesis)
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return jiwer.cer(reference, hypothesis)


def word_level_diff(reference: str, hypothesis: str) -> dict:
    """Word-level alignment between reference and hypothesis.

    Returns substitutions as "REF -> HYP" strings, plus plain deleted /
    inserted word lists, matching the format used in results/report.md
    and results/error_analysis.json.
    """
    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()

    matcher = SequenceMatcher(a=ref_words, b=hyp_words)

    substitutions = []
    deletions = []
    insertions = []
    correct = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            correct += i2 - i1
        elif tag == "replace":
            ref_chunk = ref_words[i1:i2]
            hyp_chunk = hyp_words[j1:j2]
            length = max(len(ref_chunk), len(hyp_chunk))
            for k in range(length):
                r = ref_chunk[k] if k < len(ref_chunk) else None
                h = hyp_chunk[k] if k < len(hyp_chunk) else None
                if r is not None and h is not None:
                    substitutions.append(f"{r} -> {h}")
                elif r is not None:
                    deletions.append(r)
                elif h is not None:
                    insertions.append(h)
        elif tag == "delete":
            deletions.extend(ref_words[i1:i2])
        elif tag == "insert":
            insertions.extend(hyp_words[j1:j2])

    total_word_errors = len(substitutions) + len(deletions) + len(insertions)

    return {
        "reference_words": ref_words,
        "hypothesis_words": hyp_words,
        "correct_words": correct,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "total_word_errors": total_word_errors,
        "exact_match": ref_words == hyp_words,
    }
'''

PROJECT_FILES["src/load_model.py"] = r'''
"""
src/load_model.py

Downloads and loads the pretrained speech model plus its
processor/tokenizer from Hugging Face, wrapped in a
transformers.pipeline("automatic-speech-recognition", ...) so the same
code works for Whisper, Wav2Vec2, or HuBERT checkpoints interchangeably.
"""

import torch
from transformers import pipeline

from src.config import MODEL_NAME
from src.utils import info, ok, section


def load_asr_model():
    section("Loading Model + Processor")

    device = 0 if torch.cuda.is_available() else -1
    device_name = "GPU (cuda:0)" if device == 0 else "CPU"

    info(f"Model: {MODEL_NAME}")
    info(f"Device: {device_name}")

    asr_pipeline = pipeline(
        task="automatic-speech-recognition",
        model=MODEL_NAME,
        device=device,
    )

    ok("Model and processor/tokenizer downloaded and loaded.")
    return asr_pipeline
'''

PROJECT_FILES["src/load_data.py"] = r'''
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
'''

PROJECT_FILES["src/inference.py"] = r'''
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
'''

PROJECT_FILES["src/evaluate.py"] = r'''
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
'''

PROJECT_FILES["src/report.py"] = r'''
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
'''


# ============================================================================
# File creation / repair
# ============================================================================

def normalize_file_content(content: str) -> str:
    return textwrap.dedent(content).lstrip("\n").rstrip() + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_or_repair_file(relative_path: str, content: str) -> None:
    target = PROJECT_ROOT / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)

    expected = normalize_file_content(content)
    expected_hash = sha256_text(expected)

    if not target.exists():
        target.write_text(expected, encoding="utf-8")
        created(relative_path)
        return

    try:
        current = target.read_text(encoding="utf-8")
        current_hash = sha256_text(current)
    except Exception:
        target.write_text(expected, encoding="utf-8")
        repaired(f"{relative_path} (could not be read)")
        return

    if current_hash != expected_hash:
        target.write_text(expected, encoding="utf-8")
        repaired(f"{relative_path} (content missing/corrupted/changed)")
        return

    ok(relative_path)


def create_or_repair_project_files() -> None:
    section("Creating / Checking / Repairing Project Files")

    for relative_path, content in PROJECT_FILES.items():
        write_or_repair_file(relative_path, content)

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    ok("results/")


# ============================================================================
# Dependency installation
# ============================================================================

def install_dependencies(skip_install: bool = False, verbose: bool = False) -> None:
    section("Installing / Checking Dependencies")

    if skip_install:
        info("Skipping pip install (--skip-install was used).")
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-r", str(PROJECT_ROOT / "requirements.txt")]
        if not verbose:
            cmd.append("-q")

        env = os.environ.copy()
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"

        info("Installing packages from requirements.txt ...")

        result = subprocess.run(cmd, env=env, capture_output=not verbose, text=True)

        if result.returncode != 0:
            warn(f"pip install exited with code {result.returncode}.")
            if not verbose:
                tail = (result.stdout or "") + (result.stderr or "")
                if tail.strip():
                    print(paint(tail.strip()[-4000:], Colors.DIM))
            warn("Continuing to verify imports in case packages are already installed...")
        else:
            ok("Dependencies installed / already satisfied.")

    print()
    info("Verifying imports...")

    missing = []
    importlib.invalidate_caches()

    for package, import_name in IMPORT_CHECKS.items():
        try:
            importlib.import_module(import_name)
            ok(package)
        except Exception as error:
            fail(f"{package}: {error}")
            missing.append(package)

    if missing:
        raise RuntimeError(
            "Missing/broken dependencies: "
            + ", ".join(missing)
            + f". Try manually: {sys.executable} -m pip install -r requirements.txt"
        )


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="One-command, self-building ASR inference & evaluation pipeline.",
    )

    parser.add_argument("--samples", type=int, default=None, help="Number of test samples, e.g. --samples 50")
    parser.add_argument("--split", type=str, default=None, help='Custom HF split expression, e.g. --split "test[:30]"')
    parser.add_argument("--model", type=str, default=None, help="Hugging Face model id, e.g. facebook/wav2vec2-base-960h")
    parser.add_argument("--dataset", type=str, default=None, help="Hugging Face dataset id, e.g. openslr/librispeech_asr")
    parser.add_argument("--dataset-config", type=str, default=None, help="Dataset config name, e.g. clean")
    parser.add_argument("--skip-install", action="store_true", help="Skip the pip install step.")
    parser.add_argument("--verbose", action="store_true", help="Show full pip output instead of a quiet summary.")
    parser.add_argument("--debug", action="store_true", help="Show full tracebacks if the pipeline fails.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors in the console output.")

    return parser.parse_args()


def apply_runtime_config(args) -> None:
    if args.split:
        os.environ["ASR_DATASET_SPLIT"] = args.split
        info(f"Dataset split: {args.split}")
    elif args.samples is not None:
        if args.samples <= 0:
            raise ValueError("--samples must be greater than 0.")
        split = f"test[:{args.samples}]"
        os.environ["ASR_DATASET_SPLIT"] = split
        info(f"Sample count: {args.samples}  ->  split: {split}")
    else:
        info("Dataset split: test[:20] (default)")

    if args.model:
        os.environ["ASR_MODEL_NAME"] = args.model
        info(f"Model: {args.model}")

    if args.dataset:
        os.environ["ASR_DATASET_NAME"] = args.dataset
        info(f"Dataset: {args.dataset}")

    if args.dataset_config:
        os.environ["ASR_DATASET_CONFIG"] = args.dataset_config
        info(f"Dataset config: {args.dataset_config}")


# ============================================================================
# Pipeline
# ============================================================================

def run_project_pipeline() -> dict:
    sys.path.insert(0, str(PROJECT_ROOT))
    importlib.invalidate_caches()

    # These imports prove the generated src/ modules are actually used,
    # not just written to disk.
    from src.config import DATASET_CONFIG, DATASET_NAME, DATASET_SPLIT, MODEL_NAME, RESULTS_DIR
    from src.evaluate import evaluate
    from src.inference import run_inference
    from src.load_data import load_audio_dataset
    from src.load_model import load_asr_model
    from src.report import generate_report
    from src.utils import create_directories

    section("Automatic Speech Recognition Pipeline")
    info(f"Project root: {PROJECT_ROOT}")
    info(f"Model: {MODEL_NAME}")
    info(f"Dataset: {DATASET_NAME} ({DATASET_CONFIG})  split={DATASET_SPLIT}")
    info(f"Results directory: {RESULTS_DIR}")

    create_directories()

    pipe = load_asr_model()
    dataset = load_audio_dataset()

    detailed_df = run_inference(pipe, dataset)
    metrics = evaluate(detailed_df)
    generate_report(metrics)

    section("Project Completed Successfully")
    done(str(RESULTS_DIR / "predictions.csv"))
    done(str(RESULTS_DIR / "detailed_predictions.csv"))
    done(str(RESULTS_DIR / "error_analysis.json"))
    done(str(RESULTS_DIR / "metrics.json"))
    done(str(RESULTS_DIR / "report.md"))
    done(str(PROJECT_ROOT / "research_report.md"))
    done(str(PROJECT_ROOT / "paper.md"))

    return metrics


def print_final_summary(metrics: dict, elapsed_seconds: float) -> None:
    section("Final Results Summary")

    minutes, seconds = divmod(elapsed_seconds, 60)
    elapsed_str = f"{int(minutes)}m {seconds:.1f}s" if minutes else f"{seconds:.1f}s"

    rows = [
        ("Samples processed", str(metrics["num_samples"])),
        ("Word Error Rate (WER)", f"{metrics['word_error_rate'] * 100:.2f}%"),
        ("Character Error Rate (CER)", f"{metrics['character_error_rate'] * 100:.2f}%"),
        ("Exact match rate", f"{metrics['exact_match_rate'] * 100:.2f}%"),
        ("Avg. latency / sample", f"{metrics['average_inference_latency']:.3f}s"),
        ("Total inference time", f"{metrics['total_inference_time']:.2f}s"),
        ("Substitutions / Deletions / Insertions",
         f"{metrics['total_substitutions']} / {metrics['total_deletions']} / {metrics['total_insertions']}"),
        ("Total wall-clock time", elapsed_str),
    ]

    label_width = max(len(label) for label, _ in rows) + 1
    value_width = max(len(value) for _, value in rows) + 1

    top = "┌" + "─" * (label_width + 1) + "┬" + "─" * (value_width + 1) + "┐"
    bot = "└" + "─" * (label_width + 1) + "┴" + "─" * (value_width + 1) + "┘"

    print(paint(top, Colors.CYAN))
    for label, value in rows:
        line = "│ " + label.ljust(label_width) + "│ " + value.ljust(value_width) + "│"
        print(paint(line, Colors.CYAN))
    print(paint(bot, Colors.CYAN))


def main() -> None:
    global _COLOR

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    # Silence the raw huggingface_hub / datasets download progress bars and
    # "unauthenticated requests" notice so only this script's own colorized
    # [INFO]/[OK]/... lines show up in the terminal.
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    try:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
    except Exception:
        pass

    args = parse_args()
    if args.no_color:
        _COLOR = False

    start_time = time.perf_counter()

    banner()
    section("Self-Building ASR Assignment Runner")
    apply_runtime_config(args)

    try:
        create_or_repair_project_files()
        install_dependencies(skip_install=args.skip_install, verbose=args.verbose)
        metrics = run_project_pipeline()
        elapsed = time.perf_counter() - start_time
        print_final_summary(metrics, elapsed)
    except KeyboardInterrupt:
        print()
        fail("Interrupted by user.")
        sys.exit(130)
    except Exception as error:
        print()
        fail(f"Pipeline failed: {error}")
        if args.debug:
            raise
        section("Troubleshooting")
        info("Run again with --debug to see the full traceback.")
        sys.exit(1)


if __name__ == "__main__":
    main()
