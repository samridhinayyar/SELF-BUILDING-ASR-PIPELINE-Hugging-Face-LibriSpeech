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
