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
