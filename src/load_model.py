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
