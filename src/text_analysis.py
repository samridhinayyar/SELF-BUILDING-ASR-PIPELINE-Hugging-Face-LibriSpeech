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
