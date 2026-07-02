# ASR Evaluation Report

## Run Configuration

| Setting | Value |
|---|---|
| Model | openai/whisper-small |
| Dataset | openslr/librispeech_asr |
| Dataset config | clean |
| Dataset split | test[:20] |
| Samples processed | 20 |

## Run Environment

| Setting | Value |
|---|---|
| Python version | 3.12.13 |
| Platform | Linux-6.6.122+-x86_64-with-glibc2.35 |
| Compute device | GPU (cuda) |

## Headline Metrics

| Metric | Value |
|---|---|
| Word Error Rate (WER) | 2.71% |
| Character Error Rate (CER) | 0.71% |
| Exact match rate | 70.00% |
| Exact match count | 14 / 20 |
| Average inference latency | 1.0153 s / sample |
| Total inference time | 20.31 s |

## Latency Distribution

| Statistic | Value |
|---|---|
| Min | 0.4693 s |
| Median | 0.8272 s |
| Mean | 1.0153 s |
| P95 | 1.9171 s |
| Max | 3.3918 s |

## Error Breakdown

| Error type | Count |
|---|---|
| Substitutions | 7 |
| Deletions | 4 |
| Insertions | 1 |
| Total word errors | 12 |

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

| Reference -> Prediction | Occurrences |
|---|---|
| FORWARDED -> VOTED | 1 |
| BEFORE -> FOR | 1 |
| RAOUL -> RAO | 1 |
| MASTER -> MASTERS | 1 |
| TO -> TODAY | 1 |
| TO -> TOMORROW | 1 |
| MOONBEAMS -> MOON | 1 |

## Worst Performing Samples

The samples below had the highest per-sample WER, and are the best place
to start when auditing model mistakes.

| Audio ID | WER | Ground Truth | Prediction |
|---|---|---|---|
| 6930-75918-0015 | 0.16 | THUS IT IS THAT THE HONOR OF THREE IS SAVED OUR COUNTRY'S OUR MASTER'S AND OUR OWN | THUS, IT IS THAT THE HONOR OF THREE IS SAVED, OUR COUNTRY, OUR MASTERS, AND OUR OWN. |
| 6930-75918-0016 | 0.14 | YES I NEED REPOSE MANY THINGS HAVE AGITATED ME TO DAY BOTH IN MIND AND BODY WHEN YOU RETURN TO MORROW I SHALL NO LONGER BE THE SAME MAN | YES, I NEED REPOSE. MANY THINGS HAVE AGITATED ME TODAY, BOTH IN MIND AND BODY. WHEN YOU RETURN TOMORROW, I SHALL NO LONGER BE THE SAME MAN. |
| 6930-75918-0019 | 0.06 | UPON THE LARGE SQUARE IN FRONT OF THE HOTEL THE SHADOWS OF THE TENTS INTERSECTED BY THE GOLDEN MOONBEAMS FORMED AS IT WERE A HUGE MOSAIC OF JET AND YELLOW FLAGSTONES | UPON THE LARGE SQUARE IN FRONT OF THE HOTEL, THE SHADOWS OF THE TENTS INTERSECTED BY THE GOLDEN MOON BEAMS FORMED AS IT WERE A HUGE MOSAIC OF JET AND YELLOW FLAGSTONES. |
| 6930-75918-0004 | 0.03 | SHE TAUGHT HER DAUGHTER THEN BY HER OWN AFFECTION FOR IT THAT LOVE FOR A COUNTRY WHERE THEY HAD BOTH BEEN HOSPITABLY RECEIVED AND WHERE A BRILLIANT FUTURE OPENED BEFORE THEM | SHE TAUGHT HER DAUGHTER, THEN, BY HER OWN AFFECTION FOR IT, THAT LOVE FOR A COUNTRY WHERE THEY HAD BOTH BEEN HOSPITABLY RECEIVED AND WHERE A BRILLIANT FUTURE OPENED FOR THEM. |
| 6930-75918-0014 | 0.02 | BUT CONTINUED RAOUL NOT INTERRUPTED BY THIS MOVEMENT OF HIS FRIEND HEAVEN BE PRAISED THE FRENCH WHO ARE PRONOUNCED TO BE THOUGHTLESS AND INDISCREET RECKLESS EVEN ARE CAPABLE OF BRINGING A CALM AND SOUND JUDGMENT TO BEAR ON MATTERS OF SUCH HIGH IMPORTANCE | BUT, CONTINUED RAO, NOT INTERRUPTED BY THIS MOVEMENT OF HIS FRIEND, HEAVEN BE PRAISED, THE FRENCH, WHO ARE PRONOUNCED TO BE THOUGHTLESS AND INDISCREET, RECKLESS EVEN, ARE CAPABLE OF BRINGING A CALM AND SOUND JUDGMENT TO BEAR ON MATTERS OF SUCH HIGH IMPORTANCE. |

## Best Performing Samples

The samples below had the lowest per-sample WER, useful as a sanity
check that the pipeline (model, decoding, normalization) is working
correctly end to end.

| Audio ID | WER | Ground Truth | Prediction |
|---|---|---|---|
| 6930-75918-0000 | 0.00 | CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS | CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS. |
| 6930-75918-0002 | 0.00 | CONGRATULATIONS WERE POURED IN UPON THE PRINCESS EVERYWHERE DURING HER JOURNEY | CONGRATULATIONS WERE POURED IN UPON THE PRINCESS EVERYWHERE DURING HER JOURNEY. |
| 6930-75918-0003 | 0.00 | FROM THE RESPECT PAID HER ON ALL SIDES SHE SEEMED LIKE A QUEEN AND FROM THE ADORATION WITH WHICH SHE WAS TREATED BY TWO OR THREE SHE APPEARED AN OBJECT OF WORSHIP THE QUEEN MOTHER GAVE THE FRENCH THE MOST AFFECTIONATE RECEPTION FRANCE WAS HER NATIVE COUNTRY AND SHE HAD SUFFERED TOO MUCH UNHAPPINESS IN ENGLAND FOR ENGLAND TO HAVE MADE HER FORGET FRANCE | FROM THE RESPECT PAID HER ON ALL SIDES, SHE SEEMED LIKE A QUEEN, AND FROM THE ADORATION WITH WHICH SHE WAS TREATED BY TWO OR THREE, SHE APPEARED AN OBJECT OF WORSHIP. THE QUEEN MOTHER GAVE THE FRENCH THE MOST AFFECTIONATE RECEPTION. FRANCE WAS HER NATIVE COUNTRY, AND SHE HAD SUFFERED TOO MUCH UNHAPPINESS IN ENGLAND FOR ENGLAND TO HAVE MADE HER FORGET FRANCE. |
| 6930-75918-0005 | 0.00 | THE COUNT HAD THROWN HIMSELF BACK ON HIS SEAT LEANING HIS SHOULDERS AGAINST THE PARTITION OF THE TENT AND REMAINED THUS HIS FACE BURIED IN HIS HANDS WITH HEAVING CHEST AND RESTLESS LIMBS | THE COUNT HAD THROWN HIMSELF BACK ON HIS SEAT, LEANING HIS SHOULDERS AGAINST THE PARTITION OF THE TENT AND REMAINED THUS, HIS FACE BURIED IN HIS HANDS WITH HEAVING CHEST AND RESTLESS LIMBS. |
| 6930-75918-0007 | 0.00 | YOU WILL BE FRANK WITH ME I ALWAYS AM | YOU WILL BE FRANK WITH ME. I ALWAYS AM |

## Detailed Outputs

Full per-sample results are available in:

- `results/predictions.csv` - audio_id, ground_truth, prediction
- `results/detailed_predictions.csv` - full per-sample breakdown
- `results/error_analysis.json` - word-level substitutions / deletions / insertions per sample

## Conclusion

This report was generated automatically by `python run.py`, using
openai/whisper-small on 20 samples from openslr/librispeech_asr
(test[:20]), running on GPU (cuda).
