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
