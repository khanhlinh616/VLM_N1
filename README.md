# Vision‑Language Models (VLM) – Topic 1

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This repository contains a **complete research pipeline** for Vision‑Language Models (VLM) focusing on **dual‑encoder (Bi‑encoder) architectures** and **contrastive learning** (InfoNCE).  It reproduces the **Topic 1** assignment from the VLM course, providing:

- Raw dataset of 40 images across 8 categories and 10 tiered queries.
- End‑to‑end training and evaluation scripts based on `openai/clip-vit-base-patch32`.
- Automatic generation of all figures, tables and JSON/CSV metrics.
- Unit tests (10) that validate preprocessing, loss computation, retrieval and coding style.

---

## Project layout
```
VLM/
├─ data/                     # Raw images, patches, metadata, queries
├─ docs/                     # Markdown reports, review Q&A
├─ notebook/                 # Fully‑executed Jupyter notebook (offline view)
├─ output/                   # Generated plots, CSV/JSON results
├─ slides/                   # Presentation HTML + image assets
├─ src/                      # Core library (datasets, models, utils, scripts)
│   ├─ __init__.py
│   ├─ topic1_dataset.py
│   ├─ topic1_clip.py
│   ├─ run_topic1_clip.py    # Runs the whole Topic 1 pipeline
│   ├─ vlm_model.py
│   ├─ vlm_utils.py
│   └─ run_vlm_experiment.py
├─ tests/                    # PyTest unit tests
├─ requirements.txt          # Python dependencies
└─ README.md                 # This file
```

---

## Quick start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify data integrity (downloads if needed)
python -m src.topic1_dataset

# 3. Run the full Topic 1 experiment (training + evaluation + plots)
python -m src.run_topic1_clip

# 4. Run the test suite
pytest -v tests/test_vlm.py
```
All generated figures are saved under `output/topic1/` and can be inspected directly.

---

## Highlights (from the latest run)
| Metric | Value |
|---|---|
| Embedding dimension | 512 |
| Logit scale (`logit_scale`) | 100.0 |
| InfoNCE loss (correct pairing) | 0.0074 |
| Zero‑shot accuracy (prompt 1) | 100 % |
| Text‑to‑Image R@1 / R@5 | 70 % / 100 % |
| Image‑to‑Text R@1 / R@5 | 37.5 % / 97.5 % |

The repository also includes an **extension** for generative LVLM experiments (see `src/run_vlm_experiment.py` and the `output/vlm_benchmark_results.csv` file).

---

## References
1. Radford *et al.* (2021) – *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*, ICML.
2. Vaswani *et al.* (2017) – *Attention Is All You Need*, NIPS.
3. Dosovitskiy *et al.* (2020) – *An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale (ViT)*, ICLR.
4. Jia *et al.* (2021) – *Scaling Up Visual and Vision‑Language Representation Learning With Noisy Text Supervision (ALIGN)*, ICML.
5. Liu *et al.* (2023) – *Visual Instruction Tuning (LLaVA)*, NeurIPS.
6. Alayrac *et al.* (2022) – *Flamingo: a Visual Language Model for Few‑Shot Learning*, NeurIPS.
7. Li *et al.* (2023) – *BLIP‑2: Bootstrapping Language‑Image Pre‑training with Frozen Image Encoders and Large Language Models*, ICML.
8. Li *et al.* (2023) – *Evaluating Object Hallucination in Large Vision‑Language Models (POPE)*, EMNLP.
9. Bai *et al.* (2023) – *Qwen‑VL: A Versatile Vision‑Language Model for Understanding, Localization, Text Reading, and Beyond*, arXiv.
10. Wang *et al.* (2024) – *Qwen2‑VL: To See the World More Clearly*, arXiv.

---

*All figures, tables and metrics are generated directly from the source code; no synthetic numbers have been introduced.*
