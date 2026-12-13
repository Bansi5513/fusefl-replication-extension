# Replication and Extension of FuseFL

**Replication and Extension of FuseFL: Demystifying Faulty Code with LLM Step-by-Step Reasoning for Explainable Fault Localization**

Authors: Bansi Patel, Nishi Shah, Muhammad Abdul Basit Ur Rahim

## Publication

This repository accompanies the peer-reviewed paper:

> Patel, B., Shah, N., and Rahim, M. A. B. U. (2026). Replication and Extension of FuseFL: Demystifying Faulty Code with LLM Step-by-Step Reasoning for Explainable Fault Localization. In *Proceedings of the 21st International Conference on Software Technologies (ICSOFT)*, Volume 1, pages 565-572. SciTePress.

- DOI: [10.5220/0015204200004088](https://doi.org/10.5220/0015204200004088)
- Paper page: https://www.scitepress.org/Link.aspx?doi=10.5220/0015204200004088

## What This Repository Contains

This repository contains the implementation, evaluation scripts, and experimental artifacts for the replication and extension of the [FuseFL framework](https://arxiv.org/abs/2403.10507) (Widyasari et al., 2024).

We reproduce FuseFL results using GPT-3.5 and extend the evaluation to multiple open-source LLMs via the Groq API:

- Llama 3.3 70B
- Llama 3.1 8B
- Qwen3 32B
- GPT-OSS 20B

## Repository Structure

```
fusefl-replication-extension/
│
├── README.md
├── LICENSE
│
├── scripts/
│   ├── evaluate.py              # Replication pipeline: computes Top-K scores and statistics
│   ├── multi_model_runner.py    # Runs all four Groq models using the FuseFL prompt
│   ├── compare_models.py        # Generates comparison tables and charts across all models
│   └── evaluate_extended.py     # Extended evaluation with additional metrics
│
├── results/
│   ├── results_summary.txt              # Replication results (GPT-3.5 + baselines)
│   ├── multi_model_comparison.txt       # Full multi-model Top-K results
│   ├── results_extended_summary.txt     # Extended results summary
│   ├── topk_comparison.png              # Top-K bar chart (replication)
│   ├── improvement_comparison.png       # Improvement chart (replication)
│   ├── topk_extended.png                # Top-K bar chart (all models)
│   ├── improvement_extended.png
│   ├── ensemble_voting.png
│   ├── error_type_analysis.png
│   └── explanation_complexity.png
│
└── dataset/
    └── README.md                # Where the Refactory data and FuseFL files come from
```

## Setup

Requirements: Python 3.10+

Install dependencies:

```bash
pip install scipy numpy pandas matplotlib groq
```

For the Groq extension you need a free Groq API key from [console.groq.com](https://console.groq.com/). Set it as an environment variable.

Mac/Linux:

```bash
export GROQ_API_KEY="your_key_here"
```

Windows (Command Prompt):

```bash
set GROQ_API_KEY=your_key_here
```

Never commit your API key to the repository.

## How to Run

**1. Replication (GPT-3.5 results)**

```bash
python scripts/evaluate.py
```

Loads the pre-stored FuseFL result files and computes Top-K scores, Wilcoxon p-values, and Cohen's d effect sizes. No API key needed.

**2. Groq extension (run all four open-source models)**

```bash
python scripts/multi_model_runner.py
```

Requires `GROQ_API_KEY`. Runs Llama 3.3 70B, Llama 3.1 8B, Qwen3 32B, and GPT-OSS 20B with the FuseFL prompt on all 324 Refactory files.

**3. Generate comparison charts**

```bash
python scripts/compare_models.py
```

Produces the Top-K bar chart, improvement chart, and Cohen's d heatmap.

**4. Extended evaluation**

```bash
python scripts/evaluate_extended.py
```

Computes the additional metrics reported in the extended results (`results/results_extended_summary.txt`).

## Reproducibility Notes

- The replication step (`evaluate.py`) is deterministic: it reads stored result files.
- LLM outputs can vary between runs, and Groq may update or retire hosted models, so a new run of `multi_model_runner.py` may give slightly different numbers than those in `results/`. The stored files in `results/` are the ones used in the paper.

## Original FuseFL Paper

This work replicates and extends:

Widyasari, R., Ang, J. W., Nguyen, T. G., Sharma, N., & Lo, D. (2024). *Demystifying faulty code with LLM: Step-by-step reasoning for explainable fault localization.* arXiv:2403.10507

The pre-stored FuseFL prompt files and GPT-3.5 result files used as baselines are from the original FuseFL replication package.

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{patel2026fusefl,
  author    = {Patel, Bansi and Shah, Nishi and Rahim, Muhammad Abdul Basit Ur},
  title     = {Replication and Extension of {FuseFL}: Demystifying Faulty Code with {LLM} Step-by-Step Reasoning for Explainable Fault Localization},
  booktitle = {Proceedings of the 21st International Conference on Software Technologies (ICSOFT)},
  year      = {2026},
  pages     = {565--572},
  publisher = {SciTePress},
  doi       = {10.5220/0015204200004088}
}
```

## License

See the `LICENSE` file.
