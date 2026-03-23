# AI_EMP

AI_EMP is a small Python project for exact traveling-wave solutions of nonlinear PDEs.
It combines deterministic symbolic routines with a lightweight agent layer for method selection, review, and reporting.

## Scope

- scalar PDEs in `x, t`
- traveling-wave reduction only
- implemented families:
  - `modified_kudryashov_logistic`
  - `general_riccati`
  - `tanh_sech2`
- local knowledge corpus for retrieval-guided planning
- LaTeX/PDF report output

## Requirements

- Python 3.12+

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Commands

Run the CLI:

```bash
ai-emp --help
```

Ingest corpus files:

```bash
ai-emp ingest-corpus --input-dir data/corpus/raw --output-dir data/corpus
```

Run the example pipeline:

```bash
bash scripts/run_pipeline.sh --example fisher
```

## Project Layout

- `src/ai_emp/solver/`: deterministic math pipeline
- `src/ai_emp/agent/`: orchestration, prompts, and runtime graph
- `src/ai_emp/knowledge/`: local corpus loading and ingestion
- `src/ai_emp/output/`: report artifacts
- `data/corpus/`: curated notes and manifest
- `tests/`: automated checks
