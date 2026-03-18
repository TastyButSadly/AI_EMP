# Corpus Strategy

## Recommendation

For the first iteration, use a local typed knowledge pack as the primary research source and keep web search as an optional discovery channel.

## Why

- Exact-solution workflows need reproducibility more than freshness.
- PDF parsing quality is uneven; typed JSON knowledge records are better for the agent than raw PDFs.
- Planner and reviewer prompts work better against a stable, structured corpus than against noisy live search results.

## Practical layout

- `data/corpus/raw/`: source PDFs, HTML, markdown, or text dumps.
- `data/corpus/notes/method_playbooks/`: executable-family playbooks with applicability, contraindications, steps, and verification checks.
- `data/corpus/notes/equation_families/`: family-level guidance for Fisher-like, Burgers-like, KdV-like, and related structures.
- `data/corpus/notes/review_rules/`: verification, branch-consolidation, and balance-justification rules.
- `data/corpus/notes/benchmark_cases/`: canonical benchmark expectations by supported equation family.
- `data/corpus/notes/paper_extracts/`: intermediate ingest artifacts; not used directly by runtime retrieval.
- `data/corpus/manifest.json`: typed metadata with `record_type`, `record_id`, `source_kind`, `quality_score`, and `review_status`.

## Operating modes

- `solve mode`: use only approved runtime records from the local corpus.
- `discover mode`: ingest raw papers into `paper_extracts/`, normalize candidate runtime records, validate them, and only then expose approved records to the agent.

## Code ownership

- Runtime retrieval lives in `src/ai_emp/knowledge/corpus.py`.
- Offline normalization lives in `src/ai_emp/knowledge/ingest.py`.
- Agent prompts that consume the corpus live in `src/ai_emp/agent/prompts/`.
