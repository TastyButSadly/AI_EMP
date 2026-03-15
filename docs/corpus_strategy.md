# Corpus Strategy

## Recommendation

For the first iteration, use a local article pack as the primary research source and keep web search as an optional discovery channel.

## Why

- Exact-solution workflows need reproducibility more than freshness.
- PDF parsing quality is uneven; normalized notes or converted HTML/markdown are better for the agent than raw PDFs.
- Planner and reviewer prompts work better against a stable, small corpus than against noisy live search results.

## Practical layout

- `data/corpus/raw/`: source PDFs, HTML, markdown, or text dumps.
- `data/corpus/notes/`: normalized human-readable notes for the agent.
- `data/corpus/manifest.json`: metadata, links, tags, and file mapping.

## Operating modes

- `solve mode`: use only the local corpus.
- `discover mode`: search the web for new papers, review them, and then ingest them into the local corpus.
