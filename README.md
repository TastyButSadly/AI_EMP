# AI_EMP

Agentic framework for literature-guided exact-solution experiments on nonlinear PDEs.

## Status

Research MVP.

Current scope:
- `research -> plan -> execute -> review -> report`
- symbolic tools for traveling-wave reductions and finite-profile methods
- LaTeX report generation with optional PDF compilation

## Run

```bash
uv sync
uv run ai-emp solve --example fisher --output results/reports/fisher_report.tex
```

Custom equation:

```bash
uv run ai-emp solve \
  --equation "Eq(diff(u(x,t), t), diff(u(x,t), x, 2) + u(x,t)*(1-u(x,t)))" \
  --name "Custom Fisher-like PDE" \
  --output results/reports/custom_report.tex
```

## Repository

- `ai_emp/` core package
- `ai_emp/prompts/` prompt set
- `data/corpus/` local article pack
- `docs/` design notes
- `tests/` regression tests
