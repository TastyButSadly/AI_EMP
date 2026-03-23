# Skills Strategy

## Goal

Introduce a first project-level skills layer for `AI_EMP` that follows the
public Anthropic / Agent Skills pattern:

- one directory per skill
- a `SKILL.md` file with frontmatter
- short trigger-oriented descriptions
- narrow procedural instructions
- optional resources loaded only after activation

The initial goal is not to wire skills into the `LangGraph` runtime yet. The
goal is to define the right mathematical skill boundaries first, so later
runtime integration and RAG can build on stable task patterns instead of ad hoc
prompts.

## Why Skills Are Separate From Corpus Records

The current corpus already captures several kinds of reusable knowledge:

- method playbooks
- equation-family notes
- review rules
- benchmark cases

Those records answer "what is known" about a method or family.

Skills should answer a different question:

- "how should the agent act for this task pattern"

That means a skill is a procedural wrapper around existing knowledge and tools.
It should not replace the corpus, and it should not duplicate full articles.

## Mathematical Pattern Split

Inside the current solver scope, the stable mathematical patterns are:

1. Traveling-wave triage
   Use when the equation must be classified before choosing a family.
   This is the routing skill for the whole exact-solution workflow.

2. Quadratic reaction-diffusion fronts
   Canonical examples: Fisher/KPP and scaled Fisher.
   Preferred executable family: `modified_kudryashov_logistic`.

3. Cubic reaction-diffusion fronts
   Canonical example: Newell-Whitehead / Allen-Cahn type equations.
   Preferred executable family: `tanh_sech2`.

4. Shock-like convective-diffusive traveling waves
   Canonical example: Burgers-like equations.
   Preferred executable family: `general_riccati`.

5. Dispersive solitary-wave reductions
   Canonical examples: KdV and mKdV.
   Preferred executable family: `tanh_sech2`.

6. Exactness review and family consolidation
   Cross-cutting reviewer skill used after branch generation.

This split is based on the current executable scope in
`README.md`, the available examples in `src/ai_emp/solver/examples.py`, the
profile registry in `src/ai_emp/solver/profiles.py`, and the existing corpus
records under `data/corpus/notes/`.

## First-Wave Skills

The first wave should include exactly these six project skills:

- `traveling-wave-triage`
- `quadratic-front-logistic`
- `cubic-front-tanh`
- `shock-riccati-wave`
- `dispersive-solitary-tanh`
- `exactness-review`

This is intentionally smaller than the future pattern space.

Not included yet:

- one skill per paper
- one skill per benchmark case
- ingestion skills for article-to-record normalization
- RAG-specific retrieval skills

Those should come later, after the agent can activate and use the core solving
skills reliably.

## Packaging Choice

The project skills live under:

`.agents/skills/`

This follows the cross-client Agent Skills convention and keeps the files
separate from Python package code.

Each skill directory contains:

- `SKILL.md`

For now, references stay embedded in the main skill body. If a skill becomes
too large, add `references/` or `scripts/` later rather than growing the main
prompt indefinitely.

## Runtime Integration Plan

Later integration should follow the public Agent Skills client pattern:

1. Scan `.agents/skills/` and build a lightweight catalog.
2. Expose only `name`, `description`, and `path` before activation.
3. Rank skills in a hybrid way:
   local harness pre-ranks by `EquationFeatures`, then the LLM chooses from the
   top candidates.
4. Add a tool such as `activate_skill(name)` that loads the selected
   `SKILL.md`.
5. Keep activated skills in protected context until the run ends.
6. Avoid loading multiple overlapping family skills unless the current attempt
   actually pivots.

## RAG Later

The future RAG layer should support skills, not replace them.

Recommended future relationship:

- articles and worked cases feed the corpus
- corpus retrieval feeds the selected skill
- the selected skill constrains tool choice and review behavior

That matches the intended direction of keeping article-derived knowledge in
mind, while stopping the current implementation effort at the skills layer.
