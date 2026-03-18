# AI_EMP

Literature-guided exact-solution stack for nonlinear PDEs in a narrow Kudryashov-style scope:
scalar `u(x,t)` equations that admit a traveling-wave reduction

$$
u(x,t) = U(z), \qquad z = x - ct.
$$

The system is agentic only at the orchestration layer.
All algebraic transformations, branch solving, and exact verification are deterministic.

## Scope

Current executable scope:
- scalar PDEs in `(x,t)`
- traveling-wave reduction only
- exact-solution families:
  - modified Kudryashov logistic
  - general Riccati
  - tanh / sech²
- ranked executable method candidates grounded in typed local knowledge records
- deterministic attempt scoring after each verified attempt
- family consolidation after exact verification
- LaTeX and PDF report generation
- local typed knowledge pack for retrieval-guided planning

Out of scope in the current implementation:
- general similarity reductions
- general forced / nonhomogeneous PDEs
- Jacobi-elliptic, exp-function, rational-function, and other wider exact-solution families
- free-form symbolic reasoning by the LLM

## Runtime Model

The runtime loop is implemented as a `LangGraph StateGraph`:

`research -> prepare_attempt -> select_strategy -> decide_step -> execute_step -> decide_step -> finalize_attempt -> review -> retry/report`

Runtime details:
- `LangGraph` controls node transitions and retry/report branching
- static runtime dependencies are passed through `context_schema`, not stored in graph state
- the checkpointer is a local `SQLite`-backed `LangGraph` saver stored at `results/langgraph/checkpoints.sqlite`
- the checkpointer stores only lightweight graph state such as `run_id`, attempt counters, and routing flags
- heavy symbolic state is stored outside the graph in a runtime session store under `results/runtime_sessions/`
- solver memory is split into global search memory and attempt-local workspaces
- retries start a fresh attempt workspace while preserving global evidence and summaries of prior failed attempts
- when the LLM is enabled, the graph uses a native `assistant -> one tool call -> updated state -> next decision` loop
- the runtime is LLM-only at the orchestration layer; if the LLM call fails, the run fails explicitly
- tool-selection steps carry explicit evidence lines derived from equation features, ranked method candidates, and typed knowledge records

LLM roles:
- `research`: summarize the local corpus and structural equation features
- `method selector`: choose the initial attempt strategy and preferred executable family
- `tool controller`: choose the next deterministic tool call inside the current attempt
- `critic`: accept or reject the current attempt after verification

The LLM is allowed to:
- summarize the local typed knowledge pack
- choose among executable method families
- critique incomplete or weak runs
- write prose summaries

The LLM is not allowed to:
- invent algebraic manipulations
- claim exactness without deterministic verification
- choose a method family that does not exist in the executable registry

## Mathematical Pipeline

For a supported PDE written in zero form
$$
F\bigl(x,t,u,u_x,u_t,u_{xx},u_{xxx},\dots\bigr)=0,
$$
the deterministic core does the following.

1. Structural inspection
$$
\text{extract derivative orders, nonlinear degree, and equation-class heuristics}
$$

2. Traveling-wave reduction
$$
u(x,t)=U(z), \qquad z=x-ct
$$
which converts the PDE to an ODE
$$
G\bigl(z,U,U',U'',U''',\dots;c\bigr)=0.
$$

3. Dominant-balance degree selection

The solver estimates the polynomial degree `N` in the auxiliary profile by balancing the dominant derivative term against the dominant nonlinear term in the reduced ODE.

Typical examples:
- Fisher/KPP-type reaction-diffusion:
  $$
  U'' \sim U^2 \Rightarrow N=2
  $$
- KdV-type dispersive balance:
  $$
  U''' \sim U U' \Rightarrow N=2
  $$
- mKdV-type balance:
  $$
  U''' \sim U^2 U' \Rightarrow \text{degree is recomputed, not reused from KdV}
  $$

4. Auxiliary-profile ansatz

The solver chooses one executable simplest-equation family and writes
$$
U(z)=A_0 + A_1 P(z) + A_2 P(z)^2 + \dots + A_N P(z)^N,
$$
where `P(z)` is an auxiliary profile satisfying a first-order differential law.

5. Algebraic reduction

The ansatz is substituted into the reduced ODE.
After repeated differentiation using the auxiliary law, the result is collected as a polynomial in the profile variable.
Each coefficient is set to zero, producing a finite algebraic compatibility system for:
- ansatz coefficients `A_i`
- profile parameters
- wave speed `c`

6. Branch recovery

Every algebraic branch returned by the symbolic solver is retained.
Branches are marked as:
- trivial
- stationary
- sign-changing
- unresolved-parameter
- nontrivial exact branch

7. Exact verification

Verification is two-level:
- diagnostic:
  $$
  R_{ODE} = G(U,U',U'',\dots)
  $$
- acceptance:
  $$
  R_{PDE} = F\bigl(x,t,u,u_x,u_t,\dots\bigr)
  $$

Only a branch with
$$
R_{PDE}=0
$$
is accepted as an exact solution branch.

8. Family consolidation

Verified nontrivial branches are clustered by exact symbolic equivalence.
The report presents unique exact families, not raw duplicated rewrites.

## Executable Tools

### `inspect_equation`

Purpose:
- detect derivative orders
- estimate polynomial degree in `u`
- classify the equation heuristically as reaction-diffusion / Burgers-like / KdV-like / mKdV-like / Newell-Whitehead-like

Mathematical role:
- this is the structural preconditioner for method selection
- it does not solve anything

Main output:
- equation features used by retrieval, tool selection, and reporting

### `search_method_guidance`

Purpose:
- retrieve a typed knowledge packet from the local corpus using equation features plus query text

Mathematical role:
- literature-grounded selection of an already implemented family
- no symbolic manipulation happens here

Main output:
- typed knowledge records containing applicable playbooks, equation-family guidance, review rules, benchmark cases, and evidence lines

### `list_method_profiles`

Purpose:
- expose the executable method registry

Mathematical role:
- defines the admissible family set for the planner
- prevents the LLM from choosing nonexistent methods

Current families:
- `modified_kudryashov_logistic`
- `general_riccati`
- `tanh_sech2`

### `propose_method_candidates`

Purpose:
- rank executable method families before committing to a profile solver

Mathematical role:
- connect equation features and retrieved knowledge records to an executable family choice
- provide evidence-backed method ordering instead of a blind first profile call

Main output:
- scored method candidates
- support reasons from class overlap, wave behavior, and corpus evidence

### `reduce_traveling_wave`

Purpose:
- perform the substitution
  $$
  u(x,t)=U(x-ct)
  $$

Mathematical role:
- convert the PDE to an autonomous ODE in `U(z)` when the equation fits the current scope

Example:
for Fisher/KPP
$$
u_t-u_{xx}-u+u^2=0
$$
the reduction yields
$$
-cU' - U'' - U + U^2 = 0.
$$

### `balance_profile_method`

Purpose:
- estimate the degree window for the polynomial ansatz

Mathematical role:
- avoid a hardcoded universal degree
- make the ansatz size follow the reduced equation

Output:
- recommended degree
- degree window
- balance rationale recorded in state and in the report

### `run_profile_method`

Purpose:
- execute one exact-solution family on the reduced ODE

Mathematical role:
- build
  $$
  U(z)=\sum_{k=0}^{N} A_k P(z)^k
  $$
  for the selected profile `P(z)`
- substitute into the reduced ODE
- solve the induced algebraic system
- reconstruct branches in canonical reduced and field form

Supported families:

1. `modified_kudryashov_logistic`
   $$
   Q_z = \alpha Q(1-Q), \qquad
   Q(z)=\frac{1}{1+e^{-\alpha z}}
   $$
   Best suited for bounded monotone front profiles.

2. `general_riccati`
   $$
   R_z = r_0 + r_1 R + r_2 R^2
   $$
   Canonical closed form is represented through a tanh branch when the discriminant is real.
   Best suited for Burgers-like convective-diffusive balances and some mixed traveling-wave reductions.

3. `tanh_sech2`
   $$
   Y_z = \alpha(1-Y^2), \qquad
   Y(z)=\tanh(\alpha z)
   $$
   Best suited for solitary-wave / dispersive balances such as KdV and mKdV.

### `verify_solutions`

Purpose:
- compute `R_ODE`
- compute `R_PDE`
- discard trivial branches from the exact-family layer
- consolidate exact families

Mathematical role:
- this is the proof gate
- a branch is accepted only if its residual in the original PDE is exactly zero

Post-processing:
- branch classification
- exact-family clustering
- representative-family selection for the report
- deterministic attempt scoring

### `finish`

Purpose:
- close the tool loop

Mathematical role:
- none
- orchestration helper only

## Repository Map

### Package layout

- [src/ai_emp/agent](/Users/sergei/PycharmProjects/AI_EMP/src/ai_emp/agent)
  Agent orchestration only: prompts, `LangGraph` runtime, tool registry/handlers, attempt state, scoring, and `SolverAgent`.

- [src/ai_emp/solver](/Users/sergei/PycharmProjects/AI_EMP/src/ai_emp/solver)
  Deterministic symbolic core: equation types, examples/parsing, auxiliary profiles, reduction, balance, branch solving, and exact-family consolidation.

- [src/ai_emp/knowledge](/Users/sergei/PycharmProjects/AI_EMP/src/ai_emp/knowledge)
  Local article-pack loader, normalized retrieval, method-card metadata, and offline corpus ingestion.

- [src/ai_emp/output](/Users/sergei/PycharmProjects/AI_EMP/src/ai_emp/output)
  Paper-style report rendering and PDF compilation.

- [src/ai_emp/infra](/Users/sergei/PycharmProjects/AI_EMP/src/ai_emp/infra)
  Config, project paths, and concrete LLM adapter.

- [src/ai_emp/app](/Users/sergei/PycharmProjects/AI_EMP/src/ai_emp/app)
  Use-case layer for `solve` and `ingest-corpus`.

- [src/ai_emp/cli](/Users/sergei/PycharmProjects/AI_EMP/src/ai_emp/cli)
  Thin argparse edge that dispatches into the use-case layer.

### Prompt set

- [src/ai_emp/agent/prompts](/Users/sergei/PycharmProjects/AI_EMP/src/ai_emp/agent/prompts)
  LLM instructions for research, strategy selection, tool control, review, reporting, and domain constraints.

### Corpus

- [data/corpus/manifest.json](/Users/sergei/PycharmProjects/AI_EMP/data/corpus/manifest.json)
  Typed knowledge manifest with `record_type`, `record_id`, `source_kind`, `quality_score`, and `review_status`.

- [data/corpus/notes](/Users/sergei/PycharmProjects/AI_EMP/data/corpus/notes)
  Typed runtime knowledge records grouped into `method_playbooks`, `equation_families`, `review_rules`, `benchmark_cases`, and `paper_extracts`.

### Tests

- [tests/solver/test_benchmark_suite.py](/Users/sergei/PycharmProjects/AI_EMP/tests/solver/test_benchmark_suite.py)
  Benchmark-family selection and held-out custom-equation checks.

- [tests/knowledge/test_corpus_ingest.py](/Users/sergei/PycharmProjects/AI_EMP/tests/knowledge/test_corpus_ingest.py)
  Ingestion pipeline checks.

- [tests/output/test_fisher_report.py](/Users/sergei/PycharmProjects/AI_EMP/tests/output/test_fisher_report.py)
  Regression checks for report structure, family consolidation, and PDF generation.

- [tests/architecture/test_dependency_boundaries.py](/Users/sergei/PycharmProjects/AI_EMP/tests/architecture/test_dependency_boundaries.py)
  Import-boundary regression test for `solver` and `knowledge`.

## Commands

Install:

```bash
uv sync
```

Direct module invocation inside the repo:

```bash
PYTHONPATH=src .venv/bin/python -m ai_emp solve --example fisher --no-pdf
```

Solve a benchmark:

```bash
uv run ai-emp solve --example fisher --output results/reports/fisher_report.tex
```

Solve a custom equation:

```bash
uv run ai-emp solve \
  --equation "Eq(diff(u(x,t), t), 3*diff(u(x,t), x, 2) + 2*u(x,t) - 2*u(x,t)**2)" \
  --name "Custom Equation" \
  --output results/reports/custom_report.tex
```

Ingest raw corpus files:

```bash
uv run ai-emp ingest-corpus --input-dir data/corpus/raw --output-dir data/corpus
```

Wrapper script:

```bash
bash scripts/run_pipeline.sh --example fisher
```

## Current Benchmarks

- Fisher/KPP
- scaled Fisher-like reaction-diffusion equation
- Newell-Whitehead / Allen-Cahn type equation
- Burgers-like equation
- KdV
- mKdV

## Verification Status

The current implementation is organized around deterministic math tools with regression coverage.

Recent checks:
- benchmark suite
- corpus ingestion
- Fisher report generation
- PDF compilation

The intended reading of a successful report is:
- the LLM helped choose and explain the method
- the symbolic core actually constructed the branch
- exactness was accepted only after original-PDE verification
