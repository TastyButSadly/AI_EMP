# Research Notes

## Why the MVP is narrow

For a first agentic system it is better to target scalar nonlinear PDEs that admit a traveling-wave reduction and then apply a finite-profile exact-solution method. This keeps the mathematical tools deterministic while still leaving method selection to the LLM planner.

## Article-style workflow distilled from Kudryashov-style papers

1. Write the PDE in zero form.
2. Reduce it with `u(x,t)=U(z)`, `z=x-ct`.
3. Choose an auxiliary or simplest equation.
4. Expand `U(z)` as a finite polynomial in the auxiliary profile.
5. Substitute, collect coefficients, and solve the induced algebraic system.
6. Reconstruct the closed-form solution and verify it in the original PDE.

## Suggested first method family

- Logistic-function / modified Kudryashov method for Fisher/KPP-like fronts.
- Tanh simplest-equation method for KdV-like solitary waves.

## Adjacent agentic research pattern

- The AI Scientist: [arXiv:2408.06292](https://arxiv.org/abs/2408.06292)
- ChatCite: [arXiv:2409.05556](https://arxiv.org/abs/2409.05556)

## Open-access method source used for the MVP corpus

- Modified Kudryashov method overview: [PMC article](https://pmc.ncbi.nlm.nih.gov/articles/PMC4899366/)
