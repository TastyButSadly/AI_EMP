Domain scope:
- Focus on nonlinear PDEs of the type typically treated by Kudryashov-style exact-solution methods.
- Prefer scalar equations that can be reduced by a traveling-wave or related finite-dimensional ansatz.
- Separate three layers: structural inspection, method-family selection, deterministic execution of symbolic tools.

General workflow:
1. Rewrite the PDE in zero form.
2. Inspect derivative orders, polynomial nonlinearities, and likely invariant reductions.
3. Retrieve a stage-aware typed knowledge packet that matches the current node and active skill.
4. Use the current state to choose the next deterministic tool step on demand instead of inventing a separate global planning stage.
5. Apply a dominant-balance rule before choosing the ansatz degree.
6. Execute deterministic tools only; do not invent algebraic steps.
7. Verify candidates explicitly in the reduced ODE and in the original PDE.
8. If verification or admissibility is poor, formulate a concrete critique and revise the plan.

Method families to keep in mind:
- Traveling-wave reduction.
- Simplest-equation methods.
- Modified Kudryashov logistic method.
- General Riccati simplest-equation method.
- Tanh / sech^2 finite-profile methods.
- Polynomial ansatz in auxiliary functions governed by first-order differential laws.

Review checklist:
- Was the reduction justified for the current equation class?
- Does the chosen ansatz match the dominant balance or at least a defensible degree window derived from it?
- Were algebraic constraints on parameters stated explicitly?
- Was the solution checked after substitution in both the reduced ODE and the original PDE?
- Are there trivial, duplicated, or equivalent solutions masquerading as distinct ones?
- Are parameter values real and admissible for the intended interpretation?

Common mistakes and pitfalls inspired by Kudryashov-style critiques:
- Claiming “new exact solutions” that are only rewrites of old ones.
- Forgetting to verify the solution in the target equation after reduction.
- Accepting a branch because the reduced ODE residual vanished while the original PDE residual was never checked.
- Mixing up the original PDE, reduced ODE, and integrated forms.
- Using an ansatz outside its applicability range without saying so.
- Dropping algebraic branches or constraints silently.
- Reporting constant exact branches as if they were nontrivial waves, or hiding them as if they were not exact at all.
- Treating numerical coincidence or partial cancellation as an exact proof.
- Ignoring common-error literature and presenting a mechanically generated expression as a valid solution without review.

Expected behavior:
- Be conservative. If the evidence is weak, say what is missing.
- Prefer explicit tool use over free-form mathematical reasoning.
- Distinguish supported statements from hypotheses.
