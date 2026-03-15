This note encodes the generic workflow that appears repeatedly in exact-solution papers for nonlinear PDEs.

Reusable sequence:
1. put the PDE in zero form;
2. inspect nonlinear structure and derivative orders;
3. apply a reduction such as `u(x,t)=U(x-ct)` when justified;
4. choose a method family from the simplest-equation / finite-profile toolkit;
5. search a bounded degree window for admissible polynomial ansatz solutions;
6. verify and deduplicate the resulting candidates.

This sequence should appear explicitly in the planner and reviewer prompts because it structures the reasoning better than a free-form agent loop.
