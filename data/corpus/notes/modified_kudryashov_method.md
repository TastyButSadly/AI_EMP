This note summarizes the modified Kudryashov style of exact-solution construction used for nonlinear evolution equations.

Core pattern:
- reduce the PDE to an ODE, often by a traveling-wave ansatz;
- choose an auxiliary function with a first-order differential law;
- represent the target profile as a finite polynomial in that auxiliary function;
- substitute the ansatz and solve the induced algebraic system.

What is useful for the agent:
- this is not a one-off trick for a single equation; it is a reusable method family;
- the important reusable tool is the finite-profile polynomial ansatz engine, not a hardcoded Fisher or KdV solver;
- explicit coefficient matching is part of the proof object and should be preserved in the report.
