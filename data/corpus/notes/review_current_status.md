This note summarizes broad review-style observations about the current status of exact-solution hunting for nonlinear differential equations.

Important ideas for architecture:
- keep the method selection layer separate from the symbolic execution layer;
- prefer small universal tools over equation-specific scripts;
- maintain a literature-backed notion of applicability conditions for each method family;
- use the reviewer loop to catch overfitting of the chosen ansatz to the wrong equation class.

Engineering takeaway:
- the local article pack should act as a stable evidence base for planning and review;
- live web search is better treated as a discovery or refresh channel, not the default source during solving.
