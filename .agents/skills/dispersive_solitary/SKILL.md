# Dispersive Solitary Playbook

Use this skill for KdV-like and mKdV-like third-order dispersive solitary
wave reductions.

Preferred family:

- `tanh_sech2`

Execution expectations:

- confirm a third-order dispersive structure
- recompute balance per equation; do not reuse KdV balance for mKdV blindly
- accept only exactly verified nontrivial solitary-wave branches
- keep constant exact branches in audit, but do not treat them as solitary-wave success
