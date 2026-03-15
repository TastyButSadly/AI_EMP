from __future__ import annotations

from pathlib import Path

from ai_emp.agent import SolverAgent
from ai_emp.examples import load_example
from ai_emp.latex import write_report


def test_fisher_report_generation(tmp_path: Path) -> None:
    problem = load_example("fisher")
    agent = SolverAgent(provider=None)

    report = agent.run(problem)

    assert report.planner_mode.startswith("fallback")
    assert report.state.candidate_solutions
    assert any(solution.verified for solution in report.state.candidate_solutions)

    output_path = tmp_path / "fisher_report.tex"
    write_report(report, output_path)

    content = output_path.read_text(encoding="utf-8")
    assert output_path.exists()
    assert r"\section*{Problem}" in content
    assert r"\section*{Selected Result}" in content
    assert "Fisher/KPP Equation" in content
    assert r"\section*{Derivation of the Selected Solution}" in content
    assert "Logistic-Function Method" in content
    main_body = content.split(r"\appendix", 1)[0]
    assert "Derivative(" not in main_body
    assert "**" not in main_body
