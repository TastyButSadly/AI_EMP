from __future__ import annotations

from pathlib import Path

from ai_emp.agent.service import SolverAgent
from ai_emp.agent.state import PlanStep, SolutionPlan, SolverReport
from ai_emp.output.latex import compile_pdf, write_report
from ai_emp.solver.examples import load_example
from ai_emp.solver.families import build_solution_families
from tests.fakes.fake_provider import ScriptedProvider


def test_fisher_report_generation(tmp_path: Path) -> None:
    problem = load_example("fisher")
    agent = SolverAgent(provider=ScriptedProvider())

    report = agent.run(problem)
    verified = [solution for solution in report.state.candidate_solutions if solution.verified and solution.branch_type == "nontrivial"]
    families = report.state.solution_families

    assert report.planner_mode == "llm_tool_graph"
    assert report.state.method_candidates
    assert report.state.method_candidates[0].method_id == "modified_kudryashov_logistic"
    assert report.state.attempt_scores
    assert report.state.attempt_scores[-1].verdict in {"promising", "strong"}
    assert len(report.state.candidate_solutions) == 5
    assert len(verified) == 3
    assert len(families) == 3
    assert all(family.auxiliary_profile_kind == "modified_kudryashov_logistic" for family in families)
    assert families[0].is_stationary is False
    assert families[0].front_like_status == "proven"
    assert any(family.is_stationary for family in families)
    assert any("front-like exact branch" in family.family_notes for family in families)

    output_path = tmp_path / "fisher_report.tex"
    write_report(report, output_path)

    content = output_path.read_text(encoding="utf-8")
    assert output_path.exists()
    assert r"\section*{Problem}" in content
    assert r"\section*{Solution Artifact}" in content
    assert r"\section*{Audit Artifact}" in content
    assert r"\section*{Method Selection}" in content
    assert r"\section*{Attempt Score}" in content
    assert r"\section*{Branch Table}" in content
    assert r"\section*{Selected Exact Family}" in content
    assert r"\section*{Derivation of the Selected Solution}" in content
    assert r"\section*{Workflow Summary}" in content
    assert r"\section*{Consulted Knowledge}" in content
    assert "Ranked method candidates" in content
    assert "Modified Kudryashov Logistic Method" in content
    assert "Applicable Playbooks" in content
    assert "Review Constraints" in content
    assert "Relevant Benchmark Cases" in content
    assert "Initial method hypothesis" in content
    assert "Dominant balance" in content
    assert "R_{PDE}" in content
    assert "R_{ODE}" in content
    assert "Auxiliary equation: $" in content
    main_body = content.split(r"\appendix", 1)[0]
    assert "traveling-wave reduction and a finite-profile ansatz family" in main_body
    assert "Derivative(" not in main_body
    assert "**" not in main_body
    assert "| Method |" not in content
    assert r"\textbackslash{}\[" not in content
    assert r"\section*{Plan History}" not in main_body
    assert r"\section*{Review History}" not in main_body
    assert r"\section*{Machine Trace}" not in main_body
    assert "Q(z)" in content
    assert "U(z)" in content
    assert "u(x,t)" in content

    pdf_path, compiler = compile_pdf(output_path)
    if compiler is not None and pdf_path is not None:
        assert pdf_path.exists()


def test_fisher_family_ids_are_stable_under_raw_branch_reordering() -> None:
    problem = load_example("fisher")
    report = SolverAgent(provider=ScriptedProvider()).run(problem)
    verified = [solution for solution in report.state.candidate_solutions if solution.verified and solution.branch_type == "nontrivial"]

    families_forward = build_solution_families(problem, verified)
    families_reverse = build_solution_families(problem, list(reversed(verified)))

    assert [family.family_id for family in families_forward] == [family.family_id for family in families_reverse]
    assert [family.representative_solution_id for family in families_forward] == [
        family.representative_solution_id for family in families_reverse
    ]


def test_agent_requires_llm_provider() -> None:
    problem = load_example("fisher")
    try:
        SolverAgent(provider=None).run(problem)
    except RuntimeError as error:
        assert "LLM provider is required" in str(error)
    else:
        raise AssertionError("SolverAgent should require an LLM provider.")


def test_report_generation_sanitizes_reasoning_markdown_and_display_math(tmp_path: Path) -> None:
    base_report = SolverAgent(provider=ScriptedProvider()).run(load_example("fisher"))
    base_plan = base_report.state.plans[-1]
    noisy_step = PlanStep(
        title=base_plan.steps[0].title,
        tool_name=base_plan.steps[0].tool_name,
        arguments=base_plan.steps[0].arguments,
        rationale=(
            "<think>internal reasoning</think>\n"
            "## Step Summary\n"
            "Use `reduce_traveling_wave` before balance. $$u(x,t)=U(x-ct)$$"
        ),
        success_signal=base_plan.steps[0].success_signal,
        evidence=base_plan.steps[0].evidence,
    )
    base_report.state.plans[-1] = SolutionPlan(
        objective=base_plan.objective,
        steps=(noisy_step, *base_plan.steps[1:]),
        stop_condition=base_plan.stop_condition,
    )
    report = SolverReport(
        state=base_report.state,
        planner_mode=base_report.planner_mode,
        llm_summary=(
            "<think>internal reasoning</think>\n"
            "## Summary\n\n"
            "The solver used `tanh_sech2`. $$u(x,t)=U(x-ct)$$"
        ),
    )

    output_path = tmp_path / "sanitized_report.tex"
    write_report(report, output_path)

    content = output_path.read_text(encoding="utf-8")

    assert "<think>" not in content
    assert "```" not in content
    assert "$$" not in content
    assert r"\#\#" not in content
    assert "reduce\\_traveling\\_wave" in content
    assert "$u(x,t)=U(x-ct)$" in content


def test_report_summary_falls_back_when_llm_restates_equation(tmp_path: Path) -> None:
    class FormulaLeakingProvider(ScriptedProvider):
        def parse_structured_json(
            self,
            *,
            messages: list[dict[str, object]],
            schema_name: str,
            schema: dict[str, object],
        ) -> dict[str, object] | None:
            if schema_name == "report_summary":
                return {
                    "literature_context": "The PDE can be written as u_t + u_xx = 0 in a simplified form.",
                    "initial_hypothesis": "Start from the top-ranked family.",
                    "raw_vs_unique_verification": "Raw verified branches collapse into unique families.",
                    "original_pde_verification": "Accepted branches satisfy R_PDE=0.",
                    "limitations": "The result is not a general PDE solution.",
                }
            return ScriptedProvider.parse_structured_json(
                self,
                messages=messages,
                schema_name=schema_name,
                schema=schema,
            )

    report = SolverAgent(provider=FormulaLeakingProvider()).run(load_example("fisher"))
    output_path = tmp_path / "deterministic_summary_report.tex"
    write_report(report, output_path)

    content = output_path.read_text(encoding="utf-8")

    assert "u_t + u_xx = 0" not in content
    assert "The equation was profiled as classes=" in content
