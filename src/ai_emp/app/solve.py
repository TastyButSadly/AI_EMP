from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ai_emp.agent.service import SolverAgent
from ai_emp.agent.state import SolverReport
from ai_emp.infra.llm.openai_provider import OpenAIProvider
from ai_emp.infra.runtime_logging import configure_runtime_logging
from ai_emp.infra.settings import Settings
from ai_emp.output.latex import compile_pdf, write_report
from ai_emp.solver.types import EquationProblem


@dataclass(slots=True, frozen=True)
class SolveResult:
    report: SolverReport
    tex_path: Path
    pdf_path: Path | None
    compiler: str | None
    pdf_error: str | None
    verified_count: int


def solve_problem(
    problem: EquationProblem,
    *,
    output_path: str | Path,
    env_file: str | Path | None = ".env",
    build_pdf: bool = True,
) -> SolveResult:
    configure_runtime_logging()
    settings = Settings.load(env_file)
    agent = SolverAgent(provider=OpenAIProvider(settings))
    report = agent.run(problem)
    tex_path = write_report(report, Path(output_path))
    verified_count = sum(
        1 for solution in report.state.candidate_solutions if solution.verified and solution.branch_type == "nontrivial"
    )

    pdf_path = None
    compiler = None
    pdf_error = None
    if build_pdf:
        try:
            pdf_path, compiler = compile_pdf(tex_path)
        except Exception as error:
            pdf_error = str(error)

    return SolveResult(
        report=report,
        tex_path=tex_path,
        pdf_path=pdf_path,
        compiler=compiler,
        pdf_error=pdf_error,
        verified_count=verified_count,
    )
