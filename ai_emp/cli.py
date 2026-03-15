from __future__ import annotations

import argparse
from pathlib import Path

from ai_emp.agent import SolverAgent
from ai_emp.examples import example_names, load_example
from ai_emp.latex import compile_pdf, write_report
from ai_emp.llm import OpenAIProvider
from ai_emp.parsing import parse_equation_text
from ai_emp.settings import Settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Agentic PDE report generator.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    solve_parser = subparsers.add_parser("solve", help="Solve an example or custom PDE and emit LaTeX.")
    solve_parser.add_argument("--example", choices=example_names())
    solve_parser.add_argument("--equation", help="SymPy-readable equation in zero form or as Eq(...).")
    solve_parser.add_argument("--name", default="Custom Equation")
    solve_parser.add_argument("--output", default="results/reports/solution_report.tex")
    solve_parser.add_argument("--env-file", default=".env")
    solve_parser.add_argument("--no-pdf", action="store_true", help="Write .tex only and skip PDF compilation.")

    args = parser.parse_args()

    if args.command == "solve":
        if not args.example and not args.equation:
            parser.error("Either --example or --equation must be provided.")
        if args.example and args.equation:
            parser.error("Choose either --example or --equation, not both.")

        problem = load_example(args.example) if args.example else parse_equation_text(args.equation, name=args.name)
        settings = Settings.load(args.env_file)
        agent = SolverAgent(provider=OpenAIProvider(settings))
        report = agent.run(problem)
        path = write_report(report, Path(args.output))
        verified_count = sum(1 for solution in report.state.candidate_solutions if solution.verified)
        print(f"Wrote LaTeX report to {path}")
        if not args.no_pdf:
            try:
                pdf_path, compiler = compile_pdf(path)
            except Exception as error:
                print(f"PDF compilation failed: {error}")
            else:
                if pdf_path is not None and compiler is not None:
                    print(f"Wrote PDF report to {pdf_path} via {compiler}")
                else:
                    print("PDF compilation skipped: no LaTeX compiler was found in PATH")
        print(f"Planner mode: {report.planner_mode}")
        print(f"Verified solutions: {verified_count}")
        return 0

    return 1
