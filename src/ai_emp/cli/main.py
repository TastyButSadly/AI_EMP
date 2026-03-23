from __future__ import annotations

import argparse

from ai_emp.app.benchmark import available_literature_benchmark_cases, run_literature_benchmark
from ai_emp.app.ingest_corpus import run_corpus_ingest
from ai_emp.app.solve import solve_problem
from ai_emp.infra.runtime_logging import configure_runtime_logging, runtime_log_path
from ai_emp.solver.examples import example_names, load_example
from ai_emp.solver.parsing import parse_equation_text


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

    ingest_parser = subparsers.add_parser("ingest-corpus", help="Normalize raw article files into the local corpus pack.")
    ingest_parser.add_argument("--input-dir", required=True)
    ingest_parser.add_argument("--output-dir", default="data/corpus")
    ingest_parser.add_argument("--env-file", default=".env")

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Run the literature-backed benchmark suite from the local corpus.",
    )
    benchmark_parser.add_argument(
        "--cases",
        default="all",
        help="Comma-separated case ids or 1-based indices, for example '1,3,mkdv' or 'all'.",
    )
    benchmark_parser.add_argument("--list", action="store_true", help="List available benchmark cases and exit.")
    benchmark_parser.add_argument("--env-file", default=".env")

    args = parser.parse_args()

    if args.command == "solve":
        log_path = configure_runtime_logging(console=True)
        if not args.example and not args.equation:
            parser.error("Either --example or --equation must be provided.")
        if args.example and args.equation:
            parser.error("Choose either --example or --equation, not both.")

        problem = load_example(args.example) if args.example else parse_equation_text(args.equation, name=args.name)
        try:
            result = solve_problem(
                problem,
                output_path=args.output,
                env_file=args.env_file,
                build_pdf=not args.no_pdf,
            )
        except Exception as error:
            print(f"Solve command failed: {error}")
            print(f"Runtime log: {log_path}")
            return 1

        print(f"Wrote LaTeX report to {result.tex_path}")
        if not args.no_pdf:
            if result.pdf_error is not None:
                print(f"PDF compilation failed: {result.pdf_error}")
            elif result.pdf_path is not None and result.compiler is not None:
                print(f"Wrote PDF report to {result.pdf_path} via {result.compiler}")
            else:
                print("PDF compilation skipped: no LaTeX compiler was found in PATH")
        print(f"Planner mode: {result.report.planner_mode}")
        print(f"Verified nontrivial branches: {result.verified_count}")
        print(f"Runtime log: {runtime_log_path()}")
        return 0

    if args.command == "ingest-corpus":
        result = run_corpus_ingest(
            args.input_dir,
            output_dir=args.output_dir,
            env_file=args.env_file,
        )
        print(f"Ingested {len(result.manifest)} article note(s) into {result.output_dir}")
        return 0

    if args.command == "benchmark":
        log_path = configure_runtime_logging(console=True)
        if args.list:
            for case in available_literature_benchmark_cases():
                print(
                    f"{case.index}. {case.case_id}: expected_method={case.expected_method}; "
                    f"expected_family={case.expected_auxiliary_family}; source={case.source_title}"
                )
            return 0
        try:
            run = run_literature_benchmark(selection=args.cases, env_file=args.env_file)
        except Exception as error:
            print(f"Benchmark command failed: {error}")
            print(f"Runtime log: {log_path}")
            return 1

        for result in run.results:
            print(
                f"{result.case.index}. {result.case.case_id}: "
                f"expected={result.case.expected_method}, actual={result.actual_method or 'none'}, "
                f"accepted={str(result.accepted).lower()}, "
                f"families={result.verified_family_count}, "
                f"raw_verified_nonconstant={result.raw_verified_nonconstant_count}"
            )
        print(f"Matched accepted cases: {run.matched_cases}/{len(run.results)}")
        print(f"Runtime log: {runtime_log_path()}")
        return 0

    return 1
