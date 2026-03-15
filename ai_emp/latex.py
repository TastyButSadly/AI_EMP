from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

from sympy import latex

from ai_emp.types import ExactSolution, SolverReport, StepRecord


def write_report(report: SolverReport, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(report), encoding="utf-8")
    return path


def render_report(report: SolverReport) -> str:
    state = report.state
    primary_solution = _select_primary_solution(report)
    alternative_solutions = [solution for solution in state.candidate_solutions if solution is not primary_solution]

    lines = [
        r"\documentclass[12pt]{article}",
        r"\usepackage[margin=1in]{geometry}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage{hyperref}",
        r"\begin{document}",
        rf"\title{{{_escape(state.problem.name)} Solution Report}}",
        rf"\author{{AI\_EMP}}",
        r"\date{}",
        r"\maketitle",
        r"\section*{Problem}",
        _escape(state.problem.description or "Equation loaded into the agent."),
        r"\[",
        latex(state.problem.equation) + r" = 0",
        r"\]",
        r"\section*{Agent Mode}",
        _escape(f"Planner mode: {report.planner_mode}."),
    ]

    if primary_solution is not None:
        lines.extend(_render_primary_result(report, primary_solution))

    if state.research_summary:
        lines.extend((r"\section*{Research Summary}", _escape(state.research_summary)))

    if state.plans:
        lines.append(r"\section*{Plan History}")
        for index, plan in enumerate(state.plans, start=1):
            lines.append(rf"\subsection*{{Plan Iteration {index}}}")
            lines.append(_escape(plan.objective))
            lines.append(r"\begin{enumerate}")
            for step in plan.steps:
                lines.append(
                    rf"\item \textbf{{{_escape(step.title)}}}. "
                    rf"Tool: \texttt{{{_escape(step.tool_name)}}}. "
                    rf"Rationale: {_escape(step.rationale)}. "
                    rf"Success signal: {_escape(step.success_signal)}."
                )
            lines.append(r"\end{enumerate}")
            lines.append(_escape(f"Stop condition: {plan.stop_condition}"))

    if state.reviews:
        lines.append(r"\section*{Review History}")
        lines.append(r"\begin{enumerate}")
        for review in state.reviews:
            lines.append(rf"\item accepted={str(review.accepted).lower()}: {_escape(review.critique)}")
            if review.issues:
                lines.append(r"\begin{itemize}")
                for item in review.issues:
                    lines.append(rf"\item {_escape(item)}")
                lines.append(r"\end{itemize}")
        lines.append(r"\end{enumerate}")

    if report.llm_summary:
        lines.extend((r"\section*{Workflow Summary}", _escape(report.llm_summary)))

    if state.reduction is not None:
        lines.append(r"\section*{Reduction Steps}")
        lines.extend(_render_steps(state.reduction.steps))

    lines.append(r"\section*{Derivation of the Selected Solution}")
    if primary_solution is not None:
        lines.extend(_render_solution_derivation(primary_solution))
    else:
        lines.append("No verified solution is available yet.")

    if alternative_solutions:
        lines.append(r"\section*{Alternative Candidate Solutions}")
        for index, solution in enumerate(alternative_solutions, start=1):
            lines.extend(_render_candidate_summary(index, solution))

    lines.append(r"\appendix")
    lines.append(r"\section*{Consulted Method Guidance}")
    if state.consulted_notes:
        for snippet in state.consulted_notes:
            lines.append(rf"\subsection*{{{_escape(snippet.title)}}}")
            lines.extend(_render_multiline_text(snippet.body))
            if snippet.source_url:
                lines.append(rf"Source: \href{{{snippet.source_url}}}{{link}}.")
    else:
        lines.append("No corpus notes were consulted.")

    lines.append(r"\section*{Method Registry}")
    lines.append(r"\begin{itemize}")
    for card in state.method_cards:
        source = f" Source: \\href{{{card.source_url}}}{{link}}." if card.source_url else ""
        lines.append(
            rf"\item \textbf{{{_escape(card.title)}}}: {_escape(card.summary)} "
            rf"Applicability: {_escape(card.applicability)}.{source}"
        )
    lines.append(r"\end{itemize}")

    lines.append(r"\section*{Machine Trace}")
    lines.append(r"\begin{enumerate}")
    for execution in state.executions:
        lines.append(rf"\item \textbf{{{_escape(execution.tool_name)}}}: {_escape(execution.summary)}")
    lines.append(r"\end{enumerate}")

    lines.extend((r"\end{document}", ""))
    return "\n".join(lines)


def compile_pdf(tex_path: str | Path) -> tuple[Path | None, str | None]:
    path = Path(tex_path)
    compiler = _detect_compiler()
    if compiler is None:
        return None, None

    compiler_name = Path(compiler).name

    if compiler_name == "tectonic":
        command = [compiler, "--keep-intermediates", "--outdir", str(path.parent), str(path)]
    elif compiler_name == "latexmk":
        command = [compiler, "-pdf", "-interaction=nonstopmode", f"-output-directory={path.parent}", str(path)]
    elif compiler_name == "xelatex":
        command = [compiler, "-interaction=nonstopmode", "-output-directory", str(path.parent), str(path)]
    else:
        command = [compiler, "-interaction=nonstopmode", "-output-directory", str(path.parent), str(path)]

    subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return path.with_suffix(".pdf"), compiler_name


def _detect_compiler() -> str | None:
    local_tectonic = Path(__file__).resolve().parent.parent / "tools" / "bin" / "tectonic"
    if local_tectonic.exists():
        return str(local_tectonic)
    for candidate in ("tectonic", "latexmk", "xelatex", "pdflatex"):
        if shutil.which(candidate):
            return candidate
    return None


def _render_primary_result(report: SolverReport, solution: ExactSolution) -> list[str]:
    status = "verified" if solution.verified else "candidate"
    lines = [
        r"\section*{Selected Result}",
        rf"The current primary {status} solution was obtained with {_escape(solution.method_title)}.",
        r"\[",
        r"u(x,t) = " + latex(solution.field_expression),
        r"\]",
        r"\[",
        r"R(z) = " + latex(solution.residual),
        r"\]",
    ]
    if solution.parameter_math_lines:
        lines.append(r"\[")
        lines.append(r"\begin{aligned}")
        lines.extend(_aligned_math(solution.parameter_math_lines))
        lines.append(r"\end{aligned}")
        lines.append(r"\]")
    lines.append(
        _escape(
            f"The planner mode was {report.planner_mode}, and the selected candidate has polynomial degree {solution.degree}."
        )
    )
    return lines


def _render_solution_derivation(solution: ExactSolution) -> list[str]:
    lines: list[str] = []
    for step in solution.steps:
        lines.append(rf"\subsection*{{{_escape(step.title)}}}")
        lines.append(_escape(step.narrative))
        if step.expression is not None:
            lines.append(r"\[")
            lines.append(latex(step.expression))
            lines.append(r"\]")
        if step.math_lines:
            lines.append(r"\[")
            lines.append(r"\begin{aligned}")
            lines.extend(_aligned_math(step.math_lines))
            lines.append(r"\end{aligned}")
            lines.append(r"\]")
        for item in step.extra_lines:
            lines.append(_escape(item))
    return lines


def _render_steps(steps: tuple[StepRecord, ...]) -> list[str]:
    lines: list[str] = []
    for step in steps:
        lines.append(rf"\subsection*{{{_escape(step.title)}}}")
        lines.append(_escape(step.narrative))
        if step.expression is not None:
            lines.append(r"\[")
            lines.append(latex(step.expression))
            lines.append(r"\]")
        if step.math_lines:
            lines.append(r"\[")
            lines.append(r"\begin{aligned}")
            lines.extend(_aligned_math(step.math_lines))
            lines.append(r"\end{aligned}")
            lines.append(r"\]")
        for item in step.extra_lines:
            lines.append(_escape(item))
    return lines


def _render_candidate_summary(index: int, solution: ExactSolution) -> list[str]:
    status = "verified" if solution.verified else "not verified"
    return [
        rf"\subsection*{{Candidate {index}: {_escape(solution.method_title)} ({status})}}",
        r"\[",
        r"u(x,t) = " + latex(solution.field_expression),
        r"\]",
        r"\[",
        r"R(z) = " + latex(solution.residual),
        r"\]",
    ]


def _render_multiline_text(text: str) -> list[str]:
    lines: list[str] = []
    for block in text.strip().split("\n\n"):
        paragraph = block.strip()
        if not paragraph:
            continue
        if "\n-" in paragraph or paragraph.startswith("- "):
            bullet_lines = [item.strip()[2:] for item in paragraph.splitlines() if item.strip().startswith("- ")]
            if bullet_lines:
                lines.append(r"\begin{itemize}")
                for item in bullet_lines:
                    lines.append(rf"\item {_escape(item)}")
                lines.append(r"\end{itemize}")
                continue
        if "\n" in paragraph:
            lines.append(_escape(" ".join(line.strip() for line in paragraph.splitlines())))
        else:
            lines.append(_escape(paragraph))
    return lines


def _select_primary_solution(report: SolverReport) -> ExactSolution | None:
    state = report.state
    verified = [solution for solution in state.candidate_solutions if solution.verified]
    if not verified:
        return None
    return min(
        verified,
        key=lambda solution: (
            0 if solution.field_expression.has(state.problem.t) else 1,
            len(latex(solution.field_expression)),
            solution.degree,
        ),
    )


def _aligned_math(math_lines: tuple[str, ...]) -> list[str]:
    aligned: list[str] = []
    for index, item in enumerate(math_lines):
        if "&" not in item and "=" in item:
            item = item.replace("=", "&=", 1)
        suffix = r" \\" if index + 1 < len(math_lines) else ""
        aligned.append(item + suffix)
    return aligned


def _escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    result = text
    for source, target in replacements.items():
        result = result.replace(source, target)
    return result
