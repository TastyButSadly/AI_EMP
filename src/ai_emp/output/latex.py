from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

from sympy import latex

from ai_emp.agent.state import SolverReport
from ai_emp.infra.paths import project_root
from ai_emp.output.artifacts import (
    AuditArtifact,
    SolutionArtifact,
    build_user_report,
)
from ai_emp.solver.types import ExactSolution, SolutionFamily, StepRecord


def write_report(report: SolverReport, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(report), encoding="utf-8")
    return path


def render_report(report: SolverReport) -> str:
    report_artifact = build_user_report(report.state, report.llm_summary)
    solution = report_artifact.solution
    audit = report_artifact.audit
    solution_map = {item.solution_id: item for item in solution.candidate_solutions}
    primary_family = solution.primary_family
    primary_solution = solution.primary_solution
    alternative_families = list(solution.alternative_families)
    raw_verified = list(solution.verified_solutions)
    constant_verified = [
        branch for branch in solution.candidate_solutions if branch.verified and branch.branch_type == "constant"
    ]
    all_branches = list(solution.candidate_solutions)

    lines = [
        r"\documentclass[12pt]{article}",
        r"\usepackage[margin=1in]{geometry}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{iftex}",
        r"\ifPDFTeX",
        r"\usepackage[utf8]{inputenc}",
        r"\fi",
        r"\usepackage{hyperref}",
        r"\begin{document}",
        rf"\title{{{_escape(report_artifact.title)}}}",
        rf"\author{{AI\_EMP}}",
        r"\date{}",
        r"\maketitle",
        r"\section*{Problem}",
        _escape(solution.problem.description or "Equation loaded into the agent."),
        r"\[",
        latex(solution.problem.equation) + r" = 0",
        r"\]",
        r"\section*{Scope And Limits}",
        (
            "This report searches for special exact solutions within a traveling-wave reduction and a finite-profile "
            "ansatz family. It is not a general solution of the PDE, and it does not prove that all exact solutions "
            "in this class have been found."
        ),
        r"\section*{Verified Family Summary}",
        _escape(
            f"The workflow produced {len(all_branches)} algebraic branch(es); "
            f"{len(raw_verified)} raw verified nonconstant branch(es) were consolidated into "
            f"{len(solution.solution_families)} unique exact family(ies)."
        ),
    ]
    if constant_verified:
        lines.append(
            _escape(
                f"{len(constant_verified)} constant exact branch(es) were retained in audit but not promoted to "
                "wave families."
            )
        )
    lines.extend(
        [
        _escape(report_artifact.summary),
        ]
    )

    lines.append(r"\section*{Solution Artifact}")
    lines.extend(_render_solution_artifact(solution))

    lines.append(r"\section*{Audit Artifact}")
    lines.extend(_render_audit_artifact(audit))

    if solution.attempt_scores:
        latest_score = solution.attempt_scores[-1]
        lines.extend(
            (
                r"\section*{Attempt Score}",
                _escape(
                    f"Latest attempt score: {latest_score.total_score} ({latest_score.verdict})."
                ),
                r"\begin{itemize}",
            )
        )
        for item in latest_score.component_lines:
            lines.append(rf"\item {_escape(item)}")
        lines.append(r"\end{itemize}")

    if solution.reduction is not None:
        lines.append(r"\section*{Reduction Steps}")
        lines.extend(_render_steps(solution.reduction.steps))

    if primary_family is not None and primary_solution is not None:
        if solution.strategy_summary:
            lines.append(r"\section*{Attempt Strategy}")
            lines.extend(_render_multiline_text(solution.strategy_summary))
        lines.append(r"\section*{Method Selection}")
        lines.extend(_render_method_selection(solution, primary_solution))
        lines.append(r"\section*{Branch Table}")
        lines.extend(_render_branch_table(all_branches))

    if primary_family is not None and primary_solution is not None:
        lines.extend(_render_primary_family(primary_family, primary_solution))
        lines.append(r"\section*{Derivation of the Selected Solution}")
        lines.extend(_render_solution_derivation(primary_solution))
    else:
        lines.extend((r"\section*{Selected Exact Family}", "No verified exact family is available yet."))

    if alternative_families:
        lines.append(r"\section*{Alternative Exact Families}")
        for index, family in enumerate(alternative_families, start=1):
            lines.extend(
                _render_family_summary(
                    index,
                    family,
                    _family_representative(family, solution_map),
                    selected_family=primary_family,
                )
            )

    lines.append(r"\appendix")
    lines.append(r"\section*{Audit Summary}")
    lines.append(_escape(f"Planner mode: {report.planner_mode}."))
    lines.append(
        "The LLM contributed research, method selection, review, and prose only. "
        "All algebraic manipulations, branch solving, and exact verification were executed by deterministic symbolic tools."
    )
    if report_artifact.llm_summary:
        lines.append(r"\section*{Workflow Summary}")
        lines.extend(_render_multiline_text(_sanitize_report_text(report_artifact.llm_summary)))

    if solution.plans:
        lines.append(r"\section*{Plan History}")
        for index, plan in enumerate(solution.plans, start=1):
            lines.append(rf"\subsection*{{Plan Iteration {index}}}")
            lines.append(_escape(_sanitize_report_text(plan.objective)))
            lines.append(r"\begin{enumerate}")
            for step in plan.steps:
                lines.append(
                    rf"\item \textbf{{{_escape(step.title)}}}. "
                    rf"Tool: \texttt{{{_escape(step.tool_name)}}}. "
                    rf"Rationale: {_escape(_sanitize_report_text(step.rationale))}. "
                    rf"Success signal: {_escape(_sanitize_report_text(step.success_signal))}."
                )
                if step.evidence:
                    lines.append(r"\begin{itemize}")
                    for item in step.evidence:
                        lines.append(rf"\item {_escape(item)}")
                    lines.append(r"\end{itemize}")
            lines.append(r"\end{enumerate}")
            lines.append(_escape(f"Stop condition: {_sanitize_report_text(plan.stop_condition)}"))

    if solution.reviews:
        lines.append(r"\section*{Review History}")
        lines.append(r"\begin{enumerate}")
        for review in solution.reviews:
            lines.append(
                rf"\item accepted={str(review.accepted).lower()}: {_escape(_sanitize_report_text(review.critique))}"
            )
            if review.issues:
                lines.append(r"\begin{itemize}")
                for item in review.issues:
                    lines.append(rf"\item {_escape(_sanitize_report_text(item))}")
                lines.append(r"\end{itemize}")
        lines.append(r"\end{enumerate}")

    if solution.attempt_history:
        lines.append(r"\section*{Previous Attempt Summaries}")
        lines.append(r"\begin{itemize}")
        for record in solution.attempt_history:
            summary_line = (
                f"Attempt {record.attempt}: initial_hypothesis={record.selected_method_id or 'none'}; "
                f"{record.summary}"
            )
            lines.append(
                rf"\item {_escape(_sanitize_report_text(summary_line))}"
            )
        lines.append(r"\end{itemize}")

    lines.append(r"\section*{Raw Branches}")
    if all_branches:
        for index, branch in enumerate(all_branches, start=1):
            lines.extend(_render_raw_branch(index, branch))
    else:
        lines.append("No algebraic branches are available.")

    lines.append(r"\section*{Consulted Knowledge}")
    lines.extend(_render_consulted_knowledge(solution))

    lines.append(r"\section*{Method Registry}")
    lines.append(r"\begin{itemize}")
    for card in solution.method_cards:
        source = f" Source: \\href{{{card.source_url}}}{{link}}." if card.source_url else ""
        lines.append(
            rf"\item \textbf{{{_escape(card.title)}}}: {_escape(card.summary)} "
            rf"Applicability: {_escape(card.applicability)}.{source}"
        )
    lines.append(r"\end{itemize}")

    lines.append(r"\section*{Machine Trace}")
    lines.append(r"\begin{enumerate}")
    for execution in solution.executions:
        lines.append(rf"\item \textbf{{{_escape(execution.tool_name)}}}: {_escape(execution.summary)}")
    lines.append(r"\end{enumerate}")

    lines.extend((r"\end{document}", ""))
    return "\n".join(lines)


def compile_pdf(tex_path: str | Path) -> tuple[Path | None, str | None]:
    path = Path(tex_path)
    compiler = _detect_compiler()
    if compiler is None:
        return None, None

    compiler_path = Path(compiler)
    compiler_name = Path(compiler).name

    if compiler_name == "tectonic":
        command = [compiler, "--keep-intermediates", "--outdir", str(path.parent), str(path)]
    elif compiler_name == "latexmk":
        command = [compiler, "-pdf", "-interaction=nonstopmode", f"-output-directory={path.parent}", str(path)]
    elif compiler_name == "xelatex":
        command = [compiler, "-interaction=nonstopmode", "-output-directory", str(path.parent), str(path)]
    else:
        command = [compiler, "-interaction=nonstopmode", "-output-directory", str(path.parent), str(path)]

    env = dict(os.environ)
    compiler_dir = str(compiler_path.parent)
    env["PATH"] = compiler_dir if not env.get("PATH") else f"{compiler_dir}:{env['PATH']}"
    if "tools/texlive" in str(compiler_path):
        texlive_root = compiler_path.parents[2]
        env["TEXMFVAR"] = str(texlive_root / "texmf-var")
        env["TEXMFCONFIG"] = str(texlive_root / "texmf-config")
        env["VARTEXFONTS"] = str(texlive_root / "texmf-var" / "fonts")

    subprocess.run(
        command,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    return path.with_suffix(".pdf"), compiler_name


def _detect_compiler() -> str | None:
    mac_texbin = Path("/Library/TeX/texbin")
    for candidate in ("latexmk", "xelatex", "pdflatex"):
        binary = mac_texbin / candidate
        if binary.exists():
            return str(binary)

    project_texlive_root = project_root() / "tools" / "texlive"
    if project_texlive_root.exists():
        for texlive_dir in sorted(project_texlive_root.iterdir(), reverse=True):
            for candidate in ("latexmk", "xelatex", "pdflatex"):
                binary = texlive_dir / "bin" / "universal-darwin" / candidate
                if binary.exists():
                    return str(binary)

    user_tinytex_root = Path.home() / "Library" / "TinyTeX" / "bin"
    if user_tinytex_root.exists():
        for tex_bin_dir in user_tinytex_root.iterdir():
            for candidate in ("latexmk", "xelatex", "pdflatex"):
                binary = tex_bin_dir / candidate
                if binary.exists():
                    return str(binary)

    for candidate in ("latexmk", "xelatex", "pdflatex"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved

    local_tectonic = Path(__file__).resolve().parent.parent / "tools" / "bin" / "tectonic"
    if local_tectonic.exists():
        return str(local_tectonic)
    resolved = shutil.which("tectonic")
    if resolved:
        return resolved
    return None

def _render_solution_artifact(solution: SolutionArtifact) -> list[str]:
    lines = [r"\begin{itemize}"]
    lines.append(
        rf"\item \textbf{{Verification status}}: {_escape(solution.verification_result.status if solution.verification_result else 'unknown')}"
    )
    lines.append(
        rf"\item \textbf{{Machine judgement}}: {_escape(solution.verification_result.machine_judgement if solution.verification_result else 'unknown')}"
    )
    lines.append(rf"\item \textbf{{Raw branches}}: {_escape(str(solution.raw_branch_count))}")
    lines.append(rf"\item \textbf{{Raw verified nonconstant branches}}: {_escape(str(solution.raw_verified_count))}")
    lines.append(rf"\item \textbf{{Unique exact families}}: {_escape(str(len(solution.solution_families)))}")
    lines.append(rf"\item \textbf{{Applied skills}}: {_escape(', '.join(solution.applied_skills) or 'none')}")
    if solution.selected_skill_id is not None:
        lines.append(rf"\item \textbf{{Selected solving skill}}: {_escape(solution.selected_skill_id)}")
    if solution.selected_method_title or solution.selected_method_id:
        method_text = solution.selected_method_title or solution.selected_method_id or "none"
        lines.append(rf"\item \textbf{{Initial method hypothesis}}: {_escape(method_text)}")
    lines.append(rf"\item \textbf{{Confidence}}: {_escape(f'{solution.confidence:.2f}')}")
    if solution.constraints:
        lines.append(r"\item \textbf{Constraints}")
        lines.append(r"\begin{itemize}")
        for item in solution.constraints:
            lines.append(rf"\item {_escape(item)}")
        lines.append(r"\end{itemize}")
    lines.append(r"\end{itemize}")
    return lines


def _render_audit_artifact(audit: AuditArtifact) -> list[str]:
    lines = [r"\begin{itemize}"]
    if audit.problem_profile is not None:
        lines.append(
            rf"\item \textbf{{Profile tags}}: {_escape(', '.join(audit.problem_profile.derived_features.candidate_class_tags) or 'none')}"
        )
        lines.append(
            rf"\item \textbf{{Traveling-wave admissible}}: {_escape(str(audit.problem_profile.derived_features.traveling_wave_admissible).lower())}"
        )
    lines.append(rf"\item \textbf{{Skill history events}}: {_escape(str(len(audit.skill_history)))}")
    lines.append(rf"\item \textbf{{Attempt history entries}}: {_escape(str(len(audit.attempt_history)))}")
    lines.append(rf"\item \textbf{{Failed checks}}: {_escape(', '.join(audit.failed_checks) or 'none')}")
    lines.append(rf"\item \textbf{{Pivot decisions}}: {_escape(str(len(audit.pivot_decisions)))}")
    lines.append(
        rf"\item \textbf{{Verifier outputs}}: {_escape(f'{len(audit.verifier_outputs)} execution(s); machine judgement={audit.verification_result.machine_judgement if audit.verification_result else 'none'}')}"
    )
    lines.append(rf"\item \textbf{{Method candidates}}: {_escape(str(len(audit.method_candidates)))}")
    lines.append(rf"\item \textbf{{Skill candidates}}: {_escape(str(len(audit.skill_candidates)))}")
    lines.append(r"\end{itemize}")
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

def _render_multiline_text(text: str) -> list[str]:
    normalized = _sanitize_report_text(text)
    if not normalized:
        return []

    lines: list[str] = []
    for block in re.split(r"\n\s*\n", normalized):
        paragraph = block.strip()
        if not paragraph:
            continue
        paragraph_lines = [item.rstrip() for item in paragraph.splitlines() if item.strip()]
        if not paragraph_lines:
            continue
        if _is_markdown_heading(paragraph_lines[0]):
            lines.append(rf"\paragraph*{{{_escape(_strip_markdown_heading(paragraph_lines[0]))}}}")
            remainder = "\n".join(paragraph_lines[1:]).strip()
            if remainder:
                lines.extend(_render_multiline_text(remainder))
            continue
        if _is_display_math_block(paragraph):
            lines.extend(_render_display_math_block(paragraph))
            continue
        if _looks_like_markdown_table(paragraph_lines):
            lines.extend(_render_markdown_table(paragraph_lines))
            continue
        if all(_is_bullet_line(item) for item in paragraph_lines):
            lines.append(r"\begin{itemize}")
            for item in paragraph_lines:
                lines.append(rf"\item {_render_inline_markup(_strip_bullet(item))}")
            lines.append(r"\end{itemize}")
            continue
        joined = " ".join(line.strip() for line in paragraph_lines)
        lines.append(_render_inline_markup(joined))
    return lines


def _render_inline_markup(text: str) -> str:
    token_pattern = re.compile(r"(\\\(.+?\\\)|\$.+?\$|\*\*[^*\n]+?\*\*)")
    parts: list[str] = []
    last_index = 0
    for match in token_pattern.finditer(text):
        if match.start() > last_index:
            parts.append(_escape(_normalize_plain_text(text[last_index:match.start()])))
        token = match.group(0)
        if token.startswith(r"\(") and token.endswith(r"\)"):
            parts.append("$" + token[2:-2].strip() + "$")
        elif token.startswith("$") and token.endswith("$"):
            parts.append(token)
        elif token.startswith("**") and token.endswith("**"):
            parts.append(r"\textbf{" + _escape(_normalize_plain_text(token[2:-2])) + "}")
        last_index = match.end()
    if last_index < len(text):
        parts.append(_escape(_normalize_plain_text(text[last_index:])))
    return "".join(parts)


def _normalize_plain_text(text: str) -> str:
    replacements = {
        "✅": "",
        "❌": "",
        "—": "-",
        "–": "-",
        "‑": "-",
        "−": "-",
        "…": "...",
        "²": "^2",
        "³": "^3",
        "`": "",
    }
    result = text
    for source, target in replacements.items():
        result = result.replace(source, target)
    return result


def _sanitize_report_text(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"<think>.*?</think>\s*", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"\\paragraph\*\{([^}]*)\}", lambda match: f"**{match.group(1).strip()}**", cleaned)
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", lambda match: f"**{match.group(1).strip()}**", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"```(?:json|text|markdown)?", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("```", "")
    cleaned = cleaned.replace("$$", "$")
    cleaned = cleaned.replace("`", "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return _normalize_plain_text(cleaned.strip())


def _is_markdown_heading(line: str) -> bool:
    stripped = line.strip()
    return (stripped.startswith("**") and stripped.endswith("**")) or stripped.startswith("#")


def _strip_markdown_heading(line: str) -> str:
    stripped = line.strip()
    if stripped.startswith("**") and stripped.endswith("**"):
        stripped = stripped[2:-2]
    elif stripped.startswith("#"):
        stripped = stripped.lstrip("#").strip()
    return stripped.rstrip(":")


def _is_display_math_block(block: str) -> bool:
    stripped = block.strip()
    return (
        (stripped.startswith(r"\[") and stripped.endswith(r"\]"))
        or (stripped.startswith("$$") and stripped.endswith("$$"))
    )


def _render_display_math_block(block: str) -> list[str]:
    stripped = block.strip()
    if stripped.startswith(r"\[") and stripped.endswith(r"\]"):
        body = stripped[2:-2].strip()
    else:
        body = stripped[2:-2].strip()
    return [r"\[", body, r"\]"]


def _looks_like_markdown_table(lines: list[str]) -> bool:
    if len(lines) < 3:
        return False
    if "|" not in lines[0] or "|" not in lines[1]:
        return False
    separator = lines[1].replace("|", "").replace("-", "").replace(":", "").strip()
    return separator == ""


def _render_markdown_table(lines: list[str]) -> list[str]:
    headers = _split_table_row(lines[0])
    rows = [_split_table_row(line) for line in lines[2:] if "|" in line]
    rendered = [r"\begin{itemize}"]
    for row in rows:
        if not row:
            continue
        rendered.append(_render_table_row(headers, row))
    rendered.append(r"\end{itemize}")
    return rendered


def _split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _render_table_row(headers: list[str], row: list[str]) -> str:
    parts = [r"\item "]
    if row:
        parts.append(r"\textbf{" + _escape(_normalize_plain_text(row[0]).strip()) + "}")
    trailing_cells = zip(headers[1:], row[1:], strict=False)
    trailing_segments = []
    for header, value in trailing_cells:
        cleaned_value = _normalize_plain_text(value).strip()
        if not cleaned_value:
            continue
        trailing_segments.append(_escape(header) + ": " + _render_inline_markup(cleaned_value))
    if trailing_segments:
        parts.append(". ")
        parts.append(". ".join(trailing_segments))
        parts.append(".")
    return "".join(parts)


def _is_bullet_line(line: str) -> bool:
    stripped = line.lstrip()
    return stripped.startswith("- ") or stripped.startswith("* ")


def _strip_bullet(line: str) -> str:
    stripped = line.lstrip()
    return stripped[2:].strip()

def _render_primary_family(
    family: SolutionFamily,
    solution: ExactSolution,
) -> list[str]:
    lines = [
        r"\section*{Selected Exact Family}",
        _escape(
            f"The selected exact family is represented by {solution.method_title} "
            f"and family id {family.family_id}."
        ),
        _escape(
            f"This family absorbs {family.raw_verified_count} raw verified branch(es), "
            f"has polynomial degree {family.ansatz_degree}, and front-like status "
            f"'{family.front_like_status}'."
        ),
        r"\[",
        r"U(z) = " + latex(family.canonical_reduced_form),
        r"\]",
        r"\[",
        r"u(x,t) = " + latex(family.canonical_field_form),
        r"\]",
        r"\[",
        r"R_{PDE} = " + latex(family.representative_residual),
        r"\]",
    ]
    if solution.parameter_math_lines:
        lines.append(r"\[")
        lines.append(r"\begin{aligned}")
        lines.extend(_aligned_math(solution.parameter_math_lines))
        lines.append(r"\end{aligned}")
        lines.append(r"\]")
    if family.family_notes:
        lines.append(r"\begin{itemize}")
        for item in family.family_notes:
            lines.append(rf"\item {_escape(item)}")
        lines.append(r"\end{itemize}")
    return lines


def _render_family_summary(
    index: int,
    family: SolutionFamily,
    solution: ExactSolution,
    *,
    selected_family: SolutionFamily | None,
) -> list[str]:
    lines = [
        rf"\subsection*{{Family {index}: {_escape(solution.method_title)}}}",
        _escape(
            f"Family id {family.family_id}. Raw verified branches: {family.raw_verified_count}. "
            f"Stationary={str(family.is_stationary).lower()}, front-like={family.front_like_status}."
        ),
        r"\[",
        r"U(z) = " + latex(family.canonical_reduced_form),
        r"\]",
        r"\[",
        r"u(x,t) = " + latex(family.canonical_field_form),
        r"\]",
        r"\[",
        r"R_{PDE} = " + latex(family.representative_residual),
        r"\]",
    ]
    notes = list(family.family_notes)
    if selected_family is not None and selected_family.family_id != family.family_id:
        if (
            not family.is_stationary
            and family.front_like_status == "proven"
            and selected_family.front_like_status == "proven"
        ):
            pass
        elif selected_family.front_like_status == "proven" and not selected_family.is_stationary:
            notes.append("not prioritized because a traveling-wave front family exists")
    if notes:
        lines.append(r"\begin{itemize}")
        for item in notes:
            lines.append(rf"\item {_escape(item)}")
        lines.append(r"\end{itemize}")
    return lines


def _render_raw_branch(index: int, solution: ExactSolution) -> list[str]:
    label = f"Raw Branch {index}" if index else "Raw Branch"
    lines = [
        rf"\subsection*{{{_escape(label)}: {_escape(solution.method_title)}}}",
        _escape(
            f"solution_id={solution.solution_id}, degree={solution.degree}, branch={solution.branch_type}, "
            f"verified={str(solution.verified).lower()}."
        ),
        r"\[",
        r"u(x,t) = " + latex(solution.canonical_field_solution),
        r"\]",
        r"\[",
        r"U(z) = " + latex(solution.canonical_reduced_solution),
        r"\]",
        r"\[",
        r"R_{ODE} = " + latex(solution.reduced_residual),
        r"\]",
        r"\[",
        r"R_{PDE} = " + latex(solution.original_residual),
        r"\]",
    ]
    if solution.parameter_constraints or solution.branch_notes:
        lines.append(r"\begin{itemize}")
        for item in (*solution.parameter_constraints, *solution.branch_notes):
            lines.append(rf"\item {_escape(item)}")
        lines.append(r"\end{itemize}")
    return lines


def _render_method_selection(state: SolutionArtifact, solution: ExactSolution) -> list[str]:
    lines = [
        _escape(
            f"The selected solving skill was {state.selected_skill_id or 'unassigned'}, and the initial method hypothesis "
            f"was {solution.method_title}. It served as the starting family for the current traveling-wave class and was "
            "then checked through deterministic balance and original-PDE verification."
        ),
        r"\begin{itemize}",
    ]
    if state.equation_features is not None:
        lines.append(
            rf"\item {_escape('Equation classes: ' + ', '.join(state.equation_features.equation_classes))}"
        )
        lines.append(
            rf"\item {_escape('Expected wave behaviors: ' + ', '.join(state.equation_features.expected_wave_behaviors))}"
        )
    if state.method_candidates:
        top_candidates = ", ".join(
            f"{candidate.method_id} ({candidate.score})" for candidate in state.method_candidates[:3]
        )
        lines.append(rf"\item {_escape('Ranked method candidates: ' + top_candidates)}")
        for candidate in state.method_candidates[:2]:
            if candidate.reasons:
                lines.append(
                    rf"\item {_escape(f'Evidence for {candidate.method_id}: ' + '; '.join(candidate.reasons))}"
                )
    lines.append(r"\item Auxiliary equation: $" + solution.auxiliary_profile_law + r"$")
    balance = state.balance_recommendations.get(solution.method_id)
    if balance is not None:
        lines.append(
            rf"\item {_escape(f'Dominant-balance recommendation: degree {balance.recommended_degree}, window {balance.degree_window[0]}..{balance.degree_window[1]}.')}"
        )
    if state.selected_method_id is not None:
        lines.append(rf"\item {_escape('Initial method hypothesis: ' + state.selected_method_id)}")
    for item in _knowledge_support_lines(state):
        lines.append(rf"\item {_escape(item)}")
    lines.append(r"\end{itemize}")
    return lines


def _render_branch_table(branches: list[ExactSolution]) -> list[str]:
    lines = [r"\begin{itemize}"]
    for solution in branches:
        constraints = "; ".join((*solution.parameter_constraints, *solution.branch_notes)) or "no extra constraints recorded"
        lines.append(
            rf"\item {_escape(f'{solution.solution_id}: {solution.method_title}, branch={solution.branch_type}, verified={solution.verified}, R_ODE={solution.reduced_residual}, R_PDE={solution.original_residual}, constraints={constraints}.')}"
        )
    lines.append(r"\end{itemize}")
    return lines


def _render_consulted_knowledge(state: SolutionArtifact) -> list[str]:
    packet = state.knowledge_packet
    if packet.total_records() == 0 and not packet.coverage_gaps:
        return ["No validated knowledge records were consulted."]

    lines: list[str] = []

    def add_section(title: str, records, renderer) -> None:
        if not records:
            return
        lines.append(rf"\subsection*{{{_escape(title)}}}")
        lines.append(r"\begin{itemize}")
        for record in records:
            lines.append(rf"\item {_escape(renderer(record))}")
        lines.append(r"\end{itemize}")

    add_section(
        "Applicable Playbooks",
        packet.method_playbooks,
        lambda playbook: (
            f"{playbook.meta.title} [{playbook.method_id}]: "
            f"use when={'; '.join(playbook.use_when[:2]) or 'n/a'}; "
            f"avoid when={'; '.join(playbook.avoid_when[:2]) or 'n/a'}; "
            f"verification={'; '.join(playbook.verification_checklist[:2]) or 'n/a'}"
        ),
    )
    add_section(
        "Equation-Family Guidance",
        packet.equation_family_notes,
        lambda note: (
            f"{note.meta.title} [{note.equation_family_id}]: "
            f"preferred methods={', '.join(note.preferred_methods_ranked[:3]) or 'n/a'}; "
            f"pitfalls={'; '.join(note.pitfalls[:2]) or 'n/a'}"
        ),
    )
    add_section(
        "Review Constraints",
        packet.review_rules,
        lambda rule: (
            f"{rule.meta.title} [{rule.rule_id}]: "
            f"must check={'; '.join(rule.must_check[:2]) or 'n/a'}; "
            f"reject if={'; '.join(rule.reject_if[:2]) or 'n/a'}"
        ),
    )
    add_section(
        "Relevant Benchmark Cases",
        packet.benchmark_cases,
        lambda case: (
            f"{case.meta.title} [{case.case_id}]: "
            f"expected method={case.expected_method}; "
            f"degree window={case.expected_degree_window[0]}..{case.expected_degree_window[1]}"
        ),
    )
    if packet.evidence_lines:
        lines.append(r"\subsection*{Evidence Lines}")
        lines.append(r"\begin{itemize}")
        for item in packet.evidence_lines[:6]:
            lines.append(rf"\item {_escape(item)}")
        lines.append(r"\end{itemize}")
    if packet.coverage_gaps:
        lines.append(r"\subsection*{Coverage Gaps}")
        lines.append(r"\begin{itemize}")
        for item in packet.coverage_gaps:
            lines.append(rf"\item {_escape(item)}")
        lines.append(r"\end{itemize}")
    return lines


def _knowledge_support_lines(state) -> list[str]:
    packet = state.knowledge_packet
    lines: list[str] = []
    for playbook in packet.method_playbooks[:2]:
        lines.append(f"Playbook support: {playbook.meta.title} [{playbook.method_id}]")
    for note in packet.equation_family_notes[:2]:
        lines.append(f"Equation-family support: {note.meta.title} [{note.equation_family_id}]")
    for rule in packet.review_rules[:1]:
        lines.append(f"Review constraint: {rule.meta.title} [{rule.rule_id}]")
    for case in packet.benchmark_cases[:2]:
        lines.append(f"Benchmark support: {case.meta.title} [{case.case_id}]")
    return lines[:6]


def _family_representative(
    family: SolutionFamily | None,
    solution_map: dict[str, ExactSolution],
) -> ExactSolution | None:
    if family is None:
        return None
    return solution_map[family.representative_solution_id]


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
