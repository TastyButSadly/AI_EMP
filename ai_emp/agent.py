from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from sympy import Derivative

from ai_emp.corpus import METHOD_CARDS
from ai_emp.llm import OpenAIProvider
from ai_emp.prompt_loader import load_role_prompt
from ai_emp.tools import ToolContext, ToolRegistry
from ai_emp.types import AgentState, EquationProblem, PlanStep, ReviewFeedback, SolutionPlan, SolverReport


@dataclass(slots=True)
class SolverAgent:
    provider: OpenAIProvider | None = None
    max_review_rounds: int = 3

    def run(self, problem: EquationProblem) -> SolverReport:
        state = AgentState(problem=problem, method_cards=list(METHOD_CARDS))
        registry = ToolRegistry()
        context = ToolContext(state=state)
        used_llm = False

        research_summary, research_used_llm = self._run_research(context, registry)
        state.research_summary = research_summary
        used_llm = used_llm or research_used_llm

        for attempt in range(1, self.max_review_rounds + 1):
            plan, plan_used_llm = self._build_plan(context, registry, attempt)
            used_llm = used_llm or plan_used_llm
            state.plans.append(plan)
            self._execute_plan(context, registry, plan)
            review, review_used_llm = self._review_attempt(context, plan, attempt)
            used_llm = used_llm or review_used_llm
            state.reviews.append(review)
            if review.accepted:
                break

        final_summary, report_used_llm = self._build_report_summary(state)
        used_llm = used_llm or report_used_llm
        state.final_summary = final_summary

        planner_mode = "llm_plan_review" if used_llm else "fallback_plan_review"
        return SolverReport(state=state, planner_mode=planner_mode, llm_summary=final_summary)

    def _run_research(self, context: ToolContext, registry: ToolRegistry) -> tuple[str, bool]:
        problem = context.state.problem
        query = f"{problem.name} traveling wave simplest equation exact solution"
        registry.execute("inspect_equation", context, {})
        registry.execute("search_method_guidance", context, {"query": query})
        registry.execute("list_method_profiles", context, {})

        if self.provider is None or not self.provider.enabled:
            return self._fallback_research_summary(context.state), False

        payload = self.provider.complete_text(
            messages=[
                {"role": "system", "content": load_role_prompt("research_system.md")},
                {
                    "role": "user",
                    "content": (
                        f"Equation: {problem.name}\n"
                        f"Zero-form PDE: {problem.equation}\n"
                        f"Tool trace so far:\n{self._render_recent_executions(context.state)}\n"
                        "Write a short research brief explaining which method family looks most plausible and why."
                    ),
                },
            ]
        )
        if payload:
            return payload, True
        return self._fallback_research_summary(context.state), False

    def _build_plan(
        self,
        context: ToolContext,
        registry: ToolRegistry,
        attempt: int,
    ) -> tuple[SolutionPlan, bool]:
        if self.provider is not None and self.provider.enabled:
            plan = self._build_llm_plan(context, registry, attempt)
            if plan is not None:
                return plan, True
        return self._build_fallback_plan(context.state.problem, attempt), False

    def _execute_plan(self, context: ToolContext, registry: ToolRegistry, plan: SolutionPlan) -> None:
        for step in plan.steps:
            registry.execute(step.tool_name, context, step.arguments)

    def _review_attempt(
        self,
        context: ToolContext,
        plan: SolutionPlan,
        attempt: int,
    ) -> tuple[ReviewFeedback, bool]:
        if self.provider is not None and self.provider.enabled:
            review = self._build_llm_review(context, plan, attempt)
            if review is not None:
                return review, True
        return self._build_fallback_review(context.state, plan, attempt), False

    def _build_report_summary(self, state: AgentState) -> tuple[str, bool]:
        if self.provider is None or not self.provider.enabled:
            return self._fallback_report_summary(state), False

        payload = self.provider.complete_text(
            messages=[
                {"role": "system", "content": load_role_prompt("report_system.md")},
                {"role": "user", "content": self._render_state_for_llm(state)},
            ]
        )
        if payload:
            return payload, True
        return self._fallback_report_summary(state), False

    def _build_llm_plan(
        self,
        context: ToolContext,
        registry: ToolRegistry,
        attempt: int,
    ) -> SolutionPlan | None:
        state = context.state
        available_tools = [
            {
                "name": item["function"]["name"],
                "description": item["function"]["description"],
                "parameters": item["function"]["parameters"],
            }
            for item in registry.schema()
            if item["function"]["name"] not in {"finish", "run_logistic_method", "run_tanh_method"}
        ]
        previous_reviews = "\n".join(
            f"- accepted={review.accepted}: {review.critique}" for review in state.reviews
        ) or "None."
        payload = self.provider.parse_json(
            messages=[
                {"role": "system", "content": load_role_prompt("planner_system.md")},
                {
                    "role": "user",
                    "content": (
                        f"Attempt: {attempt}\n"
                        f"Equation: {state.problem.name}\n"
                        f"Zero-form PDE: {state.problem.equation}\n"
                        f"Research summary: {state.research_summary}\n"
                        f"Consulted notes:\n{self._render_notes(state)}\n"
                        f"Previous reviews:\n{previous_reviews}\n"
                        f"Available tools: {json.dumps(available_tools, ensure_ascii=False)}\n"
                        "Return JSON with keys objective, steps, stop_condition. "
                        "Each step must contain title, tool_name, arguments, rationale, success_signal."
                    ),
                },
            ]
        )
        if payload is None:
            return None
        return self._coerce_plan(payload, registry, state.problem)

    def _build_llm_review(
        self,
        context: ToolContext,
        plan: SolutionPlan,
        attempt: int,
    ) -> ReviewFeedback | None:
        state = context.state
        payload = self.provider.parse_json(
            messages=[
                {"role": "system", "content": load_role_prompt("review_system.md")},
                {
                    "role": "user",
                    "content": (
                        f"Attempt: {attempt}\n"
                        f"Plan:\n{self._render_plan(plan)}\n"
                        f"Current executions:\n{self._render_recent_executions(state)}\n"
                        f"Candidate solutions:\n{self._render_candidates(state)}\n"
                        "Return JSON with keys accepted (bool), critique (string), issues (array), next_step_hints (array)."
                    ),
                },
            ]
        )
        if payload is None:
            return None
        return ReviewFeedback(
            accepted=bool(payload.get("accepted")),
            critique=str(payload.get("critique", "No critique provided.")),
            issues=tuple(str(item) for item in payload.get("issues", []) if item),
            next_step_hints=tuple(str(item) for item in payload.get("next_step_hints", []) if item),
        )

    def _coerce_plan(
        self,
        payload: dict[str, Any],
        registry: ToolRegistry,
        problem: EquationProblem,
    ) -> SolutionPlan:
        allowed = set(registry.available_tool_names())
        allowed.discard("finish")
        allowed.discard("run_logistic_method")
        allowed.discard("run_tanh_method")
        raw_steps = payload.get("steps") or []
        steps: list[PlanStep] = []
        for raw_step in raw_steps:
            tool_name = str(raw_step.get("tool_name", "")).strip()
            if tool_name not in allowed:
                continue
            steps.append(
                PlanStep(
                    title=str(raw_step.get("title", tool_name)),
                    tool_name=tool_name,
                    arguments=dict(raw_step.get("arguments", {})),
                    rationale=str(raw_step.get("rationale", "")),
                    success_signal=str(raw_step.get("success_signal", "")),
                )
            )
        if not steps:
            return self._build_fallback_plan(problem, attempt=1)
        if steps[-1].tool_name != "verify_solutions":
            steps.append(
                PlanStep(
                    title="Verify candidates",
                    tool_name="verify_solutions",
                    arguments={},
                    rationale="Every attempt must end with deterministic verification.",
                    success_signal="At least one candidate is verified or the failure mode is explicit.",
                )
            )
        return SolutionPlan(
            objective=str(payload.get("objective", "Solve the PDE with deterministic math tools.")),
            steps=tuple(steps),
            stop_condition=str(payload.get("stop_condition", "Stop once verification succeeds or reviewer rejects.")),
        )

    def _build_fallback_plan(self, problem: EquationProblem, attempt: int = 1) -> SolutionPlan:
        derivative_orders = [
            sum(count for variable, count in derivative.variable_count if variable == problem.x)
            for derivative in problem.equation.atoms(Derivative)
        ]
        max_x_order = max(derivative_orders or [0])
        preferred_profile = "tanh_simplest_equation" if max_x_order >= 3 else "logistic_function"
        alternative_profile = "logistic_function" if preferred_profile == "tanh_simplest_equation" else "tanh_simplest_equation"

        if attempt == 1:
            profile_id = preferred_profile
            max_degree = 2
        elif attempt == 2:
            profile_id = alternative_profile
            max_degree = 2
        else:
            profile_id = preferred_profile
            max_degree = 3

        return SolutionPlan(
            objective="Use a research-informed traveling-wave pipeline and a universal profile ansatz tool.",
            steps=(
                PlanStep(
                    title="Reduce to traveling wave",
                    tool_name="reduce_traveling_wave",
                    arguments={},
                    rationale="Most Kudryashov-style exact-solution workflows start with a PDE-to-ODE reduction.",
                    success_signal="A reduced ODE in U(z) is produced.",
                ),
                PlanStep(
                    title="Run the selected profile family",
                    tool_name="run_profile_method",
                    arguments={"profile_id": profile_id, "max_degree": max_degree},
                    rationale="The selected profile family matches the current equation class best.",
                    success_signal="The solver returns candidate exact profiles and parameter sets.",
                ),
                PlanStep(
                    title="Verify candidates",
                    tool_name="verify_solutions",
                    arguments={},
                    rationale="Deterministic verification is required before reporting.",
                    success_signal="At least one candidate is verified or the failure is explicit.",
                ),
            ),
            stop_condition="Stop once at least one candidate is verified or the review loop is exhausted.",
        )

    def _build_fallback_review(
        self,
        state: AgentState,
        plan: SolutionPlan,
        attempt: int,
    ) -> ReviewFeedback:
        verified = [solution for solution in state.candidate_solutions if solution.verified]
        if verified:
            return ReviewFeedback(
                accepted=True,
                critique=f"Attempt {attempt} produced {len(verified)} verified candidate solution(s).",
                issues=(),
                next_step_hints=(),
            )

        issues = []
        if state.reduction is None:
            issues.append("Traveling-wave reduction did not succeed.")
        if not state.candidate_solutions:
            issues.append("No candidate solutions were produced by the selected profile method.")
        else:
            issues.append("Candidate solutions were produced but none passed verification.")
        return ReviewFeedback(
            accepted=False,
            critique=f"Attempt {attempt} did not produce a satisfactory exact solution set.",
            issues=tuple(issues),
            next_step_hints=(f"Revise plan after {self._render_plan(plan)}",),
        )

    def _fallback_research_summary(self, state: AgentState) -> str:
        if not state.consulted_notes:
            return "No literature snippets were retrieved; start with structural inspection and the implemented method registry."
        titles = ", ".join(snippet.title for snippet in state.consulted_notes)
        return (
            "Local literature suggests starting with a traveling-wave reduction and then selecting a finite-profile "
            f"ansatz family. Retrieved notes: {titles}."
        )

    def _fallback_report_summary(self, state: AgentState) -> str:
        verified_count = sum(1 for solution in state.candidate_solutions if solution.verified)
        return (
            f"Research retrieved {len(state.consulted_notes)} local method notes. "
            f"The planner produced {len(state.plans)} plan iteration(s), and the reviewer recorded {len(state.reviews)} review pass(es). "
            f"The workflow currently has {verified_count} verified candidate solution(s). "
            "The report remains limited by the small local corpus and the currently implemented profile families."
        )

    @staticmethod
    def _render_recent_executions(state: AgentState) -> str:
        return "\n".join(execution.render_for_prompt() for execution in state.executions[-8:]) or "None."

    @staticmethod
    def _render_notes(state: AgentState) -> str:
        if not state.consulted_notes:
            return "None."
        return "\n".join(
            f"- {snippet.title}: {snippet.body}" + (f" [{snippet.source_url}]" if snippet.source_url else "")
            for snippet in state.consulted_notes
        )

    @staticmethod
    def _render_candidates(state: AgentState) -> str:
        if not state.candidate_solutions:
            return "None."
        return "\n".join(
            f"- {solution.method_title}: verified={solution.verified}, degree={solution.degree}, params={solution.parameter_values}"
            for solution in state.candidate_solutions
        )

    @staticmethod
    def _render_plan(plan: SolutionPlan) -> str:
        step_lines = [
            f"- {step.title}: tool={step.tool_name}, arguments={step.arguments}, success={step.success_signal}"
            for step in plan.steps
        ]
        return "\n".join([f"Objective: {plan.objective}", *step_lines, f"Stop condition: {plan.stop_condition}"])

    @staticmethod
    def _render_state_for_llm(state: AgentState) -> str:
        lines = [
            f"Equation: {state.problem.name}",
            f"Research summary: {state.research_summary}",
            "Plan history:",
        ]
        lines.extend(f"- {SolverAgent._render_plan(plan)}" for plan in state.plans)
        lines.append("Review history:")
        lines.extend(f"- accepted={review.accepted}: {review.critique}" for review in state.reviews)
        lines.append("Execution trace:")
        lines.extend(execution.render_for_prompt() for execution in state.executions)
        lines.append("Candidate solutions:")
        lines.extend(
            f"- {solution.method_title}: verified={solution.verified}, u={solution.field_expression}"
            for solution in state.candidate_solutions
        )
        return "\n".join(lines)
