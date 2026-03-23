from __future__ import annotations

from dataclasses import dataclass
import logging
import re

from ai_emp.agent.prompts.loader import load_role_prompt
from ai_emp.agent.runtime.graph import run_solver_graph
from ai_emp.agent.runtime.policy_context import (
    describe_attempt_strategy,
    load_node_policy,
    render_skill_guidance,
)
from ai_emp.agent.state import (
    ActivatedSkill,
    AgentState,
    AttemptRecord,
    AttemptScore,
    FAILURE_TAXONOMY,
    PlanStep,
    PivotDecision,
    ProblemDerivedFeatures,
    ProblemHypotheses,
    ProblemObservedFacts,
    ProblemProfile,
    ReviewFeedback,
    SkillCandidate,
    SkillHistoryEntry,
    SolutionPlan,
    SolverReport,
    VerificationResult,
    VerificationSnapshot,
)
from ai_emp.agent.tools.registry import ToolContext, ToolRegistry
from ai_emp.agent.tools.scoring import score_attempt_state
from ai_emp.infra.llm.openai_provider import OpenAIProvider
from ai_emp.knowledge.corpus import render_knowledge_packet
from ai_emp.knowledge.types import KnowledgePacket
from ai_emp.skills import discover_skill_catalog, load_skill, rank_solving_skills
from ai_emp.solver.types import EquationProblem, ExactSolution

logger = logging.getLogger(__name__)

REVIEW_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "accepted": {"type": "boolean"},
        "critique": {"type": "string"},
        "issues": {
            "type": "array",
            "items": {"type": "string"},
        },
        "next_step_hints": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["accepted", "critique", "issues", "next_step_hints"],
    "additionalProperties": False,
}

REPORT_SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "literature_context": {"type": "string"},
        "initial_hypothesis": {"type": "string"},
        "raw_vs_unique_verification": {"type": "string"},
        "original_pde_verification": {"type": "string"},
        "limitations": {"type": "string"},
    },
    "required": [
        "literature_context",
        "initial_hypothesis",
        "raw_vs_unique_verification",
        "original_pde_verification",
        "limitations",
    ],
    "additionalProperties": False,
}


def _sanitize_llm_text(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"<think>.*?</think>\s*", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", lambda match: f"**{match.group(1).strip()}**", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\\paragraph\*\{([^}]*)\}", lambda match: f"**{match.group(1).strip()}**", cleaned)
    cleaned = re.sub(r"```(?:json|text|markdown)?", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("```", "")
    cleaned = cleaned.replace("$$", "$")
    cleaned = cleaned.replace("`", "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


@dataclass(slots=True, frozen=True)
class ToolSelectionDecision:
    step: PlanStep | None
    used_llm: bool
    finish_requested: bool = False


@dataclass(slots=True)
class SolverAgent:
    provider: OpenAIProvider | None = None
    max_attempts_per_skill: int = 3
    max_tool_turns: int = 8
    max_branch_candidates: int = 12
    max_verification_passes: int = 1
    max_skill_replacements: int = 3

    def run(self, problem: EquationProblem) -> SolverReport:
        self._require_provider()
        logger.info("Starting solver run for problem=%s", problem.name)
        final_runtime = run_solver_graph(self, problem)
        state = final_runtime["solver_state"]
        planner_mode = "llm_tool_graph"
        logger.info(
            "Completed solver run for problem=%s accepted_families=%s final_decision=%s",
            problem.name,
            len(state.solution_families),
            state.pivot_decision.decision_type if state.pivot_decision is not None else "none",
        )
        return SolverReport(state=state, planner_mode=planner_mode, llm_summary=state.final_summary)

    def _require_provider(self):
        provider = self.provider
        if provider is None or not getattr(provider, "enabled", False):
            raise RuntimeError("LLM provider is required for the current runtime.")
        return provider

    def _profile_problem(self, context: ToolContext, registry: ToolRegistry) -> bool:
        state = context.state
        attempt = state.current_attempt.attempt_id
        logger.info("Attempt %s entering node=profile_problem", attempt)
        registry.execute("inspect_equation", context, {})
        registry.execute(
            "search_method_guidance",
            context,
            {
                "query": f"{state.problem.name} traveling wave profile analysis",
                "stage": "routing",
                "node_stage": "profile_problem",
                "skill_id": None,
                "skill_ids": [],
            },
        )
        features = state.equation_features
        if features is None:
            raise RuntimeError("Equation inspection did not populate equation features.")

        observed = ProblemObservedFacts(
            equation_text=str(state.problem.equation),
            normalized_equation_text=str(state.problem.equation.expand()),
            variables=(str(state.problem.x), str(state.problem.t)),
            parameters=tuple(
                sorted(
                    str(symbol)
                    for symbol in state.problem.equation.free_symbols
                    if symbol not in {state.problem.x, state.problem.t}
                )
            ),
            operators=tuple(self._observed_operators(features)),
            nonlinear_terms=tuple(self._observed_nonlinear_terms(state)),
            derivative_signature=features.derivative_signature,
            max_x_order=features.max_x_order,
            max_t_order=features.max_t_order,
            nonlinear_degree=features.nonlinear_degree,
        )
        derived = ProblemDerivedFeatures(
            candidate_class_tags=features.equation_classes,
            expected_wave_behavior=features.expected_wave_behaviors,
            traveling_wave_admissible=features.max_x_order >= 1 and features.max_t_order >= 1,
            candidate_reduction_structure="U(z) with z = x - c t",
            structural_hints=tuple(self._structural_hints(features)),
        )
        derived_skills = tuple(self._default_skill_order(features))
        hypotheses = ProblemHypotheses(
            likely_family_regime=derived_skills[0] if derived_skills else "logistic",
            expected_profile_type=features.expected_wave_behaviors[0] if features.expected_wave_behaviors else "bounded-wave",
            preferred_skill_order=derived_skills,
            likely_constraint_pattern=("traveling-wave admissibility", "original PDE verification"),
        )
        state.problem_profile = ProblemProfile(
            observed_facts=observed,
            derived_features=derived,
            hypotheses=hypotheses,
        )
        return False

    def _select_and_activate_skill(
        self,
        context: ToolContext,
        registry: ToolRegistry,
        attempt: int,
    ) -> bool:
        state = context.state
        logger.info("Attempt %s entering node=select_and_activate_skill", attempt)
        if state.problem_profile is None:
            self._profile_problem(context, registry)

        query = f"{state.problem.name} exact traveling wave finite profile"
        registry.execute(
            "search_method_guidance",
            context,
            {
                "query": query,
                "stage": "routing",
                "node_stage": "select_and_activate_skill",
                "skill_id": None,
                "skill_ids": list(state.problem_profile.hypotheses.preferred_skill_order)
                if state.problem_profile is not None
                else [],
            },
        )
        registry.execute("list_method_profiles", context, {})
        registry.execute("propose_method_candidates", context, {})

        skills = tuple(
            load_skill(entry.skill_id)
            for entry in discover_skill_catalog()
            if entry.kind == "solving"
        )
        skill_candidates = rank_solving_skills(
            skills=skills,
            features=state.equation_features,
            method_candidates=tuple(state.method_candidates),
        )
        if not skill_candidates:
            skill_candidates = tuple(
                SkillCandidate(
                    skill_id=skill.config.skill_id,
                    title=skill.config.description,
                    score=0,
                    preferred_method_id=skill.config.preferred_method_id,
                )
                for skill in skills
            )
        state.skill_candidates = list(skill_candidates)
        skill_order = tuple(candidate.skill_id for candidate in skill_candidates)
        selected_skill_id = self._select_skill_id(state, skill_candidates)
        selected_skill = load_skill(selected_skill_id) if selected_skill_id is not None else None
        selected_method_id = self._select_method_id(state, selected_skill)

        state.active_solving_skill = None
        state.selected_skill_id = selected_skill_id
        state.selected_method_id = selected_method_id
        state.attempt_state.active_skill = None
        state.attempt_state.skill_priority = skill_order
        self._sync_attempt_context(state)
        logger.info(
            "Attempt %s prepared solving skill=%s initial method hypothesis=%s skill_order=%s",
            attempt,
            selected_skill_id,
            selected_method_id,
            ",".join(skill_order) or "none",
        )
        return False

    def _run_attempt(
        self,
        context: ToolContext,
        registry: ToolRegistry,
        attempt: int,
        max_tool_turns: int,
    ) -> bool:
        state = context.state
        logger.info("Attempt %s entering node=run_attempt", attempt)
        if state.selected_skill_id is None:
            raise RuntimeError("Attempt execution requires a selected solving skill.")
        solving_skill = load_skill(state.selected_skill_id)
        self._activate_solving_skill(
            state,
            attempt=attempt,
            skill=solving_skill,
            reason="enter solving skill stage",
        )
        registry.execute(
            "search_method_guidance",
            context,
            {
                "query": f"{state.problem.name} {solving_skill.config.skill_id} active search",
                "stage": "active",
                "node_stage": "run_attempt",
                "skill_id": solving_skill.config.skill_id,
                "skill_ids": list(state.attempt_state.skill_priority),
            },
        )
        self._sync_attempt_context(state)
        current_plan = self._build_empty_agentic_plan(attempt)
        used_llm = False

        for _ in range(max_tool_turns):
            decision = self._select_next_tool_step(
                context,
                registry,
                attempt,
                current_plan,
            )
            used_llm = used_llm or decision.used_llm
            if decision.finish_requested or decision.step is None:
                break
            current_plan = SolutionPlan(
                objective=current_plan.objective,
                steps=(*current_plan.steps, decision.step),
                stop_condition=current_plan.stop_condition,
            )
            registry.execute(
                decision.step.tool_name,
                context,
                decision.step.arguments,
            )

        self._deactivate_solving_skill(
            state,
            attempt=attempt,
            reason="solving skill stage complete",
        )
        registry.execute(
            "search_method_guidance",
            context,
            {
                "query": f"{state.problem.name} exact verification consolidation",
                "stage": "active",
                "node_stage": "run_attempt",
                "skill_id": None,
                "skill_ids": list(state.attempt_state.skill_priority),
            },
        )
        verify_step = self._make_forced_verify_step()
        registry.execute(
            verify_step.tool_name,
            context,
            verify_step.arguments,
        )
        current_plan = SolutionPlan(
            objective=current_plan.objective,
            steps=(*current_plan.steps, verify_step),
            stop_condition=current_plan.stop_condition,
        )

        state.plans.append(current_plan)
        state.attempt_state.profile_equation = (
            str(state.reduction.reduced_equation) if state.reduction is not None else None
        )
        state.attempt_state.accepted_branches = [
            solution for solution in state.candidate_solutions if solution.verified and solution.branch_type != "trivial"
        ]
        state.attempt_state.rejected_branches = [
            solution for solution in state.candidate_solutions if solution not in state.attempt_state.accepted_branches
        ]
        state.attempt_state.rejection_reasons = self._build_rejection_reasons(
            state,
            state.attempt_state.rejected_branches,
        )
        state.attempt_state.parameter_constraints = self._collect_parameter_constraints(state.candidate_solutions)
        state.attempt_state.normalization_choices = self._collect_normalization_choices(state)
        state.attempt_state.equivalence_map = {
            family.family_id: family.member_solution_ids for family in state.solution_families
        }

        score = score_attempt_state(state, attempt)
        state.attempt_scores.append(score)
        logger.info(
            "Attempt %s completed node=run_attempt raw_candidates=%s accepted_branches=%s unique_families=%s",
            attempt,
            len(state.candidate_solutions),
            len(state.attempt_state.accepted_branches),
            len(state.solution_families),
        )
        return used_llm

    def _evaluate_and_decide(
        self,
        context: ToolContext,
        registry: ToolRegistry,
        attempt: int,
        max_attempts_per_skill: int,
        max_skill_replacements: int,
    ) -> bool:
        state = context.state
        logger.info("Attempt %s entering node=evaluate_and_decide", attempt)
        registry.execute(
            "search_method_guidance",
            context,
            {
                "query": f"{state.problem.name} exactness review active stage",
                "stage": "active",
                "node_stage": "evaluate_and_decide",
                "skill_id": None,
                "skill_ids": list(state.attempt_state.skill_priority),
            },
        )
        verification = self._build_verification_result(state, attempt)
        state.verification_result = verification
        state.attempt_state.verification_snapshots.append(
            VerificationSnapshot(
                attempt=attempt,
                raw_verified_count=verification.raw_verified_count,
                unique_family_count=verification.unique_family_count,
                failed_checks=verification.failed_checks,
                warnings=verification.warnings,
            )
        )

        review = self._build_llm_review(context, attempt)
        if review is None:
            logger.error(
                "Attempt %s review stage returned no parseable JSON payload. See provider logs for the raw preview.",
                attempt,
            )
            raise RuntimeError("Review LLM call failed: no review payload was returned.")
        state.review_result = review
        state.reviews.append(review)

        pivot = self._build_pivot_decision(state, attempt, max_attempts_per_skill, max_skill_replacements)
        state.pivot_decision = pivot
        state.skill_history.append(
            SkillHistoryEntry(
                attempt=attempt,
                skill_id="orchestrator",
                action="decision",
                reason=pivot.reason_code or "accepted_solution_family",
            )
        )

        logger.info(
            "Attempt %s completed node=evaluate_and_decide verification_status=%s review_accept=%s pivot=%s",
            attempt,
            verification.status,
            review.accepted,
            pivot.decision_type,
        )

        self._archive_attempt(state)
        return True

    @staticmethod
    def _build_empty_agentic_plan(attempt: int) -> SolutionPlan:
        return SolutionPlan(
            objective=(
                "Iteratively choose the next deterministic math tool inside the selected solving skill, "
                f"then run the deterministic exact-verification gate (attempt {attempt})."
            ),
            steps=(),
            stop_condition="Stop after finish is requested and the deterministic verification gate is executed.",
        )

    @staticmethod
    def _make_forced_verify_step() -> PlanStep:
        return PlanStep(
            title="Consolidate and verify branches",
            tool_name="verify_solutions",
            arguments={},
            rationale="Every attempt must end with deterministic verification and branch consolidation in the original PDE.",
            success_signal="Exact branches are either confirmed or rejected explicitly.",
            evidence=(),
        )

    def _select_next_tool_step(
        self,
        context: ToolContext,
        registry: ToolRegistry,
        attempt: int,
        current_plan: SolutionPlan,
    ) -> ToolSelectionDecision:
        provider = self._require_provider()
        state = context.state
        allowed_tools = self._allowed_tools_for_current_stage(state, registry)
        attempt_strategy = self._render_attempt_strategy(state)
        payload = provider.call_with_tools(
            messages=[
                {"role": "system", "content": load_role_prompt("tool_agent_system.md")},
                {
                    "role": "user",
                    "content": (
                        f"Attempt: {attempt}\n"
                        f"Node policy:\n{load_node_policy('run_attempt.md')}\n"
                        f"Equation: {state.problem.name}\n"
                        f"Zero-form PDE: {state.problem.equation}\n"
                        f"Problem profile:\n{self._render_problem_profile(state)}\n"
                        f"Attempt strategy:\n{attempt_strategy}\n"
                        f"Active solving skill metadata:\n{self._render_skill_metadata(state.active_solving_skill)}\n"
                        f"Skill guidance:\n{self._render_activated_skill(state)}\n"
                        f"Skill ranking:\n{self._render_skill_candidates(state)}\n"
                        f"Initial method hypothesis: {state.selected_method_id or 'none'}\n"
                        f"Method candidates:\n{self._render_method_candidates(state)}\n"
                        f"Current attempt steps:\n{self._render_plan(current_plan)}\n"
                        f"Knowledge packet:\n{self._render_knowledge(state)}\n"
                        f"Attempt history:\n{self._render_attempt_history_summary(state)}\n"
                        f"Recent executions:\n{self._render_recent_executions(state)}\n"
                        f"Unique verified families:\n{self._render_families(state)}\n"
                        f"Candidate solutions:\n{self._render_candidates(state)}\n"
                        f"Allowed tools: {', '.join(registry.available_tool_names(allowed_tools=allowed_tools))}\n"
                        "Choose the single best next tool call. Use finish only when you are ready to stop the attempt."
                    ),
                },
            ],
            tools=registry.schema(allowed_tools=allowed_tools),
        )
        if payload is None or not payload.tool_calls:
            raise RuntimeError("Tool-selection LLM call failed: no tool call was returned.")

        selected_call = payload.tool_calls[0]
        if selected_call.name == "finish":
            return ToolSelectionDecision(step=None, used_llm=True, finish_requested=True)

        allowed = set(registry.available_tool_names(allowed_tools=allowed_tools))
        allowed.discard("finish")
        if selected_call.name not in allowed:
            raise RuntimeError(f"Tool-selection LLM call returned an unknown tool: {selected_call.name}")

        arguments = dict(selected_call.arguments)
        if selected_call.name in {"balance_profile_method", "run_profile_method"} and not arguments.get("profile_id"):
            if state.selected_method_id is not None:
                arguments["profile_id"] = state.selected_method_id
        if selected_call.name == "run_profile_method" and state.selected_method_id is None:
            raise RuntimeError("Tool-selection requested run_profile_method without an initial method hypothesis.")

        step = PlanStep(
            title=selected_call.name.replace("_", " ").title(),
            tool_name=selected_call.name,
            arguments=arguments,
            rationale=_sanitize_llm_text(payload.content or "")
            or "LLM selected the next tool call after inspecting the current solver state.",
            success_signal="The tool execution updates the current solving-skill state for the next decision.",
            evidence=self._build_step_evidence(state, selected_call.name, arguments),
        )
        return ToolSelectionDecision(step=step, used_llm=True)

    def _build_report_summary(self, state: AgentState) -> tuple[str, bool]:
        provider = self._require_provider()
        payload = provider.parse_structured_json(
            messages=[
                {"role": "system", "content": load_role_prompt("report_system.md")},
                {
                    "role": "user",
                    "content": (
                        "Exact zero-form PDE (already rendered elsewhere in the report; "
                        "do not restate or rewrite it in the summary):\n"
                        f"{state.problem.equation}\n\n"
                        f"{self._render_state_for_llm(state)}"
                    ),
                },
            ],
            schema_name="report_summary",
            schema=REPORT_SUMMARY_SCHEMA,
        )
        if payload is None:
            return self._build_deterministic_report_summary(state), False
        if not self._report_summary_payload_is_valid(payload):
            logger.warning("Report summary payload violated no-formula constraints; using deterministic summary fallback.")
            return self._build_deterministic_report_summary(state), False
        return self._render_report_summary_payload(payload), True

    @staticmethod
    def _render_report_summary_payload(payload: dict[str, object]) -> str:
        sections = (
            ("Literature context", str(payload["literature_context"]).strip()),
            ("Initial method hypothesis", str(payload["initial_hypothesis"]).strip()),
            ("Raw-vs-unique verification", str(payload["raw_vs_unique_verification"]).strip()),
            ("Original-PDE verification", str(payload["original_pde_verification"]).strip()),
            ("Current limitations", str(payload["limitations"]).strip()),
        )
        lines: list[str] = []
        for heading, body in sections:
            if not body:
                continue
            lines.append(f"**{heading}**")
            lines.append("")
            lines.append(_sanitize_llm_text(body))
            lines.append("")
        return "\n".join(lines).strip()

    @staticmethod
    def _report_summary_payload_is_valid(payload: dict[str, object]) -> bool:
        equation_like_patterns = (
            r"Derivative\s*\(",
            r"u_\{?[xt]",
            r"u\(x,\s*t\)",
            r"\\partial",
        )
        for value in payload.values():
            text = str(value)
            for pattern in equation_like_patterns:
                if re.search(pattern, text):
                    return False
        return True

    @staticmethod
    def _build_deterministic_report_summary(state: AgentState) -> str:
        method = state.selected_method_id or "none"
        skill = state.selected_skill_id or "none"
        raw_verified = [
            solution
            for solution in state.candidate_solutions
            if solution.verified and solution.branch_type == "nontrivial"
        ]
        verification = state.verification_result
        primary_family = state.solution_families[0] if state.solution_families else None
        class_tags = ", ".join(state.problem_profile.derived_features.candidate_class_tags) if state.problem_profile else "none"
        family_note_ids = [
            getattr(getattr(note, "meta", None), "record_id", "unknown")
            for note in state.knowledge_packet.equation_family_notes[:2]
        ]
        family_notes = ", ".join(family_note_ids) or "none"
        supporting_conditions = ", ".join(verification.supporting_conditions) if verification is not None else "none"
        lines = [
            "**Literature context**",
            "",
            (
                f"The equation was profiled as classes={class_tags}. "
                f"Consulted equation-family notes: {family_notes}."
            ),
            "",
            "**Initial method hypothesis**",
            "",
            (
                f"The workflow started from method {method} under solving skill {skill}. "
                "This was treated as a starting hypothesis rather than a proof that the family must succeed."
            ),
            "",
            "**Raw-vs-unique verification**",
            "",
            (
                f"The solver produced {len(state.candidate_solutions)} algebraic branch(es); "
                f"{len(raw_verified)} raw verified nonconstant branch(es) collapsed to "
                f"{len(state.solution_families)} unique exact family(ies)."
            ),
            "",
            "**Original-PDE verification**",
            "",
            (
                f"Deterministic verification returned status="
                f"{verification.status if verification is not None else 'unknown'} with machine judgement="
                f"{verification.machine_judgement if verification is not None else 'unknown'}. "
                f"Supporting conditions: {supporting_conditions}."
            ),
            "",
            "**Current limitations**",
            "",
            (
                "The report describes special exact solutions within the implemented traveling-wave "
                "ansatz families only. "
                f"{'A verified exact family remains available.' if primary_family is not None else 'No verified family was accepted.'}"
            ),
        ]
        return "\n".join(lines)

    def _build_llm_review(
        self,
        context: ToolContext,
        attempt: int,
    ) -> ReviewFeedback | None:
        state = context.state
        provider = self._require_provider()
        attempt_strategy = self._render_attempt_strategy(state)
        payload = provider.parse_structured_json(
            messages=[
                {"role": "system", "content": load_role_prompt("review_system.md")},
                {
                    "role": "user",
                    "content": (
                        f"Attempt: {attempt}\n"
                        f"Node policy:\n{load_node_policy('evaluate_and_decide.md')}\n"
                        f"Attempt strategy:\n{attempt_strategy}\n"
                        f"Problem profile:\n{self._render_problem_profile(state)}\n"
                        f"Attempt score:\n{self._render_attempt_score(state.attempt_scores[-1])}\n"
                        f"Plan:\n{self._render_plan(state.plans[-1])}\n"
                        f"Review context:\n{self._render_review_knowledge(state)}\n"
                        f"Verification result:\n{self._render_verification_result(state)}\n"
                        f"Execution digest:\n{self._render_review_executions(state)}\n"
                        f"Verified family digest:\n{self._render_review_families(state)}\n"
                        f"Candidate branch digest:\n{self._render_review_candidates(state)}\n"
                        "Return JSON with keys accepted (bool), critique (string), issues (array), next_step_hints (array). "
                        "Keep critique concise. Keep issues and next_step_hints to at most 3 short items each."
                    ),
                },
            ],
            schema_name="review_feedback",
            schema=REVIEW_OUTPUT_SCHEMA,
        )
        if payload is None:
            return None
        return ReviewFeedback(
            accepted=bool(payload.get("accepted")),
            critique=_sanitize_llm_text(str(payload.get("critique", "No critique provided."))) or "No critique provided.",
            issues=tuple(_sanitize_llm_text(str(item)) for item in payload.get("issues", []) if _sanitize_llm_text(str(item))),
            next_step_hints=tuple(
                _sanitize_llm_text(str(item))
                for item in payload.get("next_step_hints", [])
                if _sanitize_llm_text(str(item))
            ),
            machine_judgement="review_ok" if bool(payload.get("accepted")) else "review_retry",
        )

    def _build_verification_result(self, state: AgentState, attempt: int) -> VerificationResult:
        del attempt
        latest_verify = self._latest_execution(state, "verify_solutions")
        if latest_verify is None or latest_verify.raw_result is None or latest_verify.normalized_result is None:
            raise RuntimeError("Verification result requires a normalized verify_solutions payload.")
        normalized_payload = latest_verify.normalized_result
        collapse_payload = normalized_payload.get("equivalence_collapse", normalized_payload)
        decision_payload = normalized_payload.get("verification_decision", normalized_payload)
        raw_result = tuple(latest_verify.raw_result.get("branch_lines", ())) or (
            "No candidate solutions were available for verification.",
        )
        normalized_result = tuple(collapse_payload.get("family_lines", ())) or (
            "No unique exact family passed verification.",
        )
        if not collapse_payload.get("family_lines") and int(decision_payload.get("constant_exact_count", 0) or 0) > 0:
            normalized_result = (
                "Only constant exact branches were verified; no nonconstant wave family passed verification.",
            )
        failed_checks = self._verification_failed_checks(latest_verify)
        warnings = tuple(decision_payload.get("warnings", latest_verify.warnings))
        raw_verified_count = int(decision_payload.get("raw_verified_count", 0) or 0)
        unique_family_count = int(decision_payload.get("unique_family_count", 0) or 0)
        status = str(decision_payload.get("status", latest_verify.status))
        machine_judgement = str(decision_payload.get("machine_judgement", latest_verify.machine_judgement))
        supporting_conditions = tuple(
            decision_payload.get("supporting_conditions", latest_verify.supporting_conditions)
        )
        accepted = status == "accepted" and not failed_checks
        return VerificationResult(
            accepted=accepted,
            raw_result=raw_result,
            normalized_result=normalized_result,
            status=status,
            machine_judgement=machine_judgement,
            supporting_conditions=supporting_conditions,
            warnings=tuple(warnings),
            failed_checks=tuple(failed_checks),
            raw_verified_count=raw_verified_count,
            unique_family_count=unique_family_count,
        )

    def _build_pivot_decision(
        self,
        state: AgentState,
        attempt: int,
        max_attempts_per_skill: int,
        max_skill_replacements: int,
    ) -> PivotDecision:
        verification = state.verification_result
        review = state.review_result
        if verification is None or review is None:
            raise RuntimeError("Pivot decision requires both verification and review results.")

        failure_codes = tuple(dict.fromkeys((*verification.failed_checks, *self._review_failure_codes(review))))
        reason_code = failure_codes[0] if failure_codes else "unsupported_structure"
        has_next_skill = self._has_untried_skill(state)
        replacement_budget_available = self._skill_replacements_used(state) < max_skill_replacements
        same_skill_attempts = self._attempts_for_selected_skill(state)

        if verification.status == "budget_exhausted":
            if has_next_skill and replacement_budget_available:
                return PivotDecision(
                    decision_type="replace_skill",
                    reason_code=reason_code,
                    evidence=("verification pass cap reached", review.critique),
                    failed_checks=failure_codes,
                    confidence=0.75,
                )
            return PivotDecision(
                decision_type="terminate",
                reason_code=reason_code,
                evidence=("verification pass cap reached", review.critique),
                failed_checks=failure_codes,
                confidence=0.85,
            )
        if verification.accepted and review.accepted:
            return PivotDecision(
                decision_type="accept",
                reason_code=None,
                evidence=(
                    f"unique_family_count={verification.unique_family_count}",
                    review.critique,
                ),
                confidence=0.95,
            )
        if has_next_skill and replacement_budget_available:
            return PivotDecision(
                decision_type="replace_skill",
                reason_code=reason_code,
                evidence=(
                    f"raw_verified_count={verification.raw_verified_count}",
                    f"unique_family_count={verification.unique_family_count}",
                    review.critique,
                ),
                failed_checks=failure_codes,
                confidence=0.7,
            )
        if same_skill_attempts >= max_attempts_per_skill:
            return PivotDecision(
                decision_type="terminate",
                reason_code=reason_code,
                evidence=(review.critique,),
                failed_checks=failure_codes,
                confidence=0.8,
            )
        decision_type = "retry_within_skill_strategy" if state.candidate_solutions else "retry_same_skill"
        return PivotDecision(
            decision_type=decision_type,
            reason_code=reason_code,
            evidence=(
                f"raw_verified_count={verification.raw_verified_count}",
                f"unique_family_count={verification.unique_family_count}",
                review.critique,
            ),
            failed_checks=failure_codes,
            confidence=0.6,
        )

    def _archive_attempt(self, state: AgentState) -> None:
        attempt_state = state.current_attempt
        summary = state.review_result.critique if state.review_result is not None else "No review critique recorded."
        state.attempt_history.append(
            AttemptRecord(
                attempt=attempt_state.attempt_id,
                selected_skill_id=attempt_state.selected_skill_id,
                selected_method_id=attempt_state.selected_method_id,
                summary=summary,
                skill_priority=attempt_state.skill_priority,
                rejection_reasons=tuple(attempt_state.rejection_reasons),
                executions=tuple(attempt_state.executions),
                plans=tuple(attempt_state.plans),
                reviews=tuple(attempt_state.reviews),
                attempt_scores=tuple(attempt_state.attempt_scores),
                candidate_solutions=tuple(attempt_state.branch_candidates),
                solution_families=tuple(attempt_state.solution_families),
                verification_result=state.verification_result,
                pivot_decision=state.pivot_decision,
            )
        )

    def _activate_skill(self, skill, *, kind: str) -> ActivatedSkill:
        return ActivatedSkill(
            skill_id=skill.config.skill_id,
            version=skill.config.version,
            description=skill.config.description,
            allowed_tools=tuple(skill.config.allowed_tools),
            preferred_method_id=skill.config.preferred_method_id,
            kind=kind,
        )

    def _activate_solving_skill(
        self,
        state: AgentState,
        *,
        attempt: int,
        skill,
        reason: str,
    ) -> ActivatedSkill:
        activated = self._activate_skill(
            skill,
            kind="solving",
        )
        state.active_solving_skill = activated
        state.selected_skill_id = activated.skill_id
        state.skill_history.append(
            SkillHistoryEntry(
                attempt=attempt,
                skill_id=activated.skill_id,
                action="activate",
                reason=reason,
            )
        )
        logger.info("Attempt %s activated %s skill=%s reason=%s", attempt, activated.kind, activated.skill_id, reason)
        self._sync_attempt_context(state)
        return activated

    def _deactivate_solving_skill(
        self,
        state: AgentState,
        *,
        attempt: int,
        reason: str,
    ) -> None:
        if state.active_solving_skill is None:
            return
        state.skill_history.append(
            SkillHistoryEntry(
                attempt=attempt,
                skill_id=state.active_solving_skill.skill_id,
                action="deactivate",
                reason=reason,
            )
        )
        logger.info(
            "Attempt %s deactivated solving skill=%s reason=%s",
            attempt,
            state.active_solving_skill.skill_id,
            reason,
        )
        state.active_solving_skill = None
        self._sync_attempt_context(state)

    @staticmethod
    def _primary_solving_skill_for_attempt(state: AgentState, attempt: int) -> str | None:
        for entry in state.skill_history:
            if entry.attempt != attempt:
                continue
            if entry.action == "activate":
                return entry.skill_id
        return None

    @staticmethod
    def _attempt_solving_skill_metadata(state: AgentState) -> ActivatedSkill | None:
        if state.active_solving_skill is not None:
            return state.active_solving_skill
        skill_id = state.selected_skill_id or SolverAgent._primary_solving_skill_for_attempt(
            state,
            state.current_attempt.attempt_id,
        )
        if skill_id is None:
            return None
        skill = load_skill(skill_id)
        return ActivatedSkill(
            skill_id=skill.config.skill_id,
            version=skill.config.version,
            description=skill.config.description,
            allowed_tools=tuple(skill.config.allowed_tools),
            preferred_method_id=skill.config.preferred_method_id,
            kind=skill.config.kind,
        )

    @staticmethod
    def _sync_attempt_context(state: AgentState) -> None:
        if state.active_solving_skill is not None:
            state.attempt_state.active_skill = state.active_solving_skill.skill_id
        else:
            state.attempt_state.active_skill = None
        state.attempt_state.selected_skill_id = state.selected_skill_id
        state.attempt_state.selected_method_id = state.selected_method_id

    @staticmethod
    def _select_method_id(
        state: AgentState,
        selected_skill,
    ) -> str | None:
        if selected_skill is not None and selected_skill.config.preferred_method_id is not None:
            return selected_skill.config.preferred_method_id
        if state.method_candidates:
            return state.method_candidates[0].method_id
        return None

    @staticmethod
    def _select_skill_id(
        state: AgentState,
        skill_candidates: tuple[SkillCandidate, ...],
    ) -> str | None:
        tried_skill_ids = {record.selected_skill_id for record in state.attempt_history if record.selected_skill_id}
        for candidate in skill_candidates:
            if candidate.skill_id not in tried_skill_ids:
                return candidate.skill_id
        return skill_candidates[0].skill_id if skill_candidates else None

    @staticmethod
    def _has_untried_skill(state: AgentState) -> bool:
        tried_skill_ids = {record.selected_skill_id for record in state.attempt_history if record.selected_skill_id}
        if state.selected_skill_id is not None:
            tried_skill_ids.add(state.selected_skill_id)
        return any(candidate.skill_id not in tried_skill_ids for candidate in state.skill_candidates)

    @staticmethod
    def _skill_replacements_used(state: AgentState) -> int:
        sequence = [record.selected_skill_id for record in state.attempt_history if record.selected_skill_id]
        if state.selected_skill_id is not None:
            sequence.append(state.selected_skill_id)
        if not sequence:
            return 0
        replacements = 0
        previous = sequence[0]
        for skill_id in sequence[1:]:
            if skill_id != previous:
                replacements += 1
                previous = skill_id
        return replacements

    @staticmethod
    def _attempts_for_selected_skill(state: AgentState) -> int:
        selected_skill_id = state.selected_skill_id
        if selected_skill_id is None:
            return state.current_attempt.attempt_id
        prior_attempts = sum(1 for record in state.attempt_history if record.selected_skill_id == selected_skill_id)
        return prior_attempts + 1

    @staticmethod
    def _render_attempt_strategy(state: AgentState) -> str:
        return describe_attempt_strategy(
            selected_skill_id=state.selected_skill_id,
            selected_method_id=state.selected_method_id,
            skill_priority=state.current_attempt.skill_priority,
        )

    @staticmethod
    def _render_skill_metadata(skill: ActivatedSkill | None) -> str:
        if skill is None:
            return "None."
        return (
            f"skill_id={skill.skill_id}, version={skill.version}, kind={skill.kind}, "
            f"allowed_tools={skill.allowed_tools}, preferred_method_id={skill.preferred_method_id or 'none'}"
        )

    @staticmethod
    def _observed_operators(features) -> tuple[str, ...]:
        operators: list[str] = []
        if features.max_t_order:
            operators.append("time_derivative")
        if features.max_x_order >= 2:
            operators.append("diffusion")
        if features.max_x_order >= 3:
            operators.append("dispersion")
        if "burgers-like" in features.equation_classes:
            operators.append("convective_nonlinearity")
        return tuple(operators)

    @staticmethod
    def _observed_nonlinear_terms(state: AgentState) -> tuple[str, ...]:
        nonlinear_terms: list[str] = []
        for term in state.problem.equation.expand().as_ordered_terms():
            rendered = str(term)
            if "u(x, t)**" in rendered or ("u(x, t)" in rendered and "Derivative(u(x, t), x)" in rendered):
                nonlinear_terms.append(rendered)
        return tuple(dict.fromkeys(nonlinear_terms))

    @staticmethod
    def _structural_hints(features) -> list[str]:
        hints: list[str] = []
        if "reaction-diffusion" in features.equation_classes:
            hints.append("diffusion plus polynomial reaction suggests front-search regime")
        if "burgers-like" in features.equation_classes:
            hints.append("convective derivative coupling suggests shock-like reduced structure")
        if "kdv-like" in features.equation_classes:
            hints.append("third-order dispersive structure suggests solitary-wave profiles")
        return hints or ["traveling-wave finite-profile search remains admissible"]

    @staticmethod
    def _default_skill_order(features) -> tuple[str, ...]:
        order: list[str] = []
        if any(tag in features.equation_classes for tag in ("reaction-diffusion", "fisher-like")):
            order.append("logistic")
        if "burgers-like" in features.equation_classes:
            order.append("riccati")
        if any(tag in features.equation_classes for tag in ("kdv-like", "mkdv-like", "newell-whitehead")):
            order.append("tanh")
        if "solitary-like" in features.expected_wave_behaviors:
            order.append("dispersive_solitary")
        for skill_id in ("logistic", "tanh", "riccati", "dispersive_solitary"):
            if skill_id not in order:
                order.append(skill_id)
        return tuple(order)

    @staticmethod
    def _build_rejection_reasons(state: AgentState, rejected_branches: list[ExactSolution]) -> list[str]:
        reasons: list[str] = []
        if state.reduction is None:
            reasons.append("reduction_not_admissible")
        if not state.candidate_solutions:
            reasons.append("no_family_match")
        for solution in rejected_branches:
            if solution.branch_type == "trivial":
                reasons.append("duplicate_branch")
                continue
            if not SolverAgent._is_symbolically_zero(solution.original_residual):
                reasons.append("residual_not_zero")
                continue
            if solution.verified and SolverAgent._has_inconsistent_constraints(solution.parameter_constraints):
                reasons.append("inconsistent_constraints")
                continue
            reasons.append("unsupported_structure")
        if not state.solution_families and "no_family_match" not in reasons:
            reasons.append("no_family_match")
        return list(dict.fromkeys(reason for reason in reasons if reason in FAILURE_TAXONOMY))

    @staticmethod
    def _collect_parameter_constraints(solutions: list[ExactSolution]) -> list[str]:
        constraints: list[str] = []
        for solution in solutions:
            for constraint in solution.parameter_constraints:
                if constraint not in constraints:
                    constraints.append(constraint)
        return constraints

    @staticmethod
    def _collect_normalization_choices(state: AgentState) -> list[str]:
        choices: list[str] = []
        if state.reduction is not None:
            choices.append("traveling-wave reduction normalized to U(z)")
        for family in state.solution_families:
            note = f"{family.family_id}: representative={family.representative_solution_id}"
            if note not in choices:
                choices.append(note)
        return choices

    @staticmethod
    def _latest_execution(state: AgentState, tool_name: str):
        for execution in reversed(state.executions):
            if execution.tool_name == tool_name and execution.attempt == state.current_attempt.attempt_id:
                return execution
        return None

    @staticmethod
    def _review_failure_codes(review: ReviewFeedback) -> tuple[str, ...]:
        mapped: list[str] = []
        for issue in review.issues:
            lowered = issue.lower()
            if "no unique verified" in lowered or "no verified famil" in lowered:
                mapped.append("no_family_match")
            elif "residual" in lowered or "original pde" in lowered:
                mapped.append("residual_not_zero")
            elif "alternative" in lowered or "fixation" in lowered:
                mapped.append("unsupported_structure")
            elif "constraint" in lowered:
                mapped.append("inconsistent_constraints")
            elif "equivalence" in lowered or "duplicate" in lowered:
                mapped.append("ambiguous_equivalence")
            else:
                mapped.append("unsupported_structure")
        return tuple(dict.fromkeys(code for code in mapped if code in FAILURE_TAXONOMY))

    @staticmethod
    def _verification_failed_checks(latest_verify) -> tuple[str, ...]:
        if latest_verify.normalized_result is None:
            return ()
        normalized_payload = latest_verify.normalized_result.get(
            "verification_decision",
            latest_verify.normalized_result,
        )
        normalized_failed = tuple(normalized_payload.get("failed_checks", ()))
        return tuple(dict.fromkeys(code for code in normalized_failed if code in FAILURE_TAXONOMY))

    @staticmethod
    def _has_inconsistent_constraints(constraints: tuple[str, ...]) -> bool:
        return any(
            marker in constraint.lower()
            for constraint in constraints
            for marker in ("inconsistent", "contradiction", "impossible")
        )

    @staticmethod
    def _is_symbolically_zero(expression) -> bool:
        if expression == 0:
            return True
        try:
            zero_equivalence = expression.equals(0)
        except Exception:
            return False
        return zero_equivalence is True

    @staticmethod
    def _allowed_tools_for_current_stage(
        state: AgentState,
        registry: ToolRegistry,
    ) -> tuple[str, ...] | None:
        if state.active_solving_skill is None:
            return None
        allowed_tools = list(state.active_solving_skill.allowed_tools)
        if state.current_attempt.verification_pass_count >= state.current_attempt.max_verification_passes:
            allowed_tools = [tool_name for tool_name in allowed_tools if tool_name != "verify_solutions"]
        resolved = tuple(allowed_tools)
        return resolved if resolved else registry.available_tool_names(allowed_tools=resolved)

    @staticmethod
    def _render_recent_executions(state: AgentState) -> str:
        return "\n".join(execution.render_for_prompt() for execution in state.executions[-8:]) or "None."

    @staticmethod
    def _render_knowledge(state: AgentState) -> str:
        if state.knowledge_packet.total_records() == 0 and not state.knowledge_packet.coverage_gaps:
            return "None."
        return render_knowledge_packet(state.knowledge_packet)

    @staticmethod
    def _render_review_knowledge(state: AgentState) -> str:
        packet = state.knowledge_packet
        if not packet.review_rules and not packet.evidence_lines and not packet.coverage_gaps:
            return "None."
        review_packet = KnowledgePacket(
            stage=packet.stage,
            node_stage=packet.node_stage,
            skill_id=packet.skill_id,
            skill_ids=packet.skill_ids,
            review_rules=packet.review_rules[:2],
            evidence_lines=packet.evidence_lines[:4],
            coverage_gaps=packet.coverage_gaps[:2],
            record_ids=tuple(record.meta.record_id for record in packet.review_rules[:2]),
        )
        return render_knowledge_packet(review_packet, max_records_per_type=2, max_evidence_per_record=2)

    @staticmethod
    def _render_candidates(state: AgentState) -> str:
        if not state.candidate_solutions:
            return "None."
        return "\n".join(
            f"- {solution.solution_id}: {solution.method_title}, branch={solution.branch_type}, verified={solution.verified}, "
            f"degree={solution.degree}, R_ODE={solution.reduced_residual}, R_PDE={solution.original_residual}, "
            f"u={solution.canonical_field_solution}"
            for solution in state.candidate_solutions
        )

    @staticmethod
    def _render_review_candidates(state: AgentState) -> str:
        if not state.candidate_solutions:
            return "None."
        verified = [solution for solution in state.candidate_solutions if solution.verified]
        nonconstant_verified = sum(1 for solution in verified if solution.branch_type != "constant")
        sample = verified[:3] if verified else list(state.candidate_solutions[:3])
        lines = [
            (
                f"counts: total={len(state.candidate_solutions)}, verified={len(verified)}, "
                f"nonconstant_verified={nonconstant_verified}"
            )
        ]
        lines.extend(
            (
                f"- {solution.solution_id}: method={solution.method_title}, branch={solution.branch_type}, "
                f"verified={solution.verified}, degree={solution.degree}, "
                f"R_ODE={solution.reduced_residual}, R_PDE={solution.original_residual}, "
                f"constraints={solution.parameter_constraints or ('none',)}"
            )
            for solution in sample
        )
        omitted = len(state.candidate_solutions) - len(sample)
        if omitted > 0:
            lines.append(f"- omitted_branches={omitted}")
        return "\n".join(lines)

    @staticmethod
    def _render_families(state: AgentState) -> str:
        if not state.solution_families:
            return "None."
        solution_map = {solution.solution_id: solution for solution in state.candidate_solutions}
        return "\n".join(
            (
                f"- {family.family_id}: representative={solution_map[family.representative_solution_id].canonical_field_solution}, "
                f"raw_verified={family.raw_verified_count}, stationary={family.is_stationary}, "
                f"front_like={family.front_like_status}, notes={family.family_notes or ('none',)}"
            )
            for family in state.solution_families
        )

    @staticmethod
    def _render_review_families(state: AgentState) -> str:
        if not state.solution_families:
            return "None."
        return "\n".join(
            (
                f"- {family.family_id}: representative_solution_id={family.representative_solution_id}, "
                f"raw_verified={family.raw_verified_count}, stationary={family.is_stationary}, "
                f"front_like={family.front_like_status}, notes={family.family_notes or ('none',)}"
            )
            for family in state.solution_families[:3]
        )

    @staticmethod
    def _render_plan(plan: SolutionPlan) -> str:
        step_lines = []
        for step in plan.steps:
            line = f"- {step.title}: tool={step.tool_name}, arguments={step.arguments}, success={step.success_signal}"
            if step.evidence:
                line += f", evidence={step.evidence}"
            step_lines.append(line)
        return "\n".join([f"Objective: {plan.objective}", *step_lines, f"Stop condition: {plan.stop_condition}"])

    @staticmethod
    def _render_state_for_llm(state: AgentState) -> str:
        solving_skill = SolverAgent._attempt_solving_skill_metadata(state)
        lines = [
            f"Equation: {state.problem.name}",
            f"Exact zero-form PDE: {state.problem.equation}",
            f"Independent variables: x={state.problem.x}, t={state.problem.t}",
            f"Field: {state.problem.field}",
            f"Problem profile: {state.problem_profile}",
            f"Attempt strategy: {SolverAgent._render_attempt_strategy(state)}",
            f"Attempt solving skill: {solving_skill.skill_id if solving_skill is not None else None}",
            "Method candidates:",
            SolverAgent._render_method_candidates(state),
            "Skill candidates:",
            SolverAgent._render_skill_candidates(state),
            "Verification result:",
            SolverAgent._render_verification_result(state),
            "Attempt history summary:",
            SolverAgent._render_attempt_history_summary(state),
            "Execution trace:",
        ]
        lines.extend(execution.render_for_prompt() for execution in state.executions)
        lines.append("Unique verified families:")
        lines.append(SolverAgent._render_families(state))
        lines.append("Candidate solutions:")
        lines.append(SolverAgent._render_candidates(state))
        return "\n".join(lines)

    @staticmethod
    def _render_method_candidates(state: AgentState) -> str:
        if not state.method_candidates:
            return "None."
        return "\n".join(
            f"- {candidate.method_id}: score={candidate.score}, reasons={candidate.reasons}, support={candidate.support_record_ids or ('none',)}"
            for candidate in state.method_candidates[:4]
        )

    @staticmethod
    def _render_skill_candidates(state: AgentState) -> str:
        if not state.skill_candidates:
            return "None."
        return "\n".join(
            f"- {candidate.skill_id}: score={candidate.score}, preferred_method={candidate.preferred_method_id or 'none'}, "
            f"reasons={candidate.reasons or ('none',)}"
            for candidate in state.skill_candidates
        )

    @staticmethod
    def _render_activated_skill(state: AgentState) -> str:
        return SolverAgent._render_skill_guidance(state.active_solving_skill)

    @staticmethod
    def _render_skill_guidance(skill: ActivatedSkill | None) -> str:
        if skill is None:
            return "None."
        return render_skill_guidance(skill.skill_id)

    @staticmethod
    def _render_review_executions(state: AgentState) -> str:
        if not state.executions:
            return "None."
        return "\n".join(
            (
                f"- {execution.tool_name}: status={execution.status}, "
                f"machine_judgement={execution.machine_judgement}, summary={execution.summary}"
            )
            for execution in state.executions[-6:]
        )

    @staticmethod
    def _render_problem_profile(state: AgentState) -> str:
        profile = state.problem_profile
        if profile is None:
            return "None."
        return (
            f"Observed facts: operators={profile.observed_facts.operators}, "
            f"nonlinear_terms={profile.observed_facts.nonlinear_terms}, "
            f"derivative_signature={profile.observed_facts.derivative_signature}, "
            f"max_x_order={profile.observed_facts.max_x_order}, max_t_order={profile.observed_facts.max_t_order}, "
            f"nonlinear_degree={profile.observed_facts.nonlinear_degree}\n"
            f"Derived features: classes={profile.derived_features.candidate_class_tags}, "
            f"wave_behavior={profile.derived_features.expected_wave_behavior}, "
            f"traveling_wave_admissible={profile.derived_features.traveling_wave_admissible}, "
            f"hints={profile.derived_features.structural_hints}\n"
            f"Hypotheses: likely_family_regime={profile.hypotheses.likely_family_regime}, "
            f"preferred_skill_order={profile.hypotheses.preferred_skill_order}, "
            f"constraint_pattern={profile.hypotheses.likely_constraint_pattern}"
        )

    @staticmethod
    def _render_verification_result(state: AgentState) -> str:
        if state.verification_result is None:
            return "None."
        result = state.verification_result
        return (
            f"status={result.status}, machine_judgement={result.machine_judgement}, "
            f"raw_verified_count={result.raw_verified_count}, unique_family_count={result.unique_family_count}, "
            f"failed_checks={result.failed_checks or ('none',)}, warnings={result.warnings or ('none',)}"
        )

    @staticmethod
    def _render_attempt_history_summary(state: AgentState) -> str:
        if not state.attempt_history:
            return "None."
        return "\n".join(
            (
                f"- attempt={record.attempt}, skill={record.selected_skill_id or 'none'}, "
                f"initial_hypothesis={record.selected_method_id or 'none'}, "
                f"families={len(record.solution_families)}, summary={record.summary}"
            )
            for record in state.attempt_history[-3:]
        )

    @staticmethod
    def _render_attempt_score(score: AttemptScore) -> str:
        return f"- attempt={score.attempt}, total={score.total_score}, verdict={score.verdict}, components={score.component_lines}"

    @staticmethod
    def _build_step_evidence(state: AgentState, tool_name: str, arguments: dict[str, object]) -> tuple[str, ...]:
        evidence: list[str] = []
        if state.problem_profile is not None:
            evidence.append(f"problem classes={state.problem_profile.derived_features.candidate_class_tags}")
        if state.method_candidates:
            top = state.method_candidates[0]
            evidence.append(f"top ranked method={top.method_id} (score={top.score})")
        if state.skill_candidates:
            top_skill = state.skill_candidates[0]
            evidence.append(f"top skill={top_skill.skill_id} (score={top_skill.score})")
        if state.selected_method_id:
            evidence.append(f"initial method hypothesis={state.selected_method_id}")
        if state.selected_skill_id:
            evidence.append(f"selected skill={state.selected_skill_id}")
        if state.active_solving_skill is not None:
            evidence.append(f"active skill={state.active_solving_skill.skill_id}")
        if tool_name in {"propose_method_candidates", "run_profile_method", "balance_profile_method"}:
            profile_id = str(arguments.get("profile_id", ""))
            if profile_id:
                matching = next((candidate for candidate in state.method_candidates if candidate.method_id == profile_id), None)
                if matching is not None:
                    evidence.append(f"profile score={matching.score}")
                    if matching.support_record_ids:
                        evidence.append(f"support records={matching.support_record_ids}")
        elif tool_name == "reduce_traveling_wave" and state.knowledge_packet.total_records():
            evidence.append(f"support records={state.knowledge_packet.consulted_record_ids()[:4]}")
        return tuple(evidence)
