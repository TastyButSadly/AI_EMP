from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re
from typing import TypeVar

from ai_emp.infra.paths import data_root
from ai_emp.knowledge.types import (
    BenchmarkCase,
    EquationFamilyNote,
    KnowledgePacket,
    KnowledgeRecordMeta,
    MethodCard,
    MethodPlaybook,
    ReviewRule,
)
from ai_emp.solver.types import EquationFeatures


METHOD_CARDS: tuple[MethodCard, ...] = (
    MethodCard(
        method_id="traveling_wave",
        title="Traveling-Wave Reduction",
        summary="Reduces a PDE in x,t to an ODE in z=x-ct before any exact-solution method is applied.",
        applicability="Useful when the equation is translation-invariant in x and t and front or solitary waves are expected.",
        preferred_equation_classes=("reaction-diffusion", "burgers-like", "kdv-like", "mkdv-like"),
        auxiliary_family="reduction_only",
        parameter_domain=(),
        paper_style_steps=(
            "Write the PDE in zero form.",
            "Substitute u(x,t)=U(z), z=x-ct.",
            "Use chain rules to convert partial derivatives to ordinary derivatives.",
            "Study the reduced ODE and choose a finite ansatz family.",
        ),
        source_hint="Standard first step in Kudryashov-style exact-solution papers.",
    ),
    MethodCard(
        method_id="modified_kudryashov_logistic",
        title="Modified Kudryashov Logistic Method",
        summary="Uses a polynomial ansatz in Q(z) where Q' = alpha*Q*(1-Q).",
        applicability="Good for reaction-diffusion and front-type equations after a traveling-wave reduction.",
        preferred_equation_classes=("reaction-diffusion", "fisher-like", "scaled-fisher-like"),
        auxiliary_family="logistic",
        parameter_domain=("alpha != 0", "real-valued branch required for exact real solutions"),
        paper_style_steps=(
            "Select the logistic simplest equation for Q(z).",
            "Apply the dominant-balance rule to choose the ansatz degree.",
            "Assume U(z)=A0+A1 Q+A2 Q^2+...",
            "Substitute into the reduced ODE.",
            "Collect powers of Q and solve the algebraic system for A_i, alpha, c.",
            "Recover u(x,t) and verify the residual in the original PDE.",
        ),
        source_hint="Aligned with Vitanov et al. (2010) on the modified method of simplest equation.",
        source_url="https://doi.org/10.1016/j.amc.2010.03.102",
    ),
    MethodCard(
        method_id="general_riccati",
        title="General Riccati Simplest-Equation Method",
        summary="Uses a polynomial ansatz in R(z) where R' = r0 + r1*R + r2*R^2.",
        applicability="Good for Burgers-type and mixed convective-diffusive reductions that fit a Riccati auxiliary law.",
        preferred_equation_classes=("burgers-like", "reaction-diffusion", "mixed-convective"),
        auxiliary_family="riccati",
        parameter_domain=("r2 != 0", "discriminant >= 0 for the canonical tanh branch"),
        paper_style_steps=(
            "Choose a Riccati auxiliary equation.",
            "Apply the dominant-balance rule to choose the ansatz degree.",
            "Represent U(z) as a low-degree polynomial in R(z).",
            "Substitute and solve the induced algebraic compatibility system.",
            "Recover the canonical Riccati branch and verify it in the original PDE.",
        ),
        source_hint="Aligned with Vitanov and Dimitrova (2010) on Bernoulli/Riccati simplest equations.",
        source_url="https://doi.org/10.1016/j.cnsns.2009.08.011",
    ),
    MethodCard(
        method_id="tanh_sech2",
        title="Tanh / Sech^2 Simplest-Equation Method",
        summary="Uses a polynomial ansatz in Y(z) where Y' = alpha*(1-Y^2).",
        applicability="Good for solitary-wave reductions, including KdV-like, mKdV-like, and Burgers-type balances.",
        preferred_equation_classes=("kdv-like", "mkdv-like", "burgers-like", "newell-whitehead"),
        auxiliary_family="tanh",
        parameter_domain=("alpha != 0", "real-valued branch required for exact real solutions"),
        paper_style_steps=(
            "Choose the tanh-profile simplest equation.",
            "Apply the dominant-balance rule to choose the ansatz degree.",
            "Represent U(z) as a low-degree polynomial in Y.",
            "Substitute and solve the coefficient system.",
            "Recover a tanh or sech^2 profile and verify it in the original PDE.",
        ),
        source_hint="Aligned with Fan (2000) on the extended tanh-function method.",
        source_url="https://doi.org/10.1016/S0375-9601(00)00425-8",
    ),
)


RUNTIME_RECORD_TYPES = {"method_playbook", "equation_family_note", "review_rule", "benchmark_case"}
DEFAULT_TOP_K_BY_TYPE = {
    "method_playbook": 2,
    "equation_family_note": 2,
    "review_rule": 2,
    "benchmark_case": 2,
}
SKILL_METHOD_HINTS = {
    "dispersive_solitary": "tanh_sech2",
    "logistic": "modified_kudryashov_logistic",
    "riccati": "general_riccati",
    "tanh": "tanh_sech2",
}
DATA_DIR = data_root() / "corpus"
TRecord = TypeVar("TRecord", MethodPlaybook, EquationFamilyNote, ReviewRule, BenchmarkCase)


@lru_cache(maxsize=1)
def load_runtime_records() -> tuple[MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase, ...]:
    manifest = _load_manifest()
    records: list[MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase] = []
    for item in manifest:
        meta = _coerce_meta(item)
        if meta.review_status != "approved" or meta.record_type not in RUNTIME_RECORD_TYPES:
            continue
        payload = _load_note_payload(DATA_DIR / "notes" / meta.note_file)
        record = _build_runtime_record(meta, payload)
        if record is not None:
            records.append(record)
    return tuple(records)

def retrieve_knowledge(
    query: str = "",
    *,
    features: EquationFeatures | None = None,
    stage: str = "active",
    node_stage: str | None = None,
    skill_id: str | None = None,
    skill_ids: tuple[str, ...] = (),
    top_k_by_type: dict[str, int] | None = None,
) -> KnowledgePacket:
    runtime_records = load_runtime_records()
    resolved_stage = stage if stage in {"routing", "active"} else "active"
    resolved_skill_ids = tuple(skill_ids)
    if not runtime_records:
        return KnowledgePacket(
            stage=resolved_stage,
            node_stage=node_stage,
            skill_id=skill_id,
            skill_ids=resolved_skill_ids,
            coverage_gaps=("The local runtime corpus is empty.",),
        )

    limits = dict(DEFAULT_TOP_K_BY_TYPE)
    limits.update(_skill_type_limits(skill_id, node_stage=node_stage))
    if top_k_by_type is not None:
        limits.update({key: int(value) for key, value in top_k_by_type.items() if int(value) > 0})

    query_tokens = _tokenize(query)
    feature_tokens = _feature_tokens(features)

    if resolved_stage == "routing":
        return _build_routing_packet(
            runtime_records,
            query_tokens,
            feature_tokens,
            features,
            node_stage=node_stage,
            skill_id=skill_id,
            skill_ids=resolved_skill_ids,
        )

    playbooks = _rank_records(
        [record for record in runtime_records if isinstance(record, MethodPlaybook)],
        query_tokens,
        feature_tokens,
        features,
        top_k=limits["method_playbook"],
        node_stage=node_stage,
        skill_id=skill_id,
        skill_ids=resolved_skill_ids,
    )
    equation_family_notes = _rank_records(
        [record for record in runtime_records if isinstance(record, EquationFamilyNote)],
        query_tokens,
        feature_tokens,
        features,
        top_k=limits["equation_family_note"],
        node_stage=node_stage,
        skill_id=skill_id,
        skill_ids=resolved_skill_ids,
    )
    review_rules = _rank_records(
        [record for record in runtime_records if isinstance(record, ReviewRule)],
        query_tokens,
        feature_tokens,
        features,
        top_k=limits["review_rule"],
        node_stage=node_stage,
        skill_id=skill_id,
        skill_ids=resolved_skill_ids,
    )
    benchmark_cases = _rank_records(
        [record for record in runtime_records if isinstance(record, BenchmarkCase)],
        query_tokens,
        feature_tokens,
        features,
        top_k=limits["benchmark_case"],
        node_stage=node_stage,
        skill_id=skill_id,
        skill_ids=resolved_skill_ids,
    )

    coverage_gaps = _build_coverage_gaps(playbooks, equation_family_notes, review_rules, benchmark_cases, features)
    evidence_lines = _collect_packet_evidence(playbooks, equation_family_notes, review_rules, benchmark_cases)
    return KnowledgePacket(
        stage=resolved_stage,
        node_stage=node_stage,
        skill_id=skill_id,
        skill_ids=resolved_skill_ids,
        method_playbooks=tuple(playbooks),
        equation_family_notes=tuple(equation_family_notes),
        review_rules=tuple(review_rules),
        benchmark_cases=tuple(benchmark_cases),
        evidence_lines=evidence_lines,
        coverage_gaps=coverage_gaps,
        record_ids=_record_ids((*playbooks, *equation_family_notes, *review_rules, *benchmark_cases)),
    )


def render_knowledge_packet(
    packet: KnowledgePacket,
    *,
    max_records_per_type: int = 2,
    max_evidence_per_record: int = 3,
) -> str:
    sections = _knowledge_section_blocks(
        packet,
        max_records_per_type=max_records_per_type,
        max_evidence_per_record=max_evidence_per_record,
    )
    return "\n\n".join(sections) if sections else "None."


def knowledge_packet_detail_lines(
    packet: KnowledgePacket,
    *,
    max_records_per_type: int = 2,
    max_evidence_per_record: int = 2,
) -> tuple[str, ...]:
    sections = _knowledge_section_blocks(
        packet,
        max_records_per_type=max_records_per_type,
        max_evidence_per_record=max_evidence_per_record,
    )
    return tuple(section.replace("\n", " | ") for section in sections)


def _load_manifest() -> tuple[dict[str, object], ...]:
    manifest_path = DATA_DIR / "manifest.json"
    if not manifest_path.exists():
        return ()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return tuple(item for item in payload if isinstance(item, dict))


def _coerce_meta(payload: dict[str, object]) -> KnowledgeRecordMeta:
    return KnowledgeRecordMeta(
        record_type=str(payload.get("record_type", "")),
        record_id=str(payload.get("record_id", "")),
        source_kind=str(payload.get("source_kind", "curated")),
        title=str(payload.get("title", "")),
        citation=str(payload.get("citation", payload.get("title", ""))),
        year=payload.get("year") if isinstance(payload.get("year"), int) else None,
        source_path_or_url=str(payload.get("source_path_or_url")) if payload.get("source_path_or_url") else None,
        note_file=str(payload.get("note_file", "")),
        tags=_coerce_string_tuple(payload.get("tags")),
        quality_score=int(payload.get("quality_score", 0) or 0),
        review_status=str(payload.get("review_status", "approved")),
    )


def _build_runtime_record(
    meta: KnowledgeRecordMeta,
    payload: dict[str, object],
) -> MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase | None:
    if meta.record_type == "method_playbook":
        return MethodPlaybook(
            meta=meta,
            method_id=str(payload.get("method_id", meta.record_id)),
            goal=str(payload.get("goal", "")).strip(),
            use_when=_coerce_string_tuple(payload.get("use_when")),
            avoid_when=_coerce_string_tuple(payload.get("avoid_when")),
            required_preconditions=_coerce_string_tuple(payload.get("required_preconditions")),
            preferred_equation_classes=_coerce_string_tuple(payload.get("preferred_equation_classes")),
            expected_wave_behaviors=_coerce_string_tuple(payload.get("expected_wave_behaviors")),
            reduction_requirements=_coerce_string_tuple(payload.get("reduction_requirements")),
            balance_strategy=_coerce_string_tuple(payload.get("balance_strategy")),
            ansatz_template=_coerce_string_tuple(payload.get("ansatz_template")),
            parameter_regimes=_coerce_string_tuple(payload.get("parameter_regimes")),
            execution_steps=_coerce_string_tuple(payload.get("execution_steps")),
            expected_solver_artifacts=_coerce_string_tuple(payload.get("expected_solver_artifacts")),
            verification_checklist=_coerce_string_tuple(payload.get("verification_checklist")),
            common_failure_modes=_coerce_string_tuple(payload.get("common_failure_modes")),
            pivot_signals=_coerce_string_tuple(payload.get("pivot_signals")),
            reporting_rules=_coerce_string_tuple(payload.get("reporting_rules")),
            evidence_snippets=_coerce_string_tuple(payload.get("evidence_snippets")),
        )
    if meta.record_type == "equation_family_note":
        return EquationFamilyNote(
            meta=meta,
            equation_family_id=str(payload.get("equation_family_id", meta.record_id)),
            summary=str(payload.get("summary", "")).strip(),
            signature_features=_coerce_string_tuple(payload.get("signature_features")),
            wave_regimes=_coerce_string_tuple(payload.get("wave_regimes")),
            preferred_methods_ranked=_coerce_string_tuple(payload.get("preferred_methods_ranked")),
            disfavored_methods=_coerce_string_tuple(payload.get("disfavored_methods")),
            typical_balances=_coerce_string_tuple(payload.get("typical_balances")),
            parameter_patterns=_coerce_string_tuple(payload.get("parameter_patterns")),
            canonical_examples=_coerce_string_tuple(payload.get("canonical_examples")),
            pitfalls=_coerce_string_tuple(payload.get("pitfalls")),
            evidence_snippets=_coerce_string_tuple(payload.get("evidence_snippets")),
        )
    if meta.record_type == "review_rule":
        return ReviewRule(
            meta=meta,
            rule_id=str(payload.get("rule_id", meta.record_id)),
            summary=str(payload.get("summary", "")).strip(),
            applies_to=_coerce_string_tuple(payload.get("applies_to")),
            must_check=_coerce_string_tuple(payload.get("must_check")),
            reject_if=_coerce_string_tuple(payload.get("reject_if")),
            diagnostic_only=_coerce_string_tuple(payload.get("diagnostic_only")),
            reporting_requirements=_coerce_string_tuple(payload.get("reporting_requirements")),
            evidence_snippets=_coerce_string_tuple(payload.get("evidence_snippets")),
        )
    if meta.record_type == "benchmark_case":
        return BenchmarkCase(
            meta=meta,
            case_id=str(payload.get("case_id", meta.record_id)),
            summary=str(payload.get("summary", "")).strip(),
            equation_text=str(payload.get("equation_text", "")).strip(),
            family=str(payload.get("family", "")).strip(),
            expected_method=str(payload.get("expected_method", "")).strip(),
            expected_auxiliary_family=str(payload.get("expected_auxiliary_family", "")).strip(),
            expected_degree_window=_coerce_degree_window(payload.get("expected_degree_window")),
            expected_branch_types=_coerce_string_tuple(payload.get("expected_branch_types")),
            required_constraints=_coerce_string_tuple(payload.get("required_constraints")),
            acceptance_conditions=_coerce_string_tuple(payload.get("acceptance_conditions")),
            known_failure_modes=_coerce_string_tuple(payload.get("known_failure_modes")),
            evidence_snippets=_coerce_string_tuple(payload.get("evidence_snippets")),
        )
    return None


def _rank_records(
    records: list[TRecord],
    query_tokens: set[str],
    feature_tokens: set[str],
    features: EquationFeatures | None,
    *,
    top_k: int,
    node_stage: str | None = None,
    skill_id: str | None = None,
    skill_ids: tuple[str, ...] = (),
) -> list[TRecord]:
    if not records or top_k <= 0:
        return []
    if not query_tokens and not feature_tokens:
        ranked = sorted(
            records,
            key=lambda record: (
                -_record_priority_bonus(
                    record,
                    node_stage=node_stage,
                    skill_id=skill_id,
                    skill_ids=skill_ids,
                ),
                _record_id(record),
            ),
        )
        return ranked[:top_k]

    scored: list[tuple[int, str, TRecord]] = []
    for record in records:
        score = _record_score(
            record,
            query_tokens,
            feature_tokens,
            features,
            node_stage=node_stage,
            skill_id=skill_id,
            skill_ids=skill_ids,
        )
        if score > 0:
            scored.append((score, _record_id(record), record))
    if not scored:
        ranked = sorted(records, key=lambda record: (-_record_quality(record), _record_id(record)))
        return ranked[:top_k]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [record for _, _, record in scored[:top_k]]


def _record_score(
    record: MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase,
    query_tokens: set[str],
    feature_tokens: set[str],
    features: EquationFeatures | None,
    *,
    node_stage: str | None,
    skill_id: str | None,
    skill_ids: tuple[str, ...],
) -> int:
    tokens = _record_tokens(record)
    score = len(query_tokens & tokens)
    score += 3 * len(feature_tokens & tokens)

    if isinstance(record, MethodPlaybook) and features is not None:
        score += 6 * len(set(features.equation_classes) & set(record.preferred_equation_classes))
        score += 5 * len(set(features.expected_wave_behaviors) & set(record.expected_wave_behaviors))
        if record.method_id == "tanh_sech2" and features.max_x_order >= 3:
            score += 10
        if record.method_id == "tanh_sech2" and "newell-whitehead" in features.equation_classes:
            score += 8
        if record.method_id == "general_riccati" and features.max_x_order >= 3 and "solitary-like" in features.expected_wave_behaviors:
            score -= 8
        if record.method_id == "modified_kudryashov_logistic" and features.max_x_order >= 3:
            score -= 10
    elif isinstance(record, EquationFamilyNote) and features is not None:
        score += 6 * len(set(features.expected_wave_behaviors) & set(record.wave_regimes))
        score += 4 * len(set(features.equation_classes) & set(record.meta.tags))
    elif isinstance(record, ReviewRule) and features is not None:
        score += 2 * len(feature_tokens & tokens)
        if "traveling-wave" in " ".join(record.applies_to).lower():
            score += 2
    elif isinstance(record, BenchmarkCase) and features is not None:
        score += 5 * len(set(features.equation_classes) & set(record.meta.tags))
        score += 4 * len(set(features.expected_wave_behaviors) & set(record.meta.tags))

    score += _record_priority_bonus(
        record,
        node_stage=node_stage,
        skill_id=skill_id,
        skill_ids=skill_ids,
    )
    return score + min(6, _record_quality(record) // 20)


def _build_coverage_gaps(
    playbooks: list[MethodPlaybook],
    equation_family_notes: list[EquationFamilyNote],
    review_rules: list[ReviewRule],
    benchmark_cases: list[BenchmarkCase],
    features: EquationFeatures | None,
) -> tuple[str, ...]:
    gaps: list[str] = []
    if features is not None and not playbooks:
        gaps.append("No approved method playbook matched the current equation features.")
    if features is not None and not equation_family_notes:
        gaps.append("No equation-family note matched the current equation features.")
    if not review_rules:
        gaps.append("No review rule was retrieved; verification guidance may be too generic.")
    if features is not None and not benchmark_cases:
        gaps.append("No benchmark case matched the current equation features.")
    return tuple(gaps)


def _collect_packet_evidence(
    playbooks: list[MethodPlaybook],
    equation_family_notes: list[EquationFamilyNote],
    review_rules: list[ReviewRule],
    benchmark_cases: list[BenchmarkCase],
) -> tuple[str, ...]:
    evidence: list[str] = []
    for record in (*playbooks[:2], *equation_family_notes[:2], *review_rules[:2], *benchmark_cases[:2]):
        for snippet in _record_evidence(record)[:2]:
            line = f"{_record_id(record)}: {snippet}"
            if line not in evidence:
                evidence.append(line)
    return tuple(evidence)


def _knowledge_section_blocks(
    packet: KnowledgePacket,
    *,
    max_records_per_type: int,
    max_evidence_per_record: int,
) -> list[str]:
    sections: list[str] = []

    if packet.stage == "routing":
        _add_routing_section(sections, "Routing Descriptors", packet.descriptors)
        _add_routing_section(sections, "Applicability Notes", packet.applicability_notes)
        _add_routing_section(sections, "Exclusion Rules", packet.exclusion_rules)
        _add_routing_section(sections, "Routing Hints", packet.routing_hints)
        if packet.coverage_gaps:
            gap_lines = ["Coverage gaps", *[f"- {item}" for item in packet.coverage_gaps]]
            sections.append("\n".join(gap_lines))
        return sections

    def add_section(title: str, records: tuple[object, ...]) -> None:
        limited = records[:max_records_per_type]
        if not limited:
            return
        lines = [title]
        for record in limited:
            lines.append(f"- {_record_brief(record, max_evidence=max_evidence_per_record)}")
        sections.append("\n".join(lines))

    add_section("Applicable playbooks", packet.method_playbooks)
    add_section("Equation-family guidance", packet.equation_family_notes)
    add_section("Review constraints", packet.review_rules)
    add_section("Relevant benchmark cases", packet.benchmark_cases)
    if packet.evidence_lines:
        evidence_lines = ["Evidence lines", *[f"- {item}" for item in packet.evidence_lines[:6]]]
        sections.append("\n".join(evidence_lines))
    if packet.coverage_gaps:
        gap_lines = ["Coverage gaps", *[f"- {item}" for item in packet.coverage_gaps]]
        sections.append("\n".join(gap_lines))
    return sections


def _record_brief(
    record: MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase,
    *,
    max_evidence: int,
) -> str:
    if isinstance(record, MethodPlaybook):
        parts = [
            f"{record.meta.title} [{record.method_id}]",
            f"use when: {', '.join(record.use_when[:2]) or 'n/a'}",
            f"avoid when: {', '.join(record.avoid_when[:2]) or 'n/a'}",
            f"balance: {', '.join(record.balance_strategy[:1]) or 'n/a'}",
        ]
    elif isinstance(record, EquationFamilyNote):
        parts = [
            f"{record.meta.title} [{record.equation_family_id}]",
            record.summary,
            f"preferred methods: {', '.join(record.preferred_methods_ranked[:3]) or 'n/a'}",
        ]
    elif isinstance(record, ReviewRule):
        parts = [
            f"{record.meta.title} [{record.rule_id}]",
            record.summary,
            f"reject if: {', '.join(record.reject_if[:2]) or 'n/a'}",
        ]
    else:
        parts = [
            f"{record.meta.title} [{record.case_id}]",
            record.summary,
            f"expected method: {record.expected_method or 'n/a'}",
            f"degree window: {record.expected_degree_window[0]}..{record.expected_degree_window[1]}",
        ]

    source_line = _record_source_line(record)
    if source_line:
        parts.append(source_line)
    evidence = _record_evidence(record)[:max_evidence]
    if evidence:
        parts.append(f"evidence: {'; '.join(evidence)}")
    return " | ".join(part for part in parts if part)


def _record_tokens(record: MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase) -> set[str]:
    if isinstance(record, MethodPlaybook):
        text = " ".join(
            (
                record.meta.record_id,
                record.meta.title,
                record.method_id,
                record.goal,
                " ".join(record.meta.tags),
                " ".join(record.use_when),
                " ".join(record.avoid_when),
                " ".join(record.required_preconditions),
                " ".join(record.preferred_equation_classes),
                " ".join(record.expected_wave_behaviors),
                " ".join(record.reduction_requirements),
                " ".join(record.balance_strategy),
                " ".join(record.ansatz_template),
                " ".join(record.parameter_regimes),
                " ".join(record.execution_steps),
                " ".join(record.expected_solver_artifacts),
                " ".join(record.verification_checklist),
                " ".join(record.common_failure_modes),
                " ".join(record.pivot_signals),
                " ".join(record.reporting_rules),
                " ".join(record.evidence_snippets),
            )
        )
    elif isinstance(record, EquationFamilyNote):
        text = " ".join(
            (
                record.meta.record_id,
                record.meta.title,
                record.equation_family_id,
                record.summary,
                " ".join(record.meta.tags),
                " ".join(record.signature_features),
                " ".join(record.wave_regimes),
                " ".join(record.preferred_methods_ranked),
                " ".join(record.disfavored_methods),
                " ".join(record.typical_balances),
                " ".join(record.parameter_patterns),
                " ".join(record.canonical_examples),
                " ".join(record.pitfalls),
                " ".join(record.evidence_snippets),
            )
        )
    elif isinstance(record, ReviewRule):
        text = " ".join(
            (
                record.meta.record_id,
                record.meta.title,
                record.rule_id,
                record.summary,
                " ".join(record.meta.tags),
                " ".join(record.applies_to),
                " ".join(record.must_check),
                " ".join(record.reject_if),
                " ".join(record.diagnostic_only),
                " ".join(record.reporting_requirements),
                " ".join(record.evidence_snippets),
            )
        )
    else:
        text = " ".join(
            (
                record.meta.record_id,
                record.meta.title,
                record.case_id,
                record.summary,
                record.equation_text,
                record.family,
                record.expected_method,
                record.expected_auxiliary_family,
                " ".join(record.meta.tags),
                " ".join(record.expected_branch_types),
                " ".join(record.required_constraints),
                " ".join(record.acceptance_conditions),
                " ".join(record.known_failure_modes),
                " ".join(record.evidence_snippets),
            )
        )
    return _tokenize(text)


def _record_evidence(record: MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase) -> tuple[str, ...]:
    return record.evidence_snippets


def _record_source_line(record: MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase) -> str:
    citation = record.meta.citation.strip()
    if not citation:
        return ""
    if record.meta.year is not None and str(record.meta.year) not in citation:
        return f"source: {citation} ({record.meta.year})"
    return f"source: {citation}"


def _record_quality(record: MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase) -> int:
    return record.meta.quality_score


def _record_id(record: MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase) -> str:
    return record.meta.record_id


def _feature_tokens(features: EquationFeatures | None) -> set[str]:
    if features is None:
        return set()
    payload = " ".join(
        (
            " ".join(features.derivative_signature),
            " ".join(features.equation_classes),
            " ".join(features.expected_wave_behaviors),
            str(features.max_x_order),
            str(features.max_t_order),
            str(features.nonlinear_degree),
        )
    )
    return _tokenize(payload)


def _load_note_payload(note_file: Path) -> dict[str, object]:
    if not note_file.exists():
        return {}
    if note_file.suffix.lower() != ".json":
        return {"summary": note_file.read_text(encoding="utf-8").strip()}
    return json.loads(note_file.read_text(encoding="utf-8"))


def _coerce_string_tuple(value: object) -> tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(str(item).strip() for item in value if str(item).strip())
    if isinstance(value, str) and value.strip():
        return (value.strip(),)
    return ()


def _coerce_degree_window(value: object) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            start = int(value[0])
            end = int(value[1])
        except (TypeError, ValueError):
            return (1, 2)
        return (start, end)
    return (1, 2)


def _tokenize(text: str) -> set[str]:
    return {token.lower() for token in re.findall(r"[A-Za-zА-Яа-я0-9_\\-]+", text)}


def _build_routing_packet(
    runtime_records: tuple[MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase, ...],
    query_tokens: set[str],
    feature_tokens: set[str],
    features: EquationFeatures | None,
    *,
    node_stage: str | None,
    skill_id: str | None,
    skill_ids: tuple[str, ...],
) -> KnowledgePacket:
    playbooks = _rank_records(
        [record for record in runtime_records if isinstance(record, MethodPlaybook)],
        query_tokens,
        feature_tokens,
        features,
        top_k=2,
        node_stage=node_stage,
        skill_id=skill_id,
        skill_ids=skill_ids,
    )
    equation_family_notes = _rank_records(
        [record for record in runtime_records if isinstance(record, EquationFamilyNote)],
        query_tokens,
        feature_tokens,
        features,
        top_k=2,
        node_stage=node_stage,
        skill_id=skill_id,
        skill_ids=skill_ids,
    )
    review_rules = _rank_records(
        [record for record in runtime_records if isinstance(record, ReviewRule)],
        query_tokens,
        feature_tokens,
        features,
        top_k=1,
        node_stage=node_stage,
        skill_id=skill_id,
        skill_ids=skill_ids,
    )
    benchmark_cases = _rank_records(
        [record for record in runtime_records if isinstance(record, BenchmarkCase)],
        query_tokens,
        feature_tokens,
        features,
        top_k=2,
        node_stage=node_stage,
        skill_id=skill_id,
        skill_ids=skill_ids,
    )
    coverage_gaps = _build_routing_coverage_gaps(playbooks, equation_family_notes, benchmark_cases, features)
    source_records = _unique_records((*playbooks, *equation_family_notes, *review_rules, *benchmark_cases))
    return KnowledgePacket(
        stage="routing",
        node_stage=node_stage,
        skill_id=skill_id,
        skill_ids=skill_ids,
        descriptors=_routing_descriptors(playbooks, equation_family_notes),
        applicability_notes=_routing_applicability_notes(playbooks, equation_family_notes, benchmark_cases),
        exclusion_rules=_routing_exclusion_rules(playbooks, equation_family_notes, review_rules),
        routing_hints=_routing_hints(playbooks, equation_family_notes, benchmark_cases, skill_ids),
        coverage_gaps=coverage_gaps,
        record_ids=_record_ids(source_records),
        routing_support_map=_routing_support_map(playbooks, equation_family_notes, benchmark_cases),
    )


def _build_routing_coverage_gaps(
    playbooks: list[MethodPlaybook],
    equation_family_notes: list[EquationFamilyNote],
    benchmark_cases: list[BenchmarkCase],
    features: EquationFeatures | None,
) -> tuple[str, ...]:
    gaps: list[str] = []
    if features is not None and not playbooks:
        gaps.append("No routing-safe playbook descriptor matched the current equation features.")
    if features is not None and not equation_family_notes:
        gaps.append("No routing-safe family descriptor matched the current equation features.")
    if features is not None and not benchmark_cases:
        gaps.append("No routing-safe benchmark hint matched the current equation features.")
    return tuple(gaps)


def _routing_descriptors(
    playbooks: list[MethodPlaybook],
    equation_family_notes: list[EquationFamilyNote],
) -> tuple[str, ...]:
    lines = [
        *(f"{playbook.method_id}: {playbook.goal}" for playbook in playbooks[:2] if playbook.goal),
        *(f"{note.equation_family_id}: {note.summary}" for note in equation_family_notes[:2] if note.summary),
    ]
    return _dedupe_lines(lines)


def _routing_applicability_notes(
    playbooks: list[MethodPlaybook],
    equation_family_notes: list[EquationFamilyNote],
    benchmark_cases: list[BenchmarkCase],
) -> tuple[str, ...]:
    lines: list[str] = []
    for playbook in playbooks[:2]:
        for item in playbook.use_when[:2]:
            lines.append(f"{playbook.meta.record_id}: {item}")
    for note in equation_family_notes[:2]:
        if note.wave_regimes:
            lines.append(f"{note.meta.record_id}: wave regimes {', '.join(note.wave_regimes[:2])}")
    for case in benchmark_cases[:2]:
        if case.acceptance_conditions:
            lines.append(f"{case.meta.record_id}: {case.acceptance_conditions[0]}")
    return _dedupe_lines(lines)


def _routing_exclusion_rules(
    playbooks: list[MethodPlaybook],
    equation_family_notes: list[EquationFamilyNote],
    review_rules: list[ReviewRule],
) -> tuple[str, ...]:
    lines: list[str] = []
    for playbook in playbooks[:2]:
        for item in playbook.avoid_when[:2]:
            lines.append(f"{playbook.meta.record_id}: avoid when {item}")
    for note in equation_family_notes[:2]:
        if note.disfavored_methods:
            lines.append(f"{note.meta.record_id}: disfavored methods {', '.join(note.disfavored_methods[:2])}")
    for rule in review_rules[:1]:
        for item in rule.reject_if[:2]:
            lines.append(f"{rule.meta.record_id}: reject if {item}")
    return _dedupe_lines(lines)


def _routing_hints(
    playbooks: list[MethodPlaybook],
    equation_family_notes: list[EquationFamilyNote],
    benchmark_cases: list[BenchmarkCase],
    skill_ids: tuple[str, ...],
) -> tuple[str, ...]:
    lines: list[str] = []
    for index, skill_id in enumerate(skill_ids, start=1):
        method_id = SKILL_METHOD_HINTS.get(skill_id)
        if method_id is not None:
            lines.append(f"priority {index}: prefer skill {skill_id} -> method {method_id}")
    for note in equation_family_notes[:2]:
        if note.preferred_methods_ranked:
            lines.append(
                f"{note.meta.record_id}: ranked methods {', '.join(note.preferred_methods_ranked[:3])}"
            )
    for case in benchmark_cases[:2]:
        if case.expected_method:
            lines.append(f"{case.meta.record_id}: benchmark expected method {case.expected_method}")
    for playbook in playbooks[:2]:
        lines.append(f"{playbook.meta.record_id}: route through {playbook.method_id}")
    return _dedupe_lines(lines)


def _routing_support_map(
    playbooks: list[MethodPlaybook],
    equation_family_notes: list[EquationFamilyNote],
    benchmark_cases: list[BenchmarkCase],
) -> dict[str, tuple[str, ...]]:
    support: dict[str, list[str]] = {}

    def add(method_id: str, record_id: str) -> None:
        support.setdefault(method_id, [])
        if record_id not in support[method_id]:
            support[method_id].append(record_id)

    for playbook in playbooks:
        add(playbook.method_id, playbook.meta.record_id)
    for note in equation_family_notes:
        for method_id in note.preferred_methods_ranked[:2]:
            add(method_id, note.meta.record_id)
    for case in benchmark_cases:
        if case.expected_method:
            add(case.expected_method, case.meta.record_id)
    return {method_id: tuple(record_ids) for method_id, record_ids in support.items()}


def _record_priority_bonus(
    record: MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase,
    *,
    node_stage: str | None,
    skill_id: str | None,
    skill_ids: tuple[str, ...],
) -> int:
    bonus = 0
    prioritized_methods = _prioritized_methods(skill_ids)
    if isinstance(record, MethodPlaybook):
        method_priority = _playbook_method_bonus(record.method_id, prioritized_methods)
        bonus += method_priority
    elif isinstance(record, EquationFamilyNote):
        bonus += max(
            (_playbook_method_bonus(method_id, prioritized_methods) for method_id in record.preferred_methods_ranked),
            default=0,
        )
        if node_stage in {"run_attempt", "evaluate_and_decide"} and skill_id is None:
            bonus += 4
    elif isinstance(record, ReviewRule):
        if node_stage in {"run_attempt", "evaluate_and_decide"} and skill_id is None:
            bonus += 14
        elif skill_id is not None:
            bonus += 6
    elif isinstance(record, BenchmarkCase):
        bonus += _playbook_method_bonus(record.expected_method, prioritized_methods)
        if node_stage in {"run_attempt", "evaluate_and_decide"} and skill_id is None:
            bonus += 4
    if node_stage == "evaluate_and_decide" and isinstance(record, ReviewRule):
        bonus += 10
    elif node_stage == "run_attempt" and skill_id is not None:
        if isinstance(record, MethodPlaybook):
            bonus += 6
        elif isinstance(record, BenchmarkCase):
            bonus += 4
    elif node_stage == "run_attempt" and skill_id is None:
        if isinstance(record, ReviewRule):
            bonus += 8
        elif isinstance(record, EquationFamilyNote):
            bonus += 4
    return bonus


def _skill_type_limits(skill_id: str | None, *, node_stage: str | None) -> dict[str, int]:
    if node_stage == "evaluate_and_decide":
        return {
            "method_playbook": 1,
            "equation_family_note": 2,
            "review_rule": 3,
            "benchmark_case": 2,
        }
    if node_stage == "run_attempt" and skill_id is None:
        return {
            "method_playbook": 1,
            "equation_family_note": 2,
            "review_rule": 3,
            "benchmark_case": 2,
        }
    return {}


def _prioritized_methods(skill_ids: tuple[str, ...]) -> tuple[str, ...]:
    methods: list[str] = []
    for skill_id in skill_ids:
        method_id = SKILL_METHOD_HINTS.get(skill_id)
        if method_id is not None and method_id not in methods:
            methods.append(method_id)
    return tuple(methods)


def _playbook_method_bonus(method_id: str, prioritized_methods: tuple[str, ...]) -> int:
    for index, candidate in enumerate(prioritized_methods):
        if candidate == method_id:
            return max(0, 12 - 3 * index)
    return 0


def _unique_records(
    records: tuple[MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase, ...],
) -> tuple[MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase, ...]:
    unique: list[MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase] = []
    seen: set[str] = set()
    for record in records:
        record_id = _record_id(record)
        if record_id in seen:
            continue
        seen.add(record_id)
        unique.append(record)
    return tuple(unique)


def _record_ids(
    records: tuple[MethodPlaybook | EquationFamilyNote | ReviewRule | BenchmarkCase, ...],
) -> tuple[str, ...]:
    return tuple(_record_id(record) for record in records)


def _dedupe_lines(lines: list[str]) -> tuple[str, ...]:
    ordered: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and stripped not in ordered:
            ordered.append(stripped)
    return tuple(ordered)


def _add_routing_section(sections: list[str], title: str, values: tuple[str, ...]) -> None:
    if not values:
        return
    sections.append("\n".join((title, *[f"- {value}" for value in values])))
