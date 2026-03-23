from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True, frozen=True)
class MethodCard:
    method_id: str
    title: str
    summary: str
    applicability: str
    preferred_equation_classes: tuple[str, ...]
    auxiliary_family: str
    parameter_domain: tuple[str, ...]
    paper_style_steps: tuple[str, ...]
    source_hint: str
    source_url: str | None = None


@dataclass(slots=True, frozen=True)
class KnowledgeRecordMeta:
    record_type: str
    record_id: str
    source_kind: str
    title: str
    citation: str
    year: int | None
    source_path_or_url: str | None
    note_file: str
    tags: tuple[str, ...] = ()
    quality_score: int = 0
    review_status: str = "approved"


@dataclass(slots=True, frozen=True)
class MethodPlaybook:
    meta: KnowledgeRecordMeta
    method_id: str
    goal: str
    use_when: tuple[str, ...] = ()
    avoid_when: tuple[str, ...] = ()
    required_preconditions: tuple[str, ...] = ()
    preferred_equation_classes: tuple[str, ...] = ()
    expected_wave_behaviors: tuple[str, ...] = ()
    reduction_requirements: tuple[str, ...] = ()
    balance_strategy: tuple[str, ...] = ()
    ansatz_template: tuple[str, ...] = ()
    parameter_regimes: tuple[str, ...] = ()
    execution_steps: tuple[str, ...] = ()
    expected_solver_artifacts: tuple[str, ...] = ()
    verification_checklist: tuple[str, ...] = ()
    common_failure_modes: tuple[str, ...] = ()
    pivot_signals: tuple[str, ...] = ()
    reporting_rules: tuple[str, ...] = ()
    evidence_snippets: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class EquationFamilyNote:
    meta: KnowledgeRecordMeta
    equation_family_id: str
    summary: str
    signature_features: tuple[str, ...] = ()
    wave_regimes: tuple[str, ...] = ()
    preferred_methods_ranked: tuple[str, ...] = ()
    disfavored_methods: tuple[str, ...] = ()
    typical_balances: tuple[str, ...] = ()
    parameter_patterns: tuple[str, ...] = ()
    canonical_examples: tuple[str, ...] = ()
    pitfalls: tuple[str, ...] = ()
    evidence_snippets: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class ReviewRule:
    meta: KnowledgeRecordMeta
    rule_id: str
    summary: str
    applies_to: tuple[str, ...] = ()
    must_check: tuple[str, ...] = ()
    reject_if: tuple[str, ...] = ()
    diagnostic_only: tuple[str, ...] = ()
    reporting_requirements: tuple[str, ...] = ()
    evidence_snippets: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class BenchmarkCase:
    meta: KnowledgeRecordMeta
    case_id: str
    summary: str
    equation_text: str
    family: str
    expected_method: str
    expected_auxiliary_family: str
    expected_degree_window: tuple[int, int] = (1, 2)
    expected_branch_types: tuple[str, ...] = ()
    required_constraints: tuple[str, ...] = ()
    acceptance_conditions: tuple[str, ...] = ()
    known_failure_modes: tuple[str, ...] = ()
    evidence_snippets: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class KnowledgePacket:
    stage: str = "active"
    node_stage: str | None = None
    skill_id: str | None = None
    skill_ids: tuple[str, ...] = ()
    descriptors: tuple[str, ...] = ()
    applicability_notes: tuple[str, ...] = ()
    exclusion_rules: tuple[str, ...] = ()
    routing_hints: tuple[str, ...] = ()
    method_playbooks: tuple[MethodPlaybook, ...] = ()
    equation_family_notes: tuple[EquationFamilyNote, ...] = ()
    review_rules: tuple[ReviewRule, ...] = ()
    benchmark_cases: tuple[BenchmarkCase, ...] = ()
    evidence_lines: tuple[str, ...] = ()
    coverage_gaps: tuple[str, ...] = ()
    record_ids: tuple[str, ...] = ()
    routing_support_map: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def total_records(self) -> int:
        return len(self.consulted_record_ids())

    def routing_signal_count(self) -> int:
        return (
            len(self.descriptors)
            + len(self.applicability_notes)
            + len(self.exclusion_rules)
            + len(self.routing_hints)
        )

    def consulted_record_ids(self) -> tuple[str, ...]:
        if self.record_ids:
            return self.record_ids
        record_ids: list[str] = []
        for record in (*self.method_playbooks, *self.equation_family_notes, *self.review_rules, *self.benchmark_cases):
            if record.meta.record_id not in record_ids:
                record_ids.append(record.meta.record_id)
        return tuple(record_ids)
