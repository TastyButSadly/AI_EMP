from __future__ import annotations

from ai_emp.knowledge.ingest import normalize_to_typed_records, validate_schema


def test_typed_record_validation_accepts_complete_payloads() -> None:
    paper_extract = {
        "title": "Structured benchmark note",
        "citation": "Structured benchmark note",
        "year": 2024,
        "source_path_or_url": "structured-note.md",
        "summary": "Traveling-wave reduction with verification and balance guidance.",
        "equation_classes": ["reaction-diffusion", "fisher-like"],
        "reductions": ["traveling-wave reduction"],
        "auxiliary_equations": ["logistic"],
        "wave_behaviors": ["front-like"],
        "method_ids": ["modified_kudryashov_logistic"],
        "pitfalls": ["missing original-PDE verification"],
        "evidence_snippets": [
            "Traveling-wave reduction is the first step.",
            "Balance determines the degree window.",
            "Original-PDE verification is mandatory.",
        ],
    }
    records = dict(
        normalize_to_typed_records(
            paper_extract,
            [
                {"record_type": "method_playbook", "method_id": "modified_kudryashov_logistic"},
                {"record_type": "equation_family_note", "family_id": "fisher_like_fronts"},
                {"record_type": "review_rule", "rule_id": "original_pde_verification"},
                {"record_type": "benchmark_case", "case_id": "fisher"},
            ],
        )
    )

    assert validate_schema("method_playbook", records["method_playbook"]) == []
    assert validate_schema("equation_family_note", records["equation_family_note"]) == []
    assert validate_schema("review_rule", records["review_rule"]) == []
    assert validate_schema("benchmark_case", records["benchmark_case"]) == []
