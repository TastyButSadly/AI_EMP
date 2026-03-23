from __future__ import annotations

from html import unescape
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Protocol


SUPPORTED_INPUT_SUFFIXES = {".txt", ".md", ".html", ".htm", ".pdf"}
NOTE_SUBDIRECTORIES = {
    "method_playbook": "method_playbooks",
    "equation_family_note": "equation_families",
    "review_rule": "review_rules",
    "benchmark_case": "benchmark_cases",
    "paper_extract": "paper_extracts",
}


class JsonProvider(Protocol):
    enabled: bool

    def parse_json(self, *, messages: list[dict[str, object]]) -> dict[str, object] | None:
        ...


def ingest_corpus(input_dir: str | Path, output_dir: str | Path, provider: JsonProvider | None = None) -> list[dict[str, object]]:
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    notes_dir = output_path / "notes"
    for directory in NOTE_SUBDIRECTORIES.values():
        (notes_dir / directory).mkdir(parents=True, exist_ok=True)

    manifest_by_key: dict[tuple[str, str], dict[str, object]] = {}
    payload_by_key: dict[tuple[str, str], tuple[Path, dict[str, object]]] = {}

    for source_file in sorted(input_path.iterdir()):
        if source_file.suffix.lower() not in SUPPORTED_INPUT_SUFFIXES or not source_file.is_file():
            continue
        extracted_text = extract_text(source_file)
        paper_extract = build_paper_extract(source_file, extracted_text, provider)
        paper_extract_entry, paper_extract_payload = _prepare_paper_extract_record(paper_extract)
        _store_record(manifest_by_key, payload_by_key, notes_dir, paper_extract_entry, paper_extract_payload)

        candidate_records = classify_record_candidates(paper_extract)
        typed_records = normalize_to_typed_records(paper_extract, candidate_records)
        for record_type, payload in typed_records:
            issues = validate_schema(record_type, payload)
            quality_score = score_quality(record_type, payload, issues)
            review_status = "approved" if not issues and quality_score >= 70 else "needs_edit"
            entry = _build_manifest_entry(
                record_type=record_type,
                record_id=str(payload["record_id"]),
                source_kind="derived_from_ingest",
                title=str(payload["title"]),
                citation=str(payload["citation"]),
                year=payload.get("year") if isinstance(payload.get("year"), int) else None,
                source_path_or_url=str(payload.get("source_path_or_url")) if payload.get("source_path_or_url") else None,
                note_file=_note_file(record_type, str(payload["record_id"])),
                tags=_record_tags(record_type, payload),
                quality_score=quality_score,
                review_status=review_status,
            )
            payload["validation_issues"] = issues
            _store_record(manifest_by_key, payload_by_key, notes_dir, entry, payload)

    for _, (target_path, payload) in sorted(payload_by_key.items(), key=lambda item: str(item[1][0])):
        target_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = [manifest_by_key[key] for key in sorted(manifest_by_key, key=lambda item: (item[0], item[1]))]
    (output_path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def extract_text(source_file: Path) -> str:
    suffix = source_file.suffix.lower()
    if suffix in {".txt", ".md"}:
        return source_file.read_text(encoding="utf-8").strip()
    if suffix in {".html", ".htm"}:
        raw_html = source_file.read_text(encoding="utf-8").strip()
        stripped = re.sub(r"<script.*?</script>|<style.*?</style>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
        stripped = re.sub(r"<[^>]+>", " ", stripped)
        return re.sub(r"\s+", " ", unescape(stripped)).strip()
    if suffix == ".pdf":
        pdftotext = shutil.which("pdftotext")
        if pdftotext is None:
            raise RuntimeError("PDF ingestion requires the 'pdftotext' binary to be available.")
        with tempfile.NamedTemporaryFile(suffix=".txt") as temporary:
            subprocess.run(
                [pdftotext, str(source_file), temporary.name],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            return Path(temporary.name).read_text(encoding="utf-8").strip()
    raise ValueError(f"Unsupported input suffix: {source_file.suffix}")


def build_paper_extract(source_file: Path, text: str, provider: JsonProvider | None) -> dict[str, object]:
    provider_payload = _provider_extract(source_file, text, provider)
    if provider_payload is not None:
        return _coerce_paper_extract(provider_payload, source_file, text)
    return _heuristic_paper_extract(source_file, text)


def classify_record_candidates(paper_extract: dict[str, object]) -> list[dict[str, object]]:
    lower_title = str(paper_extract.get("title", "")).lower()
    lower_summary = str(paper_extract.get("summary", "")).lower()
    lower_evidence = " ".join(str(item).lower() for item in paper_extract.get("evidence_snippets", []))
    lower_text = " ".join((lower_title, lower_summary, lower_evidence))

    candidates: list[dict[str, object]] = []
    if any(token in lower_text for token in ("modified kudryashov", "logistic", "fisher", "kpp")):
        candidates.append({"record_type": "method_playbook", "method_id": "modified_kudryashov_logistic"})
    if any(token in lower_text for token in ("riccati", "burgers", "shock")):
        candidates.append({"record_type": "method_playbook", "method_id": "general_riccati"})
    if any(token in lower_text for token in ("tanh", "sech", "kdv", "mkdv", "newell")):
        candidates.append({"record_type": "method_playbook", "method_id": "tanh_sech2"})

    if "fisher" in lower_text or "kpp" in lower_text:
        candidates.append({"record_type": "equation_family_note", "family_id": "fisher_like_fronts"})
        candidates.append({"record_type": "benchmark_case", "case_id": "fisher"})
    if "scaled fisher" in lower_text:
        candidates.append({"record_type": "equation_family_note", "family_id": "scaled_fisher_like_fronts"})
        candidates.append({"record_type": "benchmark_case", "case_id": "scaled_fisher"})
    if "newell" in lower_text or "allen-cahn" in lower_text:
        candidates.append({"record_type": "equation_family_note", "family_id": "newell_whitehead_allen_cahn"})
        candidates.append({"record_type": "benchmark_case", "case_id": "newell_whitehead"})
    if "burgers" in lower_text:
        candidates.append({"record_type": "equation_family_note", "family_id": "burgers_like_traveling_waves"})
        candidates.append({"record_type": "benchmark_case", "case_id": "burgers"})
    if "kdv" in lower_text and "mkdv" not in lower_text:
        candidates.append({"record_type": "equation_family_note", "family_id": "kdv_solitary_waves"})
        candidates.append({"record_type": "benchmark_case", "case_id": "kdv"})
    if "mkdv" in lower_text:
        candidates.append({"record_type": "equation_family_note", "family_id": "mkdv_solitary_waves"})
        candidates.append({"record_type": "benchmark_case", "case_id": "mkdv"})
    if any(token in lower_text for token in ("verification", "critical", "pitfall", "comments", "duplicate")):
        candidates.append({"record_type": "review_rule", "rule_id": "original_pde_verification"})
    if any(token in lower_text for token in ("branch", "duplicate", "equivalent")):
        candidates.append({"record_type": "review_rule", "rule_id": "branch_consolidation"})
    if "balance" in lower_text:
        candidates.append({"record_type": "review_rule", "rule_id": "balance_justification"})

    deduped: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for candidate in candidates:
        identifier = str(
            candidate.get("method_id")
            or candidate.get("family_id")
            or candidate.get("rule_id")
            or candidate.get("case_id")
            or ""
        )
        key = (str(candidate["record_type"]), identifier)
        if key not in seen:
            deduped.append(candidate)
            seen.add(key)
    return deduped


def normalize_to_typed_records(
    paper_extract: dict[str, object],
    candidates: list[dict[str, object]],
) -> list[tuple[str, dict[str, object]]]:
    records: list[tuple[str, dict[str, object]]] = []
    for candidate in candidates:
        record_type = str(candidate["record_type"])
        if record_type == "method_playbook":
            records.append((record_type, _normalize_method_playbook(paper_extract, str(candidate["method_id"]))))
        elif record_type == "equation_family_note":
            records.append((record_type, _normalize_equation_family_note(paper_extract, str(candidate["family_id"]))))
        elif record_type == "review_rule":
            records.append((record_type, _normalize_review_rule(paper_extract, str(candidate["rule_id"]))))
        elif record_type == "benchmark_case":
            records.append((record_type, _normalize_benchmark_case(paper_extract, str(candidate["case_id"]))))
    return records


def validate_schema(record_type: str, payload: dict[str, object]) -> list[str]:
    issues: list[str] = []
    if record_type == "method_playbook":
        if not payload.get("use_when") or not payload.get("avoid_when"):
            issues.append("missing applicability or contraindications")
        if not payload.get("execution_steps") or not payload.get("expected_solver_artifacts"):
            issues.append("missing execution-relevant content")
        if not payload.get("evidence_snippets"):
            issues.append("missing evidence snippets")
    elif record_type == "equation_family_note":
        if not payload.get("signature_features") or not payload.get("preferred_methods_ranked"):
            issues.append("missing structural guidance")
        if not payload.get("evidence_snippets"):
            issues.append("missing evidence snippets")
    elif record_type == "review_rule":
        if not payload.get("must_check") or not payload.get("reject_if"):
            issues.append("missing concrete review rule content")
        if not payload.get("evidence_snippets"):
            issues.append("missing evidence snippets")
    elif record_type == "benchmark_case":
        if not payload.get("equation_text") or not payload.get("expected_method"):
            issues.append("missing benchmark expectation fields")
        if not payload.get("acceptance_conditions"):
            issues.append("missing acceptance conditions")
        if not payload.get("evidence_snippets"):
            issues.append("missing evidence snippets")
    return issues


def score_quality(record_type: str, payload: dict[str, object], issues: list[str]) -> int:
    score = 30
    weighted_fields = {
        "method_playbook": (
            "use_when",
            "avoid_when",
            "required_preconditions",
            "execution_steps",
            "expected_solver_artifacts",
            "verification_checklist",
            "evidence_snippets",
        ),
        "equation_family_note": (
            "summary",
            "signature_features",
            "preferred_methods_ranked",
            "typical_balances",
            "pitfalls",
            "evidence_snippets",
        ),
        "review_rule": (
            "summary",
            "must_check",
            "reject_if",
            "reporting_requirements",
            "evidence_snippets",
        ),
        "benchmark_case": (
            "summary",
            "equation_text",
            "expected_method",
            "acceptance_conditions",
            "known_failure_modes",
            "evidence_snippets",
        ),
    }
    for field_name in weighted_fields.get(record_type, ()):
        value = payload.get(field_name)
        if isinstance(value, str) and value.strip():
            score += 8
        elif isinstance(value, list) and value:
            score += 8
    score -= 12 * len(issues)
    return max(0, min(100, score))


def _provider_extract(source_file: Path, text: str, provider: JsonProvider | None) -> dict[str, object] | None:
    if provider is None or not provider.enabled:
        return None
    payload = provider.parse_json(
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract structured research guidance as JSON only. "
                    "Return keys: article_id, title, citation, year, source_path_or_url, summary, equation_classes, "
                    "reductions, auxiliary_equations, wave_behaviors, method_ids, pitfalls, evidence_snippets."
                ),
            },
            {
                "role": "user",
                "content": f"Source path: {source_file}\n\nText:\n{text[:12000]}",
            },
        ]
    )
    return payload if isinstance(payload, dict) else None


def _coerce_paper_extract(payload: dict[str, object], source_file: Path, text: str) -> dict[str, object]:
    heuristic = _heuristic_paper_extract(source_file, text)
    heuristic.update(
        {
            "article_id": payload.get("article_id") or heuristic["article_id"],
            "title": payload.get("title") or heuristic["title"],
            "citation": payload.get("citation") or heuristic["citation"],
            "year": payload.get("year") if isinstance(payload.get("year"), int) else heuristic["year"],
            "source_path_or_url": payload.get("source_path_or_url") or str(source_file),
            "summary": payload.get("summary") or heuristic["summary"],
            "equation_classes": _coerce_string_list(payload.get("equation_classes"), heuristic["equation_classes"]),
            "reductions": _coerce_string_list(payload.get("reductions"), heuristic["reductions"]),
            "auxiliary_equations": _coerce_string_list(payload.get("auxiliary_equations"), heuristic["auxiliary_equations"]),
            "wave_behaviors": _coerce_string_list(payload.get("wave_behaviors"), heuristic["wave_behaviors"]),
            "method_ids": _coerce_string_list(payload.get("method_ids"), heuristic["method_ids"]),
            "pitfalls": _coerce_string_list(payload.get("pitfalls"), heuristic["pitfalls"]),
            "evidence_snippets": _coerce_string_list(payload.get("evidence_snippets"), heuristic["evidence_snippets"]),
        }
    )
    heuristic["candidate_record_types"] = [candidate["record_type"] for candidate in classify_record_candidates(heuristic)]
    return heuristic


def _heuristic_paper_extract(source_file: Path, text: str) -> dict[str, object]:
    title = _infer_title(source_file, text)
    article_id = _slugify(source_file.stem)
    lower_text = text.lower()
    equation_classes: list[str] = []
    reductions: list[str] = []
    auxiliary_equations: list[str] = []
    wave_behaviors: list[str] = []
    method_ids: list[str] = []
    pitfalls: list[str] = []

    if any(token in lower_text for token in ("traveling wave", "travelling wave", "x-ct", "z=x-ct")):
        reductions.append("traveling-wave reduction")
    if any(token in lower_text for token in ("fisher", "kpp", "reaction diffusion", "reaction-diffusion")):
        equation_classes.extend(("reaction-diffusion", "fisher-like"))
        wave_behaviors.append("front-like")
        method_ids.append("modified_kudryashov_logistic")
    if "scaled fisher" in lower_text:
        equation_classes.append("scaled-fisher-like")
        wave_behaviors.append("front-like")
        method_ids.append("modified_kudryashov_logistic")
    if any(token in lower_text for token in ("newell", "allen-cahn")):
        equation_classes.extend(("reaction-diffusion", "newell-whitehead"))
        wave_behaviors.append("front-like")
        method_ids.append("tanh_sech2")
    if "burgers" in lower_text:
        equation_classes.append("burgers-like")
        wave_behaviors.append("shock-like")
        method_ids.append("general_riccati")
    if "kdv" in lower_text and "mkdv" not in lower_text:
        equation_classes.append("kdv-like")
        wave_behaviors.append("solitary-like")
        method_ids.append("tanh_sech2")
    if "mkdv" in lower_text:
        equation_classes.append("mkdv-like")
        wave_behaviors.append("solitary-like")
        method_ids.append("tanh_sech2")

    if any(token in lower_text for token in ("logistic", "modified kudryashov", "q' = alpha q", "q_z")):
        auxiliary_equations.append("logistic")
    if "riccati" in lower_text:
        auxiliary_equations.append("riccati")
    if any(token in lower_text for token in ("tanh", "sech", "1-y^2", "y_z")):
        auxiliary_equations.append("tanh-sech2")

    if any(token in lower_text for token in ("critical", "pitfall", "duplicate", "equivalent", "verification")):
        pitfalls.append("guard against duplicate rewrites, reduced-only checks, and silent branch loss")

    summary = _first_paragraph(text)
    year_match = re.search(r"(19|20)\d{2}", text[:500])
    paper_extract = {
        "article_id": article_id,
        "title": title,
        "citation": title,
        "year": int(year_match.group(0)) if year_match else None,
        "source_path_or_url": str(source_file),
        "summary": summary,
        "equation_classes": _dedupe(equation_classes),
        "reductions": _dedupe(reductions or ["traveling-wave reduction"]),
        "auxiliary_equations": _dedupe(auxiliary_equations),
        "wave_behaviors": _dedupe(wave_behaviors),
        "method_ids": _dedupe(method_ids),
        "pitfalls": _dedupe(pitfalls),
        "evidence_snippets": _collect_support_snippets(text),
    }
    paper_extract["candidate_record_types"] = [candidate["record_type"] for candidate in classify_record_candidates(paper_extract)]
    return paper_extract


def _prepare_paper_extract_record(paper_extract: dict[str, object]) -> tuple[dict[str, object], dict[str, object]]:
    record_id = str(paper_extract["article_id"])
    note_file = _note_file("paper_extract", record_id)
    entry = _build_manifest_entry(
        record_type="paper_extract",
        record_id=record_id,
        source_kind="paper_extract",
        title=str(paper_extract["title"]),
        citation=str(paper_extract["citation"]),
        year=paper_extract.get("year") if isinstance(paper_extract.get("year"), int) else None,
        source_path_or_url=str(paper_extract.get("source_path_or_url")) if paper_extract.get("source_path_or_url") else None,
        note_file=note_file,
        tags=tuple(_coerce_string_list(paper_extract.get("equation_classes"), [])),
        quality_score=min(60, 30 + 10 * len(_coerce_string_list(paper_extract.get("evidence_snippets"), []))),
        review_status="needs_edit",
    )
    payload = {
        "article_id": record_id,
        "title": paper_extract["title"],
        "citation": paper_extract["citation"],
        "year": paper_extract.get("year"),
        "source_path_or_url": paper_extract.get("source_path_or_url"),
        "summary": paper_extract["summary"],
        "equation_classes": _coerce_string_list(paper_extract.get("equation_classes"), []),
        "reductions": _coerce_string_list(paper_extract.get("reductions"), []),
        "auxiliary_equations": _coerce_string_list(paper_extract.get("auxiliary_equations"), []),
        "candidate_record_types": _coerce_string_list(paper_extract.get("candidate_record_types"), []),
        "pitfalls": _coerce_string_list(paper_extract.get("pitfalls"), []),
        "evidence_snippets": _coerce_string_list(paper_extract.get("evidence_snippets"), []),
    }
    return entry, payload


def _normalize_method_playbook(paper_extract: dict[str, object], method_id: str) -> dict[str, object]:
    title_map = {
        "modified_kudryashov_logistic": "Ingested logistic playbook candidate",
        "general_riccati": "Ingested Riccati playbook candidate",
        "tanh_sech2": "Ingested tanh / sech^2 playbook candidate",
    }
    use_when = []
    avoid_when = []
    if method_id == "modified_kudryashov_logistic":
        use_when = ["reaction-diffusion front reductions", "bounded monotone fronts after traveling-wave reduction"]
        avoid_when = ["third-order dispersive balances", "solitary-wave reductions without logistic structure"]
    elif method_id == "general_riccati":
        use_when = ["Burgers-like or mixed convective-diffusive reductions", "shock-like traveling waves"]
        avoid_when = ["purely dispersive KdV-like reductions", "front problems with a stronger logistic match"]
    elif method_id == "tanh_sech2":
        use_when = ["solitary-wave reductions", "Newell-Whitehead or dispersive finite-profile branches"]
        avoid_when = ["Riccati shock structure", "logistic front problems with stronger monotone-front evidence"]

    return {
        "record_id": method_id,
        "title": title_map[method_id],
        "citation": str(paper_extract["citation"]),
        "year": paper_extract.get("year"),
        "source_path_or_url": paper_extract.get("source_path_or_url"),
        "method_id": method_id,
        "goal": f"Operational playbook candidate derived from {paper_extract['title']}.",
        "use_when": use_when,
        "avoid_when": avoid_when,
        "required_preconditions": ["traveling-wave reduction available", *[str(item) for item in paper_extract.get("equation_classes", [])[:1]]],
        "preferred_equation_classes": _preferred_classes_for_method(method_id, paper_extract),
        "expected_wave_behaviors": _expected_behaviors_for_method(method_id, paper_extract),
        "reduction_requirements": _coerce_string_list(paper_extract.get("reductions"), ["traveling-wave reduction"]),
        "balance_strategy": ["derive the degree window from dominant balance before solving"],
        "ansatz_template": _ansatz_template_for_method(method_id),
        "parameter_regimes": ["state admissible real branches explicitly"],
        "execution_steps": [
            "inspect the equation and confirm the reduction target",
            "reduce to a traveling-wave ODE",
            "derive the degree window from dominant balance",
            "run the profile solver and verify the original PDE residual",
        ],
        "expected_solver_artifacts": ["reduction record", "balance recommendation", "verified branch table"],
        "verification_checklist": ["check the reduced ODE residual", "check the original PDE residual", "retain parameter constraints"],
        "common_failure_modes": _coerce_string_list(paper_extract.get("pitfalls"), ["missing explicit verification"]),
        "pivot_signals": ["no verified family after a full run", "feature mismatch against retrieved family guidance"],
        "reporting_rules": ["report accepted and rejected branches explicitly"],
        "evidence_snippets": _coerce_string_list(paper_extract.get("evidence_snippets"), []),
    }


def _normalize_equation_family_note(paper_extract: dict[str, object], family_id: str) -> dict[str, object]:
    preferred_methods = {
        "fisher_like_fronts": ["modified_kudryashov_logistic", "general_riccati", "tanh_sech2"],
        "scaled_fisher_like_fronts": ["modified_kudryashov_logistic", "general_riccati", "tanh_sech2"],
        "newell_whitehead_allen_cahn": ["tanh_sech2", "modified_kudryashov_logistic", "general_riccati"],
        "burgers_like_traveling_waves": ["general_riccati", "tanh_sech2", "modified_kudryashov_logistic"],
        "kdv_solitary_waves": ["tanh_sech2", "general_riccati", "modified_kudryashov_logistic"],
        "mkdv_solitary_waves": ["tanh_sech2", "general_riccati", "modified_kudryashov_logistic"],
    }
    disfavored = {
        "fisher_like_fronts": ["tanh_sech2"],
        "scaled_fisher_like_fronts": ["tanh_sech2"],
        "newell_whitehead_allen_cahn": ["general_riccati"],
        "burgers_like_traveling_waves": ["modified_kudryashov_logistic"],
        "kdv_solitary_waves": ["modified_kudryashov_logistic"],
        "mkdv_solitary_waves": ["modified_kudryashov_logistic"],
    }
    return {
        "record_id": family_id,
        "title": f"Ingested equation-family note: {family_id.replace('_', ' ')}",
        "citation": str(paper_extract["citation"]),
        "year": paper_extract.get("year"),
        "source_path_or_url": paper_extract.get("source_path_or_url"),
        "equation_family_id": family_id,
        "summary": str(paper_extract["summary"]),
        "signature_features": _coerce_string_list(paper_extract.get("equation_classes"), []) or ["traveling-wave scalar PDE"],
        "wave_regimes": _coerce_string_list(paper_extract.get("wave_behaviors"), []),
        "preferred_methods_ranked": preferred_methods[family_id],
        "disfavored_methods": disfavored[family_id],
        "typical_balances": ["derive the polynomial degree from dominant balance in the reduced ODE"],
        "parameter_patterns": ["retain admissible real parameter regimes"],
        "canonical_examples": [str(paper_extract["title"])],
        "pitfalls": _coerce_string_list(paper_extract.get("pitfalls"), []),
        "evidence_snippets": _coerce_string_list(paper_extract.get("evidence_snippets"), []),
    }


def _normalize_review_rule(paper_extract: dict[str, object], rule_id: str) -> dict[str, object]:
    rules = {
        "original_pde_verification": {
            "title": "Ingested review rule: original PDE verification",
            "summary": "Use original-PDE verification as the acceptance gate.",
            "must_check": ["reduced ODE residual", "original PDE residual"],
            "reject_if": ["the original PDE residual is not zero", "the branch is only justified in an intermediate equation"],
        },
        "branch_consolidation": {
            "title": "Ingested review rule: branch consolidation",
            "summary": "Collapse equivalent raw branches only after exact verification.",
            "must_check": ["raw branch table", "equivalence after verification"],
            "reject_if": ["equivalent rewrites are reported as distinct families", "parameter constraints disappear between branches"],
        },
        "balance_justification": {
            "title": "Ingested review rule: balance justification",
            "summary": "Require a visible dominant-balance rationale before profile solving.",
            "must_check": ["degree rule", "reported degree window"],
            "reject_if": ["the degree is hard-coded without a balance explanation", "the chosen profile family lacks structural support"],
        },
    }
    rule = rules[rule_id]
    return {
        "record_id": rule_id,
        "title": rule["title"],
        "citation": str(paper_extract["citation"]),
        "year": paper_extract.get("year"),
        "source_path_or_url": paper_extract.get("source_path_or_url"),
        "rule_id": rule_id,
        "summary": rule["summary"],
        "applies_to": _coerce_string_list(paper_extract.get("equation_classes"), ["traveling-wave reductions"]),
        "must_check": rule["must_check"],
        "reject_if": rule["reject_if"],
        "diagnostic_only": ["reduced residual alone is diagnostic"],
        "reporting_requirements": ["record rejected branches and their reasons"],
        "evidence_snippets": _coerce_string_list(paper_extract.get("evidence_snippets"), []),
    }


def _normalize_benchmark_case(paper_extract: dict[str, object], case_id: str) -> dict[str, object]:
    benchmark_defaults = {
        "fisher": ("Fisher/KPP benchmark case", "fisher-like", "modified_kudryashov_logistic", "logistic", [2, 2], ["front"], ["wave speed branch"]),
        "scaled_fisher": ("Scaled Fisher benchmark case", "scaled-fisher-like", "modified_kudryashov_logistic", "logistic", [2, 2], ["front"], ["scaling parameters"]),
        "newell_whitehead": ("Newell-Whitehead benchmark case", "newell-whitehead", "tanh_sech2", "tanh", [1, 2], ["front", "stationary"], ["real-valued branch"]),
        "burgers": ("Burgers benchmark case", "burgers-like", "general_riccati", "riccati", [1, 2], ["shock"], ["wave speed branch"]),
        "kdv": ("KdV benchmark case", "kdv-like", "tanh_sech2", "tanh", [2, 2], ["solitary"], ["real-valued branch"]),
        "mkdv": ("mKdV benchmark case", "mkdv-like", "tanh_sech2", "tanh", [1, 2], ["solitary"], ["real-valued branch"]),
    }
    title, family, expected_method, auxiliary, degree_window, branches, constraints = benchmark_defaults[case_id]
    return {
        "record_id": case_id,
        "title": title,
        "citation": str(paper_extract["citation"]),
        "year": paper_extract.get("year"),
        "source_path_or_url": paper_extract.get("source_path_or_url"),
        "case_id": case_id,
        "summary": f"Benchmark-style expectation derived from {paper_extract['title']}.",
        "equation_text": str(paper_extract["summary"]),
        "family": family,
        "expected_method": expected_method,
        "expected_auxiliary_family": auxiliary,
        "expected_degree_window": degree_window,
        "expected_branch_types": branches,
        "required_constraints": constraints,
        "acceptance_conditions": [
            "at least one nontrivial branch passes original-PDE verification",
            "the representative family matches the expected auxiliary profile",
        ],
        "known_failure_modes": _coerce_string_list(paper_extract.get("pitfalls"), ["missing original-PDE verification"]),
        "evidence_snippets": _coerce_string_list(paper_extract.get("evidence_snippets"), []),
    }


def _preferred_classes_for_method(method_id: str, paper_extract: dict[str, object]) -> list[str]:
    explicit = {
        "modified_kudryashov_logistic": ["reaction-diffusion", "fisher-like"],
        "general_riccati": ["burgers-like", "mixed-convective"],
        "tanh_sech2": ["kdv-like", "mkdv-like", "newell-whitehead"],
    }
    return _dedupe(explicit[method_id] + _coerce_string_list(paper_extract.get("equation_classes"), []))


def _expected_behaviors_for_method(method_id: str, paper_extract: dict[str, object]) -> list[str]:
    explicit = {
        "modified_kudryashov_logistic": ["front-like"],
        "general_riccati": ["shock-like"],
        "tanh_sech2": ["solitary-like", "front-like"],
    }
    return _dedupe(explicit[method_id] + _coerce_string_list(paper_extract.get("wave_behaviors"), []))


def _ansatz_template_for_method(method_id: str) -> list[str]:
    if method_id == "modified_kudryashov_logistic":
        return ["polynomial in Q(z) with Q' = alpha Q (1-Q)"]
    if method_id == "general_riccati":
        return ["polynomial in R(z) with Riccati auxiliary law"]
    return ["polynomial in Y(z) with Y' = alpha (1-Y^2)"]


def _store_record(
    manifest_by_key: dict[tuple[str, str], dict[str, object]],
    payload_by_key: dict[tuple[str, str], tuple[Path, dict[str, object]]],
    notes_dir: Path,
    entry: dict[str, object],
    payload: dict[str, object],
) -> None:
    key = (str(entry["record_type"]), str(entry["record_id"]))
    existing = manifest_by_key.get(key)
    if existing is not None and int(existing["quality_score"]) >= int(entry["quality_score"]):
        return
    manifest_by_key[key] = entry
    payload_by_key[key] = (notes_dir / str(entry["note_file"]), payload)


def _build_manifest_entry(
    *,
    record_type: str,
    record_id: str,
    source_kind: str,
    title: str,
    citation: str,
    year: int | None,
    source_path_or_url: str | None,
    note_file: str,
    tags: tuple[str, ...],
    quality_score: int,
    review_status: str,
) -> dict[str, object]:
    return {
        "record_type": record_type,
        "record_id": record_id,
        "source_kind": source_kind,
        "title": title,
        "citation": citation,
        "year": year,
        "source_path_or_url": source_path_or_url,
        "note_file": note_file,
        "tags": list(tags),
        "quality_score": quality_score,
        "review_status": review_status,
    }


def _note_file(record_type: str, record_id: str) -> str:
    directory = NOTE_SUBDIRECTORIES[record_type]
    return f"{directory}/{record_id}.json"


def _record_tags(record_type: str, payload: dict[str, object]) -> tuple[str, ...]:
    fields = {
        "method_playbook": (
            payload.get("method_id"),
            *payload.get("preferred_equation_classes", []),
            *payload.get("expected_wave_behaviors", []),
        ),
        "equation_family_note": (
            payload.get("equation_family_id"),
            *payload.get("signature_features", []),
            *payload.get("wave_regimes", []),
        ),
        "review_rule": (
            payload.get("rule_id"),
            *payload.get("applies_to", []),
        ),
        "benchmark_case": (
            payload.get("case_id"),
            payload.get("family"),
            payload.get("expected_method"),
            *payload.get("expected_branch_types", []),
        ),
    }
    return tuple(str(item) for item in fields.get(record_type, ()) if item)


def _infer_title(source_file: Path, text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if len(stripped) > 8:
            return stripped[:160]
    return source_file.stem.replace("_", " ").title()


def _first_paragraph(text: str) -> str:
    for chunk in text.split("\n\n"):
        paragraph = re.sub(r"\s+", " ", chunk).strip()
        if paragraph:
            return paragraph[:500]
    return ""


def _collect_support_snippets(text: str) -> list[str]:
    snippets: list[str] = []
    normalized = re.sub(r"\s+", " ", text)
    for sentence in re.split(r"(?<=[.!?])\s+", normalized):
        lowered = sentence.lower()
        if any(
            token in lowered
            for token in ("traveling wave", "logistic", "riccati", "tanh", "balance", "verification", "branch")
        ):
            snippets.append(sentence[:240])
        if len(snippets) == 3:
            break
    return snippets


def _coerce_string_list(value: object, fallback: list[str]) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, tuple):
        return [str(item) for item in value if str(item).strip()]
    return list(fallback)


def _slugify(text: str) -> str:
    collapsed = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return collapsed or "article_note"


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))
