from __future__ import annotations

import json
from pathlib import Path

from ai_emp.knowledge.ingest import ingest_corpus


def test_ingest_corpus_creates_manifest_and_normalized_notes(tmp_path: Path) -> None:
    input_dir = tmp_path / "raw"
    output_dir = tmp_path / "corpus"
    input_dir.mkdir()

    (input_dir / "fisher_note.md").write_text(
        "\n".join(
            (
                "Fisher traveling wave note",
                "",
                "Traveling wave reduction with a logistic auxiliary equation is standard for Fisher/KPP fronts.",
                "The balance between U'' and U^2 gives a degree-2 polynomial in Q(z).",
            )
        ),
        encoding="utf-8",
    )
    (input_dir / "kdv_note.html").write_text(
        "<html><body><h1>KdV tanh note</h1><p>Traveling wave reduction and tanh profile. "
        "Balance between U''' and U U' suggests degree 2.</p></body></html>",
        encoding="utf-8",
    )

    manifest = ingest_corpus(input_dir, output_dir, provider=None)

    assert len(manifest) >= 6
    manifest_path = output_dir / "manifest.json"
    assert manifest_path.exists()
    saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(saved_manifest) == len(manifest)

    paper_extract = json.loads(
        (output_dir / "notes" / "paper_extracts" / "fisher_note.json").read_text(encoding="utf-8")
    )
    assert "reaction-diffusion" in paper_extract["equation_classes"]
    assert "traveling-wave reduction" in paper_extract["reductions"]
    assert paper_extract["candidate_record_types"]

    fisher_playbook = json.loads(
        (output_dir / "notes" / "method_playbooks" / "modified_kudryashov_logistic.json").read_text(encoding="utf-8")
    )
    assert "reaction-diffusion" in fisher_playbook["preferred_equation_classes"]
    assert fisher_playbook["execution_steps"]
    assert fisher_playbook["evidence_snippets"]

    kdv_family = json.loads(
        (output_dir / "notes" / "equation_families" / "kdv_solitary_waves.json").read_text(encoding="utf-8")
    )
    assert "tanh_sech2" in kdv_family["preferred_methods_ranked"]
    assert kdv_family["evidence_snippets"]


def test_low_quality_ingest_records_are_marked_for_edit(tmp_path: Path) -> None:
    input_dir = tmp_path / "raw"
    output_dir = tmp_path / "corpus"
    input_dir.mkdir()

    (input_dir / "weak_fisher_note.md").write_text(
        "\n".join(
            (
                "Weak Fisher note",
                "",
                "Fisher.",
            )
        ),
        encoding="utf-8",
    )

    manifest = ingest_corpus(input_dir, output_dir, provider=None)

    weak_playbook = next(
        item for item in manifest if item["record_type"] == "method_playbook" and item["record_id"] == "modified_kudryashov_logistic"
    )
    assert weak_playbook["review_status"] == "needs_edit"
