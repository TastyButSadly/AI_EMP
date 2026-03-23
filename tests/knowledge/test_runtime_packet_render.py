from __future__ import annotations

from ai_emp.knowledge.corpus import render_knowledge_packet, retrieve_knowledge
from ai_emp.solver.examples import load_example
from ai_emp.solver.features import extract_equation_features


def test_rendered_knowledge_packet_includes_source_citations() -> None:
    packet = retrieve_knowledge(features=extract_equation_features(load_example("fisher")))

    rendered = render_knowledge_packet(packet)

    assert "source:" in rendered
    assert "Modified method of simplest equation" in rendered or "Ablowitz and Zeppetella" in rendered
