from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re

from ai_emp.types import CorpusSnippet, MethodCard


METHOD_CARDS: tuple[MethodCard, ...] = (
    MethodCard(
        method_id="traveling_wave",
        title="Traveling-Wave Reduction",
        summary="Reduces a PDE in x,t to an ODE in z=x-ct before any exact-solution method is applied.",
        applicability="Useful when the equation is translation-invariant in x and t and solitary or front solutions are expected.",
        paper_style_steps=(
            "Write the PDE in zero form.",
            "Substitute u(x,t)=U(z), z=x-ct.",
            "Use chain rules to convert partial derivatives to ordinary derivatives.",
            "Study the reduced ODE and choose a finite ansatz family.",
        ),
        source_hint="Standard first step in Kudryashov-style exact-solution papers.",
    ),
    MethodCard(
        method_id="logistic_function",
        title="Logistic-Function Method",
        summary="Uses a polynomial ansatz in Q(z) where Q' = alpha*Q*(1-Q).",
        applicability="Good for reaction-diffusion and front-type equations after a traveling-wave reduction.",
        paper_style_steps=(
            "Select a simplest equation for Q(z).",
            "Assume U(z)=A0+A1 Q+A2 Q^2+...",
            "Substitute into the reduced ODE.",
            "Collect powers of Q and solve the algebraic system for A_i, alpha, c.",
            "Recover u(x,t) and verify the residual.",
        ),
        source_hint="Close to the modified Kudryashov / simplest-equation workflow.",
        source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC4899366/",
    ),
    MethodCard(
        method_id="tanh_simplest_equation",
        title="Tanh Simplest-Equation Method",
        summary="Uses a polynomial ansatz in Y(z) where Y' = alpha*(1-Y^2).",
        applicability="Good for solitary-wave reductions, including KdV-like equations and Burgers-type balances.",
        paper_style_steps=(
            "Choose the tanh-profile simplest equation.",
            "Represent U(z) as a low-degree polynomial in Y.",
            "Substitute and solve the coefficient system.",
            "Recover a tanh or sech^2 profile and verify it in the PDE.",
        ),
        source_hint="A standard finite-profile exact-solution pattern related to simplest-equation methods.",
    ),
)


DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"


@lru_cache(maxsize=1)
def load_corpus() -> tuple[CorpusSnippet, ...]:
    manifest_path = DATA_DIR / "manifest.json"
    if not manifest_path.exists():
        return ()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    snippets: list[CorpusSnippet] = []
    for item in manifest:
        note_file = DATA_DIR / "notes" / item["note_file"]
        body = note_file.read_text(encoding="utf-8").strip() if note_file.exists() else ""
        snippets.append(
            CorpusSnippet(
                title=item["title"],
                body=body,
                source_url=item.get("source_url"),
                tags=tuple(item.get("tags", [])),
            )
        )
    return tuple(snippets)


def search_corpus(query: str, *, top_k: int = 3) -> list[CorpusSnippet]:
    corpus = load_corpus()
    if not corpus:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return list(corpus[:top_k])

    scored: list[tuple[int, CorpusSnippet]] = []
    for snippet in corpus:
        snippet_tokens = _tokenize(f"{snippet.title} {snippet.body} {' '.join(snippet.tags)}")
        score = len(query_tokens & snippet_tokens)
        if score > 0:
            scored.append((score, snippet))
    if not scored:
        return list(corpus[:top_k])
    scored.sort(key=lambda item: item[0], reverse=True)
    return [snippet for _, snippet in scored[:top_k]]


def _tokenize(text: str) -> set[str]:
    return {token.lower() for token in re.findall(r"[A-Za-zА-Яа-я0-9_]+", text)}
