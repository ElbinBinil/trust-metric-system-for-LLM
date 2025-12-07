# utils/nlp_utils.py
"""
NLP utilities based on spaCy for:
- Entity extraction from natural language summaries
- Heuristics for code-like tokens
- Jaccard similarity computation
"""

from typing import List, Set
import re

import spacy

_nlp = None


def get_nlp():
    global _nlp
    if _nlp is None:
        # Uses lightweight model; you can switch to en_core_web_trf later
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def extract_summary_entities(summary: str) -> Set[str]:
    """
    Extract "entities" from summary text that likely refer to code concepts.
    Uses POS tags, NER labels, and regex heuristics for code-like words.
    """
    nlp = get_nlp()
    doc = nlp(summary)

    entities: Set[str] = set()

    # POS/NER based extraction
    for token in doc:
        if token.pos_ in {"PROPN", "NOUN"}:
            entities.add(token.text)
    for ent in doc.ents:
        if ent.label_ in {"ORG", "PRODUCT", "PERSON"}:
            entities.add(ent.text)

    # Heuristics: code-like tokens (snake_case, camelCase, function_name())
    code_like_pattern = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    for match in code_like_pattern.finditer(summary):
        text = match.group(0)
        # Filter obvious non-code common words if needed
        if "_" in text or re.search(r"[a-z][A-Z]", text):
            entities.add(text)

    # Normalize (lowercase)
    return {e.strip().lower() for e in entities if e.strip()}


def calculate_jaccard(code_entities: Set[str], summary_entities: Set[str]) -> float:
    """
    Computes the Jaccard similarity between two sets of entities.
    """
    code_set = {e.lower() for e in code_entities}
    summary_set = {e.lower() for e in summary_entities}

    if not code_set and not summary_set:
        return 0.0

    intersection = code_set.intersection(summary_set)
    union = code_set.union(summary_set)
    if not union:
        return 0.0
    return len(intersection) / len(union)


def calculate_unmapped_ratio(
    code_entities: Set[str], summary_entities: Set[str]
) -> float:
    """
    Ratio of entities in summary that cannot be found in code.
    This is the "hallucination score" for the summary.
    """
    if not summary_entities:
        return 0.0
    code_set = {e.lower() for e in code_entities}
    summary_set = {e.lower() for e in summary_entities}
    unmapped = summary_set - code_set
    return len(unmapped) / len(summary_set)
