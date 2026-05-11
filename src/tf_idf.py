"""Manual TF-IDF utilities for resume vectors."""

from __future__ import annotations

import math


def compute_document_frequencies(
    normalized_resumes: list[list[str]],
    vocabulary: list[str],
) -> dict[str, int]:
    """Count in how many resumes each skill appears."""
    frequencies: dict[str, int] = {}
    for skill in vocabulary:
        frequencies[skill] = sum(1 for resume in normalized_resumes if skill in resume)
    return frequencies


def compute_idf(
    document_frequencies: dict[str, int],
    total_documents: int,
) -> dict[str, float]:
    """Compute unsmoothed IDF using the hackathon formula."""
    return {
        skill: math.log(total_documents / frequency)
        for skill, frequency in document_frequencies.items()
    }


def compute_resume_tfidf_vector(
    normalized_resume: list[str],
    vocabulary: list[str],
    idf_scores: dict[str, float],
) -> list[float]:
    """Compute a TF-IDF vector for a single deduplicated resume."""
    if not normalized_resume:
        return [0.0 for _ in vocabulary]

    term_frequency = 1 / len(normalized_resume)
    resume_skill_set = set(normalized_resume)

    return [
        term_frequency * idf_scores[skill] if skill in resume_skill_set else 0.0
        for skill in vocabulary
    ]


def compute_all_resume_tfidf_vectors(
    normalized_resumes: list[list[str]],
    vocabulary: list[str],
) -> tuple[dict[str, int], dict[str, float], list[list[float]]]:
    """Compute document frequencies, IDF values, and TF-IDF vectors."""
    document_frequencies = compute_document_frequencies(normalized_resumes, vocabulary)
    idf_scores = compute_idf(document_frequencies, len(normalized_resumes))
    tfidf_vectors = [
        compute_resume_tfidf_vector(resume, vocabulary, idf_scores)
        for resume in normalized_resumes
    ]
    return document_frequencies, idf_scores, tfidf_vectors
