"""Utilities for normalizing job descriptions and building binary vectors."""

from __future__ import annotations

from skill_normalization import normalize_skills


def normalize_job_description_skills(
    required_skills: str,
    preferred_skills: str,
) -> list[str]:
    """Normalize, combine, and deduplicate JD skills."""
    combined = normalize_skills(required_skills) + normalize_skills(preferred_skills)

    deduplicated: list[str] = []
    seen: set[str] = set()
    for skill in combined:
        if skill in seen:
            continue
        deduplicated.append(skill)
        seen.add(skill)

    return deduplicated


def build_jd_binary_vector(
    normalized_jd_skills: list[str],
    vocabulary: list[str],
) -> list[float]:
    """Build a binary vector for a job description over the shared vocabulary."""
    jd_skill_set = set(normalized_jd_skills)
    return [1.0 if skill in jd_skill_set else 0.0 for skill in vocabulary]
