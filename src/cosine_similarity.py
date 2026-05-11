"""Cosine similarity helpers for comparing resumes with job descriptions."""

from __future__ import annotations

import math


def dot_product(left: list[float], right: list[float]) -> float:
    """Compute the dot product between two vectors."""
    return sum(left_value * right_value for left_value, right_value in zip(left, right))


def euclidean_norm(vector: list[float]) -> float:
    """Compute the Euclidean norm of a vector."""
    return math.sqrt(sum(value * value for value in vector))


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity, guarding against zero vectors."""
    left_norm = euclidean_norm(left)
    right_norm = euclidean_norm(right)

    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0

    return dot_product(left, right) / (left_norm * right_norm)
