"""Skill normalization utilities for the resume matching engine."""

from __future__ import annotations

from typing import Iterable

SKILL_ALIASES = {
    # Languages
    "python": "python",
    "pyhton": "python",
    "java": "java",
    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "typescrpit": "typescript",
    "c++": "cpp",
    "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",
    # ML / Data
    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",
    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics",
    "stats": "statistics",
    "regression": "regression",
    "clustering": "clustering",
    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",
    "pandas": "pandas",
    "numpy": "numpy",
    # Web — Frontend
    "react": "react",
    "reacts": "react",
    "reactjs": "react",
    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",
    "redux": "redux",
    "tailwind": "tailwind",
    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",
    "jest": "jest",
    "graphql": "graphql",
    # Web — Backend
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot",
    "springboot": "spring_boot",
    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",
    "microservices": "microservices",
    # Databases
    "sql": "sql",
    "mysql": "mysql",
    "mysq": "mysql",
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "mongodb": "mongodb",
    "redis": "redis",
    # DevOps / Cloud
    "docker": "docker",
    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",
    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",
    "aws": "aws",
    # Mobile
    "android": "android",
    "firebase": "firebase",
    # CS Fundamentals
    "algorithms": "algorithms",
    "algoritms": "algorithms",
    "data structure": "data_structures",
    "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    # Design
    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",
    "figma": "figma",
}


MULTI_WORD_ALIASES = {
    key: value for key, value in SKILL_ALIASES.items() if " " in key
}


def split_raw_skills(raw_skills: str) -> list[str]:
    """Split a comma-separated skills string into trimmed lowercase tokens."""
    if not raw_skills:
        return []
    return [token.strip().lower() for token in raw_skills.split(",") if token.strip()]


def normalize_skill_token(token: str) -> str | None:
    """Normalize a single token using the provided alias map."""
    cleaned_token = token.strip().lower()
    if not cleaned_token:
        return None

    if cleaned_token in MULTI_WORD_ALIASES:
        return MULTI_WORD_ALIASES[cleaned_token]

    return SKILL_ALIASES.get(cleaned_token)


def normalize_skills(raw_skills: str) -> list[str]:
    """Normalize and deduplicate skills while preserving first-seen order."""
    normalized: list[str] = []
    seen: set[str] = set()

    for token in split_raw_skills(raw_skills):
        canonical_skill = normalize_skill_token(token)
        if canonical_skill is None or canonical_skill in seen:
            continue
        normalized.append(canonical_skill)
        seen.add(canonical_skill)

    return normalized


def build_vocabulary(normalized_skill_sets: Iterable[Iterable[str]]) -> list[str]:
    """Build a sorted shared vocabulary from normalized resume skills."""
    vocabulary = {
        skill
        for skill_list in normalized_skill_sets
        for skill in skill_list
    }
    return sorted(vocabulary)
