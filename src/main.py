"""End-to-end resume matching engine for the Redrob AI Campus Hackathon."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from cosine_similarity import cosine_similarity
from jobdescriptionvectorizer import (
    build_jd_binary_vector,
    normalize_job_description_skills,
)
from skill_normalization import build_vocabulary, normalize_skills
from tf_idf import compute_all_resume_tfidf_vectors

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESUMES_CSV = DATA_DIR / "resumes.csv"
JOB_DESCRIPTIONS_CSV = DATA_DIR / "job_descriptions.csv"
EXPECTED_RESUME_COUNT = 10


@dataclass(frozen=True)
class ResumeRecord:
    """Structured resume data."""

    candidate_id: str
    candidate_name: str
    raw_skills: str
    background: str


@dataclass(frozen=True)
class JobDescriptionRecord:
    """Structured job-description data."""

    job_id: str
    company: str
    role: str
    required_skills: str
    preferred_skills: str


def load_csv_rows(file_path: Path) -> list[dict[str, str]]:
    """Load CSV data as a list of dictionaries."""
    with file_path.open("r", encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def load_resumes(file_path: Path) -> list[ResumeRecord]:
    """Load resume records from CSV."""
    return [ResumeRecord(**row) for row in load_csv_rows(file_path)]


def load_job_descriptions(file_path: Path) -> list[JobDescriptionRecord]:
    """Load job-description records from CSV."""
    return [JobDescriptionRecord(**row) for row in load_csv_rows(file_path)]


def validate_dataset_sizes(
    resumes: list[ResumeRecord],
    job_descriptions: list[JobDescriptionRecord],
) -> None:
    """Validate the expected hackathon dataset shape."""
    if len(resumes) != EXPECTED_RESUME_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_RESUME_COUNT} resumes, found {len(resumes)}."
        )
    if not job_descriptions:
        raise ValueError("At least one job description is required.")


def rank_candidates_for_job(
    resumes: list[ResumeRecord],
    resume_vectors: list[list[float]],
    jd_vector: list[float],
) -> list[tuple[ResumeRecord, float]]:
    """Rank candidates for one job description."""
    rankings = []
    for resume, resume_vector in zip(resumes, resume_vectors):
        score = cosine_similarity(resume_vector, jd_vector)
        rankings.append((resume, score))

    rankings.sort(key=lambda item: (-item[1], item[0].candidate_name))
    return rankings[:3]


def format_rankings(rankings: list[tuple[ResumeRecord, float]]) -> str:
    """Render the top-three candidate list in the required format."""
    return ", ".join(
        f"{resume.candidate_name}({score:.2f})"
        for resume, score in rankings
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line interface."""
    parser = argparse.ArgumentParser(
        description="Run the Redrob resume matching engine.",
    )
    parser.add_argument(
        "--show-details",
        action="store_true",
        help="Print normalized skills and vocabulary size before final rankings.",
    )
    return parser


def print_details(
    resumes: list[ResumeRecord],
    normalized_resume_skills: list[list[str]],
    vocabulary: list[str],
) -> None:
    """Print a concise validation report for intermediate outputs."""
    print("Validation Report")
    print(f"Resumes loaded: {len(resumes)}")
    print(f"Vocabulary size: {len(vocabulary)}")
    print("Normalized resume skills:")
    for resume, normalized_skills in zip(resumes, normalized_resume_skills):
        print(f"- {resume.candidate_name}: {', '.join(normalized_skills)}")
    print()


def main() -> None:
    """Run the resume matching workflow."""
    args = build_parser().parse_args()
    resumes = load_resumes(RESUMES_CSV)
    job_descriptions = load_job_descriptions(JOB_DESCRIPTIONS_CSV)
    validate_dataset_sizes(resumes, job_descriptions)

    normalized_resume_skills = [
        normalize_skills(resume.raw_skills)
        for resume in resumes
    ]
    vocabulary = build_vocabulary(normalized_resume_skills)
    _, _, resume_vectors = compute_all_resume_tfidf_vectors(
        normalized_resume_skills,
        vocabulary,
    )

    if args.show_details:
        print_details(resumes, normalized_resume_skills, vocabulary)

    for job in job_descriptions:
        normalized_jd_skills = normalize_job_description_skills(
            job.required_skills,
            job.preferred_skills,
        )
        jd_vector = build_jd_binary_vector(normalized_jd_skills, vocabulary)
        top_candidates = rank_candidates_for_job(resumes, resume_vectors, jd_vector)

        print(f"{job.job_id} - {job.company} ({job.role})")
        print(format_rankings(top_candidates))


if __name__ == "__main__":
    main()
