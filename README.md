# Resume Matching Engine

Clean, standard-library-only implementation of the Redrob AI Campus Hackathon problem.

## What it does

- Normalizes noisy resume and JD skills using the provided alias map
- Deduplicates canonical skills per resume
- Builds a shared vocabulary from resumes only
- Computes resume TF-IDF vectors manually
- Builds binary job-description vectors over the same vocabulary
- Calculates cosine similarity and returns the top 3 candidates per JD

## Project structure

- `data/resumes.csv`: Hackathon resume dataset
- `data/job_descriptions.csv`: Hackathon JD dataset
- `src/skill_normalization.py`: Alias map and normalization helpers
- `src/tf_idf.py`: Manual TF-IDF logic
- `src/jobdescriptionvectorizer.py`: JD normalization and binary vector creation
- `src/cosine_similarity.py`: Cosine similarity helpers
- `src/main.py`: End-to-end runner

## Run

```bash
python3 src/main.py
```

For a quick validation report with normalized skills and vocabulary size:

```bash
python3 src/main.py --show-details
```

## Notes

- No external libraries are used, matching the hackathon rule set.
- Scores are rounded to 2 decimal places.
- Ties are broken alphabetically by candidate name.
- The dataset is validated before ranking so accidental CSV issues are caught early.
