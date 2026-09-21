# AI-Powered Disease Risk Prediction System For Zoonotic Disease Outbreaks

Short description of the project, its intended users, and what it will do.

## Team

- Luca Reiter
- Alexis Rufer
- Tanguy Vésy

## Local Health Check

After installing uv, open a terminal in the project folder and run the following commands to install dependencies and run the project checks.

```bash
uv sync
uv run pre-commit run --all-files
uv run ruff format --check .
uv run ruff check .
uv run pyright
uv run pytest
```

For contributors, enable automatic checks before commits (only once per clone):

```bash
uv run pre-commit install
```

## Getting Started

This repository is the shared starting point for your course project. It is provided
at the beginning of the semester and is identical for every team.

It currently contains only documentation placeholders. Your team builds the complete
project setup during Milestone 1:

- `pyproject.toml` with `uv`-managed, locked dependencies;
- automated formatting and linting with `ruff`;
- `pre-commit` configuration;
- CI that runs formatting checks, linting, type checks with `pyright`, and tests;
- source-code structure, unit tests, and a minimal executable pipeline;
- configuration separated from code;
- data instructions, licensing, and provenance.

See [your project brief] and the course's [Milestone 1 instructions] for the
required repository state and submission details.

[your project brief]: https://bight.light-laboratory.org/project-documentation/projects/index.html
[Milestone 1 instructions]: https://bight.light-laboratory.org/project-documentation/student/index.html?step=6

## Where To Find Things

- [Course overview and schedule](https://bight.light-laboratory.org/)
- [Project Documentation](https://bight.light-laboratory.org/project-documentation/student/index.html) — overview, milestones, rubrics, and guides
- [Project Briefs](https://bight.light-laboratory.org/project-documentation/projects/index.html) — becomes available after the Week 1 lecture
- [Project Setup Guide](https://bight.light-laboratory.org/project-documentation/student/index.html?step=3) — repository setup, `uv`, CI, pre-commit, data expectations
- [Project Management 101](https://bight.light-laboratory.org/project-documentation/student/index.html?step=2) — team roles, scope control, workflow
- Key project decisions — record them in [`docs/decision-log.md`](docs/decision-log.md)
- [Milestone 1 instructions](https://bight.light-laboratory.org/project-documentation/student/index.html?step=6)
- [Milestone 2 instructions](https://bight.light-laboratory.org/project-documentation/student/index.html?step=7)
- [Project Rubrics](https://bight.light-laboratory.org/project-documentation/student/index.html?step=10)
