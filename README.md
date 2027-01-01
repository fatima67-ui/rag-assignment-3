# RAG question-answering bot

![CI](https://github.com/fatima67-ui/rag-assignment-3/actions/workflows/ci.yml/badge.svg)

Name: Fatima Tul Zahra

Status: in development

## Setup
    python -m venv .venv
    source .venv/bin/activate      # Windows Git Bash: source .venv/Scripts/activate
    pip install -r requirements-dev.txt
    ruff check .
    pytest --cov=src

## Release
Merge a pull request into main. The CD workflow runs the tests, pushes the image to ghcr.io tagged
with the commit SHA, smoke tests it on staging, then waits for approval before production.
