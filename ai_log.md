# AI log
Name: Fatima Tul Zahra. AI assistant used: Claude.

## 1. Assignment request
Prompt: "ab y assignment bhi kardo" (PDF attached).
AI gave: workflows, Dockerfile, smoke test, guide, workflow review.
Missing: it cannot open pull requests, get a classmate review or run Actions; I do those.

## 2. Lint errors in old code
AI gave: the Assignment 2 code as the starting project.
Wrong: ruff reported 5 problems (unused noqa comments, unsorted imports).
Changed: added a ruff configuration to pyproject.toml and fixed the files.

## 3. Smoke test without a model
AI gave: the app needs a downloaded embedding model and Ollama.
Wrong: unsuitable for a small offline container check.
Changed: added smoke.py with word matching and a known expected source.

## 4. Action versions
Checked the latest major tags with git ls-remote instead of trusting memory
(checkout v7, setup-python v7, upload-artifact v7, login-action v4, build-push-action v7).

## 5. AI-written workflow in the assignment
AI gave: a list of problems and a corrected workflow.
Rejected: the original workflow as a whole (pull_request_target, write-all, printed secret,
pytest || true). It was never run.
