# Digit Classifier API

A small machine-learning service packaged the way platform teams ship software:
a web API in a Docker container, tested and built automatically by a CI pipeline
on every change.

![CI](https://github.com/uchenna8243/digit-classifier-api/actions/workflows/ci.yml/badge.svg)

## What it does

The service classifies 8x8 images of handwritten digits (0–9) from
scikit-learn's built-in digits dataset. A logistic regression model scores
about 97% on held-out test images.

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Liveness check used by Docker and CI |
| `/predict` | POST | Takes `{"pixels": [64 numbers from 0 to 16]}` and returns the digit and confidence |

## How it is built

```
code change ──► GitHub Actions
                 ├─ lint (ruff)
                 ├─ unit tests (pytest), incl. a model-accuracy quality gate
                 └─ docker build ──► run container ──► smoke test /health and /predict
```

- **Docker:** slim Python base image, model trained at build time, runs as a
  non-root user, built-in health check, served by Gunicorn.
- **CI/CD:** GitHub Actions runs on every push and pull request; the Docker job
  only runs if the tests pass.
- **Quality gate:** a test fails the pipeline if model accuracy drops below 95%.
- **Input validation:** bad requests get a clear `400` error instead of a crash.

## Run it

With Docker:

```bash
docker build -t digit-classifier-api .
docker run -p 8000:8000 digit-classifier-api
curl http://localhost:8000/health
```

Without Docker:

```bash
pip install -r requirements-dev.txt
pytest -v
python -m app.model          # trains and saves the model
flask --app app.main run     # serves on http://localhost:5000
```

## Next steps

- Push the image to GitHub Container Registry from the pipeline
- Deploy to a cloud service with Terraform
- Add request metrics and monitoring
