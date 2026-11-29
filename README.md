# EdgeLoop

Self-improving edge vision: YOLO detects, a local VLM double-checks low-confidence detections, disagreements drive retraining, and better models ship back to the edge as canaries with auto-rollback.

> Architecture diagram + benchmark table land here (M9).

## Setup (dev)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r ml/requirements.txt -r requirements-dev.txt
```

## Layout
```
ml/            train, export, eval, MLflow
inference/     FastAPI service, VLM verifier
agent/         Go edge agent
controlplane/  Go API, canary, ingester, edgeloopctl
search/        FAISS event search, Ragas eval
deploy/        Dockerfiles, compose, cloud config
docs/          architecture, benchmarks
```
